#!/usr/bin/env python3
"""Real-Time Streaming Interactive Video / World Model Benchmark (Wan2.1-T2V-1.3B 4-Step CausVid).

Evaluates:
  1. **Go/No-Go VAE Precision Gate**: FP32 VAE vs BF16 VAE latency & exact `PSNR / SSIM / LPIPS`
     on real denoised 21-frame `Wan2.1` latents (`480×832` and `384×672`).
  2. **5-Chunk (101-frame) Interactive World Stream with 2 Live Mid-Stream Prompt Switches**
     across `480×832` (480p) and `384×672` (384p) on `1×` & `2× RTX 4090` (`P2P=False`, 40 Hz NVML):
     - ``1G_bf16_serial``            (1G BF16 DiT + FP32 VAE serial baseline)
     - ``2G_bf16_pipelined``         (2G equal-GPU BF16 DiT || FP32 VAE pipelined baseline)
     - ``2G_zipomni_fp16v3_fp32vae`` (2G ZipOmni `fp16+V3` DiT || FP32 VAE)
     - ``2G_zipomni_fp16v3_bf16vae`` (2G ZipOmni `fp16+V3` DiT || BF16 VAE — if Go gate passes!)
     - ``2G_zipomni_bal_bf16vae``    (2G ZipOmni `balanced` DiT || BF16 VAE — max real-time FPS!)
  3. **Real Quality & Visual Strip Export**:
     - Computes full 101-frame `PSNR / SSIM / LPIPS` vs the same-seed `BF16 + FP32 VAE` reference.
     - Saves a 6-frame visual strip covering all 5 chunks & both prompt switches to
       ``figures/streaming_world/world_stream_480p_strip.png`` for manual visual inspection.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/data2/koi/worktrees/zipomni")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("ZIPOMNI_BUILD_DIR", str(ROOT / "build" / "ext_cache"))
os.environ.setdefault("ZIPOMNI_TORCH_HOME", "/data2/koi/omni_models/.torch_cache")

from zipomni.generation.streaming_world import StreamingWorldConfig, StreamingWorldEngine
from zipomni.profiling import ResourceProfileSession, video_quality_metrics

WAN21_PATH = "/data2/koi/omni_models/Wan2.1-T2V-1.3B-Diffusers"
WAN21_LORA = "/data2/koi/omni_models/loras/Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors"
OUT_FILE = ROOT / "results" / "unified" / "streaming_world_results.json"
FIG_DIR = ROOT / "figures" / "streaming_world"

# 5 consecutive chunks (21 + 20*4 = 101 frames) with 2 LIVE interactive prompt transitions!
WORLD_PROMPTS = [
    "A sunlit coastal highway winding along dramatic ocean cliffs, smooth forward driving camera, cinematic 4k",
    "A sunlit coastal highway winding along dramatic ocean cliffs, smooth forward driving camera, cinematic 4k",
    "Golden sunset light bathes the coastal highway as warm orange clouds glow over the ocean, smooth forward driving camera, cinematic 4k",
    "Golden sunset light bathes the coastal highway as warm orange clouds glow over the ocean, smooth forward driving camera, cinematic 4k",
    "Twilight falls over the coastal highway with glowing warm headlights illuminating the road and starry sky above, smooth forward driving camera, cinematic 4k",
]


def _save_visual_strip(ref_vid: np.ndarray, test_vid: np.ndarray, out_path: Path, title_left: str, title_right: str):
    from PIL import Image, ImageDraw

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Pick 6 representative frames across all 5 chunks (f0, f20, f40, f60, f80, f100)
    n = min(ref_vid.shape[0], test_vid.shape[0])
    idxs = [min(n - 1, int(round(i * (n - 1) / 5.0))) for i in range(6)]
    tw, th = 288, 166
    pad = 8
    header = 34
    W = len(idxs) * (tw + pad) + pad
    H = header + 2 * (th + 22 + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 20, 26))
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 8), f"Top: {title_left}   |   Bottom: {title_right}   (Chunks 0-1: Noon -> Chunks 2-3: Sunset -> Chunk 4: Twilight)", fill=(240, 244, 255))

    for col, fi in enumerate(idxs):
        x0 = pad + col * (tw + pad)
        for row, (vid, tag) in enumerate(((ref_vid, "Ref"), (test_vid, "ZipOmni"))):
            y0 = header + row * (th + 22 + pad)
            im = Image.fromarray(vid[fi]).resize((tw, th), Image.Resampling.BILINEAR)
            canvas.paste(im, (x0, y0))
            dr.text((x0 + 4, y0 + th + 3), f"{tag} f{fi:03d} (ch{min(4, fi // 20)})", fill=(200, 210, 230))
    canvas.save(out_path)


def _run_vae_precision_gate() -> dict:
    """Go/No-Go micro-test: FP32 VAE vs BF16 VAE speed & PSNR/SSIM/LPIPS on real Wan2.1 latents."""
    print("\n================ [Gate 3.2] FP32 vs BF16 Streaming VAE Fidelity & Speed Gate ================", flush=True)
    gate = {}
    for res_tag, h, w in (("480p", 480, 832), ("384p", 384, 672)):
        # Generate one real denoised 21-frame latent block
        eng_ref = StreamingWorldEngine(
            StreamingWorldConfig(
                model_path=WAN21_PATH, lora_path=WAN21_LORA, profile="bf16",
                te_mode="bf16", vae_dtype="fp32", pipelined_2g=False, height=h, width=w,
            )
        ).load()
        pe, _ = eng_ref.encode_prompt(WORLD_PROMPTS[0])
        lat, _ = eng_ref._denoise_chunk(pe, seed=42)
        # Warmup & time FP32 VAE
        _ = eng_ref._decode_chunk(lat)
        f_fp32, t_fp32 = eng_ref._decode_chunk(lat)
        lat_cpu = lat.detach().cpu()
        eng_ref.unload()

        # Time BF16 VAE on exact same latent
        from diffusers import AutoencoderKLWan

        dev = torch.device("cuda:0")
        vae_bf = AutoencoderKLWan.from_pretrained(WAN21_PATH, subfolder="vae", torch_dtype=torch.bfloat16).eval().to(dev)
        if hasattr(vae_bf, "disable_tiling"):
            vae_bf.disable_tiling()
        mean = torch.tensor(vae_bf.config.latents_mean, device=dev, dtype=torch.bfloat16).view(1, vae_bf.config.z_dim, 1, 1, 1)
        inv_std = 1.0 / torch.tensor(vae_bf.config.latents_std, device=dev, dtype=torch.bfloat16).view(1, vae_bf.config.z_dim, 1, 1, 1)
        z = lat_cpu.to(dev, dtype=torch.bfloat16) / inv_std + mean
        with torch.no_grad():
            _ = vae_bf.decode(z, return_dict=False)[0]
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            video = vae_bf.decode(z, return_dict=False)[0]
            v = (video[0].float() / 2.0 + 0.5).clamp(0.0, 1.0).permute(1, 2, 3, 0)
            f_bf16 = (v * 255.0).round().to(torch.uint8).cpu().numpy()
            torch.cuda.synchronize(dev)
            t_bf16 = time.perf_counter() - t0
        del vae_bf
        gc.collect()
        torch.cuda.empty_cache()

        qm = video_quality_metrics(f_fp32, f_bf16, compute_lpips=True, lpips_device="cuda:0")
        psnr = float(qm["global_psnr_db"])
        ssim = float(qm["mean_ssim"])
        lpips_v = float(qm.get("lpips_alex") or 0.0)
        passed = bool(psnr >= 35.0 and ssim >= 0.985)
        gate[res_tag] = {
            "fp32_vae_s": round(t_fp32, 3),
            "bf16_vae_s": round(t_bf16, 3),
            "vae_speedup": round(t_fp32 / max(1e-6, t_bf16), 2),
            "psnr_db": round(psnr, 2),
            "ssim": round(ssim, 5),
            "lpips": round(lpips_v, 5),
            "go": passed,
        }
        print(
            f"  [{res_tag} 21f] FP32 VAE={t_fp32:.3f}s -> BF16 VAE={t_bf16:.3f}s ({t_fp32/t_bf16:.2f}x) | "
            f"PSNR={psnr:.2f} dB, SSIM={ssim:.5f}, LPIPS={lpips_v:.5f} -> {'GO' if passed else 'NO-GO'}",
            flush=True,
        )
    return gate


def _run_stream_config(label: str, cfg: StreamingWorldConfig, ref_video: np.ndarray | None = None) -> tuple[dict, np.ndarray]:
    print(f"\n--- [{label}] {cfg.width}x{cfg.height} (2G={cfg.pipelined_2g}, prof={cfg.profile}, vae={cfg.vae_dtype}) ---", flush=True)
    eng = StreamingWorldEngine(cfg).load()
    # Warmup 1 short chunk to eliminate cuDNN / Triton cold compile from steady streaming telemetry
    _ = eng.stream_chunks([WORLD_PROMPTS[0]], base_seed=7, clear_prompt_cache=True)
    torch.cuda.synchronize(0)
    if torch.cuda.device_count() >= 2:
        torch.cuda.synchronize(1)

    devs = (0, 1) if cfg.pipelined_2g else (0,)
    with ResourceProfileSession(devices=devs, hz=40.0) as prof:
        with prof.stage(label.upper()):
            _events, full_vid, summary = eng.stream_chunks(WORLD_PROMPTS, base_seed=42, clear_prompt_cache=True)
    pd = prof.to_dict()
    eng.unload()

    qual = None
    if ref_video is not None and ref_video.shape == full_vid.shape:
        qm = video_quality_metrics(ref_video, full_vid, compute_lpips=True, lpips_stride=5, lpips_device="cuda:0")
        qual = {
            "psnr_db": round(float(qm["global_psnr_db"]), 2),
            "ssim": round(float(qm["mean_ssim"]), 4),
            "lpips": round(float(qm.get("lpips_alex") or 0.0), 4),
        }

    row = {
        "label": label,
        "num_gpus": 2 if cfg.pipelined_2g else 1,
        "profile": cfg.profile,
        "vae_dtype": cfg.vae_dtype,
        "peak_vram_gib": pd["peak_vram_gib"],
        "telemetry": pd["telemetry"],
        "stream": summary,
        "quality_vs_bf16": qual,
    }
    q_str = f" | PSNR={qual['psnr_db']:.2f}dB SSIM={qual['ssim']:.4f} LPIPS={qual['lpips']:.4f}" if qual else " | Ref"
    print(
        f"  [{label:26s}] TTFF={summary['ttff_s']:.2f}s | Sustained={summary['sustained_fps']:5.2f} FPS "
        f"(Overall={summary['overall_fps']:5.2f} FPS, Wall={summary['total_wall_s']:.2f}s for {summary['total_frames']}f) | "
        f"DiT={summary['mean_dit_chunk_s']:.2f}s VAE={summary['mean_vae_chunk_s']:.2f}s TE_sw={summary['mean_te_switch_s']:.2f}s | "
        f"VRAM={pd['peak_vram_gib']} E={pd['telemetry']['total_energy_j']:.0f}J{q_str}",
        flush=True,
    )
    return row, full_vid


def main():
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    gate = _run_vae_precision_gate()
    results["vae_precision_gate"] = gate
    results["resolutions"] = {}

    for res_tag, h, w in (("480p", 480, 832), ("384p", 384, 672)):
        print(f"\n==================== STREAMING WORLD MODEL ({res_tag}: {w}x{h}, 5 chunks = 101f) ====================", flush=True)
        bf16_vae_ok = gate[res_tag]["go"]
        runs = []

        # 1. 1G BF16 Serial Baseline (also serves as exact 101-frame quality reference!)
        r_1g, ref_vid = _run_stream_config(
            "1G_bf16_serial",
            StreamingWorldConfig(
                model_path=WAN21_PATH, lora_path=WAN21_LORA, profile="bf16",
                te_mode="bf16", vae_dtype="fp32", pipelined_2g=False, height=h, width=w,
            ),
        )
        runs.append(r_1g)

        # 2. 2G BF16 Pipelined Baseline (equal-GPU reference!)
        r_2g_bf, _ = _run_stream_config(
            "2G_bf16_pipelined",
            StreamingWorldConfig(
                model_path=WAN21_PATH, lora_path=WAN21_LORA, profile="bf16",
                te_mode="bf16", vae_dtype="fp32", pipelined_2g=True, height=h, width=w,
            ),
            ref_video=ref_vid,
        )
        runs.append(r_2g_bf)

        # 3. 2G ZipOmni fp16+V3 + FP32 VAE (exact FP32 VAE)
        r_uf_fp32, vid_uf_fp32 = _run_stream_config(
            "2G_zipomni_fp16v3_fp32vae",
            StreamingWorldConfig(
                model_path=WAN21_PATH, lora_path=WAN21_LORA, profile="fp16+v3",
                te_mode="zipscale_fp8", vae_dtype="fp32", pipelined_2g=True, height=h, width=w,
            ),
            ref_video=ref_vid,
        )
        runs.append(r_uf_fp32)

        best_vid = vid_uf_fp32
        best_lbl = "2G_zipomni_fp16v3_fp32vae"
        if bf16_vae_ok:
            # 4. 2G ZipOmni fp16+V3 + BF16 VAE (Real-Time High-Fidelity!)
            r_uf_bf16, vid_uf_bf16 = _run_stream_config(
                "2G_zipomni_fp16v3_bf16vae",
                StreamingWorldConfig(
                    model_path=WAN21_PATH, lora_path=WAN21_LORA, profile="fp16+v3",
                    te_mode="zipscale_fp8", vae_dtype="bf16", pipelined_2g=True, height=h, width=w,
                ),
                ref_video=ref_vid,
            )
            runs.append(r_uf_bf16)
            best_vid = vid_uf_bf16
            best_lbl = "2G_zipomni_fp16v3_bf16vae"

            # 5. 2G ZipOmni balanced + BF16 VAE (Max-FPS Interactive!)
            r_bal_bf16, _ = _run_stream_config(
                "2G_zipomni_bal_bf16vae",
                StreamingWorldConfig(
                    model_path=WAN21_PATH, lora_path=WAN21_LORA, profile="balanced",
                    te_mode="zipscale_fp8", vae_dtype="bf16", pipelined_2g=True, height=h, width=w,
                ),
                ref_video=ref_vid,
            )
            runs.append(r_bal_bf16)

        if res_tag == "480p":
            strip_path = FIG_DIR / "world_stream_480p_strip.png"
            _save_visual_strip(ref_vid, best_vid, strip_path, "1G BF16 + FP32 VAE Ref", best_lbl)
            print(f"  Saved 6-frame visual inspection strip -> {strip_path}", flush=True)

        results["resolutions"][res_tag] = runs

    OUT_FILE.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Streaming World Model benchmark to {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
