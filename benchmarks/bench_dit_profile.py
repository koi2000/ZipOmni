#!/usr/bin/env python3
"""Phase 0 Multi-Resource Baseline Profiler for ZipOmni.

Captures cold-load vs steady-state wall time, per-stage breakdown (TEXT_ENCODER, DIT_GEN,
VAE_DECODE), 40 Hz NVML telemetry (power/energy/SM clock/SW_Power_Cap), peak VRAM, 6-plane
bottleneck classification, and saves canonical BF16 reference videos to ``results/unified/refs/``.

Covers:
  * Wan2.1-T2V-1.3B (480x832x81f): 20-NFE BF16, 20-NFE SageAttention 1.0.6, 4-Step CausVid BF16
  * Wan2.2-TI2V-5B  (704x1280x49f): 20-NFE BF16, 20-NFE SageAttention 1.0.6, 4-Step Turbo BF16
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("TORCH_HOME", "/data2/koi/omni_models/.torch_cache")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path("/data2/koi/worktrees/zipomni")
OUT_DIR = ROOT / "results" / "unified" / "phase0"
REF_DIR = ROOT / "results" / "unified" / "refs"
FIXTURES = ROOT / "benchmarks" / "fixtures" / "omni_prompts.json"

WAN_SPECS = {
    "wan21": {
        "name": "Wan2.1-T2V-1.3B",
        "model_path": "/data2/koi/omni_models/Wan2.1-T2V-1.3B-Diffusers",
        "lora_path": "/data2/koi/omni_models/loras/Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors",
        "height": 480,
        "width": 832,
        "num_frames": 81,
        "regular_nfe": 20,
        "regular_cfg": 5.0,
        "regular_shift": None,
        "distill_nfe": 4,
        "distill_cfg": 1.0,
        "distill_shift": 5.0,
    },
    "wan22": {
        "name": "Wan2.2-TI2V-5B",
        "model_path": "/data2/koi/omni_models/Wan2.2-TI2V-5B-Diffusers",
        "lora_path": "/data2/koi/omni_models/loras/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors",
        "height": 704,
        "width": 1280,
        "num_frames": 49,
        "regular_nfe": 20,
        "regular_cfg": 5.0,
        "regular_shift": None,
        "distill_nfe": 4,
        "distill_cfg": 1.0,
        "distill_shift": 5.0,
    },
}


def _load_dit_prompt(prompt_id: str = "dit_t2v_01") -> dict:
    d = json.loads(FIXTURES.read_text())
    for p in d["prompts"]:
        if p["id"] == prompt_id:
            return p
    raise KeyError(prompt_id)


def _sage1_attn_bshd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """SageAttention 1.0.6 INT8 QK + FP16 PV wrapper on `[B, S, H, D]` BF16 inputs."""
    from sageattention import sageattn

    orig_dtype = q.dtype
    # sageattn 1.0.6 expects [B, H, S, D] in fp16/bf16
    qh = q.transpose(1, 2).contiguous()
    kh = k.transpose(1, 2).contiguous()
    vh = v.transpose(1, 2).contiguous()
    oh = sageattn(qh, kh, vh, tensor_layout="HND", is_causal=False)
    return oh.transpose(1, 2).contiguous().to(orig_dtype)


def _estimate_dit_flops(transformer, seq_len: int, nfe: int, do_cfg: bool) -> float:
    """Approximate DiT GEMM + self-attention FLOPs across all blocks & steps."""
    n_blocks = len(transformer.blocks)
    d = transformer.config.num_attention_heads * transformer.config.attention_head_dim
    ffn = transformer.config.ffn_dim
    # Per block: 4*d*d (self-attn QKVO) + 4*d*d (cross-attn QKVO approx) + 2*d*ffn (FFN) -> 2*S*params
    gemm_flops_blk = 2.0 * seq_len * (4.0 * d * d + 2.0 * d * d + 2.0 * d * ffn)
    attn_flops_blk = 4.0 * seq_len * seq_len * d
    branches = 2.0 if do_cfg else 1.0
    return float(n_blocks * (gemm_flops_blk + attn_flops_blk) * branches * nfe)


@torch.no_grad()
def run_wan_case(
    model_key: str,
    variant: str,
    prompt_entry: dict,
    ref_frames: np.ndarray | None = None,
) -> tuple[dict, np.ndarray]:
    from zipomni.adapters.dit_video import WanDiTAdapter
    from zipomni.generation.lora_fusion import fuse_wan_lora
    from zipomni.profiling import ResourceProfileSession, video_quality_metrics

    spec = WAN_SPECS[model_key]
    is_distill = variant == "bf16_4step_distill"
    nfe = spec["distill_nfe"] if is_distill else spec["regular_nfe"]
    cfg = spec["distill_cfg"] if is_distill else spec["regular_cfg"]
    shift = spec["distill_shift"] if is_distill else spec["regular_shift"]

    t_cold = time.perf_counter()
    ad = WanDiTAdapter(
        model_path=spec["model_path"],
        mode="bf16",
        device="cuda:0",
        flow_shift=shift,
    ).load()

    lora_rep = None
    if is_distill:
        lora_rep = fuse_wan_lora(ad.transformer, spec["lora_path"], strength=1.0)
        print(f"  [lora_fuse] {model_key}: {lora_rep}", flush=True)

    if variant == "sage1_20nfe":
        n_patched = ad.attention_hook(_sage1_attn_bshd)
        print(f"  [sage1] patched {n_patched} self-attn layers (sageattention==1.0.6)", flush=True)

    cold_load_s = time.perf_counter() - t_cold

    # Warmup (2-step, same resolution/frames, excluded from steady-state)
    _ = ad.generate(
        prompt_entry["prompt"],
        prompt_entry["negative_prompt"],
        spec["height"],
        spec["width"],
        spec["num_frames"],
        nfe=2,
        guidance_scale=cfg,
        seed=prompt_entry["seed"],
    )
    torch.cuda.synchronize(0)

    # Steady-state multi-resource profiled run
    steps: list[float] = []
    with ResourceProfileSession(devices=(0,), hz=40.0) as prof:
        with prof.stage("TEXT_ENCODER", pcie_bytes=11.0e9 * 2.0):
            pe, npe = ad.encode_text(prompt_entry["prompt"], prompt_entry["negative_prompt"])
        # Estimate sequence length & DiT FLOPs for roofline classifier
        p_sz = ad.transformer.config.patch_size
        t_lat = 1 + (spec["num_frames"] - 1) // ad.pipe.vae_scale_factor_temporal
        h_lat = spec["height"] // ad.pipe.vae_scale_factor_spatial
        w_lat = spec["width"] // ad.pipe.vae_scale_factor_spatial
        seq_len = (t_lat // p_sz[0]) * (h_lat // p_sz[1]) * (w_lat // p_sz[2])
        dit_flops = _estimate_dit_flops(ad.transformer, seq_len, nfe, cfg > 1.0)
        with prof.stage("DIT_GEN", flops=dit_flops, precision_ceiling_tf=165.2):
            lat = ad.denoise(
                pe, npe,
                height=spec["height"], width=spec["width"],
                num_frames=spec["num_frames"], nfe=nfe,
                guidance_scale=cfg, seed=prompt_entry["seed"],
                step_times=steps,
            )
        with prof.stage("VAE_DECODE", pcie_bytes=2.0e9):
            frames = ad.decode(lat)

    prof_d = prof.to_dict()
    st_map = {s["name"]: s["wall_s"] for s in prof_d["stages"]}
    total_s = prof_d["total_wall_s"]
    stage_pct = {k: round(100.0 * v / max(1e-6, total_s), 1) for k, v in st_map.items()}

    qual = None
    if ref_frames is not None:
        qual = video_quality_metrics(ref_frames, frames, compute_lpips=True, lpips_stride=4)

    f_f = frames.astype(np.float32)
    rec = {
        "model_key": model_key,
        "model_name": spec["name"],
        "variant": variant,
        "num_gpus": 1,
        "protocol": {
            "height": spec["height"],
            "width": spec["width"],
            "num_frames": spec["num_frames"],
            "nfe": nfe,
            "guidance_scale": cfg,
            "flow_shift": shift,
            "seed": prompt_entry["seed"],
            "prompt_id": prompt_entry["id"],
            "seq_len": seq_len,
        },
        "cold_load_s": round(cold_load_s, 3),
        "steady_e2e_s": round(total_s, 3),
        "stage_s": st_map,
        "stage_pct": stage_pct,
        "step_ms_median": round(statistics.median(steps) * 1000.0, 2),
        "step_ms_mean": round(statistics.fmean(steps) * 1000.0, 2),
        "peak_vram_gib": prof_d["peak_vram_gib"],
        "telemetry": prof_d["telemetry"],
        "stages_detail": prof_d["stages"],
        "frame_stats": {
            "shape": list(frames.shape),
            "mean_u8": round(float(f_f.mean()), 2),
            "std_u8": round(float(f_f.std()), 2),
            "min_u8": int(frames.min()),
            "max_u8": int(frames.max()),
        },
        "lora_fuse": lora_rep,
        "quality_vs_bf16_ref": qual,
    }

    del ad, pe, npe, lat
    gc.collect()
    torch.cuda.empty_cache()
    return rec, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="wan21,wan22")
    ap.add_argument("--prompt-id", default="dit_t2v_01")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REF_DIR.mkdir(parents=True, exist_ok=True)
    prompt_entry = _load_dit_prompt(args.prompt_id)

    summary = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "runs": []}
    for mk in [x.strip() for x in args.targets.split(",") if x.strip()]:
        print(f"\n================ Phase 0 Baseline: {WAN_SPECS[mk]['name']} ================", flush=True)
        # 1. 20-NFE BF16 reference
        rec_bf16, ref_20 = run_wan_case(mk, "bf16_20nfe", prompt_entry, ref_frames=None)
        ref_path_20 = REF_DIR / f"{mk}_20nfe_bf16.npz"
        np.savez_compressed(ref_path_20, frames=ref_20)
        rec_bf16["ref_saved"] = str(ref_path_20)
        summary["runs"].append(rec_bf16)
        print(
            f"[{mk} bf16_20nfe] load={rec_bf16['cold_load_s']:.1f}s e2e={rec_bf16['steady_e2e_s']:.2f}s "
            f"stages={rec_bf16['stage_s']} ({rec_bf16['stage_pct']}) step={rec_bf16['step_ms_median']:.1f}ms "
            f"vram={rec_bf16['peak_vram_gib']} tel={rec_bf16['telemetry']}",
            flush=True,
        )

        # 2. 20-NFE SageAttention 1.0.6
        rec_sage, _ = run_wan_case(mk, "sage1_20nfe", prompt_entry, ref_frames=ref_20)
        summary["runs"].append(rec_sage)
        print(
            f"[{mk} sage1_20nfe] e2e={rec_sage['steady_e2e_s']:.2f}s dit={rec_sage['stage_s']['DIT_GEN']:.2f}s "
            f"step={rec_sage['step_ms_median']:.1f}ms qual={rec_sage['quality_vs_bf16_ref']}",
            flush=True,
        )

        # 3. 4-Step Distilled BF16 baseline
        rec_dist, ref_4 = run_wan_case(mk, "bf16_4step_distill", prompt_entry, ref_frames=None)
        ref_path_4 = REF_DIR / f"{mk}_4step_bf16.npz"
        np.savez_compressed(ref_path_4, frames=ref_4)
        rec_dist["ref_saved"] = str(ref_path_4)
        summary["runs"].append(rec_dist)
        print(
            f"[{mk} bf16_4step] e2e={rec_dist['steady_e2e_s']:.2f}s "
            f"stages={rec_dist['stage_s']} ({rec_dist['stage_pct']}) step={rec_dist['step_ms_median']:.1f}ms "
            f"stats={rec_dist['frame_stats']}",
            flush=True,
        )

        # Incremental save after each model
        out_json = OUT_DIR / "phase0_dit_baselines.json"
        out_json.write_text(json.dumps(summary, indent=2))
        print(f"[saved] {out_json}", flush=True)


if __name__ == "__main__":
    main()
