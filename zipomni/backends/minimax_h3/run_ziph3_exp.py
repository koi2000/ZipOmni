#!/usr/bin/env python3
"""Unified Experiment Runner & Quality Evaluator for MiniMax-H3 Acceleration (ZipTC + ZipMega + ZipPipe)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import av
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
H3_VENV = Path(os.environ.get("H3_VENV", "/data/koi/h3/venv"))
H3_SGLANG = os.environ.get("H3_SGLANG", str(H3_VENV / "bin" / "sglang"))
H3_MODEL = os.environ.get("H3_MODEL", "/data/koi/h3/weights/MiniMax-H3")
PLUGIN_DIR = str(REPO_ROOT / "plugin")
RESULTS_ROOT = Path(os.environ.get("ZIPH3_RUNS_DIR", str(REPO_ROOT / "runs")))

REF_MP4S = {
    "384p_2nfe": os.environ.get("H3_REF_384_2", "/data/koi/h3/profiling/dit_ab_raw3_20261127t054506z/outputs/raw3.mp4"),
    "768p_2nfe": os.environ.get("H3_REF_768_2", "/data/koi/h3/profiling/dit_ab_768p_raw_20261127t064205z/outputs/raw768.mp4"),
    "768p_8nfe": os.environ.get("H3_REF_768_8", str(RESULTS_ROOT / "ref8_1gpu_bf16" / "outputs" / "output.mp4")),
    "768p_20nfe": os.environ.get("H3_REF_768_20", "/data/koi/h3/profiling/prod768_20nfe_raw_20261127t070120z/outputs/raw20.mp4"),
    "768p_50nfe": os.environ.get("H3_REF_768_50", str(RESULTS_ROOT / "ref50_1gpu_bf16" / "outputs" / "output.mp4")),
}
ADALN_CACHE_DIR = Path(os.environ.get("ZIPH3_CACHE_DIR", str(REPO_ROOT / "caches")))

PROMPT = (
    "At night, while their owner sleeps in a bedroom, three cats march in loudly "
    "playing tiny brass instruments, then abruptly file out."
)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def decode_video_and_audio(path: str):
    c = av.open(path)
    frames = [fr.to_ndarray(format="rgb24") for fr in c.decode(video=0)]
    c.close()
    arr = np.stack(frames) if frames else None
    audio = None
    try:
        c = av.open(path)
        chunks = [fr.to_ndarray().reshape(-1) for fr in c.decode(audio=0)]
        c.close()
        if chunks:
            audio = np.concatenate(chunks)
    except Exception:
        audio = None
    return arr, audio


def ssim_frame(a: np.ndarray, b: np.ndarray) -> float:
    """Standard luminance/RGB global+windowed SSIM on uint8 frames [H, W, 3]."""
    # Convert to luminance Y in [0, 255] float64
    ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    # 8x8 block-averaged SSIM (fast, exact numpy implementation matching skimage within ~0.005)
    H, W = ya.shape
    H8, W8 = (H // 8) * 8, (W // 8) * 8
    ba = ya[:H8, :W8].reshape(H8 // 8, 8, W8 // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    bb = yb[:H8, :W8].reshape(H8 // 8, 8, W8 // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mu_a = ba.mean(axis=1)
    mu_b = bb.mean(axis=1)
    va = ba.var(axis=1)
    vb = bb.var(axis=1)
    cov = ((ba - mu_a[:, None]) * (bb - mu_b[:, None])).mean(axis=1)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2))
    return float(s.mean())


def evaluate_video_quality(cand_mp4: str, ref_mp4: str) -> dict:
    if not os.path.isfile(ref_mp4):
        return {"error": f"reference missing: {ref_mp4}"}
    sha_c = sha256_file(cand_mp4)
    sha_r = sha256_file(ref_mp4)
    arr_c, aud_c = decode_video_and_audio(cand_mp4)
    arr_r, aud_r = decode_video_and_audio(ref_mp4)
    res = {
        "cand_sha256": sha_c,
        "ref_sha256": sha_r,
        "mp4_bit_exact": sha_c == sha_r,
    }
    if arr_c is not None and arr_r is not None and arr_c.shape == arr_r.shape:
        diff = np.abs(arr_c.astype(np.int16) - arr_r.astype(np.int16))
        mse = float((diff.astype(np.float64) ** 2).mean())
        psnrs = []
        ssims = []
        for i in range(arr_c.shape[0]):
            fmse = float((diff[i].astype(np.float64) ** 2).mean())
            psnrs.append(float(10.0 * np.log10(255.0**2 / fmse)) if fmse > 0 else float("inf"))
            ssims.append(ssim_frame(arr_c[i], arr_r[i]))
        fin_psnrs = [p for p in psnrs if np.isfinite(p)]
        res["video"] = {
            "frames": int(arr_c.shape[0]),
            "shape": list(arr_c.shape[1:]),
            "pixel_identical": bool(diff.max() == 0),
            "max_abs_diff": int(diff.max()),
            "mean_abs_diff": round(float(diff.mean()), 4),
            "global_psnr_db": round(float(10.0 * np.log10(255.0**2 / mse)), 3) if mse > 0 else float("inf"),
            "mean_frame_psnr_db": round(float(np.mean(fin_psnrs)), 3) if fin_psnrs else float("inf"),
            "min_frame_psnr_db": round(float(np.min(fin_psnrs)), 3) if fin_psnrs else float("inf"),
            "mean_ssim": round(float(np.mean(ssims)), 4),
            "min_ssim": round(float(np.min(ssims)), 4),
        }
    if aud_c is not None and aud_r is not None and aud_c.shape == aud_r.shape:
        ad = np.abs(aud_c.astype(np.float64) - aud_r.astype(np.float64))
        res["audio"] = {
            "identical": bool(ad.max() == 0),
            "max_abs_diff": round(float(ad.max()), 6),
            "mean_abs_diff": round(float(ad.mean()), 6),
        }
    return res


def parse_stage_timings(log_text: str, perf_path: Path) -> dict:
    stages = {}
    if perf_path.is_file():
        try:
            pj = json.load(open(perf_path))
            # Extract per-stage timings from perf JSON
            if isinstance(pj, list) and pj:
                pj = pj[-1]
            if isinstance(pj, dict):
                for entry in pj.get("steps", []) or pj.get("stages", []) or pj.get("stage_metrics", []) or []:
                    name = entry.get("name") or entry.get("stage_name")
                    dur = entry.get("execution_time_ms") or entry.get("duration_ms")
                    if name and dur is not None:
                        stages[name] = round(float(dur) / 1000.0, 3)
                if "total_duration_ms" in pj:
                    stages["perf_total_s"] = round(float(pj["total_duration_ms"]) / 1000.0, 3)
                dsteps = [round(float(x["duration_ms"]) / 1000.0, 3) for x in pj.get("denoise_steps_ms", []) if "duration_ms" in x]
                if dsteps:
                    stages["denoise_steps_s"] = dsteps
                    stages["step0_s"] = dsteps[0]
                    stages["median_step_s"] = sorted(dsteps)[len(dsteps) // 2]
                    stages["min_step_s"] = min(dsteps)
                mc = pj.get("memory_checkpoints", {}).get("after_forward", {})
                if "peak_reserved_mb" in mc:
                    stages["peak_reserved_mb"] = round(float(mc["peak_reserved_mb"]), 1)
                if "peak_allocated_mb" in mc:
                    stages["peak_allocated_mb"] = round(float(mc["peak_allocated_mb"]), 1)
        except Exception:
            pass
    # Also parse stdout stage lines as fallback
    for pat, key in [
        (r"MiniMaxH3TextEncodingStage.*?([0-9.]+)\s*(?:s|sec)", "TextEncoding_s"),
        (r"MiniMaxH3DenoisingStage.*?([0-9.]+)\s*(?:s|sec)", "Denoising_s"),
        (r"MiniMaxH3DecodingStage.*?([0-9.]+)\s*(?:s|sec)", "Decoding_s"),
        (r"Pixel generation completed in\s*([0-9.]+)\s*s", "pixel_gen_s"),
        (r"Generated.*?in\s*([0-9.]+)\s*seconds", "total_gen_s"),
    ]:
        m = re.search(pat, log_text)
        if m:
            stages[key] = round(float(m.group(1)), 3)
    # Peak memory from log
    m_mem = re.findall(r"peak[^0-9]*([0-9.]+)\s*(?:MiB|MB|GiB|GB)", log_text, re.IGNORECASE)
    if m_mem:
        stages["log_peak_mem_mentions"] = m_mem[-3:]
    return stages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--short-edge", type=int, default=384, choices=[256, 384, 768])
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--gpus", default="0", help="CUDA_VISIBLE_DEVICES, e.g. '0' or '0,1'")
    ap.add_argument("--ring-degree", type=int, default=1)
    ap.add_argument("--adaln-online", action="store_true")
    ap.add_argument("--adaln-cache", action="store_true", help="Use prebuilt L0 exact AdaLN cache for --steps")
    ap.add_argument("--adaln-cache-path", default=None)
    ap.add_argument("--resident-layers", type=int, default=0)
    ap.add_argument("--residency-policy", default="leading", choices=["leading", "strided"])
    ap.add_argument("--residency-lifetime", default="forward", choices=["forward", "permanent"])
    ap.add_argument("--ziph3-gemm", default="off")
    ap.add_argument("--ziph3-attn", default="off")
    ap.add_argument("--ziph3-attn-anchor", type=int, default=0)
    ap.add_argument("--ziph3-vae", action="store_true")
    ap.add_argument("--ziph3-vae-mode", default="off", choices=["off", "ziptc", "zipscale_fp16", "raw_c16f"])
    ap.add_argument("--ziph3-zipfloat-te", action="store_true")
    ap.add_argument("--ziph3-te-mode", default="off", choices=["off", "int8", "int4"])
    ap.add_argument("--ziph3-fused-lora", action="store_true")
    ap.add_argument("--ziph3-sparse-shm", action="store_true")
    ap.add_argument("--ziph3-ring-v3", action="store_true")
    ap.add_argument("--ziph3-shm-ring", action="store_true")
    ap.add_argument("--ziph3-m-chunk", type=int, default=8192)
    ap.add_argument("--duration", type=float, default=4.0)
    ap.add_argument("--quality", default="exact", choices=["exact", "lossless", "high", "none"])
    ap.add_argument("--torch-compile", action="store_true")
    ap.add_argument("--regional-compile", action="store_true")
    ap.add_argument("--bcg", action="store_true", help="Enable SGLang Breakable CUDA Graph")
    ap.add_argument("--profile-out", default=None, help="Dump CUDA Event per-layer breakdown JSON on step 1")
    ap.add_argument("--nvml-out", default=None, help="Dump 40Hz NVML GPU telemetry JSON")
    ap.add_argument("--lora-path", default=None, help="Local LoRA directory or repo path")
    ap.add_argument("--lora-weight-name", default=None, help="LoRA safetensors filename inside --lora-path")
    ap.add_argument("--lora-alpha", type=int, default=None, help="Override LoRA alpha")
    ap.add_argument("--lora-scale", type=float, default=1.0, help="LoRA scale")
    ap.add_argument("--lora-merge-mode", default="auto", choices=["auto", "dynamic", "merge"])
    ap.add_argument("--flow-shift", type=float, default=12.0, help="Video flow shift")
    ap.add_argument("--audio-flow-shift", type=float, default=3.0, help="Audio flow shift")
    ap.add_argument("--pdd-heads", default=None, help="Path to SGLang PDD fused output heads safetensors")
    ap.add_argument("--ref-mp4", default=None, help="Explicit reference MP4 path for PSNR/SSIM/Audio evaluation")
    ap.add_argument("--dump-tensors-dir", default=None, help="Dump real H3 L0/12/25/38/49 & VAE tensors on step 1")
    ap.add_argument("--extra-flag", action="append", default=[])
    args = ap.parse_args()

    run_dir = RESULTS_ROOT / args.name
    out_dir = run_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / "output.mp4"
    perf_json = run_dir / "perf.json"
    cfg_json = run_dir / "config.json"
    log_path = run_dir / "run.log"
    sum_path = run_dir / "summary.json"
    # Never let a failed re-run inherit stale outputs from a previous run!
    for stale in (out_mp4, perf_json, sum_path):
        if stale.is_file():
            stale.unlink()

    num_gpus = len([x for x in args.gpus.split(",") if x.strip()])
    cfg = {
        "model_path": H3_MODEL,
        "model_variant": "fl2va",
        "attention_backend": "fa",
        "performance_mode": "memory",
        "layerwise_offload_components": ["dit", "text_encoder"],
        "dit_offload_prefetch_size": 1,
        "dit_layerwise_resident_layers": args.resident_layers,
        "dit_layerwise_residency_policy": args.residency_policy,
        "dit_layerwise_residency_lifetime": args.residency_lifetime,
        "enable_torch_compile": bool(args.torch_compile),
        "regional_compile": bool(args.regional_compile),
        "enable_breakable_cuda_graph": bool(args.bcg),
        "prompt": PROMPT,
        "task": "t2va",
        "conditions": [],
        "target": {"short_edge": args.short_edge, "aspect_ratio": "16:9", "duration_seconds": args.duration},
        "num_inference_steps": args.steps,
        "flow_shift": args.flow_shift,
        "audio_flow_shift": args.audio_flow_shift,
        "seed": 1101,
        "num_outputs_per_prompt": 1,
        "save_output": True,
    }
    if args.quality != "none":
        cfg["quality"] = args.quality
    cfg_json.write_text(json.dumps(cfg, indent=2))

    cli_extra = []
    if num_gpus > 1:
        cli_extra += ["--num-gpus", str(num_gpus)]
    if args.ring_degree > 1:
        cli_extra += ["--ring-degree", str(args.ring_degree), "--sp-degree", str(args.ring_degree)]
    if args.lora_path:
        cli_extra += ["--lora-path", str(args.lora_path), "--lora-scale", str(args.lora_scale), "--lora-merge-mode", args.lora_merge_mode]
        if args.lora_weight_name:
            cli_extra += ["--lora-weight-name", str(args.lora_weight_name)]
        if args.lora_alpha is not None:
            cli_extra += ["--lora-alpha", str(args.lora_alpha)]
    if args.adaln_cache_path:
        cli_extra += ["--minimax-h3-adaln-cache-path", str(args.adaln_cache_path)]
    elif args.adaln_cache:
        cpath = ADALN_CACHE_DIR / f"adaln_t2va_{args.steps}nfe.safetensors"
        if not cpath.is_file():
            raise FileNotFoundError(f"Prebuilt AdaLN cache missing: {cpath}")
        cli_extra += ["--minimax-h3-adaln-cache-path", str(cpath)]
    elif args.adaln_online:
        cli_extra += ["--minimax-h3-adaln-online", "--minimax-h3-adaln-plan-width", "2"]
    cli_extra += args.extra_flag

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpus
    env["SGLANG_DIFFUSION_SYNC_STAGE_PROFILING"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["HF_HOME"] = os.environ.get("HF_HOME", "/data/koi/h3/hf-cache")
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda-13.2")
    env["CUDA_HOME"] = cuda_home
    env["SGLANG_JIT_CACHE_DIR"] = os.environ.get("SGLANG_JIT_CACHE_DIR", "/data/koi/h3/jit-cache")
    env["TORCH_EXTENSIONS_DIR"] = os.environ.get("TORCH_EXTENSIONS_DIR", "/data/koi/h3/jit-cache/torch_ext")
    env["TRITON_CACHE_DIR"] = os.environ.get("TRITON_CACHE_DIR", "/data/koi/h3/jit-cache/triton")
    env["TORCHINDUCTOR_CACHE_DIR"] = os.environ.get("TORCHINDUCTOR_CACHE_DIR", "/data/koi/h3/jit-cache/inductor")
    env["XDG_CACHE_HOME"] = os.environ.get("XDG_CACHE_HOME", "/data/koi/h3/xdg-cache")
    env["TMPDIR"] = os.environ.get("TMPDIR", "/data/koi/h3/tmp")
    env["FLASHINFER_DISABLE_VERSION_CHECK"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PATH"] = f"{cuda_home}/bin:/data/koi/h3/bin:{env.get('PATH', '')}"
    if args.pdd_heads:
        env["SGLANG_DIFFUSION_MINIMAX_H3_PDD_HEADS"] = str(args.pdd_heads)

    # Inject zero-invasive plugin via PYTHONPATH
    vae_val = args.ziph3_vae_mode if args.ziph3_vae_mode != "off" else ("1" if args.ziph3_vae else "0")
    use_plugin = any([
        args.ziph3_gemm != "off",
        args.ziph3_attn != "off",
        vae_val != "0",
        args.ziph3_zipfloat_te,
        args.ziph3_te_mode != "off",
        args.ziph3_fused_lora,
        args.ziph3_sparse_shm,
        args.ziph3_ring_v3,
        args.ziph3_shm_ring,
        bool(args.profile_out),
        bool(args.dump_tensors_dir),
        bool(os.environ.get("ZIPH3_DUMP_TE_OUT", "").strip()),
    ])
    if use_plugin:
        env["PYTHONPATH"] = f"{PLUGIN_DIR}:{env.get('PYTHONPATH', '')}"
        env["ZIPH3_GEMM"] = args.ziph3_gemm
        env["ZIPH3_ATTN"] = args.ziph3_attn
        env["ZIPH3_ATTN_ANCHOR"] = str(args.ziph3_attn_anchor)
        env["ZIPH3_VAE"] = vae_val
        env["ZIPH3_ZIPFLOAT_TE"] = "1" if args.ziph3_zipfloat_te else "0"
        env["ZIPH3_TE_MODE"] = args.ziph3_te_mode
        env["ZIPH3_FUSED_LORA"] = "1" if args.ziph3_fused_lora else "0"
        env["ZIPH3_SPARSE_SHM"] = "1" if args.ziph3_sparse_shm else "0"
        env["ZIPH3_RING_V3"] = "1" if args.ziph3_ring_v3 else "0"
        env["ZIPH3_SHM_RING"] = "1" if args.ziph3_shm_ring else "0"
        env["ZIPH3_M_CHUNK"] = str(args.ziph3_m_chunk)
        env.setdefault("ZIPMP_V3_JIT_DIR", "/data2/koi/zipmp_v4_jit")
        env.setdefault("ZIPH3_BUILD_DIR", "/data2/koi/zipmp_v4_jit/build")
        if args.profile_out:
            env["ZIPH3_PROFILE"] = "1"
            env["ZIPH3_PROFILE_OUT"] = str(args.profile_out)
        if args.dump_tensors_dir:
            env["ZIPH3_DUMP_TENSORS_DIR"] = str(args.dump_tensors_dir)

    if num_gpus > 1:
        env.setdefault("NCCL_P2P_DISABLE", "1")

    H3_PY = os.environ.get("H3_PYTHON", str(H3_VENV / "bin" / "python"))
    cmd = [
        H3_PY, H3_SGLANG, "generate",
        "--model-path", H3_MODEL,
        "--config", str(cfg_json),
        "--perf-dump-path", str(perf_json),
        "--output-path", str(out_dir),
        "--output-file-name", "output.mp4",
        *cli_extra,
    ]
    print(f"[Run {args.name}] cmd={' '.join(cmd)}", flush=True)
    gpu_int_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    nvml_mon = None
    if args.nvml_out or os.environ.get("ZIPH3_NVML", "1") == "1":
        sys.path.insert(0, PLUGIN_DIR)
        from ziph3_nvml import NVMLTelemetryMonitor
        nvml_mon = NVMLTelemetryMonitor(gpu_int_ids, hz=40.0)
        nvml_mon.start()
    t0 = time.perf_counter()
    with open(log_path, "w") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    wall_s = round(time.perf_counter() - t0, 2)
    nvml_summary = nvml_mon.stop_and_summarize(args.nvml_out or (run_dir / "nvml_40hz.json")) if nvml_mon else None
    log_txt = log_path.read_text(errors="replace")
    print(f"[Run {args.name}] exit={proc.returncode}, total_proc_wall={wall_s}s", flush=True)

    summary = {
        "name": args.name,
        "args": vars(args),
        "returncode": proc.returncode,
        "proc_wall_s": wall_s,
        "stages": parse_stage_timings(log_txt, perf_json),
        "nvml": nvml_summary,
    }

    # Check if output mp4 exists (SGLang may save inside output_path or dir)
    mp4_file = out_mp4 if out_mp4.is_file() else None
    if mp4_file is None:
        cands = list(run_dir.glob("*.mp4"))
        if cands:
            mp4_file = cands[0]

    failed_in_log = ("Generation failed:" in log_txt) or ("Failed to generate output" in log_txt)
    eff_rc = proc.returncode if proc.returncode != 0 else (1 if (failed_in_log or mp4_file is None) else 0)
    summary["returncode"] = eff_rc

    ref_key = f"{args.short_edge}p_{args.steps}nfe"
    ref_path = args.ref_mp4 or REF_MP4S.get(ref_key)
    if mp4_file:
        summary["mp4"] = str(mp4_file)
        if ref_path and os.path.isfile(ref_path):
            summary["ref_mp4"] = str(ref_path)
            summary["quality"] = evaluate_video_quality(str(mp4_file), ref_path)
    if eff_rc != 0:
        summary["error_tail"] = log_txt[-2500:]

    sum_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    sys.exit(eff_rc)


if __name__ == "__main__":
    main()
