"""Exp 1: Multi-Model End-to-End Omni Serving Latency, Throughput, Memory & Power.

Evaluates:
  * Qwen2.5-Omni-3B  (5.54B dense omni: Enc -> Thinker -> Talker -> DiT + BigVGAN)
  * Qwen2.5-Omni-7B  (10.73B dense omni)
  * Qwen3-Omni-30B-A3B-Instruct (35.26B MoE omni — 65.7 GiB BF16 OOMs 2x4090 -> ZipOmni fits!)
  * MiniCPM-o-2_6    (8.68B second-vendor dense omni: SigLIP + Whisper + Qwen2-7.6B)
  * Plus integrates Wan2.1-T2V-1.3B (results/wan/*.json) and MiniMax-H3 (results/minimax_h3/*.json).

Supports incremental runs (per model / per mode) so baselines can run immediately and
ZipOmni modes merge into the same `results/exp1/` directory and `results/exp1_e2e_summary.json`.

Usage (wrap with flock):
  flock /tmp/zipomni_gpu.lock /data/koi/h3/venv/bin/python benchmarks/exp1_e2e_serving.py \\
      --models Qwen2.5-Omni-3B --modes hf_bf16,disagg_bf16
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from baselines.baseline_ablation_modes import run_ablation_mode  # noqa: E402
from baselines.baseline_disagg_omni import run_disagg_omni  # noqa: E402
from baselines.baseline_hf_bf16 import _aggregate, load_fixture_prompts, run_hf_bf16  # noqa: E402
from benchmarks.common import (  # noqa: E402
    MODELS,
    RESULTS,
    Telemetry,
    peak_vram_gib,
    reset_peak_vram,
    save_result,
    save_trace_csv,
)

# Representative 5-prompt omni evaluation suite covering all 4 input/output profiles
DEFAULT_OMNI_PROMPTS = [
    "text_decode_01",       # Text -> Text+Audio (decode-heavy)
    "text_prefill_02",      # Long Text -> Text (prefill-heavy)
    "img_urban_01",         # 1024x1024 Image+Text -> Text+Audio (balanced)
    "aud_short_5s_01",      # 5s Audio+Text -> Text+Audio (streaming audio)
    "vid_synthetic_av_01",  # 4s Video+Audio+Text -> Text+Audio (multimodal prefill+speech)
]

MINICPM_PROMPTS = [
    "text_decode_01",
    "text_prefill_02",
    "img_urban_01",
    "aud_short_5s_01",
]


def run_minicpm(
    mode: str,
    placement: str,
    prompts: list[dict],
    max_new_tokens: int | None = None,
    seed: int = 0,
    trace_prefix: str | None = None,
) -> dict[str, Any]:
    from zipomni.adapters.minicpm_omni import MiniCPMOmniAdapter
    from zipomni.config import ZipOmniConfig

    model_path = MODELS / "MiniCPM-o-2_6"
    devices = [0] if placement == "single" else list(range(min(2, torch.cuda.device_count())))
    gc.collect()
    torch.cuda.empty_cache()
    reset_peak_vram()

    t0 = time.perf_counter()
    try:
        ad = MiniCPMOmniAdapter(model_path, placement=placement).load()
        if mode != "hf_bf16":
            preset = "zipomni" if mode == "zipomni" else mode
            cfg = ZipOmniConfig.preset(preset)
            if cfg.precision.linear_mode != "bf16":
                ad.apply_precision(cfg.precision)
    except torch.cuda.OutOfMemoryError as e:
        return {
            "mode": mode, "model": "MiniCPM-o-2_6", "placement": placement,
            "status": "oom_on_load", "error": str(e), "peak_vram_gib": peak_vram_gib(),
        }
    load_s = time.perf_counter() - t0
    load_vram = peak_vram_gib()
    dag = ad.stage_dag()

    # Warmup
    try:
        ad.generate("Hello.", max_new_tokens=8, greedy=True, seed=seed)
        torch.cuda.synchronize()
    except Exception:
        pass

    records = []
    for p in prompts:
        n_tok = max_new_tokens if max_new_tokens is not None else int(p.get("max_new_tokens", 128))
        imgs = [p["image"]] if p.get("image") else ()
        auds = [p["audio"]] if p.get("audio") else ()
        reset_peak_vram()
        try:
            with Telemetry(devices=devices, hz=10.0) as tel:
                out = ad.generate(p["user_text"], images=imgs, audios=auds,
                                  max_new_tokens=n_tok, greedy=True, seed=seed)
            vram = peak_vram_gib()
            rec = {
                "prompt_id": p["id"], "category": p.get("category"),
                "workload_profile": p.get("workload_profile"), "status": "ok",
                "metrics": out.metrics, "text_preview": (out.text or "")[:200],
                "peak_vram_gib": vram,
                "peak_vram_max_gib": max(vram) if vram else 0.0,
                "peak_vram_sum_gib": sum(vram),
                "telemetry": tel.result, "telemetry_backend": tel.kind,
            }
            if trace_prefix:
                save_trace_csv(f"{trace_prefix}_{p['id']}.csv", tel.trace())
            records.append(rec)
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            records.append({"prompt_id": p["id"], "status": "oom", "error": str(e), "peak_vram_gib": peak_vram_gib()})

    summary = _aggregate(records)
    del ad
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "mode": mode, "model": "MiniCPM-o-2_6", "placement": placement,
        "status": "ok" if any(r["status"] == "ok" for r in records) else "failed",
        "load_s": load_s, "load_vram_gib": load_vram, "stage_dag": dag,
        "summary": summary, "records": records,
    }


def run_mp_stage_pp(
    model: str,
    mode: str,
    prompts: list[dict],
    max_new_tokens: int = 64,
    talker_max_new_tokens: int = 400,
    seed: int = 0,
    trace_prefix: str | None = None,
) -> dict[str, Any]:
    """GIL-free 2-process Stage-PP runner for Qwen2.5-Omni (GPU0=Enc+Thinker, GPU1=Talker+Vocoder)."""
    from zipomni.adapters.mp_stage_pp import MultiProcessStagePP

    use_zipact = mode not in ("bf16", "hf_bf16", "disagg_bf16")
    runner = MultiProcessStagePP(
        MODELS / model, mode=mode, use_zipact=use_zipact, vocoder_chunk=4096, vocoder_first_chunk=32,
    ).start()
    try:
        # Warmup
        if prompts:
            runner.run_prompt(prompts[0], max_new_tokens=8, talker_max_new_tokens=64, want_audio=True, seed=seed)

        records = []
        for p in prompts:
            want_audio = "audio" in p.get("output_modalities", ["text", "audio"])
            n_tok = max_new_tokens if max_new_tokens is not None else int(p.get("max_new_tokens", 128))
            with Telemetry(devices=[0, 1], hz=10.0) as tel:
                rec = runner.run_prompt(
                    p, max_new_tokens=n_tok, talker_max_new_tokens=talker_max_new_tokens,
                    want_audio=want_audio, seed=seed,
                )
            rec["telemetry"] = tel.result
            rec["telemetry_backend"] = tel.kind
            if trace_prefix:
                save_trace_csv(f"{trace_prefix}_{p['id']}.csv", tel.trace())
            records.append(rec)
    finally:
        runner.close()

    summary = _aggregate(records)
    return {
        "mode": mode,
        "model": model,
        "placement": "stage_pp",
        "mp_stage_pp": True,
        "use_zipact": use_zipact,
        "load_info": runner.load_info,
        "status": "ok" if any(r["status"] == "ok" for r in records) else "failed",
        "summary": summary,
        "records": records,
    }


def default_placement(model: str, mode: str) -> str:
    if model == "Qwen3-Omni-30B-A3B-Instruct":
        return "layer_split"
    if model == "MiniCPM-o-2_6":
        return "single" if mode == "hf_bf16" else "single"
    if mode == "hf_bf16":
        return "single"
    return "stage_pp"


def merge_exp1_summary() -> dict[str, Any]:
    """Merge all per-run JSONs in results/exp1/, plus Wan2.1 and MiniMax-H3, into results/exp1_e2e_summary.json."""
    out_dir = RESULTS / "exp1"
    runs = {}
    if out_dir.exists():
        for p in sorted(out_dir.glob("*.json")):
            d = json.loads(p.read_text())
            runs[p.stem] = {
                "file": str(p),
                "model": d.get("model"),
                "mode": d.get("mode") or d.get("baseline"),
                "placement": d.get("placement"),
                "status": d.get("status"),
                "load_vram_gib": d.get("load_vram_gib"),
                "summary": d.get("summary"),
                "error": d.get("error"),
            }
    wan_runs = {}
    wan_dir = RESULTS / "wan"
    if wan_dir.exists():
        for p in sorted(wan_dir.glob("*.json")):
            wan_runs[p.stem] = {"file": str(p), "data": json.loads(p.read_text())}
    h3_path = RESULTS / "minimax_h3" / "minimax_h3_summary.json"
    h3_ref = str(h3_path) if h3_path.exists() else None
    payload = {
        "experiment": "exp1_e2e_serving",
        "omni_runs": runs,
        "wan_files": list(wan_runs.keys()),
        "minimax_h3_summary_file": h3_ref,
    }
    save_result("exp1_e2e_summary.json", payload)
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="Qwen2.5-Omni-3B,Qwen2.5-Omni-7B")
    ap.add_argument("--modes", default="hf_bf16,disagg_bf16,zipomni")
    ap.add_argument("--placement", default="")
    ap.add_argument("--prompt-ids", default="")
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--talker-max", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-traces", action="store_true")
    ap.add_argument("--mp-stage-pp", action="store_true", help="Use GIL-free 2-process Stage-PP for Qwen2.5-Omni")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    if args.merge_only:
        s = merge_exp1_summary()
        print("Merged exp1 runs:", list(s["omni_runs"].keys()))
        return

    models = [x.strip() for x in args.models.split(",") if x.strip()]
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    pids = [x.strip() for x in args.prompt_ids.split(",") if x.strip()]

    for model in models:
        is_minicpm = model == "MiniCPM-o-2_6"
        use_pids = pids or (MINICPM_PROMPTS if is_minicpm else DEFAULT_OMNI_PROMPTS)
        prompts = load_fixture_prompts(use_pids)
        for mode in modes:
            placement = args.placement or default_placement(model, mode)
            tag = f"{model}__{mode}__{placement}"
            trace_prefix = f"traces/exp1_{tag}" if args.save_traces else None
            print(f"\n=== Exp1: {tag} ({len(prompts)} prompts) ===", flush=True)
            if is_minicpm:
                res = run_minicpm(mode, placement, prompts, max_new_tokens=args.max_new,
                                  seed=args.seed, trace_prefix=trace_prefix)
            elif args.mp_stage_pp and placement == "stage_pp" and model.startswith("Qwen2.5-Omni"):
                res = run_mp_stage_pp(
                    model, mode, prompts, max_new_tokens=args.max_new,
                    talker_max_new_tokens=args.talker_max, seed=args.seed, trace_prefix=trace_prefix,
                )
            elif mode == "hf_bf16":
                res = run_hf_bf16(
                    MODELS / model, prompts, placement=placement, attn_impl="sdpa",
                    max_new_tokens=args.max_new, talker_max_new_tokens=args.talker_max,
                    seed=args.seed, trace_prefix=trace_prefix,
                )
            elif mode == "disagg_bf16":
                res = run_disagg_omni(
                    MODELS / model, prompts, placement=placement,
                    max_new_tokens=args.max_new, talker_max_new_tokens=args.talker_max,
                    seed=args.seed, trace_prefix=trace_prefix,
                )
            else:
                res = run_ablation_mode(
                    MODELS / model, mode=mode, prompts=prompts, placement=placement,
                    max_new_tokens=args.max_new, talker_max_new_tokens=args.talker_max,
                    seed=args.seed, trace_prefix=trace_prefix,
                )
            p = save_result(f"exp1/{tag}.json", res)
            print(f"Saved {p}: status={res.get('status')} summary={res.get('summary')}", flush=True)

    merge_exp1_summary()


if __name__ == "__main__":
    main()
