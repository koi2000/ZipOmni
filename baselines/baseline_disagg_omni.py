"""Baseline 2: vLLM-Omni / SGLang-Omni style Disaggregated BF16 + Uniform PP baseline.

Faithful disaggregated omni baseline isolating ZipOmni's unified Zip kernels,
ZipPipe-SHM+ZipAct connector, and ZipPower anti-throttling:
  * Same StageDAG decomposition (GPU0 = Encoders + Thinker, GPU1 = Talker + Vocoder,
    or uniform Layer-PP split across GPU0/GPU1) and chunked streaming hand-off
    (Thinker || Talker || Vocoder overlap for minimal TTFA/RTF).
  * Uncompressed BF16 weights (NO ZipLinear / ZipMoE / ZipAttention).
  * Naive uniform PP split (NO Freq-Balanced PP) and uncompressed host-staged /
    default ``.to()`` inter-GPU transfers (NO ZipPipe-SHM + ZipAct).
  * No ZipPower Watt-Balanced Interleaving or thermal/power headroom guard.

CLI usage (always wrap with flock):
  flock /tmp/zipomni_gpu.lock /data/koi/h3/venv/bin/python baselines/baseline_disagg_omni.py \\
      --model Qwen2.5-Omni-3B --placement stage_pp --vocoder-chunk 50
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

from baselines.baseline_hf_bf16 import _aggregate, load_fixture_prompts, prepare_from_fixture  # noqa: E402
from benchmarks.common import (  # noqa: E402
    MODELS,
    Telemetry,
    peak_vram_gib,
    reset_peak_vram,
    save_result,
    save_trace_csv,
)
from zipomni.adapters.qwen_omni import QwenOmniAdapter  # noqa: E402


def _naive_host_transfer(tensor: torch.Tensor, dst: torch.device) -> torch.Tensor:
    """Explicit uncompressed host-staged transfer (P2P=False naive baseline)."""
    if tensor.device == dst:
        return tensor
    return tensor.cpu().to(dst, non_blocking=False)


def run_disagg_omni(
    model_path: str | Path,
    prompts: list[dict],
    placement: str = "stage_pp",
    layer_split: list[int] | None = None,
    vocoder_chunk: int | None = 300,
    vocoder_first_chunk: int | None = 32,
    host_staged_transfer: bool = False,
    enable_talker: bool = True,
    max_new_tokens: int | None = None,
    talker_max_new_tokens: int = 800,
    warmup: bool = True,
    seed: int = 0,
    trace_prefix: str | None = None,
    save_outputs_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Disaggregated BF16 Omni baseline (vLLM-Omni / SGLang-Omni style)."""
    model_path = Path(model_path)
    n_gpu = torch.cuda.device_count()
    devices = list(range(min(2, n_gpu))) if placement != "single" else [0]
    gc.collect()
    torch.cuda.empty_cache()
    reset_peak_vram()

    connector = _naive_host_transfer if host_staged_transfer else None
    load_t0 = time.perf_counter()
    try:
        ad = QwenOmniAdapter(
            model_path=model_path,
            placement=placement,
            layer_split=layer_split,
            enable_talker=enable_talker,
            attn_implementation="sdpa",
            connector=connector,
        ).load()
    except torch.cuda.OutOfMemoryError as e:
        return {
            "baseline": "disagg_bf16",
            "model": model_path.name,
            "placement": placement,
            "status": "oom_on_load",
            "error": str(e),
            "peak_vram_gib": peak_vram_gib(),
        }
    load_s = time.perf_counter() - load_t0
    load_vram = peak_vram_gib()
    dag = ad.stage_dag()

    if warmup and prompts:
        try:
            w_inp = prepare_from_fixture(ad, prompts[0], audio_output=enable_talker)
            if enable_talker:
                ad.generate_streaming(
                    w_inp,
                    max_new_tokens=8,
                    talker_max_new_tokens=64,
                    greedy=True,
                    seed=seed,
                    vocoder_chunk=vocoder_chunk,
                    vocoder_first_chunk=vocoder_first_chunk,
                )
            else:
                ad.generate_sequential(w_inp, max_new_tokens=8, return_audio=False, greedy=True, seed=seed)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            pass

    records = []
    for p in prompts:
        want_audio = enable_talker and ("audio" in p.get("output_modalities", ["text", "audio"]))
        n_tok = max_new_tokens if max_new_tokens is not None else int(p.get("max_new_tokens", 128))
        reset_peak_vram()
        if ad.splitter:
            ad.splitter.transfer_s = 0.0
            ad.splitter.transfer_bytes = 0
        try:
            inp = prepare_from_fixture(ad, p, audio_output=want_audio)
            with Telemetry(devices=devices, hz=10.0) as tel:
                if want_audio:
                    out = ad.generate_streaming(
                        inp,
                        max_new_tokens=n_tok,
                        talker_max_new_tokens=talker_max_new_tokens,
                        greedy=True,
                        seed=seed,
                        vocoder_chunk=vocoder_chunk,
                        vocoder_first_chunk=vocoder_first_chunk,
                    )
                else:
                    out = ad.generate_sequential(
                        inp,
                        max_new_tokens=n_tok,
                        return_audio=False,
                        greedy=True,
                        seed=seed,
                    )
            vram = peak_vram_gib()
            rec: dict[str, Any] = {
                "prompt_id": p["id"],
                "category": p.get("category"),
                "workload_profile": p.get("workload_profile"),
                "status": "ok",
                "metrics": out.metrics,
                "text_preview": (out.text or "")[:200],
                "peak_vram_gib": vram,
                "peak_vram_max_gib": max(vram) if vram else 0.0,
                "peak_vram_sum_gib": sum(vram),
                "telemetry": tel.result,
                "telemetry_backend": tel.kind,
            }
            if ad.splitter:
                rec["transfer_s"] = ad.splitter.transfer_s
                rec["transfer_bytes"] = ad.splitter.transfer_bytes
            if trace_prefix:
                save_trace_csv(f"{trace_prefix}_{p['id']}.csv", tel.trace())
            if save_outputs_dir is not None:
                save_outputs_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"text_ids": out.text_ids, "text": out.text, "codes": out.codes, "waveform": out.waveform},
                    save_outputs_dir / f"{p['id']}.pt",
                )
            records.append(rec)
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            records.append({
                "prompt_id": p["id"],
                "category": p.get("category"),
                "status": "oom",
                "error": str(e),
                "peak_vram_gib": peak_vram_gib(),
            })

    summary = _aggregate(records)
    del ad
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "baseline": "disagg_bf16",
        "model": model_path.name,
        "placement": placement,
        "layer_split": layer_split,
        "vocoder_chunk": vocoder_chunk,
        "host_staged_transfer": host_staged_transfer,
        "status": "ok" if any(r["status"] == "ok" for r in records) else "failed",
        "load_s": load_s,
        "load_vram_gib": load_vram,
        "stage_dag": dag,
        "summary": summary,
        "records": records,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-Omni-3B")
    ap.add_argument("--placement", default="stage_pp", choices=["single", "stage_pp", "layer_split"])
    ap.add_argument("--vocoder-chunk", type=int, default=50)
    ap.add_argument("--vocoder-first-chunk", type=int, default=25)
    ap.add_argument("--host-staged", action="store_true")
    ap.add_argument("--prompt-ids", default="")
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--talker-max", type=int, default=800)
    ap.add_argument("--no-talker", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    pids = [x for x in args.prompt_ids.split(",") if x] or None
    cats = None if pids else [
        "text_only", "image_text_to_text_audio", "audio_text_to_text_audio", "video_audio_text_to_text_audio"
    ]
    prompts = load_fixture_prompts(pids, cats)
    res = run_disagg_omni(
        MODELS / args.model,
        prompts,
        placement=args.placement,
        vocoder_chunk=args.vocoder_chunk if args.vocoder_chunk > 0 else None,
        vocoder_first_chunk=args.vocoder_first_chunk if args.vocoder_first_chunk > 0 else None,
        host_staged_transfer=args.host_staged,
        enable_talker=not args.no_talker,
        max_new_tokens=args.max_new,
        talker_max_new_tokens=args.talker_max,
    )
    out = args.out or f"baselines/disagg_bf16_{args.model}_{args.placement}.json"
    p = save_result(out, res)
    print("Saved:", p, "summary:", json.dumps(res.get("summary"), indent=2))


if __name__ == "__main__":
    main()
