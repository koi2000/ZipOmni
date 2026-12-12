"""Baseline 1: Stock PyTorch / HuggingFace BF16 monolithic sequential execution.

Supports:
  * ``single``      -- 1-GPU monolithic sequential (thinker -> talker -> vocoder)
  * ``layer_split`` -- 2-GPU naive uniform layer split (HF ``device_map="auto"`` style
                       sequential execution with naive ``.to()`` boundary copies, no
                       streaming overlap, no Zip compression, no ZipPower).
  * Both ``sdpa`` (default PyTorch SDPA/FA2) and ``eager`` attention backends.

CLI usage (always wrap with flock):
  flock /tmp/zipomni_gpu.lock /data/koi/h3/venv/bin/python baselines/baseline_hf_bf16.py \\
      --model Qwen2.5-Omni-3B --placement single --attn sdpa --prompt-ids text_decode_01,img_urban_01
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

from benchmarks.common import (  # noqa: E402
    FIXTURES,
    MODELS,
    Telemetry,
    peak_vram_gib,
    reset_peak_vram,
    save_result,
    save_trace_csv,
)
from zipomni.adapters.qwen_omni import QwenOmniAdapter  # noqa: E402


def load_fixture_prompts(prompt_ids: list[str] | None = None,
                         categories: list[str] | None = None) -> list[dict]:
    data = json.loads((FIXTURES / "omni_prompts.json").read_text())
    prompts = data["prompts"]
    if prompt_ids:
        wanted = set(prompt_ids)
        prompts = [p for p in prompts if p["id"] in wanted]
    if categories:
        cats = set(categories)
        prompts = [p for p in prompts if p["category"] in cats]
    return prompts


def prepare_from_fixture(ad: QwenOmniAdapter, p: dict, audio_output: bool | None = None) -> dict:
    if audio_output is None:
        audio_output = "audio" in p.get("output_modalities", ["text"])
    images = [p["image"]] if p.get("image") else ()
    audios = [p["audio"]] if p.get("audio") else ()
    videos = [p["video"]] if p.get("video") else ()
    return ad.prepare(
        text=p["user_text"],
        images=images,
        audios=audios,
        videos=videos,
        audio_output=audio_output and ad.enable_talker,
        use_audio_in_video=bool(p.get("use_audio_in_video", False)),
    )


def run_hf_bf16(
    model_path: str | Path,
    prompts: list[dict],
    placement: str = "single",
    attn_impl: str = "sdpa",
    enable_talker: bool = True,
    max_new_tokens: int | None = None,
    talker_max_new_tokens: int = 800,
    warmup: bool = True,
    seed: int = 0,
    trace_prefix: str | None = None,
    save_outputs_dir: Path | None = None,
) -> dict[str, Any]:
    """Run stock HF BF16 sequential baseline across ``prompts``."""
    model_path = Path(model_path)
    devices = [0] if placement == "single" else list(range(min(2, torch.cuda.device_count())))
    gc.collect()
    torch.cuda.empty_cache()
    reset_peak_vram()

    load_t0 = time.perf_counter()
    try:
        ad = QwenOmniAdapter(
            model_path=model_path,
            placement=placement,
            enable_talker=enable_talker,
            attn_implementation=attn_impl,
        ).load()
    except torch.cuda.OutOfMemoryError as e:
        return {
            "baseline": "hf_bf16",
            "model": model_path.name,
            "placement": placement,
            "attn_impl": attn_impl,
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
            ad.generate_sequential(
                w_inp,
                max_new_tokens=8,
                talker_max_new_tokens=64,
                return_audio=enable_talker,
                greedy=True,
                seed=seed,
            )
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
                out = ad.generate_sequential(
                    inp,
                    max_new_tokens=n_tok,
                    talker_max_new_tokens=talker_max_new_tokens,
                    return_audio=want_audio,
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
        "baseline": "hf_bf16",
        "model": model_path.name,
        "placement": placement,
        "attn_impl": attn_impl,
        "enable_talker": enable_talker,
        "status": "ok" if any(r["status"] == "ok" for r in records) else "failed",
        "load_s": load_s,
        "load_vram_gib": load_vram,
        "stage_dag": dag,
        "summary": summary,
        "records": records,
    }


def _aggregate(records: list[dict]) -> dict[str, Any]:
    ok = [r for r in records if r["status"] == "ok"]
    if not ok:
        return {"n_ok": 0, "n_total": len(records)}

    def avg(vals):
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None

    e2es = [r["metrics"]["e2e_s"] for r in ok]
    total_e2e = sum(e2es)
    total_gen = sum(r["metrics"].get("gen_tokens", 0) for r in ok)
    energies = [r["telemetry"].get("total_energy_j") for r in ok]
    clocks = [r["telemetry"].get("mean_sm_clock_mhz") for r in ok]
    pwrcaps = [r["telemetry"].get("sw_power_cap_pct") for r in ok]
    return {
        "n_ok": len(ok),
        "n_total": len(records),
        "mean_e2e_s": avg(e2es),
        "mean_ttft_s": avg([r["metrics"].get("ttft_s") for r in ok]),
        "mean_tpot_s": avg([r["metrics"].get("tpot_s") for r in ok]),
        "mean_ttfa_s": avg([r["metrics"].get("ttfa_s") for r in ok]),
        "mean_rtf": avg([r["metrics"].get("rtf") for r in ok]),
        "throughput_req_per_min": 60.0 * len(ok) / max(total_e2e, 1e-9),
        "throughput_tok_per_s": total_gen / max(total_e2e, 1e-9),
        "peak_vram_max_gib": max(r["peak_vram_max_gib"] for r in ok),
        "peak_vram_sum_gib": max(r["peak_vram_sum_gib"] for r in ok),
        "mean_energy_j_per_req": avg(energies),
        "mean_sm_clock_mhz": avg(clocks),
        "mean_sw_power_cap_pct": avg(pwrcaps),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-Omni-3B")
    ap.add_argument("--placement", default="single", choices=["single", "layer_split"])
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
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
    res = run_hf_bf16(
        MODELS / args.model,
        prompts,
        placement=args.placement,
        attn_impl=args.attn,
        enable_talker=not args.no_talker,
        max_new_tokens=args.max_new,
        talker_max_new_tokens=args.talker_max,
    )
    out = args.out or f"baselines/hf_bf16_{args.model}_{args.placement}_{args.attn}.json"
    p = save_result(out, res)
    print("Saved:", p, "summary:", json.dumps(res.get("summary"), indent=2))


if __name__ == "__main__":
    main()
