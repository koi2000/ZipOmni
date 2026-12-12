"""Unified ablation mode factory and runner for ZipOmni (Exp 1, Exp 4, Exp 5).

Defines the exact progressive ablation ladder:
  1. ``hf_bf16``         -- Stock HF BF16 sequential (single GPU or naive layer_split).
  2. ``disagg_bf16``     -- vLLM-Omni/SGLang-Omni style Disaggregated BF16 + streaming.
  3. ``zipfloat_only``   -- Lossless ZipFloat decode/PCIe compression (no INT8 TC prefill).
  4. ``ziptc_only``      -- ZipTC INT8 TC + W8A16 dual-regime (uniform PP, raw transfer, no ZipPower).
  5. ``zipomni_nopower`` -- ZipTC + ZipFloat (sensitive heads) + ZipPipe-SHM/ZipAct, uniform PP.
  6. ``zipomni``         -- Full ZipOmni: ZipTC + ZipFloat + ZipPipe-SHM/ZipAct + ZipPower
                            (Freq-Balanced PP + Watt-Balanced Interleaving).

Loads on CPU before applying precision when ``compress_on_cpu=True`` (automatically enabled
for models whose BF16 weights exceed single-GPU VRAM, such as ``Qwen3-Omni-30B-A3B-Instruct``).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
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
from zipomni.config import PrecisionPolicy, ZipOmniConfig  # noqa: E402


@dataclass(frozen=True)
class AblationSpec:
    name: str
    streaming: bool
    preset: str | None          # ZipOmniConfig.preset name, or None for BF16
    wire_codec: str             # "none" | "zipact" | "zipfloat"
    use_zip_connector: bool
    use_zippower: bool
    vocoder_chunk: int | None = 300
    vocoder_first_chunk: int | None = 32


ABLATION_MODES: dict[str, AblationSpec] = {
    "hf_bf16": AblationSpec(
        name="hf_bf16", streaming=False, preset="bf16", wire_codec="none",
        use_zip_connector=False, use_zippower=False, vocoder_chunk=None, vocoder_first_chunk=None,
    ),
    "disagg_bf16": AblationSpec(
        name="disagg_bf16", streaming=True, preset="bf16", wire_codec="none",
        use_zip_connector=False, use_zippower=False,
    ),
    "zipfloat_only": AblationSpec(
        name="zipfloat_only", streaming=True, preset="zipfloat_only", wire_codec="zipfloat",
        use_zip_connector=False, use_zippower=False,
    ),
    "ziptc_only": AblationSpec(
        name="ziptc_only", streaming=True, preset="ziptc_only", wire_codec="none",
        use_zip_connector=False, use_zippower=False,
    ),
    "zipomni_nopower": AblationSpec(
        name="zipomni_nopower", streaming=True, preset="zipomni_nopower", wire_codec="zipact",
        use_zip_connector=True, use_zippower=False,
    ),
    "zipomni": AblationSpec(
        name="zipomni", streaming=True, preset="zipomni", wire_codec="zipact",
        use_zip_connector=True, use_zippower=True,
    ),
}


def _make_connector(spec: AblationSpec):
    if not spec.use_zip_connector:
        return None
    try:
        from zipomni.runtime.connector import ZipConnector  # type: ignore

        conns: dict[tuple[str, str], Any] = {}

        def _transfer(t: torch.Tensor, dst: torch.device) -> torch.Tensor:
            if t.device == dst:
                return t
            key = (str(t.device), str(dst))
            if key not in conns:
                conns[key] = ZipConnector(str(t.device), str(dst), codec=spec.wire_codec)
            return conns[key].transfer(t)

        return _transfer
    except Exception:
        return None


def _compute_freq_balanced_split(n_layers: int, devices=(0, 1), fixed_cost=None) -> tuple[list[int], dict]:
    from zipomni.power.governor import ZipPowerGovernor

    gov = ZipPowerGovernor(devices=list(devices))
    cal = gov.calibrate_gpus(duration_s=2.0, int8=True)
    split = gov.pp_split(n_layers=n_layers, fixed_cost=fixed_cost)
    return split, cal.to_dict()


def build_adapter_for_mode(
    model_path: str | Path,
    mode: str,
    placement: str = "stage_pp",
    layer_split: list[int] | None = None,
    enable_talker: bool = True,
    compress_on_cpu: bool | None = None,
    stages_to_zip: tuple[str, ...] | None = None,
) -> tuple[QwenOmniAdapter, dict[str, Any]]:
    """Construct, compress (if applicable), and place a ``QwenOmniAdapter`` for ``mode``."""
    if mode not in ABLATION_MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {list(ABLATION_MODES)}")
    spec = ABLATION_MODES[mode]
    cfg = ZipOmniConfig.preset(spec.preset) if spec.preset else ZipOmniConfig.preset("bf16")
    model_path = Path(model_path)

    # Auto-detect models (> 14 GB on disk, e.g. 7B/30B) that should compress CPU->GPU layer-by-layer
    if compress_on_cpu is None:
        total_bytes = sum(p.stat().st_size for p in model_path.glob("*.safetensors"))
        compress_on_cpu = total_bytes > 14 * (1024**3) and cfg.precision.linear_mode != "bf16"

    meta: dict[str, Any] = {
        "mode": mode,
        "preset": spec.preset,
        "wire_codec": spec.wire_codec,
        "use_zip_connector": spec.use_zip_connector,
        "use_zippower": spec.use_zippower,
        "compress_on_cpu": compress_on_cpu,
    }

    connector = _make_connector(spec)
    meta["connector_active"] = connector is not None

    t0 = time.perf_counter()
    ad = QwenOmniAdapter(
        model_path=model_path,
        placement=placement,
        layer_split=layer_split,
        enable_talker=enable_talker,
        attn_implementation="sdpa",
        connector=connector,
        load_device="cpu" if compress_on_cpu else None,
    ).load()
    meta["load_s"] = time.perf_counter() - t0

    if spec.use_zippower and placement == "layer_split" and layer_split is None and torch.cuda.device_count() > 1:
        n_layers = len(ad.thinker.model.layers)
        # Account for LM head + co-located Talker/Vocoder on GPU 1
        fc = [0.0, 2.5] if enable_talker else [0.0, 1.0]
        split, cal_dict = _compute_freq_balanced_split(n_layers, fixed_cost=fc)
        layer_split = split
        meta["freq_balanced_split"] = split
        meta["calibration"] = cal_dict

    if cfg.precision.linear_mode != "bf16":
        t_zip = time.perf_counter()
        policy: PrecisionPolicy = cfg.precision
        rep = ad.apply_precision(policy, stages=stages_to_zip, layer_split=layer_split)
        meta["zipify_s"] = time.perf_counter() - t_zip
        meta["precision_report"] = rep
        if compress_on_cpu or layer_split is not None:
            ad.place(layer_split=layer_split)
    elif layer_split is not None:
        ad.place(layer_split=layer_split)

    return ad, meta


def run_ablation_mode(
    model_path: str | Path,
    mode: str,
    prompts: list[dict],
    placement: str = "stage_pp",
    layer_split: list[int] | None = None,
    enable_talker: bool = True,
    max_new_tokens: int | None = None,
    talker_max_new_tokens: int = 800,
    warmup: bool = True,
    seed: int = 0,
    trace_prefix: str | None = None,
    save_outputs_dir: Path | None = None,
) -> dict[str, Any]:
    """End-to-end execution of one ablation mode on ``prompts`` with NVML telemetry."""
    spec = ABLATION_MODES[mode]
    model_path = Path(model_path)
    n_gpu = torch.cuda.device_count()
    devices = [0] if placement == "single" else list(range(min(2, n_gpu)))

    gc.collect()
    torch.cuda.empty_cache()
    reset_peak_vram()

    try:
        ad, build_meta = build_adapter_for_mode(
            model_path=model_path,
            mode=mode,
            placement=placement,
            layer_split=layer_split,
            enable_talker=enable_talker,
        )
    except torch.cuda.OutOfMemoryError as e:
        return {
            "mode": mode,
            "model": model_path.name,
            "placement": placement,
            "status": "oom_on_load",
            "error": str(e),
            "peak_vram_gib": peak_vram_gib(),
        }

    load_vram = peak_vram_gib()
    dag = ad.stage_dag()

    use_stream = spec.streaming and enable_talker and placement == "stage_pp"
    if warmup and prompts:
        try:
            w_inp = prepare_from_fixture(ad, prompts[0], audio_output=enable_talker)
            if use_stream:
                ad.generate_streaming(
                    w_inp, max_new_tokens=8, talker_max_new_tokens=64, greedy=True, seed=seed,
                    vocoder_chunk=spec.vocoder_chunk, vocoder_first_chunk=spec.vocoder_first_chunk,
                )
            else:
                ad.generate_sequential(
                    w_inp, max_new_tokens=8, talker_max_new_tokens=64, return_audio=enable_talker,
                    greedy=True, seed=seed,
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
                if use_stream and want_audio:
                    out = ad.generate_streaming(
                        inp, max_new_tokens=n_tok, talker_max_new_tokens=talker_max_new_tokens,
                        greedy=True, seed=seed,
                        vocoder_chunk=spec.vocoder_chunk, vocoder_first_chunk=spec.vocoder_first_chunk,
                    )
                else:
                    out = ad.generate_sequential(
                        inp, max_new_tokens=n_tok, talker_max_new_tokens=talker_max_new_tokens,
                        return_audio=want_audio, greedy=True, seed=seed,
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
        "mode": mode,
        "model": model_path.name,
        "placement": placement,
        "build_meta": build_meta,
        "load_vram_gib": load_vram,
        "stage_dag": dag,
        "status": "ok" if any(r["status"] == "ok" for r in records) else "failed",
        "summary": summary,
        "records": records,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-Omni-3B")
    ap.add_argument("--mode", default="zipomni", choices=list(ABLATION_MODES))
    ap.add_argument("--placement", default="stage_pp", choices=["single", "stage_pp", "layer_split"])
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
    res = run_ablation_mode(
        MODELS / args.model,
        mode=args.mode,
        prompts=prompts,
        placement=args.placement,
        enable_talker=not args.no_talker,
        max_new_tokens=args.max_new,
        talker_max_new_tokens=args.talker_max,
    )
    out = args.out or f"baselines/ablation_{args.mode}_{args.model}_{args.placement}.json"
    p = save_result(out, res)
    print("Saved:", p, "summary:", json.dumps(res.get("summary"), indent=2))


if __name__ == "__main__":
    main()
