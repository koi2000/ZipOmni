"""Exp 5: Incremental Ablation Breakdown Waterfall.

Quantifies the exact incremental latency, throughput, VRAM, SM clock, and energy gain across:
  1. `hf_bf16`          (Baseline: stock BF16 sequential)
  2. `disagg_bf16`      (+ Stage-PP streaming overlap, BF16)
  3. `zipfloat_only`    (+ ZipFloat lossless decode/PCIe compression, no INT8 TC prefill)
  4. `ziptc_only`       (+ ZipTC INT8 TC + W8A16 dual-regime, uniform PP, raw transfer)
  5. `zipomni_nopower`  (+ ZipPipe-SHM & ZipAct connector + hybrid sensitive ZipFloat heads)
  6. `zipomni`          (+ ZipPower Watt-Balanced Interleaving + Freq-Balanced PP)

Evaluated across three distinct omni workload profiles:
  * Decode-Heavy  (`text_decode_01`: short prompt -> long text + speech)
  * Prefill-Heavy (`text_prefill_02`, `vid_synthetic_av_01`: heavy multimodal/long-ctx prefill)
  * Balanced Omni (`img_urban_01`, `aud_short_5s_01`: mixed vision/audio + text/speech)

Usage (wrap with flock):
  flock /tmp/zipomni_gpu.lock /data/koi/h3/venv/bin/python benchmarks/exp5_ablation.py \\
      --model Qwen2.5-Omni-7B
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from baselines.baseline_ablation_modes import ABLATION_MODES, run_ablation_mode  # noqa: E402
from baselines.baseline_hf_bf16 import _aggregate, load_fixture_prompts  # noqa: E402
from benchmarks.common import MODELS, Telemetry, cuda_sync_all, save_result  # noqa: E402
from benchmarks.exp2_pp_scaling import _make_layer_caller, _make_thinker_inputs, _run_prefill_timed  # noqa: E402
from zipomni.adapters.mp_stage_pp import MultiProcessStagePP  # noqa: E402
from zipomni.adapters.qwen_omni import QwenOmniAdapter  # noqa: E402
from zipomni.config import PPConfig, PrecisionPolicy  # noqa: E402

PROFILES = {
    "decode_heavy": ["text_decode_01"],
    "prefill_heavy": ["text_prefill_02", "vid_synthetic_av_01"],
    "balanced": ["img_urban_01", "aud_short_5s_01"],
}

DEFAULT_LADDER = [
    "hf_bf16",
    "disagg_bf16",
    "zipfloat_only",
    "ziptc_only",
    "zipomni_nopower",
    "zipomni",
]


def _profile_summary(records: list[dict], pids: list[str]) -> dict[str, Any]:
    sub = [r for r in records if r["prompt_id"] in pids and r["status"] == "ok"]
    if not sub:
        return {"n_ok": 0}

    def avg(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    return {
        "n_ok": len(sub),
        "mean_e2e_s": avg([r["metrics"]["e2e_s"] for r in sub]),
        "mean_ttft_s": avg([r["metrics"].get("ttft_s") for r in sub]),
        "mean_tpot_s": avg([r["metrics"].get("tpot_s") for r in sub]),
        "mean_ttfa_s": avg([r["metrics"].get("ttfa_s") for r in sub]),
        "mean_rtf": avg([r["metrics"].get("rtf") for r in sub]),
        "peak_vram_max_gib": max(r["peak_vram_max_gib"] for r in sub),
        "peak_vram_sum_gib": max(r["peak_vram_sum_gib"] for r in sub),
        "mean_energy_j": avg([r["telemetry"].get("total_energy_j") for r in sub]),
        "mean_sm_clock_mhz": avg([r["telemetry"].get("mean_sm_clock_mhz") for r in sub]),
        "mean_sw_power_cap_pct": avg([r["telemetry"].get("sw_power_cap_pct") for r in sub]),
    }


def _run_thinker_pp_waterfall(model_name: str, B: int = 4, S: int = 2048, iters: int = 4) -> dict[str, Any]:
    """Batched Thinker Layer-PP (B=4, S=2048) incremental ablation isolating each kernel/PP pillar."""
    from zipomni.runtime.pp_engine import ZipPPEngine

    model_path = MODELS / model_name
    rungs = [
        ("bf16_1gpu", "single", None, "none"),
        ("bf16_2gpu_pp", "pp", None, "none"),
        ("zipfloat_2gpu_pp", "pp", PrecisionPolicy(linear_mode="zipfloat", attn_mode="sdpa", moe_mode="zipfloat"), "none"),
        ("ziptc_raw_2gpu_pp", "pp", PrecisionPolicy(linear_mode="auto", attn_mode="auto", moe_mode="ziptc"), "none"),
        ("zipomni_zipact_2gpu_pp", "pp", PrecisionPolicy(linear_mode="auto", attn_mode="auto", moe_mode="ziptc"), "zipact"),
    ]
    out: dict[str, Any] = {"B": B, "S": S, "total_tokens": B * S, "rungs": {}}
    base_tps = None

    def _run_one_rung(name: str, kind: str, pol, codec: str) -> dict[str, Any]:
        gc.collect()
        cuda_sync_all()
        torch.cuda.empty_cache()
        ad = QwenOmniAdapter(
            model_path,
            placement="single" if kind == "single" else "layer_split",
            enable_talker=False,
            attn_implementation="sdpa",
            load_device="cpu" if kind == "pp" else None,
        ).load()
        layers = ad.thinker.model.layers
        devices = (0,) if kind == "single" else (0, 1)
        pp_engine = None
        if kind == "pp":
            if pol is not None:
                ad.apply_precision(pol, stages=("thinker",))
            ad.thinker.model.rotary_emb.to("cuda:0")
            pp_cfg = PPConfig(devices=("cuda:0", "cuda:1"), num_microbatches=min(B, 4),
                              schedule="1f1b", wire_codec=codec)
            pp_engine = ZipPPEngine(layers=layers, cfg=pp_cfg, transfer=None, layer_call=None)

        with torch.no_grad():
            x, pos_emb = _make_thinker_inputs(ad, B, S, torch.device("cuda:0"))
            lcall = _make_layer_caller(ad, pos_emb)
            if pp_engine is not None:
                pp_engine.layer_call = lcall
                res = _run_prefill_timed(lambda: pp_engine(x), warmup=1, iters=iters, devices=devices)
                pp_engine.layer_call = None
            else:
                def _seq():
                    h = x
                    for lyr in layers:
                        h = lcall(lyr, h)
                    return h
                res = _run_prefill_timed(_seq, warmup=1, iters=iters, devices=devices)

        tps = (B * S) / max(res["mean_s"], 1e-9)
        return {
            "status": "ok",
            "mean_s": res["mean_s"],
            "tok_per_s": tps,
            "peak_vram_gib": res["peak_vram_gib"],
            "peak_vram_max_gib": max(res["peak_vram_gib"]),
            "energy_j": res["telemetry"].get("total_energy_j"),
            "pp_stats": pp_engine.stats() if pp_engine is not None else None,
        }

    for name, kind, pol, codec in rungs:
        print(f"  [Thinker PP Waterfall] {name} (B={B}, S={S}, codec={codec})...", flush=True)
        try:
            rec = _run_one_rung(name, kind, pol, codec)
            if base_tps is None:
                base_tps = rec["tok_per_s"]
            rec["speedup_vs_bf16_1gpu"] = rec["tok_per_s"] / base_tps
            out["rungs"][name] = rec
            print(f"    -> {rec['mean_s']*1e3:.1f} ms ({rec['tok_per_s']:,.0f} tok/s, {rec['speedup_vs_bf16_1gpu']:.2f}x) vram={[round(v,2) for v in rec['peak_vram_gib']]}", flush=True)
        except Exception as e:
            out["rungs"][name] = {"status": "error", "error": repr(e)}
            print(f"    -> ERR {e!r}", flush=True)
        finally:
            gc.collect()
            cuda_sync_all()
            torch.cuda.empty_cache()

    return out


def _run_mp_ablation(
    model_path: Path,
    mode: str,
    prompts: list[dict],
    use_zipact: bool,
    max_new_tokens: int,
    talker_max_new_tokens: int,
    seed: int = 0,
) -> dict[str, Any]:
    runner = MultiProcessStagePP(
        model_path, mode=mode, use_zipact=use_zipact, vocoder_chunk=4096, vocoder_first_chunk=32,
    ).start()
    try:
        if prompts:
            runner.run_prompt(prompts[0], max_new_tokens=8, talker_max_new_tokens=64, want_audio=True, seed=seed)
        records = []
        for p in prompts:
            want_audio = "audio" in p.get("output_modalities", ["text", "audio"])
            with Telemetry(devices=[0, 1], hz=10.0) as tel:
                rec = runner.run_prompt(
                    p, max_new_tokens=max_new_tokens, talker_max_new_tokens=talker_max_new_tokens,
                    want_audio=want_audio, seed=seed,
                )
            rec["telemetry"] = tel.result
            rec["telemetry_backend"] = tel.kind
            records.append(rec)
    finally:
        runner.close()
    return {
        "mode": mode,
        "model": model_path.name,
        "placement": "stage_pp",
        "mp_stage_pp": True,
        "use_zipact": use_zipact,
        "status": "ok" if any(r["status"] == "ok" for r in records) else "failed",
        "summary": _aggregate(records),
        "records": records,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-Omni-7B")
    ap.add_argument("--modes", default=",".join(DEFAULT_LADDER))
    ap.add_argument("--placement", default="stage_pp", choices=["single", "stage_pp", "layer_split"])
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--talker-max", type=int, default=400)
    ap.add_argument("--mp-stage-pp", action="store_true",
                    help="Use GIL-free 2-process Stage-PP for all 2-GPU stage_pp rungs")
    ap.add_argument("--with-thinker-pp", action="store_true",
                    help="Also run batched Thinker Layer-PP (B=4, S=2048) waterfall")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    all_pids = [pid for pids in PROFILES.values() for pid in pids]
    prompts = load_fixture_prompts(all_pids)

    waterfall: dict[str, Any] = {
        "experiment": "exp5_ablation",
        "model": args.model,
        "placement": args.placement,
        "mp_stage_pp": bool(args.mp_stage_pp),
        "profiles": PROFILES,
        "steps": {},
    }

    for mode in modes:
        plc = "single" if mode == "hf_bf16" and args.model != "Qwen3-Omni-30B-A3B-Instruct" else args.placement
        use_mp = bool(args.mp_stage_pp and plc == "stage_pp" and mode != "hf_bf16"
                      and args.model.startswith("Qwen2.5-Omni"))
        print(f"\n=== Exp5 Ablation: {args.model} step={mode} placement={plc} mp={use_mp} ===", flush=True)
        if use_mp:
            spec = ABLATION_MODES[mode]
            res = _run_mp_ablation(
                MODELS / args.model,
                mode=mode,
                prompts=prompts,
                use_zipact=(spec.wire_codec == "zipact"),
                max_new_tokens=args.max_new,
                talker_max_new_tokens=args.talker_max,
                seed=args.seed,
            )
        else:
            res = run_ablation_mode(
                MODELS / args.model,
                mode=mode,
                prompts=prompts,
                placement=plc,
                max_new_tokens=args.max_new,
                talker_max_new_tokens=args.talker_max,
                seed=args.seed,
            )
        by_prof = {pname: _profile_summary(res.get("records", []), pids) for pname, pids in PROFILES.items()}
        waterfall["steps"][mode] = {
            "placement": plc,
            "status": res.get("status"),
            "overall": res.get("summary"),
            "by_profile": by_prof,
            "records": res.get("records", []),
        }
        print(f"  overall={res.get('summary')}", flush=True)

    # Compute exact speedups & VRAM savings vs hf_bf16
    base = waterfall["steps"].get("hf_bf16", {})
    if base.get("overall") and base["overall"].get("mean_e2e_s"):
        b_ov = base["overall"]
        b_all = b_ov["mean_e2e_s"]
        b_ttfa = b_ov.get("mean_ttfa_s")
        b_ttft = b_ov.get("mean_ttft_s")
        b_vram = b_ov.get("peak_vram_max_gib")
        for mode, st in waterfall["steps"].items():
            ov = st.get("overall") or {}
            if ov.get("mean_e2e_s"):
                ov["speedup_vs_hf_bf16"] = b_all / ov["mean_e2e_s"]
            if b_ttfa and ov.get("mean_ttfa_s"):
                ov["ttfa_speedup_vs_hf_bf16"] = b_ttfa / ov["mean_ttfa_s"]
            if b_ttft and ov.get("mean_ttft_s"):
                ov["ttft_speedup_vs_hf_bf16"] = b_ttft / ov["mean_ttft_s"]
            if b_vram and ov.get("peak_vram_max_gib"):
                ov["vram_saving_pct_vs_hf_bf16"] = (1.0 - ov["peak_vram_max_gib"] / b_vram) * 100.0
            for pname, psum in st.get("by_profile", {}).items():
                bp_d = base.get("by_profile", {}).get(pname, {})
                if bp_d.get("mean_e2e_s") and psum.get("mean_e2e_s"):
                    psum["speedup_vs_hf_bf16"] = bp_d["mean_e2e_s"] / psum["mean_e2e_s"]
                if bp_d.get("mean_ttfa_s") and psum.get("mean_ttfa_s"):
                    psum["ttfa_speedup_vs_hf_bf16"] = bp_d["mean_ttfa_s"] / psum["mean_ttfa_s"]
                if bp_d.get("mean_ttft_s") and psum.get("mean_ttft_s"):
                    psum["ttft_speedup_vs_hf_bf16"] = bp_d["mean_ttft_s"] / psum["mean_ttft_s"]

    if args.with_thinker_pp:
        print(f"\n=== Exp5 Thinker Layer-PP Waterfall ({args.model}, B=4, S=2048) ===", flush=True)
        waterfall["thinker_pp_waterfall"] = _run_thinker_pp_waterfall(args.model, B=4, S=2048, iters=4)

    out = args.out or f"exp5/ablation_{args.model}.json"
    p = save_result(out, waterfall)
    print("Saved:", p)


if __name__ == "__main__":
    main()
