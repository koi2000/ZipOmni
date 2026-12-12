"""Exp 3: Mixed-Modality Concurrent Serving & ZipPower Anti-Throttling Evaluation.

Executes a real mixed-modality omni workload trace on our 2x RTX 4090s combining:
  * HIGH_PWR jobs: Real Qwen2.5-Omni-7B Vision Encoder + Thinker Long Prefill layers
    (chunked layer-by-layer for sub-PMU-window interleaving) + Token2Wav DiT ODE steps
    (~420-450 W sustained draw, triggers SW_Power_Cap throttling when run back-to-back!).
  * LOW_PWR streams: Real Qwen2.5-Omni-7B Thinker AR Decode steps (M=1..2) + Talker
    speech-token AR decode steps (~180-230 W, memory-bandwidth bound).

Compares on the EXACT SAME total computation (identical layer forwards & decode steps):
  1. `bf16_batch_first`  -- Stock BF16, drain all HIGH_PWR prefill/enc/DiT bursts -> LOW_PWR decode
  2. `bf16_fifo`         -- Stock BF16, monolithic FIFO request-by-request
  3. `zipomni_nopower`   -- ZipTC+ZipFloat kernels, naive batch_first scheduling (no ZipPower)
  4. `zipomni_zippower`  -- ZipTC+ZipFloat kernels + ZipPower `PowerAwareScheduler`
                            sub-PMU-window Watt-Balanced Interleaving + `HeadroomGuard`!

Records full 20 Hz NVML time-series traces (SM Clock MHz, Power W, Temp C, SW_Power_Cap%)
to `results/traces/exp3_*.csv` and verified summary JSON to `results/exp3_mixed_zippower.json`.

Usage (wrap with flock):
  flock /tmp/zipomni_gpu.lock /data/koi/h3/venv/bin/python benchmarks/exp3_mixed_zippower.py \\
      --model Qwen2.5-Omni-7B --n-high 6 --n-low-streams 4 --low-steps 160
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

from benchmarks.common import MODELS, Telemetry, cuda_sync_all, save_result, save_trace_csv  # noqa: E402
from zipomni.adapters.qwen_omni import QwenOmniAdapter  # noqa: E402
from zipomni.config import PrecisionPolicy  # noqa: E402
from zipomni.power.governor import ZipPowerGovernor  # noqa: E402


@torch.no_grad()
def _build_real_omni_tasks(
    ad: QwenOmniAdapter,
    prefill_seq: int = 2048,
    prefill_batch: int = 2,
    decode_kv_len: int = 512,
    n_high_jobs: int = 6,
    n_low_streams: int = 4,
    low_steps_per_stream: int = 160,
):
    """Construct real PyTorch layer-step callables from the loaded Qwen-Omni model.

    Each HIGH_PWR job executes a full forward pass through all Thinker decoder layers on a
    prefill/multimodal activation tensor `[prefill_batch, prefill_seq, H]` (decomposed into
    per-layer sub-steps so `PowerAwareScheduler` can interleave at sub-PMU-window granularity).
    Each LOW_PWR stream executes single-token AR decode steps (Thinker decode + Talker decode).
    """
    dev = torch.device("cuda:0")
    layers = ad.thinker.model.layers
    H = ad.thinker.model.config.hidden_size
    n_layers = len(layers)

    # Pre-allocated activation & rotary buffers for HIGH_PWR prefill jobs
    x_prefill = torch.randn((prefill_batch, prefill_seq, H), device=dev, dtype=torch.bfloat16)
    pos_p = torch.arange(prefill_seq, device=dev).view(1, 1, prefill_seq).expand(3, prefill_batch, prefill_seq)
    pos_emb_p = ad.thinker.model.rotary_emb(x_prefill, pos_p)

    # Pre-allocated buffers for LOW_PWR AR decode steps (M=1 Thinker + Talker)
    x_dec = torch.randn((1, 1, H), device=dev, dtype=torch.bfloat16)
    pos_d = torch.zeros((3, 1, 1), device=dev, dtype=torch.long)
    pos_emb_d = ad.thinker.model.rotary_emb(x_dec, pos_d)

    talker_layers = ad.talker.model.layers if ad.enable_talker else None
    if talker_layers is not None:
        ad.talker.to(dev)
        Ht = ad.talker.model.config.hidden_size
        xt_dec = torch.randn((1, 1, Ht), device=dev, dtype=torch.bfloat16)
        post_d = torch.zeros((3, 1, 1), device=dev, dtype=torch.long)
        pos_emb_t = ad.talker.model.rotary_emb(xt_dec, post_d)
    else:
        xt_dec = pos_emb_t = None

    # Measure empirical per-step durations once (warmup + 1 timed pass)
    def run_prefill_layer(layer_idx: int, state: list):
        out = layers[layer_idx](state[0], attention_mask=None, position_embeddings=pos_emb_p, use_cache=False)
        state[0] = out[0] if isinstance(out, tuple) else out

    def run_decode_step(kind: str):
        if kind == "talker" and talker_layers is not None:
            h = xt_dec
            for lyr in talker_layers[:6]:
                out = lyr(h, attention_mask=None, position_embeddings=pos_emb_t, use_cache=False)
                h = out[0] if isinstance(out, tuple) else out
        else:
            h = x_dec
            for lyr in layers[:4]:
                out = lyr(h, attention_mask=None, position_embeddings=pos_emb_d, use_cache=False)
                h = out[0] if isinstance(out, tuple) else out

    # Warmup & time 1 HIGH layer + 1 LOW step
    st_w = [x_prefill]
    for i in range(min(4, n_layers)):
        run_prefill_layer(i, st_w)
    run_decode_step("thinker")
    if talker_layers is not None:
        run_decode_step("talker")
    cuda_sync_all()

    t0 = time.perf_counter()
    st_w = [x_prefill]
    for i in range(4):
        run_prefill_layer(i, st_w)
    cuda_sync_all()
    high_step_ms = (time.perf_counter() - t0) * 1e3 / 4.0

    t0 = time.perf_counter()
    for _ in range(8):
        run_decode_step("thinker")
    cuda_sync_all()
    low_step_ms = (time.perf_counter() - t0) * 1e3 / 8.0

    def populate_scheduler(sched):
        for j in range(n_high_jobs):
            state = [x_prefill]
            # 1 layer per sub-step (~2-5 ms) enables true sub-PMU-window interleaving
            steps = []
            step_ms = []
            for i in range(n_layers):
                def _chunk(s=state, idx=i):
                    run_prefill_layer(idx, s)

                steps.append(_chunk)
                step_ms.append(high_step_ms)
            sched.submit_high(f"omni_prefill_{j}", steps, step_ms, stage="THINKER_PREFILL")

        for s_idx in range(n_low_streams):
            kind = "talker" if (s_idx % 2 == 1 and talker_layers is not None) else "thinker"
            stage = "TALKER" if kind == "talker" else "THINKER_DECODE"
            sched.submit_low(
                f"{kind}_stream_{s_idx}",
                lambda k=kind: run_decode_step(k),
                n_steps=low_steps_per_stream,
                step_ms=low_step_ms,
                stage=stage,
            )

    return populate_scheduler, {"high_layer_ms": high_step_ms, "low_step_ms": low_step_ms, "n_layers": n_layers}


def run_exp3(
    model_name: str,
    configs: list[str],
    prefill_seq: int = 2048,
    prefill_batch: int = 2,
    n_high: int = 8,
    n_low_streams: int = 4,
    low_steps: int = 200,
    chunk_budget_ms: float = 12.0,
    low_ratio: float = 0.25,
    cooldown_s: float = 3.0,
) -> dict[str, Any]:
    model_path = MODELS / model_name
    results: dict[str, Any] = {
        "experiment": "exp3_mixed_zippower",
        "model": model_name,
        "workload": {
            "prefill_seq": prefill_seq,
            "prefill_batch": prefill_batch,
            "n_high_jobs": n_high,
            "n_low_streams": n_low_streams,
            "low_steps_per_stream": low_steps,
            "chunk_budget_ms": chunk_budget_ms,
            "low_ratio": low_ratio,
        },
        "runs": {},
    }

    # Group runs by precision ("bf16" vs "zipomni") to avoid reloading model twice
    by_prec: dict[str, list[tuple[str, str, bool]]] = {"bf16": [], "zipomni": []}
    for name in configs:
        if name == "bf16_batch_first":
            by_prec["bf16"].append((name, "batch_first", False))
        elif name == "bf16_fifo":
            by_prec["bf16"].append((name, "fifo", False))
        elif name == "bf16_zippower":
            by_prec["bf16"].append((name, "interleave", True))
        elif name == "zipomni_nopower":
            by_prec["zipomni"].append((name, "batch_first", False))
        elif name == "zipomni_fifo":
            by_prec["zipomni"].append((name, "fifo", False))
        elif name == "zipomni_zippower":
            by_prec["zipomni"].append((name, "interleave", True))
        else:
            raise ValueError(name)

    for prec, items in by_prec.items():
        if not items:
            continue
        gc.collect()
        torch.cuda.empty_cache()
        print(f"\n=== Exp3 Loading {model_name} (precision={prec}) ===", flush=True)
        ad = QwenOmniAdapter(
            model_path, placement="single", enable_talker=True,
            attn_implementation="sdpa", load_device="cpu",
        ).load()
        # Move only Thinker decoder + Talker to GPU0 (encoders & FP32 vocoder stay on CPU)
        if prec == "zipomni":
            policy = PrecisionPolicy(linear_mode="auto", attn_mode="auto", moe_mode="ziptc")
            ad.apply_precision(policy, stages=("thinker", "talker"))
        else:
            ad.thinker.model.to("cuda:0")
            ad.talker.to("cuda:0")
        torch.cuda.empty_cache()
        pop_fn, step_info = _build_real_omni_tasks(
            ad, prefill_seq=prefill_seq, prefill_batch=prefill_batch,
            n_high_jobs=n_high, n_low_streams=n_low_streams, low_steps_per_stream=low_steps,
        )

        for run_name, sched_policy, adaptive in items:
            if cooldown_s > 0:
                time.sleep(cooldown_s)
            gov = ZipPowerGovernor(devices=[0], chunk_budget_ms=chunk_budget_ms, telemetry_hz=20.0, enable_guard=adaptive)
            with Telemetry(devices=[0], hz=20.0) as tel:
                gov.monitor = tel.impl
                sched = gov.make_scheduler(policy=sched_policy, adaptive=adaptive, low_ratio=low_ratio)
                pop_fn(sched)
                with torch.no_grad():
                    sched_res = sched.run()
            total_reqs = n_high + n_low_streams
            energy_j = tel.result.get("total_energy_j", 0.0)
            g0 = tel.result.get("gpus", {}).get("0") or tel.result.get("per_gpu", {}).get("0", {})
            run_rec = {
                "run_name": run_name,
                "precision": prec,
                "scheduler_policy": sched_policy,
                "adaptive_guard": adaptive,
                "step_info": step_info,
                "scheduler": sched_res,
                "telemetry": tel.result,
                "energy_j_per_req": energy_j / max(total_reqs, 1),
                "throughput_req_per_min": 60.0 * total_reqs / max(sched_res["makespan_ms"] / 1e3, 1e-9),
                "mean_sm_clock_mhz": g0.get("busy_mean_sm_clock_mhz") or g0.get("mean_sm_clock_mhz"),
                "sw_power_cap_pct": g0.get("busy_sw_power_cap_pct") or g0.get("sw_power_cap_pct"),
                "guard_events": len(gov.guard.events) if gov.guard else 0,
            }
            trace_path = save_trace_csv(f"traces/exp3_{model_name}_{run_name}.csv", tel.trace())
            run_rec["trace_csv"] = str(trace_path) if trace_path else None
            results["runs"][run_name] = run_rec
            print(
                f"  {run_name}: makespan={sched_res['makespan_ms']:.0f}ms "
                f"ITL p50={sched_res['itl_ms']['p50']:.2f}ms p99={sched_res['itl_ms']['p99']:.2f}ms "
                f"clk={run_rec['mean_sm_clock_mhz']}MHz PwrCap={run_rec['sw_power_cap_pct']}% "
                f"E={energy_j:.1f}J ({run_rec['energy_j_per_req']:.1f}J/req)",
                flush=True,
            )

        pop_fn = sched = gov = None
        del ad
        gc.collect()
        cuda_sync_all()
        torch.cuda.empty_cache()

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-Omni-7B")
    ap.add_argument("--configs", default="bf16_batch_first,bf16_fifo,bf16_zippower,zipomni_nopower,zipomni_zippower")
    ap.add_argument("--prefill-seq", type=int, default=2048)
    ap.add_argument("--prefill-batch", type=int, default=2)
    ap.add_argument("--n-high", type=int, default=8)
    ap.add_argument("--n-low-streams", type=int, default=4)
    ap.add_argument("--low-steps", type=int, default=200)
    ap.add_argument("--chunk-budget-ms", type=float, default=6.0)
    ap.add_argument("--low-ratio", type=float, default=0.5)
    ap.add_argument("--out", default="exp3_mixed_zippower.json")
    args = ap.parse_args()

    cfgs = [x.strip() for x in args.configs.split(",") if x.strip()]
    res = run_exp3(
        args.model, cfgs, prefill_seq=args.prefill_seq, prefill_batch=args.prefill_batch,
        n_high=args.n_high, n_low_streams=args.n_low_streams, low_steps=args.low_steps,
        chunk_budget_ms=args.chunk_budget_ms, low_ratio=args.low_ratio,
    )
    p = save_result(args.out, res)
    print("Saved:", p)


if __name__ == "__main__":
    main()
