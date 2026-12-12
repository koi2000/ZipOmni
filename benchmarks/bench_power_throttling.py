#!/usr/bin/env python
"""ZipPower hardware characterization on 2x RTX 4090 (Exp P1-P4).

Run each experiment as its own short GPU-locked invocation:

  flock /tmp/zipomni_gpu.lock python benchmarks/bench_power_throttling.py p1
  flock /tmp/zipomni_gpu.lock python benchmarks/bench_power_throttling.py p2 --mix thinker
  flock /tmp/zipomni_gpu.lock python benchmarks/bench_power_throttling.py p3 --scenario lmhead
  flock /tmp/zipomni_gpu.lock python benchmarks/bench_power_throttling.py p4
  python benchmarks/bench_power_throttling.py merge      # CPU only

Raw results -> results/power/<exp>*.json, traces -> results/power_traces/*.csv,
merged -> results/power_characterization.json.  All numbers are measured; the
JSONs record shapes, backends and protocol.  Unprivileged: NVML is read-only.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from zipomni.power.telemetry import NVMLTelemetryMonitor  # noqa: E402
from zipomni.power.workloads import build_tasks, graphify, make_layer_stack  # noqa: E402
from zipomni.power.governor import (PowerAwareScheduler, FreqBalancedPP, calibrate_gpus,  # noqa: E402
                                    HeadroomGuard)
from zipomni.power.roofline import (PowerModel, fit_power_model, fit_tau_pmu, r2_mape,  # noqa: E402
                                    freq_balanced_split, pipeline_time)

RES = os.path.join(ROOT, "results", "power")
TRC = os.path.join(ROOT, "results", "power_traces")
os.makedirs(RES, exist_ok=True)
os.makedirs(TRC, exist_ok=True)


def save(name, obj):
    p = os.path.join(RES, name)
    obj.setdefault("meta", {}).update(env_meta())
    with open(p, "w") as f:
        json.dump(obj, f, indent=1)
    print("saved", p, flush=True)


def env_meta():
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "privileged_ops": "none (NVML read-only; no clock locks / power-limit writes)"}


def wait_cool(mon, gpus, temp=48, max_s=40):
    t0 = time.time()
    while time.time() - t0 < max_s:
        lat = mon.sample_once()
        if all(lat[g].temp_c <= temp for g in gpus):
            break
        time.sleep(1.0)
    return {g: mon.latest(g).temp_c for g in gpus}


def energy_now(mon):
    return mon._energy_now()


# ---------------------------------------------------------------------------
# P1: per-workload power / clock / binning characterization (both GPUs together)
# ---------------------------------------------------------------------------
def exp_p1(args):
    gpus = [0, 1]
    tasks = {}
    for g in gpus:
        with torch.cuda.device(g):
            ts = build_tasks(f"cuda:{g}")
            tasks[g] = {k: graphify(t, min_ms=2.0) for k, t in ts.items()}
    names = args.tasks.split(",") if args.tasks else list(tasks[0].keys())
    mon = NVMLTelemetryMonitor(devices=gpus, hz=args.hz)
    mon.start()
    out = {"protocol": {"duration_s": args.duration, "hz": args.hz, "cooldown_temp_c": args.cool,
                        "concurrent_gpus": gpus,
                        "note": "both GPUs run the identical CUDA-graph task concurrently; steady = last 5 s"},
           "workloads": {}}
    for name in names:
        t_cool = wait_cool(mon, gpus, args.cool)
        mon.mark(name)
        e0 = energy_now(mon)
        evs = {g: [] for g in gpus}
        t_start = time.perf_counter()
        while time.perf_counter() - t_start < args.duration:
            for g in gpus:
                with torch.cuda.device(g):
                    a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                    a.record()
                    for _ in range(4):
                        tasks[g][name].fn()
                    b.record()
                    evs[g].append((time.perf_counter() - t_start, a, b))
            for g in gpus:
                torch.cuda.synchronize(g)
        e1 = energy_now(mon)
        t_end_mark = mon.mark(f"{name}_end")
        w = {}
        for g in gpus:
            t = tasks[g][name]
            per = [(ts, a.elapsed_time(b) / 4) for ts, a, b in evs[g]]
            steady = [ms for ts, ms in per if ts >= args.duration - 5]
            first = [ms for ts, ms in per if ts <= 1.0]
            a0, _ = mon.marker_window(name)
            st_all = mon.stats(mon.window(g, a0, t_end_mark))
            st_ss = mon.stats(mon.window(g, t_end_mark - 5, t_end_mark))
            st_first = mon.stats(mon.window(g, a0, a0 + 1.0))
            calls = 4 * len(per)
            ej = (e1[g] - e0[g]) / 1000.0
            ss_ms = statistics.mean(steady)
            w[str(g)] = {
                "stage": t.stage, "power_class_assumed": t.power_class, "backend": t.backend,
                "reps_per_call": t.reps, "flops_per_call": t.flops, "bytes_per_call": t.bytes,
                "first_1s_ms_per_call": statistics.mean(first) if first else None,
                "steady_ms_per_call": ss_ms,
                "steady_tflops": t.flops / ss_ms / 1e9 if t.flops else None,
                "steady_gbps": t.bytes / ss_ms / 1e6 if t.bytes else None,
                "slowdown_first_to_steady_pct": 100 * (ss_ms / statistics.mean(first) - 1) if first else None,
                "energy_j": ej, "calls": calls,
                "j_per_call": ej / calls,
                "j_per_tflop": ej / (calls * t.flops / 1e12) if t.flops else None,
                "first_1s": {k: st_first.get(k) for k in ("mean_sm_clock_mhz", "mean_power_w", "max_temp_c")},
                "steady": {k: st_ss.get(k) for k in ("mean_sm_clock_mhz", "mean_power_w", "sw_power_cap_pct",
                                                      "thermal_slowdown_pct", "max_temp_c", "mean_util_gpu",
                                                      "mean_mem_clock_mhz")},
                "whole": {k: st_all.get(k) for k in ("mean_sm_clock_mhz", "mean_power_w", "sw_power_cap_pct",
                                                     "max_temp_c", "min_sm_clock_mhz", "max_sm_clock_mhz")},
                "start_temp_c": t_cool[g],
            }
        r0, r1 = w["0"]["steady_ms_per_call"], w["1"]["steady_ms_per_call"]
        w["binning"] = {"gpu1_speedup_pct": 100 * (r0 / r1 - 1),
                        "clock_skew_mhz": w["1"]["steady"]["mean_sm_clock_mhz"] - w["0"]["steady"]["mean_sm_clock_mhz"],
                        "power_skew_w": w["1"]["steady"]["mean_power_w"] - w["0"]["steady"]["mean_power_w"],
                        "temp_skew_c": w["1"]["steady"]["max_temp_c"] - w["0"]["steady"]["max_temp_c"]}
        measured_class = "HIGH_PWR" if (w["0"]["steady"]["sw_power_cap_pct"] or 0) > 50 or \
            (w["0"]["steady"]["mean_power_w"] or 0) > 400 else "LOW_PWR"
        w["measured_power_class"] = measured_class
        out["workloads"][name] = w
        print(f"{name:13s} g0 {w['0']['steady']['mean_sm_clock_mhz']:.0f}MHz {w['0']['steady']['mean_power_w']:.0f}W "
              f"cap{w['0']['steady']['sw_power_cap_pct']:.0f}% T{w['0']['steady']['max_temp_c']} | "
              f"g1 {w['1']['steady']['mean_sm_clock_mhz']:.0f}MHz {w['1']['steady']['mean_power_w']:.0f}W "
              f"cap{w['1']['steady']['sw_power_cap_pct']:.0f}% T{w['1']['steady']['max_temp_c']} | "
              f"skew {w['binning']['gpu1_speedup_pct']:+.2f}% slow {w['0']['slowdown_first_to_steady_pct']:+.1f}% "
              f"J/call {w['0']['j_per_call']:.3f} -> {measured_class}", flush=True)
    mon.stop()
    mon.export_csv(os.path.join(TRC, "p1_characterization.csv"))
    mon.export_json(os.path.join(TRC, "p1_characterization_trace.json"))
    # Energy-proportional precision: INT8 TC vs BF16 prefill
    W = out["workloads"]
    if "prefill_bf16" in W and "prefill_int8" in W:
        out["int8_vs_bf16"] = {
            g: {"speedup": W["prefill_bf16"][g]["steady_ms_per_call"] / W["prefill_bf16"][g]["reps_per_call"]
                / (W["prefill_int8"][g]["steady_ms_per_call"] / W["prefill_int8"][g]["reps_per_call"]),
                "j_per_tflop_bf16": W["prefill_bf16"][g]["j_per_tflop"],
                "j_per_tflop_int8": W["prefill_int8"][g]["j_per_tflop"],
                "energy_reduction_x": W["prefill_bf16"][g]["j_per_tflop"] / W["prefill_int8"][g]["j_per_tflop"]}
            for g in ("0", "1")}
    if "decode_bf16" in W and "decode_w8a16" in W:
        out["w8a16_vs_bf16_decode"] = {
            g: {"speedup": (W["decode_bf16"][g]["steady_ms_per_call"] / W["decode_bf16"][g]["reps_per_call"])
                / (W["decode_w8a16"][g]["steady_ms_per_call"] / W["decode_w8a16"][g]["reps_per_call"]),
                "energy_reduction_x": (W["decode_bf16"][g]["j_per_call"] / W["decode_bf16"][g]["reps_per_call"])
                / (W["decode_w8a16"][g]["j_per_call"] / W["decode_w8a16"][g]["reps_per_call"])}
            for g in ("0", "1")}
    # 3 s calibration probe (governor API) right after characterization
    cal = calibrate_gpus(gpus, duration_s=3.0)
    out["calibrate_gpus"] = cal.to_dict()
    save("p1_characterization.json", out)


# ---------------------------------------------------------------------------
# P2: Watt-balanced interleaving vs batch-first (same total work)
# ---------------------------------------------------------------------------
MIXES = {
    # name: (high task, steps per HIGH job, n HIGH jobs, [(low task, n streams)], low steps per stream)
    "thinker_bf16": ("prefill_bf16", 28, 40, [("decode_bf16", 4)], None),
    "thinker_zip": ("prefill_int8", 28, 100, [("decode_w8a16", 4)], None),
    "omni_av": ("dit_block", 10, 30, [("talker_step", 2), ("vocoder", 1), ("decode_bf16", 2)], None),
    "encoder_mix": ("attn_prefill", 24, 50, [("decode_bf16", 2), ("talker_step", 2)], None),
}


def exp_p2(args):
    dev = args.gpu
    gpus = [dev]
    torch.cuda.set_device(dev)
    ts = build_tasks(f"cuda:{dev}")
    mon = NVMLTelemetryMonitor(devices=gpus, hz=args.hz)
    mon.start()
    mixes = args.mix.split(",") if args.mix else list(MIXES)
    policies = [("batch_first", None), ("fifo", None), ("interleave", 200.0), ("interleave", 50.0),
                ("interleave", 20.0), ("interleave", 8.0), ("interleave", 4.0)]
    if args.adaptive:
        policies.append(("interleave_adaptive", 8.0))
    out = {"protocol": {"gpu": dev, "trials": args.trials, "hz": args.hz,
                        "note": "same total HIGH+LOW work per policy; CUDA-graph micro-steps on one stream; "
                                "ITL = GPU-event gap between consecutive LOW steps of the same stream; "
                                "policy order rotated per trial; cool-down to <= cool temp before each run"},
           "mixes": {}}
    for mix in mixes:
        hname, steps, njobs, lows, _ = MIXES[mix]
        H = graphify(ts[hname], reps=1)
        Ls = [(graphify(ts[ln], min_ms=1.0), ns) for ln, ns in lows]
        t_high = H.est_ms * steps * njobs
        # LOW total time ~= HIGH total time (balanced mix)
        low_round_ms = sum(L.est_ms * ns for L, ns in Ls)
        n_low_steps = max(1, int(round(t_high * args.low_ratio / low_round_ms)))
        mix_out = {"high": {"task": hname, "step_ms_ref": H.est_ms, "steps_per_job": steps, "jobs": njobs},
                   "low": [{"task": L.name, "streams": ns, "step_ms_ref": L.est_ms, "reps": L.reps}
                           for L, ns in Ls],
                   "low_steps_per_stream": n_low_steps, "est_high_ms": t_high,
                   "est_low_ms": n_low_steps * low_round_ms, "runs": []}
        print(f"[{mix}] HIGH {hname} {H.est_ms:.2f}ms x{steps}x{njobs} = {t_high:.0f} ms; LOW steps/stream {n_low_steps} "
              f"({n_low_steps * low_round_ms:.0f} ms)", flush=True)
        for trial in range(args.trials):
            order = policies[trial % len(policies):] + policies[:trial % len(policies)]
            for pol, chunk in order:
                wait_cool(mon, gpus, args.cool)
                adaptive = pol.endswith("adaptive")
                sched = PowerAwareScheduler(policy="interleave" if pol.startswith("interleave") else pol,
                                            chunk_budget_ms=chunk or 8.0,
                                            guard=HeadroomGuard(base_ms=chunk or 8.0) if adaptive else None,
                                            monitor=mon if adaptive else None)
                for j in range(njobs):
                    sched.submit_high(f"h{j}", [H.fn] * steps, H.est_ms, stage=H.stage)
                for li, (L, ns) in enumerate(Ls):
                    for s in range(ns):
                        sched.submit_low(f"{L.name}{li}_{s}", L.fn, n_low_steps, L.est_ms, stage=L.stage)
                torch.cuda.synchronize()
                label = f"{mix}|{pol}|{chunk}|{trial}"
                e0 = energy_now(mon)
                t0 = mon.mark(label)
                r = sched.run()
                t1 = mon.now()
                e1 = energy_now(mon)
                st = mon.stats(mon.window(dev, t0, t1))
                first_steps = [v for v in (r.get("low_first_step_ms") or {}).values() if v is not None]
                max_first = max(first_steps) if first_steps else 0.0
                mean_first = (sum(first_steps) / len(first_steps)) if first_steps else 0.0
                e_board = st.get("energy_j_trapezoid") or ((st.get("mean_power_w") or 0.0) * r["makespan_ms"] / 1000.0)
                r.update({"trial": trial, "policy_label": f"{pol}" + (f"_{int(chunk)}ms" if chunk else ""),
                          "chunk_ms": chunk,
                          "energy_j": e_board,
                          "energy_j_board": e_board,
                          "energy_j_hw_counter": (e1[dev] - e0[dev]) / 1000.0,
                          "low_first_step_mean_ms": mean_first,
                          "low_first_step_max_ms": max_first,
                          "max_low_stall_ms": max(max_first, r["itl_ms"]["max"] or 0.0),
                          "mean_sm_clock_mhz": st.get("mean_sm_clock_mhz"),
                          "busy_mean_sm_clock_mhz": st.get("busy_mean_sm_clock_mhz"),
                          "sw_power_cap_pct": st.get("sw_power_cap_pct"),
                          "mean_power_w": st.get("mean_power_w"), "max_temp_c": st.get("max_temp_c"),
                          "start_temp_c": mon.window(dev, t0 - 1.2, t0)[-1].temp_c if mon.window(dev, t0 - 1.2, t0) else None})
                r.pop("high_job_latency_ms", None)
                r.pop("low_first_step_ms", None)
                mix_out["runs"].append(r)
                print(f"  t{trial} {r['policy_label']:22s} makespan {r['makespan_ms']:8.1f} ms  clk {r['mean_sm_clock_mhz']:.0f}  "
                      f"cap {r['sw_power_cap_pct']:5.1f}%  E {r['energy_j']:7.1f} J  1stLow {r['low_first_step_max_ms']:6.1f} "
                      f"ITL p99 {r['itl_ms']['p99']:.2f}  highLat {r['mean_high_job_latency_ms']:.0f}", flush=True)
        # aggregate (median over trials)
        agg = {}
        for lab in sorted({r["policy_label"] for r in mix_out["runs"]}):
            rs = [r for r in mix_out["runs"] if r["policy_label"] == lab]
            med = lambda f: statistics.median([f(r) for r in rs])
            agg[lab] = {"makespan_ms": med(lambda r: r["makespan_ms"]),
                        "makespan_ms_all": [r["makespan_ms"] for r in rs],
                        "energy_j": med(lambda r: r["energy_j"]),
                        "energy_j_hw_counter": med(lambda r: r["energy_j_hw_counter"]),
                        "mean_sm_clock_mhz": med(lambda r: r["mean_sm_clock_mhz"]),
                        "sw_power_cap_pct": med(lambda r: r["sw_power_cap_pct"]),
                        "mean_power_w": med(lambda r: r["mean_power_w"]),
                        "low_first_step_max_ms": med(lambda r: r["low_first_step_max_ms"]),
                        "max_low_stall_ms": med(lambda r: r["max_low_stall_ms"]),
                        "itl_p50_ms": med(lambda r: r["itl_ms"]["p50"]),
                        "itl_p99_ms": med(lambda r: r["itl_ms"]["p99"]),
                        "itl_max_ms": med(lambda r: r["itl_ms"]["max"]),
                        "mean_high_job_latency_ms": med(lambda r: r["mean_high_job_latency_ms"])}
        bf = agg["batch_first"]
        for lab, a in agg.items():
            a["speedup_vs_batch_first"] = bf["makespan_ms"] / a["makespan_ms"]
            a["energy_ratio_vs_batch_first"] = a["energy_j"] / bf["energy_j"]
            a["clock_gain_mhz_vs_batch_first"] = a["mean_sm_clock_mhz"] - bf["mean_sm_clock_mhz"]
            a["itl_p99_ratio_vs_batch_first"] = a["itl_p99_ms"] / bf["itl_p99_ms"]
            a["low_stall_reduction_x"] = bf["max_low_stall_ms"] / max(1e-3, a["max_low_stall_ms"])
        mix_out["aggregate"] = agg
        out["mixes"][mix] = mix_out
    mon.stop()
    tag = args.tag or "_".join(mixes)
    mon.export_csv(os.path.join(TRC, f"p2_{tag}.csv"))
    out["markers"] = [{"t": m.t, "label": m.label} for m in mon.markers]
    save(f"p2_interleave_{tag}.json", out)


# ---------------------------------------------------------------------------
# P3: Freq-balanced asymmetric PP vs uniform PP (2 GPUs, micro-batch pipelining)
# ---------------------------------------------------------------------------
class TwoGPUPipe:
    """GPipe-style forward pipeline over P GPUs with per-GPU streams (single process).

    Layer weights are instantiated on *every* GPU (same seed) so the split can change
    online without re-loading; only layers assigned to a GPU run there.  Activations
    cross GPUs with async device-to-device copies (P2P=False -> staged by the driver).
    """

    def __init__(self, n_layers, tokens, hidden, ffn, gpus=(0, 1), extra_last=None, extra_first=None,
                 colocated=None):
        self.gpus = list(gpus)
        self.layers = {g: make_layer_stack(n_layers, f"cuda:{g}", tokens, hidden, ffn) for g in self.gpus}
        self.streams = {g: torch.cuda.Stream(device=g) for g in self.gpus}
        self.n_layers = n_layers
        self.tokens, self.hidden = tokens, hidden
        self.extra_last = extra_last      # dict g -> callable(x) (e.g. LM head) on last stage
        self.extra_first = extra_first
        self.colocated = colocated        # dict g -> callable() extra LOW work per micro-batch
        self.x = {g: torch.randn(tokens, hidden, device=f"cuda:{g}", dtype=torch.bfloat16) for g in self.gpus}

    def run(self, split, n_micro):
        P = len(self.gpus)
        bounds = [0]
        for s in split:
            bounds.append(bounds[-1] + s)
        ev_s = {g: [] for g in self.gpus}
        ev_e = {g: [] for g in self.gpus}
        start = {g: torch.cuda.Event(enable_timing=True) for g in self.gpus}
        for g in self.gpus:
            with torch.cuda.device(g):
                start[g].record(self.streams[g])
        prev_done = [None] * n_micro
        for mb in range(n_micro):
            act = None
            for si, g in enumerate(self.gpus):
                with torch.cuda.device(g), torch.cuda.stream(self.streams[g]):
                    if si == 0:
                        x = self.x[g]
                    else:
                        self.streams[g].wait_event(prev_done[mb])
                        act.record_stream(self.streams[g])
                        x = act.to(f"cuda:{g}", non_blocking=True)
                    es = torch.cuda.Event(enable_timing=True); es.record()
                    if si == 0 and self.extra_first and g in self.extra_first:
                        self.extra_first[g]()
                    for li in range(bounds[si], bounds[si + 1]):
                        x = self.layers[g][li](x)
                    if self.colocated and g in self.colocated:
                        self.colocated[g]()
                    if si == P - 1 and self.extra_last and g in self.extra_last:
                        self.extra_last[g](x)
                    ee = torch.cuda.Event(enable_timing=True); ee.record()
                    ev_s[g].append(es); ev_e[g].append(ee)
                    if si < P - 1:
                        d = torch.cuda.Event(); d.record()
                        prev_done[mb] = d
                        act = x
        for g in self.gpus:
            torch.cuda.synchronize(g)
        g0 = self.gpus[0]
        # cross-device timing: use per-device elapsed relative to each device's start event and
        # host-synchronised starts (recorded back-to-back), good to ~10s of us.
        busy = {g: sum(a.elapsed_time(b) for a, b in zip(ev_s[g], ev_e[g])) for g in self.gpus}
        stage_ms = {g: [a.elapsed_time(b) for a, b in zip(ev_s[g], ev_e[g])] for g in self.gpus}
        end_last = start[self.gpus[-1]].elapsed_time(ev_e[self.gpus[-1]][-1])
        makespan = end_last
        bubble = 1 - sum(busy.values()) / (P * makespan)
        return {"makespan_ms": makespan, "busy_ms": {str(g): busy[g] for g in self.gpus},
                "stage_ms_median": {str(g): statistics.median(stage_ms[g]) for g in self.gpus},
                "bubble_frac": bubble, "tokens_per_s": n_micro * self.tokens / (makespan / 1e3)}


SCENARIOS = {
    # name: n_layers, extras
    "homog32": dict(n_layers=32, lm_head=False, colocate=False, dit_colocate=False),
    "homog64": dict(n_layers=64, lm_head=False, colocate=False, dit_colocate=False),
    "lmhead48": dict(n_layers=48, lm_head=True, colocate=False, dit_colocate=False),
    "colocate48": dict(n_layers=48, lm_head=False, colocate=True, dit_colocate=False),
    # Realistic Omni hybrid PP: GPU1 co-hosts LM head + Talker + Token2Wav DiT + Vocoder
    "omni_hybrid48": dict(n_layers=48, lm_head=True, colocate=True, dit_colocate=True),
}


def exp_p3(args):
    import torch.nn.functional as F
    gpus = [0, 1]
    tokens, hidden, ffn = args.tokens, 3584, 18944
    scen = args.scenario.split(",") if args.scenario else list(SCENARIOS)
    out = {"protocol": {"tokens_per_microbatch": tokens, "hidden": hidden, "ffn": ffn, "n_micro": args.n_micro,
                        "reps": args.reps, "warm_s": args.warm,
                        "layer": "residual MLP block (up 3584->18944, GELU, down) BF16, Qwen2.5-Omni-7B dims",
                        "note": "weights replicated on both GPUs to allow online re-split; GPipe forward "
                                "schedule, per-GPU CUDA streams, D2D activation copy (P2P=False)"},
           "scenarios": {}}
    mon = NVMLTelemetryMonitor(devices=gpus, hz=args.hz)
    mon.start()
    cal = calibrate_gpus(gpus, duration_s=3.0, int8=False, monitor=mon)
    out["calibration"] = cal.to_dict()
    for sname in scen:
        cfg = SCENARIOS[sname]
        L = cfg["n_layers"]
        extra_last = None
        coloc = None
        if cfg["lm_head"]:
            # Qwen2.5-Omni-7B LM head (vocab 152064) on the last stage
            lmw = {g: (torch.randn(152064, hidden, device=f"cuda:{g}", dtype=torch.bfloat16) * 0.01)
                   for g in gpus}
            extra_last = {g: (lambda x, w=lmw[g]: x @ w.t()) for g in gpus}
        if cfg.get("colocate"):
            # GPU1 also hosts Talker+Vocoder (+ Token2Wav DiT if dit_colocate)
            with torch.cuda.device(1):
                tsk = build_tasks("cuda:1")
                tk = graphify(tsk["talker_step"], reps=6)
                vc = graphify(tsk["vocoder"], reps=8)
                dt = graphify(tsk["dit_block"], reps=3) if cfg.get("dit_colocate") else None
            if dt is not None:
                coloc = {1: (lambda tk=tk, vc=vc, dt=dt: (tk.fn(), vc.fn(), dt.fn()))}
            else:
                coloc = {1: (lambda tk=tk, vc=vc: (tk.fn(), vc.fn()))}
        pipe = TwoGPUPipe(L, tokens, hidden, ffn, gpus, extra_last=extra_last, colocated=coloc)
        # warm-up to thermal/power steady state with uniform split
        uni = FreqBalancedPP.uniform(L, 2)
        t_end = time.time() + args.warm
        while time.time() < t_end:
            pipe.run(uni, 4)
        res = {"n_layers": L, "configs": {}}

        def measure(split, label):
            rs = []
            t0 = mon.now()
            for _ in range(args.reps):
                rs.append(pipe.run(split, args.n_micro))
            t1 = mon.now()
            st = {str(g): mon.stats(mon.window(g, t0, t1)) for g in gpus}
            r = {"split": list(split),
                 "makespan_ms": statistics.median(x["makespan_ms"] for x in rs),
                 "tokens_per_s": statistics.median(x["tokens_per_s"] for x in rs),
                 "bubble_frac": statistics.median(x["bubble_frac"] for x in rs),
                 "stage_ms_median": {g: statistics.median(x["stage_ms_median"][g] for x in rs) for g in ("0", "1")},
                 "busy_ms": {g: statistics.median(x["busy_ms"][g] for x in rs) for g in ("0", "1")},
                 "gpu": {g: {k: st[g].get(k) for k in ("mean_sm_clock_mhz", "busy_mean_sm_clock_mhz",
                                                       "mean_power_w", "sw_power_cap_pct", "mean_util_gpu",
                                                       "max_temp_c")} for g in st}}
            sm = r["stage_ms_median"]
            r["stage_imbalance"] = max(sm.values()) / (sum(sm.values()) / 2)
            res["configs"][label] = r
            print(f"[{sname}] {label:18s} split {split} makespan {r['makespan_ms']:.1f} ms  tok/s {r['tokens_per_s']:.0f} "
                  f"bubble {100 * r['bubble_frac']:.1f}%  stage {sm['0']:.1f}/{sm['1']:.1f} ms  "
                  f"clk {r['gpu']['0']['mean_sm_clock_mhz']:.0f}/{r['gpu']['1']['mean_sm_clock_mhz']:.0f}", flush=True)
            return r

        r_u = measure(uni, "uniform")
        # Static Freq-Balanced from the 3 s calibration (binning/thermal only)
        st_split = freq_balanced_split(L, cal.pp_weights)
        r_s = measure(st_split, "freq_static") if st_split != uni else dict(r_u, note="same split as uniform")
        if st_split == uni:
            res["configs"]["freq_static"] = dict(r_u, note="calibrated weights give the uniform split")
        # Online EMA: observe stage times, re-split (ZipPower full)
        pp = FreqBalancedPP(L, cal.pp_weights, hysteresis=0.01)
        cur = list(pp.split)
        trace = []
        for it in range(args.online_iters):
            r = pipe.run(cur, args.n_micro)
            new = pp.observe([r["stage_ms_median"]["0"], r["stage_ms_median"]["1"]], cur)
            trace.append({"iter": it, "split": cur, "stage_ms": r["stage_ms_median"], "next": new})
            cur = new
        r_o = measure(cur, "freq_online_ema")
        r_o["online_trace"] = trace
        # exhaustive oracle around the chosen split (+-3 layers) for honesty
        best = None
        for d in range(-3, 4):
            sp = [cur[0] + d, L - cur[0] - d]
            if min(sp) < 1:
                continue
            rr = pipe.run(sp, args.n_micro)
            if best is None or rr["makespan_ms"] < best[1]:
                best = (sp, rr["makespan_ms"])
        res["oracle_neighbourhood_best"] = {"split": best[0], "makespan_ms": best[1]}
        res["gain"] = {
            "throughput_gain_online_vs_uniform_pct": 100 * (r_o["tokens_per_s"] / r_u["tokens_per_s"] - 1),
            "bubble_uniform_pct": 100 * r_u["bubble_frac"], "bubble_online_pct": 100 * r_o["bubble_frac"],
            "bubble_reduction_pts": 100 * (r_u["bubble_frac"] - r_o["bubble_frac"]),
            "throughput_gain_static_vs_uniform_pct": 100 * (res["configs"]["freq_static"]["tokens_per_s"] / r_u["tokens_per_s"] - 1),
        }
        out["scenarios"][sname] = res
        del pipe
        torch.cuda.empty_cache()
        for g in gpus:
            torch.cuda.synchronize(g)
    mon.stop()
    tag = args.tag or "_".join(scen)
    mon.export_csv(os.path.join(TRC, f"p3_{tag}.csv"))
    save(f"p3_pp_{tag}.json", out)


# ---------------------------------------------------------------------------
# P4: roofline data collection (duty-cycle sweep, chunk sweep, M* sweep) + fit
# ---------------------------------------------------------------------------
def run_square_wave(mon, dev, H, Lt, chunk_ms, duty, secs):
    """HIGH chunks of ~chunk_ms alternating with LOW of chunk_ms*(1-d)/d; returns HIGH-phase stats."""
    nh = max(1, int(round(chunk_ms / H.est_ms)))
    low_ms = chunk_ms * (1 - duty) / duty if duty < 1 else 0.0
    nl = int(round(low_ms / Lt.est_ms)) if Lt is not None else 0
    t0 = mon.now()
    evh = []
    tstart = time.perf_counter()
    k = 0
    while time.perf_counter() - tstart < secs:
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(nh):
            H.fn()
        b.record()
        for _ in range(nl):
            Lt.fn()
        evh.append((time.perf_counter() - tstart, a, b))
        k += 1
        if k % 8 == 0:
            torch.cuda.synchronize(dev)
    torch.cuda.synchronize(dev)
    t1 = mon.now()
    keep = [(a, b) for ts, a, b in evh if ts > secs * 0.4]
    hms = sum(a.elapsed_time(b) for a, b in keep) / (len(keep) * nh)
    st = mon.stats(mon.window(dev, t0 + 0.4 * (t1 - t0), t1))
    return {"chunk_ms": chunk_ms, "duty_target": duty, "n_high": nh, "n_low": nl,
            "high_ms_per_call": hms, "high_rate_rel": H.est_ms / hms,
            "clock_mhz": st["mean_sm_clock_mhz"], "power_w": st["mean_power_w"],
            "power_avg_w": None, "sw_power_cap_pct": st["sw_power_cap_pct"], "max_temp_c": st["max_temp_c"],
            "duty_measured": (nh * hms) / (nh * hms + nl * Lt.est_ms) if Lt is not None and nl else 1.0}


def exp_p4(args):
    dev = args.gpu
    torch.cuda.set_device(dev)
    ts = build_tasks(f"cuda:{dev}")
    G = {k: graphify(v, reps=1) for k, v in ts.items()}
    mon = NVMLTelemetryMonitor(devices=[dev], hz=args.hz)
    mon.start()
    out = {"protocol": {"gpu": dev, "secs_per_point": args.secs}, "duty_sweep": [], "chunk_sweep": [],
           "standalone": [], "mstar": {}}
    # 1) standalone steady points
    for name in ["prefill_bf16", "prefill_int8", "attn_prefill", "dit_block", "decode_bf16", "decode_w8a16",
                 "talker_step", "vocoder"]:
        wait_cool(mon, [dev], args.cool, max_s=20)
        r = run_square_wave(mon, dev, G[name], None, 20.0, 1.0, args.secs)
        r["task"] = name
        out["standalone"].append(r)
        print(f"standalone {name:13s} {r['clock_mhz']:.0f}MHz {r['power_w']:.0f}W cap {r['sw_power_cap_pct']:.0f}%", flush=True)
    # 2) duty sweep at sub-window chunk (4 ms)
    pairs = [("prefill_bf16", "decode_bf16"), ("prefill_int8", "decode_w8a16"), ("dit_block", "talker_step"),
             ("attn_prefill", "decode_bf16")]
    for hn, ln in pairs:
        for d in (0.3, 0.5, 0.7, 0.85):
            wait_cool(mon, [dev], args.cool, max_s=20)
            chunk = max(4.0, G[hn].est_ms)
            r = run_square_wave(mon, dev, G[hn], G[ln], chunk, d, args.secs)
            r.update({"high": hn, "low": ln})
            out["duty_sweep"].append(r)
            print(f"duty {hn}/{ln} d={d} (meas {r['duty_measured']:.2f}) {r['clock_mhz']:.0f}MHz {r['power_w']:.0f}W "
                  f"cap {r['sw_power_cap_pct']:.0f}% highrate {r['high_rate_rel']:.3f}", flush=True)
    # 3) chunk sweep (PMU window) at 50% duty
    for hn, ln in [("prefill_bf16", "decode_bf16"), ("prefill_int8", "decode_w8a16")]:
        for c in (2, 5, 10, 20, 50, 100, 200, 500, 1000):
            wait_cool(mon, [dev], args.cool, max_s=20)
            r = run_square_wave(mon, dev, G[hn], G[ln], float(c), 0.5, max(args.secs, 4 * c / 1000 * 2))
            r.update({"high": hn, "low": ln})
            out["chunk_sweep"].append(r)
            print(f"chunk {hn} c={c}ms {r['clock_mhz']:.0f}MHz cap {r['sw_power_cap_pct']:.0f}% highrate "
                  f"{r['high_rate_rel']:.3f}", flush=True)
    # 4) M* sweep: W8A16 GEMV vs INT8 TC (+online act quant) vs BF16, N=18944,K=3584
    from zipomni.power.workloads import w8a16_gemv, _quant_rows
    N, K = 18944, 3584
    w = torch.randn(N, K, device=f"cuda:{dev}", dtype=torch.bfloat16) * 0.02
    qw, sw = _quant_rows(w)
    qwt = qw.t()
    ms = {}
    for M in (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 512, 1024):
        x = torch.randn(M, K, device=f"cuda:{dev}", dtype=torch.bfloat16)

        def int8_path(x=x):
            xs = x.float().abs().amax(1, keepdim=True).clamp(min=1e-6) / 127
            xq = torch.round(x.float() / xs).to(torch.int8)
            if xq.shape[0] <= 16:   # cuBLASLt int8 requires M > 16
                xq = torch.nn.functional.pad(xq, (0, 0, 0, 17 - xq.shape[0]))
            return torch._int_mm(xq, qwt)
        fns = {"w8a16": lambda x=x: w8a16_gemv(x, qw, sw), "int8tc": int8_path, "bf16": lambda x=x: x @ w.t()}
        row = {}
        for k, fn in fns.items():
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(50):
                fn()
            b.record(); torch.cuda.synchronize()
            row[k] = a.elapsed_time(b) / 50
        ms[M] = row
        print(f"M={M} {row}", flush=True)
    meas_mstar = next((M for M, r in ms.items() if r["int8tc"] < r["w8a16"]), None)
    out["mstar"] = {"N": N, "K": K, "times_ms": ms, "measured_crossover_M": meas_mstar,
                    "note": "int8tc = torch absmax act-quant + torch._int_mm (cuBLASLt INT8 TC, M padded to 17 when "
                            "<= 16); w8a16 = Triton W8A16 GEMV (zipomni.power.workloads)"}
    mon.stop()
    mon.export_csv(os.path.join(TRC, "p4_roofline_sweeps.csv"))
    save("p4_roofline_raw.json", out)


def fit_p4(args):
    """CPU-only: fit PowerModel on training points, validate on held-out points."""
    raw = json.load(open(os.path.join(RES, "p4_roofline_raw.json")))
    pts_train, pts_test = [], []
    train_tasks = {"prefill_bf16", "decode_bf16", "decode_w8a16", "talker_step"}
    for r in raw["standalone"]:
        p = {"gpu": 0, "mix": {r["task"]: 1.0}, "clock_mhz": r["clock_mhz"], "power_w": r["power_w"],
             "label": f"standalone:{r['task']}"}
        (pts_train if r["task"] in train_tasks or r["task"] in ("prefill_int8", "dit_block", "attn_prefill", "vocoder")
         else pts_test).append(p)
    # all standalone points are needed to identify each task's activity; validation is on *mixes*
    for r in raw["duty_sweep"]:
        d = r["duty_measured"]
        p = {"gpu": 0, "mix": {r["high"]: d, r["low"]: 1 - d}, "clock_mhz": r["clock_mhz"],
             "power_w": r["power_w"], "label": f"duty:{r['high']}/{r['low']}@{r['duty_target']}"}
        # train on bf16 pair mixes only; INT8/DiT/attn mixes are held out
        (pts_train if r["high"] == "prefill_bf16" else pts_test).append(p)
    m = fit_power_model(pts_train)
    # tau fit from bf16 chunk sweep
    cs = [r for r in raw["chunk_sweep"] if r["high"] == "prefill_bf16"]
    cs.sort(key=lambda r: r["chunk_ms"])
    thr_avg = max(r["high_rate_rel"] for r in cs[:2])
    st = [r for r in raw["standalone"] if r["task"] == "prefill_bf16"][0]
    thr_cap = st["high_rate_rel"]
    m.tau_pmu_ms = fit_tau_pmu([r["chunk_ms"] for r in cs], [r["high_rate_rel"] for r in cs], thr_avg, thr_cap)
    # tau cross-check on int8 sweep
    cs8 = sorted([r for r in raw["chunk_sweep"] if r["high"] == "prefill_int8"], key=lambda r: r["chunk_ms"])
    st8 = [r for r in raw["standalone"] if r["task"] == "prefill_int8"][0]
    tau8 = fit_tau_pmu([r["chunk_ms"] for r in cs8], [r["high_rate_rel"] for r in cs8],
                       max(r["high_rate_rel"] for r in cs8[:2]), st8["high_rate_rel"])
    # validation: predict sustained clock for held-out mixes
    def pred_clock(p):
        return m.sustained_clock(p["mix"], p["gpu"])
    val = []
    for p in pts_test:
        val.append({"label": p["label"], "pred_clock_mhz": pred_clock(p), "meas_clock_mhz": p["clock_mhz"],
                    "pred_power_w": m.power_at(p["clock_mhz"], p["mix"]), "meas_power_w": p["power_w"]})
    trn = [{"label": p["label"], "pred_clock_mhz": pred_clock(p), "meas_clock_mhz": p["clock_mhz"],
            "pred_power_w": m.power_at(p["clock_mhz"], p["mix"]), "meas_power_w": p["power_w"]} for p in pts_train]
    r2c, mapec = r2_mape([v["pred_clock_mhz"] for v in val], [v["meas_clock_mhz"] for v in val])
    r2p, mapep = r2_mape([v["pred_power_w"] for v in val], [v["meas_power_w"] for v in val])
    r2ct, mapect = r2_mape([v["pred_clock_mhz"] for v in trn], [v["meas_clock_mhz"] for v in trn])
    # chunk-sweep prediction quality (phi model)
    chunk_pred = [{"chunk_ms": r["chunk_ms"], "meas": r["high_rate_rel"],
                   "pred": thr_avg + (thr_cap - thr_avg) * PowerModel.phi(r["chunk_ms"], m.tau_pmu_ms)} for r in cs]
    r2t, mapet = r2_mape([c["pred"] for c in chunk_pred], [c["meas"] for c in chunk_pred])
    # M* prediction vs measured
    ms = raw["mstar"]
    mm = PowerModel.from_dict(m.to_dict())
    pred_mstar = mm.crossover_M(ms["N"], ms["K"])
    out = {"model": m.to_dict(), "tau_pmu_ms_bf16": m.tau_pmu_ms, "tau_pmu_ms_int8_crosscheck": tau8,
           "validation_heldout_mixes": {"n": len(val), "clock_r2": r2c, "clock_mape_pct": mapec,
                                        "power_r2": r2p, "power_mape_pct": mapep, "points": val},
           "train_fit": {"n": len(trn), "clock_r2": r2ct, "clock_mape_pct": mapect, "points": trn},
           "pmu_window_fit": {"r2": r2t, "mape_pct": mapet, "points": chunk_pred,
                              "thr_rel_fully_averaged": thr_avg, "thr_rel_capped": thr_cap},
           "mstar": {"predicted": pred_mstar, "measured": ms["measured_crossover_M"]}}
    # interleave prediction vs P2 measurements (if present)
    p2v = []
    for f in sorted(glob.glob(os.path.join(RES, "p2_interleave_*.json"))):
        d = json.load(open(f))
        for mix, mo in d["mixes"].items():
            if len(mo["low"]) != 1:
                continue
            ag = mo["aggregate"]
            hn, ln = mo["high"]["task"], mo["low"][0]["task"]
            if hn not in m.activity_w or ln not in m.activity_w:
                continue
            fr = m.spec.f_ref_mhz
            # HIGH reference time measured at boost-calibration clock (est_ms in graph calibrate ~ cool)
            t_h = mo["est_high_ms"]
            t_l = mo["est_low_ms"]
            for lab in ("interleave_4ms", "interleave_8ms"):
                if lab not in ag:
                    continue
                pr = m.predict_interleave(hn, ln, t_h, t_l, chunk_ms=float(lab.split("_")[1][:-2]))
                p2v.append({"mix": mix, "policy": lab, "pred_speedup": pr["speedup"],
                            "meas_speedup": ag[lab]["speedup_vs_batch_first"],
                            "pred_clock_gain_mhz": pr["clock_gain_mhz"]})
    out["interleave_prediction_vs_p2"] = p2v
    save("p4_roofline_fit.json", out)
    with open(os.path.join(RES, "fitted_power_model.json"), "w") as f:
        json.dump(m.to_dict(), f, indent=1)
    print(json.dumps({k: out[k] for k in ("tau_pmu_ms_bf16", "tau_pmu_ms_int8_crosscheck", "mstar")}, indent=1))
    print("heldout clock R2 %.3f MAPE %.2f%% | power R2 %.3f MAPE %.2f%% | tau fit R2 %.3f" % (r2c, mapec, r2p, mapep, r2t))
    for v in p2v:
        print(v)


def merge(args):
    out = {"description": "ZipPower RTX 4090 power/clock characterization (Exp P1-P4). All values measured by "
                          "benchmarks/bench_power_throttling.py; raw JSON in results/power/, traces in "
                          "results/power_traces/.", "experiments": {}}
    for f in sorted(glob.glob(os.path.join(RES, "*.json"))):
        out["experiments"][os.path.basename(f)[:-5]] = json.load(open(f))
    p = os.path.join(ROOT, "results", "power_characterization.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=1)
    print("merged ->", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["p1", "p2", "p3", "p4", "fit", "merge"])
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--cool", type=float, default=50.0)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--mix", default="")
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--low_ratio", type=float, default=1.0)
    ap.add_argument("--adaptive", action="store_true")
    ap.add_argument("--scenario", default="")
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--n_micro", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warm", type=float, default=5.0)
    ap.add_argument("--online_iters", type=int, default=6)
    ap.add_argument("--secs", type=float, default=3.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    {"p1": exp_p1, "p2": exp_p2, "p3": exp_p3, "p4": exp_p4, "fit": fit_p4, "merge": merge}[a.exp](a)


if __name__ == "__main__":
    main()
