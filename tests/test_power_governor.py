"""Tests for zipomni.power (telemetry, roofline, governor).

CPU-only logic tests always run; GPU tests are skipped without CUDA/NVML.
Run GPU tests under the shared lock:
    flock /tmp/zipomni_gpu.lock python -m pytest tests/test_power_governor.py -q
"""
import math
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zipomni.power import (PowerModel, freq_balanced_split, pipeline_time, FreqBalancedPP,  # noqa: E402
                           PowerAwareScheduler, HeadroomGuard, classify_stage, decode_throttle,
                           HIGH_PWR, LOW_PWR, ZipPowerGovernor, fit_power_model, fit_tau_pmu, r2_mape)
from zipomni.power.governor import PrecisionPolicy, classify_by_arithmetic_intensity  # noqa: E402

try:
    import torch
    _CUDA = torch.cuda.is_available()
except Exception:  # pragma: no cover
    _CUDA = False
try:
    import pynvml
    pynvml.nvmlInit()
    _NVML = True
except Exception:  # pragma: no cover
    _NVML = False
gpu = pytest.mark.skipif(not (_CUDA and _NVML), reason="needs CUDA + NVML")


# ----------------------------------------------------------------- classify
def test_classify_stage():
    for s in ("ENCODER", "THINKER_PREFILL", "DIT_GEN", "vision_encoder", "AUDIO_ENC"):
        assert classify_stage(s) == HIGH_PWR, s
    for s in ("THINKER_DECODE", "TALKER", "VOCODER", "token2wav", "OFFLOAD_DMA"):
        assert classify_stage(s) == LOW_PWR, s

    class Node:
        power_class = "LOW_PWR"
        kind = "ENCODER"
    assert classify_stage(Node()) == LOW_PWR   # explicit power_class wins
    assert classify_by_arithmetic_intensity(1e12, 1e9) == HIGH_PWR
    assert classify_by_arithmetic_intensity(2e9, 1e9) == LOW_PWR


def test_decode_throttle():
    assert decode_throttle(0x4) == ["SW_Power_Cap"]
    assert set(decode_throttle(0x1 | 0x20 | 0x40)) == {"Idle", "SW_Thermal_Slowdown", "HW_Thermal_Slowdown"}


# ----------------------------------------------------------------- roofline
def test_clock_model_monotone_and_capped():
    m = PowerModel()
    f_hi = m.sustained_clock({"prefill_bf16": 1.0})
    f_lo = m.sustained_clock({"decode_bf16": 1.0})
    assert f_hi < m.spec.f_boost_mhz
    assert f_lo == pytest.approx(m.spec.f_boost_mhz)
    # mixing LOW into HIGH raises the sustained clock
    f_mix = m.sustained_clock({"prefill_bf16": 0.5, "decode_bf16": 0.5})
    assert f_hi < f_mix <= m.spec.f_boost_mhz
    # at the capped clock, power equals the cap
    assert m.power_at(f_hi, {"prefill_bf16": 1.0}) == pytest.approx(m.spec.p_cap_w, rel=1e-6)
    # worse binning (beta > 1) => lower clock
    m.beta[1] = 1.05
    assert m.sustained_clock({"prefill_bf16": 1.0}, gpu=1) < f_hi


def test_phi_limits():
    assert PowerModel.phi(0.01, 100) < 1e-3
    assert PowerModel.phi(1e5, 100) > 0.99
    xs = [PowerModel.phi(c, 100) for c in (1, 10, 100, 1000)]
    assert xs == sorted(xs)


def test_predict_interleave_gain():
    m = PowerModel()
    p = m.predict_interleave("prefill_bf16", "decode_bf16", 1000, 1000, chunk_ms=4)
    assert p["speedup"] > 1.0 and p["clock_gain_mhz"] > 0
    p_long = m.predict_interleave("prefill_bf16", "decode_bf16", 1000, 1000, chunk_ms=5000)
    assert p_long["speedup"] < p["speedup"]


def test_crossover_monotone_and_power_aware():
    m = PowerModel()
    ms = m.crossover_M(18944, 3584)
    assert 1 < ms < 512
    # power-aware M* (INT8 TC capped clock) >= clock-agnostic M*
    assert ms >= m.crossover_M(18944, 3584, power_aware=False)


def test_freq_balanced_split():
    assert freq_balanced_split(32, [1, 1]) == [16, 16]
    assert sum(freq_balanced_split(33, [1, 1])) == 33
    sp = freq_balanced_split(48, [1.0, 1.0], fixed_cost=[0.0, 4.0])
    assert sp == [26, 22]
    sp = freq_balanced_split(64, [1.0, 1.10])
    assert sp[1] > sp[0]
    sp = freq_balanced_split(30, [1, 1, 1, 1])
    assert sum(sp) == 30 and max(sp) - min(sp) <= 1
    u = pipeline_time([24, 24], [1, 1], 8, [0, 4])
    b = pipeline_time([26, 22], [1, 1], 8, [0, 4])
    assert b["makespan"] < u["makespan"] and b["bubble_frac"] < u["bubble_frac"]


def test_online_pp_converges():
    # ground truth: GPU1 has 4 layer-equivalents of fixed extra work (LM head)
    true_tl = [1.0, 1.02]
    true_fc = [0.0, 4.0]
    pp = FreqBalancedPP(48, [1.0, 1.0], hysteresis=0.0)
    split = pp.split
    for _ in range(8):
        t = [split[g] * true_tl[g] + true_fc[g] for g in range(2)]
        split = pp.observe(t, split)
    opt = freq_balanced_split(48, [1 / x for x in true_tl], true_fc)
    assert abs(split[0] - opt[0]) <= 1


def test_fit_power_model_recovers_synthetic():
    true = PowerModel(p0_w=90, gamma=3.0)
    true.activity_w = {"H": 520.0, "L": 200.0}
    pts = []
    for mix in ({"H": 1.0}, {"L": 1.0}, {"H": .3, "L": .7}, {"H": .5, "L": .5}, {"H": .7, "L": .3},
                {"H": .85, "L": .15}):
        f = true.sustained_clock(mix)
        pts.append({"gpu": 0, "mix": mix, "clock_mhz": f, "power_w": true.power_at(f, mix)})
    init = PowerModel(p0_w=60, gamma=2.5)
    init.activity_w = {"H": 400.0, "L": 250.0}
    m = fit_power_model(pts, init=init)
    for p in pts:
        assert m.sustained_clock(p["mix"]) == pytest.approx(p["clock_mhz"], rel=0.01)


def test_fit_tau_and_r2():
    tau = 80.0
    cs = [2, 5, 10, 20, 50, 100, 200, 500, 1000]
    ys = [1.0 + (0.9 - 1.0) * PowerModel.phi(c, tau) for c in cs]
    assert fit_tau_pmu(cs, ys, 1.0, 0.9) == pytest.approx(tau, rel=0.05)
    r2, mape = r2_mape([1, 2, 3], [1, 2, 3])
    assert r2 == pytest.approx(1.0) and mape == pytest.approx(0.0)


def test_model_roundtrip():
    m = PowerModel(p0_w=77, gamma=2.7, tau_pmu_ms=42)
    m.beta[1] = 1.01
    m2 = PowerModel.from_dict(m.to_dict())
    assert m2.p0_w == 77 and m2.gamma == 2.7 and m2.tau_pmu_ms == 42 and m2.beta[1] == 1.01


# ---------------------------------------------------------------- scheduler
def _plan(policy, budget=4.0, njobs=2, steps=6, step_ms=1.0, low_steps=5):
    s = PowerAwareScheduler(policy, budget)
    for j in range(njobs):
        s.submit_high(f"h{j}", [None] * steps, step_ms)
    s.submit_low("d0", None, low_steps, 0.5)
    s.submit_low("d1", None, low_steps, 0.5)
    return s.plan()


def _max_high_run(plan):
    best = cur = 0
    for k, *_ in plan:
        if k == "H":
            cur += 1
            best = max(best, cur)
        elif k == "L":
            cur = 0
    return best


def test_scheduler_work_conservation():
    for pol in ("batch_first", "fifo", "interleave"):
        p = _plan(pol)
        assert sum(1 for k, *_ in p if k == "H") == 12
        assert sum(1 for k, *_ in p if k == "L") == 10
        assert sum(1 for k, *_ in p if k == "HDONE") == 2
        # per-stream step order preserved
        for sid in ("d0", "d1"):
            idx = [i for k, s, i in p if k == "L" and s == sid]
            assert idx == sorted(idx)


def test_interleave_bounds_high_bursts():
    p = _plan("interleave", budget=4.0)
    assert _max_high_run(p) <= 4 + 1          # budget/step_ms (+1 when LOW is exhausted)
    pb = _plan("batch_first")
    assert _max_high_run(pb) == 12
    # once LOW streams are exhausted, HIGH continues back-to-back (no idle insertion)
    p2 = _plan("interleave", budget=2.0, low_steps=1)
    assert p2[-1][0] in ("H", "HDONE")


def test_scheduler_generic_submit():
    s = PowerAwareScheduler("interleave", 3.0)
    s.submit("enc0", "VISION_ENCODER", [None] * 4, 1.0)
    s.submit("tk0", "TALKER", None, 0.5, n_steps=3)
    p = s.plan()
    assert {k for k, *_ in p} == {"H", "L", "HDONE"}


class _S:
    def __init__(self, temp, cap):
        self.temp_c = temp
        self.sw_power_cap = cap


def test_headroom_guard():
    g = HeadroomGuard(base_ms=8.0, min_ms=2.0)
    for _ in range(12):
        g.update({0: _S(85, True)})
    assert g.budget_ms == 2.0
    for _ in range(40):
        g.update({0: _S(60, False)})
    assert g.budget_ms == 8.0


def test_precision_policy():
    pol = PrecisionPolicy()
    ms = pol.m_star(18944, 3584)
    assert pol.choose("THINKER_DECODE", 1, 18944, 3584) == "w8a16"
    assert pol.choose("THINKER_PREFILL", max(ms, 2048), 18944, 3584) == "int8tc"
    assert pol.choose("VOCODER", 4096, 1024, 1024) == "zipfloat"


def test_governor_cpu_api():
    from zipomni.config import PowerConfig
    gov = ZipPowerGovernor(devices=[0, 1])
    assert 2.0 <= gov.chunk_budget_ms <= 20.0
    sp = gov.pp_split(48, fixed_cost=[0, 4], rates=[1.0, 1.0])
    assert sp == [26, 22]
    new = gov.observe_stage_times([26.0, 26.0], sp)
    assert sum(new) == 48
    new2 = gov.observe_pp_stats({"busy_ms": {"0": 25.0, "1": 27.0}}, sp)
    assert sum(new2) == 48
    assert gov.power_class("DIT_GEN") == HIGH_PWR
    assert "pp" in gov.report()
    pcfg = PowerConfig(enable=True, telemetry_hz=10.0, interleave=True, chunk_budget_ms=12.0,
                       pmu_window_ms=95.0, thermal_guard_c=78.0, pwrcap_guard_pct=85.0)
    gov2 = ZipPowerGovernor.from_config(pcfg, devices=[0, 1])
    assert gov2.chunk_budget_ms == 12.0 and gov2.model.tau_pmu_ms == 95.0
    assert gov2.guard.temp_hi == 78.0 and gov2.guard.cap_hi == pytest.approx(0.85)


def test_stage_power_gate_protocol():
    from zipomni.runtime.stage_graph import StageDAG, OmniStage, StageKind
    gov = ZipPowerGovernor(devices=[0, 1], chunk_budget_ms=5.0, interleave=True)
    gov.on_ready("THINKER_DECODE", {"tok": 1})
    with gov.acquire("THINKER_PREFILL"):
        time.sleep(0.008)
    with gov.acquire("THINKER_DECODE"):
        pass
    # Also verify PowerAwareScheduler exposes on_ready/acquire/release without deadlocking
    sched = gov.make_scheduler()
    sched.on_ready("TALKER")
    h = sched.acquire("TALKER")
    sched.release("TALKER", h)
    assert gov.gate.high_chunks == 1 and gov.gate.low_chunks == 1

    # End-to-end StageDAG integration on CPU with ZipPowerGovernor as scheduler
    gov_dag = ZipPowerGovernor(devices=[0, 1], chunk_budget_ms=5.0, interleave=True)
    dag = StageDAG(scheduler=gov_dag)
    dag.add_stage(OmniStage("prefill", StageKind.THINKER_PREFILL, lambda x: x + 1, device="cpu"))
    dag.add_stage(OmniStage("decode", StageKind.THINKER_DECODE, lambda x: x * 2, device="cpu"))
    dag.add_edge("prefill", "decode")
    out = dag.run({"prefill": 10})
    assert out["decode"] == [22]
    assert gov_dag.gate.high_chunks == 1 and gov_dag.gate.low_chunks == 1


# ---------------------------------------------------------------------- GPU
@gpu
def test_telemetry_monitor_energy_and_export(tmp_path):
    from zipomni.power import NVMLTelemetryMonitor
    mon = NVMLTelemetryMonitor(devices=[0], hz=20)
    x = torch.randn(4096, 4096, device="cuda:0", dtype=torch.bfloat16)
    with mon:
        mon.mark("busy")
        t0 = time.time()
        while time.time() - t0 < 2.2:
            for _ in range(20):
                x @ x
            torch.cuda.synchronize()
        mon.mark("idle")
        # NVML board power refreshes at ~2 Hz (0.5 s epoch); hold idle > 1.5 s
        time.sleep(1.6)
        mon.add_work(tokens=1000, requests=2)
    s = mon.summary()
    g = s["gpus"]["0"]
    assert g["n_samples"] >= 50
    assert g["energy_j"] > 100
    assert g["energy_j_trapezoid"] == pytest.approx(g["energy_j"], rel=0.05)
    assert g["max_sm_clock_mhz"] > 1000
    assert s["j_per_token"] == pytest.approx(s["total_energy_j"] / 1000)
    ph = mon.phase_summaries()
    assert ph["busy"]["gpus"]["0"]["mean_power_w"] > ph["idle"]["gpus"]["0"]["mean_power_w"]
    mon.export_csv(str(tmp_path / "t.csv"))
    mon.export_json(str(tmp_path / "t.json"))
    assert (tmp_path / "t.csv").read_text().count("\n") > 50


@gpu
def test_scheduler_run_gpu():
    a = torch.randn(2048, 2048, device="cuda:0", dtype=torch.bfloat16)
    v = torch.randn(1, 2048, device="cuda:0", dtype=torch.bfloat16)
    out = {}
    for pol in ("batch_first", "fifo", "interleave"):
        s = PowerAwareScheduler(pol, 2.0)
        for j in range(3):
            s.submit_high(f"h{j}", [lambda: a @ a] * 40, 0.15)
        s.submit_low("d", lambda: v @ a, 50, 0.02)
        out[pol] = s.run()
        assert out[pol]["itl_ms"]["n"] == 49
    # Interleaving slashes batch-first head-of-line decode stall AND FIFO max ITL
    assert out["interleave"]["low_first_step_ms"]["d"] < out["batch_first"]["low_first_step_ms"]["d"]
    assert out["interleave"]["itl_ms"]["max"] < out["fifo"]["itl_ms"]["max"]


@gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2 if _CUDA else True, reason="needs 2 GPUs")
def test_calibrate_gpus_two():
    from zipomni.power import calibrate_gpus
    cal = calibrate_gpus([0, 1], duration_s=1.5, n=4096, int8=False)
    assert len(cal.gpus) == 2
    assert sum(cal.pp_weights) == pytest.approx(1.0)
    for g in cal.gpus:
        assert g.bf16_tflops > 50 and g.sustained_sm_clock_mhz > 1000
    assert cal.binning_skew_pct < 15
