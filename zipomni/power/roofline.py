"""Unified Power- & Bandwidth-Aware Analytical Roofline (ZipPower).

Combines a ZipTC-style compute/bandwidth roofline with a WattDelta-style
power-capped DVFS clock model.  All constants default to values *measured* on
our 2x RTX 4090 (450 W cap) and are refit by ``fit_power_model`` from
benchmark data (Exp P4, ``benchmarks/bench_power_throttling.py``).

Model
-----
Board power of a workload mix running at SM clock ``f``::

    P(f) = P0 + sum_i d_i * a_i * beta_g * (f / f_ref) ** gamma

``a_i``   activity power (W above P0 at f_ref) of task class i
``d_i``   time share of class i *inside the PMU averaging window*
``beta_g``per-GPU silicon-binning / leakage coefficient (1.0 = reference die)
``gamma`` effective DVFS exponent (P_dyn ~ f V(f)^2  => gamma ~ 2.5..3.5)

The firmware power controller holds the PMU-window moving average of P at or
below ``P_cap``; the sustained clock is the largest ``f <= f_boost`` meeting the
constraint (``sustained_clock``).

PMU window: for a HIGH/LOW square wave with chunk length ``c``, the HIGH chunk
sees an effective throughput between the fully-averaged clock (``c << tau``)
and the capped stand-alone clock (``c >> tau``)::

    T_H(c) = T_avg + (T_cap - T_avg) * phi(c / tau),
    phi(x) = 1 - (1 - exp(-x)) / x        (mean first-order step response)

Predictions:
  (a) ``crossover_M``: regime crossover M* between W8A16 GEMV decode and INT8-TC
      prefill, with each regime evaluated at its own power-capped clock.
  (b) ``predict_interleave``: sustained clock / makespan / energy for
      batch-first vs sub-PMU-window HIGH<->LOW interleaving of the same work.
  (c) ``freq_balanced_split``: integer layer split ``[L_0..L_{P-1}]`` minimising
      the slowest-stage time given per-GPU rates and fixed per-stage costs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Hardware constants (RTX 4090, measured in Exp P1/P4 and ziptc-sigmetrics Exp0)
# ---------------------------------------------------------------------------
@dataclass
class GPUSpec:
    name: str = "RTX 4090"
    p_cap_w: float = 450.0
    f_boost_mhz: float = 2730.0       # sustained un-capped boost observed (max table 3105)
    f_ref_mhz: float = 2730.0
    bw_gbps: float = 910.0            # effective DRAM bandwidth (STREAM-like)
    bf16_tflops_at_ref: float = 158.2  # 4096^3 BF16 GEMM measured at f_ref (un-capped chunks)
    int8_tops_at_ref: float = 640.0   # INT8 TC at f_ref (refit from P1: 560 TOPS @ ~2290 MHz)
    sm_count: int = 128


@dataclass
class PowerModel:
    """Fitted power/clock parameters (see module docstring)."""
    p0_w: float = 95.0
    gamma: float = 3.0
    activity_w: Dict[str, float] = field(default_factory=lambda: {
        "prefill_bf16": 430.0, "prefill_int8": 530.0, "attn_prefill": 420.0,
        "dit_block": 420.0, "decode_bf16": 235.0, "decode_w8a16": 200.0,
        "talker_step": 150.0, "vocoder": 250.0, "h2d_dma": 30.0, "idle_spin": 40.0,
        "gemm4096_bf16": 430.0, "gemv_bf16": 235.0,
    })
    beta: Dict[int, float] = field(default_factory=lambda: {0: 1.0, 1: 1.0})
    tau_pmu_ms: float = 69.0
    int8_bw_eff: float = 0.75
    int8_quant_launch_ms: float = 0.015
    w8a16_alu_eff: float = 0.095     # CUDA-core FP32 dequant+FMA (~15 TFLOPS vs 158T BF16 TC)
    w8a16_bm: int = 4                # GEMV weight-reuse tile along M
    # Fraction of runtime sensitive to SM clock (vs fixed-clock GDDR6X memory / launch)
    clock_sensitivity: Dict[str, float] = field(default_factory=lambda: {
        "prefill_bf16": 0.48, "prefill_int8": 0.22, "attn_prefill": 0.35,
        "dit_block": 0.45, "decode_bf16": 0.0, "decode_w8a16": 0.0,
        "talker_step": 0.0, "vocoder": 0.15, "h2d_dma": 0.0,
    })
    spec: GPUSpec = field(default_factory=GPUSpec)
    fit_info: dict = field(default_factory=dict)

    # ------------------------------------------------------------ clock model
    def power_at(self, f_mhz: float, mix: Dict[str, float], gpu: int = 0) -> float:
        """Board power at clock f for a time-share mix {task: d_i} (d sums to 1)."""
        b = self.beta.get(gpu, 1.0)
        x = (f_mhz / self.spec.f_ref_mhz) ** self.gamma
        return self.p0_w + b * x * sum(d * self.activity_w[k] for k, d in mix.items())

    def sustained_clock(self, mix: Dict[str, float], gpu: int = 0,
                        p_cap: Optional[float] = None) -> float:
        """Largest clock <= f_boost such that P(f) <= P_cap."""
        p_cap = self.spec.p_cap_w if p_cap is None else p_cap
        b = self.beta.get(gpu, 1.0)
        a = b * sum(d * self.activity_w[k] for k, d in mix.items())
        if a <= 0:
            return self.spec.f_boost_mhz
        f = self.spec.f_ref_mhz * max(1e-6, (p_cap - self.p0_w) / a) ** (1.0 / self.gamma)
        return min(self.spec.f_boost_mhz, f)

    def is_capped(self, mix: Dict[str, float], gpu: int = 0) -> bool:
        return self.sustained_clock(mix, gpu) < self.spec.f_boost_mhz - 1e-6

    # ----------------------------------------------------------- PMU window
    @staticmethod
    def phi(chunk_ms: float, tau_ms: float) -> float:
        x = max(1e-9, chunk_ms / tau_ms)
        return 1.0 - (1.0 - math.exp(-x)) / x

    def high_phase_clock(self, high: str, low: str, chunk_ms: float, duty_high: float = 0.5,
                         gpu: int = 0) -> float:
        """Effective SM clock seen by HIGH chunks of length ``chunk_ms`` in a HIGH/LOW square wave."""
        f_cap = self.sustained_clock({high: 1.0}, gpu)
        f_avg = self.sustained_clock({high: duty_high, low: 1.0 - duty_high}, gpu)
        return f_avg + (f_cap - f_avg) * self.phi(chunk_ms, self.tau_pmu_ms)

    # ------------------------------------------------------- (b) interleave
    def predict_interleave(self, high: str, low: str, t_high_ref_ms: float, t_low_ms: float,
                           chunk_ms: Optional[float] = None, gpu: int = 0,
                           high_clock_sensitivity: Optional[float] = None,
                           iters: int = 50) -> dict:
        """Predict batch-first vs interleaved execution of the same work.

        ``t_high_ref_ms``: total HIGH work time if run at f_ref (compute-bound, scales ~1/f
        with ``high_clock_sensitivity``); ``t_low_ms``: total LOW work time (memory/latency
        bound, ~clock-insensitive).
        """
        fr = self.spec.f_ref_mhz
        s = self.clock_sensitivity.get(high, 0.5) if high_clock_sensitivity is None else high_clock_sensitivity

        def t_high(f):
            return t_high_ref_ms * ((fr / f) * s + (1 - s))

        # Batch-first: HIGH alone at its capped clock, then LOW alone.
        f_h_alone = self.sustained_clock({high: 1.0}, gpu)
        f_l_alone = self.sustained_clock({low: 1.0}, gpu)
        tb_h = t_high(f_h_alone)
        bf = {"f_high_mhz": f_h_alone, "f_low_mhz": f_l_alone, "makespan_ms": tb_h + t_low_ms,
              "energy_j": (tb_h * self.power_at(f_h_alone, {high: 1.0}, gpu)
                           + t_low_ms * self.power_at(f_l_alone, {low: 1.0}, gpu)) / 1e3}
        bf["mean_clock_mhz"] = (tb_h * f_h_alone + t_low_ms * f_l_alone) / bf["makespan_ms"]
        # Interleaved: fixed point on clock (HIGH time share depends on clock).
        f = f_h_alone
        for _ in range(iters):
            th = t_high(f)
            d = th / (th + t_low_ms)
            f_new = self.sustained_clock({high: d, low: 1 - d}, gpu)
            if abs(f_new - f) < 0.01:
                f = f_new
                break
            f = 0.5 * (f + f_new)
        f_avg = f
        f_hi = f_avg
        if chunk_ms is not None:
            f_hi = f_avg + (f_h_alone - f_avg) * self.phi(chunk_ms, self.tau_pmu_ms)
        th = t_high(f_hi)
        d = th / (th + t_low_ms)
        il = {"f_high_mhz": f_hi, "f_avg_mhz": f_avg, "makespan_ms": th + t_low_ms,
              "duty_high": d,
              "energy_j": (th + t_low_ms) * self.power_at(f_hi, {high: d, low: 1 - d}, gpu) / 1e3}
        il["mean_clock_mhz"] = f_hi
        return {"batch_first": bf, "interleaved": il,
                "speedup": bf["makespan_ms"] / il["makespan_ms"],
                "clock_gain_mhz": f_hi - f_h_alone,
                "energy_ratio": il["energy_j"] / bf["energy_j"]}

    def max_interleave_chunk_ms(self, high: str, low: str, target_frac: float = 0.9,
                                duty_high: float = 0.5, gpu: int = 0) -> float:
        """Largest HIGH chunk that keeps >= target_frac of the attainable interleave clock gain."""
        f_cap = self.sustained_clock({high: 1.0}, gpu)
        f_avg = self.sustained_clock({high: duty_high, low: 1 - duty_high}, gpu)
        if f_avg - f_cap < 1.0:
            return float("inf")  # no gain to protect; any chunk size is fine
        lo, hi = 0.01, 10 * self.tau_pmu_ms
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if 1 - self.phi(mid, self.tau_pmu_ms) >= target_frac:
                lo = mid
            else:
                hi = mid
        return lo

    # --------------------------------------------------------- (a) M* model
    def gemm_time_ms(self, method: str, M: int, N: int, K: int, f_mhz: Optional[float] = None,
                     bk: int = 128) -> float:
        """Roofline GEMM time with clock-scaled compute ceiling."""
        s = self.spec
        bw = s.bw_gbps * 1e9
        fl = 2.0 * M * N * K
        launch = 0.006
        if method == "bf16":
            f = f_mhz or self.sustained_clock({"prefill_bf16": 1.0})
            eta = _wave_eff(M, N, s.sm_count)
            t_c = fl / (s.bf16_tflops_at_ref * 1e12 * (f / s.f_ref_mhz) * eta)
            t_m = 2.0 * (N * K + M * K + M * N) / bw
            return max(t_c, t_m) * 1e3 + launch
        if method == "w8a16":       # ZipTC decode regime: ~1.016 B/elem weights, CUDA-core FMA
            f = f_mhz or self.sustained_clock({"decode_w8a16": 1.0})
            m_passes = math.ceil(M / float(max(1, self.w8a16_bm)))
            t_m = (m_passes * (1.0 + 2.0 / bk) * N * K + 2.0 * (M * K + M * N)) / (0.88 * bw)
            t_c = fl / (self.w8a16_alu_eff * s.bf16_tflops_at_ref * 1e12 * (f / s.f_ref_mhz))
            return max(t_m, t_c) * 1e3 + 0.008
        if method == "int8tc":      # ZipTC prefill regime: online act-quant + INT8 TC
            f = f_mhz or self.sustained_clock({"prefill_int8": 1.0})
            eta = _wave_eff(M, N, s.sm_count)
            # online act-quant kernel (absmax + round) is a separate launch
            t_q = 3.0 * M * K / (0.85 * bw) + self.int8_quant_launch_ms * 1e-3
            t_c = fl / (0.82 * s.int8_tops_at_ref * 1e12 * (f / s.f_ref_mhz) * eta)
            # small-M TC tiles stream weights less efficiently than a dedicated GEMV
            t_m = ((1.0 + 2.0 / bk) * N * K + 1.016 * M * K + 2.0 * M * N) / (self.int8_bw_eff * bw)
            return (max(t_c, t_m) + t_q) * 1e3 + launch
        raise ValueError(method)

    def crossover_M(self, N: int, K: int, power_aware: bool = True, max_M: int = 4096) -> int:
        """Smallest M where INT8-TC beats W8A16 decode (each at its own sustained clock)."""
        f_dec = self.sustained_clock({"decode_w8a16": 1.0}) if power_aware else self.spec.f_ref_mhz
        f_tc = self.sustained_clock({"prefill_int8": 1.0}) if power_aware else self.spec.f_ref_mhz
        for M in range(1, max_M + 1):
            if self.gemm_time_ms("int8tc", M, N, K, f_tc) < self.gemm_time_ms("w8a16", M, N, K, f_dec):
                return M
        return max_M

    def energy_per_op(self, task: str, ops_per_s_at_ref: float, gpu: int = 0,
                      clock_bound: bool = True) -> float:
        """Joules per useful op when running ``task`` alone under the cap."""
        f = self.sustained_clock({task: 1.0}, gpu)
        p = self.power_at(f, {task: 1.0}, gpu)
        rate = ops_per_s_at_ref * (f / self.spec.f_ref_mhz if clock_bound else 1.0)
        return p / rate

    def to_dict(self) -> dict:
        d = asdict(self)
        d["beta"] = {str(k): v for k, v in self.beta.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PowerModel":
        d = dict(d)
        spec = GPUSpec(**d.pop("spec", {}))
        beta = {int(k): v for k, v in d.pop("beta", {}).items()}
        m = cls(spec=spec, **{k: v for k, v in d.items() if k in (
            "p0_w", "gamma", "activity_w", "tau_pmu_ms", "fit_info", "int8_bw_eff",
            "int8_quant_launch_ms", "w8a16_alu_eff", "w8a16_bm", "clock_sensitivity")})
        if beta:
            m.beta = beta
        return m


def _wave_eff(M: int, N: int, sm_count: int, bm: int = 128, bn: int = 128) -> float:
    m_util = min(1.0, M / float(bm))
    ctas = math.ceil(M / bm) * max(1, math.ceil(N / bn))
    waves = math.ceil(ctas / sm_count)
    wave_eff = ctas / float(waves * sm_count)
    return max(0.12, min(1.0, (0.35 + 0.65 * m_util) * (0.45 + 0.55 * wave_eff)))


# ---------------------------------------------------------------------------
# (c) Freq-balanced asymmetric PP partitioning
# ---------------------------------------------------------------------------
def freq_balanced_split(n_layers: int, rates: Sequence[float],
                        fixed_cost: Optional[Sequence[float]] = None,
                        layer_cost: Optional[Sequence[float]] = None,
                        min_layers: int = 1) -> List[int]:
    """Integer contiguous layer split minimising the bottleneck stage time.

    rates[g]      : relative throughput of GPU g (layers/s, or any proportional unit,
                    e.g. measured sustained TFLOPS or 1/EMA per-layer time).
    fixed_cost[g] : extra time per micro-batch on stage g in the same units as
                    ``1/rates`` (embedding, LM head, co-located stage, transfer...).
    layer_cost[i] : relative cost of layer i (default uniform 1.0).
    Exact DP over contiguous partitions: O(P * L^2).
    """
    P = len(rates)
    fc = list(fixed_cost) if fixed_cost is not None else [0.0] * P
    lc = list(layer_cost) if layer_cost is not None else [1.0] * n_layers
    pref = [0.0]
    for c in lc:
        pref.append(pref[-1] + c)
    INF = float("inf")
    # best[g][i] = (bottleneck, sum of squared stage times) using stages 0..g-1 for the
    # first i layers; lexicographic so ties in the bottleneck prefer balanced splits.
    best = [[(INF, INF)] * (n_layers + 1) for _ in range(P + 1)]
    arg = [[-1] * (n_layers + 1) for _ in range(P + 1)]
    best[0][0] = (0.0, 0.0)
    eps = 1e-9
    for g in range(1, P + 1):
        for i in range(n_layers + 1):
            for j in range(i - min_layers, -1, -1):
                pb, ps = best[g - 1][j]
                if pb == INF:
                    continue
                t = (pref[i] - pref[j]) / rates[g - 1] + fc[g - 1]
                v = (max(pb, t), ps + t * t)
                cb, cs = best[g][i]
                if v[0] < cb - eps or (abs(v[0] - cb) <= eps and v[1] < cs - eps):
                    best[g][i] = v
                    arg[g][i] = j
    split, i = [], n_layers
    for g in range(P, 0, -1):
        j = arg[g][i]
        split.append(i - j)
        i = j
    return split[::-1]


def pipeline_time(split: Sequence[int], rates: Sequence[float], n_micro: int,
                  fixed_cost: Optional[Sequence[float]] = None, comm: float = 0.0) -> dict:
    """Analytical GPipe/1F1B forward-pipeline makespan + bubble fraction."""
    P = len(split)
    fc = list(fixed_cost) if fixed_cost is not None else [0.0] * P
    t = [split[g] / rates[g] + fc[g] for g in range(P)]
    tmax = max(t)
    makespan = sum(t) + (P - 1) * comm + (n_micro - 1) * tmax
    busy = n_micro * sum(t)
    bubble = 1.0 - busy / (P * makespan)
    return {"stage_time": t, "bottleneck": tmax, "makespan": makespan, "bubble_frac": bubble,
            "imbalance": tmax / (sum(t) / P)}


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def fit_power_model(points: List[dict], spec: Optional[GPUSpec] = None,
                    fit_gamma: bool = True, fit_p0: bool = True,
                    init: Optional[PowerModel] = None) -> PowerModel:
    """Least-squares fit of (P0, gamma, a_i, beta_g) to measured steady-state points.

    Each point: {"gpu": g, "mix": {task: d}, "clock_mhz": f, "power_w": P}.
    Residuals: predicted power at the *measured* clock vs measured power (W),
    plus predicted vs measured sustained clock (MHz, scaled) for capped points.
    """
    import numpy as np
    from scipy.optimize import least_squares

    m = init or PowerModel()
    if spec is not None:
        m.spec = spec
    tasks = sorted({k for p in points for k in p["mix"]})
    gpus = sorted({p.get("gpu", 0) for p in points})
    g_free = gpus[1:]  # beta of first GPU fixed to 1

    def unpack(x):
        i = 0
        p0 = x[i] if fit_p0 else m.p0_w
        i += int(fit_p0)
        gam = x[i] if fit_gamma else m.gamma
        i += int(fit_gamma)
        a = {t: x[i + j] for j, t in enumerate(tasks)}
        i += len(tasks)
        b = {gpus[0]: 1.0}
        for j, g in enumerate(g_free):
            b[g] = x[i + j]
        return p0, gam, a, b

    def resid(x):
        p0, gam, a, b = unpack(x)
        r = []
        for p in points:
            g = p.get("gpu", 0)
            act = b[g] * sum(d * a[t] for t, d in p["mix"].items())
            pp = p0 + act * (p["clock_mhz"] / m.spec.f_ref_mhz) ** gam
            r.append((pp - p["power_w"]) / 5.0)
            fpred = min(m.spec.f_boost_mhz,
                        m.spec.f_ref_mhz * max(1e-6, (m.spec.p_cap_w - p0) / max(act, 1e-3)) ** (1 / gam))
            r.append((fpred - p["clock_mhz"]) / 15.0)
        return np.array(r)

    x0, lb, ub = [], [], []
    if fit_p0:
        x0.append(m.p0_w); lb.append(20.0); ub.append(200.0)
    if fit_gamma:
        x0.append(m.gamma); lb.append(1.0); ub.append(6.0)
    for t in tasks:
        x0.append(m.activity_w.get(t, 250.0)); lb.append(0.0); ub.append(1200.0)
    for g in g_free:
        x0.append(m.beta.get(g, 1.0)); lb.append(0.8); ub.append(1.25)
    sol = least_squares(resid, np.array(x0), bounds=(np.array(lb), np.array(ub)))
    p0, gam, a, b = unpack(sol.x)
    m.p0_w, m.gamma = float(p0), float(gam)
    m.activity_w.update({k: float(v) for k, v in a.items()})
    m.beta.update({k: float(v) for k, v in b.items()})
    m.fit_info = {"n_points": len(points), "cost": float(sol.cost), "tasks": tasks,
                  "success": bool(sol.success)}
    return m


def fit_tau_pmu(chunks_ms: Sequence[float], thr: Sequence[float], thr_avg: float,
                thr_cap: float) -> float:
    """Fit PMU window tau from HIGH-chunk throughput vs chunk length."""
    import numpy as np
    from scipy.optimize import minimize_scalar

    c = np.asarray(chunks_ms, float)
    y = np.asarray(thr, float)

    def loss(lt):
        tau = math.exp(lt)
        pred = [thr_avg + (thr_cap - thr_avg) * PowerModel.phi(ci, tau) for ci in c]
        return float(((np.asarray(pred) - y) ** 2).sum())
    r = minimize_scalar(loss, bounds=(math.log(1.0), math.log(5000.0)), method="bounded")
    return float(math.exp(r.x))


def r2_mape(pred: Sequence[float], meas: Sequence[float]) -> Tuple[float, float]:
    n = len(meas)
    mu = sum(meas) / n
    ss_res = sum((p - m) ** 2 for p, m in zip(pred, meas))
    ss_tot = sum((m - mu) ** 2 for m in meas) or 1e-12
    mape = 100.0 * sum(abs(p - m) / abs(m) for p, m in zip(pred, meas)) / n
    return 1.0 - ss_res / ss_tot, mape


__all__ = ["GPUSpec", "PowerModel", "freq_balanced_split", "pipeline_time", "fit_power_model",
           "fit_tau_pmu", "r2_mape"]
