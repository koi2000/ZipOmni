"""ZipPowerGovernor: unprivileged runtime anti-throttling controller.

Never writes clocks or power limits; it only (1) reads NVML telemetry, (2) decides
*what to run when* (sub-PMU-window HIGH<->LOW interleaving), (3) decides *where*
(freq/throughput-balanced PP layer split), and (4) picks precision per regime.

Components
----------
``calibrate_gpus``      dual-GPU sustained BF16 (+ optional INT8) probe -> per-GPU
                        sustained power-capped clock, TFLOPS, temperature, PP weights.
``FreqBalancedPP``      integer layer split from per-GPU rates + fixed per-stage costs,
                        online EMA update from measured stage times (with hysteresis).
``PowerAwareScheduler`` HIGH_PWR/LOW_PWR classifier + dispatcher with policies
                        ``batch_first`` | ``fifo`` | ``interleave`` (chunk budget, ms).
``HeadroomGuard``       shrinks/grows the chunk budget from live temp / SW_Power_Cap duty.
``PrecisionPolicy``     roofline M* regime choice (W8A16 decode vs INT8 TC) + energy-
                        proportional INT8 preference on sustained HIGH phases.
"""
from __future__ import annotations

import collections
import math
import threading
import time
from dataclasses import dataclass, field, asdict
from typing import Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from .roofline import PowerModel, freq_balanced_split, pipeline_time

HIGH_PWR = "HIGH_PWR"
LOW_PWR = "LOW_PWR"

# Stage-name -> power class. Matches kernel-arch StageDAG stage kinds; matching is
# case-insensitive substring based so model-specific names still classify.
_HIGH_KEYS = ("PREFILL", "ENCODER", "ENC", "VISION", "AUDIO_ENC", "DIT", "DIFFUSION", "VAE")
_LOW_KEYS = ("DECODE", "TALKER", "VOCODER", "TOKEN2WAV", "CODE2WAV", "DMA", "OFFLOAD", "TRANSFER")


def classify_stage(stage, default: str = HIGH_PWR) -> str:
    """Map a stage (enum / str / object with ``power_class`` or ``kind``) to HIGH/LOW."""
    pc = getattr(stage, "power_class", None)
    if pc is not None:
        pc = getattr(pc, "name", getattr(pc, "value", pc))
        if str(pc).upper() in (HIGH_PWR, LOW_PWR):
            return str(pc).upper()
    name = getattr(stage, "kind", stage)
    name = str(getattr(name, "name", getattr(name, "value", name))).upper()
    if any(k in name for k in _LOW_KEYS):
        return LOW_PWR
    if any(k in name for k in _HIGH_KEYS):
        return HIGH_PWR
    return default


def classify_by_arithmetic_intensity(flops: float, bytes_moved: float, ridge: float = 120.0) -> str:
    """Workload-agnostic fallback: FLOP/byte above the clock-scaled ridge => HIGH_PWR."""
    if bytes_moved <= 0:
        return HIGH_PWR
    return HIGH_PWR if flops / bytes_moved >= ridge else LOW_PWR


# ---------------------------------------------------------------------------
# (a) Calibration
# ---------------------------------------------------------------------------
@dataclass
class GPUCalibration:
    gpu: int
    sustained_sm_clock_mhz: float
    peak_sm_clock_mhz: float
    bf16_tflops: float
    int8_tops: Optional[float]
    mean_power_w: float
    sw_power_cap_pct: float
    temp_c: float
    temp_rise_c: float


@dataclass
class CalibrationResult:
    gpus: List[GPUCalibration]
    duration_s: float
    pp_weights: List[float]
    binning_skew_pct: float      # (fastest/slowest - 1) * 100 on sustained BF16 rate
    clock_skew_mhz: float

    def to_dict(self):
        return asdict(self)


def calibrate_gpus(devices: Sequence[int] = (0, 1), duration_s: float = 3.0, n: int = 8192,
                   int8: bool = True, monitor=None, warmup_s: float = 0.5) -> CalibrationResult:
    """Dual-GPU sustained-compute probe (all GPUs loaded concurrently, same kernel).

    Measures each GPU's power-capped sustained SM clock and delivered BF16 TFLOPS
    (and INT8 TOPS if ``int8``), the steady-state die temperature and the resulting
    throughput-proportional PP weights. Requires torch + CUDA; NVML read-only.
    """
    import torch
    from .telemetry import NVMLTelemetryMonitor

    own = monitor is None
    mon = monitor or NVMLTelemetryMonitor(devices=list(devices), hz=20)
    if own:
        mon.start()
    init_samples = mon.sample_once()
    T0 = {g: init_samples[g].temp_c for g in devices if g in init_samples}
    bufs = {}
    for g in devices:
        d = torch.device(f"cuda:{g}")
        a = torch.randn(n, n, device=d, dtype=torch.bfloat16)
        b = torch.randn(n, n, device=d, dtype=torch.bfloat16)
        bufs[g] = (a, b)
    fl = 2.0 * n ** 3

    def run_phase(fn_by_gpu, secs):
        cnt = {g: 0 for g in devices}
        ev = {g: [] for g in devices}
        t_end = time.perf_counter() + secs
        while time.perf_counter() < t_end:
            for g in devices:
                with torch.cuda.device(g):
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for _ in range(4):
                        fn_by_gpu[g]()
                    e1.record()
                    ev[g].append((e0, e1))
                    cnt[g] += 4
            for g in devices:
                torch.cuda.synchronize(g)
        rate = {}
        for g in devices:
            es = ev[g][len(ev[g]) // 3:]   # discard boost transient
            ms = sum(a.elapsed_time(b) for a, b in es)
            rate[g] = 4 * len(es) * fl / (ms * 1e-3) / 1e12
        return rate

    fns = {g: (lambda a=bufs[g][0], b=bufs[g][1]: torch.mm(a, b)) for g in devices}
    run_phase(fns, warmup_s)
    t_a = mon.now()
    bf16 = run_phase(fns, duration_s)
    t_b = mon.now()
    int8_rate = {g: None for g in devices}
    if int8:
        ibufs = {}
        for g in devices:
            d = torch.device(f"cuda:{g}")
            ibufs[g] = (torch.randint(-127, 127, (n, n), device=d, dtype=torch.int8),
                        torch.randint(-127, 127, (n, n), device=d, dtype=torch.int8).t())
        ifns = {g: (lambda a=ibufs[g][0], b=ibufs[g][1]: torch._int_mm(a, b)) for g in devices}
        int8_rate = run_phase(ifns, max(1.0, duration_s / 3))
        del ibufs
    if own:
        mon.stop()
    res = []
    for g in devices:
        w = mon.window(g, t_a + 0.33 * (t_b - t_a), t_b)
        st = mon.stats(w)
        allw = mon.window(g, 0, t_b)
        res.append(GPUCalibration(
            gpu=g,
            sustained_sm_clock_mhz=st.get("mean_sm_clock_mhz", float("nan")),
            peak_sm_clock_mhz=max((s.sm_clock_mhz for s in allw), default=float("nan")),
            bf16_tflops=bf16[g], int8_tops=int8_rate[g],
            mean_power_w=st.get("mean_power_w", float("nan")),
            sw_power_cap_pct=st.get("sw_power_cap_pct", float("nan")),
            temp_c=st.get("max_temp_c", float("nan")),
            temp_rise_c=(st.get("max_temp_c", 0) - T0[g]) if T0[g] is not None else float("nan"),
        ))
    del bufs
    rates = [r.bf16_tflops for r in res]
    tot = sum(rates)
    clocks = [r.sustained_sm_clock_mhz for r in res]
    return CalibrationResult(gpus=res, duration_s=duration_s,
                             pp_weights=[r / tot for r in rates],
                             binning_skew_pct=100.0 * (max(rates) / min(rates) - 1.0),
                             clock_skew_mhz=max(clocks) - min(clocks))


# ---------------------------------------------------------------------------
# Freq-balanced PP partitioner (static from calibration + online EMA refinement)
# ---------------------------------------------------------------------------
class FreqBalancedPP:
    """Throughput-balanced layer partitioner for ZipPPEngine.

    ``rates`` are proportional per-GPU throughputs (calibrated TFLOPS, or 1 / per-layer
    time). ``fixed_cost`` (seconds or any unit consistent with 1/rate * layers) models
    asymmetric non-layer work per stage: embeddings/encoders on stage 0, LM head on the
    last stage, co-located Talker/Vocoder, transfer time, etc.

    Online: call ``observe(stage_times, split)`` with measured per-stage times for a
    micro-batch (e.g. CUDA-event EMA from ZipPPEngine). Per-layer time and the non-layer
    residual are separated with a two-observation least-squares (when the split has
    changed) or attributed to rate otherwise.
    """

    def __init__(self, n_layers: int, rates: Sequence[float],
                 fixed_cost: Optional[Sequence[float]] = None, ema: float = 0.3,
                 hysteresis: float = 0.02, min_layers: int = 1):
        self.n_layers = n_layers
        self.P = len(rates)
        self.rates = list(map(float, rates))
        self.fixed = list(fixed_cost) if fixed_cost is not None else [0.0] * self.P
        self.ema = ema
        self.hyst = hysteresis
        self.min_layers = min_layers
        self.split = freq_balanced_split(n_layers, self.rates, self.fixed, min_layers=min_layers)
        self._t_layer: List[Optional[float]] = [None] * self.P
        self._hist: List[Deque[Tuple[int, float]]] = [collections.deque(maxlen=8) for _ in range(self.P)]
        self.history: List[List[int]] = [list(self.split)]

    @staticmethod
    def uniform(n_layers: int, P: int) -> List[int]:
        base = [n_layers // P] * P
        for i in range(n_layers % P):
            base[i] += 1
        return base

    def predicted(self, split: Optional[Sequence[int]] = None, n_micro: int = 8) -> dict:
        return pipeline_time(split or self.split, self.rates, n_micro, self.fixed)

    def observe(self, stage_times: Sequence[float], split: Optional[Sequence[int]] = None) -> List[int]:
        """Feed measured per-stage times (same time unit every call). Returns current split."""
        split = list(split or self.split)
        decay = 1.0 - self.ema
        for g in range(self.P):
            self._hist[g].append((split[g], float(stage_times[g])))
            pts = list(self._hist[g])
            n = len(pts)
            ws = [decay ** (n - 1 - k) for k in range(n)]
            sw = sum(ws)
            Ls = {l for l, _ in pts}
            if len(Ls) >= 2:
                # Joint non-negative weighted least squares for t = L * tl + c (c >= 0, tl > 0)
                mx = sum(w * l for w, (l, _) in zip(ws, pts)) / sw
                my = sum(w * t for w, (_, t) in zip(ws, pts)) / sw
                sxx = sum(w * (l - mx) ** 2 for w, (l, _) in zip(ws, pts))
                sxy = sum(w * (l - mx) * (t - my) for w, (l, t) in zip(ws, pts))
                tl = sxy / sxx if sxx > 1e-12 else 0.0
                c = my - tl * mx
                if c < 0.0 or tl <= 0.0:
                    # Active constraint c = 0 -> refit slope through origin
                    c = 0.0
                    tl = max(1e-9, sum(w * l * t for w, (l, t) in zip(ws, pts))
                             / max(1e-12, sum(w * l * l for w, (l, _) in zip(ws, pts))))
                self._t_layer[g] = tl
                self.fixed[g] = c
            else:
                c = self.fixed[g]
                tl = max(1e-9, (stage_times[g] - c) / max(1, split[g]))
                prev = self._t_layer[g]
                self._t_layer[g] = tl if prev is None else (1 - self.ema) * prev + self.ema * tl
        self.rates = [1.0 / t for t in self._t_layer]
        cand = freq_balanced_split(self.n_layers, self.rates, self.fixed, min_layers=self.min_layers)
        cur_b = pipeline_time(self.split, self.rates, 1, self.fixed)["bottleneck"]
        new_b = pipeline_time(cand, self.rates, 1, self.fixed)["bottleneck"]
        if cand != self.split and new_b < cur_b * (1 - self.hyst):
            self.split = cand
            self.history.append(list(cand))
        return list(self.split)


# ---------------------------------------------------------------------------
# Headroom guard (thermal / power feedback)
# ---------------------------------------------------------------------------
class HeadroomGuard:
    """Adapts the HIGH chunk budget from live NVML telemetry.

    shrink (x ``shrink``) when temp > ``temp_hi`` or windowed SW_Power_Cap duty >
    ``cap_hi``; grow back (x ``grow``) toward ``base_ms`` when both are comfortably low.
    """

    def __init__(self, base_ms: float = 8.0, min_ms: float = 2.0, max_ms: Optional[float] = None,
                 temp_hi: float = 80.0, cap_hi: float = 0.9, cap_lo: float = 0.3,
                 shrink: float = 0.5, grow: float = 1.25, window: int = 10):
        self.base_ms = base_ms
        self.min_ms = min_ms
        self.max_ms = max_ms or base_ms
        self.temp_hi, self.cap_hi, self.cap_lo = temp_hi, cap_hi, cap_lo
        self.shrink, self.grow = shrink, grow
        self.budget_ms = base_ms
        self._cap: Dict[int, Deque[int]] = collections.defaultdict(lambda: collections.deque(maxlen=window))
        self.events: List[Tuple[float, float, str]] = []

    def update(self, samples: Dict[int, object]) -> float:
        if not samples:
            return self.budget_ms
        hot = False
        capped = False
        cool = True
        for g, s in samples.items():
            self._cap[g].append(int(getattr(s, "sw_power_cap", False)))
            duty = sum(self._cap[g]) / len(self._cap[g])
            if s.temp_c > self.temp_hi:
                hot = True
            if duty > self.cap_hi:
                capped = True
            if duty > self.cap_lo or s.temp_c > self.temp_hi - 5:
                cool = False
        old = self.budget_ms
        if hot or capped:
            self.budget_ms = max(self.min_ms, self.budget_ms * self.shrink)
        elif cool:
            self.budget_ms = min(self.max_ms, self.budget_ms * self.grow)
        if self.budget_ms != old:
            self.events.append((time.perf_counter(), self.budget_ms, "hot" if hot else ("cap" if capped else "cool")))
        return self.budget_ms


# ---------------------------------------------------------------------------
# Watt-balanced heterogeneous interleaver
# ---------------------------------------------------------------------------
@dataclass
class HighJob:
    """A HIGH_PWR job decomposed into sequential sub-steps (layers / DiT steps / prefill chunks)."""
    job_id: str
    steps: List[Callable[[], object]]
    step_ms: List[float]
    stage: str = "PREFILL"
    on_done: Optional[Callable[[], None]] = None
    _next: int = 0

    @property
    def done(self):
        return self._next >= len(self.steps)


@dataclass
class LowStream:
    """A LOW_PWR stream of repeated micro-steps (AR decode / talker / vocoder / DMA)."""
    stream_id: str
    step: Callable[[], object]
    n_steps: int
    step_ms: float
    stage: str = "DECODE"
    _done_steps: int = 0

    @property
    def done(self):
        return self._done_steps >= self.n_steps


class PowerAwareScheduler:
    """Watt-balanced dispatcher of HIGH_PWR jobs and LOW_PWR streams on one device/stream.

    Policies
    --------
    ``batch_first`` : drain every pending HIGH job, then run LOW streams (naive).
    ``fifo``        : one HIGH job to completion, then one round of LOW steps, repeat.
    ``interleave``  : ZipPower — HIGH sub-steps are packed into chunks of at most
                      ``chunk_budget_ms`` (estimated), each followed by one round of LOW
                      micro-steps (one step per active LOW stream); keeps HIGH bursts
                      inside the PMU averaging window and bounds decode ITL.
    ``low_ratio``   : minimum LOW time per HIGH chunk as a fraction of the chunk (0 = one
                      LOW round only). When LOW work runs out, HIGH continues back to back.

    ``plan()`` returns the dispatch order without executing (for StageDAG / external
    engines); ``run()`` executes on the current CUDA stream recording CUDA events for
    every LOW step (ITL) and every HIGH job completion (latency).
    """

    def __init__(self, policy: str = "interleave", chunk_budget_ms: float = 8.0,
                 guard: Optional[HeadroomGuard] = None, monitor=None, low_ratio: float = 0.0,
                 sync_every: int = 64):
        assert policy in ("batch_first", "fifo", "interleave")
        self.policy = policy
        self.chunk_budget_ms = chunk_budget_ms
        self.guard = guard
        self.monitor = monitor
        self.low_ratio = low_ratio
        self.sync_every = sync_every
        self.high: Deque[HighJob] = collections.deque()
        self.low: List[LowStream] = []
        self._gate = StagePowerGate(self._budget, enabled=(policy == "interleave"))

    # StageDAG hook protocol (delegates to StagePowerGate)
    def on_ready(self, stage, chunk=None) -> None:
        self._gate.on_ready(stage, chunk)

    def acquire(self, stage):
        return self._gate.acquire(stage)

    def release(self, stage, token=None) -> None:
        self._gate.release(stage, token)

    # ---------------------------------------------------------------- submit
    def submit_high(self, job_id: str, steps: Sequence[Callable], step_ms, stage: str = "PREFILL",
                    on_done=None):
        if not isinstance(step_ms, (list, tuple)):
            step_ms = [float(step_ms)] * len(steps)
        self.high.append(HighJob(job_id, list(steps), list(step_ms), stage, on_done))

    def submit_low(self, stream_id: str, step: Callable, n_steps: int, step_ms: float,
                   stage: str = "DECODE"):
        self.low.append(LowStream(stream_id, step, n_steps, step_ms, stage))

    def submit(self, task_id: str, stage, steps, step_ms, n_steps: int = 1):
        """Generic entry: classify by stage and route to HIGH job or LOW stream."""
        if classify_stage(stage) == HIGH_PWR:
            self.submit_high(task_id, steps if isinstance(steps, (list, tuple)) else [steps], step_ms,
                             str(stage))
        else:
            fn = steps[0] if isinstance(steps, (list, tuple)) else steps
            self.submit_low(task_id, fn, n_steps, float(step_ms if not isinstance(step_ms, (list, tuple))
                                                         else step_ms[0]), str(stage))

    # ------------------------------------------------------------------ plan
    def _budget(self) -> float:
        if self.guard is not None and self.monitor is not None:
            return self.guard.update(self.monitor.latest() or {})
        return self.chunk_budget_ms

    def _iter_plan(self):
        """Yield ('H', job, step_idx) / ('L', stream, step_idx) / ('HDONE', job)."""
        active_low = lambda: [s for s in self.low if not s.done]

        def low_round(min_ms=0.0):
            spent = 0.0
            while True:
                act = active_low()
                if not act:
                    return
                for s in act:
                    yield ("L", s, s._done_steps)
                    s._done_steps += 1
                    spent += s.step_ms
                if spent >= min_ms:
                    return

        if self.policy == "batch_first":
            while self.high:
                j = self.high.popleft()
                while not j.done:
                    yield ("H", j, j._next)
                    j._next += 1
                yield ("HDONE", j)
            while active_low():
                yield from low_round()
            return
        if self.policy == "fifo":
            while self.high or active_low():
                if self.high:
                    j = self.high.popleft()
                    while not j.done:
                        yield ("H", j, j._next)
                        j._next += 1
                    yield ("HDONE", j)
                yield from low_round()
            return
        # interleave
        while self.high or active_low():
            budget = self._budget()
            spent = 0.0
            while self.high and (spent == 0.0 or spent + self.high[0].step_ms[self.high[0]._next] <= budget):
                j = self.high[0]
                yield ("H", j, j._next)
                spent += j.step_ms[j._next]
                j._next += 1
                if j.done:
                    self.high.popleft()
                    yield ("HDONE", j)
            yield from low_round(self.low_ratio * spent)

    def plan(self) -> List[Tuple[str, str, int]]:
        """Dry-run dispatch order as (kind, id, step) tuples; consumes the queues."""
        out = []
        for item in self._iter_plan():
            if item[0] == "H":
                out.append(("H", item[1].job_id, item[2]))
            elif item[0] == "L":
                out.append(("L", item[1].stream_id, item[2]))
            else:
                out.append(("HDONE", item[1].job_id, -1))
        return out

    # ------------------------------------------------------------------- run
    def run(self) -> dict:
        """Execute on the current CUDA device/stream; returns timing (GPU-event based)."""
        import torch
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        low_ev: Dict[str, List] = collections.defaultdict(list)
        high_ev: Dict[str, object] = {}
        n = 0
        t_host0 = time.perf_counter()
        pending_sync: Deque = collections.deque()
        for item in self._iter_plan():
            kind = item[0]
            if kind == "H":
                j, i = item[1], item[2]
                j.steps[i]()
            elif kind == "L":
                s = item[1]
                s.step()
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                low_ev[s.stream_id].append(e)
            else:
                j = item[1]
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                high_ev[j.job_id] = e
                if j.on_done:
                    j.on_done()
            n += 1
            if n % self.sync_every == 0:
                # bounded run-ahead: keep <= 2 sync windows in flight
                e = torch.cuda.Event()
                e.record()
                pending_sync.append(e)
                if len(pending_sync) > 2:
                    pending_sync.popleft().synchronize()
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        end.synchronize()
        makespan = start.elapsed_time(end)
        itl = []
        first_tok = {}
        for sid, evs in low_ev.items():
            ts = [start.elapsed_time(e) for e in evs]
            first_tok[sid] = ts[0] if ts else None
            itl += [b - a for a, b in zip(ts[:-1], ts[1:])]
        hl = {jid: start.elapsed_time(e) for jid, e in high_ev.items()}
        itl_sorted = sorted(itl)

        def pct(p):
            if not itl_sorted:
                return None
            k = min(len(itl_sorted) - 1, max(0, int(math.ceil(p / 100 * len(itl_sorted))) - 1))
            return itl_sorted[k]
        return {"policy": self.policy, "chunk_budget_ms": self.chunk_budget_ms,
                "makespan_ms": makespan, "host_ms": (time.perf_counter() - t_host0) * 1e3,
                "itl_ms": {"p50": pct(50), "p90": pct(90), "p99": pct(99), "max": itl_sorted[-1] if itl else None,
                           "mean": sum(itl) / len(itl) if itl else None, "n": len(itl)},
                "high_job_latency_ms": hl,
                "mean_high_job_latency_ms": (sum(hl.values()) / len(hl)) if hl else None,
                "low_first_step_ms": first_tok}


# ---------------------------------------------------------------------------
# StageDAG runtime gate (on_ready / acquire hook for multi-threaded StageDAG)
# ---------------------------------------------------------------------------
class _StageGateHandle:
    """Context manager returned by ``StagePowerGate.acquire(stage)``."""

    def __init__(self, gate: "StagePowerGate", stage, cls: str):
        self._gate = gate
        self._stage = stage
        self._cls = cls
        self._t0 = time.perf_counter()
        self._released = False

    def release(self):
        if not self._released:
            self._released = True
            self._gate._on_release(self._stage, self._cls, (time.perf_counter() - self._t0) * 1e3)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class StagePowerGate:
    """Thread-safe HIGH_PWR / LOW_PWR interleaving gate for ``StageDAG``.

    Implements the ``on_ready(stage, chunk)`` and ``acquire(stage)`` protocol
    expected by ``zipomni.runtime.stage_graph.StageDAG``:
      * LOW_PWR stages always pass through immediately and decrement pending LOW count.
      * HIGH_PWR stages accumulate wall time since the last LOW yield; once their burst
        exceeds ``chunk_budget_ms`` AND at least one LOW_PWR chunk is ready/running,
        HIGH_PWR yields briefly (bounded by ``max_yield_ms``) so LOW_PWR micro-steps
        interleave inside the PMU window and never suffer head-of-line stalls.
      * Safe whether called as ``with gate.acquire(stage): ...`` OR as a plain
        non-context-manager ``gate.acquire(stage)`` (never deadlocks).
    """

    def __init__(self, budget_fn: Callable[[], float], enabled: bool = True, max_yield_ms: float = 15.0):
        self._budget_fn = budget_fn
        self.enabled = enabled
        self.max_yield_ms = max_yield_ms
        self._cond = threading.Condition()
        self._pending_low: int = 0
        self._active_low: int = 0
        self._high_burst_ms: float = 0.0
        self._last_high_t: float = 0.0
        self.yield_count: int = 0
        self.high_chunks: int = 0
        self.low_chunks: int = 0

    def on_ready(self, stage, chunk=None) -> None:
        if not self.enabled:
            return
        if classify_stage(stage) == LOW_PWR:
            with self._cond:
                self._pending_low += 1
                self._cond.notify_all()

    def acquire(self, stage) -> _StageGateHandle:
        cls = classify_stage(stage)
        if not self.enabled:
            return _StageGateHandle(self, stage, cls)
        with self._cond:
            if cls == LOW_PWR:
                if self._pending_low > 0:
                    self._pending_low -= 1
                self._active_low += 1
                self.low_chunks += 1
            else:
                budget = max(1.0, float(self._budget_fn()))
                if self._high_burst_ms >= budget and (self._pending_low > 0 or self._active_low > 0):
                    self.yield_count += 1
                    deadline = time.perf_counter() + self.max_yield_ms * 1e-3
                    while (self._pending_low > 0 or self._active_low > 0):
                        rem = deadline - time.perf_counter()
                        if rem <= 0:
                            break
                        self._cond.wait(timeout=rem)
                    self._high_burst_ms = 0.0
                self.high_chunks += 1
                self._last_high_t = time.perf_counter()
        return _StageGateHandle(self, stage, cls)

    def _on_release(self, stage, cls: str, elapsed_ms: float) -> None:
        if not self.enabled:
            return
        with self._cond:
            if cls == LOW_PWR:
                self._active_low = max(0, self._active_low - 1)
                self._high_burst_ms = 0.0
                self._cond.notify_all()
            else:
                self._high_burst_ms += elapsed_ms
                self._cond.notify_all()

    def release(self, stage, token=None) -> None:
        """Explicit release hook matching ``StageDAG._release_scheduler(stage, token)``."""
        if isinstance(token, _StageGateHandle):
            token.release()
        else:
            self._on_release(stage, classify_stage(stage), 0.0)


# ---------------------------------------------------------------------------
# Precision policy (energy-proportional)
# ---------------------------------------------------------------------------
class PowerPrecisionPolicy:
    """Regime-adaptive precision: W8A16 decode for M < M*, INT8 TC for M >= M*.

    ``prefer_int8_sustained``: on HIGH phases longer than ``sustained_ms`` use INT8 TC
    even if a stage requests BF16 (INT8 TC delivers >3x more ops per Joule at the
    450 W cap on RTX 4090, Exp P1). Sensitive stages can opt out via ``exact_stages``.
    """

    def __init__(self, model: Optional[PowerModel] = None, prefer_int8_sustained: bool = True,
                 sustained_ms: float = 50.0, exact_stages: Iterable[str] = ("VOCODER",)):
        self.model = model or PowerModel()
        self.prefer_int8_sustained = prefer_int8_sustained
        self.sustained_ms = sustained_ms
        self.exact = {s.upper() for s in exact_stages}
        self._mstar: Dict[Tuple[int, int], int] = {}

    def m_star(self, N: int, K: int) -> int:
        key = (N, K)
        if key not in self._mstar:
            self._mstar[key] = self.model.crossover_M(N, K, power_aware=True)
        return self._mstar[key]

    def choose(self, stage, M: int, N: int, K: int, expected_phase_ms: float = 0.0) -> str:
        name = str(getattr(stage, "name", stage)).upper()
        if any(e in name for e in self.exact):
            return "zipfloat"   # bit-exact path
        if M < self.m_star(N, K):
            return "w8a16"
        if classify_stage(stage) == HIGH_PWR and (self.prefer_int8_sustained
                                                  or expected_phase_ms >= self.sustained_ms):
            return "int8tc"
        return "int8tc"


PrecisionPolicy = PowerPrecisionPolicy  # backwards-compatible alias


# ---------------------------------------------------------------------------
# Facade
# ---------------------------------------------------------------------------
class ZipPowerGovernor:
    """One-stop controller for kernel-arch's StageDAG / ZipPPEngine.

    Typical use::

        gov = ZipPowerGovernor.from_config(cfg.power, devices=[0, 1])
        cal = gov.calibrate_gpus()                     # ~3-4 s probe
        split = gov.pp_split(n_layers=28, fixed_cost=[0, t_lm_head])
        engine = ZipPPEngine(..., layer_split=split)
        ...
        gov.observe_stage_times([t0, t1])              # online EMA re-balance
        dag = StageDAG(..., scheduler=gov)             # on_ready / acquire hook
        sched = gov.make_scheduler()                   # single-stream HIGH/LOW interleaver
        prec = gov.precision_for("THINKER_PREFILL", M, N, K)
    """

    def __init__(self, devices: Sequence[int] = (0, 1), model: Optional[PowerModel] = None,
                 chunk_budget_ms: Optional[float] = None, telemetry_hz: float = 10.0,
                 enable_guard: bool = True, temp_hi_c: float = 80.0, cap_hi_pct: float = 90.0,
                 interleave: bool = True):
        self.devices = list(devices)
        self.model = model or PowerModel()
        if chunk_budget_ms is None:
            # keep >= 90% of attainable interleave clock gain (tau fitted in Exp P2/P4)
            c = self.model.max_interleave_chunk_ms("prefill_bf16", "decode_bf16", 0.9)
            chunk_budget_ms = float(min(max(c, 4.0), 20.0))
        self.chunk_budget_ms = float(chunk_budget_ms)
        self.telemetry_hz = float(telemetry_hz)
        self.interleave = bool(interleave)
        self.monitor = None
        self.guard = HeadroomGuard(
            base_ms=self.chunk_budget_ms, temp_hi=temp_hi_c, cap_hi=cap_hi_pct / 100.0
        ) if enable_guard else None
        self.calibration: Optional[CalibrationResult] = None
        self.pp: Optional[FreqBalancedPP] = None
        self.precision = PowerPrecisionPolicy(self.model)
        self.gate = StagePowerGate(self.current_budget_ms, enabled=self.interleave)

    @classmethod
    def from_config(cls, power_cfg, devices: Sequence[int] = (0, 1),
                    model: Optional[PowerModel] = None) -> "ZipPowerGovernor":
        """Construct directly from ``zipomni.config.PowerConfig``."""
        m = model or PowerModel()
        if hasattr(power_cfg, "pmu_window_ms") and power_cfg.pmu_window_ms:
            m.tau_pmu_ms = float(power_cfg.pmu_window_ms)
        return cls(
            devices=devices,
            model=m,
            chunk_budget_ms=getattr(power_cfg, "chunk_budget_ms", None),
            telemetry_hz=getattr(power_cfg, "telemetry_hz", 10.0),
            enable_guard=bool(getattr(power_cfg, "enable", True)),
            temp_hi_c=getattr(power_cfg, "thermal_guard_c", 80.0),
            cap_hi_pct=getattr(power_cfg, "pwrcap_guard_pct", 90.0),
            interleave=bool(getattr(power_cfg, "interleave", True)),
        )

    # StageDAG hook protocol (on_ready / acquire / release)
    def on_ready(self, stage, chunk=None) -> None:
        self.gate.on_ready(stage, chunk)

    def acquire(self, stage) -> _StageGateHandle:
        return self.gate.acquire(stage)

    def release(self, stage, token=None) -> None:
        self.gate.release(stage, token)

    # telemetry
    def start(self):
        from .telemetry import NVMLTelemetryMonitor
        if self.monitor is None:
            self.monitor = NVMLTelemetryMonitor(devices=self.devices, hz=self.telemetry_hz)
        self.monitor.start()
        return self

    def stop(self):
        if self.monitor is not None:
            self.monitor.stop()
        return self

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # calibration / PP
    def calibrate_gpus(self, duration_s: float = 3.0, **kw) -> CalibrationResult:
        self.calibration = calibrate_gpus(self.devices, duration_s, **kw)
        return self.calibration

    def pp_weights(self) -> List[float]:
        if self.calibration is None:
            return [1.0 / len(self.devices)] * len(self.devices)
        return list(self.calibration.pp_weights)

    def pp_split(self, n_layers: int, fixed_cost: Optional[Sequence[float]] = None,
                 rates: Optional[Sequence[float]] = None) -> List[int]:
        """Freq-balanced split. ``fixed_cost`` is in units of 'layers on a weight-1 GPU'."""
        r = list(rates) if rates is not None else self.pp_weights()
        self.pp = FreqBalancedPP(n_layers, r, fixed_cost)
        return list(self.pp.split)

    def observe_stage_times(self, stage_times: Sequence[float],
                            split: Optional[Sequence[int]] = None) -> List[int]:
        if self.pp is None:
            raise RuntimeError("call pp_split first")
        return self.pp.observe(stage_times, split)

    def observe_pp_stats(self, pp_stats: dict, split: Optional[Sequence[int]] = None) -> List[int]:
        """Convenience adapter for ``ZipPPEngine.stats()`` dicts."""
        if split is None and "layer_split" in pp_stats:
            split = pp_stats["layer_split"]
        if "per_device_busy_ms" in pp_stats:
            ts = list(pp_stats["per_device_busy_ms"])
        elif "stage_ms" in pp_stats:
            ts = list(pp_stats["stage_ms"])
        elif "busy_ms" in pp_stats:
            b = pp_stats["busy_ms"]
            ts = [b[k] for k in sorted(b)] if isinstance(b, dict) else list(b)
        else:
            raise KeyError("pp_stats must contain 'per_device_busy_ms', 'stage_ms', or 'busy_ms'")
        return self.observe_stage_times(ts, split)

    def rebalance_pp_engine(self, engine) -> List[int]:
        """Observe ``engine.stats()`` and call ``engine.set_split(new_split)`` if changed."""
        st = engine.stats()
        if not st:
            return list(engine.split)
        if self.pp is None:
            self.pp_split(len(engine.layers))
        new_split = self.observe_pp_stats(st)
        if list(new_split) != list(engine.split):
            engine.set_split(new_split)
        return new_split

    # scheduling / precision
    def power_class(self, stage) -> str:
        return classify_stage(stage)

    def make_scheduler(self, policy: str = "interleave", adaptive: bool = True, **kw) -> PowerAwareScheduler:
        eff_policy = policy if self.interleave else "batch_first"
        return PowerAwareScheduler(policy=eff_policy, chunk_budget_ms=self.chunk_budget_ms,
                                   guard=self.guard if adaptive else None,
                                   monitor=self.monitor if adaptive else None, **kw)

    def precision_for(self, stage, M: int, N: int, K: int, expected_phase_ms: float = 0.0) -> str:
        return self.precision.choose(stage, M, N, K, expected_phase_ms)

    def current_budget_ms(self) -> float:
        if self.guard is not None and self.monitor is not None:
            return self.guard.update(self.monitor.latest() or {})
        return self.chunk_budget_ms

    def report(self) -> dict:
        d = {"chunk_budget_ms": self.chunk_budget_ms, "interleave": self.interleave,
             "gate": {"yield_count": self.gate.yield_count, "high_chunks": self.gate.high_chunks,
                      "low_chunks": self.gate.low_chunks},
             "model": self.model.to_dict()}
        if self.calibration:
            d["calibration"] = self.calibration.to_dict()
        if self.pp:
            d["pp"] = {"split": self.pp.split, "rates": self.pp.rates, "fixed": self.pp.fixed,
                       "history": self.pp.history}
        if self.monitor:
            d["telemetry"] = self.monitor.summary()
        return d


__all__ = ["ZipPowerGovernor", "PowerAwareScheduler", "StagePowerGate", "FreqBalancedPP",
           "HeadroomGuard", "PowerPrecisionPolicy", "PrecisionPolicy", "calibrate_gpus",
           "CalibrationResult", "GPUCalibration", "classify_stage",
           "classify_by_arithmetic_intensity", "HighJob", "LowStream", "HIGH_PWR", "LOW_PWR"]
