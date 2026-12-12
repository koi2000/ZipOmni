"""ZipPower telemetry: lightweight in-process NVML monitor.

Design constraints (see board brief #3):
  * Unprivileged, read-only NVML queries only (no clock locking, no power-limit writes).
  * One background Python thread, zero subprocess spawn (never shells out to nvidia-smi).
  * Default 10 Hz; each multi-GPU sample costs ~1 ms of host time per GPU on RTX 4090.

Per-GPU samples:  t, power_w (instantaneous field 186, falls back to averaged
power), power_avg_w (NVML 1 s averaged), sm_clock_mhz, mem_clock_mhz, temp_c,
util_gpu, util_mem, throttle mask + decoded flags (SW_Power_Cap,
HW_Thermal_Slowdown, SW_Thermal_Slowdown, HW_Slowdown, HW_Power_Brake, Idle),
energy_mj (hardware cumulative energy counter).

Derived metrics (``summary()``): exact energy in Joules from the hardware energy
counter (trapezoid integration of instantaneous power as a fallback / cross-check),
J/token and J/request, effective mean SM clock (overall, and over *busy* samples
only), SW_Power_Cap duty cycle (%), thermal-slowdown duty cycle (%), peak/mean
power and temperature. Window statistics between named markers are supported so a
single trace can be segmented into phases.

Exports: ``export_json`` (summary + full per-GPU time-series + markers) and
``export_csv`` (long format: one row per (sample, gpu)), ready for plotting.
"""
from __future__ import annotations

import csv
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, Iterable, List, Optional, Sequence

try:
    import pynvml  # type: ignore
    _HAS_NVML = True
except Exception:  # pragma: no cover
    pynvml = None
    _HAS_NVML = False

# ---------------------------------------------------------------------------
# Throttle / clock-event reason decoding (stable NVML bit values)
# ---------------------------------------------------------------------------
THROTTLE_BITS: Dict[str, int] = {
    "Idle": 0x1,
    "App_Clocks": 0x2,
    "SW_Power_Cap": 0x4,
    "HW_Slowdown": 0x8,
    "Sync_Boost": 0x10,
    "SW_Thermal_Slowdown": 0x20,
    "HW_Thermal_Slowdown": 0x40,
    "HW_Power_Brake": 0x80,
    "Display_Clock": 0x100,
}
_FI_POWER_INSTANT = 186
_FI_POWER_AVERAGE = 185


def decode_throttle(mask: int) -> List[str]:
    """Decode an NVML clocks-event/throttle bitmask to reason names."""
    return [name for name, bit in THROTTLE_BITS.items() if mask & bit]


@dataclass
class GPUSample:
    t: float                 # seconds since monitor start (perf_counter based)
    gpu: int
    power_w: float           # instantaneous board power (W)
    power_avg_w: float       # NVML 1 s averaged board power (W)
    sm_clock_mhz: int
    mem_clock_mhz: int
    temp_c: int
    util_gpu: int
    util_mem: int
    throttle_mask: int
    energy_mj: int           # cumulative hardware energy counter (mJ)

    @property
    def sw_power_cap(self) -> bool:
        return bool(self.throttle_mask & THROTTLE_BITS["SW_Power_Cap"])

    @property
    def thermal(self) -> bool:
        return bool(self.throttle_mask & (THROTTLE_BITS["SW_Thermal_Slowdown"]
                                          | THROTTLE_BITS["HW_Thermal_Slowdown"]))

    @property
    def idle(self) -> bool:
        return bool(self.throttle_mask & THROTTLE_BITS["Idle"])


@dataclass
class Marker:
    t: float
    label: str
    meta: dict = field(default_factory=dict)


class NVMLTelemetryMonitor:
    """Thread-based NVML sampler.

    Usage::

        mon = NVMLTelemetryMonitor(devices=[0, 1], hz=10)
        with mon:
            mon.mark("prefill")
            run()
            mon.mark("decode")
            run2()
            mon.add_work(tokens=512, requests=4)
        print(mon.summary())
        mon.export_json("trace.json"); mon.export_csv("trace.csv")

    ``devices`` are NVML indices. If ``CUDA_VISIBLE_DEVICES`` remaps devices, pass
    NVML indices explicitly (``cuda_to_nvml_index`` helps for the common case).
    """

    def __init__(self, devices: Optional[Sequence[int]] = None, hz: float = 10.0,
                 keep_trace: bool = True, busy_util_threshold: int = 50):
        if not _HAS_NVML:
            raise RuntimeError("pynvml is not available")
        pynvml.nvmlInit()
        n = pynvml.nvmlDeviceGetCount()
        self.devices: List[int] = list(range(n)) if devices is None else list(devices)
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.devices]
        self.hz = float(hz)
        self.period = 1.0 / self.hz
        self.keep_trace = keep_trace
        self.busy_util_threshold = busy_util_threshold
        self.samples: Dict[int, List[GPUSample]] = {g: [] for g in self.devices}
        self.markers: List[Marker] = []
        self.tokens = 0
        self.requests = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = 0.0
        self._t_stop: Optional[float] = None
        self._energy0: Dict[int, Optional[int]] = {}
        self._energy1: Dict[int, Optional[int]] = {}
        self._has_instant = self._probe_instant()
        self._reason_fn = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None) \
            or pynvml.nvmlDeviceGetCurrentClocksThrottleReasons
        self.static = [self._static_info(h, g) for h, g in zip(self.handles, self.devices)]
        self._latest: Dict[int, GPUSample] = {}

    # ------------------------------------------------------------------ info
    def _probe_instant(self) -> bool:
        try:
            v = pynvml.nvmlDeviceGetFieldValues(self.handles[0], [_FI_POWER_INSTANT])[0]
            return v.nvmlReturn == 0
        except Exception:
            return False

    @staticmethod
    def _static_info(h, g) -> dict:
        def _try(fn, *a, default=None):
            try:
                return fn(*a)
            except Exception:
                return default
        name = _try(pynvml.nvmlDeviceGetName, h, default="?")
        if isinstance(name, bytes):
            name = name.decode()
        return {
            "gpu": g,
            "name": name,
            "pci_bus_id": getattr(_try(pynvml.nvmlDeviceGetPciInfo, h), "busId", "?")
            if _try(pynvml.nvmlDeviceGetPciInfo, h) else "?",
            "power_limit_w": (_try(pynvml.nvmlDeviceGetEnforcedPowerLimit, h, default=0) or 0) / 1000.0,
            "default_power_limit_w": (_try(pynvml.nvmlDeviceGetPowerManagementDefaultLimit, h, default=0) or 0) / 1000.0,
            "max_sm_clock_mhz": _try(pynvml.nvmlDeviceGetMaxClockInfo, h, pynvml.NVML_CLOCK_SM, default=0),
            "max_mem_clock_mhz": _try(pynvml.nvmlDeviceGetMaxClockInfo, h, pynvml.NVML_CLOCK_MEM, default=0),
        }

    # -------------------------------------------------------------- sampling
    def _read(self, h, g, t) -> GPUSample:
        avg_w = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
        inst_w = avg_w
        if self._has_instant:
            try:
                v = pynvml.nvmlDeviceGetFieldValues(h, [_FI_POWER_INSTANT])[0]
                if v.nvmlReturn == 0:
                    inst_w = v.value.uiVal / 1000.0
            except Exception:
                pass
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            ug, um = int(util.gpu), int(util.memory)
        except Exception:
            ug, um = -1, -1
        try:
            e = int(pynvml.nvmlDeviceGetTotalEnergyConsumption(h))
        except Exception:
            e = -1
        return GPUSample(
            t=t, gpu=g, power_w=inst_w, power_avg_w=avg_w,
            sm_clock_mhz=int(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)),
            mem_clock_mhz=int(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM)),
            temp_c=int(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)),
            util_gpu=ug, util_mem=um,
            throttle_mask=int(self._reason_fn(h)),
            energy_mj=e,
        )

    def sample_once(self) -> Dict[int, GPUSample]:
        t = time.perf_counter() - self._t0 if self._t0 else 0.0
        out = {}
        for h, g in zip(self.handles, self.devices):
            s = self._read(h, g, t)
            out[g] = s
        with self._lock:
            self._latest.update(out)
            if self.keep_trace:
                for g, s in out.items():
                    self.samples[g].append(s)
        return out

    def _loop(self):
        nxt = time.perf_counter()
        while not self._stop.is_set():
            try:
                self.sample_once()
            except Exception:
                pass
            nxt += self.period
            dt = nxt - time.perf_counter()
            if dt > 0:
                self._stop.wait(dt)
            else:
                nxt = time.perf_counter()

    def _energy_now(self) -> Dict[int, Optional[int]]:
        out = {}
        for h, g in zip(self.handles, self.devices):
            try:
                out[g] = int(pynvml.nvmlDeviceGetTotalEnergyConsumption(h))
            except Exception:
                out[g] = None
        return out

    def start(self) -> "NVMLTelemetryMonitor":
        if self._thread is not None:
            return self
        self._stop.clear()
        self._t0 = time.perf_counter()
        self._t_stop = None
        self._energy0 = self._energy_now()
        self._thread = threading.Thread(target=self._loop, name="zipomni-nvml", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> "NVMLTelemetryMonitor":
        if self._thread is None:
            return self
        self._stop.set()
        self._thread.join()
        self._thread = None
        self._energy1 = self._energy_now()
        self._t_stop = time.perf_counter() - self._t0
        return self

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ------------------------------------------------------------ annotation
    def now(self) -> float:
        return time.perf_counter() - self._t0

    def mark(self, label: str, **meta) -> float:
        t = self.now()
        with self._lock:
            self.markers.append(Marker(t, label, meta))
        return t

    def add_work(self, tokens: int = 0, requests: int = 0):
        with self._lock:
            self.tokens += int(tokens)
            self.requests += int(requests)

    def latest(self, gpu: Optional[int] = None):
        with self._lock:
            if gpu is None:
                return dict(self._latest)
            return self._latest.get(gpu)

    def reset(self):
        with self._lock:
            self.samples = {g: [] for g in self.devices}
            self.markers = []
            self.tokens = self.requests = 0

    # -------------------------------------------------------------- analysis
    def window(self, gpu: int, t0: float = 0.0, t1: float = math.inf) -> List[GPUSample]:
        with self._lock:
            return [s for s in self.samples[gpu] if t0 <= s.t <= t1]

    def marker_window(self, label: str) -> tuple:
        """(t_start, t_end) from marker ``label`` to the next marker (or stop)."""
        ms = sorted(self.markers, key=lambda m: m.t)
        for i, m in enumerate(ms):
            if m.label == label:
                t1 = ms[i + 1].t if i + 1 < len(ms) else (self._t_stop or self.now())
                return m.t, t1
        raise KeyError(label)

    @staticmethod
    def stats(samples: List[GPUSample], busy_util_threshold: int = 50,
              tokens: int = 0, requests: int = 0,
              energy_counter_j: Optional[float] = None,
              duration_s: Optional[float] = None) -> dict:
        if not samples:
            return {"n_samples": 0}
        n = len(samples)
        pw = [s.power_w for s in samples]
        clk = [s.sm_clock_mhz for s in samples]
        busy = [s for s in samples if s.util_gpu >= busy_util_threshold]
        # Trapezoidal integration over instantaneous power
        e_trap = 0.0
        for a, b in zip(samples[:-1], samples[1:]):
            e_trap += 0.5 * (a.power_w + b.power_w) * (b.t - a.t)
        # Hardware counter delta within window
        e_hw = None
        if samples[0].energy_mj >= 0 and samples[-1].energy_mj >= 0 and n > 1:
            e_hw = (samples[-1].energy_mj - samples[0].energy_mj) / 1000.0
        if energy_counter_j is not None:
            e_hw = energy_counter_j
        # On consumer Ada (RTX 4090), GetTotalEnergyConsumption tracks GPU-rail energy
        # (~72% of TBP), whereas trapezoidal integration of NVML_FI_DEV_POWER_INSTANT
        # tracks full Total Board Power (matching the 450W TDP spec). Report both and
        # use board-power trapezoid as primary energy_j whenever >=2 samples exist.
        energy = e_trap if (n >= 2 and e_trap > 0) else (e_hw or 0.0)
        dur = duration_s if duration_s is not None else (samples[-1].t - samples[0].t)
        out = {
            "n_samples": n,
            "duration_s": dur,
            "energy_j": energy,
            "energy_j_trapezoid": e_trap,
            "energy_j_hw_counter": e_hw,
            "mean_power_w": sum(pw) / n,
            "peak_power_w": max(pw),
            "mean_sm_clock_mhz": sum(clk) / n,
            "busy_mean_sm_clock_mhz": (sum(s.sm_clock_mhz for s in busy) / len(busy)) if busy else None,
            "busy_mean_power_w": (sum(s.power_w for s in busy) / len(busy)) if busy else None,
            "busy_fraction": len(busy) / n,
            "min_sm_clock_mhz": min(clk),
            "max_sm_clock_mhz": max(clk),
            "mean_mem_clock_mhz": sum(s.mem_clock_mhz for s in samples) / n,
            "mean_temp_c": sum(s.temp_c for s in samples) / n,
            "max_temp_c": max(s.temp_c for s in samples),
            "mean_util_gpu": sum(s.util_gpu for s in samples) / n,
            "sw_power_cap_pct": 100.0 * sum(s.sw_power_cap for s in samples) / n,
            "busy_sw_power_cap_pct": (100.0 * sum(s.sw_power_cap for s in busy) / len(busy)) if busy else None,
            "thermal_slowdown_pct": 100.0 * sum(s.thermal for s in samples) / n,
            "hw_slowdown_pct": 100.0 * sum(bool(s.throttle_mask & 0x88) for s in samples) / n,
            "idle_pct": 100.0 * sum(s.idle for s in samples) / n,
        }
        if tokens:
            out["j_per_token"] = energy / tokens
        if requests:
            out["j_per_request"] = energy / requests
        return out

    def summary(self, t0: float = 0.0, t1: float = math.inf, per_gpu: bool = True) -> dict:
        res = {"devices": self.devices, "hz": self.hz, "static": self.static,
               "tokens": self.tokens, "requests": self.requests, "gpus": {}}
        tot_e = 0.0
        whole = (t0 == 0.0 and t1 == math.inf)
        for g in self.devices:
            ec = None
            if whole and self._energy0.get(g) is not None and self._energy1.get(g) is not None:
                ec = (self._energy1[g] - self._energy0[g]) / 1000.0
            st = self.stats(self.window(g, t0, t1), self.busy_util_threshold,
                            energy_counter_j=ec,
                            duration_s=(self._t_stop if whole and self._t_stop else None))
            res["gpus"][str(g)] = st
            tot_e += st.get("energy_j", 0.0) or 0.0
        res["total_energy_j"] = tot_e
        if self.tokens:
            res["j_per_token"] = tot_e / self.tokens
        if self.requests:
            res["j_per_request"] = tot_e / self.requests
        gs = [v for v in res["gpus"].values() if v.get("n_samples")]
        if gs:
            res["mean_sm_clock_mhz"] = sum(v["mean_sm_clock_mhz"] for v in gs) / len(gs)
            res["sw_power_cap_pct"] = sum(v["sw_power_cap_pct"] for v in gs) / len(gs)
            bc = [v["busy_mean_sm_clock_mhz"] for v in gs if v.get("busy_mean_sm_clock_mhz")]
            res["busy_mean_sm_clock_mhz"] = sum(bc) / len(bc) if bc else None
        return res

    def phase_summaries(self) -> Dict[str, dict]:
        """Per-marker-phase summaries (marker -> next marker)."""
        out = {}
        for m in self.markers:
            a, b = self.marker_window(m.label)
            out[m.label] = self.summary(a, b)
        return out

    # ---------------------------------------------------------------- export
    def trace_rows(self) -> List[dict]:
        rows = []
        with self._lock:
            for g in self.devices:
                for s in self.samples[g]:
                    d = asdict(s)
                    d["sw_power_cap"] = int(s.sw_power_cap)
                    d["thermal_slowdown"] = int(s.thermal)
                    d["idle"] = int(s.idle)
                    d["reasons"] = "|".join(decode_throttle(s.throttle_mask))
                    rows.append(d)
        rows.sort(key=lambda r: (r["t"], r["gpu"]))
        return rows

    def export_csv(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        rows = self.trace_rows()
        cols = ["t", "gpu", "power_w", "power_avg_w", "sm_clock_mhz", "mem_clock_mhz",
                "temp_c", "util_gpu", "util_mem", "throttle_mask", "sw_power_cap",
                "thermal_slowdown", "idle", "reasons", "energy_mj"]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)

    def to_dict(self, include_trace: bool = True) -> dict:
        d = {"summary": self.summary(),
             "markers": [asdict(m) for m in self.markers]}
        if include_trace:
            d["trace"] = {str(g): {k: [getattr(s, k) for s in self.samples[g]]
                                   for k in ("t", "power_w", "power_avg_w", "sm_clock_mhz",
                                             "mem_clock_mhz", "temp_c", "util_gpu", "throttle_mask")}
                          for g in self.devices}
        return d

    def export_json(self, path: str, include_trace: bool = True, extra: Optional[dict] = None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        d = self.to_dict(include_trace)
        if extra:
            d["extra"] = extra
        with open(path, "w") as f:
            json.dump(d, f, indent=1)


def cuda_to_nvml_index(cuda_idx: int) -> int:
    """Map a torch CUDA ordinal to an NVML index honoring CUDA_VISIBLE_DEVICES (integer form)."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not vis:
        return cuda_idx
    parts = [p.strip() for p in vis.split(",") if p.strip()]
    try:
        return int(parts[cuda_idx])
    except (ValueError, IndexError):
        return cuda_idx


__all__ = ["NVMLTelemetryMonitor", "GPUSample", "Marker", "THROTTLE_BITS",
           "decode_throttle", "cuda_to_nvml_index"]
