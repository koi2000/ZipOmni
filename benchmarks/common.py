"""Shared benchmark utilities for ZipOmni evaluation (owned by eval-paper).

Conventions (ALL benchmarks must follow):
  * Every result file is JSON written via `save_result(path, payload)`; it embeds a
    `meta` block (timestamp, host, GPUs, torch/transformers versions, git rev, argv)
    so every paper number is traceable.
  * GPU runs are launched under `flock /tmp/zipomni_gpu.lock ...` by the caller.
  * Power/clock telemetry uses `zipomni.power.telemetry.NVMLTelemetryMonitor` when it
    is available (owned by power-sched); otherwise a minimal in-process pynvml thread
    (`_FallbackNVMLMonitor`) with the same summary keys is used. Both are thread-based,
    10 Hz, no subprocess spawning.
"""
from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
MODELS = Path("/data2/koi/omni_models")
FIXTURES = REPO / "benchmarks" / "fixtures"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


# --------------------------------------------------------------------------- meta
def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "uncommitted"


def run_meta(extra: dict | None = None) -> dict:
    meta: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "argv": sys.argv,
        "git_rev": _git_rev(),
    }
    try:
        import torch
        meta["torch"] = torch.__version__
        meta["cuda"] = torch.version.cuda
        meta["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    for mod in ("transformers", "diffusers"):
        try:
            meta[mod] = __import__(mod).__version__
        except Exception:
            pass
    if extra:
        meta.update(extra)
    return meta


def save_result(path: str | os.PathLike, payload: dict, meta_extra: dict | None = None) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = RESULTS / p
    p.parent.mkdir(parents=True, exist_ok=True)
    out = {"meta": run_meta(meta_extra), **payload}
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2, default=_json_default)
    os.replace(tmp, p)
    return p


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    try:
        import torch
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
    except Exception:
        pass
    return str(o)


# ------------------------------------------------------------------------- timing
def cuda_sync_all():
    import torch
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


class StageTimer:
    """Wall-clock stage timer (synchronizes all GPUs at boundaries when sync=True)."""

    def __init__(self, sync: bool = True):
        self.sync = sync
        self.t0 = time.perf_counter()
        self.stages: dict[str, float] = {}
        self.events: list[tuple[str, float]] = []

    def now(self) -> float:
        return time.perf_counter() - self.t0

    def mark(self, name: str):
        if self.sync:
            cuda_sync_all()
        self.events.append((name, self.now()))

    @contextmanager
    def stage(self, name: str):
        if self.sync:
            cuda_sync_all()
        t = time.perf_counter()
        try:
            yield
        finally:
            if self.sync:
                cuda_sync_all()
            self.stages[name] = self.stages.get(name, 0.0) + (time.perf_counter() - t)


def peak_vram_gib(reset: bool = False) -> list[float]:
    import torch
    out = []
    for i in range(torch.cuda.device_count()):
        try:
            out.append(torch.cuda.max_memory_allocated(i) / 2**30)
            if reset:
                torch.cuda.reset_peak_memory_stats(i)
        except RuntimeError:
            out.append(0.0)
    return out


def reset_peak_vram():
    import torch
    for i in range(torch.cuda.device_count()):
        try:
            torch.cuda.reset_peak_memory_stats(i)
        except RuntimeError:
            pass


def percentile(xs, q):
    import numpy as np
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, q)) if xs else None


# ---------------------------------------------------------------------- telemetry
class _FallbackNVMLMonitor:
    """Minimal pynvml sampler; used only if zipomni.power is not importable."""

    SW_POWER_CAP = 0x4
    HW_SLOWDOWN = 0x8
    SW_THERMAL = 0x20
    HW_THERMAL = 0x40

    def __init__(self, devices=(0, 1), hz: float = 10.0):
        import pynvml
        self.nv = pynvml
        pynvml.nvmlInit()
        self.devices = list(devices)
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(d) for d in self.devices]
        self.period = 1.0 / hz
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._th = None

    def start(self):
        self._stop.clear()
        self.samples = []
        self.t0 = time.perf_counter()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def _loop(self):
        nv = self.nv
        while not self._stop.is_set():
            t = time.perf_counter() - self.t0
            for d, h in zip(self.devices, self.handles):
                try:
                    reasons = nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)
                    self.samples.append({
                        "t": t, "gpu": d,
                        "power_w": nv.nvmlDeviceGetPowerUsage(h) / 1000.0,
                        "sm_clock_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                        "temp_c": nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
                        "util_gpu": nv.nvmlDeviceGetUtilizationRates(h).gpu,
                        "sw_power_cap": bool(reasons & self.SW_POWER_CAP),
                        "thermal": bool(reasons & (self.SW_THERMAL | self.HW_THERMAL)),
                    })
                except Exception:
                    pass
            self._stop.wait(self.period)

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join()
        return self.summary()

    def summary(self) -> dict:
        out = {"duration_s": (time.perf_counter() - self.t0), "per_gpu": {}}
        tot_e = 0.0
        for d in self.devices:
            s = [x for x in self.samples if x["gpu"] == d]
            if len(s) < 2:
                continue
            e = sum(0.5 * (a["power_w"] + b["power_w"]) * (b["t"] - a["t"]) for a, b in zip(s, s[1:]))
            busy = [x for x in s if x["util_gpu"] > 0] or s
            g = {
                "energy_j": e,
                "mean_power_w": sum(x["power_w"] for x in s) / len(s),
                "max_power_w": max(x["power_w"] for x in s),
                "mean_sm_clock_mhz": sum(x["sm_clock_mhz"] for x in s) / len(s),
                "mean_sm_clock_busy_mhz": sum(x["sm_clock_mhz"] for x in busy) / len(busy),
                "sw_power_cap_pct": 100.0 * sum(x["sw_power_cap"] for x in s) / len(s),
                "thermal_pct": 100.0 * sum(x["thermal"] for x in s) / len(s),
                "max_temp_c": max(x["temp_c"] for x in s),
                "n_samples": len(s),
            }
            tot_e += e
            out["per_gpu"][str(d)] = g
        out["total_energy_j"] = tot_e
        return out

    def trace(self) -> list[dict]:
        return list(self.samples)


class Telemetry:
    """Uniform facade: prefers power-sched's NVMLTelemetryMonitor."""

    def __init__(self, devices=(0, 1), hz: float = 10.0):
        self.impl = None
        self.kind = "fallback"
        try:
            from zipomni.power.telemetry import NVMLTelemetryMonitor  # type: ignore
            self.impl = NVMLTelemetryMonitor(devices=list(devices), hz=hz)
            # power-sched API: start()/stop()/summary()/mark()/add_work()/trace_rows()
            self.kind = "zipomni.power"
        except Exception:
            self.impl = _FallbackNVMLMonitor(devices, hz)

    def __enter__(self):
        self.impl.start()
        return self

    def __exit__(self, *a):
        self.result = self.impl.stop()
        if not isinstance(self.result, dict):
            try:
                self.result = self.impl.summary()
            except Exception:
                self.result = {}
        if hasattr(self.result, "to_dict"):
            self.result = self.result.to_dict()

    def trace(self):
        for name in ("trace_rows", "trace", "get_trace", "samples"):
            v = getattr(self.impl, name, None)
            if v is None:
                continue
            return v() if callable(v) else v
        return []


def save_trace_csv(path: str | os.PathLike, samples: list[dict]) -> Path | None:
    if not samples:
        return None
    import csv
    p = Path(path)
    if not p.is_absolute():
        p = RESULTS / p
    p.parent.mkdir(parents=True, exist_ok=True)
    keys = list(samples[0].keys())
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(samples)
    return p
