"""40Hz NVML GPU telemetry sampler for ZipMP v3 (VRAM, power, SM clock, SW_Power_Cap throttle)."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class NVMLTelemetryMonitor:
    def __init__(self, gpu_ids: list[int], hz: float = 40.0) -> None:
        self.gpu_ids = list(gpu_ids)
        self.interval_s = 1.0 / max(1.0, float(hz))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []
        self._t0 = 0.0
        self._ok = False

    def start(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handles = {gid: pynvml.nvmlDeviceGetHandleByIndex(gid) for gid in self.gpu_ids}
            self._ok = True
        except Exception:
            self._ok = False
            return
        self._t0 = time.perf_counter()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        nv = self._pynvml
        sw_pcap = getattr(nv, "nvmlClocksThrottleReasonSwPowerCap", 0x4)
        hw_slow = getattr(nv, "nvmlClocksThrottleReasonHwSlowdown", 0x8)
        hw_therm = getattr(nv, "nvmlClocksThrottleReasonHwThermalSlowdown", 0x40)
        sw_therm = getattr(nv, "nvmlClocksThrottleReasonSwThermalSlowdown", 0x20)
        while not self._stop.is_set():
            ts = time.perf_counter() - self._t0
            row: dict[str, Any] = {"t_s": round(ts, 3), "gpus": {}}
            for gid, h in self._handles.items():
                try:
                    mem = nv.nvmlDeviceGetMemoryInfo(h)
                    pwr_w = nv.nvmlDeviceGetPowerUsage(h) / 1000.0
                    sm_mhz = nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)
                    util = nv.nvmlDeviceGetUtilizationRates(h)
                    temp = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
                    thr = nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)
                    row["gpus"][str(gid)] = {
                        "vram_mib": round(mem.used / (1024.0 * 1024.0), 1),
                        "power_w": round(pwr_w, 2),
                        "sm_mhz": int(sm_mhz),
                        "gpu_util": int(util.gpu),
                        "temp_c": int(temp),
                        "sw_power_cap": bool(thr & sw_pcap),
                        "hw_slowdown": bool(thr & (hw_slow | hw_therm | sw_therm)),
                    }
                except Exception:
                    pass
            self.samples.append(row)
            self._stop.wait(self.interval_s)

    def stop_and_summarize(self, out_path: str | Path | None = None) -> dict[str, Any]:
        if not self._ok:
            return {"enabled": False}
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        try:
            self._pynvml.nvmlShutdown()
        except Exception:
            pass

        summary: dict[str, Any] = {
            "enabled": True,
            "num_samples": len(self.samples),
            "duration_s": round(self.samples[-1]["t_s"], 2) if self.samples else 0.0,
            "per_gpu": {},
        }
        for gid in self.gpu_ids:
            gs = str(gid)
            pts = [s["gpus"][gs] for s in self.samples if gs in s["gpus"]]
            if not pts:
                continue
            # Active samples = GPU utilization >= 50% (steady compute telemetry)
            act = [p for p in pts if p["gpu_util"] >= 50] or pts
            pwrs = [p["power_w"] for p in act]
            clks = [p["sm_mhz"] for p in act]
            vrams = [p["vram_mib"] for p in pts]
            temps = [p["temp_c"] for p in act]
            sw_pct = 100.0 * sum(1 for p in act if p["sw_power_cap"]) / max(1, len(act))
            hw_pct = 100.0 * sum(1 for p in act if p["hw_slowdown"]) / max(1, len(act))
            summary["per_gpu"][gs] = {
                "peak_vram_mib": round(max(vrams), 1),
                "peak_vram_gib": round(max(vrams) / 1024.0, 2),
                "active_samples": len(act),
                "mean_power_w": round(sum(pwrs) / len(pwrs), 1),
                "peak_power_w": round(max(pwrs), 1),
                "mean_sm_mhz": round(sum(clks) / len(clks), 1),
                "min_sm_mhz": int(min(clks)),
                "max_sm_mhz": int(max(clks)),
                "max_temp_c": int(max(temps)),
                "sw_power_cap_pct": round(sw_pct, 2),
                "hw_throttle_pct": round(hw_pct, 2),
            }
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"summary": summary, "trace_stride10": self.samples[::10]}, indent=2))
        return summary
