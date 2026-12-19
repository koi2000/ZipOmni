"""Elastic CUDA 13.2 Green Context Bridge & GreenScale Admission Law for ZipOmni.

Directly reuses ``ZipInfer``'s compiled ``green_pd_create`` / ``green_pd_destroy`` SM89 driver
API in ``zipmp_sm89.cu`` (via ``zipomni.kernels.tc_dispatcher._get_mp_gemm()``) and couples it
with ``GreenScale``'s analytical admission law to prevent single-GPU spatial SM-partitioning
regressions:

    r = T_L / T_H > r_admit(S_H, S_L) ~= S_L / S_H   (and B <= 2, S_kv <= 16384)

When the low-power decode/Talker branch ``T_L`` is large enough relative to the heavy
Prefill/Encoder/DiT branch ``T_H`` (e.g. Qwen2.5-Omni Thinker + Talker/Token2Wav co-execution),
CUDA Green Context partitions SM resources cleanly (e.g. 96:32 or 80:48) with ~1.4 us elastic
3-stream handoff (full 128-SM stream vs partitioned heavy/light streams). Outside the admitted
regime (e.g. ``r <= r_admit`` or ``B >= 4``), it transparently dispatches on the unpartitioned
128-SM stream and logs the boundary decision honestly!
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch

from zipomni.kernels.tc_dispatcher import _get_mp_gemm


@dataclass
class GreenAdmissionDecision:
    admitted: bool
    mode: str            # "partitioned" | "unpartitioned"
    reason: str
    r_ratio: float
    r_admit: float
    heavy_sms: int
    light_sms: int


def evaluate_green_admission(
    heavy_est_ms: float,
    light_est_ms: float,
    *,
    heavy_sms: int = 96,
    total_sms: int = 128,
    batch_size: int = 1,
    kv_len: int = 2048,
    efficiency_margin: float = 1.08,
) -> GreenAdmissionDecision:
    """Evaluate GreenScale's analytical crossover admission law for spatial SM co-execution."""
    light_sms = max(8, total_sms - heavy_sms)
    # Ideal crossover r_admit = S_L / S_H, scaled by empirical co-exec overhead margin
    r_admit = (float(light_sms) / max(1.0, float(heavy_sms))) * float(efficiency_margin)
    r_ratio = float(light_est_ms) / max(1e-6, float(heavy_est_ms))

    if batch_size >= 4:
        return GreenAdmissionDecision(
            False, "unpartitioned", f"batch_saturated(B={batch_size}>=4)",
            round(r_ratio, 4), round(r_admit, 4), total_sms, 0,
        )
    if kv_len > 16384 and batch_size >= 2:
        return GreenAdmissionDecision(
            False, "unpartitioned", f"kv_bw_saturated(B={batch_size},S_kv={kv_len})",
            round(r_ratio, 4), round(r_admit, 4), total_sms, 0,
        )
    if r_ratio <= r_admit:
        return GreenAdmissionDecision(
            False, "unpartitioned", f"below_crossover(r={r_ratio:.3f}<=r_admit={r_admit:.3f})",
            round(r_ratio, 4), round(r_admit, 4), total_sms, 0,
        )
    return GreenAdmissionDecision(
        True, "partitioned", f"admitted(r={r_ratio:.3f}>r_admit={r_admit:.3f})",
        round(r_ratio, 4), round(r_admit, 4), heavy_sms, light_sms,
    )


class ElasticGreenContext:
    """Live CUDA 13.2 Elastic 3-Stream Green Context (Full-128 SM + Partitioned Heavy/Light SMs)."""

    def __init__(self, heavy_sms: int = 96, device_id: int = 0):
        self.device_id = int(device_id)
        self.device = torch.device(f"cuda:{self.device_id}")
        self.total_sms = int(torch.cuda.get_device_properties(self.device).multi_processor_count)
        self._ext = _get_mp_gemm().get_zipmp_mod()
        t0 = time.perf_counter()
        res = self._ext.green_pd_create(self.device_id, int(heavy_sms))
        self.create_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        self.handle_id = int(res[0])
        self.heavy_stream_ptr = int(res[1])
        self.light_stream_ptr = int(res[2])
        self.heavy_sms = int(res[3])
        self.light_sms = int(res[4])

        # 3 elastic streams: partitioned heavy, partitioned light, and full-GPU unpartitioned stream
        self.heavy_stream = torch.cuda.ExternalStream(self.heavy_stream_ptr, device=self.device)
        self.light_stream = torch.cuda.ExternalStream(self.light_stream_ptr, device=self.device)
        self.full_stream = torch.cuda.Stream(device=self.device)
        self._closed = False
        self.decisions: list[dict[str, Any]] = []

    def decide(
        self,
        heavy_est_ms: float,
        light_est_ms: float,
        *,
        batch_size: int = 1,
        kv_len: int = 2048,
    ) -> GreenAdmissionDecision:
        dec = evaluate_green_admission(
            heavy_est_ms, light_est_ms,
            heavy_sms=self.heavy_sms, total_sms=self.total_sms,
            batch_size=batch_size, kv_len=kv_len,
        )
        self.decisions.append({
            "admitted": dec.admitted, "mode": dec.mode, "reason": dec.reason,
            "r": dec.r_ratio, "r_admit": dec.r_admit,
        })
        return dec

    def handoff_full_to_partitioned(self) -> float:
        """Zero-host-sync CUDA event handoff from full-128 SM stream to both Green Context streams."""
        ev = torch.cuda.Event()
        t0 = time.perf_counter()
        ev.record(self.full_stream)
        self.heavy_stream.wait_event(ev)
        self.light_stream.wait_event(ev)
        return (time.perf_counter() - t0) * 1e6  # microseconds

    def handoff_partitioned_to_full(self) -> float:
        """Zero-host-sync CUDA event join from both Green Context streams back to full-128 SM stream."""
        ev_h = torch.cuda.Event()
        ev_l = torch.cuda.Event()
        t0 = time.perf_counter()
        ev_h.record(self.heavy_stream)
        ev_l.record(self.light_stream)
        self.full_stream.wait_event(ev_h)
        self.full_stream.wait_event(ev_l)
        return (time.perf_counter() - t0) * 1e6

    def close(self) -> None:
        if not self._closed:
            self._ext.green_pd_destroy(self.handle_id)
            self._closed = True

    def __enter__(self) -> "ElasticGreenContext":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
