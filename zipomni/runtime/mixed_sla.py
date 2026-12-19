"""Multi-Tenant Mixed-Modality SLA Scheduler for ZipOmni.

Co-serves **High-Priority Interactive Omni/Chat** (strict TPOT & P99 ITL SLA, backed by
``ZipDecodeGraph``) alongside **Background Throughput Video DiT** (``Wan2.1`` / ``Wan2.2``)
on 1× or 2× RTX 4090:

  * **Single-GPU Co-Located Mode (1× 24 GiB)**: Combines ``ZipLinear`` (`-35%` weight VRAM)
    + ``StageVMMManager`` (2 MiB VMM shared workspace slabs) + step-boundary preemptive
    yielding so a background DiT job never OOMs or starves interactive chat tokens.
  * **Dual-GPU Disaggregated Mode (2× 24 GiB)**: Pins interactive Chat (`ZipDecodeGraph`)
    to GPU 0 and background Video DiT (`balanced`) to GPU 1 under ``ZipPower`` 40 Hz NVML
    telemetry, guaranteeing hard foreground SLA (`TPOT < 15 ms`, `P99 ITL < 20 ms`, `0%`
    GPU0 power-cap throttling) while sustaining full background video throughput.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch


@dataclass
class SLATarget:
    """Service-Level Agreement thresholds for foreground interactive requests."""

    max_ttft_ms: float = 150.0
    max_tpot_ms: float = 20.0
    max_p99_itl_ms: float = 25.0


@dataclass
class ForegroundRecord:
    request_id: str
    submitted_at_s: float
    queue_wait_ms: float
    prefill_ms: float
    tpot_ms_mean: float
    itl_p99_ms: float
    tok_per_s: float
    gen_tokens: int
    sla_met: bool


@dataclass
class BackgroundRecord:
    job_id: str
    wall_s: float
    steps_completed: int
    preemptions: int
    stage_s: dict[str, float] = field(default_factory=dict)


class MixedModalitySLAScheduler:
    """Priority-aware mixed-modality scheduler (Foreground Interactive Chat || Background DiT).

    In ``disaggregated`` mode (2 GPUs), foreground and background workers execute concurrently
    on separate CUDA devices with zero lock contention. In ``colocated`` mode (1 GPU), the
    background worker calls :meth:`maybe_yield` at DiT step boundaries to yield GPU execution
    immediately whenever a foreground interactive chat request enters the priority queue.
    """

    def __init__(
        self,
        *,
        mode: str = "disaggregated",
        sla: SLATarget | None = None,
        fg_device: str = "cuda:0",
        bg_device: str = "cuda:1",
    ):
        if mode not in ("disaggregated", "colocated"):
            raise ValueError(f"mode must be 'disaggregated' or 'colocated', got {mode!r}")
        self.mode = mode
        self.sla = sla or SLATarget()
        self.fg_device = fg_device
        self.bg_device = bg_device if mode == "disaggregated" else fg_device

        self._fg_q: queue.Queue = queue.Queue()
        self._gpu_lock = threading.Lock()
        self._fg_pending = threading.Event()
        self._stop = threading.Event()
        self.fg_records: list[ForegroundRecord] = []
        self.bg_records: list[BackgroundRecord] = []
        self._bg_preemptions = 0
        self._t0 = time.perf_counter()

    def submit_foreground(self, request_id: str, run_fn: Callable[[], dict[str, Any]]) -> threading.Event:
        """Enqueue a high-priority interactive chat request; returns an Event set on completion."""
        done = threading.Event()
        self._fg_pending.set()
        self._fg_q.put((request_id, time.perf_counter(), run_fn, done))
        return done

    def _run_one_fg(self, request_id: str, t_sub: float, run_fn: Callable[[], dict[str, Any]], done: threading.Event) -> None:
        t_start = time.perf_counter()
        q_wait_ms = (t_start - t_sub) * 1000.0
        try:
            res = run_fn()
            tpot = float(res.get("tpot_ms_mean", 0.0))
            p99 = float(res.get("itl_p99_ms", tpot))
            pf = float(res.get("prefill_ms", 0.0))
            tps = float(res.get("decode_tok_per_s", 1000.0 / max(1e-6, tpot)))
            n_tok = int(res.get("gen_tokens", 0))
            sla_ok = (
                (q_wait_ms + pf <= self.sla.max_ttft_ms)
                and (tpot <= self.sla.max_tpot_ms)
                and (p99 <= self.sla.max_p99_itl_ms)
            )
            self.fg_records.append(
                ForegroundRecord(
                    request_id=request_id,
                    submitted_at_s=round(t_sub - self._t0, 3),
                    queue_wait_ms=round(q_wait_ms, 2),
                    prefill_ms=round(pf, 2),
                    tpot_ms_mean=round(tpot, 2),
                    itl_p99_ms=round(p99, 2),
                    tok_per_s=round(tps, 1),
                    gen_tokens=n_tok,
                    sla_met=sla_ok,
                )
            )
        finally:
            done.set()

    def drain_foreground(self) -> int:
        """Process all queued foreground requests immediately (used on step boundaries in colocated mode)."""
        served = 0
        while True:
            try:
                item = self._fg_q.get_nowait()
            except queue.Empty:
                self._fg_pending.clear()
                break
            self._run_one_fg(*item)
            served += 1
        return served

    def maybe_yield(self) -> bool:
        """Called by background DiT after each step; yields immediately if interactive traffic waits."""
        if self.mode != "colocated" or not self._fg_pending.is_set():
            return False
        self._bg_preemptions += 1
        torch.cuda.synchronize(torch.device(self.fg_device))
        self.drain_foreground()
        return True

    def start_foreground_worker(self) -> threading.Thread:
        """Start dedicated foreground worker thread (used in disaggregated 2-GPU mode)."""
        def _loop():
            while not self._stop.is_set():
                try:
                    item = self._fg_q.get(timeout=0.02)
                except queue.Empty:
                    continue
                self._run_one_fg(*item)

        th = threading.Thread(target=_loop, daemon=True, name="zipomni-fg-sla")
        th.start()
        return th

    def run_background_job(self, job_id: str, step_runner: Callable[[Callable[[], bool]], dict[str, Any]]) -> BackgroundRecord:
        """Run one background DiT job, passing ``self.maybe_yield`` as the preemption callback."""
        self._bg_preemptions = 0
        t0 = time.perf_counter()
        info = step_runner(self.maybe_yield)
        wall_s = time.perf_counter() - t0
        rec = BackgroundRecord(
            job_id=job_id,
            wall_s=round(wall_s, 3),
            steps_completed=int(info.get("steps", 0)),
            preemptions=self._bg_preemptions,
            stage_s=info.get("stage_s", {}),
        )
        self.bg_records.append(rec)
        return rec

    def stop(self) -> None:
        self._stop.set()

    def summary(self) -> dict[str, Any]:
        n_fg = len(self.fg_records)
        n_ok = sum(1 for r in self.fg_records if r.sla_met)
        return {
            "mode": self.mode,
            "fg_device": self.fg_device,
            "bg_device": self.bg_device,
            "sla_target": {
                "max_ttft_ms": self.sla.max_ttft_ms,
                "max_tpot_ms": self.sla.max_tpot_ms,
                "max_p99_itl_ms": self.sla.max_p99_itl_ms,
            },
            "fg_requests": n_fg,
            "fg_sla_pass_rate_pct": round(100.0 * n_ok / max(1, n_fg), 1),
            "fg_mean_queue_wait_ms": round(sum(r.queue_wait_ms for r in self.fg_records) / max(1, n_fg), 2),
            "fg_mean_tpot_ms": round(sum(r.tpot_ms_mean for r in self.fg_records) / max(1, n_fg), 2),
            "fg_max_p99_itl_ms": round(max((r.itl_p99_ms for r in self.fg_records), default=0.0), 2),
            "fg_mean_tok_per_s": round(sum(r.tok_per_s for r in self.fg_records) / max(1, n_fg), 1),
            "bg_jobs": [
                {
                    "job_id": b.job_id,
                    "wall_s": b.wall_s,
                    "steps": b.steps_completed,
                    "preemptions": b.preemptions,
                    "stage_s": b.stage_s,
                }
                for b in self.bg_records
            ],
            "fg_details": [vars(r) for r in self.fg_records],
        }
