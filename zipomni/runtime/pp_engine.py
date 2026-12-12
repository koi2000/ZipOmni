"""General Pipeline Parallelism Engine: Layer-PP (GPipe / 1F1B) + Disaggregated Stage-PP.

Features:
  * Arbitrary asymmetric ``layer_split = [L_0, ..., L_{P-1}]`` across P GPUs (directly
    re-partitionable online via ``set_split(new_split)`` from ``ZipPowerGovernor``'s
    Freq-Balanced PP!).
  * Overlapped micro-batch execution: per-device compute streams + ``ZipConnector``
    pipelined async inter-GPU copy streams (supports ``none``, ``zipact``, ``zipfloat``
    wire codecs on ``P2P=False`` PCIe servers!).
  * Exact single-GPU numerical equivalence when ``wire_codec="none"`` or ``"zipfloat"``.
  * ``StagePPEngine`` for multi-stage disaggregated Omni serving (and hybrid Stage-PP + Layer-PP).
"""
from __future__ import annotations

import time
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn

from zipomni.config import PPConfig
from zipomni.runtime.connector import ZipConnector


def _default_layer_call(layer: nn.Module, h: torch.Tensor, **kw: Any) -> torch.Tensor:
    out = layer(h, **kw) if kw else layer(h)
    return out[0] if isinstance(out, tuple) else out


def _slice_kw_microbatch(kw: dict[str, Any], start: int, end: int, dim: int, batch_total: int) -> dict[str, Any]:
    out = {}
    for k, v in kw.items():
        if torch.is_tensor(v) and v.ndim > dim and v.shape[dim] == batch_total:
            out[k] = v.narrow(dim, start, end - start)
        else:
            out[k] = v
    return out


def _move_kw(kw: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    out = {}
    for k, v in kw.items():
        if torch.is_tensor(v):
            out[k] = v if v.device == dev else v.to(dev, non_blocking=True)
        elif isinstance(v, tuple):
            out[k] = tuple(x.to(dev, non_blocking=True) if torch.is_tensor(x) and x.device != dev else x for x in v)
        else:
            out[k] = v
    return out


class ZipPPEngine(nn.Module):
    """Intra-stage Layer-PP engine supporting asymmetric Freq-Balanced splits & overlapped micro-batches."""

    def __init__(
        self,
        layers: Sequence[nn.Module],
        cfg: Optional[PPConfig] = None,
        *,
        pre: Optional[nn.Module] = None,
        post: Optional[nn.Module] = None,
        transfer: Optional[Callable[[torch.Tensor, torch.device], torch.Tensor]] = None,
        layer_call: Optional[Callable[..., torch.Tensor]] = None,
        split_dim: int = 0,
    ):
        super().__init__()
        self.cfg = cfg or PPConfig()
        self.layers = nn.ModuleList(list(layers))
        self.pre = pre
        self.post = post
        self.layer_call = layer_call or _default_layer_call
        self.split_dim = int(split_dim)
        self.devices = [torch.device(d) for d in self.cfg.devices]
        self.P = len(self.devices)

        # Build pairwise ZipConnectors (or wrap user transfer callable)
        self.user_transfer = transfer
        self.connectors: list[ZipConnector] = []
        for p in range(self.P - 1):
            self.connectors.append(
                ZipConnector(
                    self.devices[p],
                    self.devices[p + 1],
                    codec=self.cfg.wire_codec,
                    transport=self.cfg.transport,
                    chunk_bytes=self.cfg.chunk_bytes,
                )
            )
        self.streams = [
            torch.cuda.Stream(device=d) if (d.type == "cuda" and torch.cuda.is_available()) else None
            for d in self.devices
        ]

        self.split: list[int] = []
        self.stage_ranges: list[tuple[int, int]] = []
        self.set_split(self.cfg.resolve_split(len(self.layers)))

        self._last_stats: dict[str, Any] = {}

    def set_split(self, new_split: Sequence[int]) -> list[int]:
        """Partition (or re-partition online) layers across devices according to ``new_split``."""
        sp = [int(x) for x in new_split]
        if len(sp) != self.P or sum(sp) != len(self.layers) or min(sp) < 0:
            raise ValueError(f"Invalid split {sp} for {len(self.layers)} layers on {self.P} devices")
        self.split = sp
        self.stage_ranges = []
        off = 0
        for p, cnt in enumerate(sp):
            self.stage_ranges.append((off, off + cnt))
            dev = self.devices[p]
            for idx in range(off, off + cnt):
                self.layers[idx].to(dev)
            off += cnt
        if self.pre is not None:
            self.pre.to(self.devices[0])
        if self.post is not None:
            self.post.to(self.devices[-1])
        if torch.cuda.is_available():
            for d in self.devices:
                if d.type == "cuda":
                    torch.cuda.synchronize(d)
        return self.split

    def _run_partition(self, p: int, h: torch.Tensor, kw: dict[str, Any]) -> torch.Tensor:
        s0, s1 = self.stage_ranges[p]
        dev = self.devices[p]
        kw_dev = _move_kw(kw, dev) if kw else {}
        if p == 0 and self.pre is not None:
            h = self.pre(h)
        for idx in range(s0, s1):
            h = self.layer_call(self.layers[idx], h, **kw_dev)
        if p == self.P - 1 and self.post is not None:
            h = self.post(h)
        return h

    @torch.no_grad()
    def forward(self, x: torch.Tensor, **kw: Any) -> torch.Tensor:
        B = x.shape[self.split_dim]
        M = min(max(1, self.cfg.num_microbatches), B)

        # Compute micro-batch slices
        base, rem = divmod(B, M)
        bounds: list[tuple[int, int]] = []
        cur = 0
        for m in range(M):
            sz = base + (1 if m < rem else 0)
            bounds.append((cur, cur + sz))
            cur += sz

        t_wall_start = time.perf_counter()
        use_cuda_ev = all(d.type == "cuda" for d in self.devices) and torch.cuda.is_available()
        stage_ev: list[list[tuple[torch.cuda.Event, torch.cuda.Event]]] = [[] for _ in range(self.P)]
        stage_cpu_ms = [0.0 for _ in range(self.P)]

        # Pipeline schedule across (P stages) x (M micro-batches):
        # Clock step t = 0 .. M + P - 2; micro-batch m enters stage p at t = m + p.
        # In 1F1B inference mode, higher-stage work is dispatched first each tick to bound
        # in-flight activations and maximize copy-compute overlap on P2P=False buses!
        pending_handles: dict[tuple[int, int], Any] = {}  # (p, m) -> TransferHandle or tensor
        outputs: list[Optional[torch.Tensor]] = [None] * M

        # Pre-slice micro-batch inputs on stage 0
        mb_inputs: list[tuple[torch.Tensor, dict[str, Any]]] = []
        for s0, s1 in bounds:
            xm = x.narrow(self.split_dim, s0, s1 - s0).contiguous()
            kwm = _slice_kw_microbatch(kw, s0, s1, self.split_dim, B) if kw else {}
            mb_inputs.append((xm, kwm))

        total_ticks = M + self.P - 1
        stage_order = list(range(self.P - 1, -1, -1)) if self.cfg.schedule == "1f1b" else list(range(self.P))

        for tick in range(total_ticks):
            for p in stage_order:
                m = tick - p
                if m < 0 or m >= M:
                    continue
                dev = self.devices[p]
                stream = self.streams[p]
                _, kwm = mb_inputs[m]

                # Fetch input for (p, m)
                if p == 0:
                    h_in = mb_inputs[m][0]
                    if h_in.device != dev:
                        h_in = h_in.to(dev, non_blocking=True)
                else:
                    handle = pending_handles.pop((p, m))
                    if self.user_transfer is not None:
                        h_in = handle
                    else:
                        # Synchronize destination stream with async copy completion!
                        if stream is not None:
                            with torch.cuda.device(dev), torch.cuda.stream(stream):
                                h_in = handle.wait()
                        else:
                            h_in = handle.wait()

                # Execute partition p on device p's dedicated compute stream
                if stream is not None and use_cuda_ev:
                    with torch.cuda.device(dev), torch.cuda.stream(stream):
                        e0 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        e0.record(stream)
                        h_out = self._run_partition(p, h_in, kwm)
                        e1.record(stream)
                        stage_ev[p].append((e0, e1))
                        if p < self.P - 1:
                            if self.user_transfer is not None:
                                pending_handles[(p + 1, m)] = self.user_transfer(h_out, self.devices[p + 1])
                            else:
                                # Async non-blocking DMA overlaps with stage p's next micro-batch!
                                pending_handles[(p + 1, m)] = self.connectors[p].send_async(h_out)
                        else:
                            outputs[m] = h_out
                else:
                    ts = time.perf_counter()
                    h_out = self._run_partition(p, h_in, kwm)
                    stage_cpu_ms[p] += (time.perf_counter() - ts) * 1e3
                    if p < self.P - 1:
                        if self.user_transfer is not None:
                            pending_handles[(p + 1, m)] = self.user_transfer(h_out, self.devices[p + 1])
                        else:
                            pending_handles[(p + 1, m)] = self.connectors[p].send_async(h_out)
                    else:
                        outputs[m] = h_out

        # Synchronize all device streams & collect exact timing metrics
        if use_cuda_ev:
            for p, d in enumerate(self.devices):
                if self.streams[p] is not None:
                    self.streams[p].synchronize()
            busy_ms = [sum(e0.elapsed_time(e1) for e0, e1 in stage_ev[p]) for p in range(self.P)]
        else:
            busy_ms = stage_cpu_ms

        out_cat = torch.cat([o for o in outputs if o is not None], dim=self.split_dim)
        if use_cuda_ev:
            torch.cuda.synchronize(self.devices[-1])
        wall_ms = (time.perf_counter() - t_wall_start) * 1e3
        mean_busy = sum(busy_ms) / max(1, self.P)
        bubble_frac = max(0.0, 1.0 - (mean_busy / max(1e-6, wall_ms)))

        self._last_stats = {
            "wall_ms": round(wall_ms, 3),
            "num_microbatches": M,
            "schedule": self.cfg.schedule,
            "layer_split": list(self.split),
            "per_device_busy_ms": [round(x, 3) for x in busy_ms],
            "imbalance_ratio": round(max(busy_ms) / max(1e-6, min(busy_ms)), 4) if min(busy_ms) > 0 else 1.0,
            "bubble_fraction": round(bubble_frac, 4),
            "connectors": [c.stats() for c in self.connectors],
        }
        return out_cat

    def stats(self) -> dict[str, Any]:
        return dict(self._last_stats)


class StagePPEngine:
    """Inter-stage disaggregated pipeline over a sequence of ``(name, module_or_fn, device)`` stages.

    Supports hybrid execution where any individual stage may itself be a ``ZipPPEngine``.
    """

    def __init__(
        self,
        stages: Sequence[tuple[str, Callable[[Any], Any], str]],
        *,
        wire_codec: str = "none",
    ):
        self.stages = list(stages)
        self.wire_codec = wire_codec
        self.connectors: list[ZipConnector] = []
        for i in range(len(self.stages) - 1):
            self.connectors.append(ZipConnector(self.stages[i][2], self.stages[i + 1][2], codec=wire_codec))
        self._last_stats: dict[str, Any] = {}

    @torch.no_grad()
    def run_batch(self, items: Sequence[Any]) -> list[Any]:
        """Pipeline ``items`` through all stages with asynchronous inter-stage transfer."""
        from zipomni.runtime.stage_graph import OmniStage, StageDAG, StageKind, _StreamItem

        dag = StageDAG(wire_codec=self.wire_codec)
        names = []
        for idx, (name, fn, dev) in enumerate(self.stages):
            dag.add_stage(OmniStage(name=name, kind=StageKind.CUSTOM, fn=fn, device=dev, queue_size=max(2, len(items))))
            names.append(name)
            if idx > 0:
                dag.add_edge(names[idx - 1], name)
        out = dag.run({names[0]: [_StreamItem(x) for x in items]})
        self._last_stats = dag.metrics()
        return out[names[-1]]

    def stats(self) -> dict[str, Any]:
        return dict(self._last_stats)
