"""General Omni Stage Pipeline Graph (StageDAG) modeled after vLLM-Omni / SGLang-Omni.

Decouples heterogeneous omni-modal stages (Vision/Audio Encoders, Thinker Prefill,
Thinker Decode, Talker AR, Token2Wav/Video DiT, Vocoder) into an asynchronous directed
acyclic graph with:
  * Dedicated per-stage worker threads & per-device CUDA streams
  * Bounded inter-stage queues & streaming chunk hand-off (downstream starts on chunk 0 -> TTFA!)
  * Pluggable cross-device transfer via ``ZipConnector`` (with optional ZipAct/ZipFloat wire codec)
  * Power-class tagging (HIGH_PWR vs LOW_PWR) and scheduler hook for ``ZipPowerGovernor``
  * Full wall-clock timeline trace (`dag.trace`) & summary metrics (`dag.metrics()`)
"""
from __future__ import annotations

import collections
import queue
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterator, Optional

import torch

from zipomni.config import PrecisionPolicy
from zipomni.runtime.connector import ZipConnector


class StageKind(Enum):
    ENCODER = "ENCODER"
    THINKER_PREFILL = "THINKER_PREFILL"
    THINKER_DECODE = "THINKER_DECODE"
    TALKER = "TALKER"
    DIT_GEN = "DIT_GEN"
    VOCODER = "VOCODER"
    CUSTOM = "CUSTOM"


class PowerClass(Enum):
    HIGH_PWR = "HIGH_PWR"
    LOW_PWR = "LOW_PWR"


_DEFAULT_POWER_CLASS: dict[StageKind, PowerClass] = {
    StageKind.ENCODER: PowerClass.HIGH_PWR,
    StageKind.THINKER_PREFILL: PowerClass.HIGH_PWR,
    StageKind.DIT_GEN: PowerClass.HIGH_PWR,
    StageKind.THINKER_DECODE: PowerClass.LOW_PWR,
    StageKind.TALKER: PowerClass.LOW_PWR,
    StageKind.VOCODER: PowerClass.LOW_PWR,
    StageKind.CUSTOM: PowerClass.HIGH_PWR,
}

_SENTINEL = object()


@dataclass
class OmniStage:
    name: str
    kind: StageKind
    fn: Callable[[Any], Any]
    device: str = "cuda:0"
    precision: Optional[PrecisionPolicy] = None
    power_class: Optional[PowerClass] = None
    queue_size: int = 4
    streaming: bool = False

    def __post_init__(self):
        if self.power_class is None:
            self.power_class = _DEFAULT_POWER_CLASS.get(self.kind, PowerClass.HIGH_PWR)


def _move_payload(obj: Any, dst_device: str, transfer_fn: Callable[[torch.Tensor, str], torch.Tensor]) -> Any:
    if torch.is_tensor(obj):
        dst = torch.device(dst_device)
        return obj if obj.device == dst else transfer_fn(obj, dst_device)
    if isinstance(obj, tuple):
        return tuple(_move_payload(v, dst_device, transfer_fn) for v in obj)
    if isinstance(obj, list):
        return [_move_payload(v, dst_device, transfer_fn) for v in obj]
    if isinstance(obj, dict):
        return {k: _move_payload(v, dst_device, transfer_fn) for k, v in obj.items()}
    return obj


class StageDAG:
    """Asynchronous multi-stage Omni pipeline graph with streaming chunk hand-off."""

    def __init__(
        self,
        *,
        transfer: Optional[Callable[[torch.Tensor, str], torch.Tensor]] = None,
        wire_codec: str = "none",
        scheduler: Any = None,
    ):
        self.stages: dict[str, OmniStage] = {}
        self.edges: list[tuple[str, str, Optional[Callable[[Any], Any]]]] = []
        self._adj: dict[str, list[tuple[str, Optional[Callable[[Any], Any]]]]] = collections.defaultdict(list)
        self._in_deg: dict[str, int] = {}
        self._connector = ZipConnector(codec=wire_codec) if transfer is None else None
        self.transfer_fn = transfer if transfer is not None else (lambda t, d: self._connector.transfer(t, d))
        self.scheduler = scheduler
        self.trace: list[dict[str, Any]] = []
        self._run_t0: float = 0.0
        self._run_t1: float = 0.0

    def add_stage(self, stage: OmniStage) -> "StageDAG":
        if stage.name in self.stages:
            raise ValueError(f"Duplicate stage name: {stage.name}")
        self.stages[stage.name] = stage
        self._in_deg.setdefault(stage.name, 0)
        return self

    def add_edge(self, src: str, dst: str, transform: Optional[Callable[[Any], Any]] = None) -> "StageDAG":
        if src not in self.stages or dst not in self.stages:
            raise KeyError(f"Unknown stage in edge {src!r} -> {dst!r}")
        self.edges.append((src, dst, transform))
        self._adj[src].append((dst, transform))
        self._in_deg[dst] = self._in_deg.get(dst, 0) + 1
        return self

    def topo_order(self) -> list[str]:
        in_d = dict(self._in_deg)
        q = collections.deque(n for n, d in in_d.items() if d == 0)
        order: list[str] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v, _ in self._adj.get(u, ()):
                in_d[v] -= 1
                if in_d[v] == 0:
                    q.append(v)
        if len(order) != len(self.stages):
            raise ValueError("StageDAG contains a cycle")
        return order

    def sinks(self) -> list[str]:
        return [n for n in self.stages if not self._adj.get(n)]

    def sources(self) -> list[str]:
        return [n for n, d in self._in_deg.items() if d == 0]

    def _acquire_scheduler(self, stage: OmniStage, chunk: Any) -> Any:
        if self.scheduler is None:
            return None
        if hasattr(self.scheduler, "on_ready"):
            self.scheduler.on_ready(stage, chunk)
        if hasattr(self.scheduler, "acquire"):
            return self.scheduler.acquire(stage)
        return None

    def _release_scheduler(self, stage: OmniStage, token: Any) -> None:
        if self.scheduler is not None and hasattr(self.scheduler, "release"):
            self.scheduler.release(stage, token)

    def run(self, inputs: dict[str, Any]) -> dict[str, list[Any]]:
        """Execute DAG asynchronously across stage worker threads & per-device CUDA streams."""
        order = self.topo_order()
        sink_set = set(self.sinks())
        in_queues: dict[str, queue.Queue] = {
            name: queue.Queue(maxsize=max(1, self.stages[name].queue_size)) for name in order
        }
        in_count: dict[str, int] = {name: max(1, self._in_deg.get(name, 0)) for name in order}
        outputs: dict[str, list[Any]] = {name: [] for name in sink_set}
        trace_lock = threading.Lock()
        errors: list[BaseException] = []
        self.trace = []

        # Create one dedicated CUDA stream per CUDA stage
        streams: dict[str, Optional[torch.cuda.Stream]] = {}
        for name, st in self.stages.items():
            dev = torch.device(st.device)
            streams[name] = torch.cuda.Stream(device=dev) if (dev.type == "cuda" and torch.cuda.is_available()) else None

        self._run_t0 = time.perf_counter()

        def worker(name: str) -> None:
            st = self.stages[name]
            dev = torch.device(st.device)
            stream = streams[name]
            q_in = in_queues[name]
            sentinels_left = in_count[name]
            chunk_idx = 0

            try:
                while sentinels_left > 0:
                    item = q_in.get()
                    if item is _SENTINEL:
                        sentinels_left -= 1
                        continue
                    item = _move_payload(item, st.device, self.transfer_fn)
                    tok = self._acquire_scheduler(st, item)
                    try:
                        t_s = time.perf_counter()
                        if stream is not None:
                            with torch.cuda.device(dev), torch.cuda.stream(stream):
                                raw_out = st.fn(item)
                                if st.streaming and hasattr(raw_out, "__iter__") and not torch.is_tensor(raw_out) and not isinstance(raw_out, (dict, list, tuple, str, bytes)):
                                    for sub in raw_out:
                                        stream.synchronize()
                                        t_c = time.perf_counter()
                                        with trace_lock:
                                            self.trace.append({
                                                "stage": name, "kind": st.kind.value,
                                                "power_class": st.power_class.value, "device": st.device,
                                                "chunk": chunk_idx,
                                                "start_s": t_s - self._run_t0, "end_s": t_c - self._run_t0,
                                                "dur_ms": (t_c - t_s) * 1e3,
                                            })
                                        self._forward_out(name, sub, in_queues, outputs, sink_set)
                                        chunk_idx += 1
                                        t_s = time.perf_counter()
                                else:
                                    stream.synchronize()
                                    t_e = time.perf_counter()
                                    with trace_lock:
                                        self.trace.append({
                                            "stage": name, "kind": st.kind.value,
                                            "power_class": st.power_class.value, "device": st.device,
                                            "chunk": chunk_idx,
                                            "start_s": t_s - self._run_t0, "end_s": t_e - self._run_t0,
                                            "dur_ms": (t_e - t_s) * 1e3,
                                        })
                                    self._forward_out(name, raw_out, in_queues, outputs, sink_set)
                                    chunk_idx += 1
                        else:
                            raw_out = st.fn(item)
                            if st.streaming and hasattr(raw_out, "__iter__") and not torch.is_tensor(raw_out) and not isinstance(raw_out, (dict, list, tuple, str, bytes)):
                                for sub in raw_out:
                                    t_c = time.perf_counter()
                                    with trace_lock:
                                        self.trace.append({
                                            "stage": name, "kind": st.kind.value,
                                            "power_class": st.power_class.value, "device": st.device,
                                            "chunk": chunk_idx,
                                            "start_s": t_s - self._run_t0, "end_s": t_c - self._run_t0,
                                            "dur_ms": (t_c - t_s) * 1e3,
                                        })
                                    self._forward_out(name, sub, in_queues, outputs, sink_set)
                                    chunk_idx += 1
                                    t_s = time.perf_counter()
                            else:
                                t_e = time.perf_counter()
                                with trace_lock:
                                    self.trace.append({
                                        "stage": name, "kind": st.kind.value,
                                        "power_class": st.power_class.value, "device": st.device,
                                        "chunk": chunk_idx,
                                        "start_s": t_s - self._run_t0, "end_s": t_e - self._run_t0,
                                        "dur_ms": (t_e - t_s) * 1e3,
                                    })
                                self._forward_out(name, raw_out, in_queues, outputs, sink_set)
                                chunk_idx += 1
                    finally:
                        self._release_scheduler(st, tok)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                for dst_name, _ in self._adj.get(name, ()):
                    in_queues[dst_name].put(_SENTINEL)

        threads = [threading.Thread(target=worker, args=(n,), daemon=True) for n in order]
        for th in threads:
            th.start()

        # Feed source inputs
        for src in self.sources():
            if src in inputs:
                val = inputs[src]
                if isinstance(val, list) and not self.stages[src].streaming and len(val) > 0 and isinstance(val[0], _StreamItem):
                    for x in val:
                        in_queues[src].put(x.value)
                else:
                    in_queues[src].put(val)
            in_queues[src].put(_SENTINEL)

        for th in threads:
            th.join()
        self._run_t1 = time.perf_counter()

        if errors:
            raise errors[0]
        return outputs

    def _forward_out(
        self,
        name: str,
        payload: Any,
        in_queues: dict[str, queue.Queue],
        outputs: dict[str, list[Any]],
        sink_set: set[str],
    ) -> None:
        if name in sink_set:
            outputs[name].append(payload)
        for dst_name, transform in self._adj.get(name, ()):
            out_p = transform(payload) if transform is not None else payload
            in_queues[dst_name].put(out_p)

    def metrics(self) -> dict[str, Any]:
        e2e_ms = (self._run_t1 - self._run_t0) * 1e3
        per_stage: dict[str, dict[str, float | int]] = {}
        first_out_ms: dict[str, float] = {}
        for ev in self.trace:
            s = ev["stage"]
            if s not in per_stage:
                per_stage[s] = {"chunks": 0, "busy_ms": 0.0, "first_start_ms": ev["start_s"] * 1e3, "first_end_ms": ev["end_s"] * 1e3, "last_end_ms": ev["end_s"] * 1e3}
            ps = per_stage[s]
            ps["chunks"] += 1
            ps["busy_ms"] += ev["dur_ms"]
            ps["first_start_ms"] = min(ps["first_start_ms"], ev["start_s"] * 1e3)
            ps["first_end_ms"] = min(ps["first_end_ms"], ev["end_s"] * 1e3)
            ps["last_end_ms"] = max(ps["last_end_ms"], ev["end_s"] * 1e3)
        for s in self.sinks():
            if s in per_stage:
                first_out_ms[s] = round(per_stage[s]["first_end_ms"], 3)
        for s, ps in per_stage.items():
            for k in ("busy_ms", "first_start_ms", "first_end_ms", "last_end_ms"):
                ps[k] = round(float(ps[k]), 3)
        out = {
            "e2e_ms": round(e2e_ms, 3),
            "first_output_ms": first_out_ms,
            "per_stage": per_stage,
        }
        if self._connector is not None:
            out["connector"] = self._connector.stats()
        return out


@dataclass
class _StreamItem:
    value: Any
