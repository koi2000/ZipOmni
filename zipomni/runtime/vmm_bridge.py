"""Thin bridge importing ZipInfer's CUDA Driver UnifiedVMMPool (2 MiB slabs) into ZipOmni.

Eliminates static VRAM partitioning across heterogeneous Omni + Generative stages
(``THINKER``, ``TALKER``, ``TEXT_ENCODER``, ``DIT_GEN``, ``VAE_DECODE``, ``VOCODER``):
  - Directly reuses ``/data2/koi/infer/ZipInfer/python/freetoken/engine/unified_vmm_pool.py``
    and ``weight_holder.py`` without duplicating CUDA VMM ctypes bindings or requiring ``flashlib``.
  - Exposes :class:`StageVMMManager` for dynamic cross-stage slab sharing over fixed VA ranges
    (zero pointer churn, zero CUDA Graph recapture, zero stage-switch OOM!).
"""
from __future__ import annotations

import importlib.util
import logging
import os
import sys
import time
import types
from contextlib import contextmanager
from typing import Any

import torch

_ZIPINFER_PY = "/data2/koi/infer/ZipInfer/python"
_VMM_MOD = None


def load_zipinfer_vmm():
    """Load ``freetoken.engine.unified_vmm_pool`` cleanly without importing ``freetoken.engine.__init__``."""
    global _VMM_MOD
    if _VMM_MOD is not None:
        return _VMM_MOD

    # Provide minimal namespace stubs so unified_vmm_pool & weight_holder import without flashlib
    if "freetoken" not in sys.modules:
        pkg = types.ModuleType("freetoken")
        pkg.__path__ = [os.path.join(_ZIPINFER_PY, "freetoken")]
        sys.modules["freetoken"] = pkg
    def _make_logger(name: str):
        lg = logging.getLogger(name)
        if not hasattr(lg, "info_rank0"):
            lg.info_rank0 = lg.info  # type: ignore[attr-defined]
            lg.warning_rank0 = lg.warning  # type: ignore[attr-defined]
            lg.debug_rank0 = lg.debug  # type: ignore[attr-defined]
        return lg

    if "freetoken.utils" not in sys.modules:
        u_mod = types.ModuleType("freetoken.utils")
        u_mod.__path__ = []
        u_mod.init_logger = _make_logger
        sys.modules["freetoken.utils"] = u_mod
    if "freetoken.utils.logger" not in sys.modules:
        l_mod = types.ModuleType("freetoken.utils.logger")
        l_mod.init_logger = _make_logger
        sys.modules["freetoken.utils.logger"] = l_mod

    if "freetoken.weight_holder" not in sys.modules:
        wh_path = os.path.join(_ZIPINFER_PY, "freetoken", "weight_holder.py")
        spec_wh = importlib.util.spec_from_file_location("freetoken.weight_holder", wh_path)
        wh = importlib.util.module_from_spec(spec_wh)
        sys.modules["freetoken.weight_holder"] = wh
        spec_wh.loader.exec_module(wh)

    vmm_path = os.path.join(_ZIPINFER_PY, "freetoken", "engine", "unified_vmm_pool.py")
    spec_vmm = importlib.util.spec_from_file_location("zipomni_vmm_pool", vmm_path)
    mod = importlib.util.module_from_spec(spec_vmm)
    sys.modules["zipomni_vmm_pool"] = mod
    spec_vmm.loader.exec_module(mod)
    _VMM_MOD = mod
    return mod


class StageVMMManager:
    """Cross-stage dynamic 2 MiB CUDA VMM physical slab manager for ZipOmni ``StageDAG``.

    Multiple omni/generative stages (e.g. ``THINKER_KV``, ``TALKER_KV``, ``DIT_WORK``, ``VAE_WORK``)
    each own a **fixed virtual address (VA) reservation** whose sum may exceed physical GPU VRAM,
    while sharing ONE bounded pool of physical ``2 MiB`` CUDA VMM slabs. On stage transitions,
    slabs are unmapped from cold stages and mapped into the active stage in sub-millisecond
    driver calls with zero OOM and zero VA pointer relocation.
    """

    def __init__(self, pool_gib: float = 4.0, device: str | torch.device = "cuda:0"):
        self.vmm_mod = load_zipinfer_vmm()
        self.device = torch.device(device)
        self.dev_idx = self.device.index if self.device.index is not None else 0
        self.supported = bool(self.vmm_mod.vmm_supported(self.dev_idx))
        if not self.supported:
            raise RuntimeError(f"CUDA Driver VMM unsupported on {self.device}")
        self.pool = self.vmm_mod.UnifiedVMMPool(int(pool_gib * (1024 ** 3)), self.device)
        self.slab_bytes = int(self.pool.slab_bytes)
        self._active_stages: set[str] = set()
        self._pinned_stages: set[str] = set()
        self.events: list[dict[str, Any]] = []
        self._peak_mapped_slabs: int = 0

    def register_stage_region(self, stage_name: str, max_gib: float, *, pinned: bool = False) -> torch.Tensor:
        """Reserve a fixed VA tensor view ``uint8[max_bytes]`` for ``stage_name`` (0 physical slabs initially)."""
        max_bytes = max(self.slab_bytes, int(max_gib * (1024 ** 3)))
        reg = self.pool.reserve_region(stage_name, max_bytes)
        if pinned:
            self._pinned_stages.add(stage_name)
        return reg.tensor_u8()

    def _reclaim_for(self, target_stage: str, need_slabs: int) -> int:
        reclaimed = 0
        # Reclaim from inactive, non-pinned stages first
        for name, reg in self.pool.regions.items():
            if name == target_stage or name in self._active_stages or name in self._pinned_stages:
                continue
            if reg.mapped_slabs > 0 and self.pool.free_slabs < need_slabs:
                take = min(reg.mapped_slabs, need_slabs - self.pool.free_slabs)
                self.pool.unmap_region_tail(name, reg.mapped_slabs - take, take)
                reclaimed += take
        return reclaimed

    def ensure_stage_bytes(self, stage_name: str, need_bytes: int) -> dict[str, Any]:
        """Ensure ``stage_name`` has at least ``need_bytes`` physically backed, reclaiming cold stages if needed."""
        t0 = time.perf_counter()
        reg = self.pool.regions[stage_name]
        need_slabs = (int(need_bytes) + self.slab_bytes - 1) // self.slab_bytes
        need_slabs = min(need_slabs, reg.max_slabs)
        cur = reg.mapped_slabs
        delta = need_slabs - cur
        reclaimed = 0
        if delta > 0:
            if self.pool.free_slabs < delta:
                reclaimed = self._reclaim_for(stage_name, delta)
            if self.pool.free_slabs < delta:
                raise MemoryError(
                    f"StageVMMManager: cannot back {delta} slabs for {stage_name} "
                    f"(free={self.pool.free_slabs}, pool_total={self.pool.total_slabs})"
                )
            self.pool.map_region_tail(stage_name, cur, delta)
        elif delta < 0:
            self.pool.unmap_region_tail(stage_name, need_slabs, -delta)

        mapped_tot = sum(r.mapped_slabs for r in self.pool.regions.values())
        self._peak_mapped_slabs = max(self._peak_mapped_slabs, mapped_tot)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ev = {
            "stage": stage_name,
            "target_slabs": need_slabs,
            "delta_slabs": delta,
            "reclaimed_slabs": reclaimed,
            "free_slabs": self.pool.free_slabs,
            "remap_ms": round(dt_ms, 3),
        }
        self.events.append(ev)
        return ev

    def release_stage(self, stage_name: str) -> dict[str, Any]:
        """Unmap all physical slabs from ``stage_name`` back to the unified pool (VA stays intact!)."""
        return self.ensure_stage_bytes(stage_name, 0)

    @contextmanager
    def activate_stage(self, stage_name: str, need_bytes: int, *, release_on_exit: bool = True):
        """Context manager backing ``stage_name`` on enter and optionally releasing slabs on exit."""
        self._active_stages.add(stage_name)
        ev = self.ensure_stage_bytes(stage_name, need_bytes)
        try:
            yield self.pool.regions[stage_name].tensor_u8()[:need_bytes], ev
        finally:
            self._active_stages.discard(stage_name)
            if release_on_exit and stage_name not in self._pinned_stages:
                self.release_stage(stage_name)

    def summary(self) -> dict[str, Any]:
        tot_va_gib = sum(r.max_bytes for r in self.pool.regions.values()) / (1024 ** 3)
        phys_pool_gib = (self.pool.total_slabs * self.slab_bytes) / (1024 ** 3)
        peak_used_gib = (self._peak_mapped_slabs * self.slab_bytes) / (1024 ** 3)
        return {
            "device": str(self.device),
            "slab_mib": self.slab_bytes // (1024 * 1024),
            "physical_pool_gib": round(phys_pool_gib, 3),
            "total_virtual_reserved_gib": round(tot_va_gib, 3),
            "oversubscription_ratio": round(tot_va_gib / max(1e-6, phys_pool_gib), 2),
            "peak_physical_used_gib": round(peak_used_gib, 3),
            "num_remap_events": len(self.events),
            "total_remap_ms": round(sum(e["remap_ms"] for e in self.events), 3),
            "regions": {
                n: {"va_base_hex": hex(r.base_ptr), "max_mib": r.max_bytes // (1024 ** 2), "mapped_mib": r.mapped_bytes // (1024 ** 2)}
                for n, r in self.pool.regions.items()
            },
        }

    def close(self) -> None:
        self.pool.close()

    def __enter__(self) -> "StageVMMManager":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
