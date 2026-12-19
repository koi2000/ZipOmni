"""Self-contained StageVMMManager over ZipOmni's CUDA Driver UnifiedVMMPool (2 MiB slabs).

Eliminates static VRAM partitioning across heterogeneous Omni + Generative stages
(``THINKER``, ``TALKER``, ``TEXT_ENCODER``, ``DIT_GEN``, ``VAE_DECODE``, ``VOCODER``):
  - Directly backed by :mod:`zipomni.runtime.vmm_pool` (pure ``ctypes`` CUDA Driver VMM,
    zero external package dependencies).
  - Exposes :class:`StageVMMManager` for dynamic cross-stage slab sharing over fixed VA ranges
    (zero pointer churn, zero CUDA Graph recapture, zero stage-switch OOM!).
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any

import torch

from zipomni.runtime import vmm_pool as _vmm_mod


def load_zipinfer_vmm():
    """Return ZipOmni's self-contained VMM pool module (kept for backward API compatibility)."""
    return _vmm_mod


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
