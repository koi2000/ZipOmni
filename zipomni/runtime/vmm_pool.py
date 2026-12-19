"""Self-contained CUDA Driver Virtual Memory Management (VMM) 2 MiB Slab Pool for ZipOmni.

Uses pure ``ctypes`` bindings against ``libcuda.so.1`` (zero compilation, zero external
dependencies) to pool physical GPU memory as 2 MiB ``cuMemCreate`` slabs mapped dynamically
onto fixed contiguous virtual address (VA) reservations (``cuMemAddressReserve``):

  * Zero VA pointer churn -> safe across CUDA Graphs & long-lived stage buffers.
  * VA oversubscription across heterogeneous stages (THINKER_KV, TALKER_KV, DIT_WORK, VAE_WORK)
    backed by one bounded physical VRAM pool -> eliminates static VRAM splits and OOMs.
"""
from __future__ import annotations

import ctypes
import logging
import time
from typing import Any, Sequence

import torch

logger = logging.getLogger(__name__)

_DEFAULT_SLAB_BYTES = 2 * 1024 * 1024  # 2 MiB hardware granularity on SM80/SM89/SM90+

CU_MEM_ALLOCATION_TYPE_PINNED = 1
CU_MEM_LOCATION_TYPE_DEVICE = 1
CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0
CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102

_LIBCUDA = None


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", ctypes.c_uint64 * 2),
    ]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CUmemLocation), ("flags", ctypes.c_int)]


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def _cu_check(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"CUDA Driver call {op} failed with error code {rc}")


def _load_libcuda():
    global _LIBCUDA
    if _LIBCUDA is not None:
        return _LIBCUDA
    lib = ctypes.CDLL("libcuda.so.1")
    lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    lib.cuDeviceGetAttribute.restype = ctypes.c_int
    lib.cuMemGetAllocationGranularity.argtypes = [
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(_CUmemAllocationProp),
        ctypes.c_int,
    ]
    lib.cuMemGetAllocationGranularity.restype = ctypes.c_int
    lib.cuMemCreate.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.POINTER(_CUmemAllocationProp),
        ctypes.c_uint64,
    ]
    lib.cuMemCreate.restype = ctypes.c_int
    lib.cuMemAddressReserve.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.cuMemAddressReserve.restype = ctypes.c_int
    lib.cuMemMap.argtypes = [
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.cuMemMap.restype = ctypes.c_int
    lib.cuMemSetAccess.argtypes = [
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.POINTER(_CUmemAccessDesc),
        ctypes.c_size_t,
    ]
    lib.cuMemSetAccess.restype = ctypes.c_int
    lib.cuMemUnmap.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    lib.cuMemUnmap.restype = ctypes.c_int
    lib.cuMemAddressFree.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    lib.cuMemAddressFree.restype = ctypes.c_int
    lib.cuMemRelease.argtypes = [ctypes.c_uint64]
    lib.cuMemRelease.restype = ctypes.c_int
    _LIBCUDA = lib
    return lib


class _CudaUint8ArrayView:
    """Zero-copy ``__cuda_array_interface__`` adapter wrapping a raw CUDA device pointer."""

    def __init__(self, dev_ptr: int, nbytes: int) -> None:
        self._ptr = int(dev_ptr)
        self._nbytes = int(nbytes)
        self.__cuda_array_interface__ = {
            "shape": (self._nbytes,),
            "typestr": "|u1",
            "data": (self._ptr, False),
            "version": 3,
        }


def _wrap_cuda_ptr_as_uint8(dev_ptr: int, nbytes: int, device: torch.device) -> torch.Tensor:
    t = torch.as_tensor(_CudaUint8ArrayView(dev_ptr, nbytes), device=device)
    assert int(t.data_ptr()) == int(dev_ptr), f"Zero-copy GPU wrap violated: {t.data_ptr()} != {dev_ptr}"
    return t


def vmm_supported(dev_idx: int = 0) -> bool:
    """Return True iff CUDA Driver Virtual Memory Management is supported on ``dev_idx``."""
    if not torch.cuda.is_available():
        return False
    try:
        lib = _load_libcuda()
        val = ctypes.c_int(0)
        rc = lib.cuDeviceGetAttribute(
            ctypes.byref(val),
            CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            int(dev_idx),
        )
        return rc == 0 and bool(val.value)
    except Exception:
        return False


def vmm_granularity(dev_idx: int = 0) -> int:
    """Return hardware minimum VMM allocation granularity (typically 2 MiB)."""
    lib = _load_libcuda()
    prop = _CUmemAllocationProp()
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED
    prop.requestedHandleTypes = 0
    prop.location = _CUmemLocation(CU_MEM_LOCATION_TYPE_DEVICE, int(dev_idx))
    gran = ctypes.c_size_t(0)
    _cu_check(
        lib.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), CU_MEM_ALLOC_GRANULARITY_MINIMUM),
        "cuMemGetAllocationGranularity",
    )
    return max(int(gran.value), _DEFAULT_SLAB_BYTES)


class VMMVirtualRegion:
    """Fixed contiguous CUDA virtual address reservation backed dynamically by 2 MiB physical slabs."""

    def __init__(
        self,
        name: str,
        max_bytes: int,
        slab_bytes: int,
        dev_idx: int,
        device: torch.device,
    ) -> None:
        self.name = name
        self.slab_bytes = int(slab_bytes)
        self.dev_idx = int(dev_idx)
        self.device = device
        self.max_bytes = max(self.slab_bytes, _align_up(int(max_bytes), self.slab_bytes))
        self.max_slabs = self.max_bytes // self.slab_bytes

        lib = _load_libcuda()
        dptr = ctypes.c_uint64(0)
        _cu_check(
            lib.cuMemAddressReserve(ctypes.byref(dptr), self.max_bytes, self.slab_bytes, 0, 0),
            f"cuMemAddressReserve({name}, {self.max_bytes})",
        )
        self.base_ptr: int = int(dptr.value)
        self._mapped: list[int | None] = [None] * self.max_slabs
        self._mapped_count: int = 0
        self._closed: bool = False
        self._tensor_u8: torch.Tensor | None = None

    @property
    def mapped_slabs(self) -> int:
        return self._mapped_count

    @property
    def mapped_bytes(self) -> int:
        return self._mapped_count * self.slab_bytes

    def tensor_u8(self) -> torch.Tensor:
        if self._tensor_u8 is None:
            self._tensor_u8 = _wrap_cuda_ptr_as_uint8(self.base_ptr, self.max_bytes, self.device)
        return self._tensor_u8

    def map_range(self, start_slab: int, handles: Sequence[int]) -> None:
        count = len(handles)
        if count == 0:
            return
        if start_slab < 0 or start_slab + count > self.max_slabs:
            raise ValueError(
                f"VMMVirtualRegion({self.name}): map_range [{start_slab}, {start_slab + count}) "
                f"exceeds max_slabs={self.max_slabs}"
            )
        lib = _load_libcuda()
        sb = self.slab_bytes
        mapped_so_far = 0
        try:
            for i, h in enumerate(handles):
                idx = start_slab + i
                if self._mapped[idx] is not None:
                    raise RuntimeError(f"VMMVirtualRegion({self.name}): slab {idx} is already mapped")
                va = self.base_ptr + idx * sb
                _cu_check(lib.cuMemMap(va, sb, 0, int(h), 0), f"cuMemMap({self.name}[{idx}])")
                self._mapped[idx] = int(h)
                self._mapped_count += 1
                mapped_so_far += 1
            acc = _CUmemAccessDesc(
                _CUmemLocation(CU_MEM_LOCATION_TYPE_DEVICE, self.dev_idx),
                CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            )
            _cu_check(
                lib.cuMemSetAccess(self.base_ptr + start_slab * sb, count * sb, ctypes.byref(acc), 1),
                f"cuMemSetAccess({self.name}[{start_slab}:{start_slab + count}])",
            )
        except Exception:
            if mapped_so_far > 0:
                lib.cuMemUnmap(self.base_ptr + start_slab * sb, mapped_so_far * sb)
                for i in range(mapped_so_far):
                    self._mapped[start_slab + i] = None
                    self._mapped_count -= 1
            raise

    def unmap_range(self, start_slab: int, count: int) -> list[int]:
        if count <= 0:
            return []
        if start_slab < 0 or start_slab + count > self.max_slabs:
            raise ValueError(
                f"VMMVirtualRegion({self.name}): unmap_range [{start_slab}, {start_slab + count}) "
                f"exceeds max_slabs={self.max_slabs}"
            )
        freed: list[int] = []
        for idx in range(start_slab, start_slab + count):
            h = self._mapped[idx]
            if h is None:
                raise RuntimeError(f"VMMVirtualRegion({self.name}): slab {idx} is not mapped")
            freed.append(h)
        lib = _load_libcuda()
        sb = self.slab_bytes
        _cu_check(
            lib.cuMemUnmap(self.base_ptr + start_slab * sb, count * sb),
            f"cuMemUnmap({self.name}[{start_slab}:{start_slab + count}])",
        )
        for idx in range(start_slab, start_slab + count):
            self._mapped[idx] = None
            self._mapped_count -= 1
        return freed

    def unmap_all(self) -> list[int]:
        freed: list[int] = []
        i, n = 0, self.max_slabs
        while i < n:
            if self._mapped[i] is None:
                i += 1
                continue
            j = i + 1
            while j < n and self._mapped[j] is not None:
                j += 1
            freed.extend(self.unmap_range(i, j - i))
            i = j
        return freed

    def close(self) -> list[int]:
        if self._closed:
            return []
        self._closed = True
        self._tensor_u8 = None
        freed = self.unmap_all()
        lib = _load_libcuda()
        if self.base_ptr:
            lib.cuMemAddressFree(self.base_ptr, self.max_bytes)
            self.base_ptr = 0
        return freed


class UnifiedVMMPool:
    """Unified physical GPU slab pool backed by CUDA VMM ``2 MiB`` handles."""

    def __init__(
        self,
        total_bytes: int,
        device: torch.device,
        *,
        safety_free_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        if device.type != "cuda":
            raise RuntimeError("UnifiedVMMPool requires a CUDA device")
        self.device = device
        self.dev_idx = int(device.index if device.index is not None else torch.cuda.current_device())
        torch.cuda.init()
        torch.cuda.set_device(self.dev_idx)
        _ = torch.empty((1,), dtype=torch.uint8, device=self.device)
        if not vmm_supported(self.dev_idx):
            raise RuntimeError(f"CUDA VMM is not supported on cuda:{self.dev_idx}")

        self.slab_bytes = vmm_granularity(self.dev_idx)
        target_slabs = max(1, int(total_bytes) // self.slab_bytes)

        lib = _load_libcuda()
        prop = _CUmemAllocationProp()
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED
        prop.requestedHandleTypes = 0
        prop.location = _CUmemLocation(CU_MEM_LOCATION_TYPE_DEVICE, self.dev_idx)

        self._all_handles: list[int] = []
        self._free_handles: list[int] = []
        self.regions: dict[str, VMMVirtualRegion] = {}
        self._closed = False

        t0 = time.perf_counter()
        torch.cuda.empty_cache()
        free_drv, _ = torch.cuda.mem_get_info(self.device)
        safe_cap_slabs = max(0, int(free_drv - safety_free_bytes) // self.slab_bytes)
        if safe_cap_slabs <= 0:
            raise RuntimeError(
                f"UnifiedVMMPool: insufficient free VRAM ({free_drv / 2**30:.2f} GiB) "
                f"beyond safety_free_bytes ({safety_free_bytes / 2**30:.2f} GiB)"
            )
        alloc_slabs = min(target_slabs, safe_cap_slabs)
        try:
            for _ in range(alloc_slabs):
                h = ctypes.c_uint64(0)
                rc = lib.cuMemCreate(ctypes.byref(h), self.slab_bytes, ctypes.byref(prop), 0)
                if rc != 0:
                    break
                hv = int(h.value)
                self._all_handles.append(hv)
                self._free_handles.append(hv)
        except Exception:
            self.close()
            raise

        if not self._all_handles:
            raise RuntimeError("UnifiedVMMPool failed to allocate any physical VMM slabs")

        self.total_slabs: int = len(self._all_handles)
        self.total_bytes: int = self.total_slabs * self.slab_bytes
        self.switch_count: int = 0
        self.last_switch_ms: float = 0.0
        self.total_switch_ms: float = 0.0
        dt_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "UnifiedVMMPool initialized on cuda:%d: %d x %d MiB slabs = %.2f GiB in %.1f ms",
            self.dev_idx, self.total_slabs, self.slab_bytes // (1024 * 1024),
            self.total_bytes / 2**30, dt_ms,
        )

    @property
    def free_slabs(self) -> int:
        return len(self._free_handles)

    @property
    def mapped_slabs(self) -> int:
        return self.total_slabs - len(self._free_handles)

    def reserve_region(self, name: str, max_bytes: int) -> VMMVirtualRegion:
        if name in self.regions:
            raise ValueError(f"VMM region {name!r} already exists")
        reg = VMMVirtualRegion(name, max_bytes, self.slab_bytes, self.dev_idx, self.device)
        self.regions[name] = reg
        return reg

    def _take_handles(self, count: int) -> list[int]:
        if count > len(self._free_handles):
            raise RuntimeError(
                f"UnifiedVMMPool out of free slabs: need {count}, have {len(self._free_handles)}"
            )
        if count == 0:
            return []
        taken = self._free_handles[-count:]
        del self._free_handles[-count:]
        return taken

    def _return_handles(self, handles: Sequence[int]) -> None:
        self._free_handles.extend(int(h) for h in handles)

    def map_region_tail(self, name: str, start_slab: int, count: int) -> int:
        if count <= 0:
            return 0
        reg = self.regions[name]
        handles = self._take_handles(count)
        try:
            reg.map_range(start_slab, handles)
        except Exception:
            self._return_handles(handles)
            raise
        return count

    def unmap_region_tail(self, name: str, start_slab: int, count: int) -> int:
        if count <= 0:
            return 0
        reg = self.regions[name]
        freed = reg.unmap_range(start_slab, count)
        self._return_handles(freed)
        return len(freed)

    def record_switch(self, elapsed_ms: float) -> None:
        self.switch_count += 1
        self.last_switch_ms = float(elapsed_ms)
        self.total_switch_ms += float(elapsed_ms)

    def status(self) -> dict[str, Any]:
        return {
            "slab_bytes": self.slab_bytes,
            "total_slabs": self.total_slabs,
            "free_slabs": self.free_slabs,
            "total_gib": round(self.total_bytes / (1024.0 ** 3), 3),
            "switch_count": self.switch_count,
            "last_switch_ms": round(self.last_switch_ms, 3),
            "total_switch_ms": round(self.total_switch_ms, 3),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
        except Exception:
            pass
        for reg in list(self.regions.values()):
            try:
                freed = reg.close()
                self._return_handles(freed)
            except Exception:
                pass
        self.regions.clear()
        lib = _load_libcuda()
        for h in self._all_handles:
            try:
                lib.cuMemRelease(int(h))
            except Exception:
                pass
        self._all_handles.clear()
        self._free_handles.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
