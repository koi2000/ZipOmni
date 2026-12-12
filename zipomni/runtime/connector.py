"""ZipConnector: High-bandwidth inter-GPU & inter-stage transport for P2P=False PCIe servers.

Supports:
  1. Single-process multi-GPU pipelined chunked pinned-host DMA (8 chunks overlapped
     full-duplex on dedicated D2H + H2D CUDA streams; eliminates malloc & serialization).
  2. Multi-process 2-rank ZipPipe-SHM full-duplex POSIX SHM DMA ring (18 GB/s raw via
     ``csrc/zippipe_shm_ring.cpp``).
  3. Optional wire compression on the sending GPU before PCIe transfer:
       * ``none``     : raw BF16/FP32 payload (bit-exact)
       * ``zipact``   : online block-aligned INT8 (~1.96x smaller on wire, <0.35% Rel-L2 -> ~34 GB/s eff.)
       * ``zipfloat`` : bit-exact BF16 exponent-mantissa compression (~1.44x smaller on wire, 0 error)
  4. PCIe TDM coordination hooks so background layer offload never collides with PP DMA.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import torch

from zipomni.kernels import bridge
from zipomni.kernels.zip_codec import (
    ZipActPacket,
    ZipFloatTensor,
    decode_zipact,
    encode_zipact,
    zipfloat_decode,
    zipfloat_encode,
)

# =============================================================================
# Global PCIe TDM Arbiter (Connector DMA vs. Offload H2D)
# =============================================================================
_TDM_LOCK = threading.Lock()
_TDM_ACTIVE_COUNT = 0
_TDM_PENDING_FLUSH: list[Callable[[], None]] = []


def tdm_is_active() -> bool:
    return _TDM_ACTIVE_COUNT > 0


def tdm_begin() -> None:
    global _TDM_ACTIVE_COUNT
    with _TDM_LOCK:
        _TDM_ACTIVE_COUNT += 1


def tdm_end() -> None:
    global _TDM_ACTIVE_COUNT
    callbacks: list[Callable[[], None]] = []
    with _TDM_LOCK:
        _TDM_ACTIVE_COUNT = max(0, _TDM_ACTIVE_COUNT - 1)
        if _TDM_ACTIVE_COUNT == 0 and _TDM_PENDING_FLUSH:
            callbacks = list(_TDM_PENDING_FLUSH)
            _TDM_PENDING_FLUSH.clear()
    for cb in callbacks:
        cb()


def tdm_defer_or_run(cb: Callable[[], None]) -> bool:
    """If a ZipConnector transfer holds the PCIe bus, defer ``cb``; else run now. Returns True if deferred."""
    with _TDM_LOCK:
        if _TDM_ACTIVE_COUNT > 0:
            _TDM_PENDING_FLUSH.append(cb)
            return True
    cb()
    return False


# =============================================================================
# Pipelined Pinned-Host Staging Pool (Per (src, dst) Pair)
# =============================================================================
class _PinnedStagePool:
    """Reusable pinned host ring buffer for zero-malloc pipelined D2H -> H2D transfers."""

    def __init__(self, src_idx: int, dst_idx: int, num_chunks: int = 8):
        self.src_idx = src_idx
        self.dst_idx = dst_idx
        self.num_chunks = num_chunks
        self.d2h_stream = torch.cuda.Stream(device=src_idx)
        self.h2d_stream = torch.cuda.Stream(device=dst_idx)
        self.host_buf = torch.empty(0, dtype=torch.uint8, pin_memory=True)
        self.chunk_events = [torch.cuda.Event() for _ in range(num_chunks)]
        self.done_event = torch.cuda.Event()

    def ensure_host(self, nbytes: int) -> torch.Tensor:
        if self.host_buf.numel() < nbytes:
            alloc = max(nbytes, 16 << 20)
            self.host_buf = torch.empty(alloc, dtype=torch.uint8, pin_memory=True)
        return self.host_buf[:nbytes]


_POOLS: dict[tuple[int, int], _PinnedStagePool] = {}
_POOL_LOCK = threading.Lock()


def _get_pool(src_idx: int, dst_idx: int, num_chunks: int = 8) -> _PinnedStagePool:
    key = (src_idx, dst_idx)
    p = _POOLS.get(key)
    if p is not None:
        return p
    with _POOL_LOCK:
        if key not in _POOLS:
            _POOLS[key] = _PinnedStagePool(src_idx, dst_idx, num_chunks=num_chunks)
        return _POOLS[key]


def _copy_tensor_pipelined_async(
    src_t: torch.Tensor,
    dst_dev: torch.device,
    pool: _PinnedStagePool,
    chunk_bytes: int = 4 << 20,
) -> tuple[torch.Tensor, torch.cuda.Event]:
    """Pipeline D2H and H2D across ``num_chunks`` chunks on dedicated CUDA copy streams."""
    src_dev = src_t.device
    src_flat = src_t.contiguous().view(-1).view(torch.uint8)
    nbytes = src_flat.numel()
    dst_out = torch.empty(src_t.shape, dtype=src_t.dtype, device=dst_dev)
    dst_flat = dst_out.view(-1).view(torch.uint8)
    if nbytes == 0:
        ev = torch.cuda.Event()
        with torch.cuda.device(dst_dev):
            ev.record(pool.h2d_stream)
        return dst_out, ev

    # Wait for BOTH producer compute on src's current stream AND previous H2D on pool.host_buf!
    src_ready = torch.cuda.Event()
    with torch.cuda.device(src_dev):
        src_ready.record(torch.cuda.current_stream(src_dev))
        pool.d2h_stream.wait_event(src_ready)
        if getattr(pool, "has_pending", False):
            pool.d2h_stream.wait_event(pool.done_event)

    host_view = pool.ensure_host(nbytes)

    # Small tensors (< 512 KiB): single hop minimizes event overhead
    if nbytes < (512 << 10):
        with torch.cuda.device(src_dev):
            with torch.cuda.stream(pool.d2h_stream):
                host_view.copy_(src_flat, non_blocking=True)
                pool.chunk_events[0].record(pool.d2h_stream)
        with torch.cuda.device(dst_dev):
            with torch.cuda.stream(pool.h2d_stream):
                pool.h2d_stream.wait_event(pool.chunk_events[0])
                dst_flat.copy_(host_view, non_blocking=True)
                pool.done_event.record(pool.h2d_stream)
                pool.has_pending = True
                ev = torch.cuda.Event()
                ev.record(pool.h2d_stream)
        return dst_out, ev

    # Pipelined multi-chunk D2H -> H2D overlap (saturates bidirectional PCIe Gen4!)
    n_chunks = min(pool.num_chunks, max(2, (nbytes + chunk_bytes - 1) // chunk_bytes))
    step = (nbytes + n_chunks - 1) // n_chunks
    for c in range(n_chunks):
        s0 = c * step
        s1 = min(nbytes, s0 + step)
        if s0 >= s1:
            break
        with torch.cuda.device(src_dev):
            with torch.cuda.stream(pool.d2h_stream):
                host_view[s0:s1].copy_(src_flat[s0:s1], non_blocking=True)
                pool.chunk_events[c].record(pool.d2h_stream)
        with torch.cuda.device(dst_dev):
            with torch.cuda.stream(pool.h2d_stream):
                pool.h2d_stream.wait_event(pool.chunk_events[c])
                dst_flat[s0:s1].copy_(host_view[s0:s1], non_blocking=True)

    with torch.cuda.device(dst_dev):
        pool.done_event.record(pool.h2d_stream)
        pool.has_pending = True
        ev = torch.cuda.Event()
        ev.record(pool.h2d_stream)
    return dst_out, ev


def _pack_flat_tensors(tensors: list[torch.Tensor]) -> tuple[torch.Tensor, list[tuple[int, int, tuple[int, ...], torch.dtype]]]:
    """Pack multiple tensors on the same device into one 16-byte-aligned flat uint8 buffer."""
    meta = []
    off = 0
    for t in tensors:
        b = t.contiguous().view(-1).view(torch.uint8)
        nb = b.numel()
        meta.append((off, off + nb, tuple(t.shape), t.dtype))
        off = ((off + nb + 15) // 16) * 16
    flat = torch.empty(max(16, off), dtype=torch.uint8, device=tensors[0].device)
    for t, (s0, s1, _, _) in zip(tensors, meta):
        if s1 > s0:
            flat[s0:s1].copy_(t.contiguous().view(-1).view(torch.uint8))
    return flat, meta


def _unpack_flat_tensors(flat: torch.Tensor, meta: list[tuple[int, int, tuple[int, ...], torch.dtype]]) -> list[torch.Tensor]:
    out = []
    for s0, s1, shape, dtype in meta:
        out.append(flat[s0:s1].view(dtype).view(shape))
    return out


@dataclass
class TransferHandle:
    """Async transfer handle returned by ``ZipConnector.send_async``."""

    dst_device: torch.device
    codec: str
    event: Optional[torch.cuda.Event]
    payload: object
    t_start: float
    raw_bytes: int
    wire_bytes: int
    tdm_held: bool
    on_complete: Optional[Callable[[float], None]] = None
    _done: bool = False
    _result: Optional[torch.Tensor] = None

    def wait(self) -> torch.Tensor:
        if self._done:
            return self._result  # type: ignore[return-value]
        if self.dst_device.type == "cuda" and self.event is not None:
            with torch.cuda.device(self.dst_device):
                torch.cuda.current_stream(self.dst_device).wait_event(self.event)
        if self.codec == "none":
            out = self.payload  # type: ignore[assignment]
        elif self.codec == "zipact":
            with torch.cuda.device(self.dst_device) if self.dst_device.type == "cuda" else _NullCtx():
                out = decode_zipact(self.payload)  # type: ignore[arg-type]
        elif self.codec == "zipfloat":
            with torch.cuda.device(self.dst_device) if self.dst_device.type == "cuda" else _NullCtx():
                zf, orig_dtype = self.payload  # type: ignore[misc]
                out = zipfloat_decode(zf)
                if orig_dtype != torch.bfloat16:
                    out = out.to(orig_dtype)
        else:
            raise ValueError(f"Unknown codec {self.codec}")

        if self.tdm_held:
            tdm_end()
        dt = time.perf_counter() - self.t_start
        if self.on_complete is not None:
            self.on_complete(dt)
        self._result = out
        self._done = True
        return out


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class ZipConnector:
    """Unified inter-GPU / inter-stage connector with optional Zip wire compression & PCIe TDM.

    Callable as:
      * ``handle = conn.send_async(tensor); out = handle.wait()``
      * ``out = conn.transfer(tensor)``
      * ``out = conn(tensor)`` or ``out = conn(tensor, dst_dev)`` (LayerSplit hook API!)
    """

    def __init__(
        self,
        src_device: str | torch.device | None = None,
        dst_device: str | torch.device | None = None,
        *,
        codec: str = "none",
        transport: str = "auto",
        chunk_bytes: int = 4 << 20,
        num_chunks: int = 8,
        bk: int = 128,
        min_compress_bytes: int = 64 << 10,
        tdm: bool = True,
    ):
        assert codec in ("none", "zipact", "zipfloat"), f"Invalid codec {codec!r}"
        self.src_device = torch.device(src_device) if src_device is not None else None
        self.dst_device = torch.device(dst_device) if dst_device is not None else None
        self.codec = codec
        self.transport = transport
        self.chunk_bytes = int(chunk_bytes)
        self.num_chunks = int(num_chunks)
        self.bk = int(bk)
        self.min_compress_bytes = int(min_compress_bytes)
        self.tdm = bool(tdm)

        # Cumulative telemetry
        self.transfers = 0
        self.raw_bytes = 0
        self.wire_bytes = 0
        self.transfer_s = 0.0

    def _record_done(self, raw_b: int, wire_b: int, dt: float) -> None:
        self.transfers += 1
        self.raw_bytes += raw_b
        self.wire_bytes += wire_b
        self.transfer_s += dt

    def stats(self) -> dict[str, float | int | str]:
        eff_gbps = (self.raw_bytes / 1e9) / max(1e-9, self.transfer_s) if self.transfer_s > 0 else 0.0
        wire_gbps = (self.wire_bytes / 1e9) / max(1e-9, self.transfer_s) if self.transfer_s > 0 else 0.0
        return {
            "codec": self.codec,
            "transport": self.transport,
            "transfers": self.transfers,
            "raw_bytes": self.raw_bytes,
            "wire_bytes": self.wire_bytes,
            "compression_ratio": round(self.raw_bytes / max(1, self.wire_bytes), 4) if self.raw_bytes else 1.0,
            "transfer_s": round(self.transfer_s, 6),
            "effective_gbps": round(eff_gbps, 2),
            "wire_gbps": round(wire_gbps, 2),
        }

    def _can_peer(self, src: torch.device, dst: torch.device) -> bool:
        if self.transport == "pinned":
            return False
        if src.type != "cuda" or dst.type != "cuda":
            return False
        try:
            return bool(torch.cuda.can_device_access_peer(src.index, dst.index))
        except Exception:
            return False

    def _xfer_tensor_async(self, t: torch.Tensor, dst: torch.device) -> tuple[torch.Tensor, Optional[torch.cuda.Event]]:
        src = t.device
        if src == dst:
            return t, None
        if src.type != "cuda" or dst.type != "cuda":
            return t.to(dst, non_blocking=True), None
        if self._can_peer(src, dst):
            pool = _get_pool(src.index, dst.index, self.num_chunks)
            ready = torch.cuda.Event()
            with torch.cuda.device(src):
                ready.record(torch.cuda.current_stream(src))
            with torch.cuda.device(dst):
                pool.h2d_stream.wait_event(ready)
                with torch.cuda.stream(pool.h2d_stream):
                    out = t.to(dst, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(pool.h2d_stream)
            return out, ev
        # P2P=False PCIe path: pipelined multi-chunk pinned-host DMA!
        pool = _get_pool(src.index, dst.index, self.num_chunks)
        return _copy_tensor_pipelined_async(t, dst, pool, chunk_bytes=self.chunk_bytes)

    def send_async(self, t: torch.Tensor, dst_device: str | torch.device | None = None) -> TransferHandle:
        dst = torch.device(dst_device) if dst_device is not None else self.dst_device
        if dst is None:
            raise ValueError("dst_device must be provided either at init or send_async()")
        t0 = time.perf_counter()
        raw_b = t.numel() * t.element_size()

        if t.device == dst:
            return TransferHandle(dst, "none", None, t, t0, raw_b, raw_b, False, lambda dt: self._record_done(raw_b, raw_b, dt))

        use_codec = self.codec
        if raw_b < self.min_compress_bytes or not torch.is_floating_point(t):
            use_codec = "none"
        if use_codec == "zipfloat" and t.dtype not in (torch.bfloat16,):
            use_codec = "none"

        tdm_held = False
        if self.tdm and t.device.type == "cuda" and dst.type == "cuda":
            tdm_begin()
            tdm_held = True

        if use_codec == "none":
            out_t, ev = self._xfer_tensor_async(t, dst)
            return TransferHandle(
                dst, "none", ev, out_t, t0, raw_b, raw_b, tdm_held,
                lambda dt: self._record_done(raw_b, raw_b, dt),
            )

        if use_codec == "zipact":
            with torch.cuda.device(t.device) if t.device.type == "cuda" else _NullCtx():
                pkt = encode_zipact(t, bk=self.bk)
                flat, meta = _pack_flat_tensors([pkt.q, pkt.scale])
            wire_b = flat.numel()
            flat_d, ev = self._xfer_tensor_async(flat, dst)
            q_dst, s_dst = _unpack_flat_tensors(flat_d, meta)
            dst_pkt = ZipActPacket(q=q_dst, scale=s_dst, orig_shape=pkt.orig_shape, orig_dtype=pkt.orig_dtype, bk=pkt.bk)
            return TransferHandle(
                dst, "zipact", ev, dst_pkt, t0, raw_b, wire_b, tdm_held,
                lambda dt: self._record_done(raw_b, wire_b, dt),
            )

        # zipfloat (bit-exact BF16 wire compression, packed into ONE pipelined DMA!)
        with torch.cuda.device(t.device) if t.device.type == "cuda" else _NullCtx():
            zf = zipfloat_encode(t, row_aligned=False)
            flat, meta = _pack_flat_tensors([zf.plane8, zf.expcode, zf.lut, zf.esc, zf.esc_off])
        wire_b = flat.numel()
        flat_d, ev = self._xfer_tensor_async(flat, dst)
        p8_d, ec_d, lt_d, es_d, eo_d = _unpack_flat_tensors(flat_d, meta)
        zf_dst = ZipFloatTensor(
            plane8=p8_d, expcode=ec_d, lut=lt_d, esc=es_d, esc_off=eo_d,
            orig_shape=zf.orig_shape, n_orig=zf.n_orig, k_pad=zf.k_pad, block=zf.block, bits=zf.bits,
        )
        return TransferHandle(
            dst, "zipfloat", ev, (zf_dst, t.dtype), t0, raw_b, wire_b, tdm_held,
            lambda dt: self._record_done(raw_b, wire_b, dt),
        )

    def transfer(self, t: torch.Tensor, dst_device: str | torch.device | None = None) -> torch.Tensor:
        return self.send_async(t, dst_device=dst_device).wait()

    def __call__(self, t: torch.Tensor, dst_device: str | torch.device | None = None) -> torch.Tensor:
        return self.transfer(t, dst_device=dst_device)


class ZipPipeShmConnector:
    """Multi-process 2-rank 18 GB/s full-duplex POSIX-SHM DMA ring wrapper (`csrc/zippipe_shm_ring.cpp`)."""

    def __init__(self, name: str, rank: int, slot_bytes: int = 256 << 20, num_chunks: int = 8):
        self.mod = bridge.shm_ring()
        self.ring = self.mod.ZipPipeShmRing(name, int(rank), int(slot_bytes), int(num_chunks))

    def start_exchange(self, send_buf: torch.Tensor, recv_buf: torch.Tensor) -> None:
        tdm_begin()
        self.ring.start_exchange(send_buf, recv_buf)

    def wait_exchange(self) -> None:
        try:
            self.ring.wait_exchange()
        finally:
            tdm_end()

    def exchange(self, send_buf: torch.Tensor, recv_buf: torch.Tensor) -> torch.Tensor:
        self.start_exchange(send_buf, recv_buf)
        self.wait_exchange()
        return recv_buf

    def close(self) -> None:
        self.ring.close()
