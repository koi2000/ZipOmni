"""General Zip-Compressed Layerwise PCIe Offloader with Async Double-Buffering & PCIe TDM.

Transfers Zip-compressed weights from pinned CPU host RAM -> GPU VRAM over PCIe Gen4:
  * ``fmt="ziptc"``    : 1.016 B/elem (1.97x fewer PCIe bytes -> ~2x faster offload H2D!)
  * ``fmt="zipfloat"`` : ~1.39 B/elem (1.44x fewer PCIe bytes, 100% bit-exact BF16!)
  * ``fmt="bf16"``     : raw BF16 baseline (for apples-to-apples ablation!)

Supports asynchronous prefetching (`prefetch(layer_idx)`) on a dedicated H2D copy stream,
double-buffered GPU residency slots, and PCIe TDM deferral (defers offload H2D whenever
``ZipConnector`` is actively using the PCIe bus for inter-GPU PP activation transfer).
"""
from __future__ import annotations

import time
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn

from zipomni.config import OffloadConfig, PrecisionPolicy
from zipomni.kernels.zip_linear import ZipLinear, zipify_module
from zipomni.kernels.zip_moe import ZipMoEExperts, zipify_moe
from zipomni.runtime.connector import tdm_defer_or_run


def _pin_module_tensors(mod: nn.Module) -> int:
    """Move all parameters, buffers, and ZipFloat payloads in ``mod`` to pinned CPU RAM. Returns bytes."""
    total_b = 0
    mod.to("cpu")
    for p in mod.parameters():
        p.data = p.data.contiguous().pin_memory()
        total_b += p.numel() * p.element_size()
    for b_name, buf in list(mod.named_buffers()):
        if buf is not None:
            buf_p = buf.contiguous().pin_memory()
            # Reassign on owning module
            parts = b_name.split(".")
            owner = mod
            for part in parts[:-1]:
                owner = getattr(owner, part)
            owner._buffers[parts[-1]] = buf_p
            total_b += buf_p.numel() * buf_p.element_size()
    for sub in mod.modules():
        if isinstance(sub, ZipLinear) and sub.zf is not None:
            sub.zf = sub.zf.pin_memory()
            total_b += sub.zf.nbytes_compressed
        elif isinstance(sub, ZipMoEExperts) and sub.gu_zf is not None:
            sub.gu_zf = [z.pin_memory() for z in sub.gu_zf]
            sub.dn_zf = [z.pin_memory() for z in sub.dn_zf]
            total_b += sum(z.nbytes_compressed for z in sub.gu_zf) + sum(z.nbytes_compressed for z in sub.dn_zf)
    return total_b


def _copy_module_to_gpu_async(mod: nn.Module, dev: torch.device, stream: torch.cuda.Stream) -> dict[str, Any]:
    """Copy a pinned CPU module's tensors to ``dev`` on ``stream`` and return a snapshot to restore CPU refs."""
    saved_params = {}
    saved_bufs = {}
    saved_zf = {}
    with torch.cuda.device(dev), torch.cuda.stream(stream):
        for name, p in mod.named_parameters():
            saved_params[name] = p.data
            p.data = p.data.to(dev, non_blocking=True)
        for name, buf in mod.named_buffers():
            if buf is not None:
                parts = name.split(".")
                owner = mod
                for part in parts[:-1]:
                    owner = getattr(owner, part)
                saved_bufs[(owner, parts[-1])] = buf
                owner._buffers[parts[-1]] = buf.to(dev, non_blocking=True)
        for sub in mod.modules():
            if isinstance(sub, ZipLinear) and sub.zf is not None:
                saved_zf[sub] = ("linear", sub.zf)
                sub.zf = sub.zf.to(dev, non_blocking=True)
            elif isinstance(sub, ZipMoEExperts) and sub.gu_zf is not None:
                saved_zf[sub] = ("moe", sub.gu_zf, sub.dn_zf)
                sub.gu_zf = [z.to(dev, non_blocking=True) for z in sub.gu_zf]
                sub.dn_zf = [z.to(dev, non_blocking=True) for z in sub.dn_zf]
    return {"params": saved_params, "bufs": saved_bufs, "zf": saved_zf}


def _release_gpu_module(mod: nn.Module, snap: dict[str, Any]) -> None:
    """Restore pinned CPU references and immediately drop GPU weight tensors."""
    for name, orig in snap["params"].items():
        parts = name.split(".")
        owner = mod
        for part in parts[:-1]:
            owner = getattr(owner, part)
        getattr(owner, parts[-1]).data = orig
    for (owner, bname), orig in snap["bufs"].items():
        owner._buffers[bname] = orig
    for sub, info in snap["zf"].items():
        if info[0] == "linear":
            sub.zf = info[1]
        else:
            sub.gu_zf, sub.dn_zf = info[1], info[2]


class ZipLayerOffloader:
    """Asynchronous double-buffered Zip-compressed PCIe layer offloader."""

    def __init__(
        self,
        layers: Sequence[nn.Module],
        device: str | torch.device = "cuda:0",
        cfg: Optional[OffloadConfig] = None,
        *,
        resident_layers: int = 0,
        use_tdm: bool = True,
    ):
        self.layers = list(layers)
        self.device = torch.device(device)
        self.cfg = cfg or OffloadConfig(enable=True)
        self.resident_layers = min(int(resident_layers), len(self.layers))
        self.use_tdm = bool(use_tdm)
        self.h2d_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None

        self.layer_bytes: list[int] = []
        self._inflight: dict[int, tuple[dict[str, Any], torch.cuda.Event]] = {}
        self.total_h2d_bytes = 0
        self.total_h2d_s = 0.0
        self.tdm_deferrals = 0

        self._prepare_layers()

    @torch.no_grad()
    def _prepare_layers(self) -> None:
        fmt = self.cfg.fmt
        pol = (
            PrecisionPolicy(linear_mode="bf16", moe_mode="bf16")
            if fmt == "bf16"
            else PrecisionPolicy(linear_mode="zipfloat", moe_mode="zipfloat")
            if fmt == "zipfloat"
            else PrecisionPolicy(linear_mode="auto", moe_mode="ziptc")
        )
        for i, layer in enumerate(self.layers):
            is_res = i < self.resident_layers
            if fmt != "bf16":
                zipify_module(layer, pol, target_device=self.device if is_res else "cpu")
                zipify_moe(layer, pol, target_device=self.device if is_res else "cpu")
            if is_res:
                layer.to(self.device)
                self.layer_bytes.append(0)
            else:
                nb = _pin_module_tensors(layer) if self.cfg.pin_memory else 0
                self.layer_bytes.append(nb)

    def _issue_prefetch(self, idx: int) -> None:
        if idx < self.resident_layers or idx >= len(self.layers) or idx in self._inflight:
            return
        t0 = time.perf_counter()
        snap = _copy_module_to_gpu_async(self.layers[idx], self.device, self.h2d_stream)
        ev = torch.cuda.Event()
        with torch.cuda.device(self.device):
            ev.record(self.h2d_stream)
        self._inflight[idx] = (snap, ev)
        self.total_h2d_bytes += self.layer_bytes[idx]
        self.total_h2d_s += time.perf_counter() - t0

    def prefetch(self, idx: int) -> None:
        if idx < self.resident_layers or idx >= len(self.layers) or idx in self._inflight:
            return
        if self.use_tdm:
            deferred = tdm_defer_or_run(lambda: self._issue_prefetch(idx))
            if deferred:
                self.tdm_deferrals += 1
        else:
            self._issue_prefetch(idx)

    @torch.no_grad()
    def run_layers(
        self,
        h: torch.Tensor,
        *,
        layer_call: Optional[Callable[[nn.Module, torch.Tensor], torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Execute all layers sequentially while asynchronously prefetching ``i + 1..prefetch_depth``."""
        n = len(self.layers)
        depth = max(1, self.cfg.prefetch_depth)
        def _default_call(lyr: nn.Module, x: torch.Tensor) -> torch.Tensor:
            out = lyr(x)
            return out[0] if isinstance(out, tuple) else out

        call = layer_call or _default_call

        # Kick off initial prefetches
        for k in range(self.resident_layers, min(n, self.resident_layers + depth)):
            self.prefetch(k)

        for i in range(n):
            if i >= self.resident_layers:
                if i not in self._inflight:
                    self._issue_prefetch(i)
                snap, ev = self._inflight[i]
                with torch.cuda.device(self.device):
                    torch.cuda.current_stream(self.device).wait_event(ev)

            # Prefetch upcoming layer ahead of compute
            nxt = i + depth
            if nxt < n and nxt >= self.resident_layers:
                self.prefetch(nxt)

            h = call(self.layers[i], h)

            if i >= self.resident_layers:
                # Ensure compute finished reading layer i before dropping GPU copy
                ev_done = torch.cuda.Event()
                with torch.cuda.device(self.device):
                    ev_done.record(torch.cuda.current_stream(self.device))
                    self.h2d_stream.wait_event(ev_done)
                snap, _ = self._inflight.pop(i)
                _release_gpu_module(self.layers[i], snap)

        return h

    def stats(self) -> dict[str, Any]:
        return {
            "fmt": self.cfg.fmt,
            "num_layers": len(self.layers),
            "resident_layers": self.resident_layers,
            "offloaded_layers": len(self.layers) - self.resident_layers,
            "offload_bytes_per_pass": sum(self.layer_bytes),
            "total_h2d_bytes": self.total_h2d_bytes,
            "tdm_deferrals": self.tdm_deferrals,
        }
