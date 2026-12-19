"""Unified Dual-Regime ZipLinear & model-agnostic ``zipify_module`` walker.

Single-representation execution across ALL Omni inference regimes:
  * Memory-bound Decode (M <= decode_max_m): W8A16 fused GEMV (`real_gemv_decode_into`)
    reading 1.016 B/elem (1.97x fewer HBM bytes than BF16), or bit-exact ZipFloat
    fused register-decode GEMV (`zipfloat_gemv`, 1.44x lossless).
  * Compute-bound Prefill / Vision-Audio Encoder / DiT (M > decode_max_m):
    EXACT SAME 1.016 B/elem `(qw, sw)` buffer dispatched to SM89 INT8 Tensor Core
    GEMM (`real_gemm_topk_compact_into` with zero-duplicate Compact Top-K outlier
    epilogue, `real_gemm_into`, or `gemm_perrow_*`).

Supports CPU layer-by-layer quantization directly onto ``target_device`` so 30B-65B
Omni checkpoints (e.g., Qwen3-Omni-30B-A3B = 65.7 GiB BF16) never materialize full
BF16 weights on GPU.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from zipomni.config import PrecisionPolicy
from zipomni.kernels import bridge
from zipomni.kernels.zip_codec import ZipFloatTensor, zipfloat_decode, zipfloat_encode, zipfloat_gemv


# =============================================================================
# Per-Device Static Scratch Arenas (Zero Allocator Churn)
# =============================================================================
class _RealEngineArena:
    """Reusable workspace buffers for ``real_engine`` INT8 TC GEMM + Top-K."""

    def __init__(self, device: torch.device):
        self.device = device
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.qx = torch.empty(0, dtype=torch.int8, device=device)
        self.sx = torch.empty(0, dtype=torch.bfloat16, device=device)
        self.col_max = torch.empty(0, dtype=torch.int32, device=device)
        self.topk_vals = torch.empty(0, dtype=torch.int32, device=device)
        self.topk_idx = torch.empty(0, dtype=torch.int64, device=device)
        self.col_slot = torch.empty(0, dtype=torch.int32, device=device)
        self.idx_i32 = torch.empty(0, dtype=torch.int32, device=device)
        self.xc = torch.empty(0, dtype=torch.bfloat16, device=device)
        self.wc = torch.empty(0, dtype=torch.bfloat16, device=device)
        self.sk = torch.empty(1, dtype=torch.float32, device=device)
        self.empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
        self.empty_i64 = torch.empty(0, dtype=torch.int64, device=device)
        self.empty_bf16 = torch.empty(0, dtype=torch.bfloat16, device=device)

    def _grow(self, attr: str, need: int, dtype: torch.dtype) -> torch.Tensor:
        buf = getattr(self, attr)
        if buf.numel() < need:
            buf = torch.empty(need, dtype=dtype, device=self.device)
            setattr(self, attr, buf)
        return buf

    def slice_ws(self, M: int, N: int, K: int, bk: int, ko: int) -> list[torch.Tensor]:
        KB = K // bk
        Mp = ((M + 255) // 256) * 256
        qx = self._grow("qx", M * K, torch.int8)[: M * K].view(M, K)
        sx = self._grow("sx", KB * Mp, torch.bfloat16)[: KB * Mp].view(KB, Mp)
        sx.zero_()

        target_big = (self.sms * 7) // 8
        target_med = (self.sms * 3) // 4
        sk_need = 0
        if N % 256 == 0 and bk != 256:
            tiles = ((M + 127) // 128) * (N // 256)
            if (tiles < target_big and K >= 2048) or (M <= 64 and tiles <= self.sms * 2 and K >= 4096):
                sk_need = 4 * M * N
        else:
            tiles = ((M + 127) // 128) * (N // 128)
            if tiles < target_med and K >= 2048:
                sk_need = 4 * M * N
        sk_ws = self._grow("sk", max(1, sk_need), torch.float32)[: max(1, sk_need)]

        if ko > 0:
            col_max = self._grow("col_max", K, torch.int32)[:K]
            topk_vals = self._grow("topk_vals", ko, torch.int32)[:ko]
            topk_idx = self._grow("topk_idx", ko, torch.int64)[:ko]
            col_slot = self._grow("col_slot", K, torch.int32)[:K]
            idx_i32 = self._grow("idx_i32", ko, torch.int32)[:ko]
            xc = self._grow("xc", M * ko, torch.bfloat16)[: M * ko].view(M, ko)
            wc = self._grow("wc", N * ko, torch.bfloat16)[: N * ko].view(N, ko)
            return [qx, sx, col_max, topk_vals, topk_idx, col_slot, idx_i32, xc, wc, sk_ws]
        return [
            qx, sx, self.empty_i32, self.empty_i32, self.empty_i64,
            self.empty_i32, self.empty_i32, self.empty_bf16, self.empty_bf16, sk_ws,
        ]


class _PerRowArena:
    def __init__(self, device: torch.device):
        self.device = device
        self.qx = torch.empty(0, dtype=torch.int8, device=device)
        self.sx = torch.empty(0, dtype=torch.float32, device=device)
        self.col_max = torch.empty(0, dtype=torch.int32, device=device)
        self.topk_vals = torch.empty(0, dtype=torch.int32, device=device)
        self.topk_idx = torch.empty(0, dtype=torch.int64, device=device)
        self.col_slot = torch.empty(0, dtype=torch.int32, device=device)
        self.idx_i32 = torch.empty(0, dtype=torch.int32, device=device)
        self.xc = torch.empty(0, dtype=torch.bfloat16, device=device)
        self.wc = torch.empty(0, dtype=torch.bfloat16, device=device)

    def _grow(self, attr: str, need: int, dtype: torch.dtype) -> torch.Tensor:
        buf = getattr(self, attr)
        if buf.numel() < need:
            buf = torch.empty(need, dtype=dtype, device=self.device)
            setattr(self, attr, buf)
        return buf

    def slice_plain(self, M: int, K: int):
        return (
            self._grow("qx", M * K, torch.int8)[: M * K].view(M, K),
            self._grow("sx", M, torch.float32)[:M],
        )

    def slice_topk(self, M: int, N: int, K: int, kp: int) -> list[torch.Tensor]:
        return [
            self._grow("qx", M * K, torch.int8)[: M * K].view(M, K),
            self._grow("sx", M, torch.float32)[:M],
            self._grow("col_max", K, torch.int32)[:K],
            self._grow("topk_vals", kp, torch.int32)[:kp],
            self._grow("topk_idx", kp, torch.int64)[:kp],
            self._grow("col_slot", K, torch.int32)[:K],
            self._grow("idx_i32", kp, torch.int32)[:kp],
            self._grow("xc", M * kp, torch.bfloat16)[: M * kp].view(M, kp),
            self._grow("wc", N * kp, torch.bfloat16)[: N * kp].view(N, kp),
        ]


_REAL_ARENAS: dict[int, _RealEngineArena] = {}
_PERROW_ARENAS: dict[int, _PerRowArena] = {}
_ZF_SCRATCH: dict[int, torch.Tensor] = {}


def _get_real_arena(dev: torch.device) -> _RealEngineArena:
    idx = dev.index if dev.index is not None else 0
    if idx not in _REAL_ARENAS:
        _REAL_ARENAS[idx] = _RealEngineArena(dev)
    return _REAL_ARENAS[idx]


def _get_perrow_arena(dev: torch.device) -> _PerRowArena:
    idx = dev.index if dev.index is not None else 0
    if idx not in _PERROW_ARENAS:
        _PERROW_ARENAS[idx] = _PerRowArena(dev)
    return _PERROW_ARENAS[idx]


def _get_zf_scratch(dev: torch.device, need: int) -> torch.Tensor:
    idx = dev.index if dev.index is not None else 0
    buf = _ZF_SCRATCH.get(idx)
    if buf is None or buf.numel() < need:
        buf = torch.empty(need, dtype=torch.bfloat16, device=dev)
        _ZF_SCRATCH[idx] = buf
    return buf


# =============================================================================
# Policy Resolution Helpers
# =============================================================================
def resolve_policy(policy: PrecisionPolicy | str | None) -> PrecisionPolicy:
    if policy is None:
        return PrecisionPolicy()
    if isinstance(policy, PrecisionPolicy):
        return policy
    p = str(policy).strip().lower()
    if p in ("zipomni", "auto", "full"):
        return PrecisionPolicy(linear_mode="auto", topk="auto")
    if p in ("bf16", "off", "none"):
        return PrecisionPolicy(linear_mode="bf16", attn_mode="sdpa", moe_mode="bf16")
    if p in ("zipfloat", "zipfloat_only", "lossless"):
        return PrecisionPolicy(linear_mode="zipfloat", attn_mode="sdpa", moe_mode="zipfloat")
    if p in ("ziptc_plain", "plain"):
        return PrecisionPolicy(linear_mode="ziptc_plain", topk=0)
    if p in ("ziptc_topk", "topk", "topk64"):
        return PrecisionPolicy(linear_mode="ziptc_topk", topk=64)
    if p in ("ziptc_perrow", "perrow"):
        return PrecisionPolicy(linear_mode="ziptc_perrow", topk=64)
    if p in ("hybrid_exact_decode", "hybrid"):
        return PrecisionPolicy(linear_mode="hybrid_exact_decode", topk="auto")
    raise ValueError(f"Unknown precision policy preset: {policy!r}")


def _resolve_topk(topk: int | str, K: int) -> int:
    if isinstance(topk, str):
        if topk == "auto":
            # ~1% outlier protection rounded to multiple of 32 (capped at 64 for <=11% overhead)
            if K < 1024:
                return 0
            return min(64, max(32, ((K // 100) // 32) * 32))
        topk = int(topk)
    ko = int(topk)
    if ko <= 0 or K < ko * 4:
        return 0
    return (ko // 32) * 32


@torch.no_grad()
def _prepare_ziptc_cpu_or_gpu(w_bf16: torch.Tensor, bk: int, target_device: torch.device | None):
    """Quantize [N, K] BF16 -> (qw [N, K] int8, sw [KB, Np] bf16) using GPU kernel (or CPU chunking)."""
    N, K = w_bf16.shape
    w_c = w_bf16.to(torch.bfloat16).contiguous()
    if w_c.is_cuda:
        re = bridge.real_engine()
        with torch.cuda.device(w_c.device):
            qw, sw = re.real_prepare_weight(w_c, bk)
        if target_device is not None and qw.device != target_device:
            qw, sw = qw.to(target_device), sw.to(target_device)
        return qw, sw
    if target_device is not None and target_device.type == "cuda" and bridge.available("real_engine"):
        # Move ONLY this single layer temporarily to target GPU, quantize in <0.2 ms, drop BF16 immediately!
        re = bridge.real_engine()
        with torch.cuda.device(target_device):
            w_gpu = w_c.to(target_device)
            qw, sw = re.real_prepare_weight(w_gpu, bk)
            del w_gpu
        return qw, sw
    # Pure CPU fallback (identical math to real_prepare_weight)
    KB = K // bk
    Np = ((N + 255) // 256) * 256
    w_blk = w_c.float().view(N, KB, bk)
    amax = w_blk.abs().amax(dim=-1)  # [N, KB]
    sc = (amax / 127.0).clamp_min(1e-12)
    qw = torch.clamp(torch.round(w_blk / sc.unsqueeze(-1)), -127.0, 127.0).to(torch.int8).view(N, K).contiguous()
    sw = torch.zeros((KB, Np), dtype=torch.bfloat16)
    sw[:, :N] = sc.t().to(torch.bfloat16)
    if target_device is not None:
        qw, sw = qw.to(target_device), sw.to(target_device)
    return qw, sw


# =============================================================================
# Unified Dual-Regime ZipLinear
# =============================================================================
class ZipLinear(nn.Module):
    """Drop-in replacement for ``nn.Linear`` unifying ZipFloat / W8A16 decode & ZipTC INT8 TC prefill."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        mode: str = "auto",
        *,
        bk: int = 128,
        topk: int = 64,
        decode_max_m: int = 0,
        has_bias: bool = False,
        m_chunk: int = 16384,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.mode = mode
        self.bk = int(bk)
        self.topk = int(topk)
        # Roofline M*: memory-bound GEMV wins for M<=8 on smaller layers, M<=4 on large layers
        self.decode_max_m = int(decode_max_m) if decode_max_m > 0 else (8 if (in_features * out_features) < 32_000_000 else 4)
        self.m_chunk = int(m_chunk)

        # Buffers registered dynamically by `from_linear`
        self.register_buffer("qw", None)
        self.register_buffer("sw", None)
        self.register_buffer("bias", None)
        self.zf: ZipFloatTensor | None = None
        self._raw_bytes = in_features * out_features * 2
        self._zip_bytes = 0
        # Telemetry counters (negligible Python int increment, useful for ablation audits)
        self.decode_calls = 0
        self.prefill_calls = 0
        # Fast-path cached C++ callables & per-device arenas (zero dict/module lookup per forward!)
        self._is_auto = (mode == "auto")
        self._re_gemv = None
        self._re_gemm = None
        self._re_topk = None
        self._pr_plain = None
        self._pr_topk = None
        self._cached_dev_idx = -1
        self._cached_real_arena = None
        self._cached_pr_arena = None

    @property
    def weight(self):
        # Compatibility shim for HF layers checking `isinstance(linear.weight, torch.Tensor)`
        return None

    def _bind_fast_kernels(self, dev: torch.device) -> None:
        if dev.type != "cuda":
            self._cached_dev_idx = -1
            return
        idx = dev.index if dev.index is not None else 0
        self._cached_dev_idx = idx
        if self.mode in ("auto", "ziptc_plain", "ziptc_topk", "hybrid_exact_decode"):
            re = bridge.real_engine()
            self._re_gemv = re.real_gemv_decode_into
            self._re_gemm = re.real_gemm_into
            self._re_topk = re.real_gemm_topk_compact_into
            self._cached_real_arena = _get_real_arena(dev)
        elif self.mode == "ziptc_perrow":
            pr = bridge.perrow()
            self._pr_plain = pr.gemm_perrow_plain_into
            self._pr_topk = pr.gemm_perrow_topk_into
            self._cached_pr_arena = _get_perrow_arena(dev)

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        lin: nn.Linear,
        policy: PrecisionPolicy,
        *,
        mode_override: str | None = None,
        target_device: torch.device | str | None = None,
    ) -> "ZipLinear":
        N, K = lin.out_features, lin.in_features
        mode = mode_override or policy.linear_mode
        dev = torch.device(target_device) if target_device is not None else lin.weight.device
        bk = policy.bk
        if K % bk != 0:
            bk = 64 if (K % 64 == 0) else 128
        ko = 0 if mode == "ziptc_plain" else _resolve_topk(policy.topk, K)

        # Downgrade perrow -> auto if N % 256 != 0
        if mode == "ziptc_perrow" and (N % 256 != 0 or K % 64 != 0):
            mode = "auto"

        mod = cls(
            in_features=K,
            out_features=N,
            mode=mode,
            bk=bk,
            topk=ko,
            decode_max_m=policy.decode_max_m,
            has_bias=(lin.bias is not None),
        )
        w_src = lin.weight.detach()
        if lin.bias is not None:
            mod.bias = lin.bias.detach().to(device=dev, dtype=torch.bfloat16).contiguous()

        if mode == "zipfloat":
            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    w_tmp = w_src.to(device=dev, dtype=torch.bfloat16)
                    mod.zf = zipfloat_encode(w_tmp, row_aligned=True)
                    del w_tmp
            else:
                w_tmp = w_src.to(torch.bfloat16)
                mod.zf = zipfloat_encode(w_tmp, row_aligned=True)
                del w_tmp
            mod._zip_bytes = mod.zf.nbytes_compressed
        elif mode == "ziptc_perrow":
            pr = bridge.perrow()
            with torch.cuda.device(dev):
                w_gpu = w_src.to(device=dev, dtype=torch.bfloat16).contiguous()
                qw, sw = pr.prepare_weight_perrow(w_gpu)
                del w_gpu
            mod.qw = qw
            mod.sw = sw
            mod._zip_bytes = qw.numel() + sw.numel() * sw.element_size()
        elif mode == "hybrid_exact_decode":
            qw, sw = _prepare_ziptc_cpu_or_gpu(w_src, bk, dev)
            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    w_tmp = w_src.to(device=dev, dtype=torch.bfloat16)
                    mod.zf = zipfloat_encode(w_tmp, row_aligned=True)
                    del w_tmp
            else:
                w_tmp = w_src.to(torch.bfloat16)
                mod.zf = zipfloat_encode(w_tmp, row_aligned=True)
                del w_tmp
            mod.qw = qw
            mod.sw = sw
            mod._zip_bytes = qw.numel() + sw.numel() * sw.element_size() + mod.zf.nbytes_compressed
        else:
            # auto | ziptc_plain | ziptc_topk
            qw, sw = _prepare_ziptc_cpu_or_gpu(w_src, bk, dev)
            mod.qw = qw
            mod.sw = sw
            mod._zip_bytes = qw.numel() + sw.numel() * sw.element_size()
        mod._bind_fast_kernels(dev)
        return mod

    def _apply(self, fn):
        super()._apply(fn)
        if self.zf is not None:
            self.zf = ZipFloatTensor(
                plane8=fn(self.zf.plane8),
                expcode=fn(self.zf.expcode),
                lut=fn(self.zf.lut),
                esc=fn(self.zf.esc),
                esc_off=fn(self.zf.esc_off),
                orig_shape=self.zf.orig_shape,
                n_orig=self.zf.n_orig,
                k_pad=self.zf.k_pad,
                block=self.zf.block,
                bits=self.zf.bits,
            )
        wdev = self.weight_device
        if wdev.type == "cuda":
            self._bind_fast_kernels(wdev)
        else:
            self._cached_dev_idx = -1
        return self

    @property
    def weight_device(self) -> torch.device:
        if self.qw is not None:
            return self.qw.device
        if self.zf is not None:
            return self.zf.device
        return torch.device("cpu")

    def _forward_ziptc(self, x2: torch.Tensor) -> torch.Tensor:
        M, K = x2.shape
        N = self.out_features
        out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)

        if self._is_auto and M <= self.decode_max_m:
            self.decode_calls += 1
            self._re_gemv(x2, self.qw, self.sw, out, self.bk)
            return out

        self.prefill_calls += 1
        arena = self._cached_real_arena if self._cached_real_arena is not None else _get_real_arena(x2.device)
        use_ko = self.topk if (self.topk > 0 and M >= 16) else 0
        if M <= self.m_chunk:
            ws = arena.slice_ws(M, N, K, self.bk, use_ko)
            if use_ko > 0:
                self._re_topk(x2, self.qw, self.sw, ws, out, self.bk, use_ko, False, -1, -1)
            else:
                self._re_gemm(x2, self.qw, self.sw, ws, out, self.bk, -1, -1)
            return out
        for start in range(0, M, self.m_chunk):
            end = min(M, start + self.m_chunk)
            mc = end - start
            xc = x2[start:end]
            oc = out[start:end]
            ws = arena.slice_ws(mc, N, K, self.bk, use_ko)
            if use_ko > 0:
                self._re_topk(xc, self.qw, self.sw, ws, oc, self.bk, use_ko, False, -1, -1)
            else:
                self._re_gemm(xc, self.qw, self.sw, ws, oc, self.bk, -1, -1)
        return out

    def _forward_perrow(self, x2: torch.Tensor) -> torch.Tensor:
        M, K = x2.shape
        N = self.out_features
        arena = self._cached_pr_arena if self._cached_pr_arena is not None else _get_perrow_arena(x2.device)
        out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
        use_kp = self.topk if (self.topk > 0 and M >= 128) else 0
        if M <= self.decode_max_m:
            self.decode_calls += 1
        else:
            self.prefill_calls += 1
        for start in range(0, M, self.m_chunk):
            end = min(M, start + self.m_chunk)
            mc = end - start
            xc = x2[start:end]
            oc = out[start:end]
            if use_kp > 0:
                ws = arena.slice_topk(mc, N, K, use_kp)
                self._pr_topk(xc, self.qw, self.sw, ws, oc, use_kp, False, -1)
            else:
                qx, sx = arena.slice_plain(mc, K)
                self._pr_plain(xc, self.qw, self.sw, qx, sx, oc, -1)
        return out

    def _forward_zipfloat(self, x2: torch.Tensor) -> torch.Tensor:
        M = x2.shape[0]
        if M <= 4 and x2.is_cuda:
            self.decode_calls += 1
            return zipfloat_gemv(x2, self.zf, bias=self.bias)
        self.prefill_calls += 1
        scratch = _get_zf_scratch(x2.device, self.zf.plane8.numel()) if x2.is_cuda else None
        w_bf16 = zipfloat_decode(self.zf, out=scratch)
        return F.linear(x2, w_bf16, self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        K = self.in_features
        x2 = x.reshape(-1, K)
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        if not x2.is_contiguous():
            x2 = x2.contiguous()

        if x2.is_cuda:
            dev_idx = x2.device.index
            if dev_idx != self._cached_dev_idx:
                self._bind_fast_kernels(x2.device)
            prev_dev = torch._C._cuda_getDevice()
            need_swap = prev_dev != dev_idx
            if need_swap:
                torch._C._cuda_setDevice(dev_idx)
            try:
                # Ultra-low-overhead inline decode fast path (zero Python wrapper / context-mgr overhead!)
                M = x2.shape[0]
                bias_fused = False
                if self._is_auto and M <= self.decode_max_m:
                    self.decode_calls += 1
                    out = torch.empty((M, self.out_features), device=x2.device, dtype=torch.bfloat16)
                    self._re_gemv(x2, self.qw, self.sw, out, self.bk)
                elif self.mode == "zipfloat":
                    out = self._forward_zipfloat(x2)
                    bias_fused = True
                elif self.mode == "hybrid_exact_decode":
                    if M <= self.decode_max_m:
                        out = self._forward_zipfloat(x2)
                        bias_fused = True
                    else:
                        out = self._forward_ziptc(x2)
                elif self.mode == "ziptc_perrow":
                    out = self._forward_perrow(x2)
                else:
                    out = self._forward_ziptc(x2)
                if self.bias is not None and not bias_fused:
                    out.add_(self.bias)
            finally:
                if need_swap:
                    torch._C._cuda_setDevice(prev_dev)
        else:
            if self.mode == "zipfloat":
                out = self._forward_zipfloat(x2)
            else:
                raise RuntimeError(f"ZipLinear mode={self.mode} requires CUDA input")
        if orig_dtype != torch.bfloat16:
            out = out.to(orig_dtype)
        return out.view(*orig_shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        cr = self._raw_bytes / max(1, self._zip_bytes)
        return (
            f"in={self.in_features}, out={self.out_features}, mode={self.mode}, "
            f"bk={self.bk}, topk={self.topk}, decode_max_m={self.decode_max_m}, cr={cr:.2f}x"
        )


# =============================================================================
# Model-Agnostic Recursive Tree Walker
# =============================================================================
def _should_skip(full_name: str, lin: nn.Linear, policy: PrecisionPolicy) -> str | None:
    low = full_name.lower()
    if full_name in policy.skip_exact_names:
        return "skip_exact_name"
    for pat in policy.skip_names:
        if pat.lower() in low:
            return f"skip_name:{pat}"
    N, K = lin.out_features, lin.in_features
    if N < policy.min_features or K < policy.min_features:
        return f"small_shape:{N}x{K}"
    if policy.linear_mode != "zipfloat":
        if N % 128 != 0 or (K % policy.bk != 0 and K % 64 != 0):
            return f"unaligned_shape:{N}x{K}"
    return None


@torch.no_grad()
def zipify_module(
    module: nn.Module,
    policy: PrecisionPolicy | str | None = None,
    *,
    target_device: torch.device | str | None = None,
    name_prefix: str = "",
    **extra_kw: Any,
) -> dict[str, Any]:
    """Recursively convert eligible ``nn.Linear`` layers inside ``module`` to ``ZipLinear``.

    Model-agnostic: skips tiny/head/norm/router/unaligned layers cleanly, supports
    CPU-loaded weights quantized directly onto ``target_device`` (layer-by-layer) to
    prevent BF16 OOM on 30B-65B Omni models, and returns a JSON-serializable report.
    """
    pol = resolve_policy(policy)
    if pol.linear_mode == "bf16":
        return {"mode": "bf16", "replaced": 0, "skipped": 0, "raw_bytes": 0, "zip_bytes": 0, "compression_ratio": 1.0}

    replaced = 0
    skipped = 0
    raw_bytes = 0
    zip_bytes = 0
    mode_counts: dict[str, int] = {}
    skip_reasons: dict[str, int] = {}

    def _walk(parent: nn.Module, prefix: str) -> None:
        nonlocal replaced, skipped, raw_bytes, zip_bytes
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, ZipLinear):
                continue
            if isinstance(child, nn.Linear):
                # Force lossless ZipFloat on explicitly named sensitive modules
                zf_match = any(p.lower() in full_name.lower() for p in pol.zipfloat_names)
                mode_ov = "zipfloat" if zf_match else None
                reason = None if zf_match else _should_skip(full_name, child, pol)
                if reason is not None:
                    skipped += 1
                    key = reason.split(":")[0]
                    skip_reasons[key] = skip_reasons.get(key, 0) + 1
                    continue
                zl = ZipLinear.from_linear(child, pol, mode_override=mode_ov, target_device=target_device)
                setattr(parent, child_name, zl)
                del child
                replaced += 1
                raw_bytes += zl._raw_bytes
                zip_bytes += zl._zip_bytes
                mode_counts[zl.mode] = mode_counts.get(zl.mode, 0) + 1
            else:
                _walk(child, full_name)

    _walk(module, name_prefix)
    if target_device is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "mode": pol.linear_mode,
        "replaced": replaced,
        "skipped": skipped,
        "raw_bytes": raw_bytes,
        "zip_bytes": zip_bytes,
        "compression_ratio": round(raw_bytes / max(1, zip_bytes), 4) if raw_bytes else 1.0,
        "mode_counts": mode_counts,
        "skip_reasons": skip_reasons,
    }


def collect_zip_stats(module: nn.Module) -> dict[str, int]:
    """Sum decode_calls and prefill_calls across all ZipLinear submodules."""
    d_calls, p_calls, n_mod = 0, 0, 0
    for m in module.modules():
        if isinstance(m, ZipLinear):
            d_calls += m.decode_calls
            p_calls += m.prefill_calls
            n_mod += 1
    return {"modules": n_mod, "decode_calls": d_calls, "prefill_calls": p_calls}
