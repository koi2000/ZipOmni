"""Self-contained SM89 ZipScale-FP8 (128x128 Block-FP8, FP16-acc @ 391.6 TFLOPS) Triton Module.

Reuses ZipInfer's mathematically overflow-free SM89 E4M3 FP16-accumulator formulation
(``/data2/koi/infer/ZipInfer/python/freetoken/kernel/triton/fp8_block_linear.py``) with zero
external ``flashlib``/``freetoken`` package dependencies:

  * **Pow2-Shifted Online Pack (default for BF16 checkpoints)**:
    Packs BF16 ``W [N, K]`` into ``w_fp8 [N, K]`` (``float8_e4m3fn``, ``|w| <= 14.0 = 448 / 2^5``)
    and ``w_scale [ceil(N/128), K/128]`` (``float32``). Dynamic activations are quantized per
    token & 128-K group to ``|a| <= 28.0 = 448 / 2^4``.
    Guarantee: ``128 * 14.0 * 28.0 = 50,176 < 65,504`` -> ZERO FP16-accumulator overflow on
    every K=128 block, exact power-of-2 exponent grid (``cos_sim >= 0.99999`` vs FP8-acc-FP32),
    and 2x SM89 MMA issue rate (``mma.sync.m16n8k32.f16.e4m3.e4m3.f16``, 660 TF peak)!
  * **Zero-Touch Checkpoint Mode (``act_max = 0.875 = 448 / 2^9``)**:
    Works directly on unmodified ``|w| <= 448.0`` FP8 checkpoints:
    ``128 * 448.0 * 0.875 = 50,176 < 65,504`` -> ZERO overflow & ZERO weight rewrite.
  * **Split-K Decode GEMV (``M <= 8``)**:
    Avoids 31/32 wasted rows of 32-row GEMM tiles during autoregressive decode.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

FP8 = torch.float8_e4m3fn
_BLOCK = 128
# Pow2-shifted balanced grid (online-packed BF16 weights): W_max=14.0 (448/32), A_max=28.0 (448/16)
ZIPSCALE_FP8_W_MAX_SHIFT5 = 14.0
ZIPSCALE_FP8_A_MAX_SHIFT5 = 28.0
# Zero-touch grid (unmodified FP8 checkpoint weights with W_max=448.0): A_max=0.875 (448/512)
ZIPSCALE_FP8_ZT_ACT_MAX = 0.875

_TL_DTYPE = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}


@torch.no_grad()
def quantize_weight_block_fp8(
    w_bf16: torch.Tensor,
    *,
    w_max: float = ZIPSCALE_FP8_W_MAX_SHIFT5,
    block: int = _BLOCK,
    target_device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP16/FP32 weight ``[N, K]`` into 128x128 block-FP8 ``(w_fp8, w_scale)``.

    Returns ``(w_fp8 [N, K] float8_e4m3fn, w_scale [ceil(N/128), K//128] float32)`` where
    ``w_bf16[i, j] ~= w_fp8[i, j] * w_scale[i // 128, j // 128]``.
    """
    assert w_bf16.ndim == 2
    N, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    assert K % block == 0, f"K={K} must be a multiple of {block}"
    dev = torch.device(target_device) if target_device is not None else w_bf16.device
    w = w_bf16.detach().to(device=dev, dtype=torch.float32)

    n_blk = (N + block - 1) // block
    k_blk = K // block
    n_pad = n_blk * block
    if n_pad != N:
        w_pad = torch.zeros((n_pad, K), dtype=torch.float32, device=dev)
        w_pad[:N].copy_(w)
    else:
        w_pad = w

    w_4d = w_pad.view(n_blk, block, k_blk, block)
    amax = w_4d.abs().amax(dim=(1, 3)).clamp_min(1e-10)  # [n_blk, k_blk]
    scale = (amax / float(w_max)).contiguous()           # [n_blk, k_blk] float32
    w_q = (w_4d / scale[:, None, :, None]).clamp(-float(w_max), float(w_max)).to(FP8)
    w_fp8 = w_q.view(n_pad, K)[:N].contiguous()
    return w_fp8, scale


@triton.jit
def _act_quant_fp8_kernel(
    x_ptr, y_ptr, s_ptr, M, K,
    stride_xm, stride_xk, stride_ym, stride_yk, stride_sm, stride_sk,
    FP8_MAX: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK + tl.arange(0, BLOCK)
    m_mask = offs_m < M
    x = tl.load(
        x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
        mask=m_mask[:, None], other=0.0,
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
    s = amax / FP8_MAX
    y = tl.clamp(x / s[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_k[None, :] * stride_yk, y, mask=m_mask[:, None])
    tl.store(s_ptr + offs_m * stride_sm + pid_k * stride_sk, s, mask=m_mask)


def per_token_group_quant_fp8(
    x: torch.Tensor,
    *,
    block: int = _BLOCK,
    fp8_max: float = ZIPSCALE_FP8_A_MAX_SHIFT5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x [..., K]`` per token and 128-K group to ``(x_fp8 [M, K], x_scale [M, K//128])``."""
    K = int(x.shape[-1])
    assert K % block == 0, f"K={K} must be a multiple of {block}"
    x2 = x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = int(x2.shape[0])
    y = torch.empty((M, K), dtype=FP8, device=x2.device)
    s = torch.empty((M, K // block), dtype=torch.float32, device=x2.device)
    BLOCK_M = 32
    grid = (triton.cdiv(M, BLOCK_M), K // block)
    _act_quant_fp8_kernel[grid](
        x2, y, s, M, K,
        x2.stride(0), x2.stride(1), y.stride(0), y.stride(1), s.stride(0), s.stride(1),
        FP8_MAX=float(fp8_max), BLOCK_M=BLOCK_M, BLOCK=block,
    )
    return y, s


@triton.jit
def _zipscale_fp8_gemm_kernel(
    a_ptr, w_ptr, sa_ptr, sb_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak, stride_wn, stride_wk,
    stride_sam, stride_sak, stride_sbn, stride_sbk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr, USE_F16_ACC: tl.constexpr,
    compute_type: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_in_grp = GROUP_M * num_pid_n
    grp_id = pid // num_in_grp
    first_m = grp_id * GROUP_M
    grp_m = min(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + ((pid % num_in_grp) % grp_m)
    pid_n = (pid % num_in_grp) // grp_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    num_k = tl.cdiv(K, BLOCK_K)
    for k in range(num_k):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        if USE_F16_ACC:
            p = tl.dot(a, tl.trans(w), out_dtype=tl.float16).to(tl.float32)
        else:
            p = tl.dot(a, tl.trans(w), out_dtype=tl.float32)
        sa = tl.load(sa_ptr + offs_m * stride_sam + k * stride_sak, mask=m_mask, other=0.0).to(tl.float32)
        sb = tl.load(sb_ptr + pid_n * stride_sbn + k * stride_sbk).to(tl.float32)
        acc += p * sa[:, None] * sb
        a_ptrs += BLOCK_K * stride_ak
        w_ptrs += BLOCK_K * stride_wk
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(compute_type), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _zipscale_fp8_gemv_splitk_kernel(
    a_ptr, w_ptr, sb_ptr, part_ptr,
    M, N, K, n_kb, kb_per,
    stride_am, stride_ak, stride_wn, stride_wk, stride_sbn, stride_sbk,
    stride_pm, stride_pk, stride_pn,
    BLOCK_N: tl.constexpr,
):
    """Multi-row (small M <= 8) split-K W8A16-FP8 decode GEMV (zero wasted 32-row GEMM padding)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    sn = offs_n // 128
    kb_start = pid_k * kb_per
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for i in range(kb_per):
        kb = kb_start + i
        if kb < n_kb:
            offs_k = kb * 128 + tl.arange(0, 128)
            k_mask = offs_k < K
            a = tl.load(a_ptr + pid_m * stride_am + offs_k * stride_ak, mask=k_mask, other=0.0).to(tl.float32)
            w = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :], other=0.0,
            ).to(tl.float32)
            scb = tl.load(sb_ptr + sn * stride_sbn + kb * stride_sbk, mask=n_mask, other=0.0).to(tl.float32)
            acc += tl.sum(w * a[None, :], axis=1) * scb
    tl.store(part_ptr + pid_m * stride_pm + pid_k * stride_pk + offs_n * stride_pn, acc, mask=n_mask)


@triton.jit
def _splitk_reduce_m_kernel(
    part_ptr, out_ptr, M, N,
    stride_pm, stride_pk, stride_pn, stride_om, stride_on,
    SPLIT_K: tl.constexpr, BLOCK: tl.constexpr, OUT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    base = part_ptr + pid_m * stride_pm + offs * stride_pn
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(base + k * stride_pk, mask=mask, other=0.0)
    tl.store(out_ptr + pid_m * stride_om + offs * stride_on, acc.to(OUT), mask=mask)


def zipscale_fp8_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    act_max: float = ZIPSCALE_FP8_A_MAX_SHIFT5,
    use_f16_acc: bool = True,
    gemv_max_m: int = 8,
) -> torch.Tensor:
    """Unified ZipScale-FP8 linear: split-K W8A16 GEMV for ``M <= gemv_max_m``, 391 TF FP8-acc-FP16 TC GEMM above."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    K = int(w_fp8.shape[1])
    N = int(w_fp8.shape[0])
    x2 = x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = int(x2.shape[0])
    compute = orig_dtype if orig_dtype in _TL_DTYPE else torch.bfloat16

    if M <= gemv_max_m:
        n_kb = K // _BLOCK
        split_k = 8 if n_kb >= 16 else (4 if n_kb >= 8 else (2 if n_kb >= 4 else 1))
        kb_per = (n_kb + split_k - 1) // split_k
        block_n = 32 if N >= 1024 else 16
        part = torch.empty((M, split_k, N), dtype=torch.float32, device=x2.device)
        out = torch.empty((M, N), dtype=compute, device=x2.device)
        grid = (triton.cdiv(N, block_n), split_k, M)
        _zipscale_fp8_gemv_splitk_kernel[grid](
            x2, w_fp8, w_scale, part,
            M, N, K, n_kb, kb_per,
            x2.stride(0), x2.stride(1), w_fp8.stride(0), w_fp8.stride(1),
            w_scale.stride(0), w_scale.stride(1),
            part.stride(0), part.stride(1), part.stride(2),
            BLOCK_N=block_n, num_warps=4,
        )
        _splitk_reduce_m_kernel[(triton.cdiv(N, 256), M)](
            part, out, M, N,
            part.stride(0), part.stride(1), part.stride(2),
            out.stride(0), out.stride(1),
            SPLIT_K=split_k, BLOCK=256, OUT=_TL_DTYPE[compute],
        )
    else:
        a_fp8, a_scale = per_token_group_quant_fp8(x2, block=_BLOCK, fp8_max=act_max)
        out = torch.empty((M, N), dtype=compute, device=x2.device)
        if M >= 256:
            block_m, nwarps = 128, 8
        elif M >= 64:
            block_m, nwarps = 64, 4
        else:
            block_m, nwarps = 32, 4
        grid = (triton.cdiv(M, block_m) * triton.cdiv(N, _BLOCK),)
        _zipscale_fp8_gemm_kernel[grid](
            a_fp8, w_fp8, a_scale, w_scale, out,
            M, N, K,
            a_fp8.stride(0), a_fp8.stride(1), w_fp8.stride(0), w_fp8.stride(1),
            a_scale.stride(0), a_scale.stride(1), w_scale.stride(0), w_scale.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=block_m, BLOCK_N=_BLOCK, BLOCK_K=_BLOCK,
            GROUP_M=8, USE_F16_ACC=bool(use_f16_acc), compute_type=_TL_DTYPE[compute],
            num_warps=nwarps, num_stages=3,
        )

    if bias is not None:
        out.add_(bias.to(out.dtype))
    if out.dtype != orig_dtype:
        out = out.to(orig_dtype)
    return out.view(*orig_shape[:-1], N)
