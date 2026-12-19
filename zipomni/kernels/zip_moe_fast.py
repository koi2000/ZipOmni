"""Zero-Sync Batched Active-Expert W8A16 MoE Decode Kernels in Triton.

Eliminates the 432 CPU<->GPU synchronization stalls per token caused by
``torch.unique(...).tolist()`` + ``torch.where(...)`` in ``ZipMoEExperts._forward_decode_ziptc``
on 48-layer ``Qwen3-Omni-30B-A3B-Instruct`` (128E, top_k=8, H=2048, I=768).

Operates directly on the existing ``(gu_qw [E, 2I, H] int8, gu_sw [E, H//bk, 2I] bf16)`` and
``(dn_qw [E, H, I] int8, dn_sw [E, I//bk, H] bf16)`` ZipTC buffers in **2 Triton kernel launches
per MoE layer** (gate_up + fused SwiGLU, then down + weighted reduction across top_k) with ZERO
CPU-GPU sync and ZERO Python loops over experts!
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _moe_w8a16_gate_up_swiglu_kernel(
    x_ptr,          # [T, H] bf16
    topk_idx_ptr,   # [T, K_TOP] int64/int32
    gu_qw_ptr,      # [E, 2*I, H] int8
    gu_sw_ptr,      # [E, H//BK, 2*I] bf16
    act_ptr,        # [T, K_TOP, I] bf16
    T, H, I, K_TOP,
    stride_xt, stride_xh,
    stride_it, stride_ik,
    stride_qwe, stride_qwn, stride_qwk,
    stride_swe, stride_swkb, stride_swn,
    stride_at, stride_ak, stride_ai,
    BK: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Fused W8A16 gate_up GEMV + SiLU(gate) * up across all (t, k_slot) pairs in one launch."""
    pid_i = tl.program_id(0)
    pid_tk = tl.program_id(1)
    t_idx = pid_tk // K_TOP
    k_slot = pid_tk % K_TOP

    e_id = tl.load(topk_idx_ptr + t_idx * stride_it + k_slot * stride_ik).to(tl.int64)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    i_mask = offs_i < I

    gate_acc = tl.zeros((BLOCK_I,), dtype=tl.float32)
    up_acc = tl.zeros((BLOCK_I,), dtype=tl.float32)

    qw_base_e = gu_qw_ptr + e_id * stride_qwe
    sw_base_e = gu_sw_ptr + e_id * stride_swe
    x_base = x_ptr + t_idx * stride_xt

    n_kb = H // BK
    for kb in range(n_kb):
        offs_k = kb * BK + tl.arange(0, BK)
        xv = tl.load(x_base + offs_k * stride_xh).to(tl.float32)

        # Gate rows: [0 .. I-1]
        sg = tl.load(sw_base_e + kb * stride_swkb + offs_i * stride_swn, mask=i_mask, other=0.0).to(tl.float32)
        qg = tl.load(
            qw_base_e + offs_i[:, None] * stride_qwn + offs_k[None, :] * stride_qwk,
            mask=i_mask[:, None], other=0,
        ).to(tl.float32)
        gate_acc += tl.sum(qg * xv[None, :], axis=1) * sg

        # Up rows: [I .. 2*I-1]
        offs_u = offs_i + I
        su = tl.load(sw_base_e + kb * stride_swkb + offs_u * stride_swn, mask=i_mask, other=0.0).to(tl.float32)
        qu = tl.load(
            qw_base_e + offs_u[:, None] * stride_qwn + offs_k[None, :] * stride_qwk,
            mask=i_mask[:, None], other=0,
        ).to(tl.float32)
        up_acc += tl.sum(qu * xv[None, :], axis=1) * su

    silu_gate = gate_acc * tl.sigmoid(gate_acc)
    act = (silu_gate * up_acc).to(tl.bfloat16)
    tl.store(act_ptr + t_idx * stride_at + k_slot * stride_ak + offs_i * stride_ai, act, mask=i_mask)


@triton.jit
def _moe_w8a16_down_reduce_kernel(
    act_ptr,        # [T, K_TOP, I] bf16
    topk_idx_ptr,   # [T, K_TOP] int64/int32
    topk_w_ptr,     # [T, K_TOP] fp32/bf16
    dn_qw_ptr,      # [E, H, I] int8
    dn_sw_ptr,      # [E, I//BK, H] bf16
    out_ptr,        # [T, H] bf16
    T, H, I,
    stride_at, stride_ak, stride_ai,
    stride_it, stride_ik,
    stride_wt, stride_wk,
    stride_qwe, stride_qwn, stride_qwk,
    stride_swe, stride_swkb, stride_swn,
    stride_ot, stride_oh,
    K_TOP: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused W8A16 down_proj GEMV + weighted sum across all K_TOP active experts per token."""
    pid_h = tl.program_id(0)
    t_idx = tl.program_id(1)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H
    final_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    n_kb = I // BK
    for k_slot in range(K_TOP):
        e_id = tl.load(topk_idx_ptr + t_idx * stride_it + k_slot * stride_ik).to(tl.int64)
        rw = tl.load(topk_w_ptr + t_idx * stride_wt + k_slot * stride_wk).to(tl.float32)

        qw_base_e = dn_qw_ptr + e_id * stride_qwe
        sw_base_e = dn_sw_ptr + e_id * stride_swe
        a_base = act_ptr + t_idx * stride_at + k_slot * stride_ak

        e_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for kb in range(n_kb):
            offs_k = kb * BK + tl.arange(0, BK)
            av = tl.load(a_base + offs_k * stride_ai).to(tl.float32)
            sd = tl.load(sw_base_e + kb * stride_swkb + offs_h * stride_swn, mask=h_mask, other=0.0).to(tl.float32)
            qd = tl.load(
                qw_base_e + offs_h[:, None] * stride_qwn + offs_k[None, :] * stride_qwk,
                mask=h_mask[:, None], other=0,
            ).to(tl.float32)
            e_acc += tl.sum(qd * av[None, :], axis=1) * sd
        final_acc += e_acc * rw

    tl.store(out_ptr + t_idx * stride_ot + offs_h * stride_oh, final_acc.to(tl.bfloat16), mask=h_mask)


def moe_w8a16_decode_fast(
    hidden_states: torch.Tensor,   # [T, H] bf16
    top_k_index: torch.Tensor,     # [T, K_TOP]
    top_k_weights: torch.Tensor,   # [T, K_TOP]
    gu_qw: torch.Tensor,           # [E, 2I, H] int8
    gu_sw: torch.Tensor,           # [E, H//bk, 2I] bf16
    dn_qw: torch.Tensor,           # [E, H, I] int8
    dn_sw: torch.Tensor,           # [E, I//bk, H] bf16
    bk: int = 128,
) -> torch.Tensor:
    """Zero-sync batched active-expert W8A16 MoE decode (2 Triton launches, 0 CPU sync)."""
    T, H = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    K_TOP = int(top_k_index.shape[1])
    I = int(dn_qw.shape[2])
    dev = hidden_states.device
    x = hidden_states.to(torch.bfloat16).contiguous()
    idx = top_k_index.contiguous()
    wts = top_k_weights.contiguous()

    act = torch.empty((T, K_TOP, I), dtype=torch.bfloat16, device=dev)
    out = torch.empty((T, H), dtype=torch.bfloat16, device=dev)

    block_i = 32 if I >= 512 else 16
    grid1 = (triton.cdiv(I, block_i), T * K_TOP)
    _moe_w8a16_gate_up_swiglu_kernel[grid1](
        x, idx, gu_qw, gu_sw, act,
        T, H, I, K_TOP,
        x.stride(0), x.stride(1),
        idx.stride(0), idx.stride(1),
        gu_qw.stride(0), gu_qw.stride(1), gu_qw.stride(2),
        gu_sw.stride(0), gu_sw.stride(1), gu_sw.stride(2),
        act.stride(0), act.stride(1), act.stride(2),
        BK=int(bk), BLOCK_I=block_i, num_warps=4,
    )

    block_h = 32 if H >= 1024 else 16
    grid2 = (triton.cdiv(H, block_h), T)
    _moe_w8a16_down_reduce_kernel[grid2](
        act, idx, wts, dn_qw, dn_sw, out,
        T, H, I,
        act.stride(0), act.stride(1), act.stride(2),
        idx.stride(0), idx.stride(1),
        wts.stride(0), wts.stride(1),
        dn_qw.stride(0), dn_qw.stride(1), dn_qw.stride(2),
        dn_sw.stride(0), dn_sw.stride(1), dn_sw.stride(2),
        out.stride(0), out.stride(1),
        K_TOP=K_TOP, BK=int(bk), BLOCK_H=block_h, num_warps=4,
    )
    return out
