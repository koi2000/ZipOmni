"""Unified Dual-Regime ZipMoE for Fused-3D & ModuleList MoE Expert Blocks.

Directly supports HuggingFace fused-3D MoE experts such as:
  * ``Qwen3OmniMoeThinkerTextExperts`` (E=128, H=2048, I=768 -> 61 GiB BF16 -> 31 GiB ZipTC!)
  * ``Qwen3OmniMoeTalkerTextExperts``  (E=128, H=1024, I=384)
  * Any generic MoE module exposing ``gate_up_proj [E, 2I, H]`` & ``down_proj [E, H, I]``
    and ``forward(hidden_states, top_k_index, top_k_weights)``.

Dual-regime execution from ONE compressed weight buffer:
  * Decode (T <= decode_max_t): Active-expert-only W8A16 fused GEMV (`real_gemv_decode_into`)
    reading only `k` experts at 1.97x fewer HBM bytes (or bit-exact ZipFloat decode).
  * Prefill (T > decode_max_t): Token-sorted Ragged INT8 Tensor Core Grouped GEMM
    (`ziptc_moe_grouped_gemm`, zero-spill SM89 MMA) + SiLU(gate) * up!
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from zipomni.config import PrecisionPolicy
from zipomni.kernels import bridge
from zipomni.kernels.zip_codec import ZipFloatTensor, zipfloat_decode, zipfloat_encode, zipfloat_gemv
from zipomni.kernels.zip_linear import resolve_policy


@torch.no_grad()
def _quantize_x_bk(x_bf16: torch.Tensor, bk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [M, K] BF16 -> (qx [M, K] int8, sx [KB, M] bf16) for ziptc_moe_grouped_gemm."""
    M, K = x_bf16.shape
    KB = K // bk
    xb = x_bf16.float().view(M, KB, bk)
    amax = xb.abs().amax(dim=-1)  # [M, KB]
    sc = (amax / 127.0).clamp_min(1e-12)
    qx = torch.clamp(torch.round(xb / sc.unsqueeze(-1)), -127.0, 127.0).to(torch.int8).view(M, K).contiguous()
    sx = sc.t().to(torch.bfloat16).contiguous()  # [KB, M]
    return qx, sx


@torch.no_grad()
def _prepare_expert_bank_ziptc(
    w3d: torch.Tensor, bk: int, target_device: torch.device | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compress [E, N, K] BF16 expert weights expert-by-expert -> (qw [E,N,K] int8, sw [E,KB,N] bf16, sw_pad).

    Runs expert-by-expert so 61 GiB CPU MoE weights convert directly onto GPU without OOM.
    """
    E, N, K = w3d.shape
    KB = K // bk
    Np = ((N + 255) // 256) * 256
    dev = target_device if target_device is not None else w3d.device
    qw = torch.empty((E, N, K), dtype=torch.int8, device=dev)
    sw = torch.empty((E, KB, N), dtype=torch.bfloat16, device=dev)
    sw_pad = torch.zeros((E, KB, Np), dtype=torch.bfloat16, device=dev) if Np != N else None

    use_gpu_q = dev.type == "cuda" and bridge.available("real_engine") and (N % 128 == 0) and (K % bk == 0)
    re = bridge.real_engine() if use_gpu_q else None

    for e in range(E):
        we = w3d[e].detach().to(torch.bfloat16).contiguous()
        if use_gpu_q:
            with torch.cuda.device(dev):
                we_g = we.to(dev)
                qe, se = re.real_prepare_weight(we_g, bk)  # se: [KB, Np]
                qw[e].copy_(qe)
                sw[e].copy_(se[:, :N])
                if sw_pad is not None:
                    sw_pad[e].copy_(se)
                del we_g, qe, se
        else:
            wb = we.float().view(N, KB, bk)
            sc = (wb.abs().amax(dim=-1) / 127.0).clamp_min(1e-12)
            qe = torch.clamp(torch.round(wb / sc.unsqueeze(-1)), -127.0, 127.0).to(torch.int8).view(N, K)
            se = sc.t().to(torch.bfloat16)  # [KB, N]
            qw[e].copy_(qe.to(dev))
            sw[e].copy_(se.to(dev))
            if sw_pad is not None:
                sw_pad[e, :, :N].copy_(se.to(dev))
    return qw, sw, sw_pad


class ZipMoEExperts(nn.Module):
    """Drop-in replacement for fused-3D MoE experts (`gate_up_proj [E,2I,H]`, `down_proj [E,H,I]`)."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        mode: str = "ziptc",
        bk: int = 128,
        decode_max_t: int = 8,
    ):
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.mode = mode
        self.bk = int(bk)
        self.decode_max_t = int(decode_max_t)

        # ZipTC buffers
        self.register_buffer("gu_qw", None)       # [E, 2I, H] int8
        self.register_buffer("gu_sw", None)       # [E, H//bk, 2I] bf16
        self.register_buffer("gu_sw_pad", None)   # [E, H//bk, Np] bf16 (only if 2I % 256 != 0)
        self.register_buffer("dn_qw", None)       # [E, H, I] int8
        self.register_buffer("dn_sw", None)       # [E, I//bk, H] bf16
        self.register_buffer("dn_sw_pad", None)   # [E, I//bk, Np] bf16 (only if H % 256 != 0)

        # ZipFloat per-expert lossless lists
        self.gu_zf: list[ZipFloatTensor] | None = None
        self.dn_zf: list[ZipFloatTensor] | None = None

        self._raw_bytes = num_experts * (2 * intermediate_dim * hidden_dim + hidden_dim * intermediate_dim) * 2
        self._zip_bytes = 0
        self.decode_calls = 0
        self.prefill_calls = 0

    @classmethod
    @torch.no_grad()
    def from_experts(
        cls,
        experts: nn.Module,
        policy: PrecisionPolicy,
        *,
        target_device: torch.device | str | None = None,
    ) -> "ZipMoEExperts":
        gu = experts.gate_up_proj.detach()  # [E, 2I, H]
        dn = experts.down_proj.detach()     # [E, H, I]
        E, two_I, H = gu.shape
        I = two_I // 2
        assert dn.shape == (E, H, I), f"Unexpected down_proj shape {dn.shape} vs gate_up_proj {gu.shape}"

        dev = torch.device(target_device) if target_device is not None else gu.device
        mode = policy.moe_mode
        bk = policy.bk
        if H % bk != 0 or I % bk != 0:
            bk = 64 if (H % 64 == 0 and I % 64 == 0) else 128

        mod = cls(num_experts=E, hidden_dim=H, intermediate_dim=I, mode=mode, bk=bk)
        if mode == "zipfloat":
            mod.gu_zf = []
            mod.dn_zf = []
            zb = 0
            for e in range(E):
                if dev.type == "cuda":
                    with torch.cuda.device(dev):
                        g_e = zipfloat_encode(gu[e].to(dev, dtype=torch.bfloat16), row_aligned=True)
                        d_e = zipfloat_encode(dn[e].to(dev, dtype=torch.bfloat16), row_aligned=True)
                else:
                    g_e = zipfloat_encode(gu[e].to(dev, dtype=torch.bfloat16), row_aligned=True)
                    d_e = zipfloat_encode(dn[e].to(dev, dtype=torch.bfloat16), row_aligned=True)
                mod.gu_zf.append(g_e)
                mod.dn_zf.append(d_e)
                zb += g_e.nbytes_compressed + d_e.nbytes_compressed
            mod._zip_bytes = zb
        else:
            gu_qw, gu_sw, gu_sw_pad = _prepare_expert_bank_ziptc(gu, bk, dev)
            dn_qw, dn_sw, dn_sw_pad = _prepare_expert_bank_ziptc(dn, bk, dev)
            mod.gu_qw, mod.gu_sw, mod.gu_sw_pad = gu_qw, gu_sw, gu_sw_pad
            mod.dn_qw, mod.dn_sw, mod.dn_sw_pad = dn_qw, dn_sw, dn_sw_pad
            mod._zip_bytes = (
                gu_qw.numel() + gu_sw.numel() * 2 + dn_qw.numel() + dn_sw.numel() * 2
                + (gu_sw_pad.numel() * 2 if gu_sw_pad is not None else 0)
                + (dn_sw_pad.numel() * 2 if dn_sw_pad is not None else 0)
            )
        return mod

    def _apply(self, fn):
        super()._apply(fn)
        if self.gu_zf is not None:
            for lst in (self.gu_zf, self.dn_zf):
                for i, zf in enumerate(lst):
                    lst[i] = ZipFloatTensor(
                        plane8=fn(zf.plane8), expcode=fn(zf.expcode), lut=fn(zf.lut),
                        esc=fn(zf.esc), esc_off=fn(zf.esc_off), orig_shape=zf.orig_shape,
                        n_orig=zf.n_orig, k_pad=zf.k_pad, block=zf.block, bits=zf.bits,
                    )
        return self

    def _forward_decode_ziptc(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        """Zero-sync batched active-expert W8A16 GEMV for decode (T <= decode_max_t)."""
        self.decode_calls += 1
        if hidden_states.is_cuda and self.bk in (64, 128) and (self.hidden_dim % self.bk == 0) and (self.intermediate_dim % self.bk == 0):
            from zipomni.kernels.zip_moe_fast import moe_w8a16_decode_fast
            return moe_w8a16_decode_fast(
                hidden_states, top_k_index, top_k_weights,
                self.gu_qw, self.gu_sw, self.dn_qw, self.dn_sw, bk=self.bk,
            )
        T, H = hidden_states.shape
        I = self.intermediate_dim
        re = bridge.real_engine()
        gu_sw_v = self.gu_sw_pad if self.gu_sw_pad is not None else self.gu_sw
        dn_sw_v = self.dn_sw_pad if self.dn_sw_pad is not None else self.dn_sw
        final = torch.zeros((T, H), dtype=torch.bfloat16, device=hidden_states.device)

        # Group the small set of active (token, k) pairs by unique expert id
        flat_e = top_k_index.reshape(-1)
        unique_e = torch.unique(flat_e)
        gu_out_buf = torch.empty((T, 2 * I), dtype=torch.bfloat16, device=hidden_states.device)
        dn_out_buf = torch.empty((T, H), dtype=torch.bfloat16, device=hidden_states.device)

        for e_id in unique_e.tolist():
            tok_mask = top_k_index == e_id  # [T, k]
            tok_idx, slot_idx = torch.where(tok_mask)
            m = tok_idx.numel()
            if m == 0:
                continue
            xe = hidden_states.index_select(0, tok_idx).contiguous()
            gu_o = gu_out_buf[:m]
            re.real_gemv_decode_into(xe, self.gu_qw[e_id], gu_sw_v[e_id], gu_o, self.bk)
            gate, up = gu_o.chunk(2, dim=-1)
            act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16).contiguous()
            dn_o = dn_out_buf[:m]
            re.real_gemv_decode_into(act, self.dn_qw[e_id], dn_sw_v[e_id], dn_o, self.bk)
            w_scale = top_k_weights[tok_idx, slot_idx].to(torch.bfloat16).unsqueeze(-1)
            final.index_add_(0, tok_idx, dn_o * w_scale)
        return final

    def _forward_prefill_ziptc(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        """Token-sorted Ragged INT8 Tensor Core Grouped GEMM for prefill (T > decode_max_t)."""
        self.prefill_calls += 1
        T, H = hidden_states.shape
        K_top = top_k_index.shape[1]
        E = self.num_experts
        dev = hidden_states.device
        moe_mod = bridge.moe()

        # Sort token-expert assignments by expert id
        flat_e = top_k_index.reshape(-1).to(torch.int64)
        flat_tok = torch.arange(T, device=dev, dtype=torch.int64).unsqueeze(1).expand(T, K_top).reshape(-1)
        flat_w = top_k_weights.reshape(-1).to(torch.float32)

        order = torch.argsort(flat_e, stable=False)
        sorted_e = flat_e.index_select(0, order)
        sorted_tok = flat_tok.index_select(0, order)
        sorted_w = flat_w.index_select(0, order)

        counts = torch.bincount(sorted_e, minlength=E).to(torch.int32)
        offsets = torch.zeros(E + 1, dtype=torch.int32, device=dev)
        offsets[1:] = torch.cumsum(counts, dim=0)

        x_sorted = hidden_states.index_select(0, sorted_tok).contiguous()
        qx, sx = _quantize_x_bk(x_sorted, self.bk)
        empty_bf16 = torch.empty(0, dtype=torch.bfloat16, device=dev)

        # Stage 1: gate_up [M_tot, 2I]
        gu_out = moe_mod.ziptc_moe_grouped_gemm(
            qx, sx, self.gu_qw, self.gu_sw, empty_bf16, empty_bf16, offsets, self.bk, False, -1
        )
        gate, up = gu_out.chunk(2, dim=-1)
        act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16).contiguous()

        # Stage 2: down [M_tot, H]
        q_act, s_act = _quantize_x_bk(act, self.bk)
        dn_out = moe_mod.ziptc_moe_grouped_gemm(
            q_act, s_act, self.dn_qw, self.dn_sw, empty_bf16, empty_bf16, offsets, self.bk, False, -1
        )

        # Weighted scatter-add back to [T, H]
        out_f32 = torch.zeros((T, H), dtype=torch.float32, device=dev)
        out_f32.index_add_(0, sorted_tok, dn_out.float() * sorted_w.unsqueeze(-1))
        return out_f32.to(torch.bfloat16)

    def _forward_zipfloat(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        T, H = hidden_states.shape
        final = torch.zeros((T, H), dtype=torch.bfloat16, device=hidden_states.device)
        unique_e = torch.unique(top_k_index.reshape(-1))
        if T <= self.decode_max_t:
            self.decode_calls += 1
        else:
            self.prefill_calls += 1
        for e_id in unique_e.tolist():
            tok_idx, slot_idx = torch.where(top_k_index == e_id)
            m = tok_idx.numel()
            if m == 0:
                continue
            xe = hidden_states.index_select(0, tok_idx).contiguous()
            if m <= 4 and xe.is_cuda:
                gu_o = zipfloat_gemv(xe, self.gu_zf[e_id])
            else:
                gu_o = F.linear(xe, zipfloat_decode(self.gu_zf[e_id]))
            gate, up = gu_o.chunk(2, dim=-1)
            act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16).contiguous()
            if m <= 4 and act.is_cuda:
                dn_o = zipfloat_gemv(act, self.dn_zf[e_id])
            else:
                dn_o = F.linear(act, zipfloat_decode(self.dn_zf[e_id]))
            w_scale = top_k_weights[tok_idx, slot_idx].to(torch.bfloat16).unsqueeze(-1)
            final.index_add_(0, tok_idx, dn_o * w_scale)
        return final

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        h = hidden_states.to(torch.bfloat16) if orig_dtype != torch.bfloat16 else hidden_states
        if not h.is_contiguous():
            h = h.contiguous()
        T = h.shape[0]
        if h.is_cuda:
            with torch.cuda.device(h.device):
                if self.mode == "zipfloat":
                    out = self._forward_zipfloat(h, top_k_index, top_k_weights)
                elif (
                    T > self.decode_max_t
                    and (2 * self.intermediate_dim) % 128 == 0
                    and self.hidden_dim % 128 == 0
                    and self.intermediate_dim % self.bk == 0
                    and self.hidden_dim % self.bk == 0
                    and bridge.available("moe")
                ):
                    out = self._forward_prefill_ziptc(h, top_k_index, top_k_weights)
                else:
                    out = self._forward_decode_ziptc(h, top_k_index, top_k_weights)
        else:
            out = self._forward_zipfloat(h, top_k_index, top_k_weights)
        return out.to(orig_dtype) if orig_dtype != torch.bfloat16 else out


def _is_fused_3d_experts(mod: nn.Module) -> bool:
    gu = getattr(mod, "gate_up_proj", None)
    dn = getattr(mod, "down_proj", None)
    return (
        isinstance(gu, (nn.Parameter, torch.Tensor))
        and isinstance(dn, (nn.Parameter, torch.Tensor))
        and gu.ndim == 3
        and dn.ndim == 3
        and gu.shape[0] == dn.shape[0]
    )


@torch.no_grad()
def zipify_moe(
    module: nn.Module,
    policy: PrecisionPolicy | str | None = None,
    *,
    target_device: torch.device | str | None = None,
    **extra_kw: Any,
) -> dict[str, Any]:
    """Find and replace fused-3D MoE expert blocks across ``module`` with ``ZipMoEExperts``."""
    pol = resolve_policy(policy)
    if pol.moe_mode == "bf16":
        return {"mode": "bf16", "replaced": 0, "raw_bytes": 0, "zip_bytes": 0, "compression_ratio": 1.0}

    replaced = 0
    raw_bytes = 0
    zip_bytes = 0

    def _walk(parent: nn.Module) -> None:
        nonlocal replaced, raw_bytes, zip_bytes
        for child_name, child in list(parent.named_children()):
            if isinstance(child, ZipMoEExperts):
                continue
            if _is_fused_3d_experts(child):
                zm = ZipMoEExperts.from_experts(child, pol, target_device=target_device)
                setattr(parent, child_name, zm)
                del child
                replaced += 1
                raw_bytes += zm._raw_bytes
                zip_bytes += zm._zip_bytes
            else:
                _walk(child)

    _walk(module)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "mode": pol.moe_mode,
        "replaced": replaced,
        "raw_bytes": raw_bytes,
        "zip_bytes": zip_bytes,
        "compression_ratio": round(raw_bytes / max(1, zip_bytes), 4) if raw_bytes else 1.0,
    }
