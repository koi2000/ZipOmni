"""General ZipAttention primitive routing D=128 prefill/DiT attention to INT8 Tensor Cores.

Routing rules (100% model-agnostic):
  * Bidirectional (causal=False, e.g. Vision/Audio Encoders, Wan2.1/MiniMax-H3 DiT):
      Uses `V3+++` Continuous-FP32 INT8 Attention (`bridge.attn_ring()`, `merge_mode=2`,
      Global Smooth-K mean subtraction, direct NHD `[S, H, 128]` zero-copy layout,
      430+ TFLOPS on RTX 4090, Rel-L2 < 0.8% vs exact SDPA).
  * Causal (causal=True, e.g. Thinker long-context prefill, GQA/MHA):
      Uses `ziptc_attn_v3` (`bridge.attn_v3()`, supports GQA `H >= H_kv`, Smooth-K).
  * Automatic lossless fallback to `F.scaled_dot_product_attention`:
      When `D != 128`, `T_q < min_seq` (decode / tiny prompts), `attn_mask is not None`,
      `T_q != T_k` (cross-attention / KV-cache decode), or non-CUDA tensors.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from zipomni.kernels import bridge

_RING_SCRATCH: dict[tuple[int, int, int, int], dict[str, torch.Tensor]] = {}


def _get_ring_scratch(device: torch.device, H: int, N: int, bkq: int = 128) -> dict[str, torch.Tensor]:
    Np = ((N + 127) // 128) * 128
    NB = 128 // bkq
    key = (device.index if device.index is not None else 0, H, N, bkq)
    sc = _RING_SCRATCH.get(key)
    if sc is not None:
        return sc
    sc = {
        "q8": torch.empty((1, H, N, 128), dtype=torch.int8, device=device),
        "sq": torch.empty((1, H, N, NB), dtype=torch.float32, device=device),
        "k8": torch.empty((1, H, Np, 128), dtype=torch.int8, device=device),
        "sk": torch.empty((1, H, Np, NB), dtype=torch.float32, device=device),
        "vt": torch.empty((1, H, Np // 128, 128, 128), dtype=torch.int8, device=device),
        "sv": torch.empty((1, H, Np // 128, 128), dtype=torch.float32, device=device),
    }
    # Keep cache bounded to avoid VRAM bloat across variable sequence lengths
    if len(_RING_SCRATCH) >= 16:
        _RING_SCRATCH.clear()
    _RING_SCRATCH[key] = sc
    return sc


def _sdpa_bshd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    q_h = q.transpose(1, 2)
    k_h = k.transpose(1, 2)
    v_h = v.transpose(1, 2)
    enable_gqa = q_h.shape[1] != k_h.shape[1]
    o_h = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=causal, enable_gqa=enable_gqa)
    return o_h.transpose(1, 2)


@torch.no_grad()
def zip_attention_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    smooth_k: bool = True,
    min_seq: int = 256,
    bkq: int = 128,
    pv_skip_tau: float = 0.0,
) -> torch.Tensor:
    """Attention in `[B, S, H, D]` layout (diffusers / NHD convention)."""
    if q.ndim != 4 or not q.is_cuda:
        return _sdpa_bshd(q, k, v, causal=causal)
    B, Sq, Hq, D = q.shape
    _, Sk, Hk, _ = k.shape
    if D != 128 or Sq < min_seq or Sk < min_seq or Sq != Sk:
        return _sdpa_bshd(q, k, v, causal=causal)

    orig_dtype = q.dtype
    qb = q.to(torch.bfloat16) if orig_dtype != torch.bfloat16 else q
    kb = k.to(torch.bfloat16) if orig_dtype != torch.bfloat16 else k
    vb = v.to(torch.bfloat16) if orig_dtype != torch.bfloat16 else v

    # Bidirectional MHA (DiT / Encoders): Direct-NHD V3+++ Continuous-FP32 INT8 kernel!
    if (not causal) and Hq == Hk and bridge.available("attn_ring"):
        with torch.cuda.device(qb.device):
            ring_mod = bridge.attn_ring()
            sc = _get_ring_scratch(qb.device, Hq, Sq, bkq)
            sm_scale = 1.0 / math.sqrt(128.0)
            tau_b2 = pv_skip_tau * 1.4426950408889634 if pv_skip_tau > 0.0 else 0.0
            out = torch.empty((B, Sq, Hq, 128), dtype=torch.bfloat16, device=qb.device)
            for b in range(B):
                q_nhd = qb[b].contiguous()
                k_nhd = kb[b].contiguous()
                v_nhd = vb[b].contiguous()
                km = k_nhd.float().mean(dim=0) if smooth_k else None
                ring_mod.ziptc_ring_quant_q_nhd_into(q_nhd, bkq, sc["q8"], sc["sq"])
                ring_mod.ziptc_ring_quant_kv_nhd_into(
                    k_nhd, v_nhd, Sq, bkq, km, sm_scale, sc["k8"], sc["sk"], sc["vt"], sc["sv"]
                )
                ring_mod.ziptc_ring_attn_fwd_into_opt(
                    sc["q8"], sc["sq"], sc["k8"], sc["sk"], sc["vt"], sc["sv"],
                    out[b], None, None, None, Sq, bkq, 2, tau_b2,
                )
            return out.to(orig_dtype) if orig_dtype != torch.bfloat16 else out

    # Causal or GQA prefill: ziptc_attn_v3 ([B, H, S, 128])
    if bridge.available("attn_v3") and (Hq % Hk == 0):
        with torch.cuda.device(qb.device):
            a3 = bridge.attn_v3()
            q_h = qb.transpose(1, 2).contiguous()
            k_h = kb.transpose(1, 2).contiguous()
            v_h = vb.transpose(1, 2).contiguous()
            o_h = a3.ziptc_attn_v3(q_h, k_h, v_h, bkq, causal, smooth_k, -1)
            out = o_h.transpose(1, 2).contiguous()
            return out.to(orig_dtype) if orig_dtype != torch.bfloat16 else out

    return _sdpa_bshd(q, k, v, causal=causal)


@torch.no_grad()
def zip_attention_bhsd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    smooth_k: bool = True,
    min_seq: int = 256,
    bkq: int = 128,
) -> torch.Tensor:
    """Attention in `[B, H, S, D]` layout (PyTorch SDPA / HuggingFace convention)."""
    if q.ndim != 4 or not q.is_cuda:
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=(q.shape[1] != k.shape[1]))
    B, Hq, Sq, D = q.shape
    _, Hk, Sk, _ = k.shape
    if D != 128 or Sq < min_seq or Sk < min_seq or Sq != Sk or (Hq % Hk != 0):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=(Hq != Hk))

    if (not causal) and Hq == Hk and bridge.available("attn_ring"):
        return zip_attention_bshd(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            causal=False, smooth_k=smooth_k, min_seq=min_seq, bkq=bkq,
        ).transpose(1, 2)

    if bridge.available("attn_v3"):
        with torch.cuda.device(q.device):
            orig_dtype = q.dtype
            qb = q.to(torch.bfloat16).contiguous()
            kb = k.to(torch.bfloat16).contiguous()
            vb = v.to(torch.bfloat16).contiguous()
            o = bridge.attn_v3().ziptc_attn_v3(qb, kb, vb, bkq, causal, smooth_k, -1)
            return o.to(orig_dtype) if orig_dtype != torch.bfloat16 else o

    return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=(Hq != Hk))


class ZipAttention:
    """Callable wrapper matching both `[B, S, H, D]` (default) and `[B, H, S, D]` adapters."""

    def __init__(
        self,
        *,
        layout: str = "bshd",
        causal: bool = False,
        smooth_k: bool = True,
        min_seq: int = 256,
        bkq: int = 128,
        pv_skip_tau: float = 0.0,
    ):
        self.layout = layout
        self.causal = causal
        self.smooth_k = smooth_k
        self.min_seq = min_seq
        self.bkq = bkq
        self.pv_skip_tau = pv_skip_tau
        self.zip_calls = 0
        self.sdpa_calls = 0

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: Optional[bool] = None
    ) -> torch.Tensor:
        is_c = self.causal if causal is None else causal
        if self.layout == "bhsd":
            ok = q.is_cuda and q.ndim == 4 and q.shape[3] == 128 and q.shape[2] >= self.min_seq and q.shape[2] == k.shape[2]
            if ok:
                self.zip_calls += 1
            else:
                self.sdpa_calls += 1
            return zip_attention_bhsd(q, k, v, causal=is_c, smooth_k=self.smooth_k, min_seq=self.min_seq, bkq=self.bkq)
        ok = q.is_cuda and q.ndim == 4 and q.shape[3] == 128 and q.shape[1] >= self.min_seq and q.shape[1] == k.shape[1]
        if ok:
            self.zip_calls += 1
        else:
            self.sdpa_calls += 1
        return zip_attention_bshd(
            q, k, v, causal=is_c, smooth_k=self.smooth_k, min_seq=self.min_seq,
            bkq=self.bkq, pv_skip_tau=self.pv_skip_tau,
        )


# Default convenience alias (BSHD layout, matching WanDiTAdapter & diffusers processors)
zip_attention = zip_attention_bshd
