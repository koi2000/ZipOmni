"""Zero-invasive ZipH3 plugin for SGLang 0.5.23 MiniMax-H3 (no site-packages edits).

Unifies three complementary acceleration layers:
  1. ZipTC GEMM (ZIPH3_GEMM=plain|topk64|topk32|bk64_topk64|auto):
     Online zero-calibration block-aligned INT8 quantization (1.016 B/elem = 1.97x smaller!)
     packed via zero-copy `.view(torch.bfloat16)` into native LayerwiseOffloadManager,
     running Zero-Spill MAGIC_I INT8->INT32 TC + Compact Zero-Duplicate Top-K epilogue.
  2. ZipTC Attention (ZIPH3_ATTN=v3_bk64|v3_bk128|sage + ZIPH3_ATTN_ANCHOR=k):
     High-throughput ZipTC Attn V3 (368 TFLOPS, 2.25x vs FA2) with optional Trajectory-Anchored
     exact FA2 on the first k high-noise chaotic steps for ultra-high PSNR/SSIM near-lossless fidelity.
  3. ZipMega L0 Bit-Exact Text Encoder Offload (ZIPH3_ZIPFLOAT_TE=1):
     Reuses prebuilt ZipFloat lossless cache for Qwen3-VL-32B (-22% text encode, bit-exact).
  4. Optional ZipTC Video VAE (ZIPH3_VAE=1) and 2-GPU ZipPipe-Ring2 INT8 KV Ring (ZIPH3_RING_V3=1).
"""
from __future__ import annotations

import gc
import itertools
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
ZIPTC_REPO = os.environ.get("ZIPH3_ZIPTC_REPO", str(_REPO_ROOT.parent / "ziptc-sigmetrics"))
H3_SCRIPTS = os.environ.get("ZIPH3_H3_SCRIPTS", "/home/koi/mastercode/ai-infra/h3/scripts")
SAGE_PKGS = os.environ.get("ZIPH3_SAGE_PKGS", "/data/koi/h3/bench_pkgs")
DEFAULT_ZF_CACHE = os.environ.get("ZIPH3_ZF_CACHE", "/data/koi/h3/profiling/compressed_weights")

for _p in (ZIPTC_REPO, H3_SCRIPTS):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

_INSTALLED = False
_STEP_STATE = {"step_idx": 0, "last_t": None, "layer_idx": 0}
_ATTN_STATS = {"v3_calls": 0, "exact_calls": 0, "ring_v3_calls": 0, "ring_v5_calls": 0}
_GEMM_STATS = {"quantized_layers": 0, "raw_bytes": 0, "zip_bytes": 0}
_TDM_STATE = {"active": False, "pending": [], "orig_prefetch": None, "flushes": 0, "deferred": 0}
_PRECOMP_COLMAX = {"qkv": False, "fc1": False}
_PREQUANT_QKV = {"ws": None}


def _tdm_flush_pending() -> None:
    """Execute all deferred offload weight prefetches right after ZipPipe-SHM DMA finishes."""
    pend = _TDM_STATE["pending"]
    if not pend:
        return
    orig = _TDM_STATE["orig_prefetch"]
    items = list(pend)
    pend.clear()
    _TDM_STATE["flushes"] += 1
    for mgr, idx in items:
        orig(mgr, idx, non_blocking=True)


def _log(msg: str) -> None:
    rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
    print(f"[ziph3 r{rank}] {msg}", flush=True)


def _get_ziptc_device():
    import torch
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


_BK_OP_REG = False


def _ziptc_chunked_linear(x, qw, sw, bias, bk: int, ko: int, m_chunk: int = 8192, precomputed_colmax: bool = False):
    import torch
    from ziptc.runtime import get_re, get_arena

    orig_shape = x.shape
    N, K = qw.shape[0], qw.shape[1]
    x2 = x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.size(0)
    re = get_re()
    out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
    if M <= 4:
        re.real_gemv_decode_into(x2, qw, sw, out, bk)
    else:
        arena = get_arena(x2.device)
        use_ko = ko if (ko > 0 and M >= 64) else 0
        for start in range(0, M, m_chunk):
            end = min(M, start + m_chunk)
            xc = x2[start:end]
            mc = end - start
            oc = out[start:end]
            ws = arena.slice_ws(mc, N, K, bk, use_ko)
            if use_ko > 0:
                use_pre = bool(precomputed_colmax and start == 0 and end == M)
                re.real_gemm_topk_compact_into(xc, qw, sw, ws, oc, bk, use_ko, use_pre, -1, -1)
            else:
                re.real_gemm_into(xc, qw, sw, ws, oc, bk, -1, -1)
    if bias is not None:
        out.add_(bias)
    return out.view(*orig_shape[:-1], N)


_BK_SWIGLU_ACT_BUF: dict[int, "torch.Tensor"] = {}


def _ziptc_bk_fused_swiglu_linear(gate_up, qw, sw, bk: int, ko: int, m_chunk: int = 16384):
    import torch
    from ziptc.runtime import get_re, get_arena

    orig_shape = gate_up.shape
    N, K = qw.shape[0], qw.shape[1]
    gu2 = gate_up.reshape(-1, 2 * K)
    if not gu2.is_contiguous():
        gu2 = gu2.contiguous()
    M = gu2.size(0)
    re = get_re()
    arena = get_arena(gu2.device)
    out = torch.empty((M, N), device=gu2.device, dtype=torch.bfloat16)
    use_ko = ko if (ko > 0 and M >= 64) else 0
    dev_idx = gu2.device.index if gu2.device.index is not None else 0

    for start in range(0, M, m_chunk):
        end = min(M, start + m_chunk)
        mc = end - start
        guc = gu2[start:end]
        oc = out[start:end]
        gate = guc[:, :K]
        up = guc[:, K:]
        ws = arena.slice_ws(mc, N, K, bk, use_ko)
        if use_ko > 0:
            need = mc * K
            ab = _BK_SWIGLU_ACT_BUF.get(dev_idx)
            if ab is None or ab.numel() < need:
                ab = torch.empty((need,), device=gu2.device, dtype=torch.bfloat16)
                _BK_SWIGLU_ACT_BUF[dev_idx] = ab
            act = ab[:need].view(mc, K)
            re.fused_swiglu_colmax_into(gate, up, act, ws[2])
            re.real_gemm_topk_compact_into(act, qw, sw, ws, oc, bk, use_ko, True, -1, -1)
        else:
            re.fused_swiglu_quant_into(gate, up, ws[0], ws[1], bk)
            empty_c = torch.empty((0,), device=gu2.device, dtype=torch.bfloat16)
            re.real_gemm_prequant_into(ws[0], ws[1], qw, sw, empty_c, empty_c, ws[9], oc, bk, -1, -1)
    return out.view(*orig_shape[:-1], N)


def _register_bk_op():
    global _BK_OP_REG
    if _BK_OP_REG:
        return
    _BK_OP_REG = True
    import torch

    @torch.library.custom_op(
        "ziph3::bk_linear",
        mutates_args=(),
        schema="(Tensor x, Tensor qw_bf16, Tensor sw, Tensor? bias, int N, int K, int bk, int ko, int m_chunk) -> Tensor",
    )
    def bk_linear_op(x, qw_bf16, sw, bias, N, K, bk, ko, m_chunk):
        qw = qw_bf16.view(torch.int8).view(N, K)
        return _ziptc_chunked_linear(x, qw, sw, bias, bk, ko, m_chunk=m_chunk)

    @bk_linear_op.register_fake
    def _(x, qw_bf16, sw, bias, N, K, bk, ko, m_chunk):
        return torch.empty((*x.shape[:-1], N), device=x.device, dtype=torch.bfloat16)

    @torch.library.custom_op(
        "ziph3::bk_swiglu_linear",
        mutates_args=(),
        schema="(Tensor gate_up, Tensor qw_bf16, Tensor sw, int N, int K, int bk, int ko, int m_chunk) -> Tensor",
    )
    def bk_swiglu_op(gate_up, qw_bf16, sw, N, K, bk, ko, m_chunk):
        qw = qw_bf16.view(torch.int8).view(N, K)
        return _ziptc_bk_fused_swiglu_linear(gate_up, qw, sw, bk, ko, m_chunk=m_chunk)

    @bk_swiglu_op.register_fake
    def _(gate_up, qw_bf16, sw, N, K, bk, ko, m_chunk):
        return torch.empty((*gate_up.shape[:-1], N), device=gate_up.device, dtype=torch.bfloat16)


def _select_gemm_cfg(mode: str, mod_name: str, N: int, K: int) -> tuple[int, int] | None:
    """Return (bk, ko) for an eligible linear layer (bk=0 means FastPerRow INT8), or None to keep BF16."""
    low = mod_name.lower()
    if not any(tag in low for tag in ("qkv_proj", "out_proj", "fc1", "fc2")):
        return None
    if "adaln" in low or "final_layer" in low or "patch_proj" in low or "condition_proj" in low:
        return None
    if mode.startswith("int4"):
        if N < 512 or K < 512 or (N % 256 != 0) or (K % 128 != 0):
            if N >= 512 and K >= 512 and (N % 128 == 0) and (K % 128 == 0):
                return (128, 64)
            return None
        if mode == "int4_qkv_only":
            if "qkv_proj" in low:
                return (-4, 0)
            if "fc2" in low:
                return (128, 64)
            return (0, 0)
        if mode == "int4_qkv_fc1":
            if "qkv_proj" in low or "fc1" in low:
                return (-4, 0)
            if "fc2" in low:
                return (128, 64)
            return (0, 0)
        if mode == "int4_fc1_only":
            if "fc1" in low:
                return (-4, 0)
            if "out_proj" in low:
                return (0, 0)
            return (128, 64)
        if mode == "int4_out_fc1":
            if "out_proj" in low or "fc1" in low:
                return (-4, 0)
            return (128, 64)
        if mode == "int4_out_fc1_fc2_plain":
            if "qkv_proj" in low:
                return (128, 64)
            return (-4, 0)
        if mode == "int4_out_fc1_fc2_topk64":
            if "qkv_proj" in low:
                return (128, 64)
            if "fc2" in low:
                return (-4, 64)
            return (-4, 0)
        if mode == "int4_all4_plain":
            return (-4, 0)
        if mode == "int4_all4_topk64":
            if "qkv_proj" in low or "fc2" in low:
                return (-4, 64)
            return (-4, 0)
        return None

    if mode.startswith("perrow"):
        if N < 512 or K < 512 or (N % 256 != 0) or (K % 64 != 0):
            # Fallback to bk=128 if N % 256 != 0
            if N >= 512 and K >= 512 and (N % 128 == 0) and (K % 128 == 0):
                return (128, 64)
            return None
        if mode == "perrow_plain":
            return (0, 0)
        if mode == "perrow_topk64":
            return (0, 64)
        if mode == "perrow_topk32":
            return (0, 32)
        if mode == "perrow_auto":
            # Protect qkv_proj & fc2 with Top-K64; run out_proj & fc1 at full 473 TOPS Plain!
            if "qkv_proj" in low or "fc2" in low:
                return (0, 64)
            return (0, 0)
        if mode == "perrow_hybrid":
            # qkv/out/fc1 use Per-Row (qkv TopK64, out/fc1 Plain); fc2 uses Bk=128 TopK64!
            if "fc2" in low:
                return (128, 64)
            if "qkv_proj" in low:
                return (0, 64)
            return (0, 0)
        if mode == "perrow_hybrid_topk64":
            if "fc2" in low:
                return (128, 64)
            return (0, 64)
        if mode == "perrow_qkv_fc2_bk128":
            # Protect attention QKV (pre-softmax) and MLP fc2 (post-SwiGLU) with Bk=128 TopK64;
            # run out_proj and fc1 with 500-TOPS Per-Row TopK64!
            if "qkv_proj" in low or "fc2" in low:
                return (128, 64)
            return (0, 64)
        if mode == "perrow_l0guard":
            # Eliminate L0 fc1 8.15% PerRow error bomb (8.5x lower!) at +0.06s zero speed cost!
            if "blocks.0." in low or "qkv_proj" in low or "fc2" in low:
                return (128, 64)
            return (0, 0)
        if mode == "perrow_ultrafid":
            # L0 all 4 GEMMs Bk128-TopK64; L1..49 qkv/fc2 Bk128-TopK64, out_proj Bk128-Plain (2x lower residual err!), fc1 PerRow!
            if "blocks.0." in low or "qkv_proj" in low or "fc2" in low:
                return (128, 64)
            if "out_proj" in low:
                return (128, 0)
            return (0, 0)
        if mode == "perrow_qkv_fc2_bk128_auto":
            # Protect qkv & fc2 with Bk=128 TopK64; run out_proj & fc1 at full 500-TOPS Per-Row Plain (+ fused gate+norm2+quant)!
            if "qkv_proj" in low or "fc2" in low:
                return (128, 64)
            return (0, 0)
        if mode == "perrow_qkv_fc2_bk128_plain":
            # Full zero-TopK high-speed: qkv & fc2 use Bk=128 Plain (+ fused SwiGLU->INT8), out & fc1 use Per-Row Plain (+ fused gate+norm2->INT8)!
            if "qkv_proj" in low or "fc2" in low:
                return (128, 0)
            return (0, 0)
        if mode == "perrow_qkv_plain_fc2_topk32":
            if "qkv_proj" in low:
                return (128, 0)
            if "fc2" in low:
                return (128, 32)
            return (0, 0)
        if mode == "perrow_qkv_fc2_bk128_topk32":
            if "qkv_proj" in low or "fc2" in low:
                return (128, 32)
            return (0, 0)
        if mode == "perrow_qkv_plain_fc2_topk64":
            # qkv uses Bk=128 Plain (+ fused norm1+AdaLN->Bk128 INT8!), out/fc1 use PerRow Plain (+ fused gate+norm2->PerRow INT8!),
            # fc2 uses full Bk=128 TopK64 (+ fused SwiGLU+ColMax)!
            if "qkv_proj" in low:
                return (128, 0)
            if "fc2" in low:
                return (128, 64)
            return (0, 0)
        if mode == "perrow_qkv_fc2_bk128_fc1plain":
            # Protect qkv & fc2 with Bk=128 TopK64, out_proj with Per-Row TopK64, fc1 with Per-Row Plain (+ fused gate+norm2+quant)!
            if "qkv_proj" in low or "fc2" in low:
                return (128, 64)
            if "out_proj" in low:
                return (0, 64)
            return (0, 0)
        if mode == "perrow_fc1_only":
            if "fc1" in low:
                return (0, 64)
            return (128, 64)
        if mode == "perrow_hybrid_topk128":
            if "fc2" in low:
                return (128, 64)
            return (0, 128)
        return None

    bk = 64 if "bk64" in mode else 128
    if N < 512 or K < 512 or (N % 128 != 0) or (K % bk != 0):
        return None
    if mode == "plain":
        return (128, 0)
    if mode == "topk64":
        return (128, 64)
    if mode == "topk32":
        return (128, 32)
    if mode == "bk64_topk64":
        return (64, 64)
    if mode == "bk64_plain":
        return (64, 0)
    if mode == "auto":
        if "qkv_proj" in low or "fc2" in low:
            return (128, 64)
        return (128, 0)
    return None


def _quantize_dit_module_online(module, mode: str) -> None:
    """Convert eligible DiT LinearBase layers to ZipTC / ZipMP v3 BEFORE offload consolidation."""
    if mode.startswith("zipmp_v3"):
        from ziph3_zipmp_v3 import quantize_dit_zipmp_v3_online
        n_conv, raw_b, zip_b = quantize_dit_zipmp_v3_online(module, mode)
        _GEMM_STATS["quantized_layers"] += n_conv
        _GEMM_STATS["raw_bytes"] += raw_b
        _GEMM_STATS["zip_bytes"] += zip_b
        return
    import torch
    import torch.nn as nn
    from ziptc.runtime import prepare_weight_ziptc

    if getattr(module, "_ziph3_gemm_quantized", False):
        return
    t0 = time.perf_counter()
    dev = _get_ziptc_device()
    perrow_mod = None
    if mode.startswith("perrow") or mode.startswith("int4"):
        from ziph3_perrow import get_perrow_mod
        perrow_mod = get_perrow_mod()
    int4_sigma = float(os.environ.get("ZIPH3_INT4_SIGMA", "2.8"))
    if mode.startswith("int4"):
        from ziph3_int4 import prepare_weight_int4_2sfwht
    n_conv = 0
    raw_b = 0
    zip_b = 0

    for mod_name, sub in module.named_modules():
        if hasattr(sub, "base_layer"):
            continue
        w_param = getattr(sub, "weight", None)
        if not isinstance(w_param, nn.Parameter):
            continue
        if w_param.ndim != 2 or w_param.dtype != torch.bfloat16:
            continue
        N, K = int(w_param.shape[0]), int(w_param.shape[1])
        cfg = _select_gemm_cfg(mode, mod_name, N, K)
        if cfg is None:
            continue
        bk, ko = cfg
        orig_dev = w_param.device
        w_gpu = w_param.data.to(device=dev, dtype=torch.bfloat16, non_blocking=False).contiguous()
        extra_b = 0
        if bk == -4:
            qw_gpu, sw_gpu = prepare_weight_int4_2sfwht(w_gpu, sigma_mult=int4_sigma)
            qw_bf16_view = qw_gpu.view(torch.bfloat16).to(device=orig_dev).contiguous()
            sw_host = sw_gpu.view(torch.bfloat16).to(device=orig_dev).contiguous()
            need_w8 = (
                (ko > 0)
                or (int(os.environ.get("ZIPH3_INT4_GEMM_ANCHOR", "0")) > 0)
                or (int(os.environ.get("ZIPH3_INT4_GEMM_BACK", "0")) > 0)
                or (int(os.environ.get("ZIPH3_INT4_GEMM_GUARD_FIRST", "0")) > 0)
                or (int(os.environ.get("ZIPH3_INT4_GEMM_GUARD_LAST", "0")) > 0)
            )
            if need_w8:
                qw8_gpu, sw8_gpu = perrow_mod.prepare_weight_perrow(w_gpu)
                w8_host = qw8_gpu.view(torch.bfloat16).to(device=orig_dev).contiguous()
                sw8_host = sw8_gpu.view(torch.bfloat16).to(device=orig_dev).contiguous()
                sub.register_parameter("ziptc_w8", nn.Parameter(w8_host, requires_grad=False))
                sub.register_parameter("ziptc_sw8", nn.Parameter(sw8_host, requires_grad=False))
                extra_b = w8_host.numel() * 2 + sw8_host.numel() * 2
                del qw8_gpu, sw8_gpu
            del w_gpu
        elif bk == 0:
            qw_gpu, sw_gpu = perrow_mod.prepare_weight_perrow(w_gpu)
            del w_gpu
            qw_bf16_view = qw_gpu.view(torch.bfloat16).to(device=orig_dev).contiguous()
            # Pack float32 sw [N] as zero-copy bfloat16 [2*N] so native offload streams it uniformly!
            sw_host = sw_gpu.view(torch.bfloat16).to(device=orig_dev).contiguous()
        else:
            qw_gpu, sw_gpu = prepare_weight_ziptc(w_gpu, bk=bk)
            del w_gpu
            qw_bf16_view = qw_gpu.view(torch.bfloat16).to(device=orig_dev).contiguous()
            sw_host = sw_gpu.to(device=orig_dev, dtype=torch.bfloat16).contiguous()
        del qw_gpu, sw_gpu

        raw_b += N * K * 2
        zip_b += qw_bf16_view.numel() * 2 + sw_host.numel() * 2 + extra_b

        sub.weight = nn.Parameter(qw_bf16_view, requires_grad=False)
        sub.register_parameter("ziptc_sw", nn.Parameter(sw_host, requires_grad=False))
        low = mod_name.lower()
        role = "qkv" if "qkv_proj" in low else ("out" if "out_proj" in low else ("fc1" if "fc1" in low else "fc2"))
        sub._ziptc_meta = (N, K, bk, ko, role)
        n_conv += 1

    torch.cuda.empty_cache()
    gc.collect()
    module._ziph3_gemm_quantized = True
    _GEMM_STATS["quantized_layers"] += n_conv
    _GEMM_STATS["raw_bytes"] += raw_b
    _GEMM_STATS["zip_bytes"] += zip_b
    dt = time.perf_counter() - t0
    _log(
        f"ZipTC online quantized {n_conv} DiT layers (mode={mode}) in {dt:.2f}s: "
        f"{raw_b / 2**30:.2f} GiB -> {zip_b / 2**30:.2f} GiB ({raw_b / max(1, zip_b):.3f}x)"
    )


def _install_gemm_hook(mode: str, sgl_linear=None) -> None:
    if sgl_linear is None:
        from sglang.multimodal_gen.runtime.layers import linear as sgl_linear

    ulm = sgl_linear.UnquantizedLinearMethod
    if not getattr(ulm.apply, "_ziph3_patched", False):
        orig_apply = ulm.apply
        _register_bk_op()
        if mode.startswith("perrow") or mode.startswith("int4") or mode.startswith("zipmp_v3"):
            from ziph3_perrow import register_perrow_ops
            register_perrow_ops()

        def patched_apply(self, layer, x, bias=None):
            meta = getattr(layer, "_ziptc_meta", None)
            if meta is None:
                return orig_apply(self, layer, x, bias)
            N, K, bk, ko, role = meta
            m_chunk = int(os.environ.get("ZIPH3_M_CHUNK", "8192"))
            # Skip profiler marks when torch.compile is tracing to keep graph clean!
            if not torch.compiler.is_compiling():
                from ziph3_profiler import PROF
                prof_on = PROF.active
                if prof_on:
                    PROF.mark(f"gemm_{role}_s")
            else:
                prof_on = False

            pre_cm = False
            if role in _PRECOMP_COLMAX and _PRECOMP_COLMAX[role]:
                pre_cm = True
                _PRECOMP_COLMAX[role] = False

            pre_qkv_ws = None
            if role == "qkv" and _PREQUANT_QKV["ws"] is not None:
                pre_qkv_ws = _PREQUANT_QKV["ws"]
                _PREQUANT_QKV["ws"] = None

            if bk == -8:
                # Gate 3C TextEnc W8A16: Per-Row INT8 weight (2.00x smaller PCIe H2D!) + BF16 activations
                import torch.nn.functional as _F
                wq = layer.weight.view(torch.int8).view(N, K)
                sw = layer.ziptc_sw.view(torch.float32).view(N)
                out = _F.linear(x, wq.to(x.dtype)) * sw.to(x.dtype)
                if bias is not None:
                    out.add_(bias)
            elif bk == -40:
                # Gate 3C TextEnc W4A16: Group-128 Symmetric INT4 packed 2-per-byte (3.88x smaller PCIe H2D!)
                import torch.nn.functional as _F
                wp = layer.weight.view(torch.uint8).view(N, K // 2)
                sw = layer.ziptc_sw.view(N, K // 128)
                lo = (wp << 4).view(torch.int8) >> 4
                hi = wp.view(torch.int8) >> 4
                w_bf = torch.stack((lo, hi), dim=-1).view(N, K // 128, 128).to(x.dtype)
                w_bf.mul_(sw.to(x.dtype).unsqueeze(-1))
                out = _F.linear(x, w_bf.view(N, K), bias)
            elif bk in (-16, -128, -1):
                from ziph3_zipmp_v3 import zipmp_v3_linear
                out = zipmp_v3_linear(
                    x, layer.weight, layer.ziptc_sw, bias, N, K, bk, ko,
                    m_chunk=m_chunk, precomputed_colmax=pre_cm,
                )
            elif bk == -4:
                g_anchor = int(os.environ.get("ZIPH3_INT4_GEMM_ANCHOR", "0"))
                g_back = int(os.environ.get("ZIPH3_INT4_GEMM_BACK", "0"))
                g_steps = int(os.environ.get("ZIPH3_V5_STEPS", "20"))
                g_guard_first = int(os.environ.get("ZIPH3_INT4_GEMM_GUARD_FIRST", "0"))
                g_guard = int(os.environ.get("ZIPH3_INT4_GEMM_GUARD_LAST", "0"))
                sidx = _STEP_STATE["step_idx"]
                lidx = _STEP_STATE["layer_idx"]
                use_w8_anchor = (
                    hasattr(layer, "ziptc_w8")
                    and (
                        (g_anchor > 0 and sidx < g_anchor)
                        or (g_back > 0 and sidx >= (g_steps - g_back))
                        or (g_guard_first > 0 and lidx < g_guard_first)
                        or (g_guard > 0 and lidx >= (50 - g_guard))
                    )
                )
                if use_w8_anchor:
                    anc_ko = 64 if role in ("qkv", "fc2") else 0
                    out = torch.ops.ziph3.perrow_linear(x, layer.ziptc_w8, layer.ziptc_sw8, bias, N, K, anc_ko, m_chunk)
                else:
                    from ziph3_int4 import int4_2sfwht_linear
                    out = int4_2sfwht_linear(
                        x, layer.weight, layer.ziptc_sw, bias, N, K, ko,
                        w8_bf16=getattr(layer, "ziptc_w8", None),
                        sw8_bf16=getattr(layer, "ziptc_sw8", None),
                        m_chunk=m_chunk,
                    )
            elif bk == 0:
                if pre_cm and not torch.compiler.is_compiling():
                    from ziph3_perrow import _perrow_linear_impl
                    out = _perrow_linear_impl(x, layer.weight, layer.ziptc_sw, bias, N, K, ko, m_chunk, precomputed_colmax=True)
                else:
                    out = torch.ops.ziph3.perrow_linear(x, layer.weight, layer.ziptc_sw, bias, N, K, ko, m_chunk)
            else:
                if pre_qkv_ws is not None and not torch.compiler.is_compiling():
                    from ziptc.runtime import get_re
                    qw = layer.weight.view(torch.int8).view(N, K)
                    out = torch.empty((x.shape[0], N), device=x.device, dtype=torch.bfloat16)
                    empty_c = torch.empty((0,), device=x.device, dtype=torch.bfloat16)
                    get_re().real_gemm_prequant_into(pre_qkv_ws[0], pre_qkv_ws[1], qw, layer.ziptc_sw, empty_c, empty_c, pre_qkv_ws[9], out, bk, -1, -1)
                    if bias is not None:
                        out.add_(bias)
                elif pre_cm and not torch.compiler.is_compiling():
                    qw = layer.weight.view(torch.int8).view(N, K)
                    out = _ziptc_chunked_linear(x, qw, layer.ziptc_sw, bias, bk, ko, m_chunk=m_chunk, precomputed_colmax=True)
                else:
                    out = torch.ops.ziph3.bk_linear(x, layer.weight, layer.ziptc_sw, bias, N, K, bk, ko, m_chunk)

            if prof_on:
                from ziph3_profiler import PROF
                PROF.mark(f"gemm_{role}_e")
            return out

        import torch
        patched_apply._ziph3_patched = True
        ulm.apply = patched_apply
        _log(f"hooked UnquantizedLinearMethod.apply for ZipTC GEMM (mode={mode})")


def _install_vae_ziptc(vae_mod=None) -> None:
    """Optionally quantize MiniMaxH3VideoVAE decoder ViT linear layers to ZipTC."""
    import torch
    import torch.nn as nn
    from ziptc.runtime import prepare_weight_ziptc
    if vae_mod is None:
        from sglang.multimodal_gen.runtime.models.vaes import minimax_h3 as vae_mod
    MiniMaxH3VideoVAE = vae_mod.MiniMaxH3VideoVAE

    orig_decode = MiniMaxH3VideoVAE.decode
    if getattr(orig_decode, "_ziph3_vae_patched", False):
        return

    def patched_decode(self, z, *args, **kwargs):
        if not getattr(self, "_ziph3_vae_quantized", False):
            t0 = time.perf_counter()
            n_q = 0
            dev = z.device
            for name, sub in self.decoder.named_modules():
                if isinstance(sub, nn.Linear) and sub.weight.ndim == 2:
                    N, K = int(sub.weight.shape[0]), int(sub.weight.shape[1])
                    if N >= 1024 and K >= 1024 and N % 128 == 0 and K % 128 == 0:
                        w_bf16 = sub.weight.data.to(device=dev, dtype=torch.bfloat16).contiguous()
                        qw, sw = prepare_weight_ziptc(w_bf16, bk=128)
                        sub._ziptc_qw = qw
                        sub._ziptc_sw = sw
                        sub._ziptc_orig_fwd = sub.forward

                        def _make_fwd(mod):
                            def _fwd(x):
                                x_in = x.to(torch.bfloat16) if x.dtype != torch.bfloat16 else x
                                b = mod.bias.to(torch.bfloat16) if mod.bias is not None else None
                                out = _ziptc_chunked_linear(x_in, mod._ziptc_qw, mod._ziptc_sw, b, 128, 0, m_chunk=8192)
                                return out.to(x.dtype) if out.dtype != x.dtype else out
                            return _fwd

                        sub.forward = _make_fwd(sub)
                        # Free original weight to save VRAM
                        sub.weight.data = torch.empty((1,), device=dev, dtype=sub.weight.dtype)
                        n_q += 1
            torch.cuda.empty_cache()
            self._ziph3_vae_quantized = True
            _log(f"ZipTC quantized {n_q} Video VAE ViT linear layers in {time.perf_counter() - t0:.2f}s")
        return orig_decode(self, z, *args, **kwargs)

    patched_decode._ziph3_vae_patched = True
    MiniMaxH3VideoVAE.decode = patched_decode
    _log("hooked MiniMaxH3VideoVAE.decode for ZipTC VAE acceleration")


def _install_step_tracker(m=None) -> None:
    """Track current denoising step index cleanly inside MiniMaxH3DiTModel.forward."""
    if m is None:
        from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as m

    cls = m.MiniMaxH3DiTModel
    if getattr(cls.forward, "_ziph3_step_patched", False):
        return
    orig_fwd = cls.forward

    def patched_fwd(self, *args, **kwargs):
        # MiniMaxH3DiTModel.forward receives `unique_timesteps` (1.0 - sigma),
        # which monotonically INCREASES from ~0.0 (step 0, highest noise) toward ~1.0!
        t_val = None
        for key in ("unique_timesteps", "timestep", "timesteps", "t"):
            if key in kwargs and kwargs[key] is not None:
                val = kwargs[key]
                try:
                    t_val = float(val.reshape(-1).min().item())
                except Exception:
                    pass
                break
        if t_val is not None:
            prev = _STEP_STATE["last_t"]
            if prev is None or t_val < prev - 1e-4:
                _STEP_STATE["step_idx"] = 0
            elif abs(t_val - prev) > 1e-6:
                _STEP_STATE["step_idx"] += 1
            _STEP_STATE["last_t"] = t_val
            anchor = int(os.environ.get("ZIPH3_ATTN_ANCHOR", "0"))
            if anchor > 0 and _STEP_STATE["step_idx"] in (0, anchor - 1, anchor):
                _log(f"step {_STEP_STATE['step_idx']} (t={t_val:.4f}) -> {'EXACT_FA2_ANCHOR' if _STEP_STATE['step_idx'] < anchor else 'ZIPTC_V3'}")
        else:
            try:
                from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
                ct = get_forward_context().current_timestep
                if ct is not None:
                    _STEP_STATE["step_idx"] = int(ct)
            except Exception:
                pass
        from ziph3_profiler import PROF
        PROF.begin_step(_STEP_STATE["step_idx"])
        anchor = int(os.environ.get("ZIPH3_ATTN_ANCHOR", "0"))
        tdm_on = (
            os.environ.get("ZIPH3_PCIE_TDM", "1") == "1"
            and os.environ.get("ZIPH3_SHM_RING", "0") == "1"
            and (
                os.environ.get("ZIPH3_RING_V3", "0") == "1"
                or os.environ.get("ZIPH3_ATTN", "off").strip().lower().startswith(("v4pp", "sla_v4pp"))
            )
            and _STEP_STATE["step_idx"] >= anchor
        )
        _TDM_STATE["active"] = tdm_on
        _STEP_STATE["layer_idx"] = 0
        try:
            res = orig_fwd(self, *args, **kwargs)
        finally:
            _STEP_STATE["adaln_all"] = None
            _TDM_STATE["active"] = False
            _tdm_flush_pending()
        PROF.end_step(_STEP_STATE["step_idx"])
        return res

    patched_fwd._ziph3_step_patched = True
    cls.forward = patched_fwd

    # Always track MiniMaxH3DiTBlock layer index (0..49) unless fused_blk_fwd already handles it
    blk_cls = m.MiniMaxH3DiTBlock
    if not getattr(blk_cls.forward, "_ziph3_prof_patched", False) and not getattr(blk_cls.forward, "_ziph3_fused_blk_patched", False):
        orig_blk_fwd = blk_cls.forward

        def prof_blk_fwd(self, *args, **kwargs):
            bidx = getattr(self, "_ziph3_blk_idx", None)
            lidx = bidx if bidx is not None else _STEP_STATE["layer_idx"]
            _STEP_STATE["layer_idx"] = lidx
            adaln_all = _STEP_STATE.get("adaln_all")
            if bidx is not None and adaln_all is not None and getattr(self, "preserve_input_for_cache_dit", False):
                kwargs["adaln_params"] = adaln_all[bidx]
            prof_on = False
            if os.environ.get("ZIPH3_PROFILE", "0") == "1":
                from ziph3_profiler import PROF
                if PROF.active:
                    prof_on = True
                    PROF.begin_block(lidx)
            try:
                return orig_blk_fwd(self, *args, **kwargs)
            finally:
                _STEP_STATE["layer_idx"] = lidx + 1
                if prof_on:
                    from ziph3_profiler import PROF
                    PROF.end_block()

        prof_blk_fwd._ziph3_prof_patched = True
        blk_cls.forward = prof_blk_fwd


def _install_attn_hook(attn_mode: str, anchor_steps: int, m=None) -> None:
    """Replace H3 packed attention with ZipTC Attn V3 (or Sage) + Trajectory-Anchored exact FA2 steps."""
    import torch
    if m is None:
        from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as m

    original = m._minimax_h3_attention_core_impl
    if getattr(original, "_ziph3_attn_patched", False):
        return

    use_sage = attn_mode == "sage"
    is_v4pp = attn_mode.startswith("v4pp") or attn_mode.startswith("sla_v4pp")
    is_sla_v4pp = attn_mode.startswith("sla_v4pp")
    v4pp_qk_int4 = "_i4" in attn_mode
    v4pp_tau_def = "0.0" if "tau0" in attn_mode else ("14.0" if "tau14" in attn_mode else "12.0")
    v4pp_tau = float(os.environ.get("ZIPH3_V4PP_TAU", v4pp_tau_def))
    v4pp_sla_sp = float(os.environ.get("ZIPH3_SLA_SPARSITY", "0.85")) if is_sla_v4pp else 0.0
    v4pp_warmup_v3 = int(os.environ.get("ZIPH3_V4PP_WARMUP_V3", "0")) if (is_v4pp and not is_sla_v4pp) else 0
    bkq = 64 if "64" in attn_mode else 128
    smooth_k = os.environ.get("ZIPH3_ATTN_SMOOTH_K", "1") == "1"
    a3_mod = None
    sage_fn = None

    if use_sage:
        if SAGE_PKGS not in sys.path:
            sys.path.insert(0, SAGE_PKGS)
        from sageattention import sageattn
        sage_fn = sageattn
    elif is_v4pp:
        from ziph3_zipmp_v3 import get_zipmp_attn_mod, set_v4pp_post_shm_callback
        get_zipmp_attn_mod()
        set_v4pp_post_shm_callback(_tdm_flush_pending)
        if v4pp_warmup_v3 > 0:
            from ziptc.runtime import get_a3
            a3_mod = get_a3()
    else:
        from ziptc.runtime import get_a3
        a3_mod = get_a3()

    ring_v3_enabled = os.environ.get("ZIPH3_RING_V3", "0") == "1"
    ring_v3_fn = None
    if (ring_v3_enabled and not is_v4pp) or v4pp_warmup_v3 > 0:
        from ziph3_ring_attn import ring_attn_v3_compiled, register_ring_v3_op, set_post_shm_callback
        register_ring_v3_op()
        set_post_shm_callback(_tdm_flush_pending)
        ring_v3_fn = ring_attn_v3_compiled

    def patched(
        attention, q, k, v, *, cu_seqlens, cu_seqlens_host=None,
        max_seqlen, ulysses_active=False, ring_active=False,
        gate_compress=None, subblock_sparse_query_block_mask=None,
    ):
        step_idx = _STEP_STATE["step_idx"]
        # Anchor high-noise initial steps to 100% exact BF16 FA2!
        if step_idx < anchor_steps:
            _tdm_flush_pending()
            _ATTN_STATS["exact_calls"] += 1
            return original(
                attention, q, k, v, cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                ulysses_active=ulysses_active, ring_active=ring_active,
                gate_compress=gate_compress,
                subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            )

        if ulysses_active or gate_compress is not None or subblock_sparse_query_block_mask is not None:
            _tdm_flush_pending()
            _ATTN_STATS["exact_calls"] += 1
            return original(
                attention, q, k, v, cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                ulysses_active=ulysses_active, ring_active=ring_active,
                gate_compress=gate_compress,
                subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            )

        use_v4pp_now = is_v4pp and (is_sla_v4pp or step_idx >= v4pp_warmup_v3)
        if use_v4pp_now and v4pp_warmup_v3 > 0 and not getattr(patched, "_v3_scratch_freed", False):
            patched._v3_scratch_freed = True
            try:
                import ziph3_ring_attn as _zra
                if _zra._SCRATCH_CACHE:
                    _zra._SCRATCH_CACHE.clear()
                    torch.cuda.empty_cache()
            except Exception:
                pass
        if ring_active:
            if use_v4pp_now and max_seqlen >= 256 and int(attention.head_dim) == 128 and q.dtype == torch.bfloat16 and q.ndim == 3:
                from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ring_ctx
                ring_ws, _ = get_ring_ctx()
                if ring_ws == 2:
                    from ziph3_zipmp_v3 import zipmp_v4pp_attn_ring2
                    _ATTN_STATS["ring_v3_calls"] += 1
                    return zipmp_v4pp_attn_ring2(
                        q, k, v,
                        real_seq_len=max_seqlen,
                        qk_int4=v4pp_qk_int4,
                        pv_skip_tau=v4pp_tau,
                        sla_sparsity=v4pp_sla_sp,
                        use_shm_ring=True,
                    )
            if ring_v3_fn is not None and not use_sage and max_seqlen >= 256 and int(attention.head_dim) == 128 and q.dtype == torch.bfloat16:
                from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ring_ctx
                ring_ws, _ = get_ring_ctx()
                if attn_mode.startswith("v5_int4") and ring_ws == 2:
                    v5_guard = int(os.environ.get("ZIPH3_V5_GUARD_LAST", "5"))
                    v5_anchor = int(os.environ.get("ZIPH3_V5_ANCHOR", "0"))
                    v5_back = int(os.environ.get("ZIPH3_V5_BACK", "0"))
                    v5_steps = int(os.environ.get("ZIPH3_V5_STEPS", "20"))
                    lidx = _STEP_STATE["layer_idx"]
                    in_back = (v5_back > 0) and (step_idx >= (v5_steps - v5_back))
                    if step_idx >= v5_anchor and (not in_back) and lidx < (50 - v5_guard):
                        from ziph3_ring_attn_v5 import ring_attn_v5_varlen
                        _ATTN_STATS["ring_v5_calls"] += 1
                        return ring_attn_v5_varlen(
                            q, k, v, real_seq_len=max_seqlen, ring_ws=ring_ws,
                            full_u4=("full" in attn_mode), smooth_k=smooth_k, smooth_v=True, use_shm_ring=True,
                        )
                _ATTN_STATS["ring_v3_calls"] += 1
                return ring_v3_fn(q, k, v, real_seq_len=max_seqlen, ring_ws=ring_ws, bkq=bkq, smooth_k=smooth_k)
            _ATTN_STATS["exact_calls"] += 1
            return original(
                attention, q, k, v, cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                ulysses_active=ulysses_active, ring_active=ring_active,
                gate_compress=gate_compress,
                subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            )

        total = int(q.shape[0])
        bounds = (
            tuple(int(x) for x in cu_seqlens_host)
            if cu_seqlens_host is not None
            else tuple(int(x) for x in cu_seqlens.tolist())
        )
        heads = int(attention.num_heads)
        head_dim = int(attention.head_dim)
        if head_dim != 128 or q.dtype != torch.bfloat16:
            _ATTN_STATS["exact_calls"] += 1
            return original(
                attention, q, k, v, cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                ulysses_active=ulysses_active, ring_active=ring_active,
                gate_compress=gate_compress,
                subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            )

        out = torch.empty((total, heads, head_dim), dtype=q.dtype, device=q.device)
        for start, stop in itertools.pairwise(bounds):
            seg_len = stop - start
            if seg_len <= 0:
                continue
            if seg_len <= 1024:
                # Short text-refiner / padding tail -> exact SDPA (<0.2 ms, zero prompt quantization drift!)
                qs = q[start:stop].permute(1, 0, 2).unsqueeze(0)
                ks = k[start:stop].permute(1, 0, 2).unsqueeze(0)
                vs = v[start:stop].permute(1, 0, 2).unsqueeze(0)
                o = torch.nn.functional.scaled_dot_product_attention(qs, ks, vs, is_causal=False)
                out[start:stop] = o[0].permute(1, 0, 2)
                continue
            if use_sage:
                qs = q[start:stop].unsqueeze(0)
                ks = k[start:stop].unsqueeze(0)
                vs = v[start:stop].unsqueeze(0)
                out[start:stop] = sage_fn(qs, ks, vs, tensor_layout="NHD", is_causal=False)[0]
            elif use_v4pp_now:
                from ziph3_zipmp_v3 import zipmp_v4pp_attn_1g
                out[start:stop] = zipmp_v4pp_attn_1g(
                    q[start:stop], k[start:stop], v[start:stop],
                    qk_int4=v4pp_qk_int4,
                    pv_skip_tau=v4pp_tau,
                    sla_sparsity=v4pp_sla_sp,
                )
            else:
                # ZipTC Attn V3 expects [1, H, N, 128] contiguous BF16
                qs = q[start:stop].permute(1, 0, 2).unsqueeze(0).contiguous()
                ks = k[start:stop].permute(1, 0, 2).unsqueeze(0).contiguous()
                vs = v[start:stop].permute(1, 0, 2).unsqueeze(0).contiguous()
                o = a3_mod.ziptc_attn_v3(qs, ks, vs, bkq, False, smooth_k, -1)
                out[start:stop] = o[0].permute(1, 0, 2)
        _ATTN_STATS["v3_calls"] += 1
        return out

    patched._ziph3_attn_patched = True
    m._minimax_h3_attention_core_impl = patched
    _log(f"hooked _minimax_h3_attention_core_impl (mode={attn_mode}, anchor_steps={anchor_steps}, smooth_k={smooth_k}, ring_v3={ring_v3_enabled}, v4pp={is_v4pp}, warmup_v3={v4pp_warmup_v3}, sla={v4pp_sla_sp}, tau={v4pp_tau})")

    # Also fuse QK-Norm + 3D NeoX RoPE directly into V4-FP8++ & SLA (1G & 2G) or Ring-V3 (-1.1 to -3.0 ms/layer!)
    if is_v4pp and not v4pp_qk_int4 and os.environ.get("ZIPH3_FUSED_QKROPE", "1") == "1":
        attn_cls = m.MiniMaxH3Attention
        if not getattr(attn_cls._attend, "_ziph3_fused_qkrope", False):
            orig_attend = attn_cls._attend
            from ziph3_zipmp_v3 import zipmp_v4pp_attn_1g, zipmp_v4pp_attn_ring2

            def fused_v4pp_attend(
                self, x, q, k, v, *, rope_cache, cu_seqlens, cu_seqlens_host=None,
                max_seqlen, subblock_sparse_query_block_mask=None,
                ulysses_active=False, ring_active=False,
            ):
                step_idx = _STEP_STATE["step_idx"]
                late_start = int(os.environ.get("ZIPH3_LATE_SPARSE_START", "9999"))
                late_sp = float(os.environ.get("ZIPH3_LATE_SPARSITY", "0.0"))
                eff_sp = v4pp_sla_sp if is_sla_v4pp else (late_sp if step_idx >= late_start else 0.0)
                use_v4pp_here = is_sla_v4pp or step_idx >= v4pp_warmup_v3
                can_fuse = (
                    not ulysses_active
                    and use_v4pp_here
                    and step_idx >= anchor_steps
                    and rope_cache is not None
                    and subblock_sparse_query_block_mask is None
                    and self._attention_backend_enum != m.AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3
                    and max_seqlen >= 256
                    and int(self.head_dim) == 128
                    and q.dtype == torch.bfloat16
                    and q.ndim == 3
                    and not torch.compiler.is_compiling()
                )
                if can_fuse:
                    cos_sin_cache, positions = rope_cache
                    if cos_sin_cache.dtype == torch.bfloat16 and cos_sin_cache.is_contiguous():
                        eps_qk = self.q_norm.eps if self.q_norm.eps is not None else 1e-6
                        qk_args = (self.q_norm.weight, self.k_norm.weight, cos_sin_cache, positions, eps_qk)
                        if ring_active:
                            from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ring_ctx
                            ring_ws, _ = get_ring_ctx()
                            if ring_ws == 2:
                                _ATTN_STATS["ring_v3_calls"] += 1
                                out = zipmp_v4pp_attn_ring2(
                                    q, k, v,
                                    real_seq_len=max_seqlen,
                                    qk_int4=False,
                                    pv_skip_tau=v4pp_tau,
                                    sla_sparsity=eff_sp,
                                    use_shm_ring=True,
                                    fused_qknorm_rope_args=qk_args,
                                )
                                return out.reshape(x.shape[0], self.num_heads * self.head_dim)
                        else:
                            bounds = (
                                tuple(int(bv) for bv in cu_seqlens_host)
                                if cu_seqlens_host is not None
                                else tuple(int(bv) for bv in cu_seqlens.tolist())
                            )
                            if len(bounds) == 2 and bounds[0] == 0 and bounds[1] == int(q.shape[0]):
                                _ATTN_STATS["v3_calls"] += 1
                                out = zipmp_v4pp_attn_1g(
                                    q, k, v,
                                    qk_int4=False,
                                    pv_skip_tau=v4pp_tau,
                                    sla_sparsity=eff_sp,
                                    fused_qknorm_rope_args=qk_args,
                                )
                                return out.reshape(x.shape[0], self.num_heads * self.head_dim)
                return orig_attend(
                    self, x, q, k, v, rope_cache=rope_cache, cu_seqlens=cu_seqlens,
                    cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                    subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
                    ulysses_active=ulysses_active, ring_active=ring_active,
                )

            fused_v4pp_attend._ziph3_fused_qkrope = True
            attn_cls._attend = fused_v4pp_attend
            _log(f"hooked MiniMaxH3Attention._attend for ZipMP-Attn V4-FP8++/SLA fused QK-Norm+RoPE+Pool (sla={v4pp_sla_sp})")
    elif ring_v3_enabled and not use_sage and not is_v4pp and bkq == 128 and os.environ.get("ZIPH3_FUSED_QKROPE", "1") == "1":
        attn_cls = m.MiniMaxH3Attention
        if not getattr(attn_cls._attend, "_ziph3_fused_qkrope", False):
            orig_attend = attn_cls._attend
            from ziph3_ring_attn import ring_attn_v3_varlen

            def fused_attend(
                self, x, q, k, v, *, rope_cache, cu_seqlens, cu_seqlens_host=None,
                max_seqlen, subblock_sparse_query_block_mask=None,
                ulysses_active=False, ring_active=False,
            ):
                step_idx = _STEP_STATE["step_idx"]
                use_v5_here = False
                if attn_mode.startswith("v5_int4"):
                    v5_guard = int(os.environ.get("ZIPH3_V5_GUARD_LAST", "5"))
                    v5_anchor = int(os.environ.get("ZIPH3_V5_ANCHOR", "0"))
                    v5_back = int(os.environ.get("ZIPH3_V5_BACK", "0"))
                    v5_steps = int(os.environ.get("ZIPH3_V5_STEPS", "20"))
                    in_back = (v5_back > 0) and (step_idx >= (v5_steps - v5_back))
                    use_v5_here = (step_idx >= v5_anchor) and (not in_back) and (_STEP_STATE["layer_idx"] < (50 - v5_guard))
                can_fuse_qk = (
                    ring_active
                    and not ulysses_active
                    and not use_v5_here
                    and step_idx >= anchor_steps
                    and rope_cache is not None
                    and subblock_sparse_query_block_mask is None
                    and self._attention_backend_enum != m.AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3
                    and max_seqlen >= 256
                    and int(self.head_dim) == 128
                    and q.dtype == torch.bfloat16
                    and q.ndim == 3
                    and not torch.compiler.is_compiling()
                )
                if can_fuse_qk:
                    cos_sin_cache, positions = rope_cache
                    if cos_sin_cache.dtype == torch.bfloat16 and cos_sin_cache.is_contiguous():
                        from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ring_ctx
                        ring_ws, _ = get_ring_ctx()
                        if ring_ws == 2:
                            _ATTN_STATS["ring_v3_calls"] += 1
                            eps_qk = self.q_norm.eps if self.q_norm.eps is not None else 1e-6
                            out = ring_attn_v3_varlen(
                                q, k, v,
                                real_seq_len=max_seqlen,
                                ring_ws=ring_ws,
                                bkq=128,
                                smooth_k=smooth_k,
                                fused_qknorm_rope_args=(self.q_norm.weight, self.k_norm.weight, cos_sin_cache, positions, eps_qk),
                            )
                            return out.reshape(x.shape[0], self.num_heads * self.head_dim)
                return orig_attend(
                    self, x, q, k, v, rope_cache=rope_cache, cu_seqlens=cu_seqlens,
                    cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                    subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
                    ulysses_active=ulysses_active, ring_active=ring_active,
                )

            fused_attend._ziph3_fused_qkrope = True
            attn_cls._attend = fused_attend
            _log("hooked MiniMaxH3Attention._attend for fused QK-Norm+RoPE+QuantQ+KSum (-0.6 ms/layer)")


def _quantize_te_online(module, te_mode: str) -> None:
    """Gate 3C: Online zero-calibration W8A16 (int8) or W4A16 (int4 g=128) TextEnc compressed offload."""
    import torch
    import torch.nn as nn
    if getattr(module, "_ziph3_te_quantized", False):
        return
    t0 = time.perf_counter()
    dev = _get_ziptc_device()
    n_conv = 0
    raw_b = 0
    zip_b = 0
    for mod_name, sub in module.named_modules():
        if "language_model.layers." not in mod_name:
            continue
        if hasattr(sub, "base_layer"):
            continue
        w_param = getattr(sub, "weight", None)
        if not isinstance(w_param, nn.Parameter) or w_param.ndim != 2 or w_param.dtype != torch.bfloat16:
            continue
        N, K = int(w_param.shape[0]), int(w_param.shape[1])
        if N < 512 or K < 512 or (K % 128 != 0):
            continue
        orig_dev = w_param.device
        w_gpu = w_param.data.to(device=dev, dtype=torch.bfloat16, non_blocking=False)
        if te_mode == "int8":
            amax = w_gpu.abs().amax(dim=-1).float().clamp_(min=1e-8)
            sw = (amax / 127.0).contiguous()
            wq = (w_gpu.float() / sw.unsqueeze(1)).round().clamp_(-127, 127).to(torch.int8).contiguous()
            qw_bf16_view = wq.view(torch.bfloat16).to(device=orig_dev).contiguous()
            sw_host = sw.view(torch.bfloat16).to(device=orig_dev).contiguous()
            bk_code = -8
        else:  # int4 g=128 symmetric packed 2-per-byte
            wg = w_gpu.view(N, K // 128, 128).float()
            amax = wg.abs().amax(dim=-1).clamp_(min=1e-8)
            sw_bf = (amax / 7.0).to(torch.bfloat16).contiguous()
            q4 = (wg / sw_bf.float().unsqueeze(-1)).round().clamp_(-7, 7).to(torch.int8).view(N, K // 2, 2)
            packed = ((q4[..., 0] & 0x0F).to(torch.uint8) | ((q4[..., 1] & 0x0F).to(torch.uint8) << 4)).contiguous()
            qw_bf16_view = packed.view(torch.bfloat16).to(device=orig_dev).contiguous()
            sw_host = sw_bf.to(device=orig_dev).contiguous()
            bk_code = -40
        del w_gpu
        raw_b += N * K * 2
        zip_b += qw_bf16_view.numel() * 2 + sw_host.numel() * 2
        sub.weight = nn.Parameter(qw_bf16_view, requires_grad=False)
        sub.register_parameter("ziptc_sw", nn.Parameter(sw_host, requires_grad=False))
        sub._ziptc_meta = (N, K, bk_code, 0, "te")
        if isinstance(sub, nn.Linear):
            def _make_te_fwd(m_sub, n_out, k_in, bkc):
                import torch.nn.functional as _F
                if bkc == -8:
                    def _fwd(x):
                        wq = m_sub.weight.view(torch.int8).view(n_out, k_in)
                        sw = m_sub.ziptc_sw.view(torch.float32).view(n_out)
                        out = _F.linear(x, wq.to(x.dtype)) * sw.to(x.dtype)
                        if m_sub.bias is not None:
                            out.add_(m_sub.bias)
                        return out
                    return _fwd
                else:
                    def _fwd(x):
                        wp = m_sub.weight.view(torch.uint8).view(n_out, k_in // 2)
                        sw = m_sub.ziptc_sw.view(n_out, k_in // 128)
                        lo = (wp << 4).view(torch.int8) >> 4
                        hi = wp.view(torch.int8) >> 4
                        w_bf = torch.stack((lo, hi), dim=-1).view(n_out, k_in // 128, 128).to(x.dtype)
                        w_bf.mul_(sw.to(x.dtype).unsqueeze(-1))
                        return _F.linear(x, w_bf.view(n_out, k_in), m_sub.bias)
                    return _fwd
            sub.forward = _make_te_fwd(sub, N, K, bk_code)
        n_conv += 1
    torch.cuda.empty_cache()
    gc.collect()
    module._ziph3_te_quantized = True
    _log(
        f"Gate 3C TextEnc online quantized {n_conv} linears (mode={te_mode}) in {time.perf_counter()-t0:.2f}s: "
        f"{raw_b / 2**30:.2f} GiB -> {zip_b / 2**30:.2f} GiB ({raw_b / max(1, zip_b):.2f}x H2D cut)"
    )


def _install_te_dump_hook(te_mod=None) -> None:
    dump_p = os.environ.get("ZIPH3_DUMP_TE_OUT", "").strip()
    if not dump_p:
        return
    import torch
    if te_mod is None:
        from sglang.multimodal_gen.runtime.models.encoders import minimax_h3_qwen3vl as te_mod
    cls = te_mod.MiniMaxH3Qwen3VLEncoder
    if getattr(cls.encode_ids, "_ziph3_te_dump", False):
        return
    orig_enc = cls.encode_ids

    def wrapped_enc(self, *args, **kwargs):
        out = orig_enc(self, *args, **kwargs)
        rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
        if rank == "0" and not getattr(self, "_ziph3_te_dumped", False):
            self._ziph3_te_dumped = True
            Path(dump_p).parent.mkdir(parents=True, exist_ok=True)
            torch.save(out.detach().cpu(), dump_p)
            _log(f"dumped TextEnc output {tuple(out.shape)} {out.dtype} -> {dump_p}")
        return out

    wrapped_enc._ziph3_te_dump = True
    cls.encode_ids = wrapped_enc


def _attach_zipfloat_te(module, component_name: str) -> None:
    """Attach prebuilt L0 bit-exact ZipFloat compressed offload to Text Encoder."""
    cache_root = Path(os.environ.get("ZIPH3_ZF_CACHE", DEFAULT_ZF_CACHE))
    tag = "te_zf_b3_k4096_freq"
    if not (cache_root / tag).is_dir():
        _log(f"ZipFloat TE cache not found at {cache_root / tag}, skipping.")
        return
    os.environ["H3_ZIP_DIT_MODE"] = "load"
    os.environ["H3_ZIP_DIT_CACHE"] = str(cache_root)
    os.environ["H3_ZIP_TE_TAG"] = tag
    from h3prof import zip_plugin as old_zp
    old_zp._attach_module(module, component_name)


def _install_shm_ring_hook(usp_mod=None) -> None:
    """Replace NCCL SHM (4.4 GB/s) inside SGLang's `_ring_attention_varlen` with ZipPipe-SHM (18 GB/s, 100% bit-exact!)."""
    import torch
    if usp_mod is None:
        from sglang.multimodal_gen.runtime.layers import usp as usp_mod

    orig_fn = usp_mod._ring_attention_varlen
    if getattr(orig_fn, "_ziph3_shm_patched", False):
        return

    def patched_ring_varlen(q, k, v, *, attn_impl, real_seq_len: int, ring_ws: int) -> torch.Tensor:
        if ring_ws != 2:
            return orig_fn(q, k, v, attn_impl=attn_impl, real_seq_len=real_seq_len, ring_ws=ring_ws)
        from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ring_ctx, get_sp_group
        from zippipe_shm import get_shm_ring

        ring_pg = get_sp_group().ring_group
        ring_chunk_len = q.shape[-3]
        _, ring_rank = get_ring_ctx()
        kv0 = torch.stack((k, v)).contiguous()
        nbytes = kv0.numel() * kv0.element_size()
        # Only use ZipPipe-SHM for large KV payloads (>= 1 MiB); fall back for tiny text refiner calls
        if nbytes < 1024 * 1024 or nbytes > 512 * 1024 * 1024:
            return orig_fn(q, k, v, attn_impl=attn_impl, real_seq_len=real_seq_len, ring_ws=ring_ws)

        shm_ring = get_shm_ring(ring_pg, ring_rank, slot_bytes=512 * 1024 * 1024, num_chunks=8)
        kv_bufs = [kv0, torch.empty_like(kv0)]
        cur = 0
        out_acc = None
        lse_acc = None
        shm_pending = False

        for step in range(ring_ws):
            nxt = 1 - cur
            if step < ring_ws - 1:
                shm_ring.start_exchange(kv_bufs[cur], kv_bufs[nxt])
                shm_pending = True

            src_rank = (ring_rank - step) % ring_ws
            remote_used = min(max(real_seq_len - src_rank * ring_chunk_len, 0), ring_chunk_len)
            _p = None
            if os.environ.get("ZIPH3_PROFILE", "0") == "1":
                from ziph3_profiler import PROF
                if PROF.active:
                    _p = PROF
            if remote_used > 0:
                if _p:
                    _p.mark("attn_hop0_s" if step == 0 else "attn_hop1_s")
                key = kv_bufs[cur][0, ..., :remote_used, :, :]
                value = kv_bufs[cur][1, ..., :remote_used, :, :]
                if q.ndim == 3:
                    step_out, step_lse = attn_impl.forward_ring_kv_chunk(q, key, value)
                else:
                    step_out, step_lse, *_ = attn_impl.forward(
                        q, key, value, attn_metadata=None, return_softmax_lse=True
                    )
                out_acc, lse_acc = usp_mod._ring_merge_attention(out_acc, lse_acc, step_out, step_lse)
                if _p:
                    _p.mark("attn_hop0_e" if step == 0 else "attn_hop1_e")

            if shm_pending:
                if _p:
                    _p.mark("attn_shm_wait_s")
                shm_ring.wait_exchange()
                if _p:
                    _p.mark("attn_shm_wait_e")
                shm_pending = False
                cur = nxt
        return out_acc.to(q.dtype)

    patched_ring_varlen._ziph3_shm_patched = True
    usp_mod._ring_attention_varlen = patched_ring_varlen
    # Also update reference in minimax_h3 if already imported!
    m_h3 = sys.modules.get("sglang.multimodal_gen.runtime.models.dits.minimax_h3")
    if m_h3 is not None and hasattr(m_h3, "_ring_attention_varlen"):
        m_h3._ring_attention_varlen = patched_ring_varlen
    _log("hooked usp._ring_attention_varlen with ZipPipe-SHM full-duplex DMA ring (18 GB/s, bit-exact)")


def _install_mlp_fused_swiglu(m=None) -> None:
    """Fuse MiniMaxH3MLP's `_silu_mul(hidden) -> fc2` into a single SwiGLU+Quant/ColMax+GEMM op."""
    import torch
    if m is None:
        from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as m
    cls = m.MiniMaxH3MLP
    if getattr(cls.forward, "_ziph3_swiglu_patched", False):
        return
    orig_fwd = cls.forward

    def patched_mlp_fwd(self, x: torch.Tensor) -> torch.Tensor:
        from ziph3_zipmp_v3 import has_active_dynamic_lora, unwrap_base_linear
        fc2 = self.fc2
        base_fc2 = unwrap_base_linear(fc2)
        meta = getattr(base_fc2, "_ziptc_meta", None)
        if meta is None or not x.is_cuda or x.dtype != torch.bfloat16:
            return orig_fwd(self, x)
        N, K, bk, ko, role = meta
        if bk == -4:
            return orig_fwd(self, x)
        if has_active_dynamic_lora(fc2):
            # Gate 3A fix: NEVER call self.fc1(x) twice when M > m_chunk (1G M=32640)!
            # Chunk SwiGLU + colmax + fc2(with fused LoRA!) over m_chunk to save 24.0 ms/L AND 1.74 GiB VRAM!
            if bk == 128 and ko > 0:
                from ziptc.runtime import get_arena, get_re
                hidden, _ = self.fc1(x)
                orig_sh = hidden.shape
                gu2 = hidden.reshape(-1, 2 * K)
                if not gu2.is_contiguous():
                    gu2 = gu2.contiguous()
                M = int(gu2.size(0))
                m_chunk = int(os.environ.get("ZIPH3_M_CHUNK", "16384"))
                dev_idx = gu2.device.index if gu2.device.index is not None else 0
                mc_buf = min(M, m_chunk)
                need = mc_buf * K
                ab = _BK_SWIGLU_ACT_BUF.get(dev_idx)
                if ab is None or ab.numel() < need:
                    ab = torch.empty((need,), device=gu2.device, dtype=torch.bfloat16)
                    _BK_SWIGLU_ACT_BUF[dev_idx] = ab
                if M <= m_chunk:
                    act = ab[:need].view(M, K)
                    ws = get_arena(gu2.device).slice_ws(M, N, K, 128, ko)
                    gate, up = gu2.chunk(2, dim=-1)
                    get_re().fused_swiglu_colmax_into(gate, up, act, ws[2])
                    del hidden, gu2, gate, up
                    _PRECOMP_COLMAX["fc2"] = True
                    try:
                        out, _ = fc2(act.view(*orig_sh[:-1], K))
                    finally:
                        _PRECOMP_COLMAX["fc2"] = False
                    return out
                out = torch.empty((M, N), device=gu2.device, dtype=torch.bfloat16)
                re = get_re()
                arena = get_arena(gu2.device)
                for s in range(0, M, m_chunk):
                    e = min(M, s + m_chunk)
                    mc = e - s
                    act = ab[: mc * K].view(mc, K)
                    ws = arena.slice_ws(mc, N, K, 128, ko)
                    gate, up = gu2[s:e].chunk(2, dim=-1)
                    re.fused_swiglu_colmax_into(gate, up, act, ws[2])
                    _PRECOMP_COLMAX["fc2"] = True
                    try:
                        oc, _ = fc2(act)
                    finally:
                        _PRECOMP_COLMAX["fc2"] = False
                    out[s:e].copy_(oc)
                del hidden, gu2
                return out.view(*orig_sh[:-1], N)
            elif bk in (-128, -1) and ko > 0:
                from ziph3_zipmp_v3 import get_zipmp_gemm_arena, get_zipmp_gemm_mod
                hidden, _ = self.fc1(x)
                orig_sh = hidden.shape
                gu2 = hidden.reshape(-1, 2 * K)
                if not gu2.is_contiguous():
                    gu2 = gu2.contiguous()
                M = int(gu2.size(0))
                m_chunk = int(os.environ.get("ZIPH3_M_CHUNK", "16384"))
                arena = get_zipmp_gemm_arena(gu2.device)
                zmod = get_zipmp_gemm_mod()
                if M <= m_chunk:
                    act = arena.ensure_act(M * K).view(M, K)
                    zmod.fused_swiglu_colmax_into(gu2, act, arena.col_max[:K])
                    del hidden, gu2
                    _PRECOMP_COLMAX["fc2"] = True
                    try:
                        out, _ = fc2(act.view(*orig_sh[:-1], K))
                    finally:
                        _PRECOMP_COLMAX["fc2"] = False
                    return out
                out = torch.empty((M, N), device=gu2.device, dtype=torch.bfloat16)
                for s in range(0, M, m_chunk):
                    e = min(M, s + m_chunk)
                    mc = e - s
                    act = arena.ensure_act(mc * K).view(mc, K)
                    zmod.fused_swiglu_colmax_into(gu2[s:e], act, arena.col_max[:K])
                    _PRECOMP_COLMAX["fc2"] = True
                    try:
                        oc, _ = fc2(act)
                    finally:
                        _PRECOMP_COLMAX["fc2"] = False
                    out[s:e].copy_(oc)
                del hidden, gu2
                return out.view(*orig_sh[:-1], N)
            return orig_fwd(self, x)
        hidden, _ = self.fc1(x)
        m_chunk = int(os.environ.get("ZIPH3_M_CHUNK", "16384"))
        if not torch.compiler.is_compiling():
            from ziph3_profiler import PROF
            prof_on = PROF.active
            if prof_on:
                PROF.mark("gemm_fc2_s")
        else:
            prof_on = False
        if bk in (-16, -128, -1):
            from ziph3_zipmp_v3 import zipmp_v3_fused_swiglu_linear
            out = zipmp_v3_fused_swiglu_linear(hidden, base_fc2.weight, base_fc2.ziptc_sw, N, K, bk, ko, m_chunk)
        elif bk == 0:
            out = torch.ops.ziph3.perrow_swiglu_linear(hidden, base_fc2.weight, base_fc2.ziptc_sw, N, K, ko, m_chunk)
        else:
            out = torch.ops.ziph3.bk_swiglu_linear(hidden, base_fc2.weight, base_fc2.ziptc_sw, N, K, bk, ko, m_chunk)
        if prof_on:
            from ziph3_profiler import PROF
            PROF.mark("gemm_fc2_e")
        return out

    patched_mlp_fwd._ziph3_swiglu_patched = True
    cls.forward = patched_mlp_fwd
    _log("hooked MiniMaxH3MLP.forward for fused SwiGLU+fc2 (PerRow & Bk)")


def _install_fused_dit_block(m=None) -> None:
    """Fuse MiniMaxH3DiTBlock's norm1+AdaLN+colmax and gate1+norm2+AdaLN+colmax/quant (zero accuracy loss!)."""
    import torch
    if m is None:
        from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as m
    blk_cls = m.MiniMaxH3DiTBlock
    if getattr(blk_cls.forward, "_ziph3_fused_blk_patched", False):
        return
    orig_blk_fwd = blk_cls.forward
    _blk_counter = {"n": 0}

    def fused_blk_fwd(
        self,
        x: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        combined_indices: torch.Tensor,
        rope_cache,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host=None,
        max_seqlen: int,
        subblock_sparse_query_block_mask=None,
        ulysses_active: bool = False,
        ring_active: bool = False,
        adaln_params=None,
    ) -> torch.Tensor:
        is_comp = torch.compiler.is_compiling()
        bidx = getattr(self, "_ziph3_blk_idx", None)
        lidx = bidx if bidx is not None else _STEP_STATE["layer_idx"]
        _STEP_STATE["layer_idx"] = lidx
        adaln_all = _STEP_STATE.get("adaln_all")
        if bidx is not None and adaln_all is not None and getattr(self, "preserve_input_for_cache_dit", False):
            # Fix upstream SGLang Cache-DiT + --adaln-cache indexing bug (CachedBlocks passes block 0's adaln_params to all blocks!)
            adaln_params = adaln_all[bidx]
        prof_on = False
        if not is_comp and os.environ.get("ZIPH3_PROFILE", "0") == "1":
            from ziph3_profiler import PROF
            if PROF.active:
                prof_on = True
                PROF.begin_block(lidx)

        try:
            from ziph3_zipmp_v3 import has_active_dynamic_lora, unwrap_base_linear
            base_qkv = unwrap_base_linear(self.attn.qkv_proj)
            base_fc1 = unwrap_base_linear(self.mlp.fc1)
            base_fc2 = unwrap_base_linear(self.mlp.fc2)
            qkv_meta = getattr(base_qkv, "_ziptc_meta", None)
            fc1_meta = getattr(base_fc1, "_ziptc_meta", None)
            fc2_meta = getattr(base_fc2, "_ziptc_meta", None)
            qkv_lora = has_active_dynamic_lora(self.attn.qkv_proj)
            fc1_lora = has_active_dynamic_lora(self.mlp.fc1)
            fc2_lora = has_active_dynamic_lora(self.mlp.fc2)
            m_chunk = int(os.environ.get("ZIPH3_M_CHUNK", "16384"))
            can_fuse = (
                not is_comp
                and os.environ.get("ZIPH3_FUSED_DIT_BLOCK", "1") == "1"
                and qkv_meta is not None
                and fc1_meta is not None
                and fc2_meta is not None
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and x.ndim == 2
                and x.is_contiguous()
                and x.shape[1] <= 8192
                and x.shape[0] >= 256
            )
            if not can_fuse:
                return orig_blk_fwd(
                    self, x, adaln_input=adaln_input, combined_indices=combined_indices,
                    rope_cache=rope_cache, cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host,
                    max_seqlen=max_seqlen, subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
                    ulysses_active=ulysses_active, ring_active=ring_active, adaln_params=adaln_params,
                )
            if self.preserve_input_for_cache_dit:
                # Preserve original input reference for Cache-DiT residual diff while keeping fused kernels active!
                x = x.clone()

            if adaln_params is None:
                if self.adaln_proj is None:
                    raise ValueError("MiniMax H3 AdaLN cache parameters are required")
                adaln_params = self.adaln_proj(adaln_input)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = adaln_params

            from ziph3_dit_fused import get_dit_fused_mod, get_h_buf
            df = get_dit_fused_mod()
            M, K = int(x.shape[0]), int(x.shape[1])
            single_chunk = (M <= m_chunk)
            h_buf = get_h_buf(x.device, M, K)

            # 1. Fused norm1 + AdaLN + (direct Bk=128 Quant OR optional qkv col_max when single_chunk)!
            eps1 = self.norm1.eps if self.norm1.eps is not None else torch.finfo(x.dtype).eps
            N_qkv, K_qkv, bk_qkv, ko_qkv, _ = qkv_meta
            if single_chunk and (not qkv_lora) and bk_qkv == 128 and ko_qkv == 0 and K_qkv == K:
                from ziptc.runtime import get_arena
                ws_qkv = get_arena(x.device).slice_ws(M, N_qkv, K_qkv, 128, 0)
                df.fused_rmsnorm_adaln_bk128_quant_into(
                    x, self.norm1.weight, shift_msa, scale_msa, combined_indices, eps1, ws_qkv[0], ws_qkv[1]
                )
                _PREQUANT_QKV["ws"] = ws_qkv
                try:
                    h_attn = self.attn(
                        x, x_prequant=None, rope_cache=rope_cache,
                        cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                        subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
                        ulysses_active=ulysses_active, ring_active=ring_active,
                    )
                finally:
                    _PREQUANT_QKV["ws"] = None
            else:
                cm_qkv = None
                if single_chunk and ko_qkv > 0 and K_qkv == K:
                    if bk_qkv in (-128, -1):
                        from ziph3_zipmp_v3 import get_zipmp_gemm_arena
                        cm_qkv = get_zipmp_gemm_arena(x.device).col_max[:K]
                    elif bk_qkv == 0:
                        from ziph3_perrow import get_perrow_arena
                        cm_qkv = get_perrow_arena(x.device).col_max[:K]
                    elif bk_qkv > 0:
                        from ziptc.runtime import get_arena
                        cm_qkv = get_arena(x.device).slice_ws(M, N_qkv, K_qkv, bk_qkv, ko_qkv)[2]
                df.fused_rmsnorm_adaln_into(x, self.norm1.weight, shift_msa, scale_msa, combined_indices, eps1, h_buf, cm_qkv)
                _PRECOMP_COLMAX["qkv"] = (cm_qkv is not None)
                try:
                    h_attn = self.attn(
                        h_buf, x_prequant=None, rope_cache=rope_cache,
                        cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                        subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
                        ulysses_active=ulysses_active, ring_active=ring_active,
                    )
                finally:
                    _PRECOMP_COLMAX["qkv"] = False

            # 2. Fused gate1 + norm2 + AdaLN + (fc1 direct PerRow Quant when single_chunk & no LoRA, else h_buf + optional col_max!)
            eps2 = self.norm2.eps if self.norm2.eps is not None else torch.finfo(x.dtype).eps
            N_fc1, K_fc1, bk_fc1, ko_fc1, _ = fc1_meta
            N_fc2, K_fc2, bk_fc2, ko_fc2, _ = fc2_meta
            if single_chunk and (not fc1_lora) and bk_fc1 in (-1, 0) and ko_fc1 == 0 and K_fc1 == K:
                if bk_fc1 == -1:
                    from ziph3_zipmp_v3 import get_zipmp_gemm_arena, zipmp_v3_prequant_perrow_linear, zipmp_v3_fused_swiglu_linear
                    za = get_zipmp_gemm_arena(x.device)
                    qx1 = za.ensure_qx(M * K).view(M, K)
                    sx1 = za.ensure_sx(M)
                    df.fused_gate_rmsnorm_adaln_perrow_quant_into(
                        x, h_attn, gate_msa, self.norm2.weight, shift_mlp, scale_mlp,
                        combined_indices, eps2, qx1, sx1, True,
                    )
                    if prof_on:
                        from ziph3_profiler import PROF
                        PROF.mark("gemm_fc1_s")
                    hidden = zipmp_v3_prequant_perrow_linear(qx1, sx1, base_fc1.weight, base_fc1.ziptc_sw, N_fc1, K_fc1)
                    if prof_on:
                        from ziph3_profiler import PROF
                        PROF.mark("gemm_fc1_e")
                        PROF.mark("gemm_fc2_s")
                    if (not fc2_lora) and bk_fc2 in (-16, -128, -1):
                        h_mlp = zipmp_v3_fused_swiglu_linear(hidden, base_fc2.weight, base_fc2.ziptc_sw, N_fc2, K_fc2, bk_fc2, ko_fc2, m_chunk)
                    else:
                        h_mlp, _ = self.mlp.fc2(m._silu_mul(hidden))
                    if prof_on:
                        from ziph3_profiler import PROF
                        PROF.mark("gemm_fc2_e")
                else:
                    from ziph3_perrow import get_perrow_arena, perrow_prequant_linear_fast
                    pa = get_perrow_arena(x.device)
                    pa.ensure_qx(M * K)
                    pa.ensure_sx(M)
                    qx1 = pa.qx[: M * K].view(M, K)
                    sx1 = pa.sx[:M]
                    df.fused_gate_rmsnorm_adaln_perrow_quant_into(
                        x, h_attn, gate_msa, self.norm2.weight, shift_mlp, scale_mlp,
                        combined_indices, eps2, qx1, sx1, True,
                    )
                    if prof_on:
                        from ziph3_profiler import PROF
                        PROF.mark("gemm_fc1_s")
                    hidden = perrow_prequant_linear_fast(qx1, sx1, base_fc1.weight, base_fc1.ziptc_sw, N_fc1, K_fc1)
                    if prof_on:
                        from ziph3_profiler import PROF
                        PROF.mark("gemm_fc1_e")
                        PROF.mark("gemm_fc2_s")
                    if (not fc2_lora) and bk_fc2 == 0:
                        h_mlp = torch.ops.ziph3.perrow_swiglu_linear(hidden, base_fc2.weight, base_fc2.ziptc_sw, N_fc2, K_fc2, ko_fc2, m_chunk)
                    elif (not fc2_lora) and bk_fc2 > 0:
                        h_mlp = torch.ops.ziph3.bk_swiglu_linear(hidden, base_fc2.weight, base_fc2.ziptc_sw, N_fc2, K_fc2, bk_fc2, ko_fc2, m_chunk)
                    else:
                        h_mlp, _ = self.mlp.fc2(m._silu_mul(hidden))
                    if prof_on:
                        from ziph3_profiler import PROF
                        PROF.mark("gemm_fc2_e")
            else:
                cm_fc1 = None
                if single_chunk and ko_fc1 > 0 and K_fc1 == K:
                    if bk_fc1 in (-128, -1):
                        from ziph3_zipmp_v3 import get_zipmp_gemm_arena
                        cm_fc1 = get_zipmp_gemm_arena(x.device).col_max[:K]
                    elif bk_fc1 == 0:
                        from ziph3_perrow import get_perrow_arena
                        cm_fc1 = get_perrow_arena(x.device).col_max[:K]
                    elif bk_fc1 > 0:
                        from ziptc.runtime import get_arena
                        cm_fc1 = get_arena(x.device).slice_ws(M, N_fc1, K_fc1, bk_fc1, ko_fc1)[2]
                df.fused_gate_rmsnorm_adaln_into(
                    x, h_attn, gate_msa, self.norm2.weight, shift_mlp, scale_mlp,
                    combined_indices, eps2, h_buf, cm_fc1, True,
                )
                _PRECOMP_COLMAX["fc1"] = (cm_fc1 is not None)
                try:
                    h_mlp = self.mlp(h_buf)
                finally:
                    _PRECOMP_COLMAX["fc1"] = False

            return m._modulate_gate(x, gate_mlp, h_mlp, combined_indices, dtype=m._BF16_DTYPE)
        finally:
            _STEP_STATE["layer_idx"] = lidx + 1
            if prof_on:
                from ziph3_profiler import PROF
                PROF.end_block()

    fused_blk_fwd._ziph3_fused_blk_patched = True
    blk_cls.forward = fused_blk_fwd
    _log("hooked MiniMaxH3DiTBlock.forward for zero-loss fused norm1/gate1+norm2+AdaLN+colmax/quant")


def _prewarm_kernels(gemm_mode: str, attn_mode: str, ring_v3: bool) -> None:
    """Pre-load compiled CUDA extensions & arenas before DenoisingStage to slash Step 0 warmup."""
    try:
        dev = _get_ziptc_device()
        is_v4pp = attn_mode.startswith("v4pp") or attn_mode.startswith("sla_v4pp")
        if gemm_mode.startswith("zipmp_v3"):
            from ziph3_perrow import get_perrow_mod, get_perrow_arena, register_perrow_ops
            get_perrow_mod()
            get_perrow_arena(dev)
            register_perrow_ops()
            from ziptc.runtime import get_re, get_arena
            get_re()
            get_arena(dev)
            from ziph3_zipmp_v3 import get_zipscale_fp16_mod
            if gemm_mode in ("zipmp_v3_bal", "zipmp_v3_ultrafid", "zipmp_v3_all_bk128", "zipmp_v3_fid"):
                get_zipscale_fp16_mod()
            if os.environ.get("ZIPH3_FUSED_LORA", "0") == "1":
                from ziph3_zipmp_v3 import get_zipmp_v4_lora_mod
                get_zipmp_v4_lora_mod()
            from ziph3_dit_fused import get_dit_fused_mod
            get_dit_fused_mod()
        else:
            if gemm_mode.startswith("int4"):
                from ziph3_int4 import get_int4_gemm_mod, get_int4_arena
                get_int4_gemm_mod()
                get_int4_arena(dev)
            if gemm_mode.startswith("perrow") or gemm_mode.startswith("int4"):
                from ziph3_perrow import get_perrow_mod, get_perrow_arena
                get_perrow_mod()
                get_perrow_arena(dev)
            if gemm_mode not in ("", "off", "0", "none"):
                from ziptc.runtime import get_re, get_arena
                get_re()
                get_arena(dev)
                from ziph3_dit_fused import get_dit_fused_mod
                get_dit_fused_mod()
        if is_v4pp:
            from ziph3_zipmp_v3 import get_zipmp_attn_mod
            get_zipmp_attn_mod()
        elif attn_mode.startswith("v5_int4"):
            from ziph3_ring_attn_v5 import get_ring_v5_mod
            get_ring_v5_mod()
        elif attn_mode not in ("", "off", "0", "none", "sage"):
            from ziptc.runtime import get_a3
            get_a3()
        if ring_v3 and not is_v4pp:
            from ziph3_ring_attn import get_ring_v3_mod
            get_ring_v3_mod()
        if os.environ.get("ZIPH3_SHM_RING", "0") == "1" or ring_v3 or is_v4pp:
            from zippipe_shm import get_shm_ring_mod, get_shm_ring
            get_shm_ring_mod()
            try:
                from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ring_ctx, get_sp_group
                rws, rrk = get_ring_ctx()
                if rws == 2:
                    get_shm_ring(get_sp_group().ring_group, rrk, slot_bytes=512 * 1024 * 1024, num_chunks=8)
            except Exception as exc:
                _log(f"shm ring prewarm note: {exc}")
    except Exception as exc:
        _log(f"kernel prewarm note: {exc}")


def _install_offload_hook(lo=None) -> None:
    gemm_mode = os.environ.get("ZIPH3_GEMM", "off").strip().lower()
    attn_mode = os.environ.get("ZIPH3_ATTN", "off").strip().lower()
    ring_v3 = os.environ.get("ZIPH3_RING_V3", "0") == "1"
    shm_ring = os.environ.get("ZIPH3_SHM_RING", "0") == "1"
    zf_te = os.environ.get("ZIPH3_ZIPFLOAT_TE", "0") == "1"
    te_mode = os.environ.get("ZIPH3_TE_MODE", "off").strip().lower()
    if gemm_mode in ("", "off", "0", "none") and attn_mode in ("", "off", "0", "none") and not zf_te and te_mode in ("", "off", "0", "none") and not ring_v3 and not shm_ring:
        return
    if lo is None:
        import sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload as lo
    mixin = lo.LayerwiseOffloadableModuleMixin
    if getattr(mixin.configure_layerwise_offload, "_ziph3_offload_patched", False):
        return
    orig_cfg = mixin.configure_layerwise_offload

    def patched_cfg(self, server_args, *, pin_budget=None, component_name=None):
        cname = component_name or type(self).__name__
        is_dit = "DiT" in type(self).__name__ or cname in ("transformer", "dit", "video_dit")
        is_te = cname == "text_encoder" or "Encoder" in type(self).__name__
        if is_dit:
            # Stamp true layer index 0..49 on each DiT block & hook adaln_cache.block_all BEFORE Cache-DiT wraps blocks!
            if hasattr(self, "blocks") and self.blocks is not None:
                for _bi, _blk in enumerate(self.blocks):
                    _blk._ziph3_blk_idx = _bi
            _ac = getattr(self, "adaln_cache", None)
            if _ac is not None and not getattr(_ac.block_all, "_ziph3_ac_patched", False):
                _orig_ba = _ac.block_all

                def _wrapped_ba(*a, **kw):
                    _out = _orig_ba(*a, **kw)
                    _STEP_STATE["adaln_all"] = _out
                    return _out

                _wrapped_ba._ziph3_ac_patched = True
                _ac.block_all = _wrapped_ba
                _log("hooked adaln_cache.block_all for Cache-DiT per-block AdaLN routing")
            _prewarm_kernels(gemm_mode, attn_mode, ring_v3)
            if gemm_mode not in ("", "off", "0", "none"):
                _quantize_dit_module_online(self, gemm_mode)
        if is_te and te_mode in ("int8", "int4"):
            _quantize_te_online(self, te_mode)
        res = orig_cfg(self, server_args, pin_budget=pin_budget, component_name=component_name)
        if is_dit and (ring_v3 or attn_mode.startswith(("v4pp", "sla_v4pp"))) and os.environ.get("ZIPH3_PCIE_TDM", "1") == "1":
            # Tag DiT offload managers for PCIe TDM deferral (prevents H2D collision with ZipPipe-SHM!)
            mgr_cls = lo.LayerwiseOffloadManager
            if _TDM_STATE["orig_prefetch"] is None:
                orig_pf = mgr_cls.prefetch_layer
                _TDM_STATE["orig_prefetch"] = orig_pf

                def tdm_prefetch_layer(mgr_self, layer_idx: int, non_blocking: bool = True) -> None:
                    if non_blocking and _TDM_STATE["active"] and getattr(mgr_self, "_ziph3_tdm_dit", False):
                        if layer_idx not in mgr_self._gpu_layers:
                            _TDM_STATE["pending"].append((mgr_self, layer_idx))
                            _TDM_STATE["deferred"] += 1
                            return
                    return orig_pf(mgr_self, layer_idx, non_blocking=non_blocking)

                mgr_cls.prefetch_layer = tdm_prefetch_layer
                _log("enabled PCIe TDM scheduling between ZipPipe-SHM and DiT layerwise offload prefetch")
            for mgr in getattr(self, "layerwise_offload_managers", []) or []:
                mgr._ziph3_tdm_dit = True
        if is_te and zf_te:
            _attach_zipfloat_te(self, cname)
        return res

    patched_cfg._ziph3_offload_patched = True
    mixin.configure_layerwise_offload = patched_cfg
    _log("hooked LayerwiseOffloadableModuleMixin.configure_layerwise_offload")


def _install_bf16_prof_and_dump(m=None) -> None:
    """Zero-overhead pure-BF16 per-layer CUDA Event profiling & real H3 L0/L12/L25/L38/L49 tensor capture."""
    import torch
    if m is None:
        from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as m

    dump_dir = os.environ.get("ZIPH3_DUMP_TENSORS_DIR", "").strip()
    prof_en = os.environ.get("ZIPH3_PROFILE", "0") == "1"
    if not dump_dir and not prof_en:
        return
    if getattr(m, "_ziph3_bf16_prof_installed", False):
        return
    m._ziph3_bf16_prof_installed = True

    dump_layers = {0, 12, 25, 38, 49}
    dump_step = int(os.environ.get("ZIPH3_DUMP_STEP", "1"))
    dumped_layers: set[int] = set()
    layer_cache: dict[int, dict] = {}
    if dump_dir:
        Path(dump_dir).mkdir(parents=True, exist_ok=True)

    def _is_rank0() -> bool:
        try:
            if torch.distributed.is_initialized():
                return torch.distributed.get_rank() == 0
        except Exception:
            pass
        return os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")) == "0"

    # Hook attention core for ring_attn_s/e AND post-RoPE Q,K,V capture!
    orig_core = m._minimax_h3_attention_core_impl
    if not getattr(orig_core, "_ziph3_bf16_core_wrapped", False):
        def wrapped_core(attention, q, k, v, *args, **kwargs):
            lidx = _STEP_STATE["layer_idx"]
            sidx = _STEP_STATE["step_idx"]
            if dump_dir and _is_rank0() and sidx == dump_step and lidx in dump_layers and lidx not in dumped_layers:
                if q.ndim == 3 and q.shape[0] >= 1024:
                    layer_cache.setdefault(lidx, {}).update({
                        "q": q.detach().to(torch.bfloat16).cpu(),
                        "k": k.detach().to(torch.bfloat16).cpu(),
                        "v": v.detach().to(torch.bfloat16).cpu(),
                    })
            _p = None
            if prof_en:
                from ziph3_profiler import PROF
                if PROF.active:
                    _p = PROF
                    _p.mark("ring_attn_s")
            out = orig_core(attention, q, k, v, *args, **kwargs)
            if _p:
                _p.mark("ring_attn_e")
            return out
        wrapped_core._ziph3_bf16_core_wrapped = True
        m._minimax_h3_attention_core_impl = wrapped_core

    # Hook MiniMaxH3Attention.forward & MiniMaxH3MLP.forward to mark 4x GEMMs and capture inputs/weights!
    attn_cls = m.MiniMaxH3Attention
    if not getattr(attn_cls.forward, "_ziph3_bf16_attn_wrapped", False):
        orig_af = attn_cls.forward
        def wrapped_af(self, x, *args, **kwargs):
            lidx = _STEP_STATE["layer_idx"]
            sidx = _STEP_STATE["step_idx"]
            do_dump = bool(dump_dir and _is_rank0() and sidx == dump_step and lidx in dump_layers and lidx not in dumped_layers and x.shape[0] >= 1024)
            _p = None
            if prof_en:
                from ziph3_profiler import PROF
                if PROF.active:
                    _p = PROF
            if not _p and not do_dump:
                return orig_af(self, x, *args, **kwargs)
            # Wrap qkv_proj and out_proj temporarily for this call only
            orig_qkv = self.qkv_proj.forward
            orig_out = self.out_proj.forward
            def _qkv_f(inp, *a, **kw):
                if do_dump:
                    layer_cache.setdefault(lidx, {})["x_qkv"] = inp.detach().to(torch.bfloat16).cpu()
                    layer_cache[lidx]["w_qkv"] = self.qkv_proj.weight.detach().to(torch.bfloat16).cpu()
                if _p: _p.mark("gemm_qkv_s")
                r = orig_qkv(inp, *a, **kw)
                if _p: _p.mark("gemm_qkv_e")
                return r
            def _out_f(inp, *a, **kw):
                if do_dump:
                    layer_cache.setdefault(lidx, {})["x_out"] = inp.detach().to(torch.bfloat16).cpu()
                    layer_cache[lidx]["w_out"] = self.out_proj.weight.detach().to(torch.bfloat16).cpu()
                if _p: _p.mark("gemm_out_s")
                r = orig_out(inp, *a, **kw)
                if _p: _p.mark("gemm_out_e")
                return r
            self.qkv_proj.forward = _qkv_f
            self.out_proj.forward = _out_f
            try:
                return orig_af(self, x, *args, **kwargs)
            finally:
                self.qkv_proj.forward = orig_qkv
                self.out_proj.forward = orig_out
        wrapped_af._ziph3_bf16_attn_wrapped = True
        attn_cls.forward = wrapped_af

    mlp_cls = m.MiniMaxH3MLP
    if not getattr(mlp_cls.forward, "_ziph3_bf16_mlp_wrapped", False):
        orig_mf = mlp_cls.forward
        def wrapped_mf(self, x, *args, **kwargs):
            lidx = _STEP_STATE["layer_idx"]
            sidx = _STEP_STATE["step_idx"]
            do_dump = bool(dump_dir and _is_rank0() and sidx == dump_step and lidx in dump_layers and lidx not in dumped_layers and x.shape[0] >= 1024)
            _p = None
            if prof_en:
                from ziph3_profiler import PROF
                if PROF.active:
                    _p = PROF
            if not _p and not do_dump:
                return orig_mf(self, x, *args, **kwargs)
            orig_fc1 = self.fc1.forward
            orig_fc2 = self.fc2.forward
            def _fc1_f(inp, *a, **kw):
                if do_dump:
                    layer_cache.setdefault(lidx, {})["x_fc1"] = inp.detach().to(torch.bfloat16).cpu()
                    layer_cache[lidx]["w_fc1"] = self.fc1.weight.detach().to(torch.bfloat16).cpu()
                if _p: _p.mark("gemm_fc1_s")
                r = orig_fc1(inp, *a, **kw)
                if _p: _p.mark("gemm_fc1_e")
                return r
            def _fc2_f(inp, *a, **kw):
                if do_dump:
                    layer_cache.setdefault(lidx, {})["x_fc2"] = inp.detach().to(torch.bfloat16).cpu()
                    layer_cache[lidx]["w_fc2"] = self.fc2.weight.detach().to(torch.bfloat16).cpu()
                if _p: _p.mark("gemm_fc2_s")
                r = orig_fc2(inp, *a, **kw)
                if _p: _p.mark("gemm_fc2_e")
                return r
            self.fc1.forward = _fc1_f
            self.fc2.forward = _fc2_f
            try:
                out = orig_mf(self, x, *args, **kwargs)
            finally:
                self.fc1.forward = orig_fc1
                self.fc2.forward = orig_fc2
            if do_dump and lidx in layer_cache:
                p_out = Path(dump_dir) / f"layer_{lidx:02d}.pt"
                torch.save(layer_cache.pop(lidx), str(p_out))
                dumped_layers.add(lidx)
                _log(f"dumped real H3 tensors for layer {lidx} -> {p_out}")
            return out
        wrapped_mf._ziph3_bf16_mlp_wrapped = True
        mlp_cls.forward = wrapped_mf
    _log(f"installed pure-BF16 profiler/tensor-dumper (prof={prof_en}, dump_dir={dump_dir or 'off'})")


def _install_vae_dumper(vae_mod=None) -> None:
    """Capture representative Video VAE ViT linear layer input/weight/bias shapes & real tensors for Phase 1 probe."""
    dump_dir = os.environ.get("ZIPH3_DUMP_TENSORS_DIR", "").strip()
    if not dump_dir:
        return
    import torch
    import torch.nn as nn
    if vae_mod is None:
        from sglang.multimodal_gen.runtime.models.vaes import minimax_h3 as vae_mod
    cls = vae_mod.MiniMaxH3VideoVAE
    if getattr(cls.decode, "_ziph3_vae_dump_patched", False):
        return
    orig_dec = cls.decode
    dumped = {"done": False}

    def wrapped_dec(self, z, *args, **kwargs):
        if not dumped["done"]:
            dumped["done"] = True
            shapes = []
            samples = {}
            hooks = []
            for name, sub in self.decoder.named_modules():
                if isinstance(sub, nn.Linear) and sub.weight.ndim == 2:
                    N, K = int(sub.weight.shape[0]), int(sub.weight.shape[1])
                    shapes.append((name, N, K, str(sub.weight.dtype)))
                    if len(samples) < 4 and N >= 1024 and K >= 1024 and (N % 128 == 0) and (K % 128 == 0):
                        def _make_h(nm, mod):
                            def _h(_m, inp, _out):
                                if nm not in samples and inp and isinstance(inp[0], torch.Tensor):
                                    x0 = inp[0].detach().cpu()
                                    samples[nm] = {
                                        "x_shape": list(x0.shape),
                                        "x_sample": x0.reshape(-1, x0.shape[-1])[:min(8192, x0.numel() // x0.shape[-1])].clone(),
                                        "w": mod.weight.detach().cpu(),
                                        "b": mod.bias.detach().cpu() if mod.bias is not None else None,
                                    }
                            return _h
                        hooks.append(sub.register_forward_hook(_make_h(name, sub)))
            try:
                out = orig_dec(self, z, *args, **kwargs)
            finally:
                for h in hooks:
                    h.remove()
            Path(dump_dir).mkdir(parents=True, exist_ok=True)
            torch.save({"linear_shapes": shapes, "samples": samples}, str(Path(dump_dir) / "vae_linear_samples.pt"))
            _log(f"dumped Video VAE linear shapes ({len(shapes)} linears, {len(samples)} tensor samples) -> {dump_dir}/vae_linear_samples.pt")
            return out
        return orig_dec(self, z, *args, **kwargs)

    wrapped_dec._ziph3_vae_dump_patched = True
    cls.decode = wrapped_dec


def on_module_loaded(tag: str, module) -> None:
    """Lazy hook invoked by sitecustomize MetaPathFinder AFTER SGLang platform init."""
    gemm_mode = os.environ.get("ZIPH3_GEMM", "off").strip().lower()
    attn_mode = os.environ.get("ZIPH3_ATTN", "off").strip().lower()
    anchor_steps = int(os.environ.get("ZIPH3_ATTN_ANCHOR", "0"))
    vae_raw = os.environ.get("ZIPH3_VAE", "0").strip().lower()
    vae_on = vae_raw not in ("", "0", "off", "false", "none")
    vae_zs16 = vae_raw in ("2", "zipscale", "zipscale_fp16", "zs16")
    vae_raw_c16f = vae_raw in ("3", "raw_c16f", "c16f")
    te_mode = os.environ.get("ZIPH3_TE_MODE", "off").strip().lower()
    ring_v3 = os.environ.get("ZIPH3_RING_V3", "0") == "1"
    shm_ring = os.environ.get("ZIPH3_SHM_RING", "0") == "1"
    prof_on = os.environ.get("ZIPH3_PROFILE", "0") == "1"
    dump_on = bool(os.environ.get("ZIPH3_DUMP_TENSORS_DIR", "").strip())

    if tag == "linear" and (gemm_mode not in ("", "off", "0", "none") or te_mode in ("int8", "int4")):
        _install_gemm_hook(gemm_mode if gemm_mode not in ("", "off", "0", "none") else "te_only", sgl_linear=module)
    elif tag == "te_encoder":
        _install_te_dump_hook(te_mod=module)
    elif tag == "lora_linear" and gemm_mode not in ("", "off", "0", "none") and os.environ.get("ZIPH3_FAST_LORA", "1") == "1":
        from ziph3_zipmp_v3 import install_fast_inplace_lora_hook
        install_fast_inplace_lora_hook(lora_mod=module)
    elif tag == "usp" and shm_ring:
        _install_shm_ring_hook(usp_mod=module)
    elif tag == "minimax_h3":
        if shm_ring:
            _install_shm_ring_hook()
        if gemm_mode not in ("", "off", "0", "none") and os.environ.get("ZIPH3_FUSED_SWIGLU", "1") == "1":
            _install_mlp_fused_swiglu(m=module)
            _install_fused_dit_block(m=module)
        if attn_mode not in ("", "off", "0", "none") or ring_v3 or shm_ring or prof_on or dump_on:
            _install_step_tracker(m=module)
        if attn_mode not in ("", "off", "0", "none") or ring_v3:
            _install_attn_hook(attn_mode if attn_mode not in ("", "off", "0", "none") else "v3_bk128", anchor_steps, m=module)
        if gemm_mode in ("", "off", "0", "none") and (prof_on or dump_on):
            _install_bf16_prof_and_dump(m=module)
    elif tag == "minimax_h3_adaln_cache":
        import torch
        orig_all_ranks_min = getattr(module, "_all_ranks_min", None)
        if orig_all_ranks_min is not None and not getattr(orig_all_ranks_min, "_ziph3_patched", False):
            def _patched_all_ranks_min(value: int, *, device: torch.device) -> int:
                if device.type != "cuda" and torch.cuda.is_available():
                    device = torch.device("cuda", torch.cuda.current_device())
                return orig_all_ranks_min(value, device=device)
            _patched_all_ranks_min._ziph3_patched = True
            module._all_ranks_min = _patched_all_ranks_min
            _log("patched minimax_h3_adaln_cache._all_ranks_min for multi-GPU CPU-offload init")
    elif tag == "video_vae":
        if vae_raw_c16f:
            from ziph3_zipmp_v3 import install_vae_raw_c16f
            install_vae_raw_c16f(vae_mod=module)
        elif vae_zs16:
            from ziph3_zipmp_v3 import install_vae_zipscale_fp16
            install_vae_zipscale_fp16(vae_mod=module)
        elif vae_on:
            _install_vae_ziptc(vae_mod=module)
        if dump_on:
            _install_vae_dumper(vae_mod=module)
    elif tag == "layerwise_offload":
        _install_offload_hook(lo=module)


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    gemm_mode = os.environ.get("ZIPH3_GEMM", "off").strip().lower()
    attn_mode = os.environ.get("ZIPH3_ATTN", "off").strip().lower()
    anchor_steps = int(os.environ.get("ZIPH3_ATTN_ANCHOR", "0"))
    vae_on = os.environ.get("ZIPH3_VAE", "0") == "1"
    zf_te = os.environ.get("ZIPH3_ZIPFLOAT_TE", "0") == "1"

    _log(f"install: gemm={gemm_mode}, attn={attn_mode} (anchor={anchor_steps}), vae={vae_on}, zipfloat_te={zf_te}")

    if gemm_mode not in ("", "off", "0", "none"):
        _install_gemm_hook(gemm_mode)

    if attn_mode not in ("", "off", "0", "none") or os.environ.get("ZIPH3_RING_V3", "0") == "1":
        _install_step_tracker()
        _install_attn_hook(attn_mode if attn_mode not in ("", "off", "0", "none") else "v3_bk128", anchor_steps)

    if vae_on:
        _install_vae_ziptc()

    _install_offload_hook()
