"""Unified Multi-Precision Tensor Core Dispatcher for ZipOmni.

Unifies ALL local SM89 Tensor Core and Zip engines behind one clean ``nn.Module`` & attention
dispatch interface without duplicating CUDA sources from ``/data2/koi/infer/ZipInfer/``:

  * **Linear / GEMM Engines**:
      - ``zipfloat``       : 0-bit lossless OS-ZipFloat (11.47 b/w, fused decode GEMV)
      - ``zipscale_fp16``  : 323.6 TF SM89 FP16-acc-FP16 TC + K_chunk=512 FP32 promotion (0-bit mantissa loss)
      - ``zipscale_fp8``   : 391.6 TF SM89 128x128 Block-FP8 FP16-acc TC (448/2^k grid, 0 overflow) + split-K GEMV
      - ``zipmp_4pipe``    : 219.5 TF 4-Pipe (1x INT8 + 2x 2:4 SpINT4 + BF16 outlier peel)
      - ``ziptc_perrow``   : 480 TOPS P6+++ Per-Row INT8 TC + Compact Top-K epilogue
      - ``auto`` / ``ziptc_topk`` / ``ziptc_plain`` : Dual-regime W8A16 decode + Bk128 INT8 TC prefill
      - ``int4_2sfwht``    : 800–918 TOPS 2S-FWHT Per-Row INT4 TC (L0 anchor mandatory!)
  * **Attention Engines**:
      - ``sdpa``           : Exact PyTorch Flash/SDPA
      - ``ziptc_ring``     : V3+++ Continuous-FP32 INT8 Attention (bkq=128, ~400 TF)
      - ``v5_h_int4``      : V5-H Hybrid INT4 QK + INT8 PV Attention (~455 TF)
      - ``v5_full_int4``   : V5-Full U4xS4 INT4 Attention (~571 TF, Smooth-K + Smooth-V)

All JIT builds are strictly redirected to ``/data2/koi/worktrees/zipomni/build/ext_cache`` so the
near-full root filesystem ``/`` is never touched.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from zipomni.config import PrecisionPolicy, ZipOmniConfig
from zipomni.kernels.zip_attn import ZipAttention, zip_attention_bshd
from zipomni.kernels.zip_linear import ZipLinear, resolve_policy
from zipomni.kernels.zipscale_fp8 import (
    ZIPSCALE_FP8_A_MAX_SHIFT5,
    ZIPSCALE_FP8_W_MAX_SHIFT5,
    quantize_weight_block_fp8,
    zipscale_fp8_linear,
)

# Strictly keep all JIT builds off root `/`
_EXT_BUILD_DIR = "/data2/koi/worktrees/zipomni/build/ext_cache"
os.environ.setdefault("ZIPH3_BUILD_DIR", _EXT_BUILD_DIR)
os.environ.setdefault("TORCH_EXTENSIONS_DIR", _EXT_BUILD_DIR)

_ZIPH3_DIR = "/data2/koi/infer/ZipInfer/python/freetoken/diffusion/minimax_h3"
_ZIPINFER_CSRC = "/data2/koi/infer/ZipInfer/python/freetoken/kernel/csrc"
_MG_MODS: dict[str, Any] = {}


def _patch_multigpu_smem_attr(src: str) -> str:
    """Make single-GPU ``static bool attr = false`` / ``static int max_smem_* = 0`` guards per-device safe."""
    # 1. Replace `static bool <name> = false; if (!<name>) { ... <name> = true; }`
    for var in ("attr_big", "attr_64", "attr_32", "moe_attr_init", "attr_k128_init", "attr"):
        src = src.replace(
            f"static bool {var} = false;",
            f"static bool {var}[16] = {{}}; int _mg_d_{var} = 0; cudaGetDevice(&_mg_d_{var});",
        )
        src = src.replace(f"if (!{var})", f"if (_mg_d_{var} < 0 || _mg_d_{var} >= 16 || !{var}[_mg_d_{var}])")
        src = src.replace(f"{var} = true;", f"if (_mg_d_{var} >= 0 && _mg_d_{var} < 16) {var}[_mg_d_{var}] = true;")
    # 2. Replace `static int max_smem_x/w = 0;`
    for var in ("max_smem_x", "max_smem_w"):
        src = src.replace(
            f"static int {var} = 0;",
            f"static int {var}[16] = {{}}; int _mg_d_{var} = 0; cudaGetDevice(&_mg_d_{var});",
        )
        src = src.replace(f"if (smem > {var})", f"if (_mg_d_{var} < 0 || _mg_d_{var} >= 16 || smem > {var}[_mg_d_{var}])")
        src = src.replace(f"{var} = smem;", f"if (_mg_d_{var} >= 0 && _mg_d_{var} < 16) {var}[_mg_d_{var}] = smem;")
    return src


def _ensure_ziph3_on_path() -> None:
    if _ZIPH3_DIR not in sys.path:
        sys.path.insert(0, _ZIPH3_DIR)
    os.makedirs(_EXT_BUILD_DIR, exist_ok=True)


def _get_mp_gemm():
    _ensure_ziph3_on_path()
    import ziph3_mp_gemm  # type: ignore

    # Inject multi-GPU-safe compiled zipscale_sm89 module once so cuda:0 + cuda:1 work in one process
    if "zipscale_mg" not in _MG_MODS:
        ziph3_mp_gemm._ensure_cuda_home()
        from torch.utils.cpp_extension import load

        maj, minr = torch.cuda.get_device_capability() if torch.cuda.is_available() else (8, 9)
        sm_tag = f"sm_{maj}{minr}"
        bdir = Path(_EXT_BUILD_DIR) / f"zipomni_zipscale_mg_{sm_tag}"
        bdir.mkdir(parents=True, exist_ok=True)
        patched_cu = bdir / "zipscale_sm89_mg.cu"
        raw_cu = Path(_ZIPINFER_CSRC) / "zipmp" / "zipscale_sm89.cu"
        patched_src = _patch_multigpu_smem_attr(raw_cu.read_text())
        if (not patched_cu.is_file()) or patched_cu.read_text() != patched_src:
            patched_cu.write_text(patched_src)
        mod = load(
            name=f"zipomni_zipscale_mg_{sm_tag}_ext",
            sources=[str(patched_cu)],
            build_directory=str(bdir),
            extra_cuda_cflags=["-O3", f"-arch={sm_tag}", "-lineinfo"],
            verbose=False,
        )
        _MG_MODS["zipscale_mg"] = mod
    ziph3_mp_gemm._ZIPSCALE_MOD = _MG_MODS["zipscale_mg"]
    return ziph3_mp_gemm


def _get_int4_mod():
    _ensure_ziph3_on_path()
    import ziph3_int4  # type: ignore

    if "int4_mg" not in _MG_MODS:
        from torch.utils.cpp_extension import load_inline

        maj, mino = torch.cuda.get_device_capability() if torch.cuda.is_available() else (8, 9)
        sm = f"{maj}{mino}"
        pt_minor = int(torch.__version__.split(".")[1])
        cpp_std = "-std=c++20" if pt_minor >= 12 else "-std=c++17"
        bdir = Path(_EXT_BUILD_DIR) / f"zipomni_int4_mg_sm{sm}"
        bdir.mkdir(parents=True, exist_ok=True)
        decls = """
#include <torch/extension.h>
void ziptc_s4_quant_x_2sfwht_perrow_into(torch::Tensor x, c10::optional<torch::Tensor> zero_mask, torch::Tensor qx, torch::Tensor sx, double sigma_mult);
void ziptc_s4_quant_w_2sfwht_perrow_into(torch::Tensor w, torch::Tensor qw, torch::Tensor sw, double sigma_mult);
void ziptc_s4_gemm_perrow_into(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw, torch::Tensor out);
"""
        raw_src = (Path(_ZIPINFER_CSRC) / "ziph3" / "ziptc_gemm_int4.cu").read_text()
        mod = load_inline(
            name=f"zipomni_int4_mg_sm{sm}",
            cpp_sources=decls,
            cuda_sources=_patch_multigpu_smem_attr(raw_src),
            functions=[
                "ziptc_s4_quant_x_2sfwht_perrow_into",
                "ziptc_s4_quant_w_2sfwht_perrow_into",
                "ziptc_s4_gemm_perrow_into",
            ],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{sm},code=sm_{sm}", cpp_std],
            extra_cflags=["-O3", cpp_std],
            build_directory=str(bdir),
            verbose=False,
        )
        _MG_MODS["int4_mg"] = mod
    ziph3_int4._INT4_MOD = _MG_MODS["int4_mg"]
    return ziph3_int4


def _get_v5_attn():
    _ensure_ziph3_on_path()
    import ziph3_ring_attn_v5  # type: ignore

    if "v5_mg" not in _MG_MODS:
        from torch.utils.cpp_extension import load_inline

        maj, mino = torch.cuda.get_device_capability() if torch.cuda.is_available() else (8, 9)
        sm = f"{maj}{mino}"
        pt_minor = int(torch.__version__.split(".")[1])
        cpp_std = "-std=c++20" if pt_minor >= 12 else "-std=c++17"
        bdir = Path(_EXT_BUILD_DIR) / f"zipomni_v5_mg_sm{sm}"
        bdir.mkdir(parents=True, exist_ok=True)
        decls = """
#include <torch/extension.h>
void ziptc_v5_quant_q_sym_s4_nhd(torch::Tensor q, torch::Tensor q4, torch::Tensor qm);
void ziptc_v5_quant_kv_full_s4_nhd(torch::Tensor k, torch::Tensor v, int64_t n_used, c10::optional<torch::Tensor> km_global, c10::optional<torch::Tensor> vm_global, double sm_scale, torch::Tensor k4, torch::Tensor km, torch::Tensor vt4, torch::Tensor sv);
void ziptc_v5_full_ring_attn_fwd_into(torch::Tensor q4, torch::Tensor qm, torch::Tensor k4, torch::Tensor km, torch::Tensor vt4, torch::Tensor sv, c10::optional<torch::Tensor> vm_global, torch::Tensor O, c10::optional<torch::Tensor> LSE, c10::optional<torch::Tensor> O_prev, c10::optional<torch::Tensor> LSE_prev, int64_t Nkv, int64_t merge_mode);
void ziptc_v5_quant_kv_s4_nhd(torch::Tensor k, torch::Tensor v, int64_t n_used, c10::optional<torch::Tensor> km_global, double sm_scale, torch::Tensor k4, torch::Tensor km, torch::Tensor vt, torch::Tensor sv);
void ziptc_v5_ring_attn_fwd_into(torch::Tensor q4, torch::Tensor qm, torch::Tensor k4, torch::Tensor km, torch::Tensor vt, torch::Tensor sv, torch::Tensor O, c10::optional<torch::Tensor> LSE, c10::optional<torch::Tensor> O_prev, c10::optional<torch::Tensor> LSE_prev, int64_t Nkv, int64_t merge_mode, bool has_zp);
void ziptc_v5_quant_q_s4_nhd(torch::Tensor q, torch::Tensor q4, torch::Tensor qm);
"""
        raw_src = (Path(_ZIPINFER_CSRC) / "ziph3" / "ziptc_attn_v5_int4_ring.cu").read_text()
        mod = load_inline(
            name=f"zipomni_v5_mg_sm{sm}",
            cpp_sources=decls,
            cuda_sources=_patch_multigpu_smem_attr(raw_src),
            functions=[
                "ziptc_v5_quant_q_sym_s4_nhd",
                "ziptc_v5_quant_kv_full_s4_nhd",
                "ziptc_v5_full_ring_attn_fwd_into",
                "ziptc_v5_quant_kv_s4_nhd",
                "ziptc_v5_ring_attn_fwd_into",
                "ziptc_v5_quant_q_s4_nhd",
            ],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{sm},code=sm_{sm}", cpp_std],
            extra_cflags=["-O3", cpp_std],
            build_directory=str(bdir),
            verbose=False,
        )
        _MG_MODS["v5_mg"] = mod
    ziph3_ring_attn_v5._V5_MOD = _MG_MODS["v5_mg"]
    return ziph3_ring_attn_v5


def _get_dit_fused():
    _ensure_ziph3_on_path()
    import ziph3_dit_fused  # type: ignore

    return ziph3_dit_fused


def compiled_extension_sos() -> dict[str, str]:
    """Build/locate all active CUDA extension ``.so`` files for SASS ``STACK:0 LOCAL:0`` auditing."""
    from zipomni.kernels import bridge

    out: dict[str, str] = {}
    for k in ("real_engine", "moe", "perrow", "attn_ring"):
        try:
            m = bridge.get(k)
            if hasattr(m, "__file__") and m.__file__:
                out[f"zipomni_{k}"] = m.__file__
        except Exception:
            pass
    for name, loader in (
        ("zipscale_fp16", lambda: _get_mp_gemm().get_zipscale_mod()),
        ("zipmp_4pipe", lambda: _get_mp_gemm().get_zipmp_mod()),
        ("int4_2sfwht", lambda: _get_int4_mod().get_int4_gemm_mod()),
        ("attn_v5_int4", lambda: _get_v5_attn().get_ring_v5_mod()),
        ("dit_fused", lambda: _get_dit_fused().get_dit_fused_mod()),
    ):
        try:
            m = loader()
            if hasattr(m, "__file__") and m.__file__:
                out[name] = m.__file__
        except Exception:
            pass
    return out


# =============================================================================
# Unified Multi-Precision Linear Layer (unified TC Engines)
# =============================================================================
class UnifiedTCLinear(nn.Module):
    """Drop-in ``nn.Linear`` replacement for ZipOmni multi-precision SM89 TC engines:
    ``zipscale_fp16``, ``zipscale_fp8``, ``zipmp_4pipe``, and ``int4_2sfwht``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        engine: str,
        *,
        m_chunk: int = 16384,
        zipmp_group_size: int = 0,
        zipmp_peel_frac: float = 0.02,
        int4_sigma: float = 2.8,
        fp8_use_f16_acc: bool = True,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.engine = engine
        self.m_chunk = int(m_chunk)
        self.zipmp_group_size = int(zipmp_group_size)
        self.zipmp_peel_frac = float(zipmp_peel_frac)
        self.int4_sigma = float(int4_sigma)
        self.fp8_use_f16_acc = bool(fp8_use_f16_acc)

        self.register_buffer("bias", None)
        # Engine-specific buffers (populated by from_linear)
        self.register_buffer("w_f16", None)
        self.register_buffer("e_w", None)
        self.register_buffer("w_fp8", None)
        self.register_buffer("w_fp8_scale", None)
        self.register_buffer("w_int4", None)
        self.register_buffer("s_int4", None)
        # ZipMP 6 packed buffers
        self.register_buffer("mp_hi8", None)
        self.register_buffer("mp_lo4_sp", None)
        self.register_buffer("mp_lo4_meta", None)
        self.register_buffer("mp_top4_sp", None)
        self.register_buffer("mp_top4_meta", None)
        self.register_buffer("mp_sw", None)

        self._raw_bytes = in_features * out_features * 2
        self._zip_bytes = 0
        self.calls = 0

    @property
    def weight(self):
        # HuggingFace modules (e.g. UMT5DenseGatedActDense) inspect `isinstance(self.wo.weight, torch.Tensor)`
        return None

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        lin: nn.Linear,
        engine: str,
        *,
        target_device: torch.device | str | None = None,
        fp8_use_f16_acc: bool = True,
        int4_sigma: float = 2.8,
    ) -> "UnifiedTCLinear":
        N, K = int(lin.out_features), int(lin.in_features)
        dev = torch.device(target_device) if target_device is not None else lin.weight.device
        assert dev.type == "cuda", f"UnifiedTCLinear({engine}) requires CUDA target device, got {dev}"

        mod = cls(K, N, engine, fp8_use_f16_acc=fp8_use_f16_acc, int4_sigma=int4_sigma)
        if lin.bias is not None:
            mod.bias = lin.bias.detach().to(device=dev, dtype=torch.bfloat16).contiguous()

        with torch.cuda.device(dev):
            w_gpu = lin.weight.detach().to(device=dev, dtype=torch.bfloat16).contiguous()
            if engine == "zipscale_fp16":
                mp = _get_mp_gemm()
                w_f16, e_w = mp.prepare_weight_zipscale(w_gpu)
                mod.w_f16 = w_f16
                mod.e_w = e_w
                mod._zip_bytes = w_f16.numel() * 2 + e_w.numel()
            elif engine == "zipscale_fp8":
                w_fp8, w_scale = quantize_weight_block_fp8(
                    w_gpu, w_max=ZIPSCALE_FP8_W_MAX_SHIFT5, target_device=dev
                )
                mod.w_fp8 = w_fp8
                mod.w_fp8_scale = w_scale
                mod._zip_bytes = w_fp8.numel() + w_scale.numel() * 4
            elif engine == "zipmp_4pipe":
                mp = _get_mp_gemm()
                hi8, lo4_sp, lo4_m, top4_sp, top4_m, sw = mp.prepare_weight_zipmp(w_gpu, group_size=0)
                mod.mp_hi8 = hi8
                mod.mp_lo4_sp = lo4_sp
                mod.mp_lo4_meta = lo4_m
                mod.mp_top4_sp = top4_sp
                mod.mp_top4_meta = top4_m
                mod.mp_sw = sw
                mod._zip_bytes = sum(t.numel() * t.element_size() for t in (hi8, lo4_sp, lo4_m, top4_sp, top4_m, sw))
            elif engine == "int4_2sfwht":
                i4 = _get_int4_mod()
                qw, sw = i4.prepare_weight_int4_2sfwht(w_gpu, sigma_mult=int4_sigma)
                mod.w_int4 = qw
                mod.s_int4 = sw
                mod._zip_bytes = qw.numel() + sw.numel() * 4
            else:
                raise ValueError(f"Unsupported UnifiedTCLinear engine: {engine!r}")
            del w_gpu
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        orig_shape = x.shape
        orig_dtype = x.dtype
        K, N = self.in_features, self.out_features
        x2 = x.reshape(-1, K)
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        if not x2.is_contiguous():
            x2 = x2.contiguous()

        dev_idx = x2.device.index
        prev_dev = torch._C._cuda_getDevice()
        need_swap = prev_dev != dev_idx
        if need_swap:
            torch._C._cuda_setDevice(dev_idx)
        try:
            if self.engine == "zipscale_fp8":
                out = zipscale_fp8_linear(
                    x2, self.w_fp8, self.w_fp8_scale, self.bias,
                    act_max=ZIPSCALE_FP8_A_MAX_SHIFT5, use_f16_acc=self.fp8_use_f16_acc,
                )
            elif self.engine == "zipscale_fp16":
                mp = _get_mp_gemm()
                out = mp.zipscale_chunked_linear(
                    x2, self.w_f16.view(torch.bfloat16), self.e_w.view(torch.bfloat16),
                    self.bias, N, K, m_chunk=self.m_chunk,
                )
            elif self.engine == "zipmp_4pipe":
                mp = _get_mp_gemm()
                out = mp.zipmp_chunked_linear(
                    x2,
                    self.mp_hi8.view(torch.bfloat16),
                    self.mp_lo4_sp.view(torch.bfloat16),
                    self.mp_lo4_meta.view(torch.bfloat16),
                    self.mp_top4_sp.view(torch.bfloat16),
                    self.mp_top4_meta.view(torch.bfloat16),
                    self.mp_sw.view(torch.bfloat16),
                    self.bias, N, K,
                    group_size=self.zipmp_group_size,
                    peel_frac=self.zipmp_peel_frac,
                    m_chunk=self.m_chunk,
                )
            elif self.engine == "int4_2sfwht":
                i4 = _get_int4_mod()
                out = i4.int4_2sfwht_linear(
                    x2, self.w_int4.view(torch.bfloat16), self.s_int4.view(torch.bfloat16),
                    self.bias, N, K, m_chunk=self.m_chunk,
                )
            else:
                raise RuntimeError(f"Unknown engine: {self.engine}")
        finally:
            if need_swap:
                torch._C._cuda_setDevice(prev_dev)

        if orig_dtype != out.dtype:
            out = out.to(orig_dtype)
        return out.view(*orig_shape[:-1], N)

    def extra_repr(self) -> str:
        cr = self._raw_bytes / max(1, self._zip_bytes)
        return f"in={self.in_features}, out={self.out_features}, engine={self.engine}, cr={cr:.2f}x"


# =============================================================================
# Sensitivity-Aware Layer/Modality Auto-Router
# =============================================================================
_UNIFIED_TC_ENGINES = frozenset({"zipscale_fp16", "zipscale_fp8", "zipmp_4pipe", "int4_2sfwht"})
_LAYER0_RE = re.compile(r"(?:^|\.)(?:blocks|layers|transformer_blocks)\.0\.")
_SENSITIVE_PATTERNS = (
    "adaln", "scale_shift", "time_embed", "time_proj", "text_embed", "condition_embedder",
    "patch_embed", "proj_out", "lm_head", "codec_head", "embed_tokens", "router",
    "gate.weight", "shared_expert_gate", "audio_proj", "vocoder", "bigvgan", "code2wav",
)


def _engine_shape_compatible(engine: str, N: int, K: int) -> bool:
    if engine == "bf16" or engine == "zipfloat":
        return True
    if engine == "zipscale_fp8":
        return (K % 128 == 0) and (N >= 128) and (K >= 256)
    if engine == "zipscale_fp16":
        return (N % 128 == 0) and (K % 128 == 0) and (N >= 256) and (K >= 256)
    if engine == "zipmp_4pipe":
        return (N % 128 == 0) and (K % 256 == 0) and (N >= 512) and (K >= 512)
    if engine == "int4_2sfwht":
        return (N % 128 == 0) and (K % 128 == 0) and (N >= 512) and (K >= 512)
    if engine == "ziptc_perrow":
        return (N % 256 == 0) and (K % 64 == 0) and (N >= 512) and (K >= 512)
    return (N % 128 == 0) and (K % 64 == 0) and (N >= 512) and (K >= 512)


def _select_layer_engine(
    full_name: str,
    lin: nn.Linear,
    policy: PrecisionPolicy,
    modality: str,
) -> tuple[str | None, str]:
    """Decide target engine for ``lin`` given ``(policy, modality, layer_index, shape)``."""
    N, K = int(lin.out_features), int(lin.in_features)
    low = full_name.lower()

    if full_name in policy.skip_exact_names:
        return None, "skip_exact_name"
    for pat in policy.skip_names:
        if pat.lower() in low:
            return None, f"skip_name:{pat}"
    if any(p in low for p in _SENSITIVE_PATTERNS):
        return None, "sensitive_keep_bf16"
    if N < policy.min_features or K < policy.min_features:
        return None, f"small_shape:{N}x{K}"

    # Explicit lossless ZipFloat name overrides
    if any(p.lower() in low for p in policy.zipfloat_names):
        return "zipfloat", "zipfloat_override"

    # Layer-0 anchor protection for DiT (empirically worth +5.88 dB PSNR on INT4/INT8!)
    desired = policy.linear_mode
    if modality == "dit" and policy.layer0_mode and _LAYER0_RE.search(full_name):
        desired = policy.layer0_mode
    # Profiling-driven shape-aware routing for DiT `balanced`:
    # Large FFN layers (N*K >= 20M, N%256==0) hit 314 TF (1.97x, Cos=0.99996) on P6+++ INT8 (`ziptc_perrow`),
    # whereas narrower QKV layers (N=1536, K=1536) hit 198 TF (1.25x) on `zipscale_fp8`!
    elif (
        modality == "dit"
        and policy.profile == "balanced"
        and desired == "zipscale_fp8"
        and (N * K >= 12_000_000)
        and _engine_shape_compatible("ziptc_perrow", N, K)
    ):
        desired = "ziptc_perrow"

    # Audio/Talker/Vocoder extra protection under aggressive profiles
    if modality in ("talker", "audio") and desired in ("int4_2sfwht", "zipmp_4pipe"):
        desired = policy.sensitive_mode or "zipscale_fp8"
    if modality == "vocoder":
        return None, "vocoder_keep_bf16"

    if desired == "bf16":
        return None, "bf16_policy"

    # Shape-compatibility fallback cascade (never silently crashes)
    if _engine_shape_compatible(desired, N, K):
        return desired, "matched"
    for fb in ("zipscale_fp8", "zipscale_fp16", "auto", "zipfloat"):
        if fb != desired and _engine_shape_compatible(fb, N, K):
            return fb, f"fallback_from_{desired}"
    return None, f"unaligned:{N}x{K}"


@torch.no_grad()
def dispatch_module(
    module: nn.Module,
    policy: PrecisionPolicy | ZipOmniConfig | str,
    *,
    modality: str = "dit",
    stage_name: str | None = None,
    target_device: torch.device | str | None = None,
    name_prefix: str = "",
) -> dict[str, Any]:
    """Recursively replace eligible ``nn.Linear`` layers with optimal ZipOmni TC kernels."""
    if isinstance(policy, str):
        p_low = policy.strip().lower()
        if p_low in ("lossless", "ultrafid", "balanced", "turbo"):
            cfg = ZipOmniConfig.from_profile(p_low)
            pol = cfg.precision_for(stage_name) if stage_name else cfg.precision
        else:
            pol = resolve_policy(policy)
    elif isinstance(policy, ZipOmniConfig):
        pol = policy.precision_for(stage_name) if stage_name else policy.precision
    else:
        pol = policy

    if pol.linear_mode == "bf16":
        return {"mode": "bf16", "replaced": 0, "skipped": 0, "raw_bytes": 0, "zip_bytes": 0, "compression_ratio": 1.0}

    replaced = 0
    skipped = 0
    raw_bytes = 0
    zip_bytes = 0
    engine_counts: dict[str, int] = {}
    skip_reasons: dict[str, int] = {}

    def _walk(parent: nn.Module, prefix: str) -> None:
        nonlocal replaced, skipped, raw_bytes, zip_bytes
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, (UnifiedTCLinear, ZipLinear)):
                continue
            if isinstance(child, nn.Linear):
                eng, reason = _select_layer_engine(full_name, child, pol, modality)
                if eng is None:
                    skipped += 1
                    rk = reason.split(":")[0]
                    skip_reasons[rk] = skip_reasons.get(rk, 0) + 1
                    continue
                if eng in _UNIFIED_TC_ENGINES:
                    dev = torch.device(target_device) if target_device is not None else child.weight.device
                    if dev.type != "cuda":
                        # Cannot place CUDA-only TC weights on CPU; skip cleanly
                        skipped += 1
                        skip_reasons["non_cuda_weight"] = skip_reasons.get("non_cuda_weight", 0) + 1
                        continue
                    rep_mod = UnifiedTCLinear.from_linear(child, eng, target_device=dev)
                else:
                    rep_mod = ZipLinear.from_linear(child, pol, mode_override=eng, target_device=target_device)
                setattr(parent, child_name, rep_mod)
                del child
                replaced += 1
                raw_bytes += rep_mod._raw_bytes
                zip_bytes += rep_mod._zip_bytes
                engine_counts[eng] = engine_counts.get(eng, 0) + 1
            else:
                _walk(child, full_name)

    _walk(module, name_prefix)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "profile": pol.profile or pol.linear_mode,
        "modality": modality,
        "replaced": replaced,
        "skipped": skipped,
        "raw_bytes": raw_bytes,
        "zip_bytes": zip_bytes,
        "compression_ratio": round(raw_bytes / max(1, zip_bytes), 4) if raw_bytes else 1.0,
        "engine_counts": engine_counts,
        "skip_reasons": skip_reasons,
    }


# =============================================================================
# Unified Multi-Precision Attention Dispatcher (SDPA / V3+++ INT8 / V5 INT4)
# =============================================================================
class UnifiedTCAttention:
    """Unified bidirectional/causal attention dispatcher for ``[B, S, H, D]`` inputs."""

    def __init__(
        self,
        mode: str = "ziptc_ring",
        *,
        causal: bool = False,
        min_seq: int = 256,
        smooth_k: bool = True,
        smooth_v: bool = True,
        pv_skip_tau: float = 0.0,
    ):
        self.mode = mode
        self.causal = causal
        self.min_seq = int(min_seq)
        self.smooth_k = bool(smooth_k)
        self.smooth_v = bool(smooth_v)
        self.pv_skip_tau = float(pv_skip_tau)
        self.v3_inner = ZipAttention(
            layout="bshd", causal=causal, smooth_k=smooth_k, min_seq=min_seq, bkq=128, pv_skip_tau=pv_skip_tau
        )
        self.calls = 0
        self.v5_calls = 0

    @torch.no_grad()
    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool | None = None) -> torch.Tensor:
        self.calls += 1
        is_c = self.causal if causal is None else causal
        if self.mode == "sdpa" or not q.is_cuda or q.ndim != 4:
            q_h, k_h, v_h = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            return torch.nn.functional.scaled_dot_product_attention(
                q_h, k_h, v_h, is_causal=is_c, enable_gqa=(q_h.shape[1] != k_h.shape[1])
            ).transpose(1, 2)

        B, Sq, Hq, D = q.shape
        _, Sk, Hk, _ = k.shape
        if (not is_c) and D == 128 and Hq == Hk and Sq == Sk and Sq >= self.min_seq and self.mode in ("v5_full_int4", "v5_h_int4"):
            self.v5_calls += 1
            v5 = _get_v5_attn()
            orig_dtype = q.dtype
            qb = q.to(torch.bfloat16) if orig_dtype != torch.bfloat16 else q
            kb = k.to(torch.bfloat16) if orig_dtype != torch.bfloat16 else k
            vb = v.to(torch.bfloat16) if orig_dtype != torch.bfloat16 else v
            full_u4 = self.mode == "v5_full_int4"
            out = torch.empty((B, Sq, Hq, 128), dtype=torch.bfloat16, device=qb.device)
            with torch.cuda.device(qb.device):
                for b in range(B):
                    out[b] = v5.single_gpu_attn_v5_nhd(
                        qb[b].contiguous(), kb[b].contiguous(), vb[b].contiguous(),
                        full_u4=full_u4, smooth_k=self.smooth_k, smooth_v=self.smooth_v,
                    )
            return out.to(orig_dtype) if orig_dtype != torch.bfloat16 else out

        return self.v3_inner(q, k, v, causal=is_c)
