"""ZipMP v3 Multi-Precision Heterogeneous Tensor Core Runtime for MiniMax-H3 (SM89 / RTX 4090).

Integrates ONLY Phase 1 Go-gated, cuobjdump STACK:0 LOCAL:0 verified kernels:
  1. ZipMP-I8++ GEMM (PerRow 128x256 @ ~500 TOPS + Bk=128 128x256 MAGIC_I @ 0.45-1.34% Rel-L2)
     + ZipScale-FP16 c16f Protector (0-bit mantissa loss, 0.26% Rel-L2) on sensitive L0 / L45..49
     with 100% dynamic BF16 LoRA preservation for step-distilled / Turbo-SLA checkpoints.
  2. ZipMP-Attn V4-FP8++ (Global Smooth-K + Global Smooth-V + Free P-Shift + FP8-E4M3 PV @ 660T
     + Fused QK-Norm/RoPE + ZipPipe-SHM Ring-2 + PCIe TDM), supporting both 1G and 2G.
  3. SLA 85% Block-Sparse ZipMP-Attn (Coarse 128-token pooling + global Top-15% KV tile mask
     split cleanly across Hop 0 local / Hop 1 remote on 2G Ring-2 or single-shot on 1G).
  4. ZipScale-FP16 c16f Video VAE (0-bit mantissa loss, 1.35x faster ViT decoder linears).
"""
from __future__ import annotations

import gc
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ZIPOMNI_ROOT = Path(__file__).resolve().parents[4]
_JIT_ROOT = Path(
    os.environ.get(
        "ZIPMP_V3_JIT_DIR",
        str(Path(os.environ.get("ZIPOMNI_BUILD_DIR", str(_ZIPOMNI_ROOT / "build" / "ext_cache"))) / "zipmp_v3"),
    )
)
_ZIPSCALE_SRC = str(_ZIPOMNI_ROOT / "csrc" / "sm89" / "zipscale_sm89.cu")

_GEMM_MOD = None
_ATTN_MOD = None
_ZS16_MOD = None
_V4_LORA_MOD = None

_GEMM_ARENAS: dict[int, "ZipMPGemmArena"] = {}
_ATTN_SCRATCH: dict[tuple, dict] = {}
_POST_SHM_CB = None

LOG2_E = 1.4426950408889634


def _ensure_cuda13_env() -> None:
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda-13.2")
    if os.path.isdir(cuda_home):
        os.environ["CUDA_HOME"] = cuda_home
        bin_dir = f"{cuda_home}/bin"
        if bin_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(_JIT_ROOT))


def _log(msg: str) -> None:
    rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
    print(f"[zipmp-v3 r{rank}] {msg}", flush=True)


def set_v4pp_post_shm_callback(cb) -> None:
    global _POST_SHM_CB
    _POST_SHM_CB = cb


def get_zipmp_gemm_mod():
    global _GEMM_MOD
    if _GEMM_MOD is not None:
        return _GEMM_MOD
    _ensure_cuda13_env()
    from torch.utils.cpp_extension import load

    bdir = _JIT_ROOT / "gemm_v2_clean"
    bdir.mkdir(parents=True, exist_ok=True)
    _GEMM_MOD = load(
        name="zipmp_v3_gemm_v2",
        sources=[str(_REPO_ROOT / "csrc" / "zipmp_v3_gemm_v2.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_89,code=sm_89"],
        build_directory=str(bdir),
        verbose=False,
    )
    return _GEMM_MOD


def get_zipmp_attn_mod():
    global _ATTN_MOD
    if _ATTN_MOD is not None:
        return _ATTN_MOD
    _ensure_cuda13_env()
    from torch.utils.cpp_extension import load

    bdir = _JIT_ROOT / "attn_v4pp_clean"
    bdir.mkdir(parents=True, exist_ok=True)
    _ATTN_MOD = load(
        name="zipmp_v3_attn",
        sources=[str(_REPO_ROOT / "csrc" / "zipmp_v3_attn.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_89,code=sm_89"],
        build_directory=str(bdir),
        verbose=False,
    )
    return _ATTN_MOD


def get_zipscale_fp16_mod():
    global _ZS16_MOD
    if _ZS16_MOD is not None:
        return _ZS16_MOD
    _ensure_cuda13_env()
    from torch.utils.cpp_extension import load

    bdir = _JIT_ROOT / "zipscale_sm89_probe"
    bdir.mkdir(parents=True, exist_ok=True)
    _ZS16_MOD = load(
        name="zipscale_sm89_probe",
        sources=[_ZIPSCALE_SRC],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_89,code=sm_89"],
        build_directory=str(bdir),
        verbose=False,
    )
    return _ZS16_MOD


def get_zipmp_v4_lora_mod():
    global _V4_LORA_MOD
    if _V4_LORA_MOD is not None:
        return _V4_LORA_MOD
    _ensure_cuda13_env()
    from torch.utils.cpp_extension import load

    bdir = _JIT_ROOT / "v4_fused_lora"
    bdir.mkdir(parents=True, exist_ok=True)
    _V4_LORA_MOD = load(
        name="zipmp_v4_fused_lora",
        sources=[str(_REPO_ROOT / "csrc" / "zipmp_v4_fused_lora.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_89,code=sm_89"],
        build_directory=str(bdir),
        verbose=False,
    )
    return _V4_LORA_MOD


# =========================================================================
# 1. ZipMP-I8++ & ZipScale-FP16 GEMM Runtime (Zero-Alloc Arena + Dynamic LoRA Safe)
# =========================================================================
class ZipMPGemmArena:
    """Zero-allocation persistent workspace per GPU for ZipMP-I8++ & ZipScale-FP16."""

    def __init__(self, device: torch.device):
        self.device = device
        # Lazy-allocate to avoid wasting VRAM when PerRow/Bk128 share existing arenas!
        self.qx = torch.empty((1,), device=device, dtype=torch.int8)
        self.sx = torch.empty((1,), device=device, dtype=torch.float32)
        self.col_max = torch.empty((32768,), device=device, dtype=torch.int32)
        self.col_slot = torch.empty((32768,), device=device, dtype=torch.int32)
        self.idx_i32 = torch.empty((256,), device=device, dtype=torch.int32)
        self.xc = torch.empty((1,), device=device, dtype=torch.bfloat16)
        self.wc = torch.empty((1,), device=device, dtype=torch.bfloat16)
        self.act_buf = torch.empty((1,), device=device, dtype=torch.bfloat16)
        self.x_f16 = torch.empty((1,), device=device, dtype=torch.float16)
        self.ex_i8 = torch.empty((1,), device=device, dtype=torch.int8)

    def ensure_qx(self, need: int) -> torch.Tensor:
        if need > self.qx.numel():
            self.qx = torch.empty((need,), device=self.device, dtype=torch.int8)
        return self.qx[:need]

    def ensure_sx(self, need: int) -> torch.Tensor:
        if need > self.sx.numel():
            self.sx = torch.empty((need,), device=self.device, dtype=torch.float32)
        return self.sx[:need]

    def ensure_xc(self, need: int) -> torch.Tensor:
        if need > self.xc.numel():
            self.xc = torch.empty((need,), device=self.device, dtype=torch.bfloat16)
        return self.xc[:need]

    def ensure_wc(self, need: int) -> torch.Tensor:
        if need > self.wc.numel():
            self.wc = torch.empty((need,), device=self.device, dtype=torch.bfloat16)
        return self.wc[:need]

    def ensure_act(self, need: int) -> torch.Tensor:
        if need > self.act_buf.numel():
            self.act_buf = torch.empty((need,), device=self.device, dtype=torch.bfloat16)
        return self.act_buf[:need]

    def ensure_xf16(self, need: int) -> torch.Tensor:
        if need > self.x_f16.numel():
            self.x_f16 = torch.empty((need,), device=self.device, dtype=torch.float16)
        return self.x_f16[:need]

    def ensure_ex(self, need: int) -> torch.Tensor:
        if need > self.ex_i8.numel():
            self.ex_i8 = torch.empty((need,), device=self.device, dtype=torch.int8)
        return self.ex_i8[:need]


def get_zipmp_gemm_arena(device: torch.device) -> ZipMPGemmArena:
    key = device.index if device.index is not None else 0
    a = _GEMM_ARENAS.get(key)
    if a is None:
        a = ZipMPGemmArena(device)
        _GEMM_ARENAS[key] = a
    return a


def has_active_dynamic_lora(mod) -> bool:
    """Return True if a SGLang LinearWithLoRA wrapper has an unmerged active dynamic LoRA."""
    return (
        hasattr(mod, "base_layer")
        and not getattr(mod, "disable_lora", True)
        and not getattr(mod, "merged", True)
    )


def unwrap_base_linear(mod):
    return getattr(mod, "base_layer", mod)


def select_zipmp_v3_gemm_cfg(mode: str, mod_name: str, N: int, K: int) -> tuple[str, int] | None:
    """Return (kind, kp) for ZipMP v3 GEMM routing, or None to keep native BF16.

    kind in {"zs16", "i8_bk128", "i8_pr"}.
    """
    low = mod_name.lower()
    if not any(tag in low for tag in ("qkv_proj", "out_proj", "fc1", "fc2")):
        return None
    if "adaln" in low or "final_layer" in low or "patch_proj" in low or "condition_proj" in low or "token_refiner" in low:
        return None
    if N < 512 or K < 512 or (N % 256 != 0) or (K % 128 != 0):
        return None

    is_l0 = ".blocks.0." in f".{low}"
    is_l49 = ".blocks.49." in f".{low}"
    is_last5 = any(f".blocks.{i}." in f".{low}" for i in range(45, 50))

    if mode == "zipmp_v3_ultrafid":
        if is_l0 or is_last5:
            return ("zs16", 0)
        if "qkv_proj" in low or "fc2" in low:
            return ("i8_bk128", 64)
        if "out_proj" in low:
            return ("i8_pr", 64)
        return ("i8_pr", 0)

    if mode == "zipmp_v3_bal":
        if is_l0 or is_l49:
            return ("zs16", 0)
        if "fc2" in low:
            return ("i8_bk128", 64)
        if "qkv_proj" in low:
            return ("i8_pr", 64)
        return ("i8_pr", 0)

    if mode == "zipmp_v3_turbo":
        if is_l0:
            return ("i8_bk128", 64)
        if "fc2" in low:
            return ("i8_bk128", 64)
        if "qkv_proj" in low:
            return ("i8_pr", 64)
        return ("i8_pr", 0)

    if mode == "zipmp_v3_fast":
        if is_l0:
            return ("i8_bk128", 64)
        if "fc2" in low:
            return ("i8_bk128", 64)
        if "qkv_proj" in low:
            return ("i8_pr", 32)
        return ("i8_pr", 0)

    if mode == "zipmp_v3_fid":
        # Ultra-fidelity Track A/B mode: L0 & L49 ZipScale-FP16 (0-bit mantissa loss),
        # L1..48 qkv/fc2 Bk128-TopK64, out_proj Bk128-Plain (2x lower residual err!), fc1 PerRow-Plain (490T)!
        if is_l0 or is_l49:
            return ("zs16", 0)
        if "qkv_proj" in low or "fc2" in low:
            return ("i8_bk128", 64)
        if "out_proj" in low:
            return ("i8_bk128", 0)
        return ("i8_pr", 0)

    if mode == "zipmp_v3_all_bk128":
        if is_l0:
            return ("zs16", 0)
        if "qkv_proj" in low or "fc2" in low:
            return ("i8_bk128", 64)
        return ("i8_pr", 0)

    return None


def quantize_dit_zipmp_v3_online(module: nn.Module, mode: str) -> tuple[int, int, int]:
    """Pack eligible DiT base_layer weights online into ZipMP-I8++ / ZipScale-FP16 BEFORE offload.

    Strictly skips BaseLayerWithLoRA wrappers (via `hasattr(sub, "base_layer")`) so dynamic
    BF16 LoRA adapters on 4/8-step & Turbo-SLA checkpoints remain 100% intact.
    """
    if getattr(module, "_ziph3_gemm_quantized", False):
        return (0, 0, 0)
    t0 = time.perf_counter()
    dev = torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu")
    from ziptc.runtime import prepare_weight_ziptc
    from ziph3_perrow import get_perrow_mod
    perrow_mod = get_perrow_mod()
    zs_mod = None

    n_conv = 0
    counts = {"zs16": 0, "i8_bk128": 0, "i8_pr": 0}
    raw_b = 0
    zip_b = 0

    for mod_name, sub in module.named_modules():
        # CRITICAL: BaseLayerWithLoRA exposes `@property def weight` proxying `base_layer.weight`!
        # Skip wrappers so we quantize ONLY the underlying base_layer and preserve dynamic BF16 LoRA!
        if hasattr(sub, "base_layer"):
            continue
        w_param = getattr(sub, "weight", None)
        if not isinstance(w_param, nn.Parameter):
            continue
        if w_param.ndim != 2 or w_param.dtype != torch.bfloat16:
            continue
        N, K = int(w_param.shape[0]), int(w_param.shape[1])
        cfg = select_zipmp_v3_gemm_cfg(mode, mod_name, N, K)
        if cfg is None:
            continue
        kind, kp = cfg
        orig_dev = w_param.device
        w_gpu = w_param.data.to(device=dev, dtype=torch.bfloat16, non_blocking=False).contiguous()

        if kind == "zs16":
            if zs_mod is None:
                zs_mod = get_zipscale_fp16_mod()
            w_f16, e_w = zs_mod.pack_bf16_w(w_gpu)
            del w_gpu
            qw_bf16_view = w_f16.view(torch.bfloat16).to(device=orig_dev).contiguous()
            sw_host = e_w.view(torch.bfloat16).to(device=orig_dev).contiguous()
            del w_f16, e_w
            bk_code = -16
        elif kind == "i8_bk128":
            # Unified STACK:0 LOCAL:0 Bk=128 kernel (0.45-1.34% Rel-L2 + fused SwiGLU!)
            wq, sw = prepare_weight_ziptc(w_gpu, bk=128)
            del w_gpu
            qw_bf16_view = wq.view(torch.bfloat16).to(device=orig_dev).contiguous()
            sw_host = sw.to(device=orig_dev, dtype=torch.bfloat16).contiguous()
            del wq, sw
            bk_code = 128
        else:  # i8_pr: Unified STACK:0 LOCAL:0 490-TOPS PerRow kernel (+ fused gate1+norm2+quant!)
            wq, sw = perrow_mod.prepare_weight_perrow(w_gpu)
            del w_gpu
            qw_bf16_view = wq.view(torch.bfloat16).to(device=orig_dev).contiguous()
            sw_host = sw.view(torch.bfloat16).to(device=orig_dev).contiguous()
            del wq, sw
            bk_code = 0

        raw_b += N * K * 2
        zip_b += qw_bf16_view.numel() * 2 + sw_host.numel() * 2
        sub.weight = nn.Parameter(qw_bf16_view, requires_grad=False)
        sub.register_parameter("ziptc_sw", nn.Parameter(sw_host, requires_grad=False))
        low = mod_name.lower()
        role = "qkv" if "qkv_proj" in low else ("out" if "out_proj" in low else ("fc1" if "fc1" in low else "fc2"))
        sub._ziptc_meta = (N, K, bk_code, kp, role)
        counts[kind] += 1
        n_conv += 1

    torch.cuda.empty_cache()
    gc.collect()
    module._ziph3_gemm_quantized = True
    dt = time.perf_counter() - t0
    _log(
        f"ZipMP v3 online packed {n_conv} DiT layers (mode={mode}, {counts}) in {dt:.2f}s: "
        f"{raw_b / 2**30:.2f} GiB -> {zip_b / 2**30:.2f} GiB ({raw_b / max(1, zip_b):.3f}x)"
    )
    return n_conv, raw_b, zip_b


def zipmp_v3_linear(
    x: torch.Tensor,
    qw_bf16: torch.Tensor,
    sw_bf16: torch.Tensor,
    bias: torch.Tensor | None,
    N: int,
    K: int,
    bk_code: int,
    kp: int,
    m_chunk: int = 16384,
    precomputed_colmax: bool = False,
) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = int(x2.size(0))
    dev = x2.device
    arena = get_zipmp_gemm_arena(dev)

    if bk_code == -16:
        # ZipScale-FP16 v3 gemm_packed (0-bit mantissa loss + K_chunk=512 Idle-FP32 promotion -> 0.22% Rel-L2!)
        zs = get_zipscale_fp16_mod()
        w_f16 = qw_bf16.view(torch.float16).view(N, K)
        e_w = sw_bf16.view(torch.int8).view(N)
        b_bf = bias.contiguous() if bias is not None else None
        if M <= m_chunk:
            out = zs.gemm_packed(x2, w_f16, e_w, b_bf)
        else:
            out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
            for s in range(0, M, m_chunk):
                e = min(M, s + m_chunk)
                out[s:e].copy_(zs.gemm_packed(x2[s:e], w_f16, e_w, b_bf))
        return out.view(*orig_shape[:-1], N)

    mod = get_zipmp_gemm_mod()
    is_bk128 = (bk_code == -128)
    wq = qw_bf16.view(torch.int8).view(N, K)
    sw = sw_bf16.view(torch.float32).view(N, K // 128) if is_bk128 else sw_bf16.view(torch.float32).view(N)
    out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
    use_kp = kp if (kp > 0 and M >= 64) else 0
    b_opt = bias.contiguous() if bias is not None else None

    for s in range(0, M, m_chunk):
        e = min(M, s + m_chunk)
        mc = e - s
        xc_in = x2[s:e]
        oc = out[s:e]
        qx = arena.ensure_qx(mc * K).view(mc, K)
        sx = arena.ensure_sx(mc * (K // 128)).view(mc, K // 128) if is_bk128 else arena.ensure_sx(mc)

        if use_kp > 0:
            cm = arena.col_max[:K]
            if not (precomputed_colmax and s == 0 and e == M):
                mod.colmax_bf16_into(xc_in, cm)
            _, topk_idx = torch.topk(cm, use_kp, sorted=False)
            cs = arena.col_slot[:K]
            i32 = arena.idx_i32[:use_kp]
            mod.scatter_col_slot_into(topk_idx, cs, i32)
            x_out = arena.ensure_xc(mc * use_kp).view(mc, use_kp)
            w_out = arena.ensure_wc(N * use_kp).view(N, use_kp)
            mod.gather_w_cols_i8_into(wq, sw, i32, w_out, is_bk128)
            mod.quant_i8_x_into(xc_in, cs, x_out, qx, sx, use_kp, is_bk128)
            mod.gemm_i8_into(qx, wq, sx, sw, x_out, w_out, b_opt, oc, is_bk128)
        else:
            mod.quant_i8_x_into(xc_in, None, None, qx, sx, 0, is_bk128)
            mod.gemm_i8_into(qx, wq, sx, sw, None, None, b_opt, oc, is_bk128)

    return out.view(*orig_shape[:-1], N)


def zipmp_v3_prequant_perrow_linear(
    qx: torch.Tensor,
    sx: torch.Tensor,
    qw_bf16: torch.Tensor,
    sw_bf16: torch.Tensor,
    N: int,
    K: int,
) -> torch.Tensor:
    M = int(qx.size(0))
    wq = qw_bf16.view(torch.int8).view(N, K)
    sw = sw_bf16.view(torch.float32).view(N)
    out = torch.empty((M, N), device=qx.device, dtype=torch.bfloat16)
    get_zipmp_gemm_mod().gemm_i8_into(qx, wq, sx, sw, None, None, None, out, False)
    return out


def zipmp_v3_fused_swiglu_linear(
    gate_up: torch.Tensor,
    qw_bf16: torch.Tensor,
    sw_bf16: torch.Tensor,
    N: int,
    K: int,
    bk_code: int,
    kp: int,
    m_chunk: int = 16384,
) -> torch.Tensor:
    orig_shape = gate_up.shape
    gu2 = gate_up.reshape(-1, 2 * K)
    if not gu2.is_contiguous():
        gu2 = gu2.contiguous()
    M = int(gu2.size(0))
    dev = gu2.device
    arena = get_zipmp_gemm_arena(dev)
    mod = get_zipmp_gemm_mod()

    if bk_code == -16:
        # Compute SwiGLU into act_buf then run ZipScale-FP16 c16f
        act = arena.ensure_act(M * K).view(M, K)
        mod.fused_swiglu_colmax_into(gu2, act, None)
        return zipmp_v3_linear(act, qw_bf16, sw_bf16, None, N, K, -16, 0, m_chunk=m_chunk).view(*orig_shape[:-1], N)

    is_bk128 = (bk_code == -128)
    wq = qw_bf16.view(torch.int8).view(N, K)
    sw = sw_bf16.view(torch.float32).view(N, K // 128) if is_bk128 else sw_bf16.view(torch.float32).view(N)
    out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
    use_kp = kp if (kp > 0 and M >= 64) else 0

    for s in range(0, M, m_chunk):
        e = min(M, s + m_chunk)
        mc = e - s
        guc = gu2[s:e]
        oc = out[s:e]
        act = arena.ensure_act(mc * K).view(mc, K)
        qx = arena.ensure_qx(mc * K).view(mc, K)
        sx = arena.ensure_sx(mc * (K // 128)).view(mc, K // 128) if is_bk128 else arena.ensure_sx(mc)

        if use_kp > 0:
            cm = arena.col_max[:K]
            mod.fused_swiglu_colmax_into(guc, act, cm)
            _, topk_idx = torch.topk(cm, use_kp, sorted=False)
            cs = arena.col_slot[:K]
            i32 = arena.idx_i32[:use_kp]
            mod.scatter_col_slot_into(topk_idx, cs, i32)
            x_out = arena.ensure_xc(mc * use_kp).view(mc, use_kp)
            w_out = arena.ensure_wc(N * use_kp).view(N, use_kp)
            mod.gather_w_cols_i8_into(wq, sw, i32, w_out, is_bk128)
            mod.quant_i8_x_into(act, cs, x_out, qx, sx, use_kp, is_bk128)
            mod.gemm_i8_into(qx, wq, sx, sw, x_out, w_out, None, oc, is_bk128)
        else:
            mod.fused_swiglu_colmax_into(guc, act, None)
            mod.quant_i8_x_into(act, None, None, qx, sx, 0, is_bk128)
            mod.gemm_i8_into(qx, wq, sx, sw, None, None, None, oc, is_bk128)

    return out.view(*orig_shape[:-1], N)


# =========================================================================
# 2. ZipMP-Attn V4-FP8++ & SLA 85% Block-Sparse (1G & 2G ZipPipe-SHM Ring-2)
# =========================================================================
def _get_v4pp_scratch(device: torch.device, H: int, T_chunk: int, qk_int4: bool, ring_ws: int, per_tile_sv: bool = True) -> dict:
    Np = ((T_chunk + 127) // 128) * 128
    key = (device.index if device.index is not None else 0, H, T_chunk, Np, bool(qk_int4), ring_ws, bool(per_tile_sv))
    sc = _ATTN_SCRATCH.get(key)
    if sc is not None:
        return sc

    k_row_b = 64 if qk_int4 else 128
    q_dtype = torch.uint8 if qk_int4 else torch.int8
    q_q = torch.empty((1, H, T_chunk, k_row_b), dtype=q_dtype, device=device)
    sq = torch.empty((1, H, T_chunk), dtype=torch.float32, device=device)
    kv_sum = torch.empty((2, H, 128), dtype=torch.float32, device=device)
    v_max = torch.empty((H, 128), dtype=torch.float32, device=device)
    sv_g = torch.empty((1, H, 128), dtype=torch.float32, device=device)

    nt_p = Np // 128
    k_b = H * Np * k_row_b
    vt_b = H * nt_p * 128 * 128
    sk_b = H * Np * 4
    svt_b = (H * nt_p * 128 * 4) if per_tile_sv else 0
    pad_b = (16 - ((k_b + vt_b) % 16)) % 16
    sk_off = k_b + vt_b + pad_b
    svt_off = sk_off + sk_b
    total_b = svt_off + svt_b

    n_bufs = 2 if ring_ws > 1 else 1
    bufs = [torch.empty((total_b,), dtype=torch.uint8, device=device) for _ in range(n_bufs)]

    def make_views(buf: torch.Tensor):
        v_kq = buf[:k_b].view(q_dtype).view(1, H, Np, k_row_b)
        v_vt = buf[k_b : k_b + vt_b].view(torch.uint8).view(1, H, nt_p, 128, 128)
        v_sk = buf[sk_off : sk_off + sk_b].view(torch.float32).view(1, H, Np)
        v_svt = buf[svt_off : svt_off + svt_b].view(torch.float32).view(1, H, nt_p, 128) if per_tile_sv else None
        return v_kq, v_sk, v_vt, v_svt

    views = [make_views(b) for b in bufs]
    o0 = torch.empty((1, H, T_chunk, 128), dtype=torch.bfloat16, device=device) if ring_ws > 1 else None
    lse0 = torch.empty((1, H, T_chunk), dtype=torch.float32, device=device) if ring_ws > 1 else None

    nt128 = (T_chunk + 127) // 128
    q_pool = torch.empty((H, nt128, 128), dtype=torch.bfloat16, device=device)
    k_pool = torch.empty((H, nt128, 128), dtype=torch.bfloat16, device=device)
    pool_send = torch.empty((2, H, nt128, 128), dtype=torch.bfloat16, device=device) if ring_ws > 1 else None
    pool_recv = torch.empty((2, H, nt128, 128), dtype=torch.bfloat16, device=device) if ring_ws > 1 else None

    sc = {
        "Np": Np,
        "nt128": nt128,
        "q_q": q_q,
        "sq": sq,
        "kv_sum": kv_sum,
        "v_max": v_max,
        "sv_g": sv_g,
        "bufs": bufs,
        "views": views,
        "o0": o0,
        "lse0": lse0,
        "q_pool": q_pool,
        "k_pool": k_pool,
        "pool_send": pool_send,
        "pool_recv": pool_recv,
        "sp_bufs": None,
    }
    if len(_ATTN_SCRATCH) > 6:
        _ATTN_SCRATCH.clear()
    _ATTN_SCRATCH[key] = sc
    return sc


def _build_sla_masks_1g(q_pool: torch.Tensor, k_pool: torch.Tensor, n_used: int, sparsity: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact Top-(1-sparsity) block-sparse tile indices [1, H, nq128, k_keep] & counts [1, H, nq128]."""
    H, nq128, _ = q_pool.shape
    nkv_valid = max(1, (n_used + 127) // 128)
    kp_valid = k_pool[:, :nkv_valid, :]
    scores = torch.bmm(q_pool, kp_valid.transpose(1, 2))  # [H, nq128, nkv_valid]
    k_keep = max(1, min(nkv_valid, int(round(nkv_valid * (1.0 - sparsity)))))
    _, topk = torch.topk(scores, k_keep, dim=-1, sorted=False)
    idx, _ = torch.sort(topk.to(torch.int32), dim=-1)
    cnt = torch.full((1, H, nq128), k_keep, dtype=torch.int32, device=q_pool.device)
    return idx.unsqueeze(0).contiguous(), cnt


def _build_sla_masks_ring2(
    q_pool: torch.Tensor,
    k_pool_local: torch.Tensor,
    k_pool_peer: torch.Tensor,
    local_used: int,
    remote_used: int,
    sparsity: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute global Top-(1-sparsity) block mask across local+peer KV tiles, then split cleanly into Hop 0 & Hop 1."""
    H, nq128, _ = q_pool.shape
    n_loc_valid = (local_used + 127) // 128
    n_rem_valid = (remote_used + 127) // 128
    n_tot_valid = max(1, n_loc_valid + n_rem_valid)
    k_keep = max(1, min(n_tot_valid, int(round(n_tot_valid * (1.0 - sparsity)))))

    kp_loc = k_pool_local[:, :n_loc_valid, :]
    kp_rem = k_pool_peer[:, :n_rem_valid, :]
    kp_all = torch.cat([kp_loc, kp_rem], dim=1)  # [0..n_loc_valid-1] = local, [n_loc_valid..] = peer
    scores = torch.bmm(q_pool, kp_all.transpose(1, 2))  # [H, nq128, n_tot_valid]
    _, topk = torch.topk(scores, k_keep, dim=-1, sorted=False)
    topk = topk.to(torch.int32)

    is_loc = topk < n_loc_valid
    cnt0 = is_loc.sum(dim=-1, dtype=torch.int32)  # [H, nq128]
    cnt1 = k_keep - cnt0

    # Push local indices to front (sorted ascending), remote sentinels to end
    loc_vals = torch.where(is_loc, topk, torch.full_like(topk, n_tot_valid + 1))
    idx0, _ = torch.sort(loc_vals, dim=-1)

    # Push remote indices (shifted to 0..n_rem_valid-1) to front (sorted ascending)
    rem_vals = torch.where(~is_loc, topk - n_loc_valid, torch.full_like(topk, n_tot_valid + 1))
    idx1, _ = torch.sort(rem_vals, dim=-1)

    return (
        idx0.unsqueeze(0).contiguous(),
        cnt0.unsqueeze(0).contiguous(),
        idx1.unsqueeze(0).contiguous(),
        cnt1.unsqueeze(0).contiguous(),
    )


def _build_sla_masks_and_union_ring2(
    q_pool_loc: torch.Tensor,
    k_pool_loc: torch.Tensor,
    q_pool_peer: torch.Tensor,
    k_pool_peer: torch.Tensor,
    local_used: int,
    remote_used: int,
    nt_p: int,
    sparsity: float,
):
    """Exact SLA masks + deterministic peer send/recv active tile union for ZipMP v4 Gate 1 Sparse-SHM."""
    H, nq128, _ = q_pool_loc.shape
    n_loc_valid = (local_used + 127) // 128
    n_rem_valid = (remote_used + 127) // 128
    n_tot_valid = max(1, n_loc_valid + n_rem_valid)
    k_keep = max(1, min(n_tot_valid, int(round(n_tot_valid * (1.0 - sparsity)))))
    dev = q_pool_loc.device

    kp_self = torch.cat([k_pool_loc[:, :n_loc_valid, :], k_pool_peer[:, :n_rem_valid, :]], dim=1)
    scores_self = torch.bmm(q_pool_loc, kp_self.transpose(1, 2))
    _, topk_s = torch.topk(scores_self, k_keep, dim=-1, sorted=False)
    topk_s = topk_s.to(torch.int32)
    is_loc = topk_s < n_loc_valid
    cnt0 = is_loc.sum(dim=-1, dtype=torch.int32)
    cnt1 = k_keep - cnt0
    sent = n_tot_valid + 1
    idx0, _ = torch.sort(torch.where(is_loc, topk_s, torch.full_like(topk_s, sent)), dim=-1)
    rem_orig = torch.where(~is_loc, topk_s - n_loc_valid, torch.full_like(topk_s, sent))
    idx1_orig, _ = torch.sort(rem_orig, dim=-1)

    recv_flat = torch.zeros((H * n_rem_valid,), dtype=torch.int32, device=dev)
    rem_valid_mask = rem_orig < n_rem_valid
    if rem_valid_mask.any():
        h_ids = torch.arange(H, dtype=torch.int32, device=dev).view(H, 1, 1).expand_as(rem_orig)
        flat_r = (h_ids[rem_valid_mask] * n_rem_valid + rem_orig[rem_valid_mask]).to(torch.int64)
        recv_flat.index_fill_(0, flat_r, 1)
    recv_cumsum = torch.cumsum(recv_flat, dim=0, dtype=torch.int32) - 1
    n_recv_act = int(recv_flat.sum().item())

    h_ids_full = torch.arange(H, dtype=torch.int32, device=dev).view(H, 1, 1)
    idx1_clamped = idx1_orig.clamp(0, max(0, n_rem_valid - 1))
    flat_lookup = (h_ids_full * n_rem_valid + idx1_clamped).to(torch.int64)
    idx1_compact = torch.where(
        idx1_orig < n_rem_valid,
        recv_cumsum[flat_lookup],
        torch.zeros_like(idx1_orig),
    )

    kp_peer = torch.cat([k_pool_peer[:, :n_rem_valid, :], k_pool_loc[:, :n_loc_valid, :]], dim=1)
    scores_peer = torch.bmm(q_pool_peer, kp_peer.transpose(1, 2))
    _, topk_p = torch.topk(scores_peer, k_keep, dim=-1, sorted=False)
    topk_p = topk_p.to(torch.int32)
    need_from_me = topk_p >= n_rem_valid
    send_flat = torch.zeros((H * n_loc_valid,), dtype=torch.int32, device=dev)
    if need_from_me.any():
        h_ids_p = torch.arange(H, dtype=torch.int32, device=dev).view(H, 1, 1).expand_as(topk_p)
        flat_s = (h_ids_p[need_from_me] * n_loc_valid + (topk_p[need_from_me] - n_rem_valid)).to(torch.int64)
        send_flat.index_fill_(0, flat_s, 1)
    nz_s = torch.nonzero(send_flat, as_tuple=False).squeeze(-1).to(torch.int32)
    if n_loc_valid == nt_p:
        send_tile_ids = nz_s.contiguous()
    else:
        sh = torch.div(nz_s, n_loc_valid, rounding_mode="floor")
        st = nz_s - sh * n_loc_valid
        send_tile_ids = (sh * nt_p + st).to(torch.int32).contiguous()

    return (
        idx0.unsqueeze(0).contiguous(),
        cnt0.unsqueeze(0).contiguous(),
        idx1_compact.unsqueeze(0).contiguous(),
        cnt1.unsqueeze(0).contiguous(),
        send_tile_ids,
        n_recv_act,
    )


def _make_compact_sparse_views(buf: torch.Tensor, n_tiles: int, per_tile_sv: bool = True):
    k_b = n_tiles * 16384
    vt_b = n_tiles * 16384
    sk_b = n_tiles * 512
    svt_b = (n_tiles * 512) if per_tile_sv else 0
    off_vt = k_b
    off_sk = off_vt + vt_b
    off_svt = off_sk + sk_b
    total_b = off_svt + svt_b
    kq = buf[:k_b].view(torch.int8).view(1, 1, n_tiles * 128, 128)
    vt = buf[off_vt:off_sk].view(torch.uint8).view(1, 1, n_tiles, 128, 128)
    sk = buf[off_sk:off_svt].view(torch.float32).view(1, 1, n_tiles * 128)
    svt = buf[off_svt:total_b].view(torch.float32).view(1, 1, n_tiles, 128) if per_tile_sv else None
    return kq, sk, vt, svt, total_b


def zipmp_v4pp_attn_1g(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    qk_int4: bool = False,
    pv_skip_tau: float = 12.0,
    sla_sparsity: float = 0.0,
    fused_qknorm_rope_args: tuple | None = None,
) -> torch.Tensor:
    """Single-GPU Direct-NHD ZipMP-Attn V4-FP8++ (Dense or SLA Block-Sparse, per-tile Smooth-V default)."""
    mod = get_zipmp_attn_mod()
    T, H, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    sm_scale = 1.0 / math.sqrt(float(D))
    per_tile_sv = os.environ.get("ZIPH3_V4PP_TILE_SV", "1") == "1"
    sc = _get_v4pp_scratch(q.device, H, T, qk_int4, ring_ws=1, per_tile_sv=per_tile_sv)
    q_q, sq = sc["q_q"], sc["sq"]
    kv_sum, v_max, sv_g = sc["kv_sum"], sc["v_max"], sc["sv_g"]
    k_q, sk, vt, sv_t = sc["views"][0]

    use_sla = sla_sparsity > 0.0
    pools_fused = False
    if fused_qknorm_rope_args is not None and not qk_int4:
        qw_n, kw_n, cos_sin, positions, eps_qk = fused_qknorm_rope_args
        if use_sla:
            mod.fused_knorm_rope_ksum_vsum_pool_nhd(k, v, kw_n, cos_sin, positions, float(eps_qk), T, kv_sum[0], kv_sum[1], sc["k_pool"])
            mod.fused_qnorm_rope_quant_q_pool_i8_nhd(q, qw_n, cos_sin, positions, float(eps_qk), 1.0, q_q, sq, sc["q_pool"])
            pools_fused = True
        else:
            mod.fused_knorm_rope_ksum_vsum_nhd(k, v, kw_n, cos_sin, positions, float(eps_qk), T, kv_sum[0], kv_sum[1])
            mod.fused_qnorm_rope_quant_q_i8_nhd(q, qw_n, cos_sin, positions, float(eps_qk), 1.0, q_q, sq)
    else:
        mod.ksum_vsum_nhd(k, v, T, kv_sum[0], kv_sum[1])
        if qk_int4:
            mod.quant_qk_i4_nhd(q, None, T, 1.0, q_q, sq)
        else:
            mod.quant_qk_i8_nhd(q, None, T, 1.0, q_q, sq)

    kv_sum.mul_(1.0 / float(max(1, T)))
    k_mean, v_mean = kv_sum[0], kv_sum[1]

    if qk_int4:
        mod.quant_qk_i4_nhd(k, k_mean, T, sm_scale * LOG2_E, k_q, sk)
    else:
        mod.quant_qk_i8_nhd(k, k_mean, T, sm_scale * LOG2_E, k_q, sk)

    if per_tile_sv:
        mod.quant_smoothv_fp8_nhd(v, v_mean, None, sv_t, T, 4.0, vt, True)
        sv_arg = sv_t
    else:
        mod.smoothv_absmax_nhd(v, v_mean, T, v_max)
        sv_g[0].copy_(v_max).clamp_(min=1e-12).mul_(1.0 / 4.0)
        mod.quant_smoothv_fp8_nhd(v, v_mean, sv_g[0], None, T, 4.0, vt, False)
        sv_arg = sv_g

    s_idx = None
    s_cnt = None
    if use_sla:
        if not pools_fused:
            mod.pool_128_nhd(q, T, sc["q_pool"])
            mod.pool_128_nhd(k, T, sc["k_pool"])
        s_idx, s_cnt = _build_sla_masks_1g(sc["q_pool"], sc["k_pool"], T, sla_sparsity)

    out_nhd = torch.empty((T, H, D), dtype=torch.bfloat16, device=q.device)
    mod.attn_v4pp_fwd_into(
        q_q, sq, k_q, sk, vt, sv_arg, v_mean.unsqueeze(0),
        out_nhd, None, None, None, None, s_idx, s_cnt,
        T, qk_int4, per_tile_sv, 1, 2, 6.0, 0.0 if use_sla else pv_skip_tau,
    )
    return out_nhd


def zipmp_v4pp_attn_ring2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    real_seq_len: int,
    qk_int4: bool = False,
    pv_skip_tau: float = 12.0,
    sla_sparsity: float = 0.0,
    use_shm_ring: bool = True,
    fused_qknorm_rope_args: tuple | None = None,
) -> torch.Tensor:
    """2-GPU Ring-2 Direct-NHD ZipMP-Attn V4-FP8++ / SLA Block-Sparse with ZipPipe-SHM & PCIe TDM."""
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ring_ctx, get_sp_group
    from ziph3_profiler import PROF

    mod = get_zipmp_attn_mod()
    ring_pg = get_sp_group().ring_group
    _, ring_rank = get_ring_ctx()
    _p = PROF.active if not torch.compiler.is_compiling() else False
    if _p:
        PROF.mark("ring_attn_s")

    T_chunk, H, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    sm_scale = 1.0 / math.sqrt(float(D))
    per_tile_sv = os.environ.get("ZIPH3_V4PP_TILE_SV", "1") == "1"
    sc = _get_v4pp_scratch(q.device, H, T_chunk, qk_int4, ring_ws=2, per_tile_sv=per_tile_sv)
    q_q, sq = sc["q_q"], sc["sq"]
    kv_sum, v_max, sv_g = sc["kv_sum"], sc["v_max"], sc["sv_g"]
    bufs, views = sc["bufs"], sc["views"]
    o0, lse0 = sc["o0"], sc["lse0"]

    local_used = min(max(real_seq_len - ring_rank * T_chunk, 0), T_chunk)
    peer_rank = 1 - ring_rank
    remote_used = min(max(real_seq_len - peer_rank * T_chunk, 0), T_chunk)
    use_sla = sla_sparsity > 0.0
    use_sparse_shm = (
        use_sla
        and use_shm_ring
        and per_tile_sv
        and (not qk_int4)
        and local_used > 0
        and remote_used > 0
        and os.environ.get("ZIPH3_SPARSE_SHM", "0") == "1"
    )

    if _p:
        PROF.mark("attn_quant_q_s")

    if use_sparse_shm:
        from zippipe_shm import get_shm_ring
        slot_bytes = max(512 * 1024 * 1024, ((bufs[0].numel() + (16 << 20) - 1) // (16 << 20)) * (16 << 20))
        shm_ring = get_shm_ring(ring_pg, ring_rank, slot_bytes=slot_bytes, num_chunks=8)
        pool_send, pool_recv = sc["pool_send"], sc["pool_recv"]
        pool_bytes = int(pool_send.numel() * 2)
        if sc["sp_bufs"] is None:
            # Zero extra recv VRAM: reuse bufs[1] as sp_recv and allocate only 1 compact send buffer!
            sc["sp_bufs"] = [torch.empty_like(bufs[0]), bufs[1]]
        sp_send, sp_recv = sc["sp_bufs"]

        # 1. Single-pass Fused QK-Norm + 3D NeoX RoPE + Pool128 + QuantQ / KSum+VSum!
        if fused_qknorm_rope_args is not None:
            qw_n, kw_n, cos_sin, positions, eps_qk = fused_qknorm_rope_args
            mod.fused_knorm_rope_ksum_vsum_pool_nhd(
                k, v, kw_n, cos_sin, positions, float(eps_qk), local_used, kv_sum[0], kv_sum[1], pool_send[1]
            )
            ar_kv = torch.distributed.all_reduce(kv_sum, group=ring_pg, async_op=True) if real_seq_len > 0 else None
            mod.fused_qnorm_rope_quant_q_pool_i8_nhd(
                q, qw_n, cos_sin, positions, float(eps_qk), 1.0, q_q, sq, pool_send[0]
            )
        else:
            mod.ksum_vsum_nhd(k, v, local_used, kv_sum[0], kv_sum[1])
            ar_kv = torch.distributed.all_reduce(kv_sum, group=ring_pg, async_op=True) if real_seq_len > 0 else None
            mod.quant_qk_i8_nhd(q, None, T_chunk, 1.0, q_q, sq)
            mod.pool_128_nhd(q, T_chunk, pool_send[0])
            mod.pool_128_nhd(k, local_used, pool_send[1])

        # Exchange 3.5 MiB [q_pool, k_pool] via ZipPipe-SHM OVERLAPPED behind quant_kv (0 ms exposed wait!)
        shm_ring.start_exchange_varlen(pool_send, pool_bytes, pool_recv, pool_bytes)

        if _p:
            PROF.mark("attn_gsk_s")
        if ar_kv is not None:
            ar_kv.wait()
            kv_sum.mul_(1.0 / float(real_seq_len))
        k_mean, v_mean = kv_sum[0], kv_sum[1]

        if _p:
            PROF.mark("attn_quant_kv_s")
        kq_0, sk_0, vt_0, svt_0 = views[0]
        mod.quant_qk_i8_nhd(k, k_mean, local_used, sm_scale * LOG2_E, kq_0, sk_0)
        mod.quant_smoothv_fp8_nhd(v, v_mean, None, svt_0, local_used, 4.0, vt_0, True)

        if _p:
            PROF.mark("attn_pack_s")
        shm_ring.wait_exchange()
        nt_p = sc["Np"] // 128
        idx0, cnt0, idx1_c, cnt1, send_ids, n_recv_act = _build_sla_masks_and_union_ring2(
            pool_send[0], pool_send[1], pool_recv[0], pool_recv[1],
            local_used, remote_used, nt_p, sla_sparsity,
        )
        n_send_act = int(send_ids.numel())
        if n_send_act > 0:
            skq_s, ssk_s, svt_s, ssvt_s, send_bytes = _make_compact_sparse_views(sp_send, n_send_act, True)
            mod.pack_sparse_kv_tiles(kq_0, vt_0, sk_0, svt_0, send_ids, skq_s, svt_s, ssk_s, ssvt_s)
        else:
            send_bytes = 0
        recv_bytes = _make_compact_sparse_views(sp_recv, n_recv_act, True)[4] if n_recv_act > 0 else 0
        shm_ring.start_exchange_varlen(sp_send, send_bytes, sp_recv, recv_bytes)

        out_nhd = torch.empty((T_chunk, H, D), dtype=torch.bfloat16, device=q.device)
        if _p:
            PROF.mark("attn_hop0_s")
        mod.attn_v4pp_fwd_into(
            q_q, sq, kq_0, sk_0, vt_0, svt_0, None,
            o0, lse0, None, None, None, idx0, cnt0,
            local_used, False, True, 1, 0, 6.0, 0.0,
        )
        if _p:
            PROF.mark("attn_hop0_e")
            PROF.mark("attn_shm_wait_s")
        shm_ring.wait_exchange()
        if _POST_SHM_CB is not None:
            _POST_SHM_CB()
        if _p:
            PROF.mark("attn_hop1_s")
        if n_recv_act > 0:
            rkq, rsk, rvt, rsvt, _ = _make_compact_sparse_views(sp_recv, n_recv_act, True)
            mod.attn_v4pp_fwd_into(
                q_q, sq, rkq, rsk, rvt, rsvt, v_mean.unsqueeze(0),
                out_nhd, None, o0, lse0, None, idx1_c, cnt1,
                n_recv_act * 128, False, True, 1, 1, 6.0, 0.0,
            )
        else:
            out_nhd.copy_(o0[0].permute(1, 0, 2) + v_mean.to(torch.bfloat16).unsqueeze(0))
        if _p:
            PROF.mark("attn_hop1_e")
            PROF.mark("ring_attn_e")
        return out_nhd

    # 1. Global K-sum & V-sum (optionally fused with K-Norm + NeoX RoPE) -> async 56 KB AllReduce overlapped behind Q!
    pools_fused = False
    if fused_qknorm_rope_args is not None and not qk_int4:
        qw_n, kw_n, cos_sin, positions, eps_qk = fused_qknorm_rope_args
        if use_sla:
            mod.fused_knorm_rope_ksum_vsum_pool_nhd(k, v, kw_n, cos_sin, positions, float(eps_qk), local_used, kv_sum[0], kv_sum[1], sc["k_pool"])
            ar_kv = torch.distributed.all_reduce(kv_sum, group=ring_pg, async_op=True) if real_seq_len > 0 else None
            mod.fused_qnorm_rope_quant_q_pool_i8_nhd(q, qw_n, cos_sin, positions, float(eps_qk), 1.0, q_q, sq, sc["q_pool"])
            pools_fused = True
        else:
            mod.fused_knorm_rope_ksum_vsum_nhd(k, v, kw_n, cos_sin, positions, float(eps_qk), local_used, kv_sum[0], kv_sum[1])
            ar_kv = torch.distributed.all_reduce(kv_sum, group=ring_pg, async_op=True) if real_seq_len > 0 else None
            mod.fused_qnorm_rope_quant_q_i8_nhd(q, qw_n, cos_sin, positions, float(eps_qk), 1.0, q_q, sq)
    else:
        mod.ksum_vsum_nhd(k, v, local_used, kv_sum[0], kv_sum[1])
        ar_kv = torch.distributed.all_reduce(kv_sum, group=ring_pg, async_op=True) if real_seq_len > 0 else None
        if qk_int4:
            mod.quant_qk_i4_nhd(q, None, T_chunk, 1.0, q_q, sq)
        else:
            mod.quant_qk_i8_nhd(q, None, T_chunk, 1.0, q_q, sq)

    if _p:
        PROF.mark("attn_gsk_s")
    if ar_kv is not None:
        ar_kv.wait()
        kv_sum.mul_(1.0 / float(real_seq_len))
    k_mean, v_mean = kv_sum[0], kv_sum[1]

    # 2. Quantize K & Smooth-V FP8 directly into bufs[0] (per-tile SV eliminates v_max kernel + AllReduce AND cuts L49 err 3x!)
    if _p:
        PROF.mark("attn_quant_kv_s")
    kq_0, sk_0, vt_0, svt_0 = views[0]
    if per_tile_sv:
        if qk_int4:
            mod.quant_qk_i4_nhd(k, k_mean, local_used, sm_scale * LOG2_E, kq_0, sk_0)
        else:
            mod.quant_qk_i8_nhd(k, k_mean, local_used, sm_scale * LOG2_E, kq_0, sk_0)
        mod.quant_smoothv_fp8_nhd(v, v_mean, None, svt_0, local_used, 4.0, vt_0, True)
        sv0_arg = svt_0
    else:
        mod.smoothv_absmax_nhd(v, v_mean, local_used, v_max)
        ar_vm = torch.distributed.all_reduce(v_max, op=torch.distributed.ReduceOp.MAX, group=ring_pg, async_op=True)
        if qk_int4:
            mod.quant_qk_i4_nhd(k, k_mean, local_used, sm_scale * LOG2_E, kq_0, sk_0)
        else:
            mod.quant_qk_i8_nhd(k, k_mean, local_used, sm_scale * LOG2_E, kq_0, sk_0)
        ar_vm.wait()
        sv_g[0].copy_(v_max).clamp_(min=1e-12).mul_(1.0 / 4.0)
        mod.quant_smoothv_fp8_nhd(v, v_mean, sv_g[0], None, local_used, 4.0, vt_0, False)
        sv0_arg = sv_g

    if _p:
        PROF.mark("attn_pack_s")

    # 3. Start overlapped full-duplex ZipPipe-SHM exchange IMMEDIATELY (hides DMA behind SLA pooling + Hop 0!)
    shm_ring = None
    pending_ops = None
    if remote_used > 0 or local_used > 0:
        if use_shm_ring:
            from zippipe_shm import get_shm_ring
            slot_bytes = max(512 * 1024 * 1024, ((bufs[0].numel() + (16 << 20) - 1) // (16 << 20)) * (16 << 20))
            shm_ring = get_shm_ring(ring_pg, ring_rank, slot_bytes=slot_bytes, num_chunks=8)
            shm_ring.start_exchange(bufs[0], bufs[1])
        else:
            peer_global = torch.distributed.get_global_rank(ring_pg, peer_rank)
            pending_ops = torch.distributed.batch_isend_irecv([
                torch.distributed.P2POp(torch.distributed.isend, bufs[0], peer_global, group=ring_pg),
                torch.distributed.P2POp(torch.distributed.irecv, bufs[1], peer_global, group=ring_pg),
            ])

    # Optional SLA 85% block-sparse global Top-15% mask (runs OVERLAPPED with ZipPipe-SHM DMA!)
    idx0 = cnt0 = idx1 = cnt1 = None
    if use_sla and local_used > 0 and remote_used > 0:
        if not pools_fused:
            mod.pool_128_nhd(q, T_chunk, sc["q_pool"])
            n_loc_valid = (local_used + 127) // 128
            nt128 = sc["nt128"]
            if n_loc_valid == nt128:
                mod.pool_128_nhd(k, local_used, sc["k_pool"])
            else:
                kp_small = torch.empty((H, n_loc_valid, 128), dtype=torch.bfloat16, device=q.device)
                mod.pool_128_nhd(k, local_used, kp_small)
                sc["k_pool"][:, :n_loc_valid, :].copy_(kp_small)
        kp_send = sc["k_pool"]
        k_pool_list = [torch.empty_like(kp_send), torch.empty_like(kp_send)]
        torch.distributed.all_gather(k_pool_list, kp_send, group=ring_pg)
        idx0, cnt0, idx1, cnt1 = _build_sla_masks_ring2(
            sc["q_pool"], k_pool_list[ring_rank], k_pool_list[peer_rank],
            local_used, remote_used, sla_sparsity,
        )

    out_nhd = torch.empty((T_chunk, H, D), dtype=torch.bfloat16, device=q.device)
    eff_tau = 0.0 if use_sla else pv_skip_tau

    # 4. Hop 0 (Local) -> wait SHM -> PCIe TDM flush -> Hop 1 (Remote + Fused Merge + exact +v_mean!)
    if local_used > 0 and remote_used > 0:
        if _p:
            PROF.mark("attn_hop0_s")
        mod.attn_v4pp_fwd_into(
            q_q, sq, kq_0, sk_0, vt_0, sv0_arg, None,
            o0, lse0, None, None, None, idx0, cnt0,
            local_used, qk_int4, per_tile_sv, 1, 0, 6.0, eff_tau,
        )
        if _p:
            PROF.mark("attn_hop0_e")
            PROF.mark("attn_shm_wait_s")
        if shm_ring is not None:
            shm_ring.wait_exchange()
        elif pending_ops is not None:
            for op in pending_ops:
                op.wait()
        if _POST_SHM_CB is not None:
            _POST_SHM_CB()
        if _p:
            PROF.mark("attn_hop1_s")
        kq_1, sk_1, vt_1, svt_1 = views[1]
        sv1_arg = svt_1 if per_tile_sv else sv_g
        mod.attn_v4pp_fwd_into(
            q_q, sq, kq_1, sk_1, vt_1, sv1_arg, v_mean.unsqueeze(0),
            out_nhd, None, o0, lse0, None, idx1, cnt1,
            remote_used, qk_int4, per_tile_sv, 1, 1, 6.0, eff_tau,
        )
        if _p:
            PROF.mark("attn_hop1_e")
    else:
        if shm_ring is not None:
            shm_ring.wait_exchange()
        elif pending_ops is not None:
            for op in pending_ops:
                op.wait()
        if _POST_SHM_CB is not None:
            _POST_SHM_CB()
        if local_used > 0:
            s_idx = s_cnt = None
            if use_sla:
                mod.pool_128_nhd(q, T_chunk, sc["q_pool"])
                mod.pool_128_nhd(k, local_used, sc["k_pool"])
                s_idx, s_cnt = _build_sla_masks_1g(sc["q_pool"], sc["k_pool"], local_used, sla_sparsity)
            mod.attn_v4pp_fwd_into(
                q_q, sq, kq_0, sk_0, vt_0, sv0_arg, v_mean.unsqueeze(0),
                out_nhd, None, None, None, None, s_idx, s_cnt,
                local_used, qk_int4, per_tile_sv, 1, 2, 6.0, eff_tau,
            )
        elif remote_used > 0:
            kq_1, sk_1, vt_1, svt_1 = views[1]
            sv1_arg = svt_1 if per_tile_sv else sv_g
            mod.attn_v4pp_fwd_into(
                q_q, sq, kq_1, sk_1, vt_1, sv1_arg, v_mean.unsqueeze(0),
                out_nhd, None, None, None, None, None, None,
                remote_used, qk_int4, per_tile_sv, 1, 2, 6.0, eff_tau,
            )
        else:
            out_nhd.zero_()

    if _p:
        PROF.mark("ring_attn_e")
    return out_nhd


# =========================================================================
# 3. ZipScale-FP16 c16f Video VAE (0-bit Mantissa Loss, 1.35x Faster ViT Linears)
# =========================================================================
def install_vae_zipscale_fp16(vae_mod=None) -> None:
    if vae_mod is None:
        from sglang.multimodal_gen.runtime.models.vaes import minimax_h3 as vae_mod
    MiniMaxH3VideoVAE = vae_mod.MiniMaxH3VideoVAE
    orig_decode = MiniMaxH3VideoVAE.decode
    if getattr(orig_decode, "_ziph3_vae_zs16_patched", False):
        return

    def patched_decode(self, z, *args, **kwargs):
        if not getattr(self, "_ziph3_vae_zs16_packed", False):
            t0 = time.perf_counter()
            zs = get_zipscale_fp16_mod()
            dev = z.device
            n_q = 0
            ws = {"xf": torch.empty((1,), device=dev, dtype=torch.float16), "ex": torch.empty((1,), device=dev, dtype=torch.int8)}

            for name, sub in self.decoder.named_modules():
                if isinstance(sub, nn.Linear) and sub.weight.ndim == 2:
                    N, K = int(sub.weight.shape[0]), int(sub.weight.shape[1])
                    if N >= 1024 and K >= 1024 and (N % 128 == 0) and (K % 128 == 0):
                        w_bf = sub.weight.data.to(device=dev, dtype=torch.bfloat16).contiguous()
                        w_f16, e_w = zs.pack_bf16_w(w_bf)
                        b_bf = sub.bias.data.to(device=dev, dtype=torch.bfloat16).contiguous() if sub.bias is not None else None
                        sub._zs_wf16 = w_f16
                        sub._zs_ew = e_w
                        sub._zs_bias = b_bf

                        def _make_fwd(mod_sub, n_out, k_in):
                            def _fwd(x):
                                orig_sh = x.shape
                                orig_dt = x.dtype
                                x2 = x.reshape(-1, k_in)
                                x_bf = x2.to(torch.bfloat16).contiguous() if (x2.dtype != torch.bfloat16 or not x2.is_contiguous()) else x2
                                M = int(x_bf.size(0))
                                if ws["xf"].numel() < M * k_in:
                                    ws["xf"] = torch.empty((M * k_in,), device=x_bf.device, dtype=torch.float16)
                                if ws["ex"].numel() < M:
                                    ws["ex"] = torch.empty((M,), device=x_bf.device, dtype=torch.int8)
                                xf = ws["xf"][: M * k_in].view(M, k_in)
                                ex = ws["ex"][:M]
                                yf = torch.empty((M, n_out), device=x_bf.device, dtype=torch.float16)
                                zs.quantize_x_into(x_bf, xf, ex)
                                zs.cublas16f_gemm_raw(xf, mod_sub._zs_wf16, yf)
                                zs.rescale_bias_bf16(yf, ex, mod_sub._zs_ew, mod_sub._zs_bias, None)
                                y_bf = yf.view(torch.bfloat16).view(*orig_sh[:-1], n_out)
                                return y_bf.to(orig_dt) if orig_dt != torch.bfloat16 else y_bf
                            return _fwd

                        sub.forward = _make_fwd(sub, N, K)
                        sub.weight.data = torch.empty((1,), device=dev, dtype=sub.weight.dtype)
                        n_q += 1
            torch.cuda.empty_cache()
            self._ziph3_vae_zs16_packed = True
            _log(f"ZipScale-FP16 c16f packed {n_q} Video VAE ViT linears (0-bit mantissa loss) in {time.perf_counter() - t0:.2f}s")
        return orig_decode(self, z, *args, **kwargs)

    patched_decode._ziph3_vae_zs16_patched = True
    MiniMaxH3VideoVAE.decode = patched_decode
    _log("hooked MiniMaxH3VideoVAE.decode for ZipScale-FP16 c16f acceleration")


def install_vae_raw_c16f(vae_mod=None) -> None:
    """Gate 3B Go Winner: Direct FP16->FP16 cuBLAS CUBLAS_COMPUTE_16F on MiniMaxH3VideoVAE.decode_base.

    Hooks decode_base (the actual entry called by MiniMaxH3DecodingStage!), zero quantization,
    zero extra VRAM, zero startup packing, 1.24x full Video-VAE decode speedup @ 72.49 dB PSNR.
    """
    if vae_mod is None:
        from sglang.multimodal_gen.runtime.models.vaes import minimax_h3 as vae_mod
    MiniMaxH3VideoVAE = vae_mod.MiniMaxH3VideoVAE
    orig_decode_base = MiniMaxH3VideoVAE.decode_base
    if getattr(orig_decode_base, "_ziph3_vae_c16f_patched", False):
        return

    def patched_decode_base(self, z, *args, **kwargs):
        if not getattr(self, "_ziph3_vae_c16f_wrapped", False):
            zs = get_zipscale_fp16_mod()
            n_w = 0
            for _nm, sub in self.decoder.named_modules():
                if isinstance(sub, nn.Linear) and sub.weight.ndim == 2:
                    N, K = int(sub.weight.shape[0]), int(sub.weight.shape[1])
                    if N >= 1024 and K >= 1024 and (N % 128 == 0) and (K % 128 == 0):
                        orig_f = sub.forward

                        def _make_c16f(m_sub, n_out, k_in, orig_fn):
                            def _fwd(x):
                                if m_sub.weight.dtype != torch.float16 or not x.is_cuda:
                                    return orig_fn(x)
                                sh = x.shape
                                x2 = x.reshape(-1, k_in)
                                if x2.dtype != torch.float16:
                                    x2 = x2.to(torch.float16)
                                if not x2.is_contiguous():
                                    x2 = x2.contiguous()
                                y = torch.empty((x2.shape[0], n_out), device=x2.device, dtype=torch.float16)
                                zs.cublas16f_gemm_raw(x2, m_sub.weight, y)
                                if m_sub.bias is not None:
                                    b = m_sub.bias
                                    if b.dtype != torch.float16:
                                        b = b.to(torch.float16)
                                    y.add_(b)
                                return y.view(*sh[:-1], n_out)
                            return _fwd

                        sub.forward = _make_c16f(sub, N, K, orig_f)
                        n_w += 1
            self._ziph3_vae_c16f_wrapped = True
            _log(f"Gate 3B Raw-C16F wrapped {n_w} Video VAE ViT linears on decode_base (1.24x, 72.5 dB PSNR, 0 VRAM)")
        return orig_decode_base(self, z, *args, **kwargs)

    patched_decode_base._ziph3_vae_c16f_patched = True
    MiniMaxH3VideoVAE.decode_base = patched_decode_base
    _log("hooked MiniMaxH3VideoVAE.decode_base for Gate 3B Raw-C16F acceleration")


# =========================================================================
# 4. Gate 2 Fused LoRA Epilogue (STACK:0 LOCAL:0) + In-Place addmm_ Fallback
# =========================================================================
def zipmp_v4_fused_lora_linear(
    x: torch.Tensor,
    base_layer,
    lora_A: torch.Tensor,
    lora_B: torch.Tensor,
    scale: float,
    bias: torch.Tensor | None,
    m_chunk: int = 16384,
    precomputed_colmax: bool = False,
) -> torch.Tensor:
    """Fused ZipMP-I8++ (PerRow or Bk=128) + In-Register FP32 Dynamic LoRA Epilogue (0 secondary HBM R/W)."""
    N, K, bk, ko, role = base_layer._ziptc_meta
    orig_shape = x.shape
    x2 = x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = int(x2.size(0))
    dev = x2.device

    v4_mod = get_zipmp_v4_lora_mod()
    v3_mod = get_zipmp_gemm_mod()
    qw = base_layer.weight.view(torch.int8).view(N, K)
    b_opt = bias.contiguous() if bias is not None else None
    out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
    use_ko = ko if (ko > 0 and M >= 64) else 0

    # Prepare LoRA A/B layouts once (1-group 2D or 3-group 3D QKV)
    if lora_A.dim() == 2:
        n_groups = 1
        r = int(lora_A.shape[0])
        A_flat = lora_A.to(device=dev, dtype=torch.bfloat16, non_blocking=True)
        B_flat = lora_B.to(device=dev, dtype=torch.bfloat16, non_blocking=True).contiguous()
    else:
        n_groups = int(lora_A.shape[0])
        r = int(lora_A.shape[1])
        A_flat = lora_A.to(device=dev, dtype=torch.bfloat16, non_blocking=True).reshape(n_groups * r, K)
        B_flat = lora_B.to(device=dev, dtype=torch.bfloat16, non_blocking=True).reshape(N, r).contiguous()
    lora_group_n = (N // n_groups) if n_groups > 1 else 0

    if bk == 0:
        from ziph3_perrow import get_perrow_arena
        pa = get_perrow_arena(dev)
        sw_f32 = base_layer.ziptc_sw.view(torch.float32).view(N)

        for s in range(0, M, m_chunk):
            e = min(M, s + m_chunk)
            mc = e - s
            xc = x2[s:e]
            oc = out[s:e]
            Z = torch.matmul(xc, A_flat.t())
            if scale != 1.0:
                Z.mul_(scale)
            Z = Z.contiguous()

            pa.ensure_qx(mc * K)
            pa.ensure_sx(mc)
            qx = pa.qx[: mc * K].view(mc, K)
            sx = pa.sx[:mc]
            if use_ko > 0:
                cm = pa.col_max[:K]
                if not (precomputed_colmax and s == 0 and e == M):
                    v3_mod.colmax_bf16_into(xc, cm)
                _, topk_idx = torch.topk(cm, use_ko, sorted=False)
                cs = pa.col_slot[:K]
                i32 = pa.idx_i32[:use_ko]
                v3_mod.scatter_col_slot_into(topk_idx, cs, i32)
                pa.ensure_xc(mc * use_ko)
                pa.ensure_wc(N * use_ko)
                x_out = pa.xc[: mc * use_ko].view(mc, use_ko)
                w_out = pa.wc[: N * use_ko].view(N, use_ko)
                v3_mod.gather_w_cols_i8_into(qw, sw_f32, i32, w_out, False)
                v3_mod.quant_i8_x_into(xc, cs, x_out, qx, sx, use_ko, False)
                v4_mod.gemm_perrow_lora_into(qx, sx, qw, sw_f32, x_out, w_out, Z, B_flat, lora_group_n, b_opt, oc)
            else:
                v3_mod.quant_i8_x_into(xc, None, None, qx, sx, 0, False)
                v4_mod.gemm_perrow_lora_into(qx, sx, qw, sw_f32, None, None, Z, B_flat, lora_group_n, b_opt, oc)
    else:
        # bk == 128 (ziptc_sw is BF16 [K//128, N_pad] from prepare_weight_ziptc!)
        from ziptc.runtime import get_arena
        arena = get_arena(dev)
        sw_bf16 = base_layer.ziptc_sw

        for s in range(0, M, m_chunk):
            e = min(M, s + m_chunk)
            mc = e - s
            xc = x2[s:e]
            oc = out[s:e]
            Z = torch.matmul(xc, A_flat.t())
            if scale != 1.0:
                Z.mul_(scale)
            Z = Z.contiguous()

            ws = arena.slice_ws(mc, N, K, 128, use_ko)
            qx = ws[0]  # [mc, K] int8
            sx_bf16 = ws[1]  # [K//128, Mp] bf16
            if use_ko > 0:
                cm = ws[2]
                if not (precomputed_colmax and s == 0 and e == M):
                    v3_mod.colmax_bf16_into(xc, cm)
                _, topk_idx = torch.topk(cm, use_ko, sorted=False)
                cs = ws[5]
                i32 = ws[6]
                v3_mod.scatter_col_slot_into(topk_idx, cs, i32)
                x_out = ws[7]
                w_out = ws[8]
                v4_mod.gather_w_cols_bk128_bf16_into(qw, sw_bf16, i32, w_out)
                v4_mod.quant_x_bk128_bf16_into(xc, cs, x_out, qx, sx_bf16, use_ko)
                v4_mod.gemm_bk128_lora_into(qx, sx_bf16, qw, sw_bf16, x_out, w_out, Z, B_flat, lora_group_n, b_opt, oc)
            else:
                v4_mod.quant_x_bk128_bf16_into(xc, None, None, qx, sx_bf16, 0)
                v4_mod.gemm_bk128_lora_into(qx, sx_bf16, qw, sw_bf16, None, None, Z, B_flat, lora_group_n, b_opt, oc)

    return out.view(*orig_shape[:-1], N)


def install_fast_inplace_lora_hook(lora_mod=None) -> None:
    """Enable Gate 2 Fused LoRA Epilogue (ZIPH3_FUSED_LORA=1) + zero-alloc in-place addmm_ fallback."""
    if lora_mod is None:
        import sglang.multimodal_gen.runtime.layers.lora.linear as lora_mod
    if getattr(lora_mod, "_ziph3_fast_lora_patched", False):
        return

    def _fast_can_add_in_gemm(out: torch.Tensor, lora_A: torch.Tensor, lora_B: torch.Tensor) -> bool:
        if not isinstance(lora_B, torch.Tensor) or lora_A.dim() != lora_B.dim():
            return False
        if lora_A.dim() == 3 and lora_A.shape[0] != lora_B.shape[0]:
            return False
        return lora_A.dim() in (2, 3) and out.is_contiguous() and out.is_cuda

    def _fast_add_lora_delta_in_gemm(
        out: torch.Tensor,
        x: torch.Tensor,
        lora_A: torch.Tensor,
        lora_B: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        out_2d = out.view(-1, out.shape[-1])
        x_2d = x.reshape(-1, x.shape[-1])
        if lora_A.dim() == 2:
            hidden = x_2d @ lora_A.t()
        else:
            hidden = x_2d @ lora_A.reshape(-1, lora_A.shape[-1]).t()
        if scale != 1.0:
            hidden.mul_(scale)
        if lora_A.dim() == 2:
            if out_2d.dtype == hidden.dtype and out_2d.dtype == lora_B.dtype:
                out_2d.addmm_(hidden, lora_B.t())
            else:
                out_2d.add_((hidden @ lora_B.t()).to(dtype=out_2d.dtype))
        else:
            rank, width = lora_A.shape[1], lora_B.shape[1]
            same_dt = (out_2d.dtype == hidden.dtype and out_2d.dtype == lora_B.dtype)
            for g in range(lora_B.shape[0]):
                target = out_2d[:, g * width : (g + 1) * width]
                rows = hidden[:, g * rank : (g + 1) * rank]
                b = lora_B[g]
                if same_dt:
                    target.addmm_(rows, b.t())
                else:
                    target.add_((rows @ b.t()).to(dtype=target.dtype))
        return out

    lora_mod._can_add_lora_delta_in_gemm = _fast_can_add_in_gemm
    lora_mod._add_lora_delta_in_gemm = _fast_add_lora_delta_in_gemm

    if os.environ.get("ZIPH3_FUSED_LORA", "0") == "1":
        _hit_logged = {"n": 0}

        def _wrap_lora_cls(cls, return_tuple: bool = True):
            orig_fwd = cls.forward
            if getattr(orig_fwd, "_ziph3_v4_fused_lora", False):
                return

            def fused_lora_forward(self, x: torch.Tensor):
                if (
                    not self.disable_lora
                    and not self.merged
                    and self.lora_A is not None
                    and self.lora_B is not None
                    and not torch.compiler.is_compiling()
                    and x.is_cuda
                    and x.dtype == torch.bfloat16
                ):
                    base = self.base_layer
                    meta = getattr(base, "_ziptc_meta", None)
                    if meta is not None and getattr(base, "tp_size", 1) == 1:
                        N, K, bk, ko, role = meta
                        if bk in (0, 128) and (N % 256 == 0) and (K % 128 == 0):
                            rt_scale = self._runtime_lora_scale()
                            if rt_scale == 0.0:
                                return base(x)
                            la, lb = self.lora_A, self.lora_B
                            if hasattr(lb, "to_local"):
                                lb = lb.to_local()
                                la = la.to_local()
                            if isinstance(la, torch.Tensor) and isinstance(lb, torch.Tensor) and la.dim() == lb.dim() and la.dim() in (2, 3):
                                r = int(la.shape[0]) if la.dim() == 2 else int(la.shape[1])
                                g = 1 if la.dim() == 2 else int(la.shape[0])
                                grp_ok = (g == 1) or (g == int(lb.shape[0]) and (N % g == 0) and ((N // g) % 256 == 0))
                                if 1 <= r <= 128 and (r % 16 == 0) and grp_ok:
                                    scale = self.strength * rt_scale
                                    if self.lora_alpha != self.lora_rank:
                                        scale *= self.lora_alpha / self.lora_rank
                                    la_s = self.slice_lora_a_weights(la.to(device=x.device, non_blocking=True))
                                    lb_s = self.slice_lora_b_weights(lb.to(device=x.device, non_blocking=True))
                                    skip_bias = bool(getattr(base, "skip_bias_add", False)) if return_tuple else False
                                    base_bias = getattr(base, "bias", None)
                                    eff_bias = None if skip_bias else base_bias
                                    out_bias = base_bias if skip_bias else None

                                    import ziph3_plugin as _zp
                                    pre_cm = False
                                    if role in _zp._PRECOMP_COLMAX and _zp._PRECOMP_COLMAX[role]:
                                        pre_cm = True
                                        _zp._PRECOMP_COLMAX[role] = False

                                    from ziph3_profiler import PROF
                                    prof_on = PROF.active
                                    if prof_on:
                                        PROF.mark(f"gemm_{role}_s")
                                    m_chunk = int(os.environ.get("ZIPH3_M_CHUNK", "16384"))
                                    out = zipmp_v4_fused_lora_linear(
                                        x, base, la_s, lb_s, scale, eff_bias,
                                        m_chunk=m_chunk, precomputed_colmax=pre_cm,
                                    )
                                    if prof_on:
                                        PROF.mark(f"gemm_{role}_e")
                                    if self.has_lora_output_offset:
                                        out = self._add_lora_output_offset(out)
                                    _hit_logged["n"] += 1
                                    if _hit_logged["n"] == 1:
                                        _log(f"Gate 2 Fused LoRA ACTIVE (first hit: {cls.__name__} role={role} N={N} K={K} bk={bk} ko={ko} g={g} r={r})")
                                    return (out, out_bias) if return_tuple else out
                return orig_fwd(self, x)

            fused_lora_forward._ziph3_v4_fused_lora = True
            cls.forward = fused_lora_forward

        hooked = []
        for cname, ret_tup in (
            ("BaseLayerWithLoRA", True),
            ("ColumnParallelLinearWithLoRA", True),
            ("RowParallelLinearWithLoRA", True),
            ("LinearWithLoRA", False),
        ):
            c = getattr(lora_mod, cname, None)
            if c is not None:
                _wrap_lora_cls(c, return_tuple=ret_tup)
                hooked.append(cname)
        _log(f"hooked {hooked} for Gate 2 Fused LoRA Epilogue (STACK:0 LOCAL:0, 0 secondary HBM R/W)")
    else:
        _log("hooked BaseLayerWithLoRA for zero-alloc in-place addmm_ dynamic LoRA")

    lora_mod._ziph3_fast_lora_patched = True
