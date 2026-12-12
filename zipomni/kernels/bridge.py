"""Unified loader for ZipOmni's SM89 CUDA kernels + ZipFloat codec.

All CUDA/C++ sources were copied verbatim (read-only provenance) from:
  * ziptc-sigmetrics/csrc : ziptc_real_engine.cu, ziptc_moe.cu, ziptc_attn_v3.cu
  * ziptc-h3/csrc         : ziptc_gemm_perrow.cu, ziptc_attn_v3_ring.cu, zippipe_shm_ring.cpp
into ``zipomni/csrc`` and are JIT-built into ``zipomni/build/pt_<ver>_sm<arch>/<name>``
(never into the sibling repos).  Every getter is lazy and cached; ``available(name)``
returns False instead of raising so higher layers can fall back to PyTorch.

Usage::

    from zipomni.kernels import bridge
    re = bridge.real_engine()       # ZipTC GEMM / W8A16 GEMV / fused norms
    moe = bridge.moe()              # ragged INT8 grouped GEMM
    a3 = bridge.attn_v3()           # INT8 attention (GQA, causal/bidir, D=128)
    ring = bridge.attn_ring()       # V3+++ continuous-FP32 INT8 attention (bidir, D=128)
    pr = bridge.perrow()            # per-row INT8 GEMM + fused SwiGLU
    shm = bridge.shm_ring()         # ZipPipe-SHM full-duplex 2-rank DMA ring
"""
from __future__ import annotations

import os
import shutil
import threading
import traceback

import torch

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(_PKG)
CSRC = os.path.join(ROOT, "csrc")
_LOCK = threading.Lock()
_CACHE: dict[str, object] = {}
_ERRORS: dict[str, str] = {}


def _cuda_home() -> str:
    if os.environ.get("CUDA_HOME") and os.path.isdir(os.environ["CUDA_HOME"]):
        return os.environ["CUDA_HOME"]
    tc = torch.version.cuda or "13.0"
    major = tc.split(".")[0]
    for c in (f"/usr/local/cuda-{tc}", f"/usr/local/cuda-{major}", f"/usr/local/cuda-{major}.2", "/usr/local/cuda"):
        if os.path.isfile(os.path.join(c, "bin", "nvcc")):
            return c
    nvcc = shutil.which("nvcc")
    return os.path.dirname(os.path.dirname(os.path.realpath(nvcc))) if nvcc else "/usr/local/cuda"


os.environ.setdefault("CUDA_HOME", _cuda_home())
if os.path.join(os.environ["CUDA_HOME"], "bin") not in os.environ.get("PATH", ""):
    os.environ["PATH"] = os.path.join(os.environ["CUDA_HOME"], "bin") + ":" + os.environ.get("PATH", "")


def sm_arch() -> str:
    env = os.environ.get("ZIPOMNI_CUDA_ARCH", "").replace(".", "")
    if env:
        return env
    if torch.cuda.is_available():
        a, b = torch.cuda.get_device_capability(0)
        return f"{a}{b}"
    return "89"


def build_root() -> str:
    tag = torch.__version__.replace("+", "_")
    return os.environ.get("ZIPOMNI_BUILD_DIR", os.path.join(ROOT, "build", f"pt_{tag}_sm{sm_arch()}"))


def _cpp_std() -> str:
    return "-std=c++20" if int(torch.__version__.split(".")[1]) >= 12 or int(torch.__version__.split(".")[0]) >= 3 else "-std=c++17"


# name -> (source file, C++ declarations, function names)
SPECS: dict[str, tuple[str, list[str], list[str]]] = {
    "real_engine": (
        "ziptc_real_engine.cu",
        [
            "std::vector<torch::Tensor> real_prepare_weight(torch::Tensor w, int64_t bk);",
            "std::vector<torch::Tensor> real_gemm_alloc_ws(int64_t M, int64_t N, int64_t K, int64_t bk, int64_t k_out, torch::Tensor like);",
            "void real_gemm_prequant_into(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw, torch::Tensor xc, torch::Tensor wc, torch::Tensor sk_ws, torch::Tensor Y, int64_t bk, int64_t cfg_in, int64_t sk_in);",
            "void real_gemm_into(torch::Tensor x, torch::Tensor qw, torch::Tensor sw, std::vector<torch::Tensor> ws, torch::Tensor out, int64_t bk, int64_t cfg_in, int64_t sk_in);",
            "void real_gemm_topk_into(torch::Tensor x, torch::Tensor w, torch::Tensor qw, torch::Tensor sw, std::vector<torch::Tensor> ws, torch::Tensor out, int64_t bk, int64_t k_out, bool precomputed_colmax, int64_t cfg_in, int64_t sk_in);",
            "void real_gemm_topk_compact_into(torch::Tensor x, torch::Tensor qw, torch::Tensor sw, std::vector<torch::Tensor> ws, torch::Tensor out, int64_t bk, int64_t k_out, bool precomputed_colmax, int64_t cfg_in, int64_t sk_in);",
            "void real_gemv_decode_into(torch::Tensor x, torch::Tensor qw, torch::Tensor sw, torch::Tensor out, int64_t bk);",
            "void fused_rmsnorm_plus1_bf16_into(torch::Tensor h, torch::Tensor w, torch::Tensor out, double eps, double w_bias);",
            "void fused_rmsnorm_plus1_quant_into(torch::Tensor h, torch::Tensor w, torch::Tensor qx, torch::Tensor sx, int64_t bk, double eps, double w_bias);",
            "void fused_rmsnorm_plus1_colmax_into(torch::Tensor h, torch::Tensor w, torch::Tensor out, torch::Tensor col_max, double eps, double w_bias);",
            "void fused_swiglu_bf16_into(torch::Tensor gate, torch::Tensor up, torch::Tensor out);",
            "void fused_swiglu_quant_into(torch::Tensor gate, torch::Tensor up, torch::Tensor qx, torch::Tensor sx, int64_t bk);",
            "void fused_swiglu_colmax_into(torch::Tensor gate, torch::Tensor up, torch::Tensor out, torch::Tensor col_max);",
            "void fused_rmsnorm_gated_bf16_into(torch::Tensor core_hm, torch::Tensor z_2d, torch::Tensor w, torch::Tensor out, double eps);",
            "void fused_rmsnorm_gated_quant_into(torch::Tensor core_hm, torch::Tensor z_2d, torch::Tensor w, torch::Tensor qx, torch::Tensor sx, int64_t bk, double eps);",
        ],
        [
            "real_prepare_weight", "real_gemm_alloc_ws", "real_gemm_prequant_into", "real_gemm_into",
            "real_gemm_topk_into", "real_gemm_topk_compact_into", "real_gemv_decode_into",
            "fused_rmsnorm_plus1_bf16_into", "fused_rmsnorm_plus1_quant_into", "fused_rmsnorm_plus1_colmax_into",
            "fused_swiglu_bf16_into", "fused_swiglu_quant_into", "fused_swiglu_colmax_into",
            "fused_rmsnorm_gated_bf16_into", "fused_rmsnorm_gated_quant_into",
        ],
    ),
    "moe": (
        "ziptc_moe.cu",
        ["torch::Tensor ziptc_moe_grouped_gemm(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw, torch::Tensor xc, torch::Tensor wc, torch::Tensor expert_offsets, int64_t bk, bool out_fp32, int64_t cfg);"],
        ["ziptc_moe_grouped_gemm"],
    ),
    "attn_v3": (
        "ziptc_attn_v3.cu",
        [
            "std::vector<torch::Tensor> ziptc_attn_v3_quant(torch::Tensor q, torch::Tensor k, torch::Tensor v, int64_t bkq, bool smooth_k, double sm_scale);",
            "torch::Tensor ziptc_attn_v3_fwd(std::vector<torch::Tensor> t, int64_t H, int64_t Hkv, int64_t N, int64_t bkq, bool causal, int64_t cfg);",
            "torch::Tensor ziptc_attn_v3(torch::Tensor q, torch::Tensor k, torch::Tensor v, int64_t bkq, bool causal, bool smooth_k, int64_t cfg);",
        ],
        ["ziptc_attn_v3_quant", "ziptc_attn_v3_fwd", "ziptc_attn_v3"],
    ),
    "perrow": (
        "ziptc_gemm_perrow.cu",
        [
            "std::vector<torch::Tensor> prepare_weight_perrow(torch::Tensor w);",
            "void gemm_perrow_prequant_into(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw, torch::Tensor out, int64_t cfg);",
            "void gemm_perrow_plain_into(torch::Tensor x, torch::Tensor qw, torch::Tensor sw, torch::Tensor qx, torch::Tensor sx, torch::Tensor out, int64_t cfg);",
            "void gemm_perrow_topk_into(torch::Tensor x, torch::Tensor qw, torch::Tensor sw, std::vector<torch::Tensor> ws, torch::Tensor out, int64_t kp, bool precomputed_colmax, int64_t cfg);",
            "void gemm_perrow_fused_swiglu_plain_into(torch::Tensor gate_up, torch::Tensor qw, torch::Tensor sw, torch::Tensor qx, torch::Tensor sx, torch::Tensor out, int64_t cfg);",
            "void gemm_perrow_fused_swiglu_topk_into(torch::Tensor gate_up, torch::Tensor qw, torch::Tensor sw, torch::Tensor act_buf, std::vector<torch::Tensor> ws, torch::Tensor out, int64_t kp, int64_t cfg);",
        ],
        [
            "prepare_weight_perrow", "gemm_perrow_prequant_into", "gemm_perrow_plain_into", "gemm_perrow_topk_into",
            "gemm_perrow_fused_swiglu_plain_into", "gemm_perrow_fused_swiglu_topk_into",
        ],
    ),
    "attn_ring": (
        "ziptc_attn_v3_ring.cu",
        [
            "void ziptc_ring_fused_qnorm_rope_quant_q_nhd(torch::Tensor q, torch::Tensor qw, torch::Tensor cos_sin, torch::Tensor positions, double eps, torch::Tensor q8, torch::Tensor sq);",
            "void ziptc_ring_fused_knorm_rope_ksum_nhd(torch::Tensor k, torch::Tensor kw, torch::Tensor cos_sin, torch::Tensor positions, double eps, int64_t n_used, c10::optional<torch::Tensor> sum_out);",
            "void ziptc_ring_k_sum_nhd(torch::Tensor k, int64_t n_used, torch::Tensor sum_out);",
            "void ziptc_ring_quant_q_nhd_into(torch::Tensor q, int64_t bkq, torch::Tensor q8, torch::Tensor sq);",
            "void ziptc_ring_quant_kv_nhd_into(torch::Tensor k, torch::Tensor v, int64_t n_used, int64_t bkq, c10::optional<torch::Tensor> km_global, double sm_scale, torch::Tensor k8, torch::Tensor sk, torch::Tensor vt, torch::Tensor sv);",
            "void ziptc_ring_attn_fwd_into(torch::Tensor q8, torch::Tensor sq, torch::Tensor k8, torch::Tensor sk, torch::Tensor vt, torch::Tensor sv, torch::Tensor O, c10::optional<torch::Tensor> LSE, c10::optional<torch::Tensor> O_prev, c10::optional<torch::Tensor> LSE_prev, int64_t Nkv, int64_t bkq, int64_t merge_mode);",
            "void ziptc_ring_attn_fwd_into_opt(torch::Tensor q8, torch::Tensor sq, torch::Tensor k8, torch::Tensor sk, torch::Tensor vt, torch::Tensor sv, torch::Tensor O, c10::optional<torch::Tensor> LSE, c10::optional<torch::Tensor> O_prev, c10::optional<torch::Tensor> LSE_prev, int64_t Nkv, int64_t bkq, int64_t merge_mode, double pv_skip_tau);",
            "std::vector<torch::Tensor> ziptc_ring_quant_q(torch::Tensor q, int64_t bkq);",
            "std::vector<torch::Tensor> ziptc_ring_quant_kv(torch::Tensor k, torch::Tensor v, int64_t bkq, bool smooth_k, double sm_scale, int64_t pad_len);",
            "std::vector<torch::Tensor> ziptc_ring_attn_fwd_lse(torch::Tensor q8, torch::Tensor sq, torch::Tensor k8, torch::Tensor sk, torch::Tensor vt, torch::Tensor sv, int64_t Nkv, int64_t bkq, int64_t cfg);",
        ],
        [
            "ziptc_ring_fused_qnorm_rope_quant_q_nhd", "ziptc_ring_fused_knorm_rope_ksum_nhd", "ziptc_ring_k_sum_nhd",
            "ziptc_ring_quant_q_nhd_into", "ziptc_ring_quant_kv_nhd_into", "ziptc_ring_attn_fwd_into",
            "ziptc_ring_attn_fwd_into_opt", "ziptc_ring_quant_q", "ziptc_ring_quant_kv", "ziptc_ring_attn_fwd_lse",
        ],
    ),
}


def _build_inline(name: str, verbose: bool = False):
    from torch.utils.cpp_extension import load_inline

    fn, decls, funcs = SPECS[name]
    with open(os.path.join(CSRC, fn)) as fp:
        src = fp.read()
    sm = sm_arch()
    out_dir = os.path.join(build_root(), name)
    os.makedirs(out_dir, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{sm[:-1]}.{sm[-1]}")
    return load_inline(
        name=f"zipomni_{name}_sm{sm}",
        cpp_sources="\n".join(["#include <torch/extension.h>"] + decls),
        cuda_sources=src,
        functions=list(funcs),
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{sm},code=sm_{sm}", _cpp_std()],
        extra_cflags=["-O3", _cpp_std()],
        build_directory=out_dir,
        verbose=verbose,
    )


def _build_shm(verbose: bool = False):
    from torch.utils.cpp_extension import load

    out_dir = os.path.join(build_root(), "shm_ring")
    os.makedirs(out_dir, exist_ok=True)
    return load(
        name="zipomni_shm_ring_ext",
        sources=[os.path.join(CSRC, "zippipe_shm_ring.cpp")],
        extra_cflags=["-O3", _cpp_std(), "-pthread"],
        extra_ldflags=["-lrt", "-pthread"],
        build_directory=out_dir,
        verbose=verbose,
    )


def get(name: str, verbose: bool = False):
    """Build (once) and return the extension module ``name``; raises on failure."""
    if name in _CACHE:
        return _CACHE[name]
    with _LOCK:
        if name in _CACHE:
            return _CACHE[name]
        try:
            mod = _build_shm(verbose) if name == "shm_ring" else _build_inline(name, verbose)
        except Exception:
            _ERRORS[name] = traceback.format_exc()
            raise
        _CACHE[name] = mod
        return mod


def available(name: str) -> bool:
    """True iff kernel ``name`` is (or can be) built and a CUDA GPU is present."""
    if not torch.cuda.is_available():
        return False
    if name in _ERRORS:
        return False
    try:
        get(name)
        return True
    except Exception:
        return False


def last_error(name: str) -> str | None:
    return _ERRORS.get(name)


def real_engine():
    return get("real_engine")


def moe():
    return get("moe")


def attn_v3():
    return get("attn_v3")


def attn_ring():
    return get("attn_ring")


def perrow():
    return get("perrow")


def shm_ring():
    return get("shm_ring")


def zipfloat_reference():
    """Optional: import freetoken's reference numpy ZipFloat codec (read-only) for cross-checks."""
    import importlib.util
    import sys

    path = "/data2/koi/worktrees/freetoken-q38-longctx/python/freetoken/moe/zipfloat/zf_codec.py"
    if not os.path.isfile(path):
        return None
    if "zipomni_ref_zf_codec" in sys.modules:
        return sys.modules["zipomni_ref_zf_codec"]
    spec = importlib.util.spec_from_file_location("zipomni_ref_zf_codec", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["zipomni_ref_zf_codec"] = mod
    spec.loader.exec_module(mod)
    return mod


ALL_KERNELS = ("real_engine", "moe", "attn_v3", "perrow", "attn_ring", "shm_ring")


def build_all(verbose: bool = False) -> dict[str, bool]:
    res = {}
    for n in ALL_KERNELS:
        try:
            get(n, verbose)
            res[n] = True
        except Exception as e:  # noqa: BLE001
            res[n] = False
            print(f"[zipomni.bridge] build {n} FAILED: {e}")
    return res


if __name__ == "__main__":
    print(build_all(verbose=False))
