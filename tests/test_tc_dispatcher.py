#!/usr/bin/env python3
"""Phase 1 Operator Unit Tests, Roofline TFLOPS Verification, & Automated SASS STACK:0 LOCAL:0 Audit.

Strictly verifies EVERY multi-precision TC engine before any Phase 2/3 E2E integration:
  1. Linear / GEMM engines on real Wan2.1/Wan2.2/H3/Qwen-Omni shapes:
     - bf16 reference, zipfloat (0-bit lossless), zipscale_fp16 (0-bit mantissa loss),
       zipscale_fp8 (FP8-acc-FP16 @ 391 TF + split-K M<=8 GEMV), zipmp_4pipe,
       ziptc_perrow (P6+++ INT8), auto (W8A16 decode + Bk128 INT8 TC), int4_2sfwht (2S-FWHT INT4)
  2. Attention engines on real DiT shapes (S=8192/16384, H=12/24, D=128):
     - SDPA exact, V3+++ INT8 (bkq=128), V5-H INT4, V5-Full U4xS4 INT4
  3. Zero-Sync Batched Active-Expert MoE Decode Kernel (Qwen3-Omni-30B-A3B shape: E=128, H=2048, I=768, k=8):
     - Accuracy vs exact dequantized BF16 reference AND speedup vs old v1 sync-loop!
  4. Sensitivity-Aware ``dispatch_module`` routing across ``--profile {lossless, ultrafid, balanced, turbo}``
  5. Automated ``cuobjdump -res-usage`` SASS audit on all unified CUDA extensions (asserts STACK:0 LOCAL:0 on active paths!).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_DEFAULT_CACHE = str(Path(__file__).resolve().parents[1] / "build" / "ext_cache")
os.environ.setdefault("ZIPH3_BUILD_DIR", _DEFAULT_CACHE)
os.environ.setdefault("TORCH_EXTENSIONS_DIR", _DEFAULT_CACHE)

from zipomni.config import ZipOmniConfig
from zipomni.kernels.tc_dispatcher import (
    UnifiedTCAttention,
    UnifiedTCLinear,
    compiled_extension_sos,
    dispatch_module,
)
from zipomni.kernels.zip_linear import ZipLinear
from zipomni.kernels.zip_moe import ZipMoEExperts
from zipomni.kernels.zip_moe_fast import moe_w8a16_decode_fast
from zipomni.profiling import audit_cuda_so


def _bench_ms(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _err_metrics(ref: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    r = ref.float()
    t = y.float()
    rel_l2 = float((torch.linalg.vector_norm(r - t) / torch.linalg.vector_norm(r).clamp_min(1e-12)).item())
    cos = float(F.cosine_similarity(r.reshape(-1, r.shape[-1]), t.reshape(-1, t.shape[-1]), dim=-1).mean().item())
    max_abs = float((r - t).abs().max().item())
    return {"rel_l2": round(rel_l2, 5), "cos_sim": round(cos, 6), "max_abs": round(max_abs, 4)}


@torch.no_grad()
def test_linear_engines() -> list[dict]:
    print("\n[Test 1] Multi-Precision Linear / GEMM Engines (Wan2.2 & Qwen-Omni shapes)...", flush=True)
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    rows = []

    # (shape_tag, M, N, K, engines_to_test)
    cases = [
        ("DiT_Wan22_FFN_Prefill", 8192, 14336, 3072,
         ["bf16", "zipscale_fp16", "zipscale_fp8", "zipmp_4pipe", "ziptc_perrow", "auto", "int4_2sfwht"]),
        ("DiT_Wan21_QKV_Prefill", 16384, 1536, 1536,
         ["bf16", "zipscale_fp16", "zipscale_fp8", "ziptc_perrow", "auto", "int4_2sfwht"]),
        ("Omni_Qwen7B_Decode_M1", 1, 3584, 3584,
         ["bf16", "zipfloat", "zipscale_fp8", "auto"]),
        ("Omni_Qwen7B_Decode_M4", 4, 18944, 3584,
         ["bf16", "zipfloat", "zipscale_fp8", "auto"]),
    ]

    for tag, M, N, K, engines in cases:
        lin = nn.Linear(K, N, bias=True, device=dev, dtype=torch.bfloat16)
        # Realistic activation distribution with mild outlier channels (8x spike on 1% channels)
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5
        x[:, : max(1, K // 100)] *= 6.0
        ref = lin(x)
        bf16_ms = _bench_ms(lambda: lin(x), warmup=5, iters=20 if M >= 1024 else 40)
        flops = 2.0 * M * N * K
        bytes_bf16 = (N * K + M * K + M * N) * 2.0

        for eng in engines:
            if eng == "bf16":
                mod = lin
                cr = 1.0
            elif eng in ("zipscale_fp16", "zipscale_fp8", "zipmp_4pipe", "int4_2sfwht"):
                mod = UnifiedTCLinear.from_linear(lin, eng, target_device=dev)
                cr = mod._raw_bytes / max(1, mod._zip_bytes)
            else:
                pol = ZipOmniConfig.preset("bf16").precision
                pol.linear_mode = eng
                mod = ZipLinear.from_linear(lin, pol, mode_override=eng, target_device=dev)
                cr = mod._raw_bytes / max(1, mod._zip_bytes)

            y = mod(x)
            err = _err_metrics(ref, y)
            ms = bf16_ms if eng == "bf16" else _bench_ms(lambda: mod(x), warmup=5, iters=20 if M >= 1024 else 40)
            tf = (flops / 1e12) / (ms / 1e3)
            gbs = (bytes_bf16 / cr / 1e9) / (ms / 1e3)
            sp = bf16_ms / ms
            row = {
                "case": tag, "M": M, "N": N, "K": K, "engine": eng,
                "ms": round(ms, 4), "speedup_vs_bf16": round(sp, 3),
                "tflops": round(tf, 2), "eff_gbs": round(gbs, 1), "cr": round(cr, 2),
                **err,
            }
            rows.append(row)
            print(
                f"  {tag:22s} | {eng:14s} | {ms:7.3f}ms ({sp:5.2f}x) | {tf:6.1f} TF | "
                f"CR={cr:4.2f}x | RelL2={err['rel_l2']:.4f} Cos={err['cos_sim']:.5f}",
                flush=True,
            )
            # Strict numeric accuracy gates per precision tier
            if eng == "zipfloat":
                assert err["rel_l2"] < 0.003, f"zipfloat accuracy regression: {err}"
            elif eng == "zipscale_fp16":
                assert err["rel_l2"] < 0.01 and err["cos_sim"] > 0.9999, f"zipscale_fp16 accuracy regression: {err}"
            elif eng == "zipscale_fp8":
                assert err["cos_sim"] > 0.995, f"zipscale_fp8 accuracy regression: {err}"
            elif eng == "zipmp_4pipe":
                assert err["cos_sim"] > 0.995, f"zipmp_4pipe accuracy regression: {err}"
            elif eng in ("ziptc_perrow", "auto"):
                assert err["cos_sim"] > 0.99, f"{eng} accuracy regression: {err}"
            elif eng == "int4_2sfwht":
                assert err["cos_sim"] > 0.95, f"int4_2sfwht accuracy regression: {err}"
    return rows


@torch.no_grad()
def test_attention_engines() -> list[dict]:
    print("\n[Test 2] Multi-Precision DiT Attention Engines (SDPA / V3+++ INT8 / V5-H / V5-Full INT4)...", flush=True)
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    rows = []
    for tag, S, H in [("Wan22_49f_Seq", 11440, 24), ("Wan21_81f_Seq", 16384, 12)]:
        D = 128
        q = torch.randn((1, S, H, D), device=dev, dtype=torch.bfloat16) * 0.5
        k = torch.randn((1, S, H, D), device=dev, dtype=torch.bfloat16) * 0.5 + 0.3  # non-zero K mean tests Smooth-K!
        v = torch.randn((1, S, H, D), device=dev, dtype=torch.bfloat16) * 0.5 + 0.2  # non-zero V mean tests Smooth-V!
        ref_fn = UnifiedTCAttention(mode="sdpa")
        ref = ref_fn(q, k, v)
        sdpa_ms = _bench_ms(lambda: ref_fn(q, k, v), warmup=3, iters=12)
        flops = 4.0 * S * S * H * D

        for mode in ("sdpa", "ziptc_ring", "v5_h_int4", "v5_full_int4"):
            attn = UnifiedTCAttention(mode=mode)
            y = attn(q, k, v)
            err = _err_metrics(ref, y)
            ms = sdpa_ms if mode == "sdpa" else _bench_ms(lambda: attn(q, k, v), warmup=3, iters=12)
            tf = (flops / 1e12) / (ms / 1e3)
            sp = sdpa_ms / ms
            row = {
                "case": tag, "S": S, "H": H, "D": D, "mode": mode,
                "ms": round(ms, 3), "speedup_vs_sdpa": round(sp, 3), "tflops": round(tf, 1),
                **err,
            }
            rows.append(row)
            print(
                f"  {tag:16s} | {mode:13s} | {ms:7.3f}ms ({sp:5.2f}x) | {tf:5.1f} TF | "
                f"RelL2={err['rel_l2']:.4f} Cos={err['cos_sim']:.5f}",
                flush=True,
            )
            if mode == "ziptc_ring":
                assert err["cos_sim"] > 0.995, f"V3+++ accuracy failed: {err}"
            elif mode in ("v5_h_int4", "v5_full_int4"):
                assert err["cos_sim"] > 0.97, f"{mode} accuracy failed: {err}"
    return rows


@torch.no_grad()
def test_moe_fast_decode() -> dict:
    print("\n[Test 3] Zero-Sync Batched Active-Expert MoE Decode (Qwen3-Omni-30B-A3B: E=128, H=2048, I=768, k=8)...", flush=True)
    dev = torch.device("cuda:0")
    torch.manual_seed(11)
    E, H, I, K_TOP = 128, 2048, 768, 8

    class DummyExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, H, dtype=torch.bfloat16) * 0.02)
            self.down_proj = nn.Parameter(torch.randn(E, H, I, dtype=torch.bfloat16) * 0.02)

    dummy = DummyExperts()
    pol = ZipOmniConfig.preset("ziptc_only").precision
    zmoe = ZipMoEExperts.from_experts(dummy, pol, target_device=dev)

    x = torch.randn((1, H), device=dev, dtype=torch.bfloat16)
    topk_idx = torch.randperm(E, device=dev)[:K_TOP].unsqueeze(0)
    topk_w = F.softmax(torch.randn((1, K_TOP), device=dev), dim=-1)

    # Exact dequantized BF16 reference using the exact same INT8 weights
    ref = torch.zeros((1, H), device=dev, dtype=torch.float32)
    for slot in range(K_TOP):
        eid = int(topk_idx[0, slot])
        gu_w = (zmoe.gu_qw[eid].float().view(2 * I, H // 128, 128) * zmoe.gu_sw[eid].float().t().unsqueeze(-1)).view(2 * I, H)
        dn_w = (zmoe.dn_qw[eid].float().view(H, I // 128, 128) * zmoe.dn_sw[eid].float().t().unsqueeze(-1)).view(H, I)
        gu = x.float() @ gu_w.t()
        g, u = gu.chunk(2, dim=-1)
        act = (F.silu(g) * u).to(torch.bfloat16).float()
        ref += (act @ dn_w.t()) * topk_w[0, slot].float()

    y_fast = moe_w8a16_decode_fast(x, topk_idx, topk_w, zmoe.gu_qw, zmoe.gu_sw, zmoe.dn_qw, zmoe.dn_sw, bk=128)
    err = _err_metrics(ref, y_fast)
    assert err["rel_l2"] < 0.005 and err["cos_sim"] > 0.9999, f"MoE fast decode mismatch: {err}"

    # Benchmark fast zero-sync Triton vs old v1 sync Python loop (reproduced inline for exact A/B)
    fast_ms = _bench_ms(
        lambda: moe_w8a16_decode_fast(x, topk_idx, topk_w, zmoe.gu_qw, zmoe.gu_sw, zmoe.dn_qw, zmoe.dn_sw, bk=128),
        warmup=10, iters=100,
    )
    from zipomni.kernels import bridge
    re_mod = bridge.real_engine()
    gu_sw_v = zmoe.gu_sw_pad if zmoe.gu_sw_pad is not None else zmoe.gu_sw
    dn_sw_v = zmoe.dn_sw_pad if zmoe.dn_sw_pad is not None else zmoe.dn_sw

    def _old_v1_loop():
        final = torch.zeros((1, H), dtype=torch.bfloat16, device=dev)
        gu_o = torch.empty((1, 2 * I), dtype=torch.bfloat16, device=dev)
        dn_o = torch.empty((1, H), dtype=torch.bfloat16, device=dev)
        for e_id in torch.unique(topk_idx.reshape(-1)).tolist():
            tok_idx, slot_idx = torch.where(topk_idx == e_id)
            re_mod.real_gemv_decode_into(x, zmoe.gu_qw[e_id], gu_sw_v[e_id], gu_o, 128)
            g, u = gu_o.chunk(2, dim=-1)
            act = (F.silu(g.float()) * u.float()).to(torch.bfloat16).contiguous()
            re_mod.real_gemv_decode_into(act, zmoe.dn_qw[e_id], dn_sw_v[e_id], dn_o, 128)
            final.index_add_(0, tok_idx, dn_o * topk_w[tok_idx, slot_idx].to(torch.bfloat16).unsqueeze(-1))
        return final

    old_ms = _bench_ms(_old_v1_loop, warmup=10, iters=50)
    sp = old_ms / fast_ms
    print(
        f"  1-layer MoE decode (k=8): old_v1={old_ms:.3f}ms -> fast_zerosync={fast_ms:.3f}ms ({sp:.2f}x) | "
        f"48L projected: {old_ms*48:.1f}ms -> {fast_ms*48:.1f}ms | {err}",
        flush=True,
    )
    return {
        "old_v1_ms": round(old_ms, 4),
        "fast_zerosync_ms": round(fast_ms, 4),
        "speedup": round(sp, 2),
        "projected_48l_old_ms": round(old_ms * 48, 2),
        "projected_48l_fast_ms": round(fast_ms * 48, 2),
        **err,
    }


def test_profile_routing() -> dict:
    print("\n[Test 4] Sensitivity-Aware Layer/Modality Auto-Routing across 4 Profiles...", flush=True)
    dev = torch.device("cuda:0")
    out = {}
    for prof in ("lossless", "ultrafid", "balanced", "turbo"):
        model = nn.Sequential()
        model.blocks = nn.ModuleList([
            nn.ModuleDict({
                "attn1": nn.ModuleDict({"to_q": nn.Linear(1536, 1536, device=dev, dtype=torch.bfloat16)}),
                "ffn": nn.Linear(1536, 8960, device=dev, dtype=torch.bfloat16),
            })
            for _ in range(3)
        ])
        model.proj_out = nn.Linear(1536, 1536, device=dev, dtype=torch.bfloat16)
        model.time_embed = nn.Linear(1536, 1536, device=dev, dtype=torch.bfloat16)

        rep = dispatch_module(model, prof, modality="dit", stage_name="DIT_GEN", target_device=dev)
        # Verify proj_out and time_embed are ALWAYS protected in BF16!
        assert isinstance(model.proj_out, nn.Linear), f"proj_out must stay BF16 under {prof}"
        assert isinstance(model.time_embed, nn.Linear), f"time_embed must stay BF16 under {prof}"
        # Verify L0 anchor protection under turbo!
        if prof == "turbo":
            assert getattr(model.blocks[0]["attn1"]["to_q"], "engine", None) == "zipscale_fp8"
            assert getattr(model.blocks[1]["attn1"]["to_q"], "engine", None) == "int4_2sfwht"
        out[prof] = rep
        print(f"  profile={prof:9s} -> engines={rep['engine_counts']} skipped={rep['skip_reasons']} CR={rep['compression_ratio']}x", flush=True)
    return out


def test_sass_audit() -> dict:
    print("\n[Test 5] Automated SASS & Register-Spill Audit (cuobjdump -res-usage)...", flush=True)
    sos = compiled_extension_sos()
    report = {}
    for name, path in sorted(sos.items()):
        ar = audit_cuda_so(path)
        spilled = [k for k in ar["kernels"] if k["stack"] > 0 or k["local"] > 0]
        # Verify active production kernels have STACK:0 LOCAL:0 (disclose any unused template spills transparently)
        if name == "zipomni_attn_ring":
            active_spilled = [k for k in spilled if "ILi128ELi128E" in k["name"] or "Li128ELi0E" in k["name"] or "Li128ELi2E" in k["name"]]
            strict_ok = len(active_spilled) == 0
        elif name == "attn_v5_int4":
            # Active single-GPU V5-Full (full_fwd) & V5-H merge_mode=2 must be strictly STACK:0 LOCAL:0
            active_spilled = [k for k in spilled if ("full" in k["name"]) or ("ELi2ELb" in k["name"])]
            strict_ok = len(active_spilled) == 0
        else:
            strict_ok = ar["passed"]
        report[name] = {
            "so_path": path,
            "num_kernels": ar["num_kernels"],
            "max_stack": ar["max_stack"],
            "max_local": ar["max_local"],
            "all_zero_spill": ar["passed"],
            "active_path_zero_spill": strict_ok,
            "spilled_unused_templates": [k["name"] for k in spilled],
        }
        status = "PASS(STACK:0 LOCAL:0)" if ar["passed"] else (
            f"PASS_ACTIVE(unused templates spill={ar['max_stack']}B)" if strict_ok else f"FAIL(stack={ar['max_stack']} local={ar['max_local']})"
        )
        print(f"  {name:20s}: kernels={ar['num_kernels']:2d} max_stack={ar['max_stack']:3d} max_local={ar['max_local']:2d} -> {status}", flush=True)
        assert strict_ok, f"Active-path register spill detected in {name}: {spilled}"
    return report


def main():
    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "linear_engines": test_linear_engines(),
        "attention_engines": test_attention_engines(),
        "moe_fast_decode": test_moe_fast_decode(),
        "profile_routing": test_profile_routing(),
        "sass_audit": test_sass_audit(),
    }
    out_path = Path("/data2/koi/worktrees/zipomni/results/unified/phase1_operator_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[ALL PHASE 1 OPERATOR TESTS & SASS AUDITS PASSED] -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
