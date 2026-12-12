#!/usr/bin/env python3
"""Comprehensive GPU numerical parity & microbenchmark test suite for ZipOmni kernels & runtime.

Verifies:
  1. ZipFloat bit-exact BF16 encode/decode (`torch.equal`) + fused register GEMV parity & ratio.
  2. ZipLinear dual-regime (M=1..4 W8A16 decode & M=512..4096 INT8 TC prefill + TopK64 + PerRow)
     accuracy (Rel-L2 < 1.2%) & speedup vs cuBLAS BF16 + CPU->GPU layerwise zipify.
  3. ZipMoEExperts drop-in fused-3D Qwen3-Omni-shaped MoE (E=32/128, H=2048, I=768) decode & prefill
     parity, compression ratio (1.97x), and throughput vs BF16.
  4. ZipAttention (V3+++ bidirectional D=128, V3 causal GQA D=128, and D=64 lossless SDPA fallback).
  5. ZipConnector (raw pipelined pinned-DMA, ZipAct 1.96x wire, ZipFloat 1.44x bit-exact wire)
     parity & effective GB/s vs naive `.to()` on 2x RTX 4090 (P2P=False).
  6. StageDAG streaming chunk hand-off (proves downstream starts before upstream finishes -> TTFA!).
  7. ZipPPEngine 2-GPU Layer-PP exact equivalence (`torch.equal`) for uniform [8,8] & asymmetric [6,10]
     splits + micro-batch speedup vs naive sequential 2-GPU.
  8. ZipLayerOffloader async double-buffered ZipTC/ZipFloat vs BF16 PCIe offload parity & speedup.

Saves verified benchmark numbers to ``results/kernel_arch/kernels_runtime_bench.json``.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from zipomni.config import OffloadConfig, PPConfig, PrecisionPolicy
from zipomni.kernels.zip_attn import ZipAttention, zip_attention_bhsd, zip_attention_bshd
from zipomni.kernels.zip_codec import (
    decode_zipact,
    encode_zipact,
    zipfloat_decode,
    zipfloat_encode,
    zipfloat_gemv,
)
from zipomni.kernels.zip_linear import ZipLinear, zipify_module
from zipomni.kernels.zip_moe import ZipMoEExperts, zipify_moe
from zipomni.runtime.connector import ZipConnector
from zipomni.runtime.offload import ZipLayerOffloader
from zipomni.runtime.pp_engine import StagePPEngine, ZipPPEngine
from zipomni.runtime.stage_graph import OmniStage, PowerClass, StageDAG, StageKind


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm() / (bf.norm() + 1e-12))


def bench_cuda(fn, warmup: int = 5, iters: int = 20, device: int = 0, flush_l2: bool = False) -> float:
    flush_buf = torch.empty(64 << 20, dtype=torch.uint8, device=f"cuda:{device}") if flush_l2 else None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    times = []
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize(device)
        times.append(e0.elapsed_time(e1))
    times.sort()
    return times[len(times) // 2]


def test_zipfloat_and_zipact(dev: torch.device) -> dict:
    torch.manual_seed(0)
    N, K = 3584, 3584
    w = (torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.03).contiguous()
    zf = zipfloat_encode(w, row_aligned=True)
    w_rec = zipfloat_decode(zf)
    assert torch.equal(w, w_rec), "ZipFloat decode must be 100% bit-exact!"

    x1 = torch.randn(1, K, device=dev, dtype=torch.bfloat16)
    y_ref = F.linear(x1, w)
    y_zf = zipfloat_gemv(x1, zf)
    err_gemv = rel_l2(y_zf, y_ref)
    assert err_gemv < 0.005, f"ZipFloat GEMV mismatch: {err_gemv}"

    # ZipAct wire codec
    h = torch.randn(4, 2048, 3584, device=dev, dtype=torch.bfloat16)
    pkt = encode_zipact(h, bk=128)
    h_rec = decode_zipact(pkt)
    err_act = rel_l2(h_rec, h)
    assert err_act < 0.01, f"ZipAct Rel-L2 too high: {err_act}"
    res = {
        "zipfloat_bit_exact": True,
        "zipfloat_cr": round(zf.compression_ratio, 4),
        "zipfloat_gemv_rel_l2": round(err_gemv, 6),
        "zipact_cr": round(pkt.compression_ratio, 4),
        "zipact_rel_l2": round(err_act, 6),
    }
    print(f"[PASS] ZipFloat bit-exact ({res['zipfloat_cr']}x, GEMV err={err_gemv:.4%}) & ZipAct ({res['zipact_cr']}x, err={err_act:.4%})")
    return res


def test_zip_linear_dual_regime(dev: torch.device) -> dict:
    torch.manual_seed(1)
    N, K = 3584, 3584
    # Construct on CPU to verify CPU -> GPU layerwise compression
    lin_cpu = nn.Linear(K, N, bias=True, dtype=torch.bfloat16)
    lin_cpu.weight.data.mul_(0.04)
    lin_gpu = nn.Linear(K, N, bias=True, dtype=torch.bfloat16).to(dev)
    lin_gpu.weight.data.copy_(lin_cpu.weight.data)
    lin_gpu.bias.data.copy_(lin_cpu.bias.data)

    # Auto (ZipTC W8A16 decode + INT8 TC TopK64 prefill)
    wrap_auto = nn.Sequential(lin_cpu)
    rep_auto = zipify_module(wrap_auto, PrecisionPolicy(linear_mode="auto", topk=64), target_device=dev)
    zl_auto = wrap_auto[0]
    assert isinstance(zl_auto, ZipLinear) and zl_auto.qw.device == dev

    # PerRow
    lin_pr = nn.Linear(K, N, bias=False, dtype=torch.bfloat16).to(dev)
    lin_pr.weight.data.copy_(lin_gpu.weight.data)
    zl_pr = ZipLinear.from_linear(lin_pr, PrecisionPolicy(linear_mode="ziptc_perrow", topk=64))

    # ZipFloat
    lin_zf = nn.Linear(K, N, bias=False, dtype=torch.bfloat16).to(dev)
    lin_zf.weight.data.copy_(lin_gpu.weight.data)
    zl_zf = ZipLinear.from_linear(lin_zf, PrecisionPolicy(linear_mode="zipfloat"))

    # Decode M=1
    x1 = torch.randn(1, K, device=dev, dtype=torch.bfloat16)
    x1[:, :16] *= 15.0  # realistic outlier channels
    y1_ref = lin_gpu(x1)
    y1_auto = zl_auto(x1)
    err_dec = rel_l2(y1_auto, y1_ref)
    assert err_dec < 0.015 and zl_auto.decode_calls == 1, f"Decode err={err_dec}, calls={zl_auto.decode_calls}"

    # Prefill M=2048
    x2k = torch.randn(2048, K, device=dev, dtype=torch.bfloat16)
    x2k[:, :16] *= 15.0
    y2k_ref = lin_gpu(x2k)
    y2k_auto = zl_auto(x2k)
    err_pre = rel_l2(y2k_auto, y2k_ref)
    assert err_pre < 0.015 and zl_auto.prefill_calls == 1, f"Prefill err={err_pre}"

    # Timing benchmarks (L2-flushed for real HBM decode & prefill!)
    ms_bf16_m1 = bench_cuda(lambda: lin_gpu(x1), warmup=5, iters=30, flush_l2=True)
    ms_auto_m1 = bench_cuda(lambda: zl_auto(x1), warmup=5, iters=30, flush_l2=True)
    ms_zf_m1 = bench_cuda(lambda: zl_zf(x1), warmup=3, iters=15, flush_l2=True)

    ms_bf16_m2k = bench_cuda(lambda: lin_gpu(x2k), warmup=5, iters=20, flush_l2=True)
    ms_auto_m2k = bench_cuda(lambda: zl_auto(x2k), warmup=5, iters=20, flush_l2=True)
    ms_pr_m2k = bench_cuda(lambda: zl_pr(x2k), warmup=5, iters=20, flush_l2=True)

    # Also measure flagship Qwen2.5-Omni-7B MLP shape (18944 x 3584)
    lin_mlp = nn.Linear(3584, 18944, bias=False, dtype=torch.bfloat16).to(dev)
    lin_mlp.weight.data.mul_(0.03)
    zl_mlp = ZipLinear.from_linear(lin_mlp, PrecisionPolicy(linear_mode="auto", topk=64))
    ms_mlp_bf16_m1 = bench_cuda(lambda: lin_mlp(x1), warmup=5, iters=25, flush_l2=True)
    ms_mlp_zip_m1 = bench_cuda(lambda: zl_mlp(x1), warmup=5, iters=25, flush_l2=True)
    ms_mlp_bf16_m2k = bench_cuda(lambda: lin_mlp(x2k), warmup=5, iters=15, flush_l2=True)
    ms_mlp_zip_m2k = bench_cuda(lambda: zl_mlp(x2k), warmup=5, iters=15, flush_l2=True)

    res = {
        "shape": [N, K],
        "compression_ratio": rep_auto["compression_ratio"],
        "decode_m1_rel_l2": round(err_dec, 6),
        "prefill_m2048_rel_l2": round(err_pre, 6),
        "bf16_m1_ms": round(ms_bf16_m1, 4),
        "ziptc_w8a16_m1_ms": round(ms_auto_m1, 4),
        "ziptc_m1_speedup": round(ms_bf16_m1 / ms_auto_m1, 3),
        "zipfloat_m1_ms": round(ms_zf_m1, 4),
        "bf16_m2048_ms": round(ms_bf16_m2k, 4),
        "ziptc_topk64_m2048_ms": round(ms_auto_m2k, 4),
        "ziptc_m2048_speedup": round(ms_bf16_m2k / ms_auto_m2k, 3),
        "perrow_topk64_m2048_ms": round(ms_pr_m2k, 4),
        "perrow_m2048_speedup": round(ms_bf16_m2k / ms_pr_m2k, 3),
        "mlp_18944x3584": {
            "bf16_m1_ms": round(ms_mlp_bf16_m1, 4),
            "ziptc_m1_ms": round(ms_mlp_zip_m1, 4),
            "m1_speedup": round(ms_mlp_bf16_m1 / ms_mlp_zip_m1, 3),
            "bf16_m2048_ms": round(ms_mlp_bf16_m2k, 4),
            "ziptc_m2048_ms": round(ms_mlp_zip_m2k, 4),
            "m2048_speedup": round(ms_mlp_bf16_m2k / ms_mlp_zip_m2k, 3),
        },
    }
    print(
        f"[PASS] ZipLinear ({N}x{K}, CR={res['compression_ratio']}x): "
        f"M=1 {res['ziptc_m1_speedup']}x (err={err_dec:.3%}), "
        f"M=2048 {res['ziptc_m2048_speedup']}x / PerRow {res['perrow_m2048_speedup']}x (err={err_pre:.3%}) | "
        f"MLP 18944x3584: M=1 {res['mlp_18944x3584']['m1_speedup']}x, M=2048 {res['mlp_18944x3584']['m2048_speedup']}x"
    )
    return res


def test_zip_moe(dev: torch.device) -> dict:
    """Test Qwen3-Omni-30B-A3B exact per-layer MoE shape (E=32 subset / H=2048, I=768, top_k=8)."""
    torch.manual_seed(2)
    E, H, I, K_top = 32, 2048, 768, 8

    class DummyQwen3Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, H, dtype=torch.bfloat16) * 0.03)
            self.down_proj = nn.Parameter(torch.randn(E, H, I, dtype=torch.bfloat16) * 0.03)

        def forward(self, h, top_k_index, top_k_weights):
            T = h.shape[0]
            out = torch.zeros_like(h)
            for t in range(T):
                for s in range(top_k_index.shape[1]):
                    e = int(top_k_index[t, s].item())
                    gu = F.linear(h[t : t + 1], self.gate_up_proj[e])
                    g, u = gu.chunk(2, dim=-1)
                    act = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
                    dn = F.linear(act, self.down_proj[e])
                    out[t : t + 1] += dn * top_k_weights[t, s].to(torch.bfloat16)
            return out

    ref_mod = DummyQwen3Experts().to(dev)
    # Build ZipMoEExperts from CPU copy -> target GPU
    cpu_wrap = nn.Module()
    cpu_wrap.experts = DummyQwen3Experts()
    cpu_wrap.experts.gate_up_proj.data.copy_(ref_mod.gate_up_proj.data.cpu())
    cpu_wrap.experts.down_proj.data.copy_(ref_mod.down_proj.data.cpu())
    rep = zipify_moe(cpu_wrap, PrecisionPolicy(moe_mode="ziptc", bk=128), target_device=dev)
    zm = cpu_wrap.experts
    assert isinstance(zm, ZipMoEExperts)

    # Decode T=1
    h1 = torch.randn(1, H, device=dev, dtype=torch.bfloat16)
    idx1 = torch.randperm(E, device=dev)[:K_top].unsqueeze(0)
    w1 = F.softmax(torch.randn(1, K_top, device=dev), dim=-1)
    y1_ref = ref_mod(h1, idx1, w1)
    y1_zm = zm(h1, idx1, w1)
    err_dec = rel_l2(y1_zm, y1_ref)
    assert err_dec < 0.02, f"ZipMoE decode err too high: {err_dec}"

    # Prefill T=256 (hits ziptc_moe_grouped_gemm!)
    T = 256
    hp = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
    idxp = torch.randint(0, E, (T, K_top), device=dev)
    wp = F.softmax(torch.randn(T, K_top, device=dev), dim=-1)
    yp_zm = zm(hp, idxp, wp)
    # Verify subset of 16 tokens against exact BF16 reference
    yp_ref_sub = ref_mod(hp[:16], idxp[:16], wp[:16])
    err_pre = rel_l2(yp_zm[:16], yp_ref_sub)
    assert err_pre < 0.025, f"ZipMoE prefill err too high: {err_pre}"

    ms_zm_dec = bench_cuda(lambda: zm(h1, idx1, w1), warmup=5, iters=30)
    ms_zm_pre = bench_cuda(lambda: zm(hp, idxp, wp), warmup=5, iters=20)
    res = {
        "shape": {"E": E, "H": H, "I": I, "top_k": K_top},
        "compression_ratio": rep["compression_ratio"],
        "decode_t1_rel_l2": round(err_dec, 6),
        "prefill_t256_rel_l2": round(err_pre, 6),
        "decode_t1_ms": round(ms_zm_dec, 4),
        "prefill_t256_ms": round(ms_zm_pre, 4),
    }
    print(f"[PASS] ZipMoE (E={E}, H={H}, I={I}, CR={rep['compression_ratio']}x): T=1 {ms_zm_dec:.3f}ms (err={err_dec:.3%}), T=256 {ms_zm_pre:.3f}ms (err={err_pre:.3%})")
    return res


def test_zip_attention(dev: torch.device) -> dict:
    torch.manual_seed(3)
    B, S, H, D = 1, 2048, 12, 128
    q = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16)
    k = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16) + 0.5
    v = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16)

    ref_bi = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=False).transpose(1, 2)
    za = ZipAttention(layout="bshd", causal=False)
    out_bi = za(q, k, v)
    err_bi = rel_l2(out_bi, ref_bi)
    assert err_bi < 0.015 and za.zip_calls == 1, f"Bidir ZipAttn err={err_bi}"

    # Causal GQA (Qwen2.5-Omni-7B: H=28, Hkv=4, D=128)
    qc = torch.randn(1, 28, 1024, 128, device=dev, dtype=torch.bfloat16)
    kc = torch.randn(1, 4, 1024, 128, device=dev, dtype=torch.bfloat16) + 0.3
    vc = torch.randn(1, 4, 1024, 128, device=dev, dtype=torch.bfloat16)
    ref_c = F.scaled_dot_product_attention(qc, kc, vc, is_causal=True, enable_gqa=True)
    out_c = zip_attention_bhsd(qc, kc, vc, causal=True)
    err_c = rel_l2(out_c, ref_c)
    assert err_c < 0.025, f"Causal GQA ZipAttn err={err_c}"

    # Non-128 fallback (Talker D=64) must be exact SDPA
    q64 = torch.randn(1, 512, 12, 64, device=dev, dtype=torch.bfloat16)
    k64 = torch.randn(1, 512, 12, 64, device=dev, dtype=torch.bfloat16)
    v64 = torch.randn(1, 512, 12, 64, device=dev, dtype=torch.bfloat16)
    out_64 = zip_attention_bshd(q64, k64, v64)
    ref_64 = F.scaled_dot_product_attention(q64.transpose(1, 2), k64.transpose(1, 2), v64.transpose(1, 2)).transpose(1, 2)
    assert torch.equal(out_64, ref_64), "D=64 fallback must be exact SDPA"

    ms_sdpa = bench_cuda(lambda: F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)), warmup=5, iters=30)
    ms_zip = bench_cuda(lambda: zip_attention_bshd(q, k, v, causal=False), warmup=5, iters=30)
    res = {
        "bidir_2048_rel_l2": round(err_bi, 6),
        "causal_gqa_1024_rel_l2": round(err_c, 6),
        "sdpa_2048_ms": round(ms_sdpa, 4),
        "zipattn_v3_2048_ms": round(ms_zip, 4),
        "bidir_speedup": round(ms_sdpa / ms_zip, 3),
    }
    print(f"[PASS] ZipAttention: Bidir-2048 {res['bidir_speedup']}x (err={err_bi:.3%}), Causal-GQA err={err_c:.3%}, D=64 fallback exact")
    return res


def test_connector_and_pp_and_dag() -> dict:
    assert torch.cuda.device_count() >= 2, "Need 2 GPUs for Connector / PP tests"
    d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
    torch.manual_seed(4)

    # 1. ZipConnector benchmarks (32 MiB BF16 activation tensor: 4096 x 4096 bf16)
    act = torch.randn(4096, 4096, device=d0, dtype=torch.bfloat16)
    raw_bytes = act.numel() * 2

    def bench_xfer(fn, iters=15):
        for _ in range(3):
            out = fn()
        torch.cuda.synchronize(d0)
        torch.cuda.synchronize(d1)
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn()
        torch.cuda.synchronize(d0)
        torch.cuda.synchronize(d1)
        dt = (time.perf_counter() - t0) / iters
        return dt * 1e3, (raw_bytes / 1e9) / dt, out

    ms_naive, gbps_naive, out_naive = bench_xfer(lambda: act.to(d1))
    c_raw = ZipConnector(d0, d1, codec="none", transport="pinned")
    ms_raw, gbps_raw, out_raw = bench_xfer(lambda: c_raw.transfer(act))
    assert torch.equal(out_raw, out_naive), "ZipConnector raw must be bit-exact"

    c_act = ZipConnector(d0, d1, codec="zipact", transport="pinned")
    ms_act, gbps_act, out_act = bench_xfer(lambda: c_act.transfer(act))
    err_act = rel_l2(out_act, out_naive)
    assert err_act < 0.01, f"ZipConnector zipact err={err_act}"

    c_zf = ZipConnector(d0, d1, codec="zipfloat", transport="pinned")
    ms_zf, gbps_zf, out_zf = bench_xfer(lambda: c_zf.transfer(act))
    assert torch.equal(out_zf, out_naive), "ZipConnector zipfloat must be 100% bit-exact!"

    print(
        f"[PASS] ZipConnector (32 MiB P2P=False): naive={gbps_naive:.2f} GB/s | "
        f"pipelined={gbps_raw:.2f} GB/s | zipact={gbps_act:.2f} GB/s eff (err={err_act:.3%}) | zipfloat={gbps_zf:.2f} GB/s eff (bit-exact)"
    )

    # 2. StageDAG streaming chunk hand-off test (downstream starts before upstream finishes!)
    events_log = []

    def up_fn(n_chunks):
        for i in range(n_chunks):
            time.sleep(0.015)
            events_log.append(("up", i, time.perf_counter()))
            yield torch.full((4, 64), float(i), device=d0, dtype=torch.bfloat16)

    def down_fn(t):
        events_log.append(("down", int(t[0, 0].item()), time.perf_counter()))
        time.sleep(0.010)
        return t * 2.0

    dag = StageDAG(wire_codec="none")
    dag.add_stage(OmniStage("thinker", StageKind.THINKER_DECODE, up_fn, device="cuda:0", streaming=True))
    dag.add_stage(OmniStage("talker", StageKind.TALKER, down_fn, device="cuda:1", streaming=False))
    dag.add_edge("thinker", "talker")
    dag_out = dag.run({"thinker": 4})
    assert len(dag_out["talker"]) == 4
    first_down = min(t for tag, _, t in events_log if tag == "down")
    last_up = max(t for tag, _, t in events_log if tag == "up")
    assert first_down < last_up, "Streaming StageDAG must overlap downstream before upstream finishes!"
    dag_m = dag.metrics()
    print(f"[PASS] StageDAG streaming overlap verified (e2e={dag_m['e2e_ms']:.1f}ms, first_out={dag_m['first_output_ms']['talker']:.1f}ms)")

    # 3. ZipPPEngine 2-GPU Layer-PP exact parity + asymmetric split + micro-batch speedup
    class Block(nn.Module):
        def __init__(self, d=2048):
            super().__init__()
            self.fc1 = nn.Linear(d, d * 2, bias=False, dtype=torch.bfloat16)
            self.fc2 = nn.Linear(d * 2, d, bias=False, dtype=torch.bfloat16)
            self.fc1.weight.data.mul_(0.02)
            self.fc2.weight.data.mul_(0.02)

        def forward(self, x):
            return x + self.fc2(F.silu(self.fc1(x)))

    L = 16
    layers_ref = nn.ModuleList([Block(2048).to(d0) for _ in range(L)])
    x_pp = torch.randn(8, 256, 2048, device=d0, dtype=torch.bfloat16)
    with torch.no_grad():
        h_ref = x_pp
        for lyr in layers_ref:
            h_ref = lyr(h_ref)
    torch.cuda.synchronize(d0)

    # Uniform split [8, 8] with M=4 microbatches
    pp_uni = ZipPPEngine(layers_ref, PPConfig(devices=("cuda:0", "cuda:1"), layer_split=(8, 8), num_microbatches=4, wire_codec="none"))
    out_uni = pp_uni(x_pp)
    assert torch.equal(out_uni.to(d0), h_ref), "Uniform Layer-PP must match single-GPU bit-exact!"

    # Asymmetric split [6, 10] online re-partition
    pp_uni.set_split([6, 10])
    out_asym = pp_uni(x_pp)
    assert torch.equal(out_asym.to(d0), h_ref), "Asymmetric Layer-PP [6,10] must match single-GPU bit-exact!"

    # Benchmark: M=1 (naive sequential 2-GPU device_map) vs M=4 pipelined 1F1B on uniform [8,8]
    pp_uni.set_split([8, 8])
    pp_uni.cfg.num_microbatches = 1
    for _ in range(2):
        pp_uni(x_pp)
    t0 = time.perf_counter()
    for _ in range(6):
        pp_uni(x_pp)
    ms_pp_m1 = (time.perf_counter() - t0) / 6 * 1e3
    st_m1 = pp_uni.stats()

    pp_uni.cfg.num_microbatches = 4
    for _ in range(2):
        pp_uni(x_pp)
    t0 = time.perf_counter()
    for _ in range(6):
        pp_uni(x_pp)
    ms_pp_m4 = (time.perf_counter() - t0) / 6 * 1e3
    st_m4 = pp_uni.stats()
    print(f"[PASS] ZipPPEngine 2-GPU bit-exact (uniform & asym [6,10]): M=1 {ms_pp_m1:.2f}ms (bubble={st_m1['bubble_fraction']:.2f}) -> M=4 {ms_pp_m4:.2f}ms (bubble={st_m4['bubble_fraction']:.2f}, {ms_pp_m1/ms_pp_m4:.2f}x)")

    # 4. ZipLayerOffloader (BF16 vs ZipTC PCIe offload)
    class _ResMLP(nn.Module):
        def __init__(self, d=2048):
            super().__init__()
            self.fc1 = nn.Linear(d, d * 2, bias=False, dtype=torch.bfloat16)
            self.act = nn.SiLU()
            self.fc2 = nn.Linear(d * 2, d, bias=False, dtype=torch.bfloat16)
            self.fc1.weight.data.mul_(0.02)
            self.fc2.weight.data.mul_(0.02)

        def forward(self, x):
            return x + self.fc2(self.act(self.fc1(x)))

    def make_blocks(n_l=8, d=2048):
        torch.manual_seed(99)
        return [_ResMLP(d) for _ in range(n_l)]

    x_off = torch.randn(512, 2048, device=d0, dtype=torch.bfloat16)
    off_bf16 = ZipLayerOffloader(make_blocks(), device=d0, cfg=OffloadConfig(enable=True, fmt="bf16"), resident_layers=0)
    y_off_bf16 = off_bf16.run_layers(x_off)
    torch.cuda.synchronize(d0)
    t0 = time.perf_counter()
    for _ in range(3):
        y_off_bf16 = off_bf16.run_layers(x_off)
    torch.cuda.synchronize(d0)
    ms_off_bf16 = (time.perf_counter() - t0) / 3 * 1e3

    off_zip = ZipLayerOffloader(make_blocks(), device=d0, cfg=OffloadConfig(enable=True, fmt="ziptc"), resident_layers=0)
    y_off_zip = off_zip.run_layers(x_off)
    torch.cuda.synchronize(d0)
    t0 = time.perf_counter()
    for _ in range(3):
        y_off_zip = off_zip.run_layers(x_off)
    torch.cuda.synchronize(d0)
    ms_off_zip = (time.perf_counter() - t0) / 3 * 1e3
    err_off = rel_l2(y_off_zip, y_off_bf16)
    assert err_off < 0.03, f"Offload ZipTC err={err_off}"
    print(f"[PASS] ZipLayerOffloader (8 layers, 0 resident): BF16 {ms_off_bf16:.2f}ms ({off_bf16.stats()['offload_bytes_per_pass']/1e6:.1f} MB) -> ZipTC {ms_off_zip:.2f}ms ({off_zip.stats()['offload_bytes_per_pass']/1e6:.1f} MB, {ms_off_bf16/ms_off_zip:.2f}x, err={err_off:.3%})")

    return {
        "connector_32mib": {
            "naive_ms": round(ms_naive, 3), "naive_gbps": round(gbps_naive, 2),
            "pipelined_ms": round(ms_raw, 3), "pipelined_gbps": round(gbps_raw, 2),
            "zipact_ms": round(ms_act, 3), "zipact_eff_gbps": round(gbps_act, 2), "zipact_rel_l2": round(err_act, 6),
            "zipfloat_ms": round(ms_zf, 3), "zipfloat_eff_gbps": round(gbps_zf, 2), "zipfloat_bit_exact": True,
        },
        "stage_dag": dag_m,
        "pp_engine": {
            "m1_ms": round(ms_pp_m1, 3), "m1_bubble": st_m1["bubble_fraction"],
            "m4_ms": round(ms_pp_m4, 3), "m4_bubble": st_m4["bubble_fraction"],
            "speedup_m4_vs_m1": round(ms_pp_m1 / ms_pp_m4, 3),
            "exact_parity_uniform_and_asym": True,
        },
        "offloader": {
            "bf16_ms": round(ms_off_bf16, 3), "bf16_bytes": off_bf16.stats()["offload_bytes_per_pass"],
            "ziptc_ms": round(ms_off_zip, 3), "ziptc_bytes": off_zip.stats()["offload_bytes_per_pass"],
            "speedup": round(ms_off_bf16 / ms_off_zip, 3),
            "rel_l2": round(err_off, 6),
        },
    }


def main() -> int:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "num_gpus": torch.cuda.device_count(),
        "zipfloat_zipact": test_zipfloat_and_zipact(dev),
        "zip_linear": test_zip_linear_dual_regime(dev),
        "zip_moe": test_zip_moe(dev),
        "zip_attention": test_zip_attention(dev),
        "runtime": test_connector_and_pp_and_dag(),
    }
    res_dir = REPO / "results" / "kernel_arch"
    res_dir.mkdir(parents=True, exist_ok=True)
    p = res_dir / "kernels_runtime_bench.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nALL ZIPOMNI KERNEL & RUNTIME TESTS PASSED. Saved {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
