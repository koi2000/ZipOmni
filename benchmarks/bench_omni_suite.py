#!/usr/bin/env python3
"""Comprehensive ZipOmni Multimodal & Omni-Model Fair Benchmark Suite.

Benchmarks ALL 6 local Omni / Multimodal models on 1x and 2x RTX 4090 (SM89, PCIe Gen4 P2P=False)
against equal-GPU BF16 baselines (both Eager and Static-KV CUDA Graph) with 40 Hz NVML telemetry
and real-prompt fidelity audits (Teacher-forced Top-1 Agree / Top-64 KL / CosSim, Audio Kubichek
DTW-MCD / Log-Mel CosSim / MAD):

  1. ``runtime_unit`` : Live CUDA Driver UnifiedVMMPool (2 MiB slab remap, 3x VA oversub) +
                        CUDA 13.2 Elastic Green Context (96:32 SM handoff + GreenScale law).
  2. ``qwen25_3b``    : Qwen2.5-Omni-3B (1G BF16 Eager/Graph vs ZipOmni {ultrafid, balanced} +
                        ZipDecodeGraph; 2G GIL-free MultiProcessStagePP BF16 vs ZipOmni).
  3. ``qwen25_7b``    : Qwen2.5-Omni-7B (1G BF16 Eager/Graph vs ZipOmni {ultrafid, balanced} +
                        ZipDecodeGraph; 2G GIL-free MultiProcessStagePP BF16 vs ZipOmni).
  4. ``qwen3_30b``    : Qwen3-Omni-30B-A3B-Instruct (2G Layer-Split ZipOmni with fixed per-pass
                        LayerSplit cache + Zero-Sync Batched Active-Expert Triton MoE Decode).
  5. ``minicpm_26``   : MiniCPM-o 2.6 (1G BF16 Eager/Graph vs ZipOmni {lossless, balanced} +
                        ZipDecodeGraph, real-prompt fidelity + B=4,S=1024 prefill).
  6. ``minicpm_45``   : MiniCPM-o 4.5 (1G BF16 Eager/Graph vs ZipOmni {lossless, balanced} +
                        ZipDecodeGraph, real-prompt fidelity + B=4,S=1024 prefill).
  7. ``qwen35_9b``    : Qwen3.5-9B Hybrid 24L Gated-DeltaNet + 8L Full-Attn VLM (1G BF16 Eager/Graph
                        vs ZipOmni {lossless, balanced} + ZipDecodeGraph, real-prompt fidelity + prefill).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("TORCH_HOME", "/data2/koi/omni_models/.torch_cache")
os.environ.setdefault("ZIPH3_BUILD_DIR", "/data2/koi/worktrees/zipomni/build/ext_cache")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/data2/koi/worktrees/zipomni/build/ext_cache")

ROOT = Path("/data2/koi/worktrees/zipomni")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from zipomni.profiling import (
    ResourceProfileSession,
    audio_quality_metrics,
    text_logit_quality_metrics,
)
from zipomni.runtime.decode_graph import ZipDecodeGraph
from zipomni.runtime.green_ctx_bridge import ElasticGreenContext
from zipomni.runtime.vmm_bridge import StageVMMManager

OUT_DIR = ROOT / "results" / "unified" / "omni_full"
FIXTURES = ROOT / "benchmarks" / "fixtures" / "omni_prompts.json"

MODEL_PATHS = {
    "qwen25_3b": "/data2/koi/omni_models/Qwen2.5-Omni-3B",
    "qwen25_7b": "/data2/koi/omni_models/Qwen2.5-Omni-7B",
    "qwen3_30b": "/data2/koi/omni_models/Qwen3-Omni-30B-A3B-Instruct",
    "minicpm_26": "/data2/koi/omni_models/MiniCPM-o-2_6",
    "minicpm_45": "/data2/koi/omni_models/MiniCPM-o-4_5",
    "qwen35_9b": "/data2/koi/omni_models/Qwen3.5-9B",
}

REAL_TEXT_PROMPTS = [
    "Explain how pipeline parallelism reduces memory pressure when serving a large multimodal transformer across two GPUs.",
    "Summarize the architectural trade-offs between standard multi-head attention and linear recurrent attention for long-context inference.",
    "Describe three practical engineering techniques to minimize PCIe transfer bottlenecks on dual-GPU workstations without NVLink.",
]


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()


def _load_prompts(ids: list[str]) -> list[dict]:
    d = json.loads(FIXTURES.read_text())
    by_id = {p["id"]: p for p in d["prompts"]}
    return [by_id[i] for i in ids]


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def _ensure_minicpm_shims() -> None:
    from bench_new_models_2026 import _install_optional_import_stubs

    _install_optional_import_stubs("librosa", "minicpmo", "vector_quantize_pytorch", "vocos")
    import transformers.models.whisper.modeling_whisper as mw

    if not hasattr(mw, "WHISPER_ATTENTION_CLASSES"):
        mw.WHISPER_ATTENTION_CLASSES = {
            "eager": mw.WhisperAttention,
            "sdpa": mw.WhisperAttention,
            "flash_attention_2": mw.WhisperAttention,
        }


@torch.no_grad()
def _teacher_forced_logits_llm(model, prompt_ids: torch.Tensor, cont_ids: torch.Tensor) -> torch.Tensor:
    """Single teacher-forced pass over [prompt + BF16 continuation], returning continuation logits [N, V]."""
    full = torch.cat([prompt_ids, cont_ids], dim=1)
    P = prompt_ids.shape[1]
    out = model(input_ids=full, use_cache=False)
    # Position P-1 predicts cont_ids[0], ..., position P+N-2 predicts cont_ids[N-1]
    return out.logits[0, P - 1 : P - 1 + cont_ids.shape[1], :].detach().float().cpu()


# =============================================================================
# 1. Runtime Unit Verification (UnifiedVMMPool + Elastic Green Context)
# =============================================================================
@torch.no_grad()
def run_runtime_unit() -> dict:
    print("\n================ [1] UnifiedVMMPool & Elastic Green Context Unit Verification ================", flush=True)
    with StageVMMManager(pool_gib=4.0, device="cuda:0") as vmm:
        va_thinker = vmm.register_stage_region("THINKER_KV", max_gib=4.0)
        va_talker = vmm.register_stage_region("TALKER_KV", max_gib=2.0)
        va_dit = vmm.register_stage_region("DIT_WORK", max_gib=4.0)
        va_vae = vmm.register_stage_region("VAE_WORK", max_gib=2.0)
        base_ptrs_before = {k: hex(r.base_ptr) for k, r in vmm.pool.regions.items()}

        e1 = vmm.ensure_stage_bytes("THINKER_KV", int(3.0 * (1024 ** 3)))
        e2 = vmm.ensure_stage_bytes("TALKER_KV", int(1.0 * (1024 ** 3)))
        va_thinker[:1024].fill_(42)
        va_talker[:1024].fill_(77)
        torch.cuda.synchronize(0)
        assert int(va_thinker[0].item()) == 42 and int(va_talker[0].item()) == 77

        with vmm.activate_stage("DIT_WORK", int(3.5 * (1024 ** 3)), release_on_exit=True) as (buf_dit, e3):
            buf_dit[:1024].fill_(99)
            torch.cuda.synchronize(0)
            assert int(buf_dit[0].item()) == 99

        with vmm.activate_stage("VAE_WORK", int(2.0 * (1024 ** 3)), release_on_exit=True) as (buf_vae, e4):
            buf_vae[:1024].fill_(123)
            torch.cuda.synchronize(0)
            assert int(buf_vae[0].item()) == 123

        base_ptrs_after = {k: hex(r.base_ptr) for k, r in vmm.pool.regions.items()}
        assert base_ptrs_before == base_ptrs_after, "VA pointer churn detected!"
        vmm_sum = vmm.summary()
        vmm_sum["zero_va_pointer_churn"] = True
        vmm_sum["events"] = [e1, e2, e3, e4]

    with ElasticGreenContext(heavy_sms=96, device_id=0) as gc_ctx:
        torch.cuda.synchronize(0)
        f2p_us, p2f_us = [], []
        for _ in range(50):
            f2p_us.append(gc_ctx.handoff_full_to_partitioned())
            p2f_us.append(gc_ctx.handoff_partitioned_to_full())
        torch.cuda.synchronize(0)
        dec_neg = gc_ctx.decide(heavy_est_ms=100.0, light_est_ms=15.0, batch_size=1)
        dec_pos = gc_ctx.decide(heavy_est_ms=100.0, light_est_ms=80.0, batch_size=1)
        dec_b4 = gc_ctx.decide(heavy_est_ms=100.0, light_est_ms=80.0, batch_size=4)
        assert not dec_neg.admitted and dec_pos.admitted and not dec_b4.admitted

        A = torch.randn((4096, 4096), device="cuda:0", dtype=torch.bfloat16)
        B = torch.randn((4096, 4096), device="cuda:0", dtype=torch.bfloat16)
        v = torch.randn((1, 4096), device="cuda:0", dtype=torch.bfloat16)
        for _ in range(3):
            _ = A @ B
            _ = v @ A
        torch.cuda.synchronize(0)
        t0 = time.perf_counter()
        for _ in range(10):
            _ = A @ B
            for _ in range(30):
                _ = v @ A
        torch.cuda.synchronize(0)
        serial_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        with torch.cuda.stream(gc_ctx.heavy_stream):
            for _ in range(10):
                _ = A @ B
        with torch.cuda.stream(gc_ctx.light_stream):
            for _ in range(300):
                _ = v @ A
        gc_ctx.heavy_stream.synchronize()
        gc_ctx.light_stream.synchronize()
        green_ms = (time.perf_counter() - t0) * 1000.0
        gc_sum = {
            "total_sms": gc_ctx.total_sms,
            "heavy_sms": gc_ctx.heavy_sms,
            "light_sms": gc_ctx.light_sms,
            "create_ms": gc_ctx.create_ms,
            "handoff_full_to_part_us_median": round(float(np.median(f2p_us)), 2),
            "handoff_part_to_full_us_median": round(float(np.median(p2f_us)), 2),
            "admission_checks": {
                "r0.15_B1": {"admitted": dec_neg.admitted, "reason": dec_neg.reason},
                "r0.80_B1": {"admitted": dec_pos.admitted, "reason": dec_pos.reason},
                "r0.80_B4": {"admitted": dec_b4.admitted, "reason": dec_b4.reason},
            },
            "coexec_microbench": {
                "serial_128sm_ms": round(serial_ms, 2),
                "green_96_32_ms": round(green_ms, 2),
                "speedup": round(serial_ms / max(1e-6, green_ms), 3),
            },
        }
    print(f"  [VMM PASS] phys={vmm_sum['physical_pool_gib']}GiB VA={vmm_sum['total_virtual_reserved_gib']}GiB | "
          f"[GreenCtx PASS] {gc_sum['heavy_sms']}:{gc_sum['light_sms']} SMs speedup={gc_sum['coexec_microbench']['speedup']}x", flush=True)
    _cleanup()
    return {"vmm": vmm_sum, "green_ctx": gc_sum}


# =============================================================================
# 2 & 3. Qwen2.5-Omni Family (3B & 7B): 1G Eager/Graph + 2G GIL-Free Stage-PP
# =============================================================================
@torch.no_grad()
def run_qwen25_omni(model_key: str) -> dict:
    model_path = MODEL_PATHS[model_key]
    model_name = Path(model_path).name
    print(f"\n================ [{model_name}] 1G (BF16 vs ZipOmni + DecodeGraph) & 2G GIL-Free Stage-PP ================", flush=True)
    from zipomni.adapters.mp_stage_pp import MultiProcessStagePP
    from zipomni.adapters.qwen_omni import QwenOmniAdapter

    prompts = _load_prompts(["text_decode_01", "img_urban_01", "aud_short_5s_01"])
    max_new = 64
    talker_max = 300

    ref_seqs: dict[str, torch.Tensor] = {}
    ref_logits: dict[str, torch.Tensor] = {}
    ref_wavs: dict[str, np.ndarray] = {}
    runs_1g: list[dict] = []

    for label, policy in [
        ("1G_hf_bf16", "bf16"),
        ("1G_zipomni_ultrafid", "ultrafid"),
        ("1G_zipomni_balanced", "balanced"),
    ]:
        t_load = time.perf_counter()
        ad = QwenOmniAdapter(model_path, placement="single", enable_talker=True).load()
        if policy != "bf16":
            ad.apply_precision(policy)
        cold_load_s = round(time.perf_counter() - t_load, 2)

        # Warmup sequential (excluded)
        inp_w = ad.prepare(prompts[0]["user_text"], audio_output=True)
        _ = ad.generate_sequential(inp_w, max_new_tokens=8, talker_max_new_tokens=30, return_audio=True)
        torch.cuda.synchronize(0)

        # 1A. End-to-End Multimodal Text + Audio Sequential (same exact protocol for audio MCD!)
        per_prompt = []
        for p in prompts:
            imgs = [p["image"]] if p.get("image") else ()
            auds = [p["audio"]] if p.get("audio") else ()
            inp = ad.prepare(p["user_text"], images=imgs, audios=auds, audio_output=True)
            P = int(inp["input_ids"].shape[1])

            with ResourceProfileSession(devices=(0,), hz=40.0) as prof:
                with prof.stage("OMNI_E2E"):
                    out = ad.generate_sequential(
                        inp, max_new_tokens=max_new, talker_max_new_tokens=talker_max,
                        greedy=True, seed=0, return_audio=True,
                    )
            pd = prof.to_dict()

            # Teacher-forced continuation logits on BF16 reference sequence (gold-standard Exp4 protocol!)
            if label == "1G_hf_bf16":
                ref_seqs[p["id"]] = out.text_ids.cpu()
            tf_seq = ref_seqs[p["id"]]
            tf_inp = dict(inp)
            tf_inp["input_ids"] = tf_seq.to(ad.embed_device)
            tf_inp["attention_mask"] = torch.ones_like(tf_inp["input_ids"])
            use_aiv = bool(tf_inp.get("pixel_values_videos") is not None and tf_inp.get("input_features") is not None)
            out_tf = ad.thinker(**tf_inp, use_cache=False, use_audio_in_video=use_aiv)
            lg = out_tf.logits[0, max(0, P - 1) : -1, :].detach().float().cpu()
            del out_tf
            if label == "1G_hf_bf16":
                ref_logits[p["id"]] = lg
                logit_q = {"top1_agree_pct": 100.0, "top64_kl": 0.0, "cos_sim": 1.0, "rel_l2": 0.0}
            else:
                logit_q = text_logit_quality_metrics(ref_logits[p["id"]], lg)

            wav_np = out.waveform.numpy() if out.waveform is not None else np.zeros(0, dtype=np.float32)
            if label == "1G_hf_bf16":
                ref_wavs[p["id"]] = wav_np
                aud_q = {"mad": 0.0, "mcd_db": 0.0, "mcd_unaligned_db": 0.0, "log_mel_cosine": 1.0, "snr_db": 99.99, "len_ratio": 1.0}
            else:
                aud_q = audio_quality_metrics(ref_wavs[p["id"]], wav_np, sample_rate=24000)

            m = out.metrics
            per_prompt.append({
                "prompt_id": p["id"],
                "e2e_s": round(float(m.get("e2e_s") or pd["total_wall_s"]), 3),
                "ttft_ms": round(float(m.get("ttft_s") or 0.0) * 1000.0, 2),
                "tpot_ms": round(float(m.get("tpot_s") or 0.0) * 1000.0, 2),
                "itl_p99_ms": round(float(m.get("itl_p99_s") or 0.0) * 1000.0, 2),
                "ttfa_s": round(float(m.get("ttfa_s") or 0.0), 3),
                "rtf": round(float(m.get("rtf") or 0.0), 3),
                "gen_tokens": int(m.get("gen_tokens") or 0),
                "peak_vram_gib": pd["peak_vram_gib"][0],
                "telemetry": pd["telemetry"],
                "logit_quality": logit_q,
                "audio_quality": aud_q,
                "text_preview": (out.text or "")[:140],
            })

        # 1B. Thinker Static-KV CUDA Graph Decode (eliminates HF Python dispatch wall!)
        graph_rows = []
        runner = ZipDecodeGraph(ad.thinker, max_cache_len=2048, device="cuda:0", use_mrope=True)
        try:
            for p in prompts[:2]:
                imgs = [p["image"]] if p.get("image") else ()
                inp_g = ad.prepare(p["user_text"], images=imgs, audio_output=False)
                gr = runner.generate_greedy(inp_g, max_new_tokens=max_new)
                graph_rows.append({
                    "prompt_id": p["id"],
                    "prefill_ms": gr.prefill_ms,
                    "graph_tpot_ms": gr.tpot_ms_mean,
                    "graph_itl_p99_ms": gr.itl_p99_ms,
                    "graph_tok_per_s": gr.decode_tok_per_s,
                    "capture_ms": gr.graph_capture_ms,
                })
        finally:
            runner.close()
            del runner

        rec = {
            "label": label,
            "num_gpus": 1,
            "policy": policy,
            "cold_load_s": cold_load_s,
            "mean_e2e_s": round(float(np.mean([r["e2e_s"] for r in per_prompt])), 3),
            "mean_ttft_ms": round(float(np.mean([r["ttft_ms"] for r in per_prompt])), 2),
            "mean_tpot_eager_ms": round(float(np.mean([r["tpot_ms"] for r in per_prompt])), 2),
            "mean_tpot_graph_ms": round(float(np.mean([r["graph_tpot_ms"] for r in graph_rows])), 2),
            "mean_decode_graph_tok_s": round(float(np.mean([r["graph_tok_per_s"] for r in graph_rows])), 1),
            "mean_itl_p99_graph_ms": round(float(np.mean([r["graph_itl_p99_ms"] for r in graph_rows])), 2),
            "peak_vram_gib": round(max(r["peak_vram_gib"] for r in per_prompt), 3),
            "mean_power_w": round(float(np.mean([r["telemetry"]["mean_power_w"] for r in per_prompt])), 1),
            "mean_energy_j": round(float(np.mean([r["telemetry"]["total_energy_j"] for r in per_prompt])), 1),
            "mean_top1_pct": round(float(np.mean([r["logit_quality"]["top1_agree_pct"] for r in per_prompt])), 2),
            "mean_top64_kl": round(float(np.mean([r["logit_quality"]["top64_kl"] for r in per_prompt])), 6),
            "mean_audio_mcd_db": round(float(np.mean([r["audio_quality"]["mcd_db"] for r in per_prompt])), 3),
            "mean_audio_mel_cos": round(float(np.mean([r["audio_quality"]["log_mel_cosine"] for r in per_prompt])), 5),
            "mean_audio_mad": round(float(np.mean([r["audio_quality"]["mad"] for r in per_prompt])), 5),
            "per_prompt": per_prompt,
            "thinker_graph_runs": graph_rows,
        }
        runs_1g.append(rec)
        print(
            f"  [{label:20s}] E2E={rec['mean_e2e_s']:5.2f}s | EagerTPOT={rec['mean_tpot_eager_ms']:5.2f}ms -> "
            f"GraphTPOT={rec['mean_tpot_graph_ms']:5.2f}ms ({rec['mean_decode_graph_tok_s']:5.1f} tok/s) | "
            f"VRAM={rec['peak_vram_gib']:.2f}G | Top1={rec['mean_top1_pct']:.2f}% KL={rec['mean_top64_kl']:.5f} | "
            f"MCD={rec['mean_audio_mcd_db']:.2f}dB (MelCos={rec['mean_audio_mel_cos']:.4f})",
            flush=True,
        )
        del ad
        _cleanup()

    # 2. 2G GIL-Free MultiProcessStagePP (BF16 vs ZipOmni ultrafid & balanced)
    runs_2g: list[dict] = []
    for label, mode, use_zipact in [
        ("2G_disagg_bf16_mp_stagepp", "bf16", False),
        ("2G_zipomni_ultrafid_mp_stagepp", "ultrafid", True),
        ("2G_zipomni_balanced_mp_stagepp", "balanced", True),
    ]:
        mp_runner = MultiProcessStagePP(
            model_path, mode=mode, use_zipact=use_zipact, vocoder_chunk=360, vocoder_first_chunk=32,
        )
        t_load = time.perf_counter()
        mp_runner.start()
        cold_load_s = round(time.perf_counter() - t_load, 2)
        try:
            # Warmup (excluded)
            _ = mp_runner.run_prompt(prompts[0], max_new_tokens=8, talker_max_new_tokens=40, want_audio=True, seed=0)
            per_p = []
            for p in prompts:
                with ResourceProfileSession(devices=(0, 1), hz=40.0) as prof:
                    with prof.stage("MP_STAGE_PP"):
                        r = mp_runner.run_prompt(
                            p, max_new_tokens=max_new, talker_max_new_tokens=talker_max, want_audio=True, seed=0,
                        )
                pd = prof.to_dict()
                m = r["metrics"]
                per_p.append({
                    "prompt_id": p["id"],
                    "e2e_s": round(float(m["e2e_s"]), 3),
                    "ttft_ms": round(float(m["ttft_s"]) * 1000.0, 2),
                    "tpot_ms": round(float(m["tpot_s"] or 0.0) * 1000.0, 2),
                    "ttfa_s": round(float(m.get("ttfa_s") or 0.0), 3),
                    "rtf": round(float(m.get("rtf") or 0.0), 3),
                    "peak_vram_gib": [round(x, 3) for x in r["peak_vram_gib"]],
                    "telemetry": pd["telemetry"],
                })
            rec2 = {
                "label": label,
                "num_gpus": 2,
                "mode": mode,
                "use_zipact": use_zipact,
                "cold_load_s": cold_load_s,
                "mean_e2e_s": round(float(np.mean([r["e2e_s"] for r in per_p])), 3),
                "mean_ttft_ms": round(float(np.mean([r["ttft_ms"] for r in per_p])), 2),
                "mean_tpot_ms": round(float(np.mean([r["tpot_ms"] for r in per_p])), 2),
                "mean_ttfa_s": round(float(np.mean([r["ttfa_s"] for r in per_p])), 3),
                "mean_rtf": round(float(np.mean([r["rtf"] for r in per_p])), 3),
                "peak_vram_max_gib": round(max(max(r["peak_vram_gib"]) for r in per_p), 3),
                "peak_vram_sum_gib": round(max(sum(r["peak_vram_gib"]) for r in per_p), 3),
                "mean_power_w": round(float(np.mean([r["telemetry"]["mean_power_w"] for r in per_p])), 1),
                "mean_energy_j": round(float(np.mean([r["telemetry"]["total_energy_j"] for r in per_p])), 1),
                "per_prompt": per_p,
            }
            runs_2g.append(rec2)
            print(
                f"  [{label:30s}] E2E={rec2['mean_e2e_s']:5.2f}s | TTFA={rec2['mean_ttfa_s']:4.2f}s | "
                f"TTFT={rec2['mean_ttft_ms']:5.1f}ms TPOT={rec2['mean_tpot_ms']:5.2f}ms | "
                f"VRAM_max={rec2['peak_vram_max_gib']:.2f}G (sum {rec2['peak_vram_sum_gib']:.2f}G) | "
                f"E={rec2['mean_energy_j']:.0f}J",
                flush=True,
            )
        finally:
            mp_runner.close()
            _cleanup()

    return {"model": model_name, "runs_1g": runs_1g, "runs_2g_stagepp": runs_2g}


# =============================================================================
# 4. Qwen3-Omni-30B-A3B-Instruct (2G Layer-Split + Zero-Sync Batched MoE)
# =============================================================================
@torch.no_grad()
def run_qwen3_30b() -> dict:
    print("\n================ [Qwen3-Omni-30B-A3B-Instruct] 2G Layer-Split (Fixed Cache + Zero-Sync MoE) ================", flush=True)
    from zipomni.adapters.qwen_omni import QwenOmniAdapter

    prompts = _load_prompts(["text_decode_01", "img_urban_01", "aud_short_5s_01"])
    t_load = time.perf_counter()
    ad = QwenOmniAdapter(MODEL_PATHS["qwen3_30b"], placement="layer_split", enable_talker=True, load_device="cpu").load()
    prec_rep = ad.apply_precision("balanced")
    ad.place()
    cold_load_s = round(time.perf_counter() - t_load, 2)
    print(f"  [Loaded & zipped in {cold_load_s}s] thinker={prec_rep.get('thinker')}", flush=True)

    # Warmup
    inp_w = ad.prepare(prompts[0]["user_text"], audio_output=True)
    _ = ad.generate_sequential(inp_w, max_new_tokens=6, talker_max_new_tokens=20, return_audio=True)
    torch.cuda.synchronize(0); torch.cuda.synchronize(1)

    per_prompt = []
    for p in prompts:
        imgs = [p["image"]] if p.get("image") else ()
        auds = [p["audio"]] if p.get("audio") else ()
        inp = ad.prepare(p["user_text"], images=imgs, audios=auds, audio_output=True)
        with ResourceProfileSession(devices=(0, 1), hz=40.0) as prof:
            with prof.stage("QWEN3_OMNI_E2E"):
                out = ad.generate_sequential(
                    inp, max_new_tokens=48, talker_max_new_tokens=100,
                    greedy=True, seed=0, return_audio=True,
                )
        pd = prof.to_dict()
        m = out.metrics
        per_prompt.append({
            "prompt_id": p["id"],
            "e2e_s": round(float(m.get("e2e_s") or pd["total_wall_s"]), 3),
            "ttft_ms": round(float(m.get("ttft_s") or 0.0) * 1000.0, 2),
            "tpot_ms": round(float(m.get("tpot_s") or 0.0) * 1000.0, 2),
            "itl_p99_ms": round(float(m.get("itl_p99_s") or 0.0) * 1000.0, 2),
            "ttfa_s": round(float(m.get("ttfa_s") or 0.0), 3),
            "audio_s": round(out.waveform.numel() / 24000.0, 2) if out.waveform is not None else 0.0,
            "rtf": round(float(m.get("rtf") or 0.0), 3),
            "gen_tokens": int(m.get("gen_tokens") or 0),
            "peak_vram_gib": pd["peak_vram_gib"],
            "telemetry": pd["telemetry"],
            "text_preview": (out.text or "")[:180],
        })
        print(
            f"  [Qwen3-30B-A3B {p['id']:15s}] E2E={per_prompt[-1]['e2e_s']:5.2f}s | TTFT={per_prompt[-1]['ttft_ms']:5.1f}ms | "
            f"TPOT={per_prompt[-1]['tpot_ms']:5.2f}ms ({1000.0/max(1e-6,per_prompt[-1]['tpot_ms']):4.1f} tok/s) | "
            f"VRAM={per_prompt[-1]['peak_vram_gib']} | TEXT={per_prompt[-1]['text_preview'][:80]!r}",
            flush=True,
        )

    mean_tpot = float(np.mean([r["tpot_ms"] for r in per_prompt]))
    rec = {
        "model": "Qwen3-Omni-30B-A3B-Instruct",
        "num_gpus": 2,
        "placement": "layer_split",
        "policy": "zipomni_balanced_zerosync_moe",
        "cold_load_s": cold_load_s,
        "mean_e2e_s": round(float(np.mean([r["e2e_s"] for r in per_prompt])), 3),
        "mean_ttft_ms": round(float(np.mean([r["ttft_ms"] for r in per_prompt])), 2),
        "mean_tpot_ms": round(mean_tpot, 2),
        "decode_tok_per_s": round(1000.0 / max(1e-6, mean_tpot), 2),
        "mean_itl_p99_ms": round(float(np.mean([r["itl_p99_ms"] for r in per_prompt])), 2),
        "speedup_tpot_vs_bf16_offload": round(1065.4 / max(1e-6, mean_tpot), 2),
        "speedup_tpot_vs_prior_loop_moe": round(125.77 / max(1e-6, mean_tpot), 2),
        "peak_vram_max_gib": round(max(max(r["peak_vram_gib"]) for r in per_prompt), 3),
        "peak_vram_sum_gib": round(max(sum(r["peak_vram_gib"]) for r in per_prompt), 3),
        "mean_power_w": round(float(np.mean([r["telemetry"]["mean_power_w"] for r in per_prompt])), 1),
        "mean_energy_j": round(float(np.mean([r["telemetry"]["total_energy_j"] for r in per_prompt])), 1),
        "per_prompt": per_prompt,
        "baselines_note": "2G HF BF16 Resident OOMs on load (65.7 GiB > 47.0 GiB); 2G BF16 CPU-Offload TPOT=1065.4ms (E2E=77.7s); Exp4 stream-BF16 fidelity Top-1=97.92%, KL=0.0056",
    }
    del ad
    _cleanup()
    return rec


# =============================================================================
# 5, 6, 7. MiniCPM-o 2.6, MiniCPM-o 4.5, and Qwen3.5-9B (Real Prompts + DecodeGraph)
# =============================================================================
@torch.no_grad()
def _bench_causal_omni_model(
    model_name: str,
    loader_fn,
    target_submod_fn,
    run_mod_fn,
    tokenizer,
    *,
    use_mrope: bool = False,
    modes: tuple[str, ...] = ("bf16", "lossless", "balanced"),
) -> dict:
    from zipomni.kernels.tc_dispatcher import dispatch_module

    print(f"\n================ [{model_name}] 1G BF16 (Eager & Graph) vs ZipOmni ({', '.join(modes[1:])}) ================", flush=True)
    # Prepare real tokenized prompts + real long prefill batch (B=4, S=1024 repeating real prose tokens!)
    prompt_tensors = [tokenizer(p, return_tensors="pt").input_ids.to("cuda:0") for p in REAL_TEXT_PROMPTS]
    long_text = " ".join(REAL_TEXT_PROMPTS * 40)
    long_ids = tokenizer(long_text, return_tensors="pt").input_ids[0, :1024].unsqueeze(0).repeat(4, 1).to("cuda:0")
    if long_ids.shape[1] < 1024:
        pad = long_ids.repeat(1, (1024 // long_ids.shape[1]) + 1)[:, :1024]
        long_ids = pad.contiguous()

    ref_conts: list[torch.Tensor] = []
    ref_logits: list[torch.Tensor] = []
    rows: list[dict] = []

    for mode in modes:
        t_load = time.perf_counter()
        full_model = loader_fn()
        run_mod = run_mod_fn(full_model)
        disp_rep = None
        if mode != "bf16":
            disp_rep = dispatch_module(
                target_submod_fn(full_model), mode, modality="thinker", stage_name="THINKER", target_device="cuda:0",
            )
        torch.cuda.empty_cache()
        cold_load_s = round(time.perf_counter() - t_load, 2)
        load_vram = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 3)

        # Warmup
        _ = run_mod(input_ids=prompt_tensors[0], use_cache=False)
        torch.cuda.synchronize(0)

        # 1. Exact Real-Prompt Fidelity (teacher-forced continuation logits on BF16 greedy continuations)
        logit_qs = []
        for idx, pids in enumerate(prompt_tensors):
            if mode == "bf16":
                out_p = run_mod(input_ids=pids, use_cache=True)
                pkv = out_p.past_key_values
                nxt = out_p.logits[:, -1:, :].argmax(-1)
                toks = [nxt]
                for _ in range(47):
                    od = run_mod(input_ids=nxt, past_key_values=pkv, use_cache=True)
                    pkv = od.past_key_values
                    nxt = od.logits[:, -1:, :].argmax(-1)
                    toks.append(nxt)
                cont = torch.cat(toks, dim=1)
                ref_conts.append(cont)
                del pkv, out_p, od
            lg = _teacher_forced_logits_llm(run_mod, pids, ref_conts[idx])
            if mode == "bf16":
                ref_logits.append(lg)
                logit_qs.append({"top1_agree_pct": 100.0, "top64_kl": 0.0, "cos_sim": 1.0, "rel_l2": 0.0})
            else:
                logit_qs.append(text_logit_quality_metrics(ref_logits[idx], lg))
        lqual = {
            "top1_agree_pct": round(float(np.mean([q["top1_agree_pct"] for q in logit_qs])), 3),
            "top64_kl": round(float(np.mean([q["top64_kl"] for q in logit_qs])), 6),
            "cos_sim": round(float(np.mean([q["cos_sim"] for q in logit_qs])), 6),
            "rel_l2": round(float(np.mean([q["rel_l2"] for q in logit_qs])), 6),
            "n_positions": int(sum(c.shape[1] for c in ref_conts)),
        }

        # 2. Profiled Batched Prefill (B=4, S=1024 = 4096 real tokens) + Eager Decode (64 tok)
        with ResourceProfileSession(devices=(0,), hz=40.0) as prof:
            with prof.stage("PREFILL_B4_S1024"):
                for _ in range(3):
                    _ = run_mod(input_ids=long_ids, use_cache=False)
            with prof.stage("DECODE_EAGER_64TOK"):
                out_p = run_mod(input_ids=prompt_tensors[0], use_cache=True)
                pkv = out_p.past_key_values
                nxt = out_p.logits[:, -1:, :].argmax(-1)
                for _ in range(63):
                    out_d = run_mod(input_ids=nxt, past_key_values=pkv, use_cache=True)
                    pkv = out_d.past_key_values
                    nxt = out_d.logits[:, -1:, :].argmax(-1)
        pd = prof.to_dict()
        del out_p, pkv, out_d
        st = {s["name"]: s["wall_s"] for s in pd["stages"]}
        prefill_ms = st["PREFILL_B4_S1024"] * 1000.0 / 3.0
        eager_tpot_ms = st["DECODE_EAGER_64TOK"] * 1000.0 / 64.0

        # 3. Static-KV CUDA Graph Decode (64 tokens, profiled separately after 1-shot capture!)
        graph_tpot_ms = None
        graph_tok_s = None
        graph_p99_ms = None
        graph_preview = ""
        if mode != "lossless":  # ZipFloat Triton GEMV decode is exact-storage mode; Graph tested on BF16 & balanced
            runner = ZipDecodeGraph(run_mod, max_cache_len=512, device="cuda:0", use_mrope=use_mrope)
            try:
                # Warm capture
                _ = runner.generate_greedy({"input_ids": prompt_tensors[0]}, max_new_tokens=16)
                with ResourceProfileSession(devices=(0,), hz=40.0) as gprof:
                    with gprof.stage("DECODE_GRAPH_64TOK"):
                        gr = runner.generate_greedy({"input_ids": prompt_tensors[0]}, max_new_tokens=64)
                graph_tpot_ms = gr.tpot_ms_mean
                graph_tok_s = gr.decode_tok_per_s
                graph_p99_ms = gr.itl_p99_ms
                graph_preview = tokenizer.decode(gr.generated_ids[0].tolist())[:140]
                g_tel = gprof.to_dict()["telemetry"]
            finally:
                runner.close()
                del runner
        else:
            g_tel = None

        rec = {
            "mode": mode,
            "cold_load_s": cold_load_s,
            "load_vram_gib": load_vram,
            "peak_vram_gib": pd["peak_vram_gib"][0],
            "prefill_b4s1024_ms": round(prefill_ms, 2),
            "prefill_tok_per_s": round(4096.0 / (prefill_ms / 1000.0), 1),
            "decode_eager_tpot_ms": round(eager_tpot_ms, 2),
            "decode_eager_tok_per_s": round(1000.0 / max(1e-6, eager_tpot_ms), 1),
            "decode_graph_tpot_ms": round(graph_tpot_ms, 2) if graph_tpot_ms is not None else None,
            "decode_graph_tok_per_s": round(graph_tok_s, 1) if graph_tok_s is not None else None,
            "decode_graph_itl_p99_ms": round(graph_p99_ms, 2) if graph_p99_ms is not None else None,
            "telemetry_prefill_eager": pd["telemetry"],
            "telemetry_graph_decode": g_tel,
            "logit_quality": lqual,
            "text_preview": graph_preview,
            "dispatch": disp_rep,
        }
        rows.append(rec)
        g_str = f"Graph={rec['decode_graph_tpot_ms']:5.2f}ms ({rec['decode_graph_tok_per_s']:5.1f} tok/s)" if graph_tpot_ms else "Graph=N/A"
        print(
            f"  [{model_name:14s} {mode:9s}] VRAM={load_vram:.2f}G (pk {rec['peak_vram_gib']:.2f}G) | "
            f"PF={prefill_ms:5.1f}ms ({rec['prefill_tok_per_s']:6.0f} tok/s) | "
            f"Eager={eager_tpot_ms:5.2f}ms | {g_str} | Top1={lqual['top1_agree_pct']:.2f}% KL={lqual['top64_kl']:.5f}",
            flush=True,
        )
        del full_model, run_mod
        _cleanup()

    return {"model": model_name, "runs": rows}


def run_minicpm_26() -> dict:
    _ensure_minicpm_shims()
    from transformers import AutoConfig, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    path = MODEL_PATHS["minicpm_26"]
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    cfg.init_tts = False
    cls = get_class_from_dynamic_module(cfg.auto_map["AutoModel"], path)
    if not hasattr(cls, "all_tied_weights_keys"):
        cls.all_tied_weights_keys = {}
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)

    return _bench_causal_omni_model(
        "MiniCPM-o-2_6",
        lambda: cls.from_pretrained(path, config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa").eval().to("cuda:0"),
        lambda m: m.llm.model,
        lambda m: m.llm,
        tok,
        use_mrope=False,
    )


def run_minicpm_45() -> dict:
    _ensure_minicpm_shims()
    from transformers import AutoConfig, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    path = MODEL_PATHS["minicpm_45"]
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    cfg.init_tts = False
    cls = get_class_from_dynamic_module(cfg.auto_map["AutoModel"], path)
    if not hasattr(cls, "all_tied_weights_keys"):
        cls.all_tied_weights_keys = {}
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)

    return _bench_causal_omni_model(
        "MiniCPM-o-4_5",
        lambda: cls.from_pretrained(path, config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa").eval().to("cuda:0"),
        lambda m: m.llm.model,
        lambda m: m.llm,
        tok,
        use_mrope=False,
    )


def run_qwen35_9b() -> dict:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    path = MODEL_PATHS["qwen35_9b"]
    proc = AutoProcessor.from_pretrained(path)

    return _bench_causal_omni_model(
        "Qwen3.5-9B",
        lambda: AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa").eval().to("cuda:0"),
        lambda m: m.model.language_model,
        lambda m: m,
        proc.tokenizer,
        use_mrope=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--exp",
        default="runtime_unit,qwen25_3b,qwen25_7b,qwen3_30b,minicpm_26,minicpm_45,qwen35_9b",
    )
    args = ap.parse_args()
    exps = [x.strip() for x in args.exp.split(",") if x.strip()]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "omni_full_results.json"
    res = json.loads(out_file.read_text()) if out_file.is_file() else {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    dispatch = {
        "runtime_unit": run_runtime_unit,
        "qwen25_3b": lambda: run_qwen25_omni("qwen25_3b"),
        "qwen25_7b": lambda: run_qwen25_omni("qwen25_7b"),
        "qwen3_30b": run_qwen3_30b,
        "minicpm_26": run_minicpm_26,
        "minicpm_45": run_minicpm_45,
        "qwen35_9b": run_qwen35_9b,
    }
    for name in exps:
        if name not in dispatch:
            raise ValueError(f"Unknown experiment: {name!r}")
        res[name] = dispatch[name]()
        res["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        _save(out_file, res)

    print(f"\nSaved complete Omni benchmark suite to {out_file}", flush=True)


if __name__ == "__main__":
    main()
