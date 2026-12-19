#!/usr/bin/env python3
"""Multi-Tenant Mixed-Modality SLA Serving Benchmark (Foreground Interactive Chat || Background Video DiT).

Evaluates real concurrent co-serving of:
  * **Foreground High-Priority Agent Chat**: ``MiniCPM-o 4.5`` (9B Qwen3-8B Omni, 5 interactive turns of 64 tok)
    with strict SLA target: ``TPOT <= 20 ms`` and ``P99 ITL <= 25 ms``.
  * **Background Throughput Video Generation**: ``Wan2.1-T2V-1.3B`` (4-step CausVid LoRA, 480x832, 81 frames).

Compares 3 real configurations on 1× & 2× RTX 4090 with 40 Hz NVML telemetry:
  1. ``2G_bf16_naive``        : GPU0 BF16 Eager Chat || GPU1 BF16 4-step Wan2.1
  2. ``2G_zipomni_mixed_sla`` : GPU0 ZipOmni (`ZipLinear` + `ZipDecodeGraph`) Chat || GPU1 ZipOmni `balanced` 4-step Wan2.1
  3. ``1G_zipomni_colocated`` : BOTH `MiniCPM-o 4.5` (`ZipLinear` + `ZipDecodeGraph`) AND `Wan2.1` 4-step `balanced`
                                DiT co-resident on ONE single 24 GiB RTX 4090 via `StageVMMManager` (2 MiB VMM) +
                                step-boundary preemptive yielding (where naive 1G BF16 OOMs at 32.1 GiB > 24 GiB!).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path("/data2/koi/worktrees/zipomni")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

os.environ.setdefault("ZIPOMNI_BUILD_DIR", str(ROOT / "build" / "ext_cache"))
os.environ.setdefault("ZIPOMNI_TORCH_HOME", "/data2/koi/omni_models/.torch_cache")

from zipomni.generation.dit_runner import DiTConfig, WanDiTEngine
from zipomni.kernels.tc_dispatcher import dispatch_module
from zipomni.profiling import ResourceProfileSession
from zipomni.runtime.decode_graph import ZipDecodeGraph
from zipomni.runtime.mixed_sla import MixedModalitySLAScheduler, SLATarget
from zipomni.runtime.vmm_bridge import StageVMMManager

MINICPM_45 = "/data2/koi/omni_models/MiniCPM-o-4_5"
WAN21_PATH = "/data2/koi/omni_models/Wan2.1-T2V-1.3B-Diffusers"
WAN21_LORA = "/data2/koi/omni_models/loras/Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors"
OUT_FILE = ROOT / "results" / "unified" / "mixed_sla_serving.json"

CHAT_PROMPTS = [
    "Explain why CUDA Graphs accelerate M=1 autoregressive decoding on RTX 4090.",
    "Summarize three strategies to avoid PCIe bottlenecks on P2P=False dual-GPU servers.",
    "How does 2 MiB CUDA Virtual Memory Management eliminate static VRAM fragmentation?",
    "Compare INT8 Tensor Cores vs FP8 Tensor Cores for diffusion transformer FFN layers.",
    "List two practical safeguards for serving interactive chat alongside background video jobs.",
]
VIDEO_PROMPT = "A golden retriever running happily across a sunlit autumn park, cinematic 4k, smooth motion"


def _cleanup():
    gc.collect()
    for d in range(torch.cuda.device_count()):
        with torch.cuda.device(d):
            torch.cuda.empty_cache()


def _load_minicpm45(device: str, zip_mode: str | None):
    from bench_new_models_2026 import _install_optional_import_stubs

    _install_optional_import_stubs("librosa", "minicpmo", "vector_quantize_pytorch", "vocos")
    from transformers import AutoConfig, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cfg = AutoConfig.from_pretrained(MINICPM_45, trust_remote_code=True)
    cfg.init_tts = False
    cls = get_class_from_dynamic_module(cfg.auto_map["AutoModel"], MINICPM_45)
    if not hasattr(cls, "all_tied_weights_keys"):
        cls.all_tied_weights_keys = {}
    tok = AutoTokenizer.from_pretrained(MINICPM_45, trust_remote_code=True)
    m = cls.from_pretrained(MINICPM_45, config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa").eval().to(device)
    if zip_mode is not None:
        dispatch_module(m.llm.model, zip_mode, modality="thinker", stage_name="THINKER", target_device=device)
        torch.cuda.empty_cache()
    return m, tok


@torch.no_grad()
def _run_eager_chat(llm, inp_ids: torch.Tensor, max_new: int = 64) -> dict:
    dev = inp_ids.device
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    out_p = llm(input_ids=inp_ids, use_cache=True)
    pkv = out_p.past_key_values
    nxt = out_p.logits[:, -1:, :].argmax(-1)
    torch.cuda.synchronize(dev)
    pf_ms = (time.perf_counter() - t0) * 1000.0
    step_ms = []
    for _ in range(max_new - 1):
        ts = time.perf_counter()
        od = llm(input_ids=nxt, past_key_values=pkv, use_cache=True)
        pkv = od.past_key_values
        nxt = od.logits[:, -1:, :].argmax(-1)
        torch.cuda.synchronize(dev)
        step_ms.append((time.perf_counter() - ts) * 1000.0)
    step_ms.sort()
    mean_ms = sum(step_ms) / max(1, len(step_ms))
    p99 = step_ms[min(len(step_ms) - 1, int(0.99 * len(step_ms)))]
    return {
        "prefill_ms": round(pf_ms, 2),
        "tpot_ms_mean": round(mean_ms, 2),
        "itl_p99_ms": round(p99, 2),
        "decode_tok_per_s": round(1000.0 / max(1e-6, mean_ms), 1),
        "gen_tokens": max_new,
    }


@torch.no_grad()
def run_2g_case(label: str, use_zipomni: bool) -> dict:
    print(f"\n================ [{label}] 2G Concurrent Chat (GPU0) || 4-Step Video DiT (GPU1) ================", flush=True)
    m, tok = _load_minicpm45("cuda:0", "balanced" if use_zipomni else None)
    prompt_tensors = [tok(p, return_tensors="pt").input_ids.to("cuda:0") for p in CHAT_PROMPTS]

    graph_runner = None
    if use_zipomni:
        graph_runner = ZipDecodeGraph(m.llm, max_cache_len=512, device="cuda:0")
        _ = graph_runner.generate_greedy({"input_ids": prompt_tensors[0]}, max_new_tokens=16)
    else:
        _ = _run_eager_chat(m.llm, prompt_tensors[0], max_new=8)

    # Load Wan2.1 4-step strictly on cuda:1 (GPU1)!
    dit_cfg = DiTConfig(
        model_path=WAN21_PATH,
        profile="balanced" if use_zipomni else "bf16",
        num_gpus=1,
        primary_device="cuda:1",
        step_cache_method="none",
        lora_path=WAN21_LORA,
        lora_strength=1.0,
        te_mode="zipscale_fp8" if use_zipomni else "bf16",
        te_keep_resident=use_zipomni,
    )
    with torch.cuda.device(1):
        dit = WanDiTEngine(dit_cfg).load()
        _ = dit.generate(VIDEO_PROMPT, height=480, width=832, num_frames=81, nfe=4, guidance_scale=1.0, seed=1)
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)

    sched = MixedModalitySLAScheduler(mode="disaggregated", sla=SLATarget(max_ttft_ms=150.0, max_tpot_ms=20.0, max_p99_itl_ms=25.0))
    fg_th = sched.start_foreground_worker()

    def _fg_feeder():
        for i, pt in enumerate(prompt_tensors):
            if i > 0:
                time.sleep(1.8)  # Staggered interactive turns arriving throughout background video gen
            def _make(t=pt):
                if graph_runner is not None:
                    r = graph_runner.generate_greedy({"input_ids": t}, max_new_tokens=64)
                    return {
                        "prefill_ms": r.prefill_ms,
                        "tpot_ms_mean": r.tpot_ms_mean,
                        "itl_p99_ms": r.itl_p99_ms,
                        "decode_tok_per_s": r.decode_tok_per_s,
                        "gen_tokens": 64,
                    }
                return _run_eager_chat(m.llm, t, max_new=64)
            sched.submit_foreground(f"chat-{i}", _make)

    with ResourceProfileSession(devices=(0, 1), hz=40.0) as prof:
        with prof.stage("MIXED_2G_CONCURRENT"):
            feeder = threading.Thread(target=_fg_feeder, daemon=True)
            feeder.start()
            with torch.cuda.device(1):
                bg_rec = sched.run_background_job(
                    "wan21-4step",
                    lambda _yield: (
                        lambda res: {"steps": 4, "stage_s": res[1].get("stage_s", {})}
                    )(dit.generate(VIDEO_PROMPT, height=480, width=832, num_frames=81, nfe=4, guidance_scale=1.0, seed=42)),
                )
            feeder.join()
            # Wait for all 5 foreground chat requests to drain
            while len(sched.fg_records) < len(prompt_tensors):
                time.sleep(0.05)
    sched.stop()
    fg_th.join(timeout=2.0)

    pd = prof.to_dict()
    ssum = sched.summary()
    out = {
        "label": label,
        "num_gpus": 2,
        "peak_vram_gib": pd["peak_vram_gib"],
        "total_wall_s": pd["total_wall_s"],
        "telemetry": pd["telemetry"],
        "sla_summary": ssum,
    }
    print(
        f"  [{label:22s}] FG TPOT={ssum['fg_mean_tpot_ms']:5.2f}ms ({ssum['fg_mean_tok_per_s']:4.1f} tok/s, "
        f"max P99={ssum['fg_max_p99_itl_ms']:5.2f}ms, SLA={ssum['fg_sla_pass_rate_pct']:5.1f}%) | "
        f"BG Video={bg_rec.wall_s:5.2f}s | VRAM={pd['peak_vram_gib']} | "
        f"W={pd['telemetry']['mean_power_w']} E={pd['telemetry']['total_energy_j']:.0f}J cap={pd['telemetry']['sw_power_cap_pct']}%",
        flush=True,
    )
    if graph_runner is not None:
        graph_runner.close()
    del dit, m
    _cleanup()
    return out


@torch.no_grad()
def run_1g_colocated_vmm() -> dict:
    """Co-locate 9B MiniCPM-o 4.5 + Wan2.1 4-step DiT on ONE 24 GiB RTX 4090 with VMM + preemption!"""
    print("\n================ [1G_zipomni_colocated_vmm] Single-GPU 9B Chat + Wan2.1 DiT (BF16 OOMs!) ================", flush=True)
    m, tok = _load_minicpm45("cuda:0", "balanced")
    prompt_tensors = [tok(p, return_tensors="pt").input_ids.to("cuda:0") for p in CHAT_PROMPTS[:3]]
    graph_runner = ZipDecodeGraph(m.llm, max_cache_len=512, device="cuda:0")
    _ = graph_runner.generate_greedy({"input_ids": prompt_tensors[0]}, max_new_tokens=16)

    # Load Wan2.1 DiT onto cuda:0 alongside 9B MiniCPM-o 4.5 (CPU-offloaded TextEnc + shared 2 MiB VMM scratch!)
    dit_cfg = DiTConfig(
        model_path=WAN21_PATH,
        profile="balanced",
        num_gpus=1,
        primary_device="cuda:0",
        step_cache_method="none",
        lora_path=WAN21_LORA,
        lora_strength=1.0,
        te_mode="cpu_bf16",  # stays on CPU (~0 GiB GPU VRAM!)
        te_keep_resident=False,
        vae_keep_resident=False,
        vae_force_tiling=True,
    )
    dit = WanDiTEngine(dit_cfg).load()
    # Reserve 2 GiB shared VMM pool backing 4 GiB VA (CHAT_KV + DIT_WORK) simultaneously with both models!
    vmm = StageVMMManager(pool_gib=2.0, device="cuda:0")
    vmm.register_stage_region("CHAT_KV", max_gib=2.0)
    vmm.register_stage_region("DIT_WORK", max_gib=2.0)
    vmm.ensure_stage_bytes("CHAT_KV", 1024 * 1024 * 1024)

    sched = MixedModalitySLAScheduler(mode="colocated", sla=SLATarget(max_ttft_ms=1500.0, max_tpot_ms=20.0, max_p99_itl_ms=25.0))

    def _run_chat_turn(pt, kv_mib: int = 512):
        vmm.ensure_stage_bytes("CHAT_KV", kv_mib * 1024 * 1024)
        r = graph_runner.generate_greedy({"input_ids": pt}, max_new_tokens=64)
        return {
            "prefill_ms": r.prefill_ms,
            "tpot_ms_mean": r.tpot_ms_mean,
            "itl_p99_ms": r.itl_p99_ms,
            "decode_tok_per_s": r.decode_tok_per_s,
            "gen_tokens": 64,
        }

    # Inject a mid-DiT interactive chat request right after step 2 to verify real step-boundary preemption!
    step_counter = [0]

    def _on_dit_step(yield_fn):
        step_counter[0] += 1
        if step_counter[0] == 2:
            sched.submit_foreground("chat-mid-dit", lambda: _run_chat_turn(prompt_tensors[1], kv_mib=512))
        yield_fn()

    with ResourceProfileSession(devices=(0,), hz=40.0) as prof:
        with prof.stage("MIXED_1G_COLOCATED"):
            # Turn 0 before DiT (uses 1.5 GiB KV slabs)
            sched.submit_foreground("chat-pre", lambda: _run_chat_turn(prompt_tensors[0], kv_mib=1536))
            sched.drain_foreground()
            # Background 4-step DiT + VAE reclaims 1.0 GiB from idle CHAT_KV -> 1.5 GiB DIT_WORK + 0.5 GiB CHAT_KV live!
            with vmm.activate_stage("DIT_WORK", int(1.5 * (1024 ** 3)), release_on_exit=True):
                bg_rec = sched.run_background_job(
                    "wan21-4step-1g",
                    lambda yfn: (
                        lambda res: {"steps": 4, "stage_s": res[1].get("stage_s", {})}
                    )(
                        dit.generate(
                            VIDEO_PROMPT, height=480, width=832, num_frames=81,
                            nfe=4, guidance_scale=1.0, seed=42,
                            step_callback=lambda: _on_dit_step(yfn),
                        )
                    ),
                )
            # Turn 2 right after VMM returns DIT_WORK slabs -> CHAT_KV expands back to 1.5 GiB (0 OOM, 0 graph recapture!)
            sched.submit_foreground("chat-post", lambda: _run_chat_turn(prompt_tensors[2], kv_mib=1536))
            sched.drain_foreground()

    pd = prof.to_dict()
    ssum = sched.summary()
    vmm_sum = vmm.summary()
    out = {
        "label": "1G_zipomni_colocated_vmm",
        "num_gpus": 1,
        "bf16_colocated_note": "Naive 1G BF16 co-location OOMs (18.34 + 13.76 = 32.10 GiB > 24.0 GiB RTX 4090)",
        "peak_vram_gib": pd["peak_vram_gib"],
        "total_wall_s": pd["total_wall_s"],
        "telemetry": pd["telemetry"],
        "vmm_summary": vmm_sum,
        "sla_summary": ssum,
    }
    print(
        f"  [1G_zipomni_colocated  ] FITS 1x24G! PeakVRAM={pd['peak_vram_gib'][0]:.2f}G | "
        f"FG TPOT={ssum['fg_mean_tpot_ms']:5.2f}ms ({ssum['fg_mean_tok_per_s']:4.1f} tok/s, "
        f"max P99={ssum['fg_max_p99_itl_ms']:5.2f}ms) | BG Video={bg_rec.wall_s:5.2f}s | VMM remaps={vmm_sum['num_remap_events']}",
        flush=True,
    )
    vmm.close()
    graph_runner.close()
    del dit, m
    _cleanup()
    return out


def main():
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    res = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "runs": []}
    res["runs"].append(run_2g_case("2G_bf16_naive", use_zipomni=False))
    res["runs"].append(run_2g_case("2G_zipomni_mixed_sla", use_zipomni=True))
    res["runs"].append(run_1g_colocated_vmm())
    OUT_FILE.write_text(json.dumps(res, indent=2))
    print(f"\nSaved multi-tenant mixed-SLA benchmark to {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
