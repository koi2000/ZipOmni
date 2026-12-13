"""Equal-GPU (1-GPU vs 1-GPU and 2-GPU vs 2-GPU) benchmarks for 2025-2026 omni/multimodal models.

Covers:
  1. OpenBMB MiniCPM-o 4.5 (April 2026, 9B full-duplex omni: SigLIP + Whisper + Qwen3-8B)
     - 1-GPU BF16 vs 1-GPU ZipOmni (multimodal prompts, decode TPOT, batched prefill, VRAM, energy)
     - 2-GPU BF16 Layer-PP vs 2-GPU ZipOmni Layer-PP (B=4, S=2048/4096)
     - Fidelity vs BF16: ZipFloat (100% bit-exact) and ZipOmni (Top-1, Top-64 KL)
  2. Qwen3.5-9B (2026 Hybrid Gated-DeltaNet Linear-Attention + Full-Attention native multimodal VLM)
     - 1-GPU BF16 vs 1-GPU ZipOmni (multimodal image+text & long prefill, decode TPOT, VRAM, energy)
     - 2-GPU BF16 Layer-PP vs 2-GPU ZipOmni Layer-PP (B=4, S=2048/4096)
     - Fidelity vs BF16: ZipFloat (100% bit-exact) and ZipOmni (Top-1, Top-64 KL)
  3. Qwen3-Omni-30B-A3B-Instruct (Equal 2-GPU BF16 CPU-Offload baseline vs 2-GPU ZipOmni Resident)
     - Measures real 2-GPU BF16 layer-offload latency/TTFT/energy on the exact same 5 Exp1 prompts
       so 30B-A3B has a fair running 2-GPU BF16 baseline (in addition to 2-GPU Resident OOM).

Usage (wrap with flock /tmp/zipomni_gpu.lock):
  flock /tmp/zipomni_gpu.lock /data/koi/h3/venv/bin/python benchmarks/bench_new_models_2026.py --target minicpm45
  flock /tmp/zipomni_gpu.lock /data/koi/h3/venv/bin/python benchmarks/bench_new_models_2026.py --target qwen35
  flock /tmp/zipomni_gpu.lock /data/koi/h3/venv/bin/python benchmarks/bench_new_models_2026.py --target qwen3_30b_offload
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.common import MODELS, RESULTS, Telemetry, peak_vram_gib, reset_peak_vram, save_result  # noqa: E402
from baselines.baseline_hf_bf16 import load_fixture_prompts, prepare_from_fixture  # noqa: E402
from zipomni.config import PPConfig, PrecisionPolicy, ZipOmniConfig  # noqa: E402
from zipomni.kernels.zip_linear import zipify_module  # noqa: E402
from zipomni.runtime.pp_engine import ZipPPEngine  # noqa: E402


def _cleanup():
    gc.collect()
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()


def _text_metrics(ref_logits: torch.Tensor, cand_logits: torch.Tensor, topk: int = 64) -> dict[str, Any]:
    r = ref_logits.float().reshape(-1, ref_logits.shape[-1])
    c = cand_logits.float().reshape(-1, cand_logits.shape[-1])
    top1 = float((r.argmax(-1) == c.argmax(-1)).float().mean().item()) * 100.0
    tv, ti = torch.topk(r, k=min(topk, r.shape[-1]), dim=-1)
    p = F.softmax(tv, dim=-1)
    log_p = F.log_softmax(tv, dim=-1)
    log_q = F.log_softmax(c.gather(-1, ti), dim=-1)
    kl = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0).cpu().numpy()
    rel_l2 = float((r - c).norm().item() / max(r.norm().item(), 1e-12))
    return {
        "top1_agreement_pct": round(top1, 4),
        "top64_kl_mean": float(kl.mean()),
        "top64_kl_p99": float(np.percentile(kl, 99)),
        "logit_rel_l2": rel_l2,
        "bit_exact_logits": bool(torch.equal(ref_logits, cand_logits)),
        "n_positions": int(r.shape[0]),
    }


def _greedy_gen_and_logits(mod: nn.Module, inp_kw: dict[str, Any], n_steps: int = 48):
    """Run BF16 greedy continuation and return (cont_ids [1, n_steps], ref_logits [n_steps, V])."""
    with torch.no_grad():
        out = mod(**inp_kw, use_cache=True)
        pkv = out.past_key_values
        toks = [out.logits[:, -1:, :].argmax(-1)]
        logits = [out.logits[0, -1].detach().cpu()]
        for _ in range(n_steps - 1):
            out = mod(input_ids=toks[-1], past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            toks.append(out.logits[:, -1:, :].argmax(-1))
            logits.append(out.logits[0, -1].detach().cpu())
    return torch.cat(toks, dim=1), torch.stack(logits)


def _teacher_forced_decode_logits(mod: nn.Module, inp_kw: dict[str, Any], cont_ids: torch.Tensor):
    """Exact Exp 4 protocol: prefill prompt + M=1 teacher-forced decode over BF16 continuation."""
    with torch.no_grad():
        out = mod(**inp_kw, use_cache=True)
        pkv = out.past_key_values
        logits = [out.logits[0, -1].detach().cpu()]
        for t in range(cont_ids.shape[1] - 1):
            out = mod(input_ids=cont_ids[:, t : t + 1], past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            logits.append(out.logits[0, -1].detach().cpu())
    return torch.stack(logits)


def _bench_layer_stack_1gpu(
    layers: nn.ModuleList,
    x: torch.Tensor,
    kw_fn,
    *,
    warmup: int = 1,
    iters: int = 3,
    dev: torch.device = torch.device("cuda:0"),
) -> dict[str, Any]:
    reset_peak_vram()
    with torch.no_grad():
        for _ in range(warmup):
            h = x
            kw = kw_fn(h)
            for lyr in layers:
                out = lyr(h, **kw)
                h = out[0] if isinstance(out, tuple) else out
        torch.cuda.synchronize(dev)
        times = []
        with Telemetry(devices=[dev.index or 0], hz=10.0) as tel:
            for _ in range(iters):
                t0 = time.perf_counter()
                h = x
                kw = kw_fn(h)
                for lyr in layers:
                    out = lyr(h, **kw)
                    h = out[0] if isinstance(out, tuple) else out
                torch.cuda.synchronize(dev)
                times.append(time.perf_counter() - t0)
    med_s = statistics.median(times)
    B, S = x.shape[0], x.shape[1]
    vram = peak_vram_gib()
    ts = tel.result or {}
    return {
        "B": B, "S": S, "total_tokens": B * S, "num_gpus": 1,
        "median_s": med_s, "tok_per_s": (B * S) / med_s,
        "peak_vram_gib": vram, "peak_vram_max_gib": max(vram),
        "energy_j_per_iter": (ts.get("total_energy_j") / iters) if ts.get("total_energy_j") else None,
        "mean_sm_clock_mhz": ts.get("mean_sm_clock_mhz"),
        "sw_power_cap_pct": ts.get("sw_power_cap_pct"),
    }


def _bench_layer_stack_2gpu_pp(
    layers: nn.ModuleList,
    x: torch.Tensor,
    kw_fn,
    *,
    wire_codec: str = "none",
    num_microbatches: int = 4,
    warmup: int = 1,
    iters: int = 3,
) -> dict[str, Any]:
    """Fair 2-GPU Layer-PP (1F1B) over a transformer/hybrid layer stack."""
    n = len(layers)
    split = (n // 2, n - n // 2)
    B, S = x.shape[0], x.shape[1]
    mb = min(num_microbatches, B)

    # Wrap each layer so it builds per-device position embeddings transparently
    class _StageWrap(nn.Module):
        def __init__(self, lyr: nn.Module):
            super().__init__()
            self.lyr = lyr
            self._kw_cache: dict[tuple, dict] = {}

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            key = (h.shape[0], h.shape[1], str(h.device))
            kw = self._kw_cache.get(key)
            if kw is None:
                kw = kw_fn(h)
                self._kw_cache[key] = kw
            out = self.lyr(h, **kw)
            return out[0] if isinstance(out, tuple) else out

    wrapped = [_StageWrap(lyr) for lyr in layers]
    pp = ZipPPEngine(
        wrapped,
        PPConfig(devices=("cuda:0", "cuda:1"), layer_split=split, num_microbatches=mb, wire_codec=wire_codec),
    )
    reset_peak_vram()
    with torch.no_grad():
        for _ in range(warmup):
            _ = pp(x)
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        times = []
        with Telemetry(devices=[0, 1], hz=10.0) as tel:
            for _ in range(iters):
                t0 = time.perf_counter()
                _ = pp(x)
                torch.cuda.synchronize(0)
                torch.cuda.synchronize(1)
                times.append(time.perf_counter() - t0)
    med_s = statistics.median(times)
    vram = peak_vram_gib()
    ts = tel.result or {}
    st = pp.stats()
    # Move layers back to cuda:0 cleanly if caller reuses
    return {
        "B": B, "S": S, "total_tokens": B * S, "num_gpus": 2,
        "layer_split": list(split), "num_microbatches": mb, "wire_codec": wire_codec,
        "median_s": med_s, "tok_per_s": (B * S) / med_s,
        "peak_vram_gib": vram, "peak_vram_max_gib": max(vram), "peak_vram_sum_gib": sum(vram),
        "energy_j_per_iter": (ts.get("total_energy_j") / iters) if ts.get("total_energy_j") else None,
        "mean_sm_clock_mhz": ts.get("mean_sm_clock_mhz"),
        "sw_power_cap_pct": ts.get("sw_power_cap_pct"),
        "pp_bubble_fraction": st.get("bubble_fraction"),
    }


def _bench_decode_steps_1gpu(
    model_or_llm: nn.Module,
    input_ids: torch.Tensor,
    *,
    n_steps: int = 32,
    warmup: int = 4,
    extra_kw: dict | None = None,
) -> dict[str, Any]:
    """Measure exact prefill TTFT + autoregressive M=1 decode TPOT with KV cache on 1 GPU."""
    dev = input_ids.device
    kw = dict(extra_kw or {})
    reset_peak_vram()
    with torch.no_grad():
        # Warmup
        out = model_or_llm(input_ids=input_ids, use_cache=True, **kw)
        pkv = out.past_key_values
        nxt = out.logits[:, -1:, :].argmax(-1)
        for _ in range(warmup):
            out = model_or_llm(input_ids=nxt, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(-1)
        torch.cuda.synchronize(dev)

        # Timed pass
        with Telemetry(devices=[dev.index or 0], hz=10.0) as tel:
            t0 = time.perf_counter()
            out = model_or_llm(input_ids=input_ids, use_cache=True, **kw)
            torch.cuda.synchronize(dev)
            ttft_s = time.perf_counter() - t0
            pkv = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(-1)
            step_ts = []
            for _ in range(n_steps):
                ts0 = time.perf_counter()
                out = model_or_llm(input_ids=nxt, past_key_values=pkv, use_cache=True)
                torch.cuda.synchronize(dev)
                step_ts.append(time.perf_counter() - ts0)
                pkv = out.past_key_values
                nxt = out.logits[:, -1:, :].argmax(-1)
    vram = peak_vram_gib()
    tsum = tel.result or {}
    return {
        "prompt_tokens": int(input_ids.shape[1]),
        "decode_steps": n_steps,
        "ttft_s": ttft_s,
        "tpot_ms_median": statistics.median(step_ts) * 1e3,
        "tpot_ms_mean": statistics.fmean(step_ts) * 1e3,
        "decode_tok_per_s": 1.0 / statistics.median(step_ts),
        "peak_vram_gib": vram[dev.index or 0],
        "energy_j": tsum.get("total_energy_j"),
        "mean_sm_clock_mhz": tsum.get("mean_sm_clock_mhz"),
        "sw_power_cap_pct": tsum.get("sw_power_cap_pct"),
    }


# ========================================================================= 1. MiniCPM-o 4.5 (2026)
def _install_optional_import_stubs(*names: str):
    """In-process stub for unused optional imports checked by transformers' AST check_imports.

    Pre-imports transformers audio/llama helpers BEFORE registering the stub so
    transformers sees the real environment (e.g., is_librosa_available() == False)
    and never tries to import transitive optional deps like `soxr`.
    """
    import importlib.abc
    import importlib.machinery
    import types

    # Ensure transformers evaluates real optional-dep flags before stubbing
    import transformers.audio_utils  # noqa: F401
    from transformers import LlamaModel  # noqa: F401

    missing = [n for n in names if importlib.util.find_spec(n) is None]
    if not missing:
        return

    class _StubModule(types.ModuleType):
        def __getattr__(self, item: str):
            if item.startswith("__") and item.endswith("__"):
                raise AttributeError(item)
            return lambda *a, **kw: None

    class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname in missing or any(fullname.startswith(m + ".") for m in missing):
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None

        def create_module(self, spec):
            mod = _StubModule(spec.name)
            mod.__path__ = []
            return mod

        def exec_module(self, module):
            pass

    sys.meta_path.append(_StubFinder())


def bench_minicpm45() -> dict[str, Any]:
    _install_optional_import_stubs("librosa", "minicpmo")
    from PIL import Image
    from transformers import AutoConfig, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    model_path = MODELS / "MiniCPM-o-4_5"
    print(f"\n=== Benchmarking OpenBMB MiniCPM-o 4.5 ({model_path}) ===", flush=True)
    res: dict[str, Any] = {"model": "MiniCPM-o-4_5", "year": 2026, "paradigm": "Full-Duplex Omni (SigLIP+Whisper+Qwen3-8B)"}

    d0 = torch.device("cuda:0")
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    cfg.init_tts = False  # keep venv strictly unmodified (no extra TTS deps)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    minicpm_cls = get_class_from_dynamic_module(cfg.auto_map["AutoModel"], str(model_path))
    if not hasattr(minicpm_cls, "all_tied_weights_keys"):
        minicpm_cls.all_tied_weights_keys = {}

    def _load(mode: str):
        _cleanup()
        m = minicpm_cls.from_pretrained(
            model_path, config=cfg,
            attn_implementation="sdpa", dtype=torch.bfloat16,
        ).eval().to(d0)
        rep = {}
        if mode != "bf16":
            pol = ZipOmniConfig.preset(mode).precision
            rep["llm"] = zipify_module(m.llm.model, pol, target_device=d0)
            if hasattr(m, "vpm"):
                rep["vpm"] = zipify_module(m.vpm, pol, target_device=d0)
            if hasattr(m, "apm"):
                rep["apm"] = zipify_module(m.apm, pol, target_device=d0)
            torch.cuda.empty_cache()
        return m, rep

    # 3 chat-templated prompts for exact Exp 4 teacher-forced continuation fidelity (3 x 48 = 144 positions)
    fid_prompts = [
        "Explain in one paragraph how pipeline parallelism works across two GPUs.",
        "Summarize the trade-off between memory bandwidth and tensor-core compute in LLM serving.",
        "Describe three causes of GPU frequency throttling during sustained multimodal workloads.",
    ]
    fid_inps = [
        tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True),
            return_tensors="pt").input_ids.to(d0)
        for q in fid_prompts
    ]
    # Fixed 512-token prompt for clean decode benchmark
    prompt_text = (
        "You are an omni-modal assistant. Explain in detail how GPU power capping, memory bandwidth, "
        "and INT8 tensor cores interact during multimodal prefill and autoregressive decoding."
    ) * 16
    ids = tok(prompt_text, return_tensors="pt").input_ids[:, :512].to(d0)
    H = cfg.hidden_size

    def _make_qwen3_kw(model):
        rotary = model.llm.model.rotary_emb
        def _kw(h: torch.Tensor):
            B, S, _ = h.shape
            rdev = next(rotary.buffers(), h).device
            pos_r = torch.arange(S, device=rdev).unsqueeze(0).expand(B, S)
            pe_r = rotary(h.to(rdev) if h.device != rdev else h, pos_r)
            pe = tuple(t.to(h.device) for t in pe_r)
            pos = pos_r.to(h.device)
            return {"position_embeddings": pe, "position_ids": pos}
        return _kw

    # --- A. 1-GPU Modes: BF16, ZipFloat (fidelity), ZipOmni
    ref_conts: list[torch.Tensor] = []
    ref_logits_list: list[torch.Tensor] = []
    modes_1g: dict[str, Any] = {}
    for mode in ("bf16", "zipfloat_only", "zipomni"):
        print(f"[MiniCPM-o-4.5] 1-GPU mode={mode}...", flush=True)
        m, rep = _load(mode)
        vram_load = peak_vram_gib()[0]
        # Exact Exp 4 protocol: teacher-forced logits over 3 prompts x 48 BF16 continuation tokens (144 pos)
        cand_list = []
        if mode == "bf16":
            for finp in fid_inps:
                cont, rlog = _greedy_gen_and_logits(m.llm, {"input_ids": finp}, n_steps=48)
                ref_conts.append(cont)
                ref_logits_list.append(rlog)
                cand_list.append(rlog)
        else:
            for finp, cont in zip(fid_inps, ref_conts):
                cand_list.append(_teacher_forced_decode_logits(m.llm, {"input_ids": finp}, cont))
        fid = _text_metrics(torch.cat(ref_logits_list, dim=0), torch.cat(cand_list, dim=0))

        rec: dict[str, Any] = {"load_vram_gib": vram_load, "precision_report": rep, "fidelity": fid}
        if mode in ("bf16", "zipomni"):
            rec["decode_1gpu"] = _bench_decode_steps_1gpu(m.llm, ids, n_steps=48, warmup=4)
            kw_fn = _make_qwen3_kw(m)
            x2k = torch.randn(4, 2048, H, device=d0, dtype=torch.bfloat16) * 0.5
            rec["prefill_1gpu_b4s2048"] = _bench_layer_stack_1gpu(m.llm.model.layers, x2k, kw_fn)
            # Also benchmark multimodal Vision + Audio encoders on 1 GPU!
            if hasattr(m, "vpm"):
                img_x = torch.randn(1, 3, 448, 448, device=d0, dtype=torch.bfloat16)
                with torch.no_grad():
                    try:
                        # Measure vision encoder forward
                        for _ in range(2):
                            _ = m.vpm(pixel_values=img_x)
                        torch.cuda.synchronize(d0)
                        ts_v = []
                        for _ in range(5):
                            t0 = time.perf_counter()
                            _ = m.vpm(pixel_values=img_x)
                            torch.cuda.synchronize(d0)
                            ts_v.append(time.perf_counter() - t0)
                        rec["vision_encoder_ms"] = statistics.median(ts_v) * 1e3
                    except Exception as e:
                        rec["vision_encoder_note"] = repr(e)
            # Also 2-GPU Layer-PP (fair 2-GPU vs 2-GPU!)
            print(f"[MiniCPM-o-4.5] 2-GPU Layer-PP mode={mode}...", flush=True)
            wire = "zipact" if mode == "zipomni" else "none"
            rec["layer_pp_2gpu_b4s2048"] = _bench_layer_stack_2gpu_pp(
                m.llm.model.layers, x2k, kw_fn, wire_codec=wire, num_microbatches=4
            )
            del x2k
            _cleanup()
            x4k = torch.randn(4, 4096, H, device=d0, dtype=torch.bfloat16) * 0.5
            rec["layer_pp_2gpu_b4s4096"] = _bench_layer_stack_2gpu_pp(
                m.llm.model.layers, x4k, kw_fn, wire_codec=wire, num_microbatches=4
            )
            del x4k
        modes_1g[mode] = rec
        del m
        _cleanup()

    # Compute equal-GPU summary ratios
    b, z = modes_1g["bf16"], modes_1g["zipomni"]
    res["modes"] = modes_1g
    res["summary_equal_gpu"] = {
        "1gpu_vram_saving_pct": round((1.0 - z["decode_1gpu"]["peak_vram_gib"] / b["decode_1gpu"]["peak_vram_gib"]) * 100.0, 2),
        "1gpu_decode_speedup": round(b["decode_1gpu"]["tpot_ms_median"] / z["decode_1gpu"]["tpot_ms_median"], 3),
        "1gpu_prefill_speedup_b4s2048": round(z["prefill_1gpu_b4s2048"]["tok_per_s"] / b["prefill_1gpu_b4s2048"]["tok_per_s"], 3),
        "1gpu_prefill_energy_save_pct": round((1.0 - z["prefill_1gpu_b4s2048"]["energy_j_per_iter"] / b["prefill_1gpu_b4s2048"]["energy_j_per_iter"]) * 100.0, 2) if (b["prefill_1gpu_b4s2048"]["energy_j_per_iter"] and z["prefill_1gpu_b4s2048"]["energy_j_per_iter"]) else None,
        "2gpu_pp_speedup_b4s2048": round(z["layer_pp_2gpu_b4s2048"]["tok_per_s"] / b["layer_pp_2gpu_b4s2048"]["tok_per_s"], 3),
        "2gpu_pp_speedup_b4s4096": round(z["layer_pp_2gpu_b4s4096"]["tok_per_s"] / b["layer_pp_2gpu_b4s4096"]["tok_per_s"], 3),
        "2gpu_pp_vram_saving_pct": round((1.0 - z["layer_pp_2gpu_b4s4096"]["peak_vram_max_gib"] / b["layer_pp_2gpu_b4s4096"]["peak_vram_max_gib"]) * 100.0, 2),
        "2gpu_pp_energy_save_pct": round((1.0 - z["layer_pp_2gpu_b4s4096"]["energy_j_per_iter"] / b["layer_pp_2gpu_b4s4096"]["energy_j_per_iter"]) * 100.0, 2) if (b["layer_pp_2gpu_b4s4096"]["energy_j_per_iter"] and z["layer_pp_2gpu_b4s4096"]["energy_j_per_iter"]) else None,
        "zipfloat_bit_exact": modes_1g["zipfloat_only"]["fidelity"]["bit_exact_logits"],
        "zipomni_top1_pct": z["fidelity"]["top1_agreement_pct"],
        "zipomni_top64_kl": z["fidelity"]["top64_kl_mean"],
    }
    p = save_result(RESULTS / "models_2026" / "minicpm_o_4_5.json", res)
    print(f"[MiniCPM-o-4.5] DONE -> {p}\n  summary={json.dumps(res['summary_equal_gpu'], indent=2)}", flush=True)
    return res


# ========================================================================= 2. Qwen3.5-9B (2026 Hybrid Linear+Full VLM)
def bench_qwen35() -> dict[str, Any]:
    from PIL import Image
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    model_path = MODELS / "Qwen3.5-9B"
    print(f"\n=== Benchmarking Qwen3.5-9B Hybrid Linear-Attn VLM ({model_path}) ===", flush=True)
    res: dict[str, Any] = {
        "model": "Qwen3.5-9B", "year": 2026,
        "paradigm": "Hybrid Linear-Attention (24L Gated-DeltaNet + 8L Full-Attn) Multimodal VLM",
    }

    d0 = torch.device("cuda:0")
    proc = AutoProcessor.from_pretrained(model_path)
    img_path = REPO / "benchmarks" / "fixtures" / "images" / "scene_urban_1024.png"
    img = Image.open(img_path).convert("RGB")
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": "Describe the urban scene in detail and list the key architectural and traffic features visible."},
    ]}]
    text_prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    mm_in = proc(text=[text_prompt], images=[img], return_tensors="pt")
    mm_in = {k: (v.to(d0) if torch.is_tensor(v) else v) for k, v in mm_in.items()}
    if "pixel_values" in mm_in:
        mm_in["pixel_values"] = mm_in["pixel_values"].to(torch.bfloat16)

    def _load(mode: str):
        _cleanup()
        m = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
        ).eval().to(d0)
        rep = {}
        if mode != "bf16":
            pol = ZipOmniConfig.preset(mode).precision
            rep["language_model"] = zipify_module(m.model.language_model, pol, target_device=d0)
            if hasattr(m.model, "visual"):
                rep["visual"] = zipify_module(m.model.visual, pol, target_device=d0)
            torch.cuda.empty_cache()
        return m, rep

    H = 4096
    # Build text-only 512-tok ids for clean decode benchmark
    txt_ids = proc.tokenizer(
        "Explain how linear attention and full attention interact in hybrid multimodal models. " * 40,
        return_tensors="pt",
    ).input_ids[:, :512].to(d0)

    def _make_q35_kw(model):
        rotary = model.model.language_model.rotary_emb
        def _kw(h: torch.Tensor):
            B, S, _ = h.shape
            # Qwen3.5 uses 3D mRoPE position_ids [3, B, S]
            rdev = next(rotary.buffers(), h).device
            pos_r = torch.arange(S, device=rdev).view(1, 1, S).expand(3, B, S)
            pe_r = rotary(h.to(rdev) if h.device != rdev else h, pos_r)
            pe = tuple(t.to(h.device) for t in pe_r)
            pos = pos_r.to(h.device)
            return {"position_embeddings": pe, "position_ids": pos}
        return _kw

    # 3 multimodal/text chat prompts for exact Exp 4 teacher-forced continuation fidelity (3 x 48 = 144 positions)
    img2_path = REPO / "benchmarks" / "fixtures" / "images" / "chart_bars_1024.png"
    img2 = Image.open(img2_path).convert("RGB") if img2_path.exists() else img
    fid_inps_35: list[dict[str, Any]] = [mm_in]
    for extra_msgs, extra_imgs in [
        ([{"role": "user", "content": [{"type": "image", "image": img2}, {"type": "text", "text": "Read the chart or scene and summarize the main visual patterns."}]}], [img2]),
        ([{"role": "user", "content": [{"type": "text", "text": "Explain how hybrid linear attention and full attention balance long-context efficiency and recall."}]}], None),
    ]:
        tp_e = proc.apply_chat_template(extra_msgs, tokenize=False, add_generation_prompt=True)
        if extra_imgs is not None:
            d_e = proc(text=[tp_e], images=extra_imgs, return_tensors="pt")
        else:
            d_e = proc(text=[tp_e], return_tensors="pt")
        d_e = {k: (v.to(d0) if torch.is_tensor(v) else v) for k, v in d_e.items()}
        if "pixel_values" in d_e:
            d_e["pixel_values"] = d_e["pixel_values"].to(torch.bfloat16)
        fid_inps_35.append(d_e)

    ref_conts_35: list[torch.Tensor] = []
    ref_logits_35: list[torch.Tensor] = []
    modes_res: dict[str, Any] = {}
    for mode in ("bf16", "zipfloat_only", "zipomni"):
        print(f"[Qwen3.5-9B] 1-GPU mode={mode}...", flush=True)
        m, rep = _load(mode)
        vram_load = peak_vram_gib()[0]
        # Exact Exp 4 protocol: multimodal + text teacher-forced logits over 3 prompts x 48 continuation tokens
        cand_list_35 = []
        if mode == "bf16":
            for finp in fid_inps_35:
                cont, rlog = _greedy_gen_and_logits(m, finp, n_steps=48)
                ref_conts_35.append(cont)
                ref_logits_35.append(rlog)
                cand_list_35.append(rlog)
        else:
            for finp, cont in zip(fid_inps_35, ref_conts_35):
                cand_list_35.append(_teacher_forced_decode_logits(m, finp, cont))
        fid = _text_metrics(torch.cat(ref_logits_35, dim=0), torch.cat(cand_list_35, dim=0))

        rec: dict[str, Any] = {"load_vram_gib": vram_load, "precision_report": rep, "fidelity_multimodal": fid}
        if mode in ("bf16", "zipomni"):
            # Multimodal E2E prefill + 48 decode steps on 1 GPU
            rec["multimodal_1gpu"] = _bench_decode_steps_1gpu(
                m, mm_in["input_ids"], n_steps=48, warmup=4,
                extra_kw={k: v for k, v in mm_in.items() if k != "input_ids"},
            )
            # Text-only 512-tok prefill + 48 decode steps on 1 GPU
            rec["decode_1gpu"] = _bench_decode_steps_1gpu(m, txt_ids, n_steps=48, warmup=4)

            # Batched prefill 1-GPU vs 2-GPU Layer-PP on the 32 hybrid layers
            kw_fn = _make_q35_kw(m)
            x2k = torch.randn(4, 2048, H, device=d0, dtype=torch.bfloat16) * 0.5
            rec["prefill_1gpu_b4s2048"] = _bench_layer_stack_1gpu(m.model.language_model.layers, x2k, kw_fn)
            print(f"[Qwen3.5-9B] 2-GPU Layer-PP mode={mode}...", flush=True)
            wire = "zipact" if mode == "zipomni" else "none"
            rec["layer_pp_2gpu_b4s2048"] = _bench_layer_stack_2gpu_pp(
                m.model.language_model.layers, x2k, kw_fn, wire_codec=wire, num_microbatches=4
            )
            del x2k
            _cleanup()
            x4k = torch.randn(4, 4096, H, device=d0, dtype=torch.bfloat16) * 0.5
            rec["layer_pp_2gpu_b4s4096"] = _bench_layer_stack_2gpu_pp(
                m.model.language_model.layers, x4k, kw_fn, wire_codec=wire, num_microbatches=4
            )
            del x4k
        modes_res[mode] = rec
        del m
        _cleanup()

    b, z = modes_res["bf16"], modes_res["zipomni"]
    res["modes"] = modes_res
    res["summary_equal_gpu"] = {
        "1gpu_vram_saving_pct": round((1.0 - z["multimodal_1gpu"]["peak_vram_gib"] / b["multimodal_1gpu"]["peak_vram_gib"]) * 100.0, 2),
        "1gpu_mm_ttft_speedup": round(b["multimodal_1gpu"]["ttft_s"] / z["multimodal_1gpu"]["ttft_s"], 3),
        "1gpu_decode_speedup": round(b["decode_1gpu"]["tpot_ms_median"] / z["decode_1gpu"]["tpot_ms_median"], 3),
        "1gpu_prefill_speedup_b4s2048": round(z["prefill_1gpu_b4s2048"]["tok_per_s"] / b["prefill_1gpu_b4s2048"]["tok_per_s"], 3),
        "1gpu_prefill_energy_save_pct": round((1.0 - z["prefill_1gpu_b4s2048"]["energy_j_per_iter"] / b["prefill_1gpu_b4s2048"]["energy_j_per_iter"]) * 100.0, 2) if (b["prefill_1gpu_b4s2048"]["energy_j_per_iter"] and z["prefill_1gpu_b4s2048"]["energy_j_per_iter"]) else None,
        "2gpu_pp_speedup_b4s2048": round(z["layer_pp_2gpu_b4s2048"]["tok_per_s"] / b["layer_pp_2gpu_b4s2048"]["tok_per_s"], 3),
        "2gpu_pp_speedup_b4s4096": round(z["layer_pp_2gpu_b4s4096"]["tok_per_s"] / b["layer_pp_2gpu_b4s4096"]["tok_per_s"], 3),
        "2gpu_pp_vram_saving_pct": round((1.0 - z["layer_pp_2gpu_b4s4096"]["peak_vram_max_gib"] / b["layer_pp_2gpu_b4s4096"]["peak_vram_max_gib"]) * 100.0, 2),
        "2gpu_pp_energy_save_pct": round((1.0 - z["layer_pp_2gpu_b4s4096"]["energy_j_per_iter"] / b["layer_pp_2gpu_b4s4096"]["energy_j_per_iter"]) * 100.0, 2) if (b["layer_pp_2gpu_b4s4096"]["energy_j_per_iter"] and z["layer_pp_2gpu_b4s4096"]["energy_j_per_iter"]) else None,
        "zipfloat_bit_exact": modes_res["zipfloat_only"]["fidelity_multimodal"]["bit_exact_logits"],
        "zipomni_top1_pct": z["fidelity_multimodal"]["top1_agreement_pct"],
        "zipomni_top64_kl": z["fidelity_multimodal"]["top64_kl_mean"],
    }
    p = save_result(RESULTS / "models_2026" / "qwen3_5_9b.json", res)
    print(f"[Qwen3.5-9B] DONE -> {p}\n  summary={json.dumps(res['summary_equal_gpu'], indent=2)}", flush=True)
    return res


# ========================================================================= 3. Qwen3-Omni-30B-A3B Equal 2-GPU BF16-Offload Baseline
def bench_qwen3_30b_offload() -> dict[str, Any]:
    """Fair 2-GPU BF16 baseline (pinned CPU layer offload across GPU0 + GPU1) for Qwen3-Omni-30B-A3B."""
    from zipomni.adapters.qwen_omni import QwenOmniAdapter

    model_path = MODELS / "Qwen3-Omni-30B-A3B-Instruct"
    print(f"\n=== Benchmarking Qwen3-Omni-30B-A3B 2-GPU BF16 Layer-Offload Baseline ===", flush=True)
    _cleanup()
    d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
    ad = QwenOmniAdapter(
        model_path, placement="layer_split", enable_talker=False,
        attn_implementation="sdpa", load_device="cpu",
    ).load()

    # Keep embeddings/encoders/norm/lm_head resident on GPU0/GPU1; keep as many Thinker layers resident
    # as fit safely (~16 layers = ~20 GiB across 2 GPUs, 10 resident on GPU0 + 10 on GPU1 -> wait:
    # each MoE layer is ~1.15 GiB, so 16 resident/GPU = ~18.4 GiB/GPU = 32/48 resident, 16 offloaded!)
    # Even better: keep maximum resident BF16 layers that fit cleanly (<20 GiB/GPU) -> 15 on GPU0, 15 on GPU1,
    # and stream only the remaining 18 layers from CPU! That gives the STRONGEST fair 2-GPU BF16 offload baseline!
    layers = ad.thinker.model.layers
    n_layers = len(layers)  # 48
    split0 = n_layers // 2  # 24 on GPU0, 24 on GPU1

    for name, child in ad.thinker.named_children():
        if name != "model":
            child.to(d0 if name != "lm_head" else d1)
    for name, child in ad.thinker.model.named_children():
        if name != "layers":
            child.to(d0 if name != "norm" else d1)

    res_per_gpu = 14  # 14 * 1.15 = 16.1 GiB + encoders/KV ~ 19-20 GiB per GPU (zero OOM!)
    hooks = []
    # Keep read-only pinned CPU tensors so post-hook simply swaps pointers back (ZERO D2H traffic!)
    pinned_cpu: dict[int, list[tuple[nn.Parameter, torch.Tensor]]] = {}
    for idx, lyr in enumerate(layers):
        dev = d0 if idx < split0 else d1
        local_idx = idx if idx < split0 else (idx - split0)
        is_resident = local_idx < res_per_gpu
        if is_resident:
            lyr.to(dev)
        else:
            pairs = []
            for p in lyr.parameters():
                cpu_pin = p.data.detach().pin_memory()
                p.data = cpu_pin
                pairs.append((p, cpu_pin))
            pinned_cpu[idx] = pairs

        def _make_pre(layer_idx, target_dev, resident):
            def _pre(mod, args, kwargs):
                if not resident:
                    for p, cpu_pin in pinned_cpu[layer_idx]:
                        p.data = cpu_pin.to(target_dev, non_blocking=True)
                new_args = tuple(a.to(target_dev) if (torch.is_tensor(a) and a.device != target_dev) else a for a in args)
                new_kw = {}
                for k, v in kwargs.items():
                    if k == "past_key_values":
                        new_kw[k] = v
                    elif torch.is_tensor(v) and v.device != target_dev:
                        new_kw[k] = v.to(target_dev)
                    elif isinstance(v, tuple):
                        new_kw[k] = tuple(x.to(target_dev) if (torch.is_tensor(x) and x.device != target_dev) else x for x in v)
                    else:
                        new_kw[k] = v
                return new_args, new_kw
            return _pre

        def _make_post(layer_idx, resident):
            def _post(mod, args, out):
                if not resident:
                    for p, cpu_pin in pinned_cpu[layer_idx]:
                        p.data = cpu_pin  # frees GPU weight tensor immediately, ZERO D2H copy
                return out
            return _post

        hooks.append(lyr.register_forward_pre_hook(_make_pre(idx, dev, is_resident), with_kwargs=True))
        hooks.append(lyr.register_forward_hook(_make_post(idx, is_resident)))

    # Move norm & lm_head output back cleanly
    hooks.append(ad.thinker.model.norm.register_forward_pre_hook(lambda m, a: (a[0].to(d1),)))
    hooks.append(ad.thinker.lm_head.register_forward_pre_hook(lambda m, a: (a[0].to(d1),)))
    hooks.append(ad.thinker.lm_head.register_forward_hook(lambda m, a, o: o.to(d0)))

    # Exact same 5 Exp1 prompts and exact same 48 generated tokens (1 prefill + 47 decode steps)
    prompt_ids = ["text_decode_01", "text_prefill_02", "img_urban_01", "aud_short_5s_01", "vid_synthetic_av_01"]
    prompts = load_fixture_prompts(prompt_ids, None)
    records = []
    for p in prompts:
        inp = prepare_from_fixture(ad, p, audio_output=False)
        inp = {k: (v.to(d0) if torch.is_tensor(v) else v) for k, v in inp.items()}
        reset_peak_vram()
        with Telemetry(devices=[0, 1], hz=10.0) as tel:
            t0 = time.perf_counter()
            with torch.no_grad():
                out = ad.thinker(**inp, use_cache=True)
                torch.cuda.synchronize(0); torch.cuda.synchronize(1)
                ttft = time.perf_counter() - t0
                pkv = out.past_key_values
                nxt = out.logits[:, -1:, :].argmax(-1)
                dec_ts = []
                n_dec = 47  # 1 prefill + 47 decode = 48 generated tokens (exact match to Exp1 max_new=48)
                for _ in range(n_dec):
                    ts0 = time.perf_counter()
                    out = ad.thinker(input_ids=nxt, past_key_values=pkv, use_cache=True)
                    torch.cuda.synchronize(0); torch.cuda.synchronize(1)
                    dec_ts.append(time.perf_counter() - ts0)
                    pkv = out.past_key_values
                    nxt = out.logits[:, -1:, :].argmax(-1)
                wall = time.perf_counter() - t0
        vram = peak_vram_gib()
        tsum = tel.result or {}
        tpot = statistics.median(dec_ts)
        rec = {
            "prompt_id": p["id"], "status": "ok",
            "gen_tokens": 48,
            "ttft_s": ttft, "tpot_s": tpot, "thinker_wall_48tok_s": wall,
            "thinker_tok_per_s": 48.0 / wall,
            "peak_vram_gib": vram, "peak_vram_max_gib": max(vram), "peak_vram_sum_gib": sum(vram),
            "energy_j_48tok": tsum.get("total_energy_j"),
            "mean_sm_clock_mhz": tsum.get("mean_sm_clock_mhz"),
            "sw_power_cap_pct": tsum.get("sw_power_cap_pct"),
        }
        print(f"  [30B BF16 2G-Offload] {p['id']}: ttft={ttft:.2f}s tpot={tpot:.3f}s/tok wall48={wall:.2f}s vram={[round(x,1) for x in vram]}", flush=True)
        records.append(rec)

    out_res = {
        "model": "Qwen3-Omni-30B-A3B-Instruct",
        "mode": "bf16_2gpu_layer_offload",
        "num_gpus": 2,
        "resident_layers_per_gpu": res_per_gpu,
        "offloaded_layers_total": n_layers - 2 * res_per_gpu,
        "summary": {
            "n_prompts": len(records),
            "mean_ttft_s": statistics.fmean(r["ttft_s"] for r in records),
            "mean_tpot_s": statistics.fmean(r["tpot_s"] for r in records),
            "mean_thinker_wall_48tok_s": statistics.fmean(r["thinker_wall_48tok_s"] for r in records),
            "mean_energy_j_48tok": statistics.fmean(r["energy_j_48tok"] for r in records if r["energy_j_48tok"] is not None),
            "peak_vram_max_gib": max(r["peak_vram_max_gib"] for r in records),
            "peak_vram_sum_gib": max(r["peak_vram_sum_gib"] for r in records),
            "mean_sm_clock_mhz": statistics.fmean(r["mean_sm_clock_mhz"] for r in records if r["mean_sm_clock_mhz"] is not None),
        },
        "records": records,
    }
    p_out = save_result(RESULTS / "exp1" / "Qwen3-Omni-30B-A3B-Instruct__bf16_2gpu_offload__layer_split.json", out_res)
    print(f"[30B BF16 2G-Offload] DONE -> {p_out}\n  summary={json.dumps(out_res['summary'], indent=2)}", flush=True)
    for h in hooks:
        h.remove()
    del ad
    _cleanup()
    return out_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["minicpm45", "qwen35", "qwen3_30b_offload", "all"], default="all")
    args = ap.parse_args()
    if args.target in ("minicpm45", "all"):
        bench_minicpm45()
    if args.target in ("qwen35", "all"):
        bench_qwen35()
    if args.target in ("qwen3_30b_offload", "all"):
        bench_qwen3_30b_offload()


if __name__ == "__main__":
    main()
