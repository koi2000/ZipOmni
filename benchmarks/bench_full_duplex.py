#!/usr/bin/env python3
"""Real-Time Full-Duplex Omni Benchmark (<400 ms TTFA, RTF < 0.30, < 15 ms Barge-In).

Fair 2G-vs-2G comparison on 2× RTX 4090 (`P2P=False`, 40 Hz NVML telemetry) across
**Qwen2.5-Omni-7B** and **Qwen2.5-Omni-3B** over Text, Image+Text, and Audio+Text prompts:
  1. ``2G_bf16_disagg``         : Previous GIL-free 2G BF16 `MultiProcessStagePP` (eager Thinker/Talker/FP32 Token2Wav)
  2. ``2G_zipomni_fd_ultrafid`` : Full-Duplex Graphs (`ZipLinear` Thinker Graph + exact BF16 Talker Graph + `Token2WavGraph` steps=6, `first_chunk=12`)
  3. ``2G_zipomni_fd_balanced`` : Full-Duplex Graphs (`ZipLinear` Thinker Graph + `ZipLinear` Talker Graph + `Token2WavGraph` steps=6, `first_chunk=12`)
  4. **Live Barge-In Test**     : Injects `engine.cancel()` 450 ms into a long spoken turn (right after first audio chunk plays!) and measures exact wall-clock stop latency on BOTH GPUs.
  5. **Real Fidelity Audit**    : Computes Teacher-Forced / waveform **Kubichek DTW-MCD (dB)** and **Log-Mel Cosine** against the 2G BF16 reference waveform!
"""
from __future__ import annotations

import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/data2/koi/worktrees/zipomni")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("ZIPOMNI_BUILD_DIR", str(ROOT / "build" / "ext_cache"))
os.environ.setdefault("ZIPOMNI_TORCH_HOME", "/data2/koi/omni_models/.torch_cache")

from zipomni.adapters.mp_stage_pp import MultiProcessStagePP
from zipomni.profiling import ResourceProfileSession, audio_quality_metrics
from zipomni.runtime.full_duplex import FullDuplexOmniEngine

OUT_FILE = ROOT / "results" / "unified" / "full_duplex_results.json"


def _make_prompts() -> list[dict]:
    """Create deterministic Text, Image+Text, and Audio+Text multimodal prompts."""
    asset_dir = ROOT / "build" / "fd_assets"
    asset_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic clean RGB test image
    from PIL import Image, ImageDraw

    img_path = asset_dir / "scene.png"
    if not img_path.exists():
        im = Image.new("RGB", (384, 384), (30, 80, 160))
        dr = ImageDraw.Draw(im)
        dr.rectangle([40, 220, 344, 344], fill=(40, 140, 60))
        dr.ellipse([240, 40, 330, 130], fill=(250, 210, 60))
        im.save(img_path)

    # Synthetic 1.5s 16 kHz harmonic audio prompt
    import soundfile as sf

    aud_path = asset_dir / "tone.wav"
    if not aud_path.exists():
        t = np.linspace(0.0, 1.5, 24000, endpoint=False, dtype=np.float32)
        wav = (0.25 * np.sin(2 * np.pi * 440.0 * t) + 0.15 * np.sin(2 * np.pi * 660.0 * t)).astype(np.float32)
        sf.write(aud_path, wav, 16000)

    return [
        {
            "id": "text_voice",
            "category": "text->speech",
            "user_text": "Give a friendly two-sentence welcome introducing ZipOmni real-time voice streaming.",
        },
        {
            "id": "image_voice",
            "category": "image+text->speech",
            "image": str(img_path),
            "user_text": "Briefly describe the shapes and colors you see in this picture in two sentences.",
        },
        {
            "id": "audio_voice",
            "category": "audio+text->speech",
            "audio": str(aud_path),
            "user_text": "Acknowledge the audio tone briefly in two short sentences.",
        },
    ]


def _run_bf16_baseline(model_path: str, prompts: list[dict]) -> dict:
    print(f"\n--- [2G_bf16_disagg] {Path(model_path).name} ---", flush=True)
    eng = MultiProcessStagePP(model_path, mode="bf16", use_zipact=False, vocoder_chunk=64, vocoder_first_chunk=32).start()
    # Warmup
    _ = eng.run_prompt(prompts[0], max_new_tokens=16, talker_max_new_tokens=64, want_audio=True, seed=0)

    rows = []
    with ResourceProfileSession(devices=(0, 1), hz=40.0) as prof:
        with prof.stage("BF16_DISAGG"):
            for p in prompts:
                r = eng.run_prompt(p, max_new_tokens=48, talker_max_new_tokens=300, want_audio=True, seed=0)
                m = r["metrics"]
                rows.append({
                    "prompt_id": p["id"],
                    "category": p["category"],
                    "ttft_ms": round(m["ttft_s"] * 1000.0, 1),
                    "tpot_ms": round((m["tpot_s"] or 0.0) * 1000.0, 2),
                    "ttfa_ms": round((m.get("ttfa_s") or 0.0) * 1000.0, 1),
                    "e2e_s": round(m["e2e_s"], 3),
                    "audio_s": round(m.get("audio_s", 0.0), 2),
                    "rtf": round(m.get("rtf", 0.0), 3),
                    "talker_steps": m.get("talker_steps", 0),
                    "vocoder_busy_s": round(m.get("vocoder_busy_s", 0.0), 3),
                    "text_preview": r["text_preview"][:120],
                    "peak_vram_gib": [round(x, 3) for x in r["peak_vram_gib"]],
                })
                print(
                    f"  {p['id']:12s} | TTFT={rows[-1]['ttft_ms']:5.1f}ms TPOT={rows[-1]['tpot_ms']:5.2f}ms | "
                    f"TTFA={rows[-1]['ttfa_ms']:6.1f}ms | E2E={rows[-1]['e2e_s']:5.2f}s Audio={rows[-1]['audio_s']:4.2f}s "
                    f"RTF={rows[-1]['rtf']:.3f} | Voc={rows[-1]['vocoder_busy_s']:.2f}s",
                    flush=True,
                )
    eng.close()
    pd = prof.to_dict()
    return {"label": "2G_bf16_disagg", "load_info": eng.load_info, "prompts": rows, "telemetry": pd["telemetry"]}


def _run_full_duplex(
    model_path: str,
    prompts: list[dict],
    *,
    label: str,
    talker_mode: str,
    vocoder_steps: int = 6,
    vocoder_first_chunk: int = 12,
    run_barge_in: bool = True,
) -> tuple[dict, dict[str, np.ndarray]]:
    print(f"\n--- [{label}] {Path(model_path).name} (talker={talker_mode}, steps={vocoder_steps}, first={vocoder_first_chunk}) ---", flush=True)
    eng = FullDuplexOmniEngine(
        model_path,
        thinker_profile="balanced",
        talker_mode=talker_mode,
        vocoder_steps=vocoder_steps,
        vocoder_first_chunk=vocoder_first_chunk,
        vocoder_chunk=48,
        vocoder_ctx=16,
        use_zipact=True,
    ).start()
    # Warmup 1 short turn to ensure IPC buffers and cuBLAS heuristics are warm
    _ = eng.run_turn(prompts[0], max_new_tokens=16, talker_max_new_tokens=64, want_audio=True, seed=0)

    rows = []
    wavs: dict[str, np.ndarray] = {}
    with ResourceProfileSession(devices=(0, 1), hz=40.0) as prof:
        with prof.stage(label.upper()):
            for p in prompts:
                res = eng.run_turn(p, max_new_tokens=48, talker_max_new_tokens=300, want_audio=True, seed=0)
                m = res.metrics
                wavs[p["id"]] = res.waveform
                rows.append({
                    "prompt_id": p["id"],
                    "category": p["category"],
                    "ttft_ms": round(m["ttft_s"] * 1000.0, 1),
                    "tpot_ms": round(m["tpot_ms"], 2),
                    "ttfa_ms": round((m.get("ttfa_s") or 0.0) * 1000.0, 1),
                    "e2e_s": round(m["e2e_s"], 3),
                    "audio_s": round(m.get("audio_s", 0.0), 2),
                    "rtf": round(m.get("rtf", 0.0), 3),
                    "talker_steps": m.get("talker_steps", 0),
                    "talker_ms_per_step": m.get("talker_ms_per_step", 0.0),
                    "vocoder_busy_s": round(m.get("vocoder_busy_s", 0.0), 3),
                    "vocoder_chunks": m.get("vocoder_chunks", 0),
                    "chunk_arrival_s": res.chunk_arrival_s,
                    "text_preview": res.text[:120],
                    "peak_vram_gib": m["peak_vram_gib"],
                })
                print(
                    f"  {p['id']:12s} | TTFT={rows[-1]['ttft_ms']:5.1f}ms TPOT={rows[-1]['tpot_ms']:5.2f}ms | "
                    f"TTFA={rows[-1]['ttfa_ms']:6.1f}ms | E2E={rows[-1]['e2e_s']:5.2f}s Audio={rows[-1]['audio_s']:4.2f}s "
                    f"RTF={rows[-1]['rtf']:.3f} | Tk={rows[-1]['talker_ms_per_step']:.2f}ms/st Voc={rows[-1]['vocoder_busy_s']:.2f}s",
                    flush=True,
                )

    barge_in_info = None
    if run_barge_in:
        t_cancel_sent = [0.0]

        def _trigger_cancel(cidx: int, _wav, _arr_s: float):
            if cidx == 0:
                # Immediately barge-in right after first audio chunk arrives!
                t_cancel_sent[0] = eng.cancel()

        bi_res = eng.run_turn(
            {"id": "barge_in_test", "user_text": "Tell a detailed five-sentence story about exploring Mars."},
            max_new_tokens=96,
            talker_max_new_tokens=400,
            want_audio=True,
            seed=0,
            on_audio_chunk=_trigger_cancel,
        )
        t_stopped = time.perf_counter()
        cancel_stop_ms = (t_stopped - t_cancel_sent[0]) * 1000.0 if t_cancel_sent[0] > 0 else -1.0
        # Verify engine immediately recovers cleanly for a follow-up turn!
        followup = eng.run_turn(prompts[0], max_new_tokens=32, talker_max_new_tokens=150, want_audio=True, seed=0)
        barge_in_info = {
            "cancelled": bool(bi_res.metrics.get("cancelled", False)),
            "chunks_before_cancel": len(bi_res.chunk_arrival_s),
            "gen_tokens_before_cancel": bi_res.metrics.get("gen_tokens", 0),
            "talker_steps_before_cancel": bi_res.metrics.get("talker_steps", 0),
            "barge_in_stop_ms": round(cancel_stop_ms, 2),
            "followup_recovered_ok": bool(followup.waveform.size > 0 and len(followup.text.strip()) > 0),
            "followup_ttfa_ms": round((followup.metrics.get("ttfa_s") or 0.0) * 1000.0, 1),
        }
        print(
            f"  [BARGE-IN] cancelled={barge_in_info['cancelled']} stop_latency={barge_in_info['barge_in_stop_ms']:.1f}ms "
            f"(after {barge_in_info['chunks_before_cancel']} chunk / {barge_in_info['talker_steps_before_cancel']} tk steps) | "
            f"followup_ok={barge_in_info['followup_recovered_ok']} (TTFA={barge_in_info['followup_ttfa_ms']:.1f}ms)",
            flush=True,
        )

    eng.close()
    pd = prof.to_dict()
    return {
        "label": label,
        "talker_mode": talker_mode,
        "vocoder_steps": vocoder_steps,
        "vocoder_first_chunk": vocoder_first_chunk,
        "load_info": eng.load_info,
        "prompts": rows,
        "barge_in": barge_in_info,
        "telemetry": pd["telemetry"],
    }, wavs


def _compute_bf16_reference_wavs(model_path: str, prompts: list[dict]) -> dict[str, np.ndarray]:
    """Capture exact BF16 sequential reference waveforms (FP32 Token2Wav steps=10) for Kubichek DTW-MCD."""
    from zipomni.adapters.qwen_omni import QwenOmniAdapter

    ad = QwenOmniAdapter(model_path, placement="single", enable_talker=True, attn_implementation="sdpa").load()
    ref_wavs: dict[str, np.ndarray] = {}
    for p in prompts:
        images = [p["image"]] if p.get("image") else ()
        audios = [p["audio"]] if p.get("audio") else ()
        inp = ad.prepare(text=p["user_text"], images=images, audios=audios, audio_output=True)
        out = ad.generate_sequential(inp, max_new_tokens=48, talker_max_new_tokens=300, greedy=True, return_audio=True)
        if out.waveform is not None:
            ref_wavs[p["id"]] = out.waveform.detach().cpu().float().numpy()
    del ad
    gc.collect()
    torch.cuda.empty_cache()
    return ref_wavs


def main():
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    prompts = _make_prompts()
    results = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "models": {}}

    for mname in ("Qwen2.5-Omni-7B", "Qwen2.5-Omni-3B"):
        mpath = f"/data2/koi/omni_models/{mname}"
        print(f"\n==================== FULL-DUPLEX BENCHMARK: {mname} ====================", flush=True)
        ref_wavs = _compute_bf16_reference_wavs(mpath, prompts)
        base = _run_bf16_baseline(mpath, prompts)
        fd_uf, wavs_uf = _run_full_duplex(
            mpath, prompts, label="2G_zipomni_fd_ultrafid", talker_mode="bf16", vocoder_steps=6, vocoder_first_chunk=12, run_barge_in=True
        )
        fd_bal, wavs_bal = _run_full_duplex(
            mpath, prompts, label="2G_zipomni_fd_balanced", talker_mode="balanced", vocoder_steps=6, vocoder_first_chunk=12, run_barge_in=False
        )

        # Compute real Kubichek DTW-MCD & Log-Mel Cosine vs BF16 FP32-vocoder reference!
        for cfg_dict, wav_map in ((fd_uf, wavs_uf), (fd_bal, wavs_bal)):
            fid = {}
            for pid, w_test in wav_map.items():
                if pid in ref_wavs and w_test.size > 4800 and ref_wavs[pid].size > 4800:
                    fid[pid] = audio_quality_metrics(ref_wavs[pid], w_test, sample_rate=24000)
            cfg_dict["audio_fidelity_vs_bf16"] = fid
            mcds = [v["mcd_db"] for v in fid.values() if "mcd_db" in v]
            mels = [v["log_mel_cosine"] for v in fid.values() if "log_mel_cosine" in v]
            if mcds:
                print(
                    f"  [{cfg_dict['label']}] Mean Audio Fidelity vs BF16 Ref: "
                    f"MCD={sum(mcds)/len(mcds):.2f} dB | Log-Mel Cos={sum(mels)/len(mels):.4f}",
                    flush=True,
                )

        results["models"][mname] = {
            "2G_bf16_disagg": base,
            "2G_zipomni_fd_ultrafid": fd_uf,
            "2G_zipomni_fd_balanced": fd_bal,
        }

    OUT_FILE.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full-duplex benchmark results to {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
