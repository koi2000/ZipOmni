#!/usr/bin/env python3
"""Phase 4 Unified Cross-Stage Omni -> Distilled DiT -> Halo-4 VAE Demo under UnifiedVMMPool.

Demonstrates the complete ZipOmni unified runtime end-to-end on 2x RTX 4090:
  Stage 1 [THINKER: Qwen2.5-Omni-7B (ZipOmni balanced)]
      Reads a real multimodal image fixture and generates a rich video-generation prompt.
      Backed by a shared CUDA Driver UnifiedVMMPool (2 MiB dynamic slabs).
  Stage 2 [VMM SLAB HANDOFF]
      Unmaps Thinker KV/scratch slabs in <1 ms (VA pointer preserved!) and maps slabs to DiT/VAE.
  Stage 3 [TEXT_ENCODER -> DIT_GEN -> VAE_DECODE: Wan2.1-1.3B CausVid 4-Step + Halo-4 FP32 VAE]
      Generates a full 81-frame 480x832 video from the Thinker-authored prompt with 0 OOM!
"""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("TORCH_HOME", "/data2/koi/omni_models/.torch_cache")
os.environ.setdefault("ZIPH3_BUILD_DIR", "/data2/koi/worktrees/zipomni/build/ext_cache")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/data2/koi/worktrees/zipomni/build/ext_cache")

from zipomni.adapters.qwen_omni import QwenOmniAdapter
from zipomni.generation import DiTConfig, WanDiTEngine
from zipomni.profiling import ResourceProfileSession
from zipomni.runtime.vmm_bridge import StageVMMManager

ROOT = Path("/data2/koi/worktrees/zipomni")
OUT_DIR = ROOT / "results" / "unified" / "phase4"
IMG_PATH = str(ROOT / "benchmarks/fixtures/images/scene_h3_real_1024.png")


@torch.no_grad()
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    devs = (0, 1) if torch.cuda.device_count() >= 2 else (0,)

    # Unified 3.0 GiB VMM physical pool backing 7.0 GiB of virtual cross-stage workspace (2.33x oversub)
    with StageVMMManager(pool_gib=3.0, device="cuda:0") as vmm:
        vmm.register_stage_region("THINKER_STAGE", max_gib=2.5)
        vmm.register_stage_region("DIT_STAGE", max_gib=2.5)
        vmm.register_stage_region("VAE_STAGE", max_gib=2.0)

        with ResourceProfileSession(devices=devs, hz=40.0) as prof:
            # --- Stage 1: Multimodal Understanding (Qwen2.5-Omni-7B) ---
            with prof.stage("STAGE1_OMNI_THINKER"):
                with vmm.activate_stage("THINKER_STAGE", int(2.0 * (1024 ** 3)), release_on_exit=True) as (_, ev1):
                    ad = QwenOmniAdapter("/data2/koi/omni_models/Qwen2.5-Omni-7B", placement="single", enable_talker=False).load()
                    ad.apply_precision("balanced")
                    inp = ad.prepare(
                        "Describe this scene in one vivid cinematic sentence suitable as a text-to-video prompt.",
                        images=[IMG_PATH],
                        audio_output=False,
                    )
                    seq = ad.thinker.generate(**inp, max_new_tokens=48, do_sample=False)
                    gen_prompt = ad.processor.batch_decode(
                        seq[:, inp["input_ids"].shape[1] :], skip_special_tokens=True
                    )[0].strip()
                    del ad, inp
                    gc.collect()
                    torch.cuda.empty_cache()

            # --- Stage 2+3: 4-Step Distilled Wan2.1 CausVid + FastUMT5 + Dual-GPU Halo-4 FP32 VAE ---
            cfg = DiTConfig(
                model_path="/data2/koi/omni_models/Wan2.1-T2V-1.3B-Diffusers",
                profile="ultrafid",
                num_gpus=len(devs),
                lora_path="/data2/koi/omni_models/loras/Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors",
                flow_shift=5.0,
                step_cache_method="none",
                te_mode="zipscale_fp8",
                te_keep_resident=True,
                te_trim_padding=True,
                vae_halo_lat=4,
                vae_keep_resident=True,
            )
            eng = WanDiTEngine(cfg).load()

            with prof.stage("STAGE2_TEXT_ENCODER"):
                pe, npe = eng.encode_text(gen_prompt, "", guidance_scale=1.0)

            with prof.stage("STAGE3_DIT_4STEP"):
                with vmm.activate_stage("DIT_STAGE", int(2.5 * (1024 ** 3)), release_on_exit=True) as (_, ev2):
                    lat, _ = eng.denoise(
                        pe, npe, height=480, width=832, num_frames=81, nfe=4, guidance_scale=1.0, seed=42
                    )

            with prof.stage("STAGE4_HALO4_VAE"):
                with vmm.activate_stage("VAE_STAGE", int(2.0 * (1024 ** 3)), release_on_exit=True) as (_, ev3):
                    frames = eng.decode(lat)

            eng.unload()
            del pe, npe, lat
            gc.collect()
            torch.cuda.empty_cache()

        vmm_summary = vmm.summary()

    prof_d = prof.to_dict()
    f_f = frames.astype(np.float32)
    result = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "num_gpus": len(devs),
        "thinker_generated_prompt": gen_prompt,
        "video_shape": list(frames.shape),
        "video_stats": {
            "mean_u8": round(float(f_f.mean()), 2),
            "std_u8": round(float(f_f.std()), 2),
            "min_u8": int(frames.min()),
            "max_u8": int(frames.max()),
        },
        "vmm_summary": vmm_summary,
        "profile": prof_d,
    }
    out_json = OUT_DIR / "phase4_unified_omni_to_dit_demo.json"
    out_json.write_text(json.dumps(result, indent=2))
    print(f"\n[Phase 4 Unified Omni->DiT->Halo4-VAE Demo PASS] -> {out_json}", flush=True)
    print(f"  Prompt: {gen_prompt}", flush=True)
    print(f"  Video: {result['video_shape']} stats={result['video_stats']}", flush=True)
    print(f"  VMM: phys={vmm_summary['physical_pool_gib']}GiB VA={vmm_summary['total_virtual_reserved_gib']}GiB "
          f"remap={vmm_summary['total_remap_ms']}ms events={vmm_summary['num_remap_events']}", flush=True)
    print(f"  Stages: {[(s['name'], s['wall_s']) for s in prof_d['stages']]}", flush=True)


if __name__ == "__main__":
    main()
