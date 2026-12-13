#!/usr/bin/env python3
"""Build /data2/koi/worktrees/zipomni/results/model_inventory.json directly from downloaded weights & configs."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import safetensors

OMNI_ROOT = Path("/data2/koi/omni_models")
H3_ROOT = Path("/data/koi/h3/weights/MiniMax-H3")
OUT_PATH = Path("/data2/koi/worktrees/zipomni/results/model_inventory.json")

DTYPE_BYTES = {
    "F32": 4.0,
    "BF16": 2.0,
    "F16": 2.0,
    "I64": 8.0,
    "I32": 4.0,
    "I16": 2.0,
    "I8": 1.0,
    "U8": 1.0,
    "BOOL": 1.0,
}

# Exact compression rates matching ZipOmni kernel specs:
# - ZipTC: INT8 weight + per-row FP16/FP32 scales + compact Top-K metadata = ~1.016 B/elem (1.97x vs BF16)
# - ZipFloat: Bit-exact BF16 exponent-mantissa plane codec = ~1.389 B/elem (1.44x vs BF16)
ZIPTC_BYTES_PER_ELEM = 1.016
ZIPFLOAT_BYTES_PER_ELEM = 2.0 / 1.44  # 1.3889 B/elem


def dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total


def is_compressible_weight(key: str, shape: list[int], dtype: str) -> bool:
    """Identify 2D/3D Linear & MoE expert projection weights eligible for ZipTC/ZipFloat."""
    if len(shape) < 2:
        return False
    low = key.lower()
    # Embeddings, lm/codec heads, routers/gates, norms, biases, convs, vocoder stay uncompressed/lossless
    skip_tokens = (
        "embed",
        "lm_head",
        "codec_head",
        "norm",
        "bias",
        "bigvgan",
        "vocoder",
        "code2wav_bigvgan",
        "conv",
        "patch_embed",
        "shared_expert_gate",
    )
    if any(tok in low for tok in skip_tokens):
        return False
    # MoE router gates are small [E, H] (e.g., mlp.gate.weight); skip router while keeping SwiGLU gate_proj & fused experts
    if low.endswith(".mlp.gate.weight") or low.endswith(".gate.weight"):
        return False
    numel = 1
    for d in shape:
        numel *= d
    # Skip tiny matrices (< 65K elems)
    if numel < 65536:
        return False
    return dtype in ("BF16", "F16", "F32")


def classify_stage(model_key: str, tensor_name: str) -> str:
    low = tensor_name.lower()
    if model_key in ("Qwen2.5-Omni-3B", "Qwen2.5-Omni-7B"):
        if low.startswith("thinker.visual"):
            return "vision_encoder"
        if low.startswith("thinker.audio_tower"):
            return "audio_encoder"
        if low.startswith("thinker."):
            return "thinker_llm"
        if low.startswith("talker."):
            return "talker_ar"
        if low.startswith("token2wav.code2wav_dit"):
            return "token2wav_dit"
        if low.startswith("token2wav.code2wav_bigvgan") or low.startswith("token2wav."):
            return "token2wav_vocoder"
        return "other"
    if model_key == "Qwen3-Omni-30B-A3B-Instruct":
        if low.startswith("thinker.visual"):
            return "vision_encoder"
        if low.startswith("thinker.audio_tower"):
            return "audio_encoder"
        if low.startswith("thinker."):
            return "thinker_moe_llm"
        if low.startswith("talker.code_predictor"):
            return "talker_code_predictor"
        if low.startswith("talker."):
            return "talker_moe_ar"
        if low.startswith("code2wav."):
            return "code2wav_conv_vocoder"
        return "other"
    if model_key == "MiniCPM-o-2_6":
        if low.startswith("vpm.") or low.startswith("resampler."):
            return "vision_encoder_siglip"
        if low.startswith("apm.") or low.startswith("audio_"):
            return "audio_encoder_whisper"
        if low.startswith("tts."):
            return "talker_chattts"
        if low.startswith("llm."):
            return "thinker_llm"
        return "other"
    if model_key.startswith("Wan2.1"):
        if "transformer/" in tensor_name or tensor_name.startswith("transformer::"):
            return "dit_video_transformer"
        if "text_encoder/" in tensor_name or tensor_name.startswith("text_encoder::"):
            return "text_encoder_umt5"
        if "vae/" in tensor_name or tensor_name.startswith("vae::"):
            return "video_vae"
        return "dit_video_transformer"
    if model_key == "MiniMax-H3":
        if tensor_name.startswith("transformer::"):
            return "joint_av_dit_transformer"
        if tensor_name.startswith("text_encoder::"):
            return "text_encoder_mllm"
        if tensor_name.startswith("video_vae::"):
            return "video_vae"
        if tensor_name.startswith("audio_vae::"):
            return "audio_vae"
        return "other"
    return "other"


def analyze_safetensors(model_key: str, sf_files: list[tuple[str, Path]]) -> dict[str, Any]:
    total_params = 0
    raw_bytes = 0.0
    bf16_equiv_bytes = 0.0
    ziptc_bytes = 0.0
    zipfloat_bytes = 0.0
    zipomni_hybrid_bytes = 0.0
    compressible_params = 0
    dtypes: dict[str, int] = {}
    stages: dict[str, dict[str, Any]] = {}

    for prefix, sf in sf_files:
        with safetensors.safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                shape = list(sl.get_shape())
                dt = str(sl.get_dtype())
                n = 1
                for x in shape:
                    n *= x
                bpe = DTYPE_BYTES.get(dt, 2.0)
                nbytes = n * bpe
                full_name = f"{prefix}::{k}" if prefix else k
                stage = classify_stage(model_key, full_name)
                comp = is_compressible_weight(k, shape, dt)

                # Under BF16 inference, F32 non-vocoder/non-VAE weights are cast to BF16 (2 B/elem),
                # while token2wav (Qwen2.5-Omni) is forced FP32 by HF.
                keep_fp32 = (stage in ("token2wav_dit", "token2wav_vocoder") and dt == "F32")
                bf16_b = (n * 4.0) if keep_fp32 else (n * 2.0)

                # ZipTC: compressible weights -> 1.016 B/elem; rest kept at BF16/FP32
                ztc_b = (n * ZIPTC_BYTES_PER_ELEM) if (comp and not keep_fp32) else bf16_b
                # ZipFloat: bit-exact BF16 lossless compression (1.44x) on compressible BF16 weights
                zflt_b = (n * ZIPFLOAT_BYTES_PER_ELEM) if (comp and not keep_fp32) else bf16_b
                # ZipOmni Hybrid: ZipTC on large compute/MoE/DiT/Thinker/Encoder projections;
                # ZipFloat lossless on sensitive Talker AR / small heads / code_predictor; FP32 vocoder untouched
                if keep_fp32 or not comp:
                    zomni_b = bf16_b
                elif stage in ("talker_ar", "talker_code_predictor", "talker_chattts", "code2wav_conv_vocoder"):
                    zomni_b = n * ZIPFLOAT_BYTES_PER_ELEM
                else:
                    zomni_b = n * ZIPTC_BYTES_PER_ELEM

                total_params += n
                raw_bytes += nbytes
                bf16_equiv_bytes += bf16_b
                ziptc_bytes += ztc_b
                zipfloat_bytes += zflt_b
                zipomni_hybrid_bytes += zomni_b
                if comp:
                    compressible_params += n
                dtypes[dt] = dtypes.get(dt, 0) + n

                st = stages.setdefault(
                    stage,
                    {
                        "params": 0,
                        "compressible_params": 0,
                        "raw_bytes": 0.0,
                        "bf16_bytes": 0.0,
                        "ziptc_bytes": 0.0,
                        "zipfloat_bytes": 0.0,
                        "zipomni_hybrid_bytes": 0.0,
                        "dtypes": {},
                    },
                )
                st["params"] += n
                if comp:
                    st["compressible_params"] += n
                st["raw_bytes"] += nbytes
                st["bf16_bytes"] += bf16_b
                st["ziptc_bytes"] += ztc_b
                st["zipfloat_bytes"] += zflt_b
                st["zipomni_hybrid_bytes"] += zomni_b
                st["dtypes"][dt] = st["dtypes"].get(dt, 0) + n

    gib = 1024 ** 3
    stage_out = {}
    for sname, s in sorted(stages.items(), key=lambda kv: -kv[1]["params"]):
        stage_out[sname] = {
            "params_B": round(s["params"] / 1e9, 4),
            "compressible_fraction": round(s["compressible_params"] / max(s["params"], 1), 4),
            "dtypes_B": {k: round(v / 1e9, 4) for k, v in s["dtypes"].items()},
            "vram_weights_gib": {
                "raw_checkpoint": round(s["raw_bytes"] / gib, 3),
                "bf16": round(s["bf16_bytes"] / gib, 3),
                "zipfloat_lossless": round(s["zipfloat_bytes"] / gib, 3),
                "ziptc": round(s["ziptc_bytes"] / gib, 3),
                "zipomni_hybrid": round(s["zipomni_hybrid_bytes"] / gib, 3),
            },
        }

    return {
        "total_params": total_params,
        "total_params_B": round(total_params / 1e9, 4),
        "compressible_params_B": round(compressible_params / 1e9, 4),
        "compressible_fraction": round(compressible_params / max(total_params, 1), 4),
        "dtypes_B": {k: round(v / 1e9, 4) for k, v in dtypes.items()},
        "vram_weights_gib": {
            "raw_checkpoint": round(raw_bytes / gib, 3),
            "bf16": round(bf16_equiv_bytes / gib, 3),
            "zipfloat_lossless": round(zipfloat_bytes / gib, 3),
            "ziptc": round(ziptc_bytes / gib, 3),
            "zipomni_hybrid": round(zipomni_hybrid_bytes / gib, 3),
        },
        "fits_hardware_weights": {
            "bf16_1x4090_24GiB": (bf16_equiv_bytes / gib) < 21.5,
            "bf16_2x4090_48GiB": (bf16_equiv_bytes / gib) < 43.0,
            "ziptc_1x4090_24GiB": (ziptc_bytes / gib) < 21.5,
            "ziptc_2x4090_48GiB": (ziptc_bytes / gib) < 43.0,
            "zipomni_hybrid_2x4090_48GiB": (zipomni_hybrid_bytes / gib) < 43.0,
            "zipfloat_2x4090_48GiB": (zipfloat_bytes / gib) < 43.0,
        },
        "stages": stage_out,
    }


def extract_arch_specs(model_key: str, path: Path) -> dict[str, Any]:
    if model_key in ("Qwen2.5-Omni-3B", "Qwen2.5-Omni-7B"):
        cfg = json.loads((path / "config.json").read_text())
        tc = cfg["thinker_config"]
        tt, vt, at = tc["text_config"], tc["vision_config"], tc["audio_config"]
        tk, t2w = cfg["talker_config"], cfg["token2wav_config"]
        return {
            "family": "Qwen2.5-Omni (Dense Thinker-Talker-DiT)",
            "is_moe": False,
            "thinker_text": {
                "num_layers": tt["num_hidden_layers"],
                "hidden_size": tt["hidden_size"],
                "intermediate_size": tt["intermediate_size"],
                "num_attention_heads": tt["num_attention_heads"],
                "num_key_value_heads": tt["num_key_value_heads"],
                "head_dim": tt["hidden_size"] // tt["num_attention_heads"],
                "vocab_size": tt["vocab_size"],
            },
            "vision_encoder": {
                "num_layers": vt["depth"],
                "hidden_size": vt["hidden_size"],
                "num_heads": vt["num_heads"],
                "out_hidden_size": vt.get("out_hidden_size"),
                "patch_size": vt.get("patch_size"),
            },
            "audio_encoder": {
                "num_layers": at["encoder_layers"],
                "d_model": at["d_model"],
                "num_heads": at["encoder_attention_heads"],
                "ffn_dim": at["encoder_ffn_dim"],
            },
            "talker": {
                "num_layers": tk["num_hidden_layers"],
                "hidden_size": tk["hidden_size"],
                "intermediate_size": tk["intermediate_size"],
                "num_attention_heads": tk["num_attention_heads"],
                "num_key_value_heads": tk["num_key_value_heads"],
                "vocab_size": tk["vocab_size"],
            },
            "token2wav_dit": {
                "num_layers": t2w["dit_config"]["depth"],
                "dim": t2w["dit_config"]["dim"],
                "heads": t2w["dit_config"]["heads"],
                "head_dim": t2w["dit_config"]["head_dim"],
                "ff_mult": t2w["dit_config"]["ff_mult"],
                "mel_dim": t2w["dit_config"]["mel_dim"],
                "forced_dtype": "float32",
            },
            "token2wav_bigvgan": {
                "upsample_initial_channel": t2w["bigvgan_config"]["upsample_initial_channel"],
                "upsample_rates": t2w["bigvgan_config"]["upsample_rates"],
                "mel_dim": t2w["bigvgan_config"]["mel_dim"],
            },
        }

    if model_key == "Qwen3-Omni-30B-A3B-Instruct":
        cfg = json.loads((path / "config.json").read_text())
        tc = cfg["thinker_config"]
        tt, vt, at = tc["text_config"], tc["vision_config"], tc["audio_config"]
        tk = cfg["talker_config"]
        tkt, tkc = tk["text_config"], tk["code_predictor_config"]
        c2w = cfg["code2wav_config"]
        return {
            "family": "Qwen3-Omni (MoE Thinker + MoE Talker + Causal Code2Wav)",
            "is_moe": True,
            "active_params_B_approx": 3.3,
            "thinker_text_moe": {
                "num_layers": tt["num_hidden_layers"],
                "hidden_size": tt["hidden_size"],
                "num_attention_heads": tt["num_attention_heads"],
                "num_key_value_heads": tt["num_key_value_heads"],
                "head_dim": tt["head_dim"],
                "num_experts": tt["num_experts"],
                "num_experts_per_tok": tt["num_experts_per_tok"],
                "moe_intermediate_size": tt["moe_intermediate_size"],
                "vocab_size": tt["vocab_size"],
            },
            "vision_encoder": {
                "num_layers": vt["depth"],
                "hidden_size": vt["hidden_size"],
                "intermediate_size": vt["intermediate_size"],
                "num_heads": vt["num_heads"],
                "out_hidden_size": vt["out_hidden_size"],
                "patch_size": vt["patch_size"],
            },
            "audio_encoder": {
                "num_layers": at["encoder_layers"],
                "num_heads": at["encoder_attention_heads"],
                "ffn_dim": at["encoder_ffn_dim"],
                "output_dim": at["output_dim"],
                "num_mel_bins": at["num_mel_bins"],
            },
            "talker_moe": {
                "num_layers": tkt["num_hidden_layers"],
                "hidden_size": tkt["hidden_size"],
                "num_attention_heads": tkt["num_attention_heads"],
                "num_key_value_heads": tkt["num_key_value_heads"],
                "head_dim": tkt["head_dim"],
                "num_experts": tkt["num_experts"],
                "num_experts_per_tok": tkt["num_experts_per_tok"],
                "moe_intermediate_size": tkt["moe_intermediate_size"],
                "shared_expert_intermediate_size": tkt["shared_expert_intermediate_size"],
                "vocab_size": tkt["vocab_size"],
            },
            "talker_code_predictor": {
                "num_layers": tkc["num_hidden_layers"],
                "hidden_size": tkc["hidden_size"],
                "intermediate_size": tkc["intermediate_size"],
                "num_attention_heads": tkc["num_attention_heads"],
                "num_key_value_heads": tkc["num_key_value_heads"],
                "num_code_groups": tkc["num_code_groups"],
            },
            "code2wav": {
                "num_layers": c2w["num_hidden_layers"],
                "hidden_size": c2w["hidden_size"],
                "intermediate_size": c2w["intermediate_size"],
                "num_attention_heads": c2w["num_attention_heads"],
                "decoder_dim": c2w["decoder_dim"],
                "codebook_dim": c2w["codebook_dim"],
                "num_quantizers": c2w["num_quantizers"],
            },
        }

    if model_key == "MiniCPM-o-2_6":
        cfg = json.loads((path / "config.json").read_text())
        vc, ac, tc = cfg["vision_config"], cfg["audio_config"], cfg["tts_config"]
        return {
            "family": "OpenBMB MiniCPM-o 2.6 (SigLIP + Whisper-Medium + Qwen2.5-7B + ChatTTS)",
            "is_moe": False,
            "thinker_llm": {
                "num_layers": cfg["num_hidden_layers"],
                "hidden_size": cfg["hidden_size"],
                "intermediate_size": cfg["intermediate_size"],
                "num_attention_heads": cfg["num_attention_heads"],
                "num_key_value_heads": cfg["num_key_value_heads"],
                "head_dim": cfg["hidden_size"] // cfg["num_attention_heads"],
                "vocab_size": cfg["vocab_size"],
            },
            "vision_encoder": {
                "model_type": vc["model_type"],
                "num_layers": vc["num_hidden_layers"],
                "hidden_size": vc["hidden_size"],
                "intermediate_size": vc["intermediate_size"],
                "num_heads": vc["num_attention_heads"],
                "patch_size": vc["patch_size"],
            },
            "audio_encoder": {
                "model_type": ac["model_type"],
                "num_layers": ac["encoder_layers"],
                "d_model": ac["d_model"],
                "num_heads": ac["encoder_attention_heads"],
                "ffn_dim": ac["encoder_ffn_dim"],
            },
            "tts": tc,
        }

    if model_key == "Wan2.1-T2V-1.3B-Diffusers":
        tcfg = json.loads((path / "transformer" / "config.json").read_text())
        ecfg = json.loads((path / "text_encoder" / "config.json").read_text())
        vcfg = json.loads((path / "vae" / "config.json").read_text())
        return {
            "family": "Wan2.1 T2V 1.3B (Diffusers: UMT5-XXL + 3D DiT + 3D Causal VAE)",
            "is_moe": False,
            "dit_transformer": {
                "num_layers": tcfg["num_layers"],
                "hidden_size": tcfg["num_attention_heads"] * tcfg["attention_head_dim"],
                "ffn_dim": tcfg["ffn_dim"],
                "num_attention_heads": tcfg["num_attention_heads"],
                "attention_head_dim": tcfg["attention_head_dim"],
                "in_channels": tcfg["in_channels"],
                "out_channels": tcfg["out_channels"],
                "patch_size": tcfg["patch_size"],
                "text_dim": tcfg["text_dim"],
            },
            "text_encoder": {
                "model_type": ecfg.get("model_type"),
                "d_model": ecfg.get("d_model"),
                "num_layers": ecfg.get("num_layers"),
                "num_heads": ecfg.get("num_heads"),
                "d_ff": ecfg.get("d_ff"),
                "vocab_size": ecfg.get("vocab_size"),
            },
            "vae": {
                "z_dim": vcfg.get("z_dim"),
                "base_dim": vcfg.get("base_dim"),
                "dim_mult": vcfg.get("dim_mult"),
            },
        }

    if model_key == "Wan2.1-T2V-1.3B":
        cfg = json.loads((path / "config.json").read_text())
        return {
            "family": "Wan2.1 T2V 1.3B (Native PyTorch Layout)",
            "is_moe": False,
            "dit_transformer": cfg,
        }

    if model_key == "MiniMax-H3":
        tcfg = json.loads((path / "FL2VA" / "transformer" / "config.json").read_text())
        return {
            "family": "MiniMax-H3 (Joint Audio-Video 37.8B DiT Reference, Read-Only)",
            "is_moe": False,
            "joint_av_dit": {
                "num_layers": tcfg["num_layers"],
                "hidden_size": tcfg["hidden_size"],
                "ffn_hidden_size": tcfg["ffn_hidden_size"],
                "num_attention_heads": tcfg["num_attention_heads"],
                "attention_head_dim": tcfg["attention_head_dim"],
                "latents_dim": tcfg["latents_dim"],
                "audio_latents_dim": tcfg["audio_latents_dim"],
                "text_dim": tcfg["text_dim"],
            },
        }

    return {}


def main() -> None:
    specs = [
        ("Qwen2.5-Omni-3B", "Qwen/Qwen2.5-Omni-3B", "priority_1", OMNI_ROOT / "Qwen2.5-Omni-3B", "single"),
        ("Wan2.1-T2V-1.3B-Diffusers", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "priority_1_diffusers", OMNI_ROOT / "Wan2.1-T2V-1.3B-Diffusers", "wan_diffusers"),
        ("Wan2.1-T2V-1.3B", "Wan-AI/Wan2.1-T2V-1.3B", "priority_1_raw", OMNI_ROOT / "Wan2.1-T2V-1.3B", "single"),
        ("Qwen2.5-Omni-7B", "Qwen/Qwen2.5-Omni-7B", "priority_2", OMNI_ROOT / "Qwen2.5-Omni-7B", "single"),
        ("Qwen3-Omni-30B-A3B-Instruct", "Qwen/Qwen3-Omni-30B-A3B-Instruct", "priority_3", OMNI_ROOT / "Qwen3-Omni-30B-A3B-Instruct", "single"),
        ("MiniCPM-o-2_6", "OpenBMB/MiniCPM-o-2_6", "priority_4", OMNI_ROOT / "MiniCPM-o-2_6", "single"),
        ("MiniCPM-o-4_5", "OpenBMB/MiniCPM-o-4_5", "priority_2026_1", OMNI_ROOT / "MiniCPM-o-4_5", "single"),
        ("Wan2.2-TI2V-5B-Diffusers", "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "priority_2026_2", OMNI_ROOT / "Wan2.2-TI2V-5B-Diffusers", "wan_diffusers"),
        ("Qwen3.5-9B", "Qwen/Qwen3.5-9B", "priority_2026_3", OMNI_ROOT / "Qwen3.5-9B", "single"),
        ("MiniMax-H3", "local/MiniMax-H3", "cross_validation_readonly", H3_ROOT, "h3"),
    ]

    models_out: dict[str, Any] = {}
    gib = 1024 ** 3

    for key, repo_id, priority, path, layout in specs:
        if not path.exists():
            continue
        incomplete = list(path.rglob("*.incomplete"))
        if layout == "single":
            sf_files = [("", p) for p in sorted(path.glob("*.safetensors"))]
        elif layout == "wan_diffusers":
            sf_files = []
            for sub in ("transformer", "text_encoder", "vae"):
                for p in sorted((path / sub).glob("*.safetensors")):
                    sf_files.append((sub, p))
        elif layout == "h3":
            sf_files = []
            for sub, rel in [
                ("transformer", "FL2VA/transformer"),
                ("text_encoder", "FL2VA/text_encoder"),
                ("video_vae", "FL2VA/video_vae/source"),
                ("audio_vae", "FL2VA/audio_vae"),
            ]:
                for p in sorted((path / rel).glob("*.safetensors")):
                    sf_files.append((sub, p))
        else:
            sf_files = []

        disk_bytes = dir_size_bytes(path)
        analysis = analyze_safetensors(key, sf_files) if sf_files else {}
        arch = extract_arch_specs(key, path)

        # For raw Wan2.1-T2V-1.3B, also note .pth files (UMT5-XXL + VAE)
        extra_pth_bytes = sum(p.stat().st_size for p in path.glob("*.pth"))

        entry: dict[str, Any] = {
            "repo_id": repo_id,
            "priority": priority,
            "local_path": str(path),
            "complete": len(incomplete) == 0,
            "incomplete_files": [str(p.name) for p in incomplete],
            "disk_size_bytes": disk_bytes,
            "disk_size_gb": round(disk_bytes / 1e9, 3),
            "disk_size_gib": round(disk_bytes / gib, 3),
            "safetensors_files": len(sf_files),
            "architecture": arch,
            **analysis,
        }
        if extra_pth_bytes > 0:
            entry["additional_pth_bytes"] = extra_pth_bytes
            entry["additional_pth_gib"] = round(extra_pth_bytes / gib, 3)

        models_out[key] = entry

    disk_status = {}
    for mp in ("/data2", "/data"):
        du = shutil.disk_usage(mp)
        disk_status[mp] = {
            "total_gib": round(du.total / gib, 2),
            "used_gib": round(du.used / gib, 2),
            "free_gib": round(du.free / gib, 2),
            "used_pct": round(100.0 * du.used / du.total, 1),
        }

    inventory = {
        "schema_version": "1.0",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compression_assumptions": {
            "ziptc_bytes_per_elem": ZIPTC_BYTES_PER_ELEM,
            "ziptc_ratio_vs_bf16": round(2.0 / ZIPTC_BYTES_PER_ELEM, 3),
            "zipfloat_bytes_per_elem": round(ZIPFLOAT_BYTES_PER_ELEM, 4),
            "zipfloat_ratio_vs_bf16": 1.44,
            "hardware_target": "2x NVIDIA RTX 4090 (24 GiB each, 48 GiB total, SM89, P2P=False)",
            "notes": "Non-compressible layers (embeddings, lm_head, codec_head, norms, biases, MoE routers, convs, FP32 BigVGAN/DiT vocoders) remain lossless in BF16/FP32.",
        },
        "storage_hygiene": {
            "deepseek_archive_dir": "/data/koi/deepseek_archive",
            "migrated_from_data2": [
                "kllm_dsv4",
                "sybil_image",
                "sybil-image.tar",
                "dsv4_dataset",
                "strata-dsv41-engine",
                "models/DeepSeek-V4.1-Flash-engram",
                "models/Mia-DeepSeek-V4.1-Flash-EXL3-3.0bpw",
            ],
            "skipped_root_owned_0600": [
                "/data2/koi/models/DSV41-EXL3-3090-D010 (2.8 GiB, root:root mode 0600)"
            ],
            "preserved_untouched": [
                "/data2/koi/models/Qwen*",
                "/data/koi/h3/weights/MiniMax-H3",
            ],
        },
        "disk_usage": disk_status,
        "fixtures_manifest": "/data2/koi/worktrees/zipomni/benchmarks/fixtures/omni_prompts.json",
        "models": models_out,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(models_out)} models)")
    for k, v in models_out.items():
        w = v.get("vram_weights_gib", {})
        print(
            f"  {k:30s} complete={str(v['complete']):5s} disk={v['disk_size_gib']:6.2f}GiB "
            f"params={v.get('total_params_B', 0):6.3f}B "
            f"BF16={w.get('bf16', 0):6.2f}GiB ZipFloat={w.get('zipfloat_lossless', 0):6.2f}GiB "
            f"ZipTC={w.get('ziptc', 0):6.2f}GiB Hybrid={w.get('zipomni_hybrid', 0):6.2f}GiB"
        )


if __name__ == "__main__":
    main()
