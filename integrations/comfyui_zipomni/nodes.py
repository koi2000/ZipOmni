"""ComfyUI Nodes wrapping ZipOmni's unified SM89 multi-precision Tensor Core engines.

Nodes provided:
  1. ``ZipOmniModelPatcher``     — Zero-calibration in-place patcher for any ComfyUI ``MODEL``
                                   (Wan2.1/2.2, Flux, SD3.5, HunyuanVideo, etc.) supporting
                                   ``--profile {lossless, ultrafid, balanced, turbo}`` and
                                   optional Goldilocks / MagCache step caching.
  2. ``ZipOmniWanVideoGenerate`` — End-to-end 1G/2G ``Wan2.1-T2V-1.3B`` & ``Wan2.2-TI2V-5B``
                                   generator (20-NFE & 4-step distilled LoRA + Halo-4 VAE)
                                   returning native ComfyUI ``IMAGE`` batches ``[F, H, W, 3]``.
  3. ``ZipOmniMultimodalChat``   — Omni-modal Text+Image -> Text+Audio node backed by
                                   ``Qwen2.5-Omni`` + ``ZipDecodeGraph`` returning native
                                   ComfyUI ``STRING`` + ``AUDIO`` (``{"waveform", "sample_rate"}``).
"""
from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import torch


def _install_step_cache_if_supported(diffusion_model: torch.nn.Module, method: str, thresh: float) -> str:
    if method == "none":
        return "disabled"
    from zipomni.generation.step_cache import StepCacheConfig, install_step_cache

    try:
        install_step_cache(diffusion_model, StepCacheConfig(method=method, thresh=float(thresh), adaln_cache=True))
        return f"{method}(thresh={thresh})"
    except Exception as exc:
        return f"skipped({exc})"


class ZipOmniModelPatcher:
    """Apply ZipOmni zero-calibration multi-precision SM89 Tensor Core kernels to any ComfyUI MODEL."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "profile": (["balanced", "ultrafid", "lossless", "turbo"], {"default": "balanced"}),
                "step_cache": (["none", "goldilocks", "magcache"], {"default": "none"}),
                "cache_thresh": ("FLOAT", {"default": 0.14, "min": 0.02, "max": 0.40, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "zipomni_report")
    FUNCTION = "patch"
    CATEGORY = "ZipOmni/Acceleration"

    def patch(self, model: Any, profile: str, step_cache: str = "none", cache_thresh: float = 0.14):
        from zipomni.kernels.tc_dispatcher import dispatch_module

        m = model.clone() if hasattr(model, "clone") else model
        inner = getattr(m, "model", m)
        dit = getattr(inner, "diffusion_model", inner)

        # Resolve target CUDA device cleanly
        dev = None
        for p in dit.parameters():
            if p.is_cuda:
                dev = p.device
                break
        if dev is None and torch.cuda.is_available():
            dev = torch.device("cuda:0")

        rep = dispatch_module(dit, profile, modality="dit", stage_name="DIT_GEN", target_device=dev)
        rep["step_cache"] = _install_step_cache_if_supported(dit, step_cache, cache_thresh)
        return (m, json.dumps(rep, indent=2))


class ZipOmniWanVideoGenerate:
    """End-to-end 1x/2x RTX 4090 accelerated Wan2.1 / Wan2.2 video generation (20-NFE or 4-step LoRA)."""

    _ENGINE_CACHE: dict[tuple, Any] = {}

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model_family": (["wan21", "wan22"], {"default": "wan21"}),
                "model_path": ("STRING", {"default": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"}),
                "prompt": ("STRING", {"multiline": True, "default": "A cinematic sunset over snowy alpine mountains, 4k"}),
                "profile": (["balanced", "ultrafid", "lossless", "turbo"], {"default": "balanced"}),
                "num_gpus": ("INT", {"default": 1, "min": 1, "max": 2}),
                "num_steps": ("INT", {"default": 20, "min": 4, "max": 50}),
                "num_frames": ("INT", {"default": 81, "min": 17, "max": 121, "step": 4}),
                "height": ("INT", {"default": 480, "min": 256, "max": 1024, "step": 16}),
                "width": ("INT", {"default": 832, "min": 256, "max": 1280, "step": 16}),
                "guidance_scale": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 12.0, "step": 0.5}),
                "step_cache": (["none", "goldilocks", "magcache"], {"default": "goldilocks"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
            },
            "optional": {
                "lora_path": ("STRING", {"default": ""}),
                "lora_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("frames", "telemetry_json")
    FUNCTION = "generate"
    CATEGORY = "ZipOmni/Video"

    @torch.no_grad()
    def generate(
        self,
        model_family: str,
        model_path: str,
        prompt: str,
        profile: str,
        num_gpus: int,
        num_steps: int,
        num_frames: int,
        height: int,
        width: int,
        guidance_scale: float,
        step_cache: str,
        seed: int,
        lora_path: str = "",
        lora_scale: float = 1.0,
    ):
        from zipomni.generation.dit_runner import DiTConfig, WanDiTEngine

        is_distill = bool(lora_path.strip()) and num_steps <= 8
        cache_key = (model_family, model_path, profile, num_gpus, lora_path.strip(), round(lora_scale, 3), step_cache)
        engine = self._ENGINE_CACHE.get(cache_key)
        if engine is None:
            cfg = DiTConfig(
                model_path=model_path,
                profile=profile,
                num_gpus=min(num_gpus, max(1, torch.cuda.device_count())),
                step_cache_method="none" if is_distill else step_cache,
                lora_path=lora_path.strip() or None,
                lora_strength=lora_scale,
            )
            engine = WanDiTEngine(cfg).load()
            self._ENGINE_CACHE.clear()
            self._ENGINE_CACHE[cache_key] = engine

        frames_u8, meta = engine.generate(
            prompt,
            height=height,
            width=width,
            num_frames=num_frames,
            nfe=num_steps,
            guidance_scale=1.0 if is_distill else guidance_scale,
            seed=seed,
        )
        # ComfyUI IMAGE format: float32 tensor [F, H, W, 3] in [0.0, 1.0] on CPU
        frames_f32 = torch.from_numpy(np.ascontiguousarray(frames_u8)).float() / 255.0
        return (frames_f32, json.dumps(meta, indent=2, default=str))


class ZipOmniMultimodalChat:
    """Omni-modal Text + optional Image -> Text + 24 kHz Speech node (Qwen2.5-Omni + ZipDecodeGraph)."""

    _ADAPTER_CACHE: dict[tuple, Any] = {}

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model_path": ("STRING", {"default": "Qwen/Qwen2.5-Omni-7B"}),
                "prompt": ("STRING", {"multiline": True, "default": "Describe what you see concisely."}),
                "profile": (["ultrafid", "balanced", "bf16"], {"default": "ultrafid"}),
                "max_new_tokens": ("INT", {"default": 64, "min": 8, "max": 512}),
                "return_audio": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
            },
            "optional": {
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING", "AUDIO", "STRING")
    RETURN_NAMES = ("text", "audio", "metrics_json")
    FUNCTION = "chat"
    CATEGORY = "ZipOmni/Omni"

    @torch.no_grad()
    def chat(
        self,
        model_path: str,
        prompt: str,
        profile: str,
        max_new_tokens: int,
        return_audio: bool,
        seed: int,
        image: torch.Tensor | None = None,
    ):
        from PIL import Image as PILImage
        from zipomni.adapters.qwen_omni import SAMPLE_RATE, QwenOmniAdapter

        key = (model_path, profile, return_audio)
        ad = self._ADAPTER_CACHE.get(key)
        if ad is None:
            ad = QwenOmniAdapter(model_path, placement="single", enable_talker=return_audio).load()
            if profile != "bf16":
                ad.apply_precision(profile)
            self._ADAPTER_CACHE.clear()
            self._ADAPTER_CACHE[key] = ad

        imgs = ()
        if image is not None:
            arr = (image[0].detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
            imgs = (PILImage.fromarray(arr),)

        inp = ad.prepare(prompt, images=imgs, audio_output=return_audio)
        out = ad.generate_sequential(
            inp, max_new_tokens=max_new_tokens, greedy=True, seed=seed, return_audio=return_audio,
        )
        wav = out.waveform if (out.waveform is not None and out.waveform.numel() > 0) else torch.zeros(1)
        # ComfyUI AUDIO format: {"waveform": [B=1, C=1, T], "sample_rate": int}
        audio_out = {"waveform": wav.detach().cpu().float().reshape(1, 1, -1), "sample_rate": SAMPLE_RATE}
        return (out.text or "", audio_out, json.dumps(out.metrics, indent=2, default=str))


NODE_CLASS_MAPPINGS = {
    "ZipOmniModelPatcher": ZipOmniModelPatcher,
    "ZipOmniWanVideoGenerate": ZipOmniWanVideoGenerate,
    "ZipOmniMultimodalChat": ZipOmniMultimodalChat,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZipOmniModelPatcher": "ZipOmni Multi-Precision TC Patcher",
    "ZipOmniWanVideoGenerate": "ZipOmni Wan2.1/2.2 Video Generator",
    "ZipOmniMultimodalChat": "ZipOmni Multimodal Audio+Text Chat",
}
