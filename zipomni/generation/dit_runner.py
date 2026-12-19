"""Unified ZipOmni Video-DiT Engine (Regular 20–50 Step + 4-Step Distilled Track).

Unifies every Phase 1 & Phase 2 component behind one clean, reproducible runner:
  * Unified multi-precision TC dispatcher (``--profile {lossless, ultrafid, balanced, turbo}``)
  * Zero-overhead load-time LoRA fusion (100% key coverage, <1e-6 FP32 diff) for 4-step
    distilled models (CausVid / Wan2.2 Turbo) with HARD ``0-Skip`` guard
  * Fair cross-step residual cache comparator (``none`` / ``goldilocks`` / ``magcache`` /
    ``taylorseer``) + bit-exact ``AdaLN Cache``
  * Fast UMT5-XXL Text Encoder (active-token trimming + ZipScale-FP8/ZipFloat/BF16 resident
    or zero-D2H drop + skip negative prompt when CFG=1.0)
  * 2-GPU CFG-Parallel (regular CFG > 1.0) & 2-GPU Halo-4 FP32 VAE (51–53 dB PSNR, ~1.9x!)
"""
from __future__ import annotations

import gc
import statistics
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from zipomni.adapters.dit_video import _ZipWanAttnProcessor, load_wan_transformer
from zipomni.config import ZipOmniConfig
from zipomni.generation.halo_vae import DualGPUHaloVAEDecoder
from zipomni.generation.lora_fusion import fuse_wan_lora
from zipomni.generation.step_cache import StepCacheConfig, WanStepCacheWrapper
from zipomni.generation.text_encoder_accel import FastUMT5TextEncoder
from zipomni.kernels.tc_dispatcher import UnifiedTCAttention, dispatch_module


@dataclass
class DiTConfig:
    model_path: str
    profile: str = "balanced"            # "bf16" | "lossless" | "ultrafid" | "balanced" | "turbo"
    num_gpus: int = 1                    # 1 or 2
    primary_device: str = "cuda:0"       # target primary GPU when num_gpus == 1 (e.g. "cuda:1" for disagg serving)
    lora_path: str | None = None         # non-None activates Track B (step-distilled, hard 0-skip!)
    lora_strength: float = 1.0
    flow_shift: float | None = None
    # Attention override (None -> profile default)
    attn_mode: str | None = None
    # Cross-step cache (regular DiT ONLY; auto-forced to "none" if lora_path is set!)
    step_cache_method: str = "none"      # "none" | "goldilocks" | "magcache" | "taylorseer"
    step_cache_thresh: float = 0.14
    step_cache_warmup: int = 3
    step_cache_tail: int = 2
    adaln_cache: bool = True
    # Text encoder & VAE
    te_mode: str = "zipscale_fp8"        # "bf16" | "zipfloat" | "zipscale_fp16" | "zipscale_fp8" | "cpu_bf16"
    te_keep_resident: bool = True
    te_trim_padding: bool = True
    vae_halo_lat: int = 4                # 2-GPU Halo-4 FP32 VAE overlap
    vae_keep_resident: bool = False      # keep VAE on GPU when VRAM allows (e.g. Wan2.1)
    vae_disable_tiling_1g: bool = False  # allow non-tiled 1G FP32 VAE if VRAM permits
    vae_force_tiling: bool = False       # force tiled 1G VAE (ideal for co-located multi-model 24 GiB)


class WanDiTEngine:
    """End-to-end ZipOmni Video-DiT engine supporting 1G & 2G, regular & 4-step distilled."""

    def __init__(self, cfg: DiTConfig):
        self.cfg = cfg
        self.is_distilled = cfg.lora_path is not None
        self.device0 = torch.device(cfg.primary_device)
        self.device1 = torch.device("cuda:1") if (cfg.num_gpus >= 2 and torch.cuda.device_count() >= 2) else None
        self.pipe = None
        self.transformer0 = None
        self.transformer1 = None
        self.fast_te: FastUMT5TextEncoder | None = None
        self.halo_vae: DualGPUHaloVAEDecoder | None = None
        self.attn_fn: UnifiedTCAttention | None = None
        self.meta: dict[str, Any] = {}

    def _resolve_profile_policies(self):
        p = self.cfg.profile.strip().lower()
        if p == "bf16":
            return None, "sdpa"
        zcfg = ZipOmniConfig.from_profile(p)
        dit_pol = zcfg.precision_for("DIT_GEN")
        attn_mode = self.cfg.attn_mode or dit_pol.attn_mode
        return dit_pol, attn_mode

    def _patch_attn(self, tr: torch.nn.Module, attn_fn: UnifiedTCAttention) -> int:
        from diffusers.models.transformers.transformer_wan import WanAttention

        n = 0
        for m in tr.modules():
            if isinstance(m, WanAttention) and not m.is_cross_attention:
                m.set_processor(_ZipWanAttnProcessor(attn_fn, m.processor))
                n += 1
        return n

    def load(self) -> "WanDiTEngine":
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline

        t0 = time.perf_counter()
        vae0 = AutoencoderKLWan.from_pretrained(self.cfg.model_path, subfolder="vae", torch_dtype=torch.float32)
        tr0 = load_wan_transformer(self.cfg.model_path, dtype=torch.bfloat16)
        pipe = WanPipeline.from_pretrained(
            self.cfg.model_path, vae=vae0, transformer=tr0, torch_dtype=torch.bfloat16
        )
        if self.cfg.flow_shift is not None:
            pipe.scheduler = UniPCMultistepScheduler.from_config(
                pipe.scheduler.config, flow_shift=self.cfg.flow_shift
            )
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe

        # 1. Fuse distilled LoRA BEFORE multi-precision TC packing (0 ms runtime LoRA overhead!)
        if self.cfg.lora_path:
            self.meta["lora_fuse"] = fuse_wan_lora(tr0, self.cfg.lora_path, strength=self.cfg.lora_strength)

        # 2. Dispatch DiT transformer onto GPU 0 with unified unified TC dispatcher
        dit_pol, attn_mode = self._resolve_profile_policies()
        tr0.to(self.device0)
        if dit_pol is not None:
            self.meta["dit_dispatch_gpu0"] = dispatch_module(
                tr0, dit_pol, modality="dit", target_device=self.device0
            )
        self.attn_fn = UnifiedTCAttention(mode=attn_mode, causal=False, min_seq=256)
        if attn_mode != "sdpa":
            self.meta["attn_patched_gpu0"] = self._patch_attn(tr0, self.attn_fn)
        self.transformer0 = tr0

        # 3. Secondary GPU setup (2-GPU mode): CFG-Parallel DiT replica (if regular) + Halo-4 VAE + Resident TE
        if self.device1 is not None:
            # For regular multi-step DiT (CFG > 1.0), keep a 2nd DiT replica on GPU 1 for CFG-Parallel!
            if not self.is_distilled:
                tr1 = load_wan_transformer(self.cfg.model_path, dtype=torch.bfloat16)
                tr1.to(self.device1)
                if dit_pol is not None:
                    self.meta["dit_dispatch_gpu1"] = dispatch_module(
                        tr1, dit_pol, modality="dit", target_device=self.device1
                    )
                if attn_mode != "sdpa":
                    self.meta["attn_patched_gpu1"] = self._patch_attn(tr1, self.attn_fn)
                self.transformer1 = tr1

            # Dual-GPU Halo-4 FP32 VAE
            self.halo_vae = DualGPUHaloVAEDecoder(
                self.cfg.model_path,
                halo_lat=self.cfg.vae_halo_lat,
                devices=(str(self.device0), str(self.device1)),
                dtype=torch.float32,
                keep_resident=self.cfg.vae_keep_resident,
            ).load(existing_vae0=vae0)
            self.meta["halo_vae"] = {"enabled": True, "halo_lat": self.cfg.vae_halo_lat}
        else:
            if self.cfg.vae_keep_resident:
                vae0.to(self.device0)
            else:
                vae0.to("cpu")

        # 4. Accelerated UMT5-XXL Text Encoder (place on GPU 1 in 2G mode if space permits, else GPU 0)
        te_dev = str(self.device1) if (self.device1 is not None and self.is_distilled) else str(self.device0)
        self.fast_te = FastUMT5TextEncoder(
            pipe.text_encoder,
            pipe.tokenizer,
            device=te_dev,
            mode=self.cfg.te_mode,
            keep_resident=self.cfg.te_keep_resident,
            trim_padding=self.cfg.te_trim_padding,
        )
        self.meta["text_encoder"] = self.fast_te.prepare()
        self.meta["cold_load_s"] = round(time.perf_counter() - t0, 3)
        torch.cuda.empty_cache()
        return self

    @torch.no_grad()
    def encode_text(self, prompt: str, negative_prompt: str = "", *, guidance_scale: float = 5.0):
        need_neg = guidance_scale > 1.0
        return self.fast_te.encode(
            prompt, negative_prompt, out_device=self.device0, need_negative=need_neg
        )

    @torch.no_grad()
    def denoise(
        self,
        pe: torch.Tensor,
        npe: torch.Tensor | None,
        *,
        height: int,
        width: int,
        num_frames: int,
        nfe: int,
        guidance_scale: float,
        seed: int,
        step_times: list[float] | None = None,
        step_callback: Any = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        pipe = self.pipe
        tr0 = self.transformer0
        tr1 = self.transformer1
        do_cfg = (guidance_scale > 1.0) and (npe is not None)
        use_cfg_p = do_cfg and (tr1 is not None)

        gen = torch.Generator(device=self.device0).manual_seed(seed)
        pipe.scheduler.set_timesteps(nfe, device=self.device0)
        timesteps = pipe.scheduler.timesteps
        latents = pipe.prepare_latents(
            1, tr0.config.in_channels, height, width, num_frames, torch.float32, self.device0, gen, None
        )
        expand_ts = bool(getattr(pipe.config, "expand_timesteps", False))
        p_sz = tr0.config.patch_size
        seq_len = (latents.shape[2] // p_sz[0]) * (latents.shape[3] // p_sz[1]) * (latents.shape[4] // p_sz[2])

        # Step cache wrapper (STRICTLY forced to 0-skip when is_distilled=True!)
        sc_cfg = StepCacheConfig(
            method="none" if self.is_distilled else self.cfg.step_cache_method,
            thresh=self.cfg.step_cache_thresh,
            warmup_steps=self.cfg.step_cache_warmup,
            tail_steps=self.cfg.step_cache_tail,
            adaln_cache=self.cfg.adaln_cache,
            is_distilled=self.is_distilled,
        )
        wrap0 = WanStepCacheWrapper(tr0, sc_cfg, total_steps=nfe)
        wrap1 = WanStepCacheWrapper(tr1, sc_cfg, total_steps=nfe) if use_cfg_p else None
        npe_1 = npe.to(self.device1) if use_cfg_p else npe

        for t in timesteps:
            ts = time.perf_counter()
            x = latents.to(torch.bfloat16)
            tt = t.expand(x.shape[0], seq_len) if expand_ts else t.expand(x.shape[0])

            if use_cfg_p:
                out_u: dict[str, torch.Tensor] = {}
                err_u: list[BaseException] = []

                def _uncond():
                    try:
                        with torch.no_grad(), torch.cuda.device(self.device1):
                            o = wrap1.forward(
                                x.to(self.device1), tt.to(self.device1), npe_1, branch="uncond"
                            )
                            out_u["u"] = o.to(self.device0)
                    except BaseException as e:  # noqa: BLE001
                        err_u.append(e)

                th = threading.Thread(target=_uncond)
                th.start()
                noise_c = wrap0.forward(x, tt, pe, branch="cond")
                th.join()
                if err_u:
                    raise err_u[0]
                noise = out_u["u"] + guidance_scale * (noise_c - out_u["u"])
            else:
                noise_c = wrap0.forward(x, tt, pe, branch="cond")
                if do_cfg:
                    noise_u = wrap0.forward(x, tt, npe, branch="uncond")
                    noise = noise_u + guidance_scale * (noise_c - noise_u)
                else:
                    noise = noise_c

            latents = pipe.scheduler.step(noise, t, latents, return_dict=False)[0]
            if step_times is not None:
                torch.cuda.synchronize(self.device0)
                step_times.append(time.perf_counter() - ts)
            if step_callback is not None:
                step_callback()

        cache_stats = wrap0.stats()
        if wrap1 is not None:
            s1 = wrap1.stats()
            cache_stats["gpu1_computed"] = s1["computed_forwards"]
            cache_stats["gpu1_skipped"] = s1["skipped_forwards"]
        return latents, {"seq_len": seq_len, "step_cache": cache_stats}

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> np.ndarray:
        sf = int(getattr(self.pipe, "vae_scale_factor_spatial", 8))
        tf = int(getattr(self.pipe, "vae_scale_factor_temporal", 4))
        if self.halo_vae is not None:
            return self.halo_vae.decode_uint8(latents, vae_scale_spatial=sf, vae_scale_temporal=tf)

        vae = self.pipe.vae
        moved = False
        if not self.cfg.vae_keep_resident:
            torch.cuda.empty_cache()
            vae.to(self.device0)
            moved = True
        free_b, _ = torch.cuda.mem_get_info(self.device0)
        low_headroom = (free_b / (1 << 30)) < 7.0
        need_tile = self.cfg.vae_force_tiling or (
            (not self.cfg.vae_disable_tiling_1g)
            and ((latents.shape[-2] * sf * latents.shape[-1] * sf > 480 * 832) or low_headroom)
        )
        if need_tile and hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
        elif hasattr(vae, "disable_tiling"):
            vae.disable_tiling()
        try:
            z = latents.to(device=self.device0, dtype=vae.dtype)
            mean = torch.tensor(vae.config.latents_mean, device=z.device, dtype=z.dtype).view(
                1, vae.config.z_dim, 1, 1, 1
            )
            inv_std = 1.0 / torch.tensor(vae.config.latents_std, device=z.device, dtype=z.dtype).view(
                1, vae.config.z_dim, 1, 1, 1
            )
            z = z / inv_std + mean
            video = vae.decode(z, return_dict=False)[0]
            v = (video[0].float() / 2.0 + 0.5).clamp(0.0, 1.0).permute(1, 2, 3, 0)
            return (v * 255.0).round().to(torch.uint8).cpu().numpy()
        finally:
            if moved:
                vae.to("cpu")
                torch.cuda.empty_cache()

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        *,
        negative_prompt: str = "",
        height: int = 480,
        width: int = 832,
        num_frames: int = 81,
        nfe: int | None = None,
        guidance_scale: float | None = None,
        seed: int = 42,
        step_callback: Any = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """High-level end-to-end TextEnc -> Denoise -> VAE helper returning ``(frames_u8, meta)``."""
        steps = int(nfe if nfe is not None else (4 if self.is_distilled else 20))
        cfg_scale = float(guidance_scale if guidance_scale is not None else (1.0 if self.is_distilled else 5.0))
        step_times: list[float] = []
        with torch.cuda.device(self.device0):
            t0 = time.perf_counter()
            pe, npe = self.encode_text(prompt, negative_prompt, guidance_scale=cfg_scale)
            torch.cuda.synchronize(self.device0)
            te_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            latents, dmeta = self.denoise(
                pe, npe, height=height, width=width, num_frames=num_frames,
                nfe=steps, guidance_scale=cfg_scale, seed=seed,
                step_times=step_times, step_callback=step_callback,
            )
            torch.cuda.synchronize(self.device0)
            dit_s = time.perf_counter() - t1

            t2 = time.perf_counter()
            frames = self.decode(latents)
            torch.cuda.synchronize(self.device0)
            vae_s = time.perf_counter() - t2
        return frames, {
            "stage_s": {"TEXT_ENCODER": round(te_s, 3), "DIT_GEN": round(dit_s, 3), "VAE_DECODE": round(vae_s, 3)},
            "total_s": round(te_s + dit_s + vae_s, 3),
            "step_ms_median": round(statistics.median(step_times) * 1000.0, 2) if step_times else 0.0,
            **dmeta,
        }

    def unload(self) -> None:
        self.pipe = None
        self.transformer0 = None
        self.transformer1 = None
        self.fast_te = None
        self.halo_vae = None
        gc.collect()
        torch.cuda.empty_cache()
