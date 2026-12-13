"""General Video-DiT adapter (Wan2.1-T2V via diffusers) for ZipOmni.

Stage decomposition (a 3-node StageDAG, identical in shape to any T2V DiT):

    TEXT_ENCODER (umT5-XXL encoder, run once per request, cond + uncond)
        -> DIT_GEN   (WanTransformer3DModel x NFE, x2 forwards/step with CFG)
        -> VAE_DECODE (AutoencoderKLWan, causal 3D conv decoder)

The adapter owns its own denoising loop (a line-by-line re-implementation of
`diffusers.WanPipeline.__call__` for Wan2.1: no boundary_ratio / expand_timesteps)
so that it can (a) time every step, (b) run the conditional and unconditional
CFG branches on two GPUs (CFG-parallel), and (c) swap the attention kernel.
`verify_against_pipeline()` checks bit-equality with `WanPipeline.__call__`.

Precision modes
---------------
* ``bf16``     : diffusers baseline (BF16 transformer + text encoder, FP32 VAE,
                 PyTorch SDPA attention).
* ``zipomni``  : ``zipomni.kernels.zip_linear.zipify_module(transformer, policy)``
                 on the DiT linears + ``ZipAttention`` for DiT self-attention
                 when those kernels are importable (owned by kernel-arch). Each
                 hook reports whether it was actually applied in
                 ``adapter.applied`` -- if a kernel is missing the run is
                 labelled accordingly, never silently relabelled.

Model-agnostic hooks: ``linear_hook`` / ``attention_hook`` take any callable, so
the same adapter serves any diffusers DiT whose attention modules expose a
``processor`` (Wan, HunyuanVideo, CogVideoX, LTX ...).
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch

DEFAULT_MODEL = os.environ.get("ZIPOMNI_WAN_PATH", "/data2/koi/omni_models/Wan2.1-T2V-1.3B-Diffusers")
STAGES = ("TEXT_ENCODER", "DIT_GEN", "VAE_DECODE")
MODES = ("bf16", "zipomni")


def _prompt_clean(text: str) -> str:
    """Same as diffusers' `prompt_clean`; `ftfy.fix_text` is skipped (ftfy is not
    installed in the venv, and diffusers itself skips it in that case)."""
    import html
    import re
    text = html.unescape(html.unescape(text)).strip()
    return re.sub(r"\s+", " ", text).strip()


def load_wan_transformer(model_path: str, dtype: torch.dtype = torch.bfloat16):
    """Load ``WanTransformer3DModel`` with diffusers' exact mixed-precision rule.

    diffusers requires ``low_cpu_mem_usage=True`` (=> ``accelerate``) to honour
    ``_keep_in_fp32_modules``; accelerate is not installed in the venv (and must
    not be pip-installed there). We therefore load in FP32 with the class
    attribute temporarily cleared (in-process only) and then apply the same rule
    as ``diffusers.models.model_loading_utils.load_model_dict_into_meta``: a
    floating tensor stays FP32 iff one of its dotted-name components is in
    ``_keep_in_fp32_modules``; every other floating tensor is cast to ``dtype``.
    """
    from diffusers import WanTransformer3DModel
    cls = WanTransformer3DModel
    keep = list(cls._keep_in_fp32_modules or [])
    saved = cls._keep_in_fp32_modules
    cls._keep_in_fp32_modules = None
    try:
        tr = cls.from_pretrained(model_path, subfolder="transformer", torch_dtype=torch.float32)
    finally:
        cls._keep_in_fp32_modules = saved
    n32 = 0
    for name, t in list(tr.named_parameters()) + list(tr.named_buffers()):
        if not torch.is_floating_point(t):
            continue
        if any(k in name.split(".") for k in keep):
            n32 += t.numel()
        else:
            t.data = t.data.to(dtype)
    tr._zipomni_fp32_numel = n32
    return tr


@dataclass
class GenResult:
    frames: np.ndarray                      # uint8 [F, H, W, 3]
    stage_s: dict[str, float]               # wall-clock per stage (synchronised)
    step_s: list[float]                     # per denoising step
    latents_shape: tuple
    seq_len: int                            # DiT tokens per forward
    extra: dict[str, Any] = field(default_factory=dict)


class _ZipWanAttnProcessor:
    """Wan self-attention processor with a pluggable attention kernel.

    ``attn_fn(q, k, v) -> o`` with q/k/v in [B, S, H, D] layout (diffusers
    dispatch layout), BF16. Cross-attention (attn2, S_kv=512 text tokens) and
    I2V image branches fall back to the stock processor.
    """

    def __init__(self, attn_fn: Callable, fallback):
        self.attn_fn = attn_fn
        self.fallback = fallback

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        if encoder_hidden_states is not None or attn.add_k_proj is not None or attention_mask is not None:
            return self.fallback(attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb)
        from diffusers.models.transformers.transformer_wan import _get_qkv_projections
        q, k, v = _get_qkv_projections(attn, hidden_states, None)
        q = attn.norm_q(q).unflatten(2, (attn.heads, -1))
        k = attn.norm_k(k).unflatten(2, (attn.heads, -1))
        v = v.unflatten(2, (attn.heads, -1))
        if rotary_emb is not None:
            cos, sin = rotary_emb

            def rope(x):
                x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
                c, s = cos[..., 0::2], sin[..., 1::2]
                out = torch.empty_like(x)
                out[..., 0::2] = x1 * c - x2 * s
                out[..., 1::2] = x1 * s + x2 * c
                return out.type_as(x)

            q, k = rope(q), rope(k)
        o = self.attn_fn(q, k, v).flatten(2, 3).type_as(q)
        o = attn.to_out[0](o)
        return attn.to_out[1](o)


class WanDiTAdapter:
    """Wan2.1 T2V adapter. Create with :func:`load`."""

    def __init__(self, model_path: str = DEFAULT_MODEL, mode: str = "bf16", device: str = "cuda:0",
                 policy: Any = None, cfg_parallel: bool = False, cfg_device: str = "cuda:1",
                 text_encoder_device: str | None = None, vae_dtype: torch.dtype = torch.float32,
                 flow_shift: float | None = None):
        assert mode in MODES, f"mode must be one of {MODES}"
        self.model_path = model_path
        self.mode = mode
        self.device = torch.device(device)
        self.policy = policy
        self.cfg_parallel = cfg_parallel
        self.cfg_device = torch.device(cfg_device)
        self.te_device = torch.device(text_encoder_device or device)
        self.vae_dtype = vae_dtype
        self.flow_shift = flow_shift
        self.applied: dict[str, Any] = {"zip_linear": False, "zip_attention": False, "cfg_parallel": False}
        self.pipe = None
        self.transformer_uncond = None

    # ------------------------------------------------------------------ load
    def load(self) -> "WanDiTAdapter":
        from diffusers import AutoencoderKLWan, WanPipeline
        t0 = time.perf_counter()
        vae = AutoencoderKLWan.from_pretrained(self.model_path, subfolder="vae", torch_dtype=self.vae_dtype)
        transformer = load_wan_transformer(self.model_path, dtype=torch.bfloat16)
        pipe = WanPipeline.from_pretrained(
            self.model_path, vae=vae, transformer=transformer, torch_dtype=torch.bfloat16
        )
        if self.flow_shift is not None:
            from diffusers import UniPCMultistepScheduler
            pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=self.flow_shift)
        pipe.text_encoder.to(dtype=torch.bfloat16, device="cpu")
        pipe.transformer.to(self.device)
        pipe.vae.to("cpu")
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        if self.mode == "zipomni":
            self._apply_zipomni()
        if self.cfg_parallel:
            self._setup_cfg_parallel()
        self.load_s = time.perf_counter() - t0
        return self

    @property
    def transformer(self):
        return self.pipe.transformer

    def linear_hook(self, fn: Callable[[torch.nn.Module], Any], module: torch.nn.Module | None = None):
        """Apply a module-level transform (e.g. ZipLinear swap) to the DiT."""
        return fn(module if module is not None else self.transformer)

    def attention_hook(self, attn_fn: Callable, module: torch.nn.Module | None = None) -> int:
        """Route DiT self-attention through ``attn_fn(q,k,v)`` ([B,S,H,D]). Returns #modules patched."""
        from diffusers.models.transformers.transformer_wan import WanAttention
        n = 0
        for m in (module if module is not None else self.transformer).modules():
            if isinstance(m, WanAttention) and not m.is_cross_attention:
                m.set_processor(_ZipWanAttnProcessor(attn_fn, m.processor))
                n += 1
        return n

    def _apply_zipomni(self):
        # ZipLinear (kernel-arch). Import lazily so the adapter works before it lands.
        try:
            from zipomni.kernels.zip_linear import zipify_module  # type: ignore
            kw = {} if self.policy is None else {"policy": self.policy}
            rep = zipify_module(self.transformer, **kw)
            self.applied["zip_linear"] = True
            self.applied["zip_linear_report"] = rep if isinstance(rep, (dict, list, str, int)) else str(rep)
        except ImportError as e:
            self.applied["zip_linear"] = False
            self.applied["zip_linear_error"] = f"ImportError: {e}"
        # ZipAttention (kernel-arch)
        try:
            from zipomni.kernels import zip_attn as za  # type: ignore
            fn = getattr(za, "zip_attention_bshd", None) or getattr(za, "zip_attention", None)
            if fn is None and hasattr(za, "ZipAttention"):
                fn = za.ZipAttention()
            if fn is None:
                raise ImportError("no zip_attention callable exported")
            self._attn_fn = fn
            self.applied["zip_attention"] = self.attention_hook(fn)
        except ImportError as e:
            self.applied["zip_attention"] = False
            self.applied["zip_attention_error"] = f"ImportError: {e}"

    def _setup_cfg_parallel(self):
        if torch.cuda.device_count() < 2:
            self.applied["cfg_parallel_error"] = "needs 2 GPUs"
            return
        # Load a second DiT replica straight from disk (avoids a deep copy of
        # possibly-patched modules), then apply the same precision transform.
        tr = load_wan_transformer(self.model_path, dtype=torch.bfloat16).to(self.cfg_device)
        if self.mode == "zipomni" and self.applied.get("zip_linear"):
            from zipomni.kernels.zip_linear import zipify_module  # type: ignore
            zipify_module(tr, **({} if self.policy is None else {"policy": self.policy}))
        if self.mode == "zipomni" and self.applied.get("zip_attention"):
            self.attention_hook(self._attn_fn, tr)
        self.transformer_uncond = tr
        self.applied["cfg_parallel"] = True

    # ----------------------------------------------------------------- stages
    @torch.no_grad()
    def encode_text(self, prompt: str, negative_prompt: str = "", max_sequence_length: int = 512):
        pipe = self.pipe
        pipe.text_encoder.to(self.te_device)
        try:
            prompts = [_prompt_clean(prompt), _prompt_clean(negative_prompt)]
            ti = pipe.tokenizer(prompts, padding="max_length", max_length=max_sequence_length, truncation=True,
                                add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
            ids, mask = ti.input_ids.to(self.te_device), ti.attention_mask.to(self.te_device)
            seq_lens = mask.gt(0).sum(dim=1).long()
            emb = pipe.text_encoder(ids, mask).last_hidden_state.to(torch.bfloat16)
            emb = torch.stack([torch.cat([u[:v], u.new_zeros(max_sequence_length - int(v), u.size(1))])
                               for u, v in zip(emb, seq_lens)])
            pe, npe = emb[0:1].to(self.device), emb[1:2].to(self.device)
        finally:
            pipe.text_encoder.to("cpu")
            torch.cuda.empty_cache()
        return pe, npe

    @torch.no_grad()
    def denoise(self, pe, npe, height=480, width=832, num_frames=81, nfe=50, guidance_scale=5.0, seed=42,
                step_times: list | None = None):
        pipe = self.pipe
        tr = self.transformer
        gen = torch.Generator(device=self.device).manual_seed(seed)
        pipe.scheduler.set_timesteps(nfe, device=self.device)
        timesteps = pipe.scheduler.timesteps
        latents = pipe.prepare_latents(1, tr.config.in_channels, height, width, num_frames, torch.float32,
                                       self.device, gen, None)
        do_cfg = guidance_scale > 1.0
        expand_ts = bool(getattr(pipe.config, "expand_timesteps", False))
        p_sz = tr.config.patch_size
        seq_len = (latents.shape[2] // p_sz[0]) * (latents.shape[3] // p_sz[1]) * (latents.shape[4] // p_sz[2])
        npe_u = npe.to(self.cfg_device) if (do_cfg and self.transformer_uncond is not None) else npe
        for t in timesteps:
            ts = time.perf_counter()
            x = latents.to(torch.bfloat16)
            tt = t.expand(x.shape[0], seq_len) if expand_ts else t.expand(x.shape[0])
            if do_cfg and self.transformer_uncond is not None:
                out = {}

                def _uncond():
                    with torch.no_grad(), torch.cuda.device(self.cfg_device):
                        o = self.transformer_uncond(hidden_states=x.to(self.cfg_device),
                                                    timestep=tt.to(self.cfg_device), encoder_hidden_states=npe_u,
                                                    return_dict=False)[0]
                        out["u"] = o.to(self.device)
                th = threading.Thread(target=_uncond)
                th.start()
                with tr.cache_context("cond"):
                    noise = tr(hidden_states=x, timestep=tt, encoder_hidden_states=pe, return_dict=False)[0]
                th.join()
                if "u" not in out:
                    raise RuntimeError("CFG-parallel unconditional thread failed on secondary GPU")
                noise = out["u"] + guidance_scale * (noise - out["u"])
            else:
                with tr.cache_context("cond"):
                    noise = tr(hidden_states=x, timestep=tt, encoder_hidden_states=pe, return_dict=False)[0]
                if do_cfg:
                    with tr.cache_context("uncond"):
                        nu = tr(hidden_states=x, timestep=tt, encoder_hidden_states=npe, return_dict=False)[0]
                    noise = nu + guidance_scale * (noise - nu)
            latents = pipe.scheduler.step(noise, t, latents, return_dict=False)[0]
            if step_times is not None:
                torch.cuda.synchronize(self.device)
                step_times.append(time.perf_counter() - ts)
        return latents

    @torch.no_grad()
    def decode(self, latents) -> np.ndarray:
        vae = self.pipe.vae
        # For 720p+ latent grids (e.g. Wan2.2-TI2V-5B 704x1280), enable VAE tiling identically for
        # BF16 and ZipOmni so FP32 VAE decode fits cleanly alongside the 9.3 GiB BF16 DiT on 24 GiB.
        sf = int(getattr(self.pipe, "vae_scale_factor_spatial", 8))
        if latents.shape[-2] * sf * latents.shape[-1] * sf > 480 * 832 and hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
        vae.to(self.device)
        try:
            z = latents.to(vae.dtype)
            mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(z.device, z.dtype)
            inv_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(z.device, z.dtype)
            z = z / inv_std + mean
            video = vae.decode(z, return_dict=False)[0]            # [1, 3, F, H, W] in [-1, 1]
            # Same as VideoProcessor.postprocess_video(output_type="np") followed by uint8 quantisation
            v = (video[0].float() / 2 + 0.5).clamp(0, 1).permute(1, 2, 3, 0)  # F,H,W,3
            return (v * 255).round().to(torch.uint8).cpu().numpy()
        finally:
            vae.to("cpu")
            torch.cuda.empty_cache()

    # ------------------------------------------------------------- end-to-end
    def generate(self, prompt: str, negative_prompt: str = "", height=480, width=832, num_frames=81, nfe=50,
                 guidance_scale=5.0, seed=42, timer=None) -> GenResult:
        from contextlib import nullcontext
        stage = (lambda n: timer.stage(n)) if timer is not None else (lambda n: nullcontext())
        stage_s: dict[str, float] = {}
        steps: list[float] = []

        def _sync():
            for i in range(torch.cuda.device_count()):
                torch.cuda.synchronize(i)

        _sync(); t = time.perf_counter()
        with stage("TEXT_ENCODER"):
            pe, npe = self.encode_text(prompt, negative_prompt)
        _sync(); stage_s["TEXT_ENCODER"] = time.perf_counter() - t; t = time.perf_counter()
        with stage("DIT_GEN"):
            lat = self.denoise(pe, npe, height, width, num_frames, nfe, guidance_scale, seed, steps)
        _sync(); stage_s["DIT_GEN"] = time.perf_counter() - t; t = time.perf_counter()
        with stage("VAE_DECODE"):
            frames = self.decode(lat)
        _sync(); stage_s["VAE_DECODE"] = time.perf_counter() - t
        p = self.transformer.config.patch_size
        seq = (lat.shape[2] // p[0]) * (lat.shape[3] // p[1]) * (lat.shape[4] // p[2])
        return GenResult(frames=frames, stage_s=stage_s, step_s=steps, latents_shape=tuple(lat.shape), seq_len=seq)

    # ------------------------------------------------------------ validation
    @torch.no_grad()
    def verify_against_pipeline(self, prompt: str, negative_prompt: str = "", height=480, width=832,
                                num_frames=9, nfe=2, guidance_scale=5.0, seed=0) -> dict:
        """Check the custom loop reproduces `WanPipeline.__call__` (latent output)."""
        pe, npe = self.encode_text(prompt, negative_prompt)
        ours = self.denoise(pe, npe, height, width, num_frames, nfe, guidance_scale, seed)
        te = self.pipe.text_encoder
        self.pipe.text_encoder = None
        self.pipe.vae.to(self.device)
        try:
            gen = torch.Generator(device=self.device).manual_seed(seed)
            ref = self.pipe(prompt_embeds=pe, negative_prompt_embeds=npe, height=height, width=width,
                            num_frames=num_frames, num_inference_steps=nfe, guidance_scale=guidance_scale,
                            generator=gen, output_type="latent", return_dict=False)[0]
        finally:
            self.pipe.text_encoder = te
            self.pipe.vae.to("cpu")
            torch.cuda.empty_cache()
        d = (ours.float() - ref.float()).abs()
        return {"bit_equal": bool(torch.equal(ours, ref)), "max_abs_diff": float(d.max()),
                "mean_abs_diff": float(d.mean())}


def load(mode: str = "bf16", device: str = "cuda:0", **kw) -> WanDiTAdapter:
    """Load Wan2.1-T2V-1.3B (diffusers format) in the given precision mode."""
    return WanDiTAdapter(mode=mode, device=device, **kw).load()
