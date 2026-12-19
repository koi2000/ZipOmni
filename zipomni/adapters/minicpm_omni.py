"""Second-vendor Omni adapter: OpenBMB MiniCPM-o-2.6 (SigLIP Vision + Whisper Audio + Qwen2-7.6B LLM).

Decomposes MiniCPM-o-2.6 into the same ZipOmni StageDAG abstraction:
  [ENCODER: SigLIP vpm + resampler + Whisper-Medium apm]
      -> [THINKER: Qwen2-7.6B llm (single GPU or 2-GPU Layer-PP via LayerSplit)]

Note: ``init_tts=False`` is used when optional ``vocos``/``vector_quantize_pytorch``
packages are absent in the environment (keeping the venv strictly unmodified); the
multimodal vision+audio+text omni understanding + text generation pipeline runs natively.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

from zipomni.adapters.qwen_omni import (
    LayerSplit,
    OmniOutput,
    StageProbe,
    _load_audio_16k,
    _move_back_hook,
    _pct,
)


class MiniCPMOmniAdapter:
    """ZipOmni adapter for ``OpenBMB/MiniCPM-o-2_6``."""

    def __init__(
        self,
        model_path: str | Path,
        placement: str = "single",
        layer_split: list[int] | None = None,
        attn_implementation: str = "sdpa",
        connector=None,
        init_tts: bool = False,
    ):
        self.path = Path(model_path)
        self.placement = placement
        self.layer_split_cfg = layer_split
        self.attn_impl = attn_implementation
        self.connector = connector
        self.init_tts = init_tts
        self.model = None
        self.tokenizer = None
        self.splitter: LayerSplit | None = None
        self.precision = "bf16"
        self.precision_report: dict = {}
        self._placement_hooks: list = []

    def load(self):
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        cfg = AutoConfig.from_pretrained(self.path, trust_remote_code=True)
        cfg.init_tts = bool(self.init_tts)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            self.path,
            config=cfg,
            trust_remote_code=True,
            attn_implementation=self.attn_impl,
            dtype=torch.bfloat16,
        )
        self.model.eval()
        self.place()
        return self

    def place(self, layer_split: list[int] | None = None):
        d0 = torch.device("cuda:0")
        d1 = torch.device("cuda:1") if torch.cuda.device_count() > 1 else d0
        m = self.model
        for h in self._placement_hooks:
            h.remove()
        self._placement_hooks = []

        if self.placement == "single" or d0 == d1:
            m.to(d0)
        elif self.placement == "layer_split":
            split = layer_split or self.layer_split_cfg
            layers = m.llm.model.layers
            if split is None:
                split = [len(layers) // 2, len(layers) - len(layers) // 2]
            for name, child in m.named_children():
                if name != "llm":
                    child.to(d0)
            for name, child in m.llm.model.named_children():
                if name != "layers":
                    child.to(d0)
            if self.splitter:
                self.splitter.remove()
            self.splitter = LayerSplit(layers, split, [d0, d1], self.connector).place()
            last = self.splitter.layer_device[-1]
            m.llm.model.norm.to(last)
            m.llm.lm_head.to(last)
            self._placement_hooks.append(
                m.llm.model.norm.register_forward_pre_hook(_move_back_hook(last), with_kwargs=True)
            )
            self._placement_hooks.append(
                m.llm.lm_head.register_forward_pre_hook(_move_back_hook(last), with_kwargs=True)
            )
            if last != d0:
                self._placement_hooks.append(
                    m.llm.lm_head.register_forward_hook(lambda mod, inp, out: out.to(d0))
                )
        else:
            raise ValueError(f"unsupported placement {self.placement!r} for MiniCPMOmniAdapter")
        torch.cuda.empty_cache()
        return self

    def stage_modules(self) -> dict[str, nn.Module]:
        m = self.model
        out: dict[str, nn.Module] = {"thinker": m.llm.model, "lm_head": m.llm.lm_head}
        if hasattr(m, "vpm"):
            out["vision_encoder"] = m.vpm
        if hasattr(m, "apm"):
            out["audio_encoder"] = m.apm
        return out

    def apply_precision(self, policy: Any = "zipomni", stages: tuple[str, ...] | None = None, **kw) -> dict:
        if policy in (None, "bf16"):
            self.precision = "bf16"
            return {"precision": "bf16"}
        from zipomni.config import ZIPOMNI_PROFILES, ZipOmniConfig
        from zipomni.kernels import zip_linear  # noqa
        from zipomni.kernels.tc_dispatcher import dispatch_module

        use_unified = (
            (isinstance(policy, str) and policy.strip().lower() in ZIPOMNI_PROFILES)
            or isinstance(policy, ZipOmniConfig)
            or (hasattr(policy, "linear_mode") and getattr(policy, "linear_mode") in ("zipscale_fp16", "zipscale_fp8", "zipmp_4pipe", "int4_2sfwht"))
        )
        unified_cfg = (
            ZipOmniConfig.from_profile(policy) if (isinstance(policy, str) and policy.strip().lower() in ZIPOMNI_PROFILES)
            else (policy if isinstance(policy, ZipOmniConfig) else None)
        )
        stages = stages or ("thinker", "vision_encoder", "audio_encoder")
        mods = self.stage_modules()
        report = {}
        for s in stages:
            if s in mods:
                if use_unified:
                    st_name = "THINKER" if s == "thinker" else "ENCODER"
                    mod_tag = "thinker" if s == "thinker" else ("audio" if s == "audio_encoder" else "dit")
                    spol = unified_cfg.precision_for(st_name) if unified_cfg is not None else policy
                    r = dispatch_module(mods[s], spol, modality=mod_tag)
                else:
                    r = zip_linear.zipify_module(mods[s], policy, **kw)
                report[s] = r if isinstance(r, (dict, list, str, int, float)) else str(r)
        self.precision = str(policy)
        self.precision_report = report
        return report

    def stage_dag(self) -> list[dict]:
        def nparam(mod):
            return sum(p.numel() for p in mod.parameters())

        m = self.model
        enc_params = (nparam(m.vpm) if hasattr(m, "vpm") else 0) + (nparam(m.apm) if hasattr(m, "apm") else 0)
        return [
            {"stage": "ENCODER", "modules": ["vpm", "apm", "resampler"], "params": enc_params,
             "device": "cuda:0", "power_class": "HIGH_PWR"},
            {"stage": "THINKER_PREFILL", "modules": ["llm"], "params": nparam(m.llm),
             "device": "cuda:0", "power_class": "HIGH_PWR",
             "layer_split": self.splitter.split if self.splitter else None},
            {"stage": "THINKER_DECODE", "modules": ["llm"], "device": "cuda:0", "power_class": "LOW_PWR"},
        ]

    @torch.no_grad()
    def generate(
        self,
        text: str,
        images=(),
        audios=(),
        max_new_tokens: int = 128,
        greedy: bool = True,
        seed: int = 0,
    ) -> OmniOutput:
        from PIL import Image

        torch.manual_seed(seed)
        content: list[Any] = []
        for im in images:
            content.append(Image.open(im).convert("RGB"))
        for a in audios:
            content.append(_load_audio_16k(a))
        content.append(text)
        msgs = [{"role": "user", "content": content}]

        pr = StageProbe(sync=True)
        if hasattr(self.model, "vpm"):
            pr.attach(self.model.vpm, "vision_encoder")
        if hasattr(self.model, "apm"):
            pr.attach(self.model.apm, "audio_encoder")
        pr.attach(self.model.llm.model, "thinker")

        try:
            pr.reset()
            answer = self.model.chat(
                msgs=msgs,
                tokenizer=self.tokenizer,
                sampling=not greedy,
                max_new_tokens=max_new_tokens,
                use_tts_template=False,
                generate_audio=False,
            )
            torch.cuda.synchronize()
            t_end = pr.now()
        finally:
            pr.detach()

        th = pr.by_name("thinker")
        enc = pr.by_name("vision_encoder") + pr.by_name("audio_encoder")
        dec = [b.end - a.end for a, b in zip(th, th[1:])]
        n_gen = max(len(th) - 1, 1)
        metrics: dict[str, Any] = {
            "mode": "sequential",
            "placement": self.placement,
            "precision": self.precision,
            "e2e_s": t_end,
            "encoder_s": sum(s.end - s.start for s in enc),
            "thinker_prefill_s": (th[0].end - th[0].start) if th else None,
            "ttft_s": th[0].end if th else None,
            "thinker_decode_steps": len(dec),
            "gen_tokens": n_gen,
            "tpot_s": (sum(dec) / len(dec)) if dec else None,
            "itl_p50_s": _pct(dec, 50),
            "itl_p99_s": _pct(dec, 99),
            "thinker_tok_per_s": n_gen / max(th[-1].end - th[0].end, 1e-9) if len(th) > 1 else None,
        }
        return OmniOutput(text=str(answer), metrics=metrics, spans=pr.spans)
