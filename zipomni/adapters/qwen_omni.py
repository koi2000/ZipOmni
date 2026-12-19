"""Unified Qwen-Omni adapter for ZipOmni (Qwen2.5-Omni-3B/7B and Qwen3-Omni-30B-A3B).

One adapter decomposes either family into ZipOmni's omni StageDAG::

    [ENCODER: audio_tower + visual]
        -> [THINKER_PREFILL / THINKER_DECODE: thinker.model (+lm_head)]
        -> [TALKER: talker (AR codec LM; Qwen3 adds code_predictor MTP)]
        -> [VOCODER: Qwen2.5 token2wav = DiT(ODE) + BigVGAN | Qwen3 code2wav = causal ConvNet]

Placements
  * ``single``      everything on cuda:0
  * ``layer_split`` thinker decoder layers split ``[L0, L1]`` across cuda:0/cuda:1
                    (naive accelerate-style ``.to()`` hand-off, or ZipConnector when
                    ``connector`` is given); talker+vocoder on cuda:1.
  * ``stage_pp``    GPU0 = encoders + thinker, GPU1 = talker + vocoder.

Execution modes
  * :meth:`generate_sequential` -- the stock HF ``generate`` (monolithic, stage after
    stage), fully instrumented. This is the HF-BF16 baseline semantics.
  * :meth:`generate_streaming` -- ZipOmni streaming Stage-PP: the thinker decodes on
    GPU0 while the talker consumes its per-token hidden states on GPU1 as they are
    produced and the vocoder emits audio chunks as codec tokens arrive. With greedy
    decoding and ``vocoder_chunk=None`` it reproduces the exact codec tokens of
    :meth:`generate_sequential` (verified by tests/test_qwen_omni_adapter.py).

Precision is applied by :meth:`apply_precision` which delegates to kernel-arch's
``zipomni.kernels`` (``zipify_module`` / ZipMoE) -- the adapter itself is
precision-agnostic.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn

QWEN25_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
    "perceiving auditory and visual inputs, as well as generating text and speech."
)

SAMPLE_RATE = 24000


# ============================================================================ specs
@dataclass
class FamilySpec:
    name: str                      # "qwen2_5_omni" | "qwen3_omni_moe"
    model_cls: str
    processor_cls: str
    vocoder_attr: str              # "token2wav" | "code2wav"
    default_speaker: str
    is_moe: bool


FAMILIES = {
    "qwen2_5_omni": FamilySpec("qwen2_5_omni", "Qwen2_5OmniForConditionalGeneration",
                               "Qwen2_5OmniProcessor", "token2wav", "Chelsie", False),
    "qwen3_omni_moe": FamilySpec("qwen3_omni_moe", "Qwen3OmniMoeForConditionalGeneration",
                                 "Qwen3OmniMoeProcessor", "code2wav", "Ethan", True),
}


def detect_family(model_path: str | Path) -> FamilySpec:
    import json
    cfg = json.load(open(Path(model_path) / "config.json"))
    mt = cfg.get("model_type")
    if mt not in FAMILIES:
        raise ValueError(f"unsupported omni model_type {mt!r}")
    return FAMILIES[mt]


# ======================================================================= probes
@dataclass
class _Span:
    name: str
    start: float
    end: float
    device: int | None = None


class StageProbe:
    """Forward hooks that timestamp every stage module call.

    Timestamps are relative to ``t0`` (set by :meth:`reset`). When ``sync`` is True the
    hook synchronizes the module's device before stamping so GPU time is attributed to
    the right stage (the HF loop syncs every token anyway, so the overhead is small).
    """

    def __init__(self, sync: bool = True):
        self.sync = sync
        self.handles: list = []
        self.spans: list[_Span] = []
        self._open: dict[int, float] = {}
        self.lock = threading.Lock()
        self.t0 = time.perf_counter()

    def reset(self):
        with self.lock:
            self.spans = []
            self._open = {}
            self.t0 = time.perf_counter()

    def now(self) -> float:
        return time.perf_counter() - self.t0

    def attach(self, module: nn.Module, name: str):
        dev = _module_device_index(module)

        def pre(mod, args, kwargs):
            if self.sync and dev is not None:
                torch.cuda.synchronize(dev)
            with self.lock:
                self._open[id(mod) ^ threading.get_ident()] = self.now()

        def post(mod, args, kwargs, out):
            if self.sync and dev is not None:
                torch.cuda.synchronize(dev)
            t = self.now()
            with self.lock:
                s = self._open.pop(id(mod) ^ threading.get_ident(), t)
                self.spans.append(_Span(name, s, t, dev))

        self.handles.append(module.register_forward_pre_hook(pre, with_kwargs=True))
        self.handles.append(module.register_forward_hook(post, with_kwargs=True))

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def by_name(self, name: str) -> list[_Span]:
        return sorted([s for s in self.spans if s.name == name], key=lambda s: s.start)


def _any_tensor_device(module: nn.Module) -> torch.device:
    wd = getattr(module, "weight_device", None)
    if wd is not None:
        return wd
    for p in module.parameters():
        return p.device
    for b in module.buffers():
        return b.device
    return torch.device("cpu")


def _module_device_index(module: nn.Module) -> int | None:
    d = _any_tensor_device(module)
    return d.index if d.type == "cuda" else None


# ================================================================ layer placement
class LayerSplit:
    """Splits a ModuleList of decoder layers across devices (Layer-PP placement).

    Boundary hand-off is either naive (``.to(device)`` -- what accelerate's
    ``device_map`` hooks do) or a ``connector`` callable ``(tensor, dst_device) -> tensor``
    (ZipConnector, e.g. ZipPipe-SHM + ZipAct). Non-hidden tensors (rotary tables, masks)
    are always moved naively; they are tiny or cached.
    """

    def __init__(self, layers: nn.ModuleList, split: list[int], devices: list[torch.device],
                 connector: Callable[[torch.Tensor, torch.device], torch.Tensor] | None = None):
        assert sum(split) == len(layers), (split, len(layers))
        self.layers, self.split, self.devices = layers, list(split), list(devices)
        self.connector = connector
        self.handles = []
        self.transfer_s = 0.0
        self.transfer_bytes = 0
        self.layer_device: list[torch.device] = []
        for d, n in zip(devices, split):
            self.layer_device += [d] * n

    def place(self):
        for layer, dev in zip(self.layers, self.layer_device):
            layer.to(dev)
        # Per-forward-pass cache mapping (id(src), version, dev_str) -> (src_ref, dst_tensor).
        # Cleared at every cross-GPU boundary and after the final layer so Python id() reuse
        # across autoregressive decode steps can NEVER return stale RoPE/cache_position tensors!
        self._kw_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        first_dev = self.devices[0]
        for idx, (layer, dev) in enumerate(zip(self.layers, self.layer_device)):
            if dev != first_dev:
                is_boundary = (idx > 0 and self.layer_device[idx - 1] != dev)
                self.handles.append(
                    layer.register_forward_pre_hook(self._make_hook(dev, clear_cache=is_boundary), with_kwargs=True)
                )
        if len(self.layers) > 0:
            self.handles.append(self.layers[-1].register_forward_hook(self._clear_cache_hook))
        return self

    def _clear_cache_hook(self, mod, inp, out):
        self._kw_cache.clear()
        return out

    def _move(self, x, dev):
        if torch.is_tensor(x):
            if x.device == dev:
                return x
            # Cache non-hidden broadcast tensors (position_embeddings, masks, cache_position)
            # across layers on the same GPU *within a single forward pass* (verified by live `is x`).
            key = (id(x), x._version, str(dev))
            entry = self._kw_cache.get(key)
            if entry is not None:
                src_ref, cached = entry
                if src_ref is x and cached.shape == x.shape and cached.dtype == x.dtype:
                    return cached
            y = x.to(dev, non_blocking=True)
            if len(self._kw_cache) > 64:
                self._kw_cache.clear()
            self._kw_cache[key] = (x, y)
            return y
        if isinstance(x, tuple):
            return tuple(self._move(v, dev) for v in x)
        if isinstance(x, list):
            return [self._move(v, dev) for v in x]
        if isinstance(x, dict):
            return {k: self._move(v, dev) for k, v in x.items()}
        return x

    def _make_hook(self, dev, clear_cache: bool = False):
        def hook(mod, args, kwargs):
            if clear_cache:
                self._kw_cache.clear()
            t = time.perf_counter()
            moved_h = False
            if args:
                h = args[0]
                if torch.is_tensor(h) and h.device != dev:
                    self.transfer_bytes += h.numel() * h.element_size()
                    h = self.connector(h, dev) if self.connector is not None else h.to(dev)
                    moved_h = True
                args = (h,) + tuple(self._move(a, dev) for a in args[1:])
            new_kw = {}
            for k, v in kwargs.items():
                if k == "past_key_values":
                    new_kw[k] = v
                elif k == "hidden_states" and torch.is_tensor(v) and v.device != dev:
                    self.transfer_bytes += v.numel() * v.element_size()
                    new_kw[k] = self.connector(v, dev) if self.connector is not None else v.to(dev)
                    moved_h = True
                else:
                    new_kw[k] = self._move(v, dev)
            if moved_h:
                self.transfer_s += time.perf_counter() - t
            return args, new_kw
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def _to_device_recursive(x, target: torch.device):
    if torch.is_tensor(x):
        return x if x.device == target else x.to(target)
    if isinstance(x, tuple):
        return tuple(_to_device_recursive(v, target) for v in x)
    if isinstance(x, list):
        return [_to_device_recursive(v, target) for v in x]
    if isinstance(x, dict):
        return {k: _to_device_recursive(v, target) for k, v in x.items()}
    return x


def _move_back_hook(target: torch.device):
    def hook(mod, args, kwargs):
        args = tuple(_to_device_recursive(a, target) for a in args)
        kwargs = {k: _to_device_recursive(v, target) for k, v in kwargs.items()}
        return args, kwargs
    return hook


# ======================================================================= outputs
@dataclass
class OmniOutput:
    text_ids: torch.Tensor | None = None
    text: str | None = None
    waveform: torch.Tensor | None = None          # float32 [samples] @ 24 kHz (cpu)
    codes: torch.Tensor | None = None             # talker codes (cpu)
    metrics: dict = field(default_factory=dict)
    spans: list = field(default_factory=list)


# ======================================================================== adapter
class QwenOmniAdapter:
    def __init__(self, model_path: str | Path, placement: str = "single",
                 layer_split: list[int] | None = None, enable_talker: bool = True,
                 attn_implementation: str = "sdpa", connector=None, load_device: str | None = None):
        self.path = Path(model_path)
        self.spec = detect_family(self.path)
        self.placement = placement
        self.layer_split_cfg = layer_split
        self.enable_talker = enable_talker
        self.attn_impl = attn_implementation
        self.connector = connector
        self.load_device = load_device
        self.model = None
        self.processor = None
        self.splitter: LayerSplit | None = None
        self.precision = "bf16"
        self.precision_report: dict = {}

    # ------------------------------------------------------------------ loading
    @property
    def thinker(self):
        return self.model.thinker

    @property
    def talker(self):
        return self.model.talker

    @property
    def vocoder(self):
        return getattr(self.model, self.spec.vocoder_attr)

    @property
    def thinker_device(self) -> torch.device:
        return _any_tensor_device(self.thinker.lm_head)

    @property
    def embed_device(self) -> torch.device:
        return _any_tensor_device(self.thinker.get_input_embeddings())

    @property
    def talker_device(self) -> torch.device:
        return _any_tensor_device(self.talker.codec_head)

    def load(self):
        import transformers
        cls = getattr(transformers, self.spec.model_cls)
        pcls = getattr(transformers, self.spec.processor_cls)
        self.processor = pcls.from_pretrained(self.path)
        self.model = cls.from_pretrained(
            self.path,
            dtype=torch.bfloat16,
            attn_implementation=self.attn_impl,
            enable_audio_output=self.enable_talker,
        )
        self.model.eval()
        if not self.enable_talker and hasattr(self.model, "disable_talker"):
            self.model.disable_talker()
        # Transformers 5.19 Qwen3OmniMoeTalker.get_rope_index reads talker.config.audio_config/vision_config
        if self.spec.name == "qwen3_omni_moe" and self.enable_talker:
            for attr in ("audio_config", "vision_config"):
                if not hasattr(self.model.talker.config, attr) and hasattr(self.model.thinker.config, attr):
                    setattr(self.model.talker.config, attr, getattr(self.model.thinker.config, attr))
        if self.load_device != "cpu":
            self.place()
        return self

    def place(self, layer_split: list[int] | None = None):
        """(Re)apply the placement. Safe to call after apply_precision."""
        d0 = torch.device("cuda:0")
        d1 = torch.device("cuda:1") if torch.cuda.device_count() > 1 else d0
        m = self.model
        if self.placement == "single":
            m.to(d0)
        elif self.placement == "stage_pp":
            self._clear_placement_hooks()
            m.thinker.to(d0)
            if self.enable_talker:
                m.talker.to(d1)
                self.vocoder.to(d1)
                self._install_cross_device_stage_hooks(d1)
        elif self.placement == "layer_split":
            split = layer_split or self.layer_split_cfg
            layers = m.thinker.model.layers
            if split is None:
                split = [len(layers) // 2, len(layers) - len(layers) // 2]
            # everything except decoder layers, final norm and lm_head -> GPU0
            for name, child in m.thinker.named_children():
                if name not in ("model", "lm_head"):
                    child.to(d0)
            for name, child in m.thinker.model.named_children():
                if name != "layers":
                    child.to(d0)
            if self.splitter:
                self.splitter.remove()
            self.splitter = LayerSplit(layers, split, [d0, d1], self.connector).place()
            last = self.splitter.layer_device[-1]
            m.thinker.model.norm.to(last)
            m.thinker.lm_head.to(last)
            self._clear_placement_hooks()
            self._placement_hooks.append(
                m.thinker.model.norm.register_forward_pre_hook(_move_back_hook(last), with_kwargs=True)
            )
            self._placement_hooks.append(
                m.thinker.lm_head.register_forward_pre_hook(_move_back_hook(last), with_kwargs=True)
            )
            if last != d0:
                self._placement_hooks.append(
                    m.thinker.lm_head.register_forward_hook(lambda mod, inp, out: out.to(d0))
                )
            if self.enable_talker:
                m.talker.to(d1)
                self.vocoder.to(d1)
                self._install_cross_device_stage_hooks(d1)
        else:
            raise ValueError(self.placement)
        if self.enable_talker and self.spec.name == "qwen2_5_omni":
            self.vocoder.float()     # HF requires fp32 token2wav
        torch.cuda.empty_cache()
        return self

    def _clear_placement_hooks(self):
        for h in getattr(self, "_placement_hooks", []):
            h.remove()
        self._placement_hooks = []

    def _install_cross_device_stage_hooks(self, target: torch.device):
        """Ensure stock HF sequential ``model.generate`` works when talker/vocoder live on ``target``."""
        if not hasattr(self, "_placement_hooks"):
            self._placement_hooks = []
        m = self.model
        if not getattr(m.talker, "_zipomni_orig_generate", None):
            orig_gen = m.talker.generate
            m.talker._zipomni_orig_generate = orig_gen

            def _gen_on_target(*args, **kwargs):
                dev = self.talker_device
                args = tuple(_to_device_recursive(a, dev) for a in args)
                kwargs = {k: _to_device_recursive(v, dev) for k, v in kwargs.items()}
                with torch.cuda.device(dev):
                    return orig_gen(*args, **kwargs)

            m.talker.generate = _gen_on_target
        self._placement_hooks.append(
            self.vocoder.register_forward_pre_hook(_move_back_hook(target), with_kwargs=True)
        )
        for attr in ("text_projection", "hidden_projection"):
            if hasattr(m.talker, attr):
                self._placement_hooks.append(
                    getattr(m.talker, attr).register_forward_pre_hook(_move_back_hook(target), with_kwargs=True)
                )
        if hasattr(m.talker, "get_input_embeddings") and m.talker.get_input_embeddings() is not None:
            self._placement_hooks.append(
                m.talker.get_input_embeddings().register_forward_pre_hook(_move_back_hook(target), with_kwargs=True)
            )
        if hasattr(self.vocoder, "chunked_decode") and not getattr(self.vocoder, "_zipomni_orig_cd", None):
            orig_cd = self.vocoder.chunked_decode
            self.vocoder._zipomni_orig_cd = orig_cd

            def _cd_on_target(codes, *args, **kwargs):
                dev = self.talker_device
                with torch.cuda.device(dev):
                    return orig_cd(codes.to(dev), *args, **kwargs)

            self.vocoder.chunked_decode = _cd_on_target

    # ---------------------------------------------------------------- precision
    def stage_modules(self) -> dict[str, nn.Module]:
        """Named stage -> module map (used by precision policies & StageDAG)."""
        m = self.model
        out = {"audio_encoder": m.thinker.audio_tower, "vision_encoder": m.thinker.visual,
               "thinker": m.thinker.model, "lm_head": m.thinker.lm_head}
        if self.enable_talker:
            out["talker"] = m.talker
            out["vocoder"] = self.vocoder
        return out

    def apply_precision(
        self,
        policy: Any = "zipomni",
        stages: tuple[str, ...] | None = None,
        layer_split: list[int] | None = None,
        **kw,
    ) -> dict:
        """Delegate to kernel-arch's zipomni.kernels (supports CPU->GPU layer-by-layer zipify).

        When ``self.placement == 'layer_split'`` and the model is loaded on CPU (e.g.
        ``Qwen3-Omni-30B-A3B-Instruct`` at 65.7 GiB BF16), each Thinker layer is compressed
        straight onto its destination GPU so peak VRAM never exceeds single-GPU capacity.
        """
        if policy in (None, "bf16"):
            self.precision = "bf16"
            return {"precision": "bf16"}
        from zipomni.config import ZIPOMNI_PROFILES, ZipOmniConfig
        from zipomni.kernels import zip_linear  # noqa: owned by kernel-arch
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
        _stage_to_unified = {
            "thinker": ("THINKER", "thinker"),
            "talker": ("TALKER", "talker"),
            "audio_encoder": ("ENCODER", "audio"),
            "vision_encoder": ("ENCODER", "dit"),
            "vocoder": ("VOCODER", "vocoder"),
        }

        def _apply_lin(mod, stage_key: str, dev: torch.device):
            if use_unified:
                st_name, modality = _stage_to_unified.get(stage_key, ("THINKER", "thinker"))
                spol = unified_cfg.precision_for(st_name) if unified_cfg is not None else policy
                return dispatch_module(mod, spol, modality=modality, target_device=dev)
            return zip_linear.zipify_module(mod, policy, target_device=dev, **kw)

        d0 = torch.device("cuda:0")
        d1 = torch.device("cuda:1") if torch.cuda.device_count() > 1 else d0
        stages = stages or ("thinker", "talker", "audio_encoder", "vision_encoder")
        report: dict[str, Any] = {}
        mods = self.stage_modules()

        # Target device per stage
        def _stage_dev(stage_name: str) -> torch.device:
            if self.placement == "single" or d0 == d1:
                return d0
            if stage_name in ("talker", "vocoder"):
                return d1
            return d0

        for s in stages:
            if s not in mods:
                continue
            if s == "thinker" and self.placement == "layer_split" and d0 != d1:
                layers = self.model.thinker.model.layers
                split = layer_split or self.layer_split_cfg or [len(layers) // 2, len(layers) - len(layers) // 2]
                self.layer_split_cfg = list(split)
                l_devs = [d0] * split[0] + [d1] * split[1]
                n_lin = 0
                n_moe = 0
                zip_moe_mod = None
                if self.spec.is_moe:
                    from zipomni.kernels import zip_moe as zip_moe_mod  # noqa
                moe_pol = unified_cfg.precision_for("THINKER") if unified_cfg is not None else policy
                for layer, dev in zip(layers, l_devs):
                    with torch.cuda.device(dev):
                        r = _apply_lin(layer, "thinker", dev)
                        if isinstance(r, dict):
                            n_lin += int(r.get("replaced", r.get("num_replaced", 0)))
                        if zip_moe_mod is not None:
                            rm = zip_moe_mod.zipify_moe(layer, moe_pol, target_device=dev, **kw)
                            if isinstance(rm, dict):
                                n_moe += int(rm.get("replaced", rm.get("num_replaced", 0)))
                        layer.to(dev)
                        torch.cuda.empty_cache()
                report["thinker"] = {"layers_zipped": len(layers), "split": list(split),
                                     "linear_replaced": n_lin, "moe_replaced": n_moe}
            else:
                dev = _stage_dev(s)
                with torch.cuda.device(dev):
                    r = _apply_lin(mods[s], s, dev)
                    report[s] = r if isinstance(r, (dict, list, str, int, float)) else str(r)
                    if self.spec.is_moe and s in ("thinker", "talker"):
                        try:
                            from zipomni.kernels import zip_moe  # noqa
                            st_name = _stage_to_unified.get(s, ("THINKER", "thinker"))[0]
                            moe_pol = unified_cfg.precision_for(st_name) if unified_cfg is not None else policy
                            rm = zip_moe.zipify_moe(mods[s], moe_pol, target_device=dev, **kw)
                            report[f"{s}_moe"] = rm if isinstance(rm, (dict, list, str, int, float)) else str(rm)
                        except Exception as e:
                            report[f"{s}_moe_error"] = repr(e)
                    mods[s].to(dev)

        # Optionally enable ZipAttention runtime hook for D=128 prefill when policy requests it
        th_pol = unified_cfg.precision_for("THINKER") if unified_cfg is not None else policy
        attn_mode = getattr(th_pol, "attn_mode", "auto") if not isinstance(th_pol, str) else "auto"
        min_seq = getattr(th_pol, "attn_min_seq", 256) if not isinstance(th_pol, str) else 256
        if attn_mode not in ("sdpa", "none"):
            ok_attn = _register_and_enable_zip_attention(self.model, min_seq=min_seq)
            report["zip_attention_enabled"] = ok_attn

        self.precision = str(policy)
        self.precision_report = report
        return report

    # ---------------------------------------------------------------- stage DAG
    def stage_dag(self) -> list[dict]:
        """Pure-data description of the omni StageDAG (device, params, power class)."""
        def nparam(mod):
            return sum(p.numel() for p in mod.parameters())

        def dev(mod):
            for p in mod.parameters():
                return str(p.device)
            return "none"

        m = self.model
        dag = [
            {"stage": "ENCODER", "modules": ["audio_tower", "visual"],
             "params": nparam(m.thinker.audio_tower) + nparam(m.thinker.visual),
             "device": dev(m.thinker.audio_tower), "power_class": "HIGH_PWR"},
            {"stage": "THINKER_PREFILL", "modules": ["thinker.model", "lm_head"],
             "params": nparam(m.thinker.model) + nparam(m.thinker.lm_head),
             "device": dev(m.thinker.model.layers[0]), "power_class": "HIGH_PWR",
             "layer_split": self.splitter.split if self.splitter else None},
            {"stage": "THINKER_DECODE", "modules": ["thinker.model", "lm_head"],
             "device": dev(m.thinker.model.layers[0]), "power_class": "LOW_PWR"},
        ]
        if self.enable_talker:
            dag.append({"stage": "TALKER", "modules": ["talker"], "params": nparam(m.talker),
                        "device": dev(m.talker), "power_class": "LOW_PWR"})
            dag.append({"stage": "VOCODER", "modules": [self.spec.vocoder_attr], "params": nparam(self.vocoder),
                        "device": dev(self.vocoder),
                        "power_class": "HIGH_PWR" if self.spec.name == "qwen2_5_omni" else "LOW_PWR"})
        return dag

    # ------------------------------------------------------------------ inputs
    def build_conversation(self, text: str, images=(), audios=(), videos=(), audio_output: bool = True):
        content = []
        for im in images:
            content.append({"type": "image", "image": str(im)})
        for v in videos:
            content.append({"type": "video", "video": str(v)})
        for a in audios:
            content.append({"type": "audio", "audio": str(a)})
        content.append({"type": "text", "text": text})
        conv = []
        if self.spec.name == "qwen2_5_omni" and audio_output:
            conv.append({"role": "system", "content": [{"type": "text", "text": QWEN25_SYSTEM_PROMPT}]})
        conv.append({"role": "user", "content": content})
        return conv

    def prepare(self, text: str, images=(), audios=(), videos=(), audio_output=True,
                video_fps: float = 2.0, use_audio_in_video: bool = False) -> dict:
        """Tokenize + featurize. Media are loaded locally (PIL / soundfile / torchvision)."""
        from PIL import Image
        conv = self.build_conversation(text, images, audios, videos, audio_output)
        prompt = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        ims = [Image.open(p).convert("RGB") for p in images] or None
        aud_list = [_load_audio_16k(p) for p in audios]
        vids = [_load_video_frames(p, video_fps) for p in videos] or None
        if vids and use_audio_in_video and not aud_list:
            for vp in videos:
                va = _load_video_audio_16k(vp)
                if va is not None:
                    aud_list.append(va)
        auds = aud_list or None
        use_aiv = bool(use_audio_in_video and vids and auds)
        inputs = self.processor(text=[prompt], images=ims, audio=auds, videos=vids, return_tensors="pt",
                                padding=True, use_audio_in_video=use_aiv)
        dev = self.embed_device
        out = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                v = v.to(dev)
                if v.is_floating_point():
                    v = v.to(torch.bfloat16) if k != "feature_attention_mask" else v
            out[k] = v
        return out

    def synthetic_inputs(self, prompt_len: int, batch: int = 1) -> dict:
        """Text-only prompt of an exact token length (for PP/seq-len scaling sweeps)."""
        tok = self.processor.tokenizer
        conv = self.build_conversation("Summarize the following passage.", audio_output=False)
        head = tok(self.processor.apply_chat_template(conv, add_generation_prompt=False, tokenize=False),
                   return_tensors="pt").input_ids[0]
        g = torch.Generator().manual_seed(1234)
        filler = torch.randint(1000, 30000, (max(prompt_len - head.numel() - 8, 1),), generator=g)
        tail = tok("<|im_end|>\n<|im_start|>assistant\n", return_tensors="pt").input_ids[0]
        ids = torch.cat([head, filler, tail])[: prompt_len] if prompt_len > head.numel() + tail.numel() else head
        ids = ids.unsqueeze(0).repeat(batch, 1)
        return {"input_ids": ids.to(self.embed_device), "attention_mask": torch.ones_like(ids).to(self.embed_device)}

    # --------------------------------------------------------------- probes
    def _attach_probe(self, sync=True) -> StageProbe:
        pr = StageProbe(sync=sync)
        th = self.thinker
        pr.attach(th.audio_tower, "audio_encoder")
        pr.attach(th.visual, "vision_encoder")
        pr.attach(th.model, "thinker")
        if self.enable_talker:
            pr.attach(self.talker, "talker")
            if self.spec.name == "qwen3_omni_moe":
                pr.attach(self.talker.code_predictor, "code_predictor")
            pr.attach(self.vocoder, "vocoder")
        return pr

    # ----------------------------------------------------- sequential (HF) path
    @torch.no_grad()
    def generate_sequential(self, inputs: dict, max_new_tokens: int = 128, talker_max_new_tokens: int = 1024,
                            return_audio: bool = True, greedy: bool = True, seed: int = 0,
                            speaker: str | None = None) -> OmniOutput:
        """Stock HF monolithic generate (thinker -> talker -> vocoder), instrumented."""
        torch.manual_seed(seed)
        speaker = speaker or self.spec.default_speaker
        return_audio = return_audio and self.enable_talker
        pr = self._attach_probe(sync=True)
        use_aiv = bool(inputs.get("pixel_values_videos") is not None and inputs.get("input_features") is not None)
        kw = dict(thinker_max_new_tokens=max_new_tokens, speaker=speaker, use_audio_in_video=use_aiv)
        kw["thinker_do_sample"] = not greedy
        if return_audio:
            kw.update(talker_max_new_tokens=talker_max_new_tokens, talker_do_sample=not greedy)
        if self.spec.name == "qwen2_5_omni":
            kw["generation_mode"] = "audio" if return_audio else "text"
        else:
            kw["return_audio"] = return_audio
        # Transformers 5.19 forwards unprefixed pixel_values/pixel_values_videos to talker.generate(),
        # failing _validate_model_kwargs. Prefixing with thinker_ routes them strictly to thinker_kwargs.
        call_inputs = {}
        for k, v in inputs.items():
            if k in ("pixel_values", "pixel_values_videos"):
                call_inputs[f"thinker_{k}"] = v
            else:
                call_inputs[k] = v
        try:
            pr.reset()
            cap = _SeqCodeCapture(self) if return_audio else None
            res = self.model.generate(**call_inputs, **kw)
            torch.cuda.synchronize()
            t_end = pr.now()
        finally:
            pr.detach()
            if return_audio:
                cap.remove()
        if return_audio:
            seq, wav = res
            wav = wav.reshape(-1).float().cpu() if torch.is_tensor(wav) else torch.cat([w.reshape(-1) for w in wav]).cpu()
        else:
            seq = res.sequences if hasattr(res, "sequences") else res
            wav = None
        out = OmniOutput(text_ids=seq.cpu(), waveform=wav, spans=pr.spans,
                         codes=cap.codes() if return_audio else None)
        out.text = self.processor.batch_decode(seq[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        out.metrics = self._metrics_from_spans(pr, t_end, inputs, seq, wav, mode="sequential")
        return out

    # ------------------------------------------------------ metrics
    def _metrics_from_spans(self, pr: StageProbe, t_end: float, inputs, seq, wav, mode: str) -> dict:
        th = pr.by_name("thinker")
        tk = pr.by_name("talker")
        vc = pr.by_name("vocoder")
        enc = pr.by_name("audio_encoder") + pr.by_name("vision_encoder")
        B, P = inputs["input_ids"].shape
        n_gen = int(seq.shape[1] - P)
        m: dict[str, Any] = {"mode": mode, "batch": B, "prompt_tokens": P, "gen_tokens": n_gen,
                             "e2e_s": t_end, "placement": self.placement, "precision": self.precision}
        m["encoder_s"] = sum(s.end - s.start for s in enc)
        if th:
            m["thinker_prefill_s"] = th[0].end - th[0].start
            m["ttft_s"] = th[0].end
            dec = [b.end - a.end for a, b in zip(th, th[1:])]
            m["thinker_decode_steps"] = len(dec)
            m["tpot_s"] = sum(dec) / len(dec) if dec else None
            m["itl_p50_s"] = _pct(dec, 50)
            m["itl_p99_s"] = _pct(dec, 99)
            m["thinker_end_s"] = th[-1].end
            m["thinker_tok_per_s"] = (n_gen * B) / max(th[-1].end - th[0].end, 1e-9) if len(th) > 1 else None
        if tk:
            m["talker_prefill_s"] = tk[0].end - tk[0].start
            m["talker_steps"] = len(tk)
            tdec = [b.end - a.end for a, b in zip(tk, tk[1:])]
            m["talker_tpot_s"] = sum(tdec) / len(tdec) if tdec else None
            m["talker_start_s"] = tk[0].start
            m["talker_end_s"] = tk[-1].end
            m["talker_busy_s"] = sum(s.end - s.start for s in tk)
        cp = pr.by_name("code_predictor")
        if cp:
            m["code_predictor_busy_s"] = sum(s.end - s.start for s in cp)
        if vc:
            m["vocoder_busy_s"] = sum(s.end - s.start for s in vc)
            m["vocoder_calls"] = len(vc)
            m["ttfa_s"] = vc[0].end
        if wav is not None:
            m["audio_s"] = wav.numel() / SAMPLE_RATE
            m["rtf"] = t_end / m["audio_s"] if m["audio_s"] > 0 else None
        return m

    # ------------------------------------------------- streaming Stage-PP path
    @torch.no_grad()
    def generate_streaming(self, inputs: dict, max_new_tokens: int = 128, talker_max_new_tokens: int = 1024,
                           greedy: bool = True, seed: int = 0, speaker: str | None = None,
                           vocoder_chunk: int | None = 50, vocoder_left_context: int = 25,
                           vocoder_first_chunk: int | None = None, green_ctx: Any = None) -> OmniOutput:
        """Overlapped Thinker(GPU0) || Talker(GPU1 or GreenCtx stream) || chunked vocoder streaming (B=1)."""
        from contextlib import nullcontext
        assert self.enable_talker, "streaming requires the talker"
        assert inputs["input_ids"].shape[0] == 1, "streaming path serves one request per pipeline"
        torch.manual_seed(seed)
        speaker = speaker or self.spec.default_speaker
        st = _StreamState()
        pr = self._attach_probe(sync=False)
        hooks = self._install_stream_hooks(st)
        thinker_kwargs = {k: v for k, v in inputs.items()}
        use_aiv = bool(inputs.get("pixel_values_videos") is not None and inputs.get("input_features") is not None)
        thinker_kwargs.update(max_new_tokens=max_new_tokens, do_sample=not greedy, return_dict_in_generate=True,
                              use_audio_in_video=use_aiv)
        if self.spec.name == "qwen3_omni_moe":
            thinker_kwargs["eos_token_id"] = 151645
        err: list = []
        pr.reset()

        use_gc = (green_ctx is not None) and (self.placement == "single")
        thinker_stream_cm = (lambda: torch.cuda.stream(green_ctx.heavy_stream)) if use_gc else nullcontext
        talker_stream_cm = (lambda: torch.cuda.stream(green_ctx.light_stream)) if use_gc else nullcontext

        def thinker_worker():
            try:
                with torch.cuda.device(self.thinker_device), thinker_stream_cm():
                    res = self.thinker.generate(**thinker_kwargs)
                st.thinker_result = res
            except Exception as e:  # propagate to main thread
                err.append(e)
            finally:
                st.thinker_done.set()
                with st.cv:
                    st.cv.notify_all()

        tthread = threading.Thread(target=thinker_worker, name="zipomni-thinker", daemon=True)
        tthread.start()
        vstream = _VocoderStreamer(self, st, pr, vocoder_chunk, vocoder_left_context, vocoder_first_chunk)
        try:
            with talker_stream_cm():
                if self.spec.name == "qwen2_5_omni":
                    codes = self._stream_talker_q25(inputs, st, speaker, talker_max_new_tokens, greedy, vstream)
                else:
                    codes = self._stream_talker_q3(inputs, st, speaker, talker_max_new_tokens, greedy, vstream)
            tthread.join()
            if err:
                raise err[0]
            wav = vstream.finish(codes)
            torch.cuda.synchronize(self.talker_device)
            t_end = pr.now()
        finally:
            for h in hooks:
                h.remove()
            pr.detach()
            vstream.close()
        seq = st.thinker_result.sequences
        out = OmniOutput(text_ids=seq.cpu(), waveform=wav, codes=codes.cpu() if codes is not None else None,
                         spans=pr.spans)
        out.text = self.processor.batch_decode(seq[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        out.metrics = self._metrics_from_spans(pr, t_end, inputs, seq, wav, mode="streaming")
        out.metrics["ttfa_s"] = vstream.first_audio_t
        out.metrics["vocoder_chunks"] = vstream.n_chunks
        out.metrics["vocoder_chunk"] = vocoder_chunk
        if out.metrics.get("audio_s"):
            out.metrics["rtf"] = t_end / out.metrics["audio_s"]
        return out

    # hooks capturing per-step thinker state (embeds, last hidden, accept-layer hidden, input ids)
    def _install_stream_hooks(self, st: "_StreamState"):
        th = self.thinker
        hs = []

        def pre_top(mod, args, kwargs):
            ids = kwargs.get("input_ids")
            with st.cv:
                st.fwd_input_ids.append(ids[:, -1:].clone() if ids is not None else None)

        def post_model(mod, args, kwargs, out):
            emb = kwargs.get("inputs_embeds")
            last = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            with st.cv:
                st.fwd_embeds.append(emb.detach())
                st.fwd_last.append(last.detach())
                st.cv.notify_all()

        hs.append(th.register_forward_pre_hook(pre_top, with_kwargs=True))
        hs.append(th.model.register_forward_hook(post_model, with_kwargs=True))
        if self.spec.name == "qwen3_omni_moe":
            k = self.model.config.talker_config.accept_hidden_layer

            def post_accept(mod, args, kwargs, out):
                h = out[0] if isinstance(out, tuple) else out
                with st.cv:
                    if st.accept_hidden is None:
                        st.accept_hidden = h.detach()
            hs.append(th.model.layers[k - 1].register_forward_hook(post_accept, with_kwargs=True))
        return hs

    # ---- Qwen2.5-Omni talker streaming (mirrors HF generate lines exactly)
    def _stream_talker_q25(self, inputs, st, speaker, talker_max_new_tokens, greedy, vstream):
        m, cfg = self.model, self.model.config
        d1 = self.talker_device
        input_ids = inputs["input_ids"]
        P = input_ids.shape[1]
        st.wait_forwards(2)                         # prefill + forward consuming gen token 0
        if len(st.fwd_last) < 2:
            raise RuntimeError("thinker produced <2 tokens; cannot drive talker")
        spk = m.speaker_map[speaker]
        emb0 = st.fwd_embeds[0].clone()
        for key, tok_id in (("input_features", cfg.thinker_config.audio_token_index),
                            ("pixel_values", cfg.thinker_config.image_token_index),
                            ("pixel_values_videos", cfg.thinker_config.video_token_index)):
            if inputs.get(key) is not None:
                emb0[input_ids == tok_id] = 0
        gen0 = st.fwd_input_ids[1].to(input_ids.device)
        embed = self.thinker.get_input_embeddings()

        def tod1(x):
            return x.to(d1, non_blocking=False)

        talker_input_text_ids = torch.cat([input_ids, torch.full((1, 1), spk["bos_token"], dtype=torch.long,
                                           device=input_ids.device), gen0], dim=-1).to(d1)
        talker_input_ids = torch.cat([torch.full_like(input_ids, self.talker.codec_mask_token),
                                      torch.full((1, 1), self.talker.codec_pad_token, dtype=torch.long, device=input_ids.device),
                                      torch.full((1, 1), self.talker.codec_bos_token, dtype=torch.long, device=input_ids.device)],
                                     dim=1).to(d1)
        reply0 = tod1(st.fwd_last[1]) + tod1(st.fwd_embeds[1])
        bos_e = tod1(embed(torch.full((1, 1), spk["bos_token"], dtype=torch.long, device=self.embed_device)))
        talker_inputs_embeds = torch.cat([tod1(st.fwd_last[0]) + tod1(emb0), bos_e, reply0], dim=1)
        eos_e = tod1(embed(torch.full((1, 1), self.talker.text_eos_token, dtype=torch.long, device=self.embed_device)))
        pad_e = tod1(embed(torch.full((1, 1), self.talker.text_pad_token, dtype=torch.long, device=self.embed_device)))
        H = reply0.shape[-1]
        L = max(len(st.fwd_last) + 2, 2) + 4096
        buf = torch.empty((1, L, H), dtype=reply0.dtype, device=d1)
        filler = _ReplyFiller(st, buf, lambda f: tod1(st.fwd_last[f]) + tod1(st.fwd_embeds[f]), eos_e, pad_e, offset=2)
        talker_attention_mask = None
        if "attention_mask" in inputs:
            talker_attention_mask = torch.cat([inputs["attention_mask"], inputs["attention_mask"].new_ones((1, 2))],
                                              dim=1).to(d1)
        procs = [_BlockingProcessor(filler, vstream, first_index=-1)]
        tk = dict(max_new_tokens=talker_max_new_tokens, do_sample=not greedy, top_k=40, top_p=0.8,
                  temperature=0.9, eos_token_id=[8292, 8294], pad_token_id=self.talker.codec_pad_token,
                  repetition_penalty=1.05)
        mm = {k: (v.to(d1) if torch.is_tensor(v) else v) for k, v in inputs.items()
              if k in ("image_grid_thw", "video_grid_thw", "video_second_per_grid")}
        mm["use_audio_in_video"] = bool(inputs.get("pixel_values_videos") is not None and inputs.get("input_features") is not None)
        if inputs.get("feature_attention_mask") is not None:
            mm["audio_feature_lengths"] = torch.sum(inputs["feature_attention_mask"], dim=1).to(d1)
        from transformers import LogitsProcessorList
        with torch.cuda.device(d1):
            res = self.talker.generate(input_ids=talker_input_ids, input_text_ids=talker_input_text_ids,
                                       thinker_reply_part=buf, inputs_embeds=talker_inputs_embeds,
                                       attention_mask=talker_attention_mask, suppress_tokens=[self.talker.codec_bos_token],
                                       logits_processor=LogitsProcessorList(procs), **tk, **mm)
        codes = res[:, talker_input_ids.shape[1]:]
        eos = torch.tensor([8292, 8294], device=codes.device)
        is_eos = (codes.unsqueeze(-1) == eos).any(-1)[0]
        n = int(is_eos.nonzero()[0, 0]) if is_eos.any() else codes.shape[1]
        return codes[:, :n]

    # ---- Qwen3-Omni talker streaming (mirrors HF generate lines exactly)
    def _stream_talker_q3(self, inputs, st, speaker, talker_max_new_tokens, greedy, vstream):
        m, cfg = self.model, self.model.config
        d1 = self.talker_device
        input_ids = inputs["input_ids"]
        P = input_ids.shape[1]
        st.wait_forwards(1)
        st.wait_first_token()                         # gen token 0 (sampled after prefill)
        gen0 = st.first_token().to(input_ids.device)
        embed = self.thinker.get_input_embeddings()
        speaker_id = cfg.talker_config.speaker_id.get(speaker.lower())
        seq_part = torch.cat([input_ids, gen0], dim=1)
        thinker_embed = torch.cat([st.fwd_embeds[0], embed(gen0)], dim=1).to(d1)
        thinker_hidden = torch.cat([st.accept_hidden, torch.zeros_like(st.accept_hidden[:, :1])], dim=1).to(d1)
        tc = cfg.thinker_config
        mm_mask = ((seq_part == tc.audio_token_id) | (seq_part == tc.image_token_id) |
                   (seq_part == tc.video_token_id)).to(d1)
        att = inputs.get("attention_mask", input_ids.new_ones(input_ids.shape)).to(d1)
        ids1 = input_ids.to(d1)
        pos = torch.arange(P, device=d1).unsqueeze(0)
        ims = torch.where(ids1 == cfg.im_start_token_id, pos, pos.new_full((), -1))
        prev = torch.cummax(ims, dim=-1).values.clamp_min(0)
        role = ids1.gather(1, (prev + 1).clamp_max(P - 1))
        user_mask = (role == cfg.user_token_id) & att.bool()
        ulen = user_mask.sum(-1)
        mul = int(ulen.max().item())
        uidx = torch.where(user_mask, P + pos, pos).argsort(dim=-1)[:, -mul:]
        full_user = m._get_talker_user_parts(0, P, mm_mask, thinker_hidden, thinker_embed)
        user_embeds = full_user.gather(1, uidx.unsqueeze(-1).expand(-1, -1, full_user.shape[-1]))
        user_ids = ids1.gather(1, uidx)
        user_att = (torch.arange(mul, device=d1).unsqueeze(0) >= (mul - ulen).unsqueeze(1)).to(att.dtype)
        amask = (ids1[:, :-1] == cfg.im_start_token_id) & (ids1[:, 1:] == cfg.assistant_token_id)
        a_start = int(torch.nonzero(amask[0]).flatten()[-1].item())
        special = torch.tensor([[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]],
                               device=self.embed_device, dtype=torch.long)
        tts_bos, tts_eos, tts_pad = self.talker.text_projection(embed(special).to(d1)).chunk(3, dim=1)
        a_embeds, a_ids, _trailing = m._get_talker_assistant_parts(a_start, P + 1, speaker_id, thinker_embed,
                                                                   tts_pad, tts_bos, tts_eos)
        H = a_embeds.shape[-1]
        L = max_tokens_buf = 1 + 4096
        buf = torch.empty((1, L, H), dtype=a_embeds.dtype, device=d1)

        def tok_hidden(tok_ids):
            return self.talker.text_projection(embed(tok_ids.to(self.embed_device)).to(d1))

        filler = _TokenFiller(st, buf, tok_hidden, tts_eos, tts_pad)
        t_in_emb = torch.cat([user_embeds, a_embeds], dim=1)
        t_in_ids = torch.cat([user_ids, a_ids], dim=1)
        t_att = torch.cat([user_att, att.new_ones((1, a_embeds.shape[1]))], dim=1)
        vs = cfg.talker_config.text_config.vocab_size
        suppress = [i for i in range(vs - 1024, vs) if i != cfg.talker_config.codec_eos_token_id]
        tk = dict(max_new_tokens=talker_max_new_tokens, do_sample=not greedy, top_k=50, top_p=1.0, temperature=0.9,
                  eos_token_id=cfg.talker_config.codec_eos_token_id, repetition_penalty=1.05,
                  suppress_tokens=suppress, output_hidden_states=True, return_dict_in_generate=True)
        mm = {k: (v.to(d1) if torch.is_tensor(v) else v) for k, v in inputs.items()
              if k in ("image_grid_thw", "video_grid_thw", "video_second_per_grid")}
        mm["use_audio_in_video"] = bool(inputs.get("pixel_values_videos") is not None and inputs.get("input_features") is not None)
        if inputs.get("feature_attention_mask") is not None:
            mm["audio_feature_lengths"] = torch.sum(inputs["feature_attention_mask"], dim=1).to(d1)
        cap = _ResidualCapture(self.talker, vstream)
        from transformers import LogitsProcessorList
        try:
            with torch.cuda.device(d1):
                res = self.talker.generate(inputs_embeds=t_in_emb, trailing_text_hidden=buf,
                                           tts_pad_embed=tts_pad, talker_input_ids=t_in_ids, attention_mask=t_att,
                                           logits_processor=LogitsProcessorList([_BlockingProcessor(filler, None, -1)]),
                                           **tk, **mm)
        finally:
            cap.remove()
        codes = torch.stack([hid[-1] for hid in res.hidden_states if hid[-1] is not None], dim=1).transpose(1, 2)
        return codes


# ============================================================ streaming helpers
class _SeqCodeCapture:
    """Captures the codec tokens handed to the vocoder in the HF sequential path."""

    def __init__(self, ad: "QwenOmniAdapter"):
        self.q3 = ad.spec.name == "qwen3_omni_moe"
        self.cols: list[torch.Tensor] = []
        self.full = None
        if self.q3:
            def pre(mod, args, kwargs):
                rc = kwargs.get("residual_codes")
                if rc is not None:
                    self.cols.append(rc.detach().unsqueeze(-1).cpu())
            self.h = ad.talker.register_forward_pre_hook(pre, with_kwargs=True)
        else:
            def pre(mod, args, kwargs):
                c = args[0] if args else kwargs.get("code")
                if self.full is None:
                    self.full = c.detach().cpu()
            self.h = ad.vocoder.register_forward_pre_hook(pre, with_kwargs=True)

    def codes(self):
        if self.q3:
            return torch.cat(self.cols, dim=-1) if self.cols else None
        return self.full

    def remove(self):
        self.h.remove()


class _StreamState:
    def __init__(self):
        self.cv = threading.Condition()
        self.fwd_embeds: list[torch.Tensor] = []
        self.fwd_last: list[torch.Tensor] = []
        self.fwd_input_ids: list = []
        self.accept_hidden = None
        self.thinker_done = threading.Event()
        self.thinker_result = None

    def wait_forwards(self, n):
        with self.cv:
            self.cv.wait_for(lambda: len(self.fwd_last) >= n or self.thinker_done.is_set())

    def wait_first_token(self):
        # gen token 0 is visible as forward-1 input, or in the final sequences
        with self.cv:
            self.cv.wait_for(lambda: len(self.fwd_input_ids) >= 2 or self.thinker_done.is_set())

    def first_token(self):
        if len(self.fwd_input_ids) >= 2 and self.fwd_input_ids[1] is not None:
            return self.fwd_input_ids[1]
        raise RuntimeError("thinker produced a single token; streaming needs >=2")


class _ReplyFiller:
    """Qwen2.5: buffer[m] = hidden+embed of thinker forward m+offset; at finish eos, pads."""

    def __init__(self, st, buf, make, eos_e, pad_e, offset=2):
        self.st, self.buf, self.make, self.eos_e, self.pad_e, self.off = st, buf, make, eos_e, pad_e, offset
        self.filled = 0
        self.final = False

    def ensure(self, idx: int):
        st = self.st
        while self.filled <= idx and not self.final:
            with st.cv:
                st.cv.wait_for(lambda: len(st.fwd_last) > self.filled + self.off or st.thinker_done.is_set())
                n_avail = len(st.fwd_last)
                done = st.thinker_done.is_set()
            while self.filled + self.off < n_avail and self.filled < self.buf.shape[1]:
                self.buf[:, self.filled] = self.make(self.filled + self.off)[:, -1]
                self.filled += 1
            if done:
                N = len(st.fwd_last)                        # thinker forwards == generated tokens
                self.filled = min(self.filled, N - 2)
                self.buf[:, N - 2] = self.eos_e[:, 0]
                self.buf[:, N - 1:] = self.pad_e[:, 0]
                self.final = True


class _TokenFiller:
    """Qwen3: buffer[j] = text_projection(embed(gen token j+1)); last token -> tts_eos, then pad."""

    def __init__(self, st, buf, tok_hidden, tts_eos, tts_pad):
        self.st, self.buf, self.tok_hidden, self.eos, self.pad = st, buf, tok_hidden, tts_eos, tts_pad
        self.filled = 0
        self.final = False

    def ensure(self, idx: int):
        st = self.st
        while self.filled <= idx and not self.final:
            with st.cv:
                # gen token j+1 is the input of forward j+2
                st.cv.wait_for(lambda: len(st.fwd_input_ids) > self.filled + 2 or st.thinker_done.is_set())
                known = list(st.fwd_input_ids)
                done = st.thinker_done.is_set()
            while self.filled + 2 < len(known):
                self.buf[:, self.filled] = self.tok_hidden(known[self.filled + 2])[:, -1]
                self.filled += 1
            if done:
                seq = st.thinker_result.sequences
                N = len(known)                               # forwards; gen tokens = N
                # tokens fed (gen 1..N-2) are filled; final token N-1 -> tts_eos
                self.buf[:, N - 2] = self.eos[:, 0]
                self.buf[:, N - 1:] = self.pad[:, 0]
                self.filled = N - 2
                self.final = True


class _BlockingProcessor:
    """LogitsProcessor that (a) blocks until the next talker step's thinker input is ready
    and (b) forwards newly generated codec tokens to the vocoder streamer."""

    def __init__(self, filler, vstream, first_index: int):
        self.filler, self.vstream, self.first_index = filler, vstream, first_index
        self.calls = 0

    def __call__(self, input_ids, scores):
        self.calls += 1
        # after `calls` talker forwards (prefill counts as one) the next decode step reads
        # buffer[calls - 1] (Qwen2.5: thinker_reply_part view head; Qwen3: trailing[generation_step])
        self.filler.ensure(self.calls - 1)
        if self.vstream is not None and self.calls > 1:
            self.vstream.push(input_ids[:, -1:])
        return scores


class _ResidualCapture:
    """Qwen3: residual (multi-codebook) codes of step t-1 are passed into talker forward t."""

    def __init__(self, talker, vstream):
        self.vstream = vstream

        def pre(mod, args, kwargs):
            rc = kwargs.get("residual_codes")
            if rc is not None and vstream is not None:
                vstream.push(rc.unsqueeze(-1))           # [1, Q, 1]
        self.h = talker.register_forward_pre_hook(pre, with_kwargs=True)

    def remove(self):
        self.h.remove()


class _VocoderStreamer:
    """Two-phase low-TTFA chunked vocoder on the talker GPU (zero 3rd-thread GIL/GPU contention).

    * ``chunk=None``: single full decode after the talker finishes (bit-identical to HF).
    * ``chunk > 0``: immediately decodes the first ``first_chunk`` codec tokens as soon as
      they arrive (yielding ultra-low TTFA with zero GPU1 stream contention), then buffers
      subsequent chunks cleanly (or decodes every ``chunk`` tokens for causal Qwen3 code2wav)
      and emits the remainder in one batched pass upon talker completion.
    """

    def __init__(self, ad: QwenOmniAdapter, st, pr: StageProbe, chunk, left_ctx, first_chunk):
        self.ad, self.pr = ad, pr
        self.chunk, self.left, self.first = chunk, left_ctx, first_chunk or chunk
        self.codes: list[torch.Tensor] = []
        self.wavs: list[torch.Tensor] = []
        self.done_upto = 0
        self.first_audio_t = None
        self.n_chunks = 0
        self.dev = ad.talker_device
        self.is_q3 = ad.spec.name == "qwen3_omni_moe"
        self._pushed = 0

    def push(self, code_col: torch.Tensor):
        if not self.chunk:
            return
        self._pushed += 1
        self.codes.append(code_col)
        pending = len(self.codes) - self.done_upto
        target = self.first if self.done_upto == 0 else self.chunk
        if pending >= target:
            self._decode_upto(len(self.codes))

    def _decode(self, codes_window: torch.Tensor, ctx: int) -> torch.Tensor:
        ad = self.ad
        voc = ad.vocoder
        if self.is_q3:
            wav = voc(codes_window)                       # [1,1,S]
            return wav[..., ctx * int(voc.total_upsample):].reshape(-1).float()
        spk = ad.model.speaker_map[ad.spec.default_speaker]
        cond = spk["cond"].to(self.dev).float().expand(1, -1)
        ref = spk["ref_mel"].to(self.dev).float().expand(1, -1, -1)
        wav = voc(codes_window, conditioning=cond, reference_mel=ref).reshape(-1).float()
        if ctx:
            frac = ctx / codes_window.shape[-1]
            wav = wav[int(round(frac * wav.numel())):]
        return wav

    def _decode_upto(self, n: int):
        start = self.done_upto
        ctx = min(self.left, start)
        win = torch.cat(self.codes[start - ctx:n], dim=-1)
        if not self.is_q3:
            win = win.reshape(1, -1)
        with torch.cuda.device(self.dev), torch.no_grad():
            wav = self._decode(win, ctx)
        torch.cuda.synchronize(self.dev)
        if self.first_audio_t is None:
            self.first_audio_t = self.pr.now()
        self.wavs.append(wav.cpu())
        self.n_chunks += 1
        self.done_upto = n

    def finish(self, codes_full: torch.Tensor | None) -> torch.Tensor:
        if not self.chunk:
            ad = self.ad
            with torch.cuda.device(self.dev), torch.no_grad():
                if self.is_q3:
                    wav = ad.vocoder.chunked_decode(codes_full, chunk_size=300, left_context_size=25).reshape(-1).float()
                else:
                    spk = ad.model.speaker_map[ad.spec.default_speaker]
                    wav = ad.vocoder(codes_full, conditioning=spk["cond"].to(self.dev).float().expand(1, -1),
                                     reference_mel=spk["ref_mel"].to(self.dev).float().expand(1, -1, -1)
                                     ).reshape(-1).float()
            torch.cuda.synchronize(self.dev)
            self.first_audio_t = self.pr.now()
            self.n_chunks = 1
            return wav.cpu()
        n_valid = codes_full.shape[-1] if codes_full is not None else len(self.codes)
        if codes_full is not None:
            for j in range(self._pushed, n_valid):
                self.codes.append(codes_full[..., j:j + 1])
            self.codes = self.codes[:n_valid]
        if self.done_upto < len(self.codes):
            self._decode_upto(len(self.codes))
        return torch.cat(self.wavs) if self.wavs else torch.zeros(0)

    def close(self):
        pass


# ================================================================= media utils
def _load_audio_16k(path) -> "np.ndarray":
    import numpy as np
    import soundfile as sf
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(-1)
    if sr != 16000:
        import torchaudio.functional as AF
        wav = AF.resample(torch.from_numpy(wav), sr, 16000).numpy()
    return wav.astype(np.float32)


def _load_video_audio_16k(path) -> "np.ndarray | None":
    """Extract mono 16 kHz float32 audio track from a video file via PyAV (returns None if silent/no track)."""
    import av
    import numpy as np
    try:
        c = av.open(str(path))
        if not c.streams.audio:
            c.close()
            return None
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        chunks = []
        for fr in c.decode(audio=0):
            for rfr in resampler.resample(fr):
                chunks.append(rfr.to_ndarray().reshape(-1))
        c.close()
        if not chunks:
            return None
        return np.concatenate(chunks).astype(np.float32)
    except Exception:
        return None


def _load_video_frames(path, fps: float = 2.0, max_frames: int = 64):
    """Returns uint8 tensor [T, C, H, W] sampled at ``fps`` (PyAV via torchvision)."""
    import av
    import numpy as np
    c = av.open(str(path))
    s = c.streams.video[0]
    src_fps = float(s.average_rate or 24)
    step = max(int(round(src_fps / fps)), 1)
    frames = []
    for i, fr in enumerate(c.decode(video=0)):
        if i % step == 0:
            frames.append(fr.to_ndarray(format="rgb24"))
        if len(frames) >= max_frames:
            break
    c.close()
    if len(frames) % 2:                       # temporal patch size 2
        frames.append(frames[-1])
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()


def _register_and_enable_zip_attention(model: nn.Module, min_seq: int = 256) -> bool:
    """Register a runtime 'zipomni' attention handler in HF ALL_ATTENTION_FUNCTIONS (zero disk edits)."""
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from zipomni.kernels.zip_attn import zip_attention_bhsd

        sdpa_fn = ALL_ATTENTION_FUNCTIONS["sdpa"]

        def _zipomni_attn_forward(
            module, query, key, value, attention_mask, dropout=0.0, scaling=None,
            is_causal=None, position_bias=None, cache=None, **kwargs,
        ):
            if (
                cache is None
                and attention_mask is None
                and position_bias is None
                and not kwargs.get("output_attentions", False)
                and query.is_cuda
                and query.ndim == 4
                and query.shape[3] == 128
                and query.shape[2] == key.shape[2]
                and query.shape[2] >= min_seq
            ):
                causal_flag = bool(getattr(module, "is_causal", True)) if is_causal is None else bool(is_causal)
                out = zip_attention_bhsd(query, key, value, causal=causal_flag, min_seq=min_seq)
                return out.transpose(1, 2).contiguous(), None
            return sdpa_fn(
                module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                is_causal=is_causal, position_bias=position_bias, cache=cache, **kwargs,
            )

        ALL_ATTENTION_FUNCTIONS["zipomni"] = _zipomni_attn_forward
        # Point thinker text config to "zipomni" (safe fallback to SDPA for decode/short/masked/D!=128)
        for sub in (getattr(model, "thinker", None),):
            if sub is not None and hasattr(sub, "model") and hasattr(sub.model, "config"):
                sub.model.config._attn_implementation = "zipomni"
                for lyr in getattr(sub.model, "layers", []):
                    if hasattr(lyr, "self_attn") and hasattr(lyr.self_attn, "config"):
                        lyr.self_attn.config._attn_implementation = "zipomni"
        return True
    except Exception:
        return False


def _pct(xs, q):
    if not xs:
        return None
    import numpy as np
    return float(np.percentile(xs, q))
