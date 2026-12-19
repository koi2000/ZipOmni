"""ZipOmni configuration dataclasses (model-agnostic).

* :class:`PrecisionPolicy` - which Zip representation each eligible nn.Linear / expert / attention uses.
* :class:`PPConfig`        - pipeline-parallel layout (Layer-PP splits, micro-batches, Stage-PP placement).
* :class:`PowerConfig`     - knobs consumed by ``zipomni.power`` (ZipPower governor).
* :class:`ZipOmniConfig`   - top-level bundle (+ per-stage overrides by stage name).
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any

LINEAR_MODES = (
    "bf16", "zipfloat", "ziptc_plain", "ziptc_topk", "ziptc_perrow", "auto", "hybrid_exact_decode",
    # ZipOmni multi-precision TC engines
    "zipscale_fp16", "zipscale_fp8", "zipmp_4pipe", "int4_2sfwht",
)
ATTN_MODES = ("sdpa", "ziptc_v3", "ziptc_ring", "v5_h_int4", "v5_full_int4", "auto")
MOE_MODES = ("bf16", "ziptc", "zipfloat")
WIRE_CODECS = ("none", "zipact", "zipfloat", "zipdelta_wire")
OFFLOAD_FORMATS = ("bf16", "ziptc", "zipfloat")
ZIPOMNI_PROFILES = ("lossless", "ultrafid", "balanced", "turbo")


@dataclass
class PrecisionPolicy:
    """Per-module precision selection for ``zipify_module``.

    linear_mode:
      * ``auto``               - ZipTC weights (1.016 B/elem); M<=decode_max_m -> W8A16 GEMV (BF16 activations),
                                  M>decode_max_m -> INT8 TC GEMM (+Compact Top-K outlier epilogue if topk>0).
      * ``zipfloat``           - lossless ZipFloat weights (~1.45x); decode via fused Triton decode-GEMV,
                                  prefill via on-the-fly bit-exact BF16 reconstruction + cuBLAS.
      * ``hybrid_exact_decode``- ZipFloat (bit-exact) weights for decode, ZipTC INT8 TC for prefill
                                  (stores both; for ablation of exact decode).
      * ``bf16`` / ``ziptc_plain`` / ``ziptc_topk`` / ``ziptc_perrow`` - fixed ablation paths.
    """

    linear_mode: str = "auto"
    decode_max_m: int = 0  # 0 = size-aware default (8 for N*K<32M else 4)
    topk: int | str = "auto"  # outlier channels for Compact Top-K epilogue: int (multiple of 32), 0, or "auto"
    bk: int = 128  # ZipTC K-block for per-block scales
    min_features: int = 512  # skip Linear with N or K below this
    skip_names: tuple[str, ...] = (
        "lm_head", "embed", "norm", "router", "gate.weight", "shared_expert_gate", "codec_head",
        "time_embed", "pos_embed", "proj_out", "patch_embed",
    )
    skip_exact_names: tuple[str, ...] = ()
    zipfloat_names: tuple[str, ...] = ()  # name patterns forced to lossless ZipFloat (sensitive heads/vocoders)
    attn_mode: str = "auto"
    attn_min_seq: int = 256
    moe_mode: str = "ziptc"
    keep_bf16_fallback: bool = False  # keep original weight on CPU for debugging (costs host RAM)
    # ZipOmni sensitivity-aware routing knobs
    layer0_mode: str | None = None    # e.g. "zipscale_fp16" or "zipscale_fp8" to anchor DiT L0 (+5.88 dB!)
    sensitive_mode: str = "zipscale_fp16"  # mode for sensitive blocks (L0, audio branch, AdaLN, etc.)
    profile: str | None = None        # optional canonical ZipOmni profile tag: lossless|ultrafid|balanced|turbo

    def __post_init__(self):
        if self.linear_mode not in LINEAR_MODES:
            raise ValueError(f"linear_mode {self.linear_mode!r} not in {LINEAR_MODES}")
        if self.attn_mode not in ATTN_MODES:
            raise ValueError(f"attn_mode {self.attn_mode!r} not in {ATTN_MODES}")
        if self.moe_mode not in MOE_MODES:
            raise ValueError(f"moe_mode {self.moe_mode!r} not in {MOE_MODES}")


@dataclass
class PPConfig:
    """Pipeline parallelism.

    Layer-PP: ``layer_split=[L_0,..,L_{P-1}]`` (asymmetric allowed, e.g. from ZipPower Freq-Balanced PP);
    ``devices`` lists the P GPUs. ``schedule`` in {"gpipe", "1f1b"} (inference: both are fill-drain
    forward pipelines; 1f1b bounds in-flight micro-batches to P). Stage-PP: ``stage_devices`` maps
    StageDAG node name -> device string.
    """

    devices: tuple[str, ...] = ("cuda:0", "cuda:1")
    layer_split: tuple[int, ...] | None = None  # None -> uniform
    num_microbatches: int = 4
    schedule: str = "1f1b"
    wire_codec: str = "none"  # inter-GPU activation codec
    transport: str = "auto"  # "auto" | "peer" | "pinned" | "shm"
    chunk_bytes: int = 8 << 20
    stage_devices: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if self.wire_codec not in WIRE_CODECS:
            raise ValueError(f"wire_codec {self.wire_codec!r} not in {WIRE_CODECS}")
        if self.schedule not in ("gpipe", "1f1b"):
            raise ValueError("schedule must be gpipe or 1f1b")

    def resolve_split(self, num_layers: int) -> list[int]:
        P = len(self.devices)
        if self.layer_split is not None:
            split = list(self.layer_split)
            if len(split) != P or sum(split) != num_layers or min(split) < 0:
                raise ValueError(f"layer_split {split} invalid for {num_layers} layers on {P} devices")
            return split
        base, rem = divmod(num_layers, P)
        return [base + (1 if i < rem else 0) for i in range(P)]

    @staticmethod
    def split_from_weights(num_layers: int, weights: list[float]) -> list[int]:
        """Proportional (largest-remainder) split; weights = relative per-GPU throughput."""
        tot = float(sum(weights))
        raw = [num_layers * w / tot for w in weights]
        split = [int(r) for r in raw]
        order = sorted(range(len(raw)), key=lambda i: raw[i] - split[i], reverse=True)
        for i in order[: num_layers - sum(split)]:
            split[i] += 1
        return split


@dataclass
class PowerConfig:
    enable: bool = False
    telemetry_hz: float = 10.0
    interleave: bool = True  # Watt-balanced HIGH_PWR <-> LOW_PWR interleaving
    chunk_budget_ms: float = 40.0  # sub-PMU-window HIGH_PWR compute chunk
    pmu_window_ms: float = 100.0
    freq_balanced_pp: bool = True
    thermal_guard_c: float = 80.0
    pwrcap_guard_pct: float = 90.0
    offload_tdm: bool = True  # defer offload DMA while PP transfer is on the bus


@dataclass
class OffloadConfig:
    enable: bool = False
    fmt: str = "ziptc"  # "bf16" | "ziptc" | "zipfloat"
    prefetch_depth: int = 2
    pin_memory: bool = True

    def __post_init__(self):
        if self.fmt not in OFFLOAD_FORMATS:
            raise ValueError(f"offload fmt {self.fmt!r} not in {OFFLOAD_FORMATS}")


@dataclass
class ZipOmniConfig:
    precision: PrecisionPolicy = field(default_factory=PrecisionPolicy)
    pp: PPConfig = field(default_factory=PPConfig)
    power: PowerConfig = field(default_factory=PowerConfig)
    offload: OffloadConfig = field(default_factory=OffloadConfig)
    stage_precision: dict[str, PrecisionPolicy] = field(default_factory=dict)  # per-StageDAG-node overrides
    seed: int = 0

    def precision_for(self, stage: str | None) -> PrecisionPolicy:
        return self.stage_precision.get(stage, self.precision) if stage else self.precision

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str, **kw)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ZipOmniConfig":
        d = dict(d)
        sp = {k: PrecisionPolicy(**_tuplify(v)) for k, v in d.pop("stage_precision", {}).items()}
        return cls(
            precision=PrecisionPolicy(**_tuplify(d.pop("precision", {}))),
            pp=PPConfig(**_tuplify(d.pop("pp", {}))),
            power=PowerConfig(**d.pop("power", {})),
            offload=OffloadConfig(**d.pop("offload", {})),
            stage_precision=sp,
            **d,
        )

    @classmethod
    def preset(cls, name: str) -> "ZipOmniConfig":
        """Named ablation presets used by baselines/benchmarks."""
        name = name.lower()
        if name == "bf16":
            return cls(precision=PrecisionPolicy(linear_mode="bf16", attn_mode="sdpa", moe_mode="bf16"))
        if name == "zipfloat_only":
            return cls(precision=PrecisionPolicy(linear_mode="zipfloat", attn_mode="sdpa", moe_mode="zipfloat"))
        if name == "ziptc_only":
            return cls(precision=PrecisionPolicy(linear_mode="auto", attn_mode="auto", moe_mode="ziptc"))
        if name == "zipomni_nopower":
            return cls(precision=PrecisionPolicy(), pp=PPConfig(wire_codec="zipact"))
        if name in ("zipomni", "full"):
            return cls(precision=PrecisionPolicy(), pp=PPConfig(wire_codec="zipact"), power=PowerConfig(enable=True))
        if name in ZIPOMNI_PROFILES:
            return cls.from_profile(name)
        raise KeyError(name)

    @classmethod
    def from_profile(cls, profile: str, *, strict_bit_exact: bool = False) -> "ZipOmniConfig":
        """Build a canonical ZipOmni config from ``--profile {lossless, ultrafid, balanced, turbo}``."""
        p = profile.strip().lower()
        if p not in ZIPOMNI_PROFILES:
            raise ValueError(f"Unknown ZipOmni profile {profile!r}; expected one of {ZIPOMNI_PROFILES}")
        if p == "lossless":
            # 0-bit lossless OS-ZipFloat for AR/TextEnc/Audio/Talker/Vocoder;
            # ZipScale-FP16 (0-bit mantissa loss, 323.6 TF) for compute-bound DiT/Prefill unless strict_bit_exact.
            dit_mode = "zipfloat" if strict_bit_exact else "zipscale_fp16"
            return cls(
                precision=PrecisionPolicy(
                    linear_mode="zipfloat", attn_mode="sdpa", moe_mode="zipfloat",
                    layer0_mode=dit_mode, sensitive_mode="zipfloat", profile="lossless",
                ),
                stage_precision={
                    "TEXT_ENCODER": PrecisionPolicy(linear_mode="zipfloat", attn_mode="sdpa", profile="lossless"),
                    "DIT_GEN": PrecisionPolicy(linear_mode=dit_mode, attn_mode="sdpa", layer0_mode=dit_mode, profile="lossless"),
                    "THINKER": PrecisionPolicy(linear_mode="zipfloat", attn_mode="sdpa", moe_mode="zipfloat", profile="lossless"),
                    "TALKER": PrecisionPolicy(linear_mode="zipfloat", attn_mode="sdpa", moe_mode="zipfloat", profile="lossless"),
                    "VOCODER": PrecisionPolicy(linear_mode="bf16", attn_mode="sdpa", profile="lossless"),
                },
                pp=PPConfig(wire_codec="zipdelta_wire"),
                power=PowerConfig(enable=True),
            )
        if p == "ultrafid":
            # L0 & Audio/Talker/Vocoder protected (ZipScale-FP16 / OS-ZipFloat), body on ZipScale-FP8 (391.6 TF)
            return cls(
                precision=PrecisionPolicy(
                    linear_mode="zipscale_fp8", attn_mode="ziptc_ring", moe_mode="ziptc",
                    layer0_mode="zipscale_fp16", sensitive_mode="zipscale_fp16", profile="ultrafid",
                ),
                stage_precision={
                    "TEXT_ENCODER": PrecisionPolicy(linear_mode="zipscale_fp16", attn_mode="sdpa", profile="ultrafid"),
                    "ENCODER": PrecisionPolicy(linear_mode="bf16", attn_mode="sdpa", profile="ultrafid"),
                    "DIT_GEN": PrecisionPolicy(
                        linear_mode="zipscale_fp8", attn_mode="ziptc_ring",
                        layer0_mode="zipscale_fp16", sensitive_mode="zipscale_fp16", profile="ultrafid",
                    ),
                    "THINKER": PrecisionPolicy(linear_mode="auto", topk=64, attn_mode="sdpa", moe_mode="ziptc", profile="ultrafid"),
                    # Talker is small (~1.5 GiB) and runs 200-400 sequential M=1 steps: keep BF16 for bit-exact audio & zero launch overhead
                    "TALKER": PrecisionPolicy(linear_mode="bf16", attn_mode="sdpa", moe_mode="bf16", profile="ultrafid"),
                    "VOCODER": PrecisionPolicy(linear_mode="bf16", attn_mode="sdpa", profile="ultrafid"),
                },
                pp=PPConfig(wire_codec="zipdelta_wire"),
                power=PowerConfig(enable=True),
            )
        if p == "balanced":
            # Sweet-spot Pareto: L0 ZipScale-FP16, body ZipScale-FP8 / P6+++ INT8 + V3+++ INT8 Attn;
            # Multimodal Vision/Audio Encoders protected in BF16 (avoids ViT outlier drift, <1.6 GiB!)
            return cls(
                precision=PrecisionPolicy(
                    linear_mode="zipscale_fp8", attn_mode="ziptc_ring", moe_mode="ziptc",
                    layer0_mode="zipscale_fp16", sensitive_mode="zipscale_fp8", profile="balanced",
                ),
                stage_precision={
                    "TEXT_ENCODER": PrecisionPolicy(linear_mode="zipscale_fp8", attn_mode="sdpa", profile="balanced"),
                    "ENCODER": PrecisionPolicy(linear_mode="bf16", attn_mode="sdpa", profile="balanced"),
                    "DIT_GEN": PrecisionPolicy(
                        linear_mode="zipscale_fp8", attn_mode="ziptc_ring",
                        layer0_mode="zipscale_fp16", sensitive_mode="zipscale_fp8", profile="balanced",
                    ),
                    "THINKER": PrecisionPolicy(linear_mode="auto", topk=64, attn_mode="sdpa", moe_mode="ziptc", profile="balanced"),
                    "TALKER": PrecisionPolicy(linear_mode="auto", topk=64, attn_mode="sdpa", moe_mode="ziptc", profile="balanced"),
                    "VOCODER": PrecisionPolicy(linear_mode="bf16", attn_mode="sdpa", profile="balanced"),
                },
                pp=PPConfig(wire_codec="zipdelta_wire"),
                power=PowerConfig(enable=True),
            )
        # turbo: L0 mandatory anchor (ZipScale-FP8/FP16), body 2S-FWHT INT4 (800-918 TOPS) + V5-Full INT4 Attn (571 TF)
        return cls(
            precision=PrecisionPolicy(
                linear_mode="int4_2sfwht", attn_mode="v5_full_int4", moe_mode="ziptc",
                layer0_mode="zipscale_fp8", sensitive_mode="zipscale_fp8", profile="turbo",
            ),
            stage_precision={
                "TEXT_ENCODER": PrecisionPolicy(linear_mode="zipscale_fp8", attn_mode="sdpa", profile="turbo"),
                "ENCODER": PrecisionPolicy(linear_mode="bf16", attn_mode="sdpa", profile="turbo"),
                "DIT_GEN": PrecisionPolicy(
                    linear_mode="int4_2sfwht", attn_mode="v5_full_int4",
                    layer0_mode="zipscale_fp8", sensitive_mode="zipscale_fp8", profile="turbo",
                ),
                "THINKER": PrecisionPolicy(linear_mode="auto", attn_mode="auto", moe_mode="ziptc", profile="turbo"),
                "TALKER": PrecisionPolicy(linear_mode="auto", attn_mode="sdpa", moe_mode="ziptc", profile="turbo"),
                "VOCODER": PrecisionPolicy(linear_mode="bf16", attn_mode="sdpa", profile="turbo"),
            },
            pp=PPConfig(wire_codec="zipdelta_wire"),
            power=PowerConfig(enable=True),
        )


def _tuplify(d: dict) -> dict:
    return {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}
