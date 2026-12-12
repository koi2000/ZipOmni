# ZipOmni Architecture Guide

**ZipOmni** is a model-agnostic, zero-calibration serving framework for omni-modal foundation models (`Qwen2.5-Omni-3B/7B`, `Qwen3-Omni-30B-A3B`, `MiniCPM-o 2.6`, `Wan2.1-T2V-1.3B`, `MiniMax-H3`). It breaks the simultaneous **memory-bandwidth**, **compute**, **P2P=False communication**, and **power-cap downclocking** walls of omni-modal inference through three tightly integrated, general pillars.

---

## 1. Pillar 1: Unified Dual-Regime Zip Execution (`zipomni/kernels/`)

Instead of keeping separate weight formats for memory-bound decode and compute-bound prefill/DiT, ZipOmni compresses stock BF16 weights **online (zero calibration, layer-by-layer from CPU onto GPU)** into ONE unified layout:

| Component | Module | Format & Ratio | Decode / Memory-Bound Path | Prefill / Encoder / DiT Compute Path |
|---|---|---|---|---|
| **Dense Linear** | `zip_linear.py` (`ZipLinear`) | `ZipTC` `1.016 B/elem` (**1.97×**) or lossless `ZipFloat` (**1.40–1.44×**) | `real_gemv_decode_into` (W8A16 fused GEMV, $M \le M^*$) or bit-exact `_zf_decode_gemv_kernel` | `real_gemm_topk_compact_into` (SM89 INT8 TC + Zero-Duplicate BF16 Top-$K$ epilogue) or `gemm_perrow_*` |
| **MoE Experts** | `zip_moe.py` (`ZipMoEExperts`) | Contiguous `[E, 2I, H]` & `[E, H, I]` `ZipTC` (**1.97×**) | Active-expert W8A16 GEMV ($T \le 8$, touches only top-$k$ experts) | Token-sorted `ziptc_moe_grouped_gemm` (ragged INT8 TC grouped GEMM) |
| **Attention** | `zip_attn.py` (`ZipAttention`) | Online INT8 Q/K/V + Global Smooth-$K$ | Automatic lossless PyTorch SDPA ($S_q < 256$ or $D \neq 128$) | `V3+++` Continuous-FP32 Direct-NHD INT8 (bidir $D=128$) & `ziptc_attn_v3` (causal GQA $D=128$) |
| **Wire / Offload Codec** | `zip_codec.py` | `ZipAct` (**1.97×** wire INT8) / `ZipFloat` (**1.40×** bit-exact) | Bit-exact `ZipFloat` or `ZipAct` compression prior to PCIe DMA | Same codec on GPU-to-GPU activation & KV handoffs |

---

## 2. Pillar 2: StageDAG, Pipeline Parallelism & ZipConnector (`zipomni/runtime/`)

Modeled against `vLLM-Omni` and `SGLang-Omni`, `StageDAG` decomposes any omni model into typed stages:
```text
[ENCODER (HIGH_PWR)] -> [THINKER_PREFILL (HIGH_PWR)] -> [THINKER_DECODE (LOW_PWR)]
                                                               |  (streaming chunks)
                                                               v
                                              [TALKER (LOW_PWR)] -> [DIT_GEN / VOCODER]
```

- **Disaggregated Stage-PP (`StagePPEngine`) & Streaming Hand-Off**: Runs each stage on a dedicated worker thread & CUDA stream with bounded queues; streaming stages yield micro-chunks so Talker and Vocoder start immediately (slashing TTFA and RTF).
- **Intra-Stage Layer-PP (`ZipPPEngine`)**: Partitions transformer layers across $P$ GPUs using an **arbitrary asymmetric split** `[L_0, ..., L_{P-1}]` (updatable online via `set_split()`), overlapping compute streams with dedicated copy streams under a bounded-inflight `1F1B` forward schedule.
- **`ZipConnector` & `ZipPipe-SHM`**: Eliminates slow serialized `P2P=False` transfers by packing multi-tensor payloads into a single 16-byte-aligned flat buffer and pipelining 8 chunks across dedicated D2H + H2D streams (or 18 GB/s full-duplex POSIX SHM ring in multi-process mode), with optional `zipact` (`1.97×`) or bit-exact `zipfloat` (`1.40×`) wire compression.
- **`ZipLayerOffloader` + PCIe TDM**: Double-buffered async pinned-host -> GPU layer streaming transferring `ZipTC` (`1.97×` smaller) or `ZipFloat` (`1.44×` lossless) layers; a global PCIe TDM arbiter defers background offload H2D whenever `ZipConnector` actively holds the PCIe bus.

---

## 3. Pillar 3: Unprivileged Power-Aware Anti-Throttling (`zipomni/power/`)

Operating strictly with unprivileged 10 Hz `pynvml` telemetry (zero root clock locks or TDP edits), `ZipPowerGovernor` tackles GPU downclocking via three general mechanisms:

1. **Power-Aware Unified Roofline (`roofline.py`)**: Couples hardware bandwidth/compute ceilings with firmware PMU power-averaging clock response $f_g(\bar{P}_g(t; \tau_{\text{PMU}}))$ and silicon binning $\beta_g$.
2. **Watt-Balanced Heterogeneous Micro-Batch Interleaving (`PowerAwareScheduler` + `HeadroomGuard`)**: Bounds `HIGH_PWR` compute bursts (Prefill, Vision/Audio Encoders, DiT) to sub-PMU-window quanta (`4–8 ms`) and interleaves `LOW_PWR` micro-steps (AR Decode, Talker, Vocoder, DMA) in between, collapsing `SW_Power_Cap` duty cycle, lifting sustained SM clocks, and slashing decode P99 ITL.
3. **Frequency-Balanced Asymmetric Layer-PP (`FreqBalancedPP`)**: Calibrates per-GPU sustained power-capped rates $r_g$ and fixed stage costs $c_g$ (via a 3-second dual-GPU probe + online EMA with hysteresis) to solve $\min_{\sum L_g = L} \max_g (c_g + L_g / r_g)$, eliminating silicon-binning and thermal pipeline bubbles.
