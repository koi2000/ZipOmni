# ZipOmni Architecture Guide

**ZipOmni** is a unified, zero-calibration, multi-precision Tensor Core and systems runtime for omni-modal understanding and video/audio–video generation models across single- and dual-GPU commodity workstations (`P2P=False` PCIe Gen4).

Supported model families:
- **End-to-End Multimodal Thinker–Talker–Vocoder Omni**: `Qwen2.5-Omni-3B`, `Qwen2.5-Omni-7B`, `Qwen3-Omni-30B-A3B-Instruct` (128-expert MoE)
- **Full-Duplex & Hybrid Multimodal VLMs**: `MiniCPM-o 2.6` (Qwen2.5-7B), `MiniCPM-o 4.5` (Qwen3-8B), `Qwen3.5-9B` (24L Gated-DeltaNet + 8L Full-Attention)
- **Video & Joint Audio–Video Diffusion Transformers (Regular 20–50 NFE & 4–8 Step Distilled)**: `Wan2.1-T2V-1.3B` (+ CausVid 4-step), `Wan2.2-TI2V-5B` (+ Turbo 4-step), `MiniMax-H3 FL2VA` (37.8B, 20-NFE & 4/8-step Turbo-SLA / v1.3 / v1.0)

---

## High-Level System Architecture

```mermaid
flowchart TB
    subgraph Profiles["Canonical Sensitivity-Aware Profiles (--profile)"]
        P1["lossless (OS-ZipFloat / ZipScale-FP16)"]
        P2["ultrafid (L0 & Talker Protected + FP8/INT8)"]
        P3["balanced (Pareto Sweet Spot)"]
        P4["turbo (L0 Anchor + 2S-FWHT INT4 + V5-Full INT4)"]
    end

    subgraph Pillar1["Pillar 1: Unified Multi-Precision Tensor Core & Zip Engines"]
        TC["tc_dispatcher.py (Layer & Modality Auto-Router)"]
        ZL["ZipLinear (W8A16 Decode GEMV + INT8 TC Top-K Prefill)"]
        ZFP["ZipScale-FP8 (391 TF) / ZipScale-FP16 (324 TF) / ZipMP-4Pipe / 2S-FWHT INT4"]
        ZMOE["ZipMoEExperts (Zero-Sync Batched Active-Expert Triton + Grouped INT8 GEMM)"]
        ZATTN["UnifiedTCAttention (SDPA / V3+++ INT8 / V5-H / V5-Full INT4 / SLA Ring)"]
        H3["MiniMax-H3 Backend (ZipMP-I8++ / Fused Dynamic LoRA / Sparse-SHM / Raw-C16F VAE)"]
    end

    subgraph Pillar2["Pillar 2: Omni Runtime, Memory & Inter-GPU Fabric"]
        DAG["StageDAG + MultiProcessStagePP (GIL-Free 2-Process Thinker||Talker)"]
        DG["ZipDecodeGraph (StaticCache + CUDA Graph M=1 Decode)"]
        VMM["StageVMMManager (UnifiedVMMPool: 2 MiB CUDA VMM Slabs, 0 VA Churn)"]
        GC["ElasticGreenContext (CUDA 13.2 96:32 SM Split + GreenScale Admission Law)"]
        CONN["ZipConnector / ZipPipe-SHM / ZipDelta-Wire (P2P=False PCIe Gen4)"]
        OFF["ZipLayerOffloader + Halo-4 Parallel FP32/Raw-C16F VAE"]
    end

    subgraph Pillar3["Pillar 3: Unprivileged ZipPower Anti-Throttling"]
        NVML["40 Hz Unprivileged pynvml Telemetry + 6-Plane Roofline Classifier"]
        GOV["ZipPowerGovernor (Sub-PMU Interleaving + Freq-Balanced Asymmetric PP)"]
    end

    Profiles --> TC
    TC --> ZL & ZFP & ZMOE & ZATTN & H3
    Pillar1 --> Pillar2
    Pillar3 --> Pillar2
```

---

## 1. Pillar 1: Unified Multi-Precision Tensor Core & Zip Execution (`zipomni/kernels/` & `zipomni/backends/minimax_h3/`)

All weights are compressed **online directly from stock BF16 checkpoints** (zero calibration datasets, zero PTQ/SVDQuant offline fitting). Layer-by-layer CPU→GPU conversion enables 65.7 GiB checkpoints (`Qwen3-Omni-30B-A3B`) to compress straight onto `2× 24 GiB` GPUs without ever materializing full BF16 weights on GPU.

| Engine / Kernel | Module | Weight Format | Best Regime & Verified SM89 Speed | Fidelity Anchor |
|---|---|---|---|---|
| **`ZipFloat` (`lossless`)** | `zip_codec.py` | 11.47 b/elem (**1.40–1.44×** lossless) | Exact-bit storage + fused decode GEMV | **100.0% Top-1, KL = 0.0000** (bit-exact weight) |
| **`ZipScale-FP16`** | `tc_dispatcher.py` | FP16 + pow2 exponent shift (**0-bit mantissa loss**) | DiT `L0` anchor, `lossless` DiT (`213–324 TF`) | `CosSim = 0.999997`, `Rel-L2 = 0.23%` |
| **`ZipScale-FP8`** | `zipscale_fp8.py` | 128×128 Block-E4M3 (`|w|<=14, |a|<=28`, 0 FP16-acc overflow) | DiT QKV/narrow blocks (`277–392 TF`), split-K decode | `CosSim = 0.9994`, `2.0×` compression |
| **`ZipLinear` (`auto`)** | `zip_linear.py` | `ZipTC` `1.016 B/elem` (**1.97×**) | **Single-copy dual-regime**: `M<=M*` W8A16 GEMV (`1.94×` cold-L2) / `M>M*` INT8 TC + Compact Top-K BF16 epilogue | `Top-1 = 98.4–99.3%`, `KL <= 0.0024` |
| **`P6+++ Per-Row INT8` (`ziptc_perrow`)** | `zip_linear.py` | Per-row INT8 + Compact Top-K (**2.0×**) | Large DiT FFN (`327–480 TOPS`, `2.04×` vs BF16) | `CosSim = 0.99996`, `Rel-L2 = 0.88%` |
| **`ZipMP-4Pipe`** | `tc_dispatcher.py` | 1× INT8 + 2× 2:4 SpINT4 + 2% BF16 peel | High-precision multi-pipe (`252 TF`, `Rel-L2 = 0.60%`) | `CosSim = 0.99998` |
| **`2S-FWHT INT4` (`int4_2sfwht`)** | `tc_dispatcher.py` | Online FWHT-128 per-row INT4 (**4.0×**) | `turbo` DiT body (`800–918 TOPS`, requires `L0` anchor) | `L0` anchor mandatory (`+5.88 dB` PSNR) |
| **`ZipMoEExperts`** | `zip_moe.py` | Contiguous `[E,2I,H]` / `[E,H,I]` INT8 (**1.97×**) | Zero-Sync Batched Active-Expert Triton Decode (`T<=8`) + Token-Sorted INT8 Grouped GEMM (`T>8`) | `Top-1 = 97.92%`, `KL = 0.0056`, `2.58×` vs loop MoE |
| **`UnifiedTCAttention`** | `tc_dispatcher.py`, `zip_attn.py` | Online INT8 / INT4 QKV + Smooth-K/V | `V3+++` INT8 (`364 TF`), `V5-H` INT4/8 (`405 TF`), `V5-Full` INT4 (`491–571 TF`) | `V3+++` `Rel-L2 = 0.08%`; `V5-Full` `Rel-L2 = 0.38%` |
| **`MiniMax-H3 ZipMP v4` Backend** | `backends/minimax_h3/` | `ZipMP-I8++` + In-Register FP32 Dynamic LoRA + SLA Ring + `Raw-C16F` VAE | 53/53 + 5/5 `STACK:0 LOCAL:0` kernels; `18.80 s` 2G 4-step SLA (`19.7×` vs 1G BF16) | Visual + 4× residual heatmap verified |

### Sensitivity-Aware Auto-Routing (`--profile`)

- **Protected layers kept in BF16 / `ZipScale-FP16`**: `lm_head`, `embed_tokens`, `codec_head`, MoE `router`/`gate`, DiT `L0` (`blocks.0`), `adaln`/`time_embed`/`proj_out`, `vocoder` (`BigVGAN`/`Code2Wav`), and Multimodal Vision/Audio Encoders (`SigLIP`/`Whisper`/`Qwen-Audio`/`Qwen-ViT`) to prevent ViT outlier amplification at `<1.6 GiB` cost.
- **Talker protection**: Under `ultrafid`, Talker (`~1.5 GiB`) stays in exact `BF16` (zero launch regression on 300 sequential `M=1` codec steps and bit-exact audio synthesis); under `balanced`, Talker uses `ZipLinear auto` for minimum VRAM.

---

## 2. Pillar 2: Omni Runtime, Static-KV CUDA Graphs, VMM & Inter-GPU Fabric (`zipomni/runtime/`)

### 2.1 `ZipDecodeGraph` (`zipomni/runtime/decode_graph.py`)
In stock HuggingFace eager decoding, CPython + `transformers` dispatch consumes **18–30 ms per token**, completely masking `ZipLinear`'s `1.94×` cold-L2 HBM speedup (`14.0 ms → 7.25 ms` on 7B/8B backbones). `ZipDecodeGraph` pairs `transformers.StaticCache` (including `LinearAttentionLayer` static recurrent/conv buffers for hybrid Gated-DeltaNet models like `Qwen3.5-9B`) with a reusable `torch.cuda.CUDAGraph`:
- Explicitly updates live GPU `cache_position` and `position_ids` (`[1, 1]` for 1D RoPE; `[3, 1, 1]` with `rope_deltas` for M-RoPE multimodal models),
- Eliminates eager dispatch overhead completely, translating `1.016 B/elem` HBM savings into **1.5–1.6× over BF16 CUDA Graph** and **2.5–3.0× over HF BF16 Eager** across `Qwen2.5-Omni-3B/7B`, `MiniCPM-o 2.6/4.5`, and `Qwen3.5-9B`.

### 2.2 `StageDAG`, GIL-Free `MultiProcessStagePP` & `LayerSplit`
- **GIL-Free `MultiProcessStagePP` (`zipomni/adapters/mp_stage_pp.py`)**: Runs `Process 0 (cuda:0 = Encoders + Thinker)` and `Process 1 (cuda:1 = Talker + Vocoder)` in independent OS processes (`spawn`), eliminating Python GIL thrashing that otherwise inflates concurrent Stage-PP TPOT by `2.7–3.5×` (`20 ms → 55–79 ms`), and slashing Time-To-First-Audio (TTFA) from `~7–9 s` down to **`1.6–1.9 s`**.
- **Per-Pass Verified `LayerSplit` (`zipomni/adapters/qwen_omni.py`)**: Partitions deep 30B+ MoE backbones (`Qwen3-Omni-30B-A3B`: 24L GPU0 + 24L GPU1) with live-reference intra-pass tensor caching cleared at every cross-GPU boundary and final layer (preventing Python `id()` reuse stale-RoPE hazards across autoregressive decode steps).

### 2.3 `StageVMMManager` (`UnifiedVMMPool`) & `ElasticGreenContext`
- **`StageVMMManager` (`zipomni/runtime/vmm_bridge.py`)**: Wraps CUDA Driver Virtual Memory Management (`cuMemCreate` / `cuMemMap` / `cuMemAddressReserve`) in 2 MiB physical slabs, allowing `3.0×` virtual address oversubscription (`12 GiB VA` over a `4 GiB` physical pool) across `THINKER_KV`, `TALKER_KV`, `DIT_WORK`, and `VAE_WORK` with **zero VA pointer churn** and seamless multi-stage Omni→DiT handoff (`30.5 s` end-to-end Thinker → UMT5 → Wan2.1 4-step DiT → Halo-4 VAE on `2× RTX 4090`).
- **`ElasticGreenContext` (`zipomni/runtime/green_ctx_bridge.py`)**: Uses CUDA 13.2 `cuGreenCtxCreate` to partition SM89's 128 SMs into `96:32` heavy/light contexts (`3.3–4.6 µs` handoff, `1.19×` co-execution speedup) governed by the GreenScale admission law ($r > r_{\text{admit}} = 0.36$, $B < 4$).

### 2.4 `P2P=False` Inter-GPU Fabric (`ZipConnector` / `ZipPipe-SHM` / `ZipDelta-Wire`)
- **`ZipConnector` + `ZipAct` (`1.97×`) / `ZipFloat` (`1.40×`)**: Flat 16-byte-aligned multi-tensor pack with 8-chunk pipelined D2H+H2D streams achieves **35.3 GB/s effective** over `P2P=False` PCIe Gen4 (`1.60×` vs PyTorch `.to()`, `22×` vs naive CPU bounce).
- **`ZipPipe-SHM` Ring & Exact-Union Sparse-SHM**: Lock-free POSIX shared-memory ring (~18 GB/s full-duplex) for dual-GPU DiT sequence-parallel Ring Attention (`Wan2.1/2.2` CFG-PP + `Halo-4` FP32 VAE, `MiniMax-H3` 2-hop Ring + `-28.9%` exact-union SLA Sparse-SHM).

---

## 3. Pillar 3: Unprivileged `ZipPower` & 6-Plane Resource Profiling (`zipomni/power/` & `zipomni/profiling/`)

- **6-Plane Bottleneck Classifier (`resource_profiler.py`)**: Combines 40 Hz unprivileged `pynvml` telemetry with per-stage CUDA-synchronized timing across Tensor Core TFLOPS, HBM GB/s, PCIe GB/s, `SW_Power_Cap %`, launch/sync latency, and VRAM.
- **`ZipPowerGovernor` (`power/governor.py`)**: Uses the empirically calibrated power-aware roofline ($\tau_{\text{PMU}} = 69\text{ ms}$, $R^2 = 0.953$, held-out $\text{MAPE} = 0.69\%$) to interleave `HIGH_PWR` compute quanta (`4–8 ms`) with `LOW_PWR` decode/DMA phases (`SW_Power_Cap: 64.3% → 0.0%`, `P99 ITL: 13.2× lower`, energy `-35.8%`) and solve frequency-balanced asymmetric Layer-PP splits (`+13.0%` throughput, pipeline bubbles `22.5% → 12.0%`).
- **Automated SASS & Quality Auditors**: Every custom CUDA `.so` is audited via `cuobjdump -res-usage` (`STACK:0 LOCAL:0`); text fidelity uses teacher-forced continuation Top-1 / Top-64 KL; audio uses Parseval-exact Kubichek (1993) DTW-aligned 13-dim MFCC MCD (dB) + Log-Mel Cosine + MAD; video uses global & per-frame PSNR, SSIM, and real AlexNet LPIPS.
