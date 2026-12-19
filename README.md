# ZipOmni

**Unified Multi-Precision Tensor Core & Zip-Native Serving Framework for Omni-Modal & Video/A-V Diffusion Models**

[English](README.md) | [中文文档](README_ZH.md) | [Full Benchmarks & Fidelity](docs/BENCHMARKS.md) | [Architecture Guide](docs/ARCHITECTURE.md) | [Hardware & Setup](docs/HARDWARE_AND_SETUP.md) | [MiniMax-H3 Report](zipomni/backends/minimax_h3/REPORT_MINIMAX_H3.md)

**ZipOmni** is a zero-calibration, model-agnostic inference and serving framework spanning **9 modern omni-modal and generative models** — dense Thinker–Talker–Vocoder omni (`Qwen2.5-Omni-3B/7B`), 128-expert MoE omni (`Qwen3-Omni-30B-A3B`), full-duplex omni (`MiniCPM-o 2.6`, `MiniCPM-o 4.5`), hybrid linear/full-attention VLMs (`Qwen3.5-9B`), and 480p–768p Video & Joint Audio–Video Diffusion Transformers (`Wan2.1-T2V-1.3B`, `Wan2.2-TI2V-5B`, `MiniMax-H3 FL2VA`) across both regular 20-NFE and 4–8 step distilled regimes.

It breaks all five bottlenecks of commodity single- and dual-GPU workstations (`P2P=False` PCIe Gen4) simultaneously:
1. **Unified Multi-Precision SM89 Tensor Core & Zip Engines (`zipomni/kernels/`, `zipomni/backends/minimax_h3/`)**: Online zero-calibration compression from stock BF16 weights unifying lossless `OS-ZipFloat` (11.47 b/elem, `100.0%` Top-1), `ZipScale-FP16` (0-bit mantissa loss, `323.6 TF`), `ZipScale-FP8` (overflow-free 128×128 E4M3 FP16-acc, `391.6 TF`), dual-regime `ZipLinear` (`1.016 B/elem` W8A16 decode GEMV + INT8 TC Compact Top-K prefill), `P6+++ Per-Row INT8` (`480 TOPS`), `ZipMP-4Pipe`, `2S-FWHT INT4` (`800–918 TOPS`), Zero-Sync Batched Active-Expert `ZipMoEExperts`, `V3+++` INT8 / `V5-Full` INT4 / SLA Ring Attention, and `MiniMax-H3` In-Register FP32 Dynamic LoRA + `Raw-C16F` VAE — controlled via one sensitivity-aware knob `--profile {lossless, ultrafid, balanced, turbo}`.
2. **`ZipDecodeGraph` Static-KV CUDA Graph Decode (`zipomni/runtime/decode_graph.py`)**: Eliminates HuggingFace eager CPython dispatch overhead (`18–30 ms/tok`), turning `ZipLinear`'s `1.94×` cold-L2 HBM bandwidth savings into **1.41–1.60× decode speedups over BF16 CUDA Graphs** and **2.23–2.79× over HF BF16 Eager** across dense, M-RoPE, and hybrid Gated-DeltaNet models.
3. **Unified Omni Runtime (`zipomni/runtime/`, `zipomni/adapters/`)**: GIL-free 2-process `MultiProcessStagePP` (`TTFA 1.60 s`), per-pass verified `LayerSplit`, CUDA Driver `UnifiedVMMPool` (`StageVMMManager`, 2 MiB slabs, `3.0×` VA oversubscription, zero VA pointer churn), CUDA 13.2 `ElasticGreenContext` (`96:32` SM split, `3.3 µs` handoff, GreenScale admission law), `ZipConnector` (`35.3 GB/s` effective over `P2P=False` PCIe Gen4), `ZipPipe-SHM`, and `Halo-4` parallel VAE.
4. **Unprivileged `ZipPower` Anti-Throttling & 6-Plane Profiling (`zipomni/power/`, `zipomni/profiling/`)**: Unprivileged 40 Hz `pynvml` telemetry, 6-plane hardware roofline classifier, sub-PMU-window interleaving (`SW_Power_Cap: 64.3% → 0.0%`, `P99 ITL 13.2×` lower), and frequency-balanced asymmetric Layer-PP (`+13.0%` throughput).

---

## Reference Testbed & Software Configuration

All benchmarks below were measured **serially** (exclusive GPU lock) on an unprivileged stock workstation (no clock locks or TDP edits). See [`docs/HARDWARE_AND_SETUP.md`](docs/HARDWARE_AND_SETUP.md) for per-model minimum hardware & VRAM budgets.

| Subsystem | Specification |
|---|---|
| **GPUs** | `2× NVIDIA GeForce RTX 4090` (`SM89` Ada Lovelace, 128 SMs / GPU, `24,564 MiB` GDDR6X @ `1,008 GB/s`, `450 W` stock TDP) |
| **Interconnect** | PCIe Gen4 x16 per GPU, **`P2P = False`** (`NCCL_P2P_DISABLE=1`) |
| **CPU & Host RAM** | `AMD Ryzen Threadripper PRO 5995WX` (`64C / 128T`, `256 MiB` L3) · `503 GiB` DDR4 ECC RAM |
| **Driver / CUDA** | NVIDIA Driver `580.159.04` · CUDA Runtime `13.0` · CUDA Toolkit `13.2` |
| **Software Stack** | Python `3.12.13` · PyTorch `2.14.1+cu130` · Transformers `5.19.0` · Diffusers `0.37.0` · SGLang `0.5.23` · Triton `3.x` |
| **Zero-Spill Audit** | Every custom CUDA `.so` passes `cuobjdump -res-usage` **`STACK:0 LOCAL:0`** (`53/53` + `5/5` on MiniMax-H3; `100%` across core ZipOmni kernels) |

---

## Verified Performance, Accuracy & Resource Matrix (All 9 Models)

Every speedup compares **ZipOmni against equal-GPU BF16 (`1G vs 1G` and `2G vs 2G`)** under identical prompts, seeds, and real fidelity evaluators (Teacher-Forced Continuation Top-1 & Top-64 KL; Kubichek 1993 DTW-aligned 13-MFCC MCD & Log-Mel Cosine; Video PSNR / SSIM / AlexNet LPIPS). Full tables and raw JSON provenance live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and `results/`.

### 1. Omni-Modal & Multimodal VLM Serving (6 Models — `results/unified/omni_full/omni_full_results.json`)

| Model | Workload / GPUs | Equal-GPU BF16 Baseline | **ZipOmni (`balanced` / `ultrafid`)** | Speedup | Peak VRAM (GiB) | Power / Cap / Energy | Verified Fidelity vs. BF16 |
|---|---|---|---|---:|---:|---|---|
| **Qwen2.5-Omni-3B** | 1G Thinker Decode (`ZipDecodeGraph`) | `24.73 ms` eager / `12.44 ms` Graph (`80.4 tok/s`) | **`10.04 ms` (`99.6 tok/s`, P99 `10.28 ms`)** | **`2.46×`** vs eager (`1.24×` vs Graph) | `12.00 → 9.17` (**`-23.6%`**) | `124 W` / `0%` / `915 J` (`-11.9%`) | Top-1 **`95.83%`** (`97.2%` Exp4), KL **`0.0026`**, MCD **`5.42 dB`** (`MelCos 0.989`) |
| | 2G GIL-Free `MultiProcessStagePP` | `E2E 7.44 s`, `TTFA 2.07 s`, `TPOT 32.9 ms` | **`E2E 7.17 s`, `TTFA 1.88 s`, `TPOT 23.7 ms`** | **`1.39×` TPOT** (`1.10×` TTFA) | `9.40 → 6.89/G` (**`-26.7%`**) | `205 W` / `1,479 J` (`-5.4%`) | Identical codec stream (`ZipAct` wire) |
| **Qwen2.5-Omni-7B** | 1G Thinker Decode (`ZipDecodeGraph`) | `19.60 ms` eager / `19.83 ms` Graph (`vLLM BF16: 15.81 ms`) | **`14.05 ms` (`71.2 tok/s`, P99 `14.17 ms`)** | **`1.40×`** vs BF16 (**`1.13×`** vs vLLM) | `21.77 → 14.66` (**`-32.7%`**) | `154 W` / `0%` / `1,155 J` (`-15.6%`) | Top-1 **`97.92%`** (`99.3%` Exp4), KL **`0.0012`**, MCD **`3.06 dB`** (`MelCos 0.992`) |
| | 2G GIL-Free `MultiProcessStagePP` | `E2E 7.35 s`, `TTFA 2.07 s`, `TPOT 29.2 ms` | **`E2E 6.83 s`, `TTFA 1.60 s`, `TPOT 19.3 ms`** | **`1.52×` TPOT** (**`1.29×` TTFA**) | `17.27 → 11.32/G` (**`-34.5%`**) | `253 W` / `1,732 J` (`-8.1%`) | `ultrafid`: BF16 Talker + `ZipLinear` Thinker (`KL 0.0012`) |
| **Qwen3-Omni-30B-A3B** (128E MoE) | 2G Layer-Split Resident (48L, Text+Img+Aud→Aud) | **2G BF16 OOM** (`65.7 GiB > 47`) · 2G Offload `TPOT 1,065 ms` | **Fits 2G!** Text/Img **`TPOT 53.7–54.3 ms`** (`18.5 tok/s`, 3-prompt avg `65.0 ms`) | **`16.4–19.7×`** vs 2G Offload (**`1.93–2.3×`** vs loop MoE) | `>65.7 → 18.88/G` (`36.44` sum) | `137 W` / **`0%` Cap** / `1,983 J` | **100% fluent** Text+Img+Aud; Exp4 Top-1 **`97.92%`**, KL **`0.0056`** |
| **MiniCPM-o 2.6** (Qwen2.5-7B) | 1G Prefill (`4×1024`) + `ZipDecodeGraph` | PF `9,871 tok/s` (`63.2%` Cap) · Dec `17.27 ms` (`17.41 ms` Graph) | **PF `15,572 tok/s`** · **Dec `11.02 ms` (`90.7 tok/s`)** | **`1.58×` PF** · **`1.58×` Dec** | `17.09 → 11.28` (**`-34.0%`**) | `315 W` / **`0%` Cap** / `618 J` (**`-34.9%`**) | `lossless`: **`100.0%` Top-1, KL `0.0000`** (`13.78G`) · `balanced`: Top-1 **`96.53%`**, KL **`0.0035`** |
| **MiniCPM-o 4.5** (Qwen3-8B) | 1G Prefill (`4×1024`) + `ZipDecodeGraph` | PF `8,488 tok/s` (`45.1%` Cap) · Dec `29.13 ms` (`20.10 ms` Graph) | **PF `13,078 tok/s`** · **Dec `13.07 ms` (`76.5 tok/s`)** | **`1.54×` PF** · **`2.23×` Dec** (`1.54×` vs Graph) | `18.34 → 11.97` (**`-34.7%`**) | `262 W` / **`0%` Cap** / `737 J` (**`-33.4%`**) | `lossless`: **`100.0%` Top-1, KL `0.0000`** (`14.65G`) · `balanced`: Top-1 **`98.61%`**, KL **`0.0055`** |
| **Qwen3.5-9B** (24L GDN + 8L Attn) | 1G Prefill (`4×1024`) + `ZipDecodeGraph` | PF `6,095 tok/s` (`44.7%` Cap) · Dec `38.26 ms` (`20.77 ms` Graph) | **PF `8,142 tok/s`** · **Dec `13.69 ms` (`73.1 tok/s`)** | **`1.34×` PF** · **`2.79×` Dec** (`1.52×` vs Graph) | `19.75 → 13.42` (**`-32.1%`**) | `255 W` / **`0%` Cap** / `1,017 J` (**`-28.4%`**) | `lossless`: **`100.0%` Top-1, KL `0.0000`** (`16.02G`) · `balanced`: Top-1 **`98.61%`**, KL **`0.0016`** |

### 2. Video & Joint Audio–Video DiT Models (3 Models — Regular 20-NFE & 4/8-Step Distilled)

| Model (Resolution / Frames) | Regime & GPUs | Native BF16 / External Baseline | **ZipOmni Configuration** | Steady E2E | Speedup | Peak VRAM (GiB) | Quality vs. Same-Source BF16 (`PSNR / SSIM / LPIPS or MAD`) |
|---|---|---|---|---:|---:|---:|---|
| **Wan2.1-T2V-1.3B** (`480×832`, 81f) | 20-NFE · 1G | BF16 `106.67 s` (`Sage1`: `85.29 s`, `Cache-DiT`: `58.32 s`) | `balanced` (0-Skip) / **`balanced + Goldilocks`** | `66.85 s` / **`37.90 s`** | **`1.60×`** / **`2.81×`** | `18.54` | `21.94 dB / 0.810 / 0.127` · Cache: `21.22 dB / 0.766 / 0.182` (`lossless`: `28.77 dB / 0.920`) |
| | 20-NFE · 2G | 2G BF16 CFG-PP `57.04 s` | `balanced` (0-Skip) / **`balanced + Goldilocks`** | `33.85 s` / **`19.34 s`** | **`1.69×`** / **`2.95×`** (`5.52×` vs 1G) | `15.0 / 6.6` | `21.94 dB / 0.810 / 0.127` · Cache: `21.22 dB / 0.766` |
| | 4-Step CausVid · 1G / 2G | 1G BF16 4-step `24.93 s` | **`2G fp16+V3` (High-Fid)** / **`2G balanced`** (0-Skip) | `11.17 s` / **`10.51 s`** | **`2.23×`** / **`2.37×`** (`10.1×` vs 20-NFE) | `7.1 / 13.6` | `fp16+V3`: **`24.49 dB / 0.922 / 0.044`** · `bal`: `19.13 dB / 0.765` |
| **Wan2.2-TI2V-5B** (`704×1280`, 121f) | 20-NFE · 1G | BF16 `90.60 s` (`Sage1`: `86.27 s`) | `balanced` (0-Skip) / **`balanced + Goldilocks`** | `71.42 s` / **`51.06 s`** | **`1.27×`** / **`1.77×`** | `20.4 → 13.78` (**`-32.6%`**) | `24.23 dB / 0.905 / 0.114` · Cache: `22.55 dB / 0.871` (`lossless`: `27.06 dB / 0.925`) |
| | 20-NFE · 2G | 2G BF16 CFG-PP `51.55 s` | `balanced` (0-Skip) / **`balanced + Goldilocks`** | `39.85 s` / **`29.55 s`** | **`1.29×`** / **`1.74×`** (`3.07×` vs 1G) | `13.8 / 9.7` | `24.23 dB / 0.905 / 0.114` · Cache: `22.55 dB / 0.871` |
| | 4-Step Turbo · 1G / 2G | 1G BF16 4-step `38.63 s` | **`2G fp16+V3`** / **`2G bal (non-tiled Halo-4 VAE)`** | `23.95 s` / **`20.69 s`** | **`1.61×`** / **`1.87×`** (`4.38×` vs 20-NFE) | `18.8 / 13.4` | `fp16+V3`: **`34.13 dB / 0.977 / 0.022`** · `bal`: **`27.75 dB / 0.912 / 0.079`** |
| **MiniMax-H3 FL2VA** (`1344×768`, 107f, 4.46s stereo) | 20-NFE · 2G | 1G BF16 `370.4 s` · 2G BF16 SHM `198.2 s` (`Sage1`: `296 s`) | **Dense Hybrid (0-Skip)** / **Goldilocks SCM-8** | `86.67 s` / **`56.02 s`** | **`2.29×`** / **`3.54×`** vs 2G (`6.61×` vs 1G) | `23.8 / 23.8` | Dense: `22.51 dB / 0.727 / MAD 0.0023` · SCM-8: `22.34 dB / 0.722 / MAD 0.0096` |
| | 4-Step `v1.3` · 2G | 2G BF16 4-step `v1.3` `49.41 s` | **`ZipMP v4` Balanced (`TE-INT8`, Fused LoRA, `Raw-C16F`)** | **`22.99 s`** | **`2.15×`** (`16.1×` vs 1G 20-NFE) | `23.9 / 23.9` | **`19.84 dB / 0.703 / MAD 0.0107`** (0-Skip) |
| | 4-Step `Turbo-SLA` · 1G / 2G | 2G BF16+SLA85% `33.30 s` (1G BF16 `131 s`) | **`1G Full`** / **`2G Full TE-INT8`** / **`2G TE-INT4`** | `30.44 s` / **`18.80 s`** / **`18.05 s`** | **`1.77–1.84×`** vs 2G SLA (**`19.7–20.5×`** vs 1G 20-NFE) | `23.7 / 23.7` | `TE-INT8`: **`20.52 dB / 0.682 / MAD 0.0405`** (visual + 4× heatmap audited) |

### 3. Real-Time Full-Duplex Omni (`< 400 ms` TTFA) & Streaming Interactive World Model (`26.1 FPS`)

- **Real-Time Full-Duplex Voice/Video (`zipomni/runtime/full_duplex.py`, `results/unified/full_duplex_results.json`)**:
  Combines Static-KV CUDA Graphs across **all three stages** — `ThinkerGraphStreamer` (`ZipLinear` + `SDPA`), `TalkerDecodeGraph` (`17.91 → 5.22 ms/step` exact BF16), and hoisted sync-free bucketed `Token2WavGraph` (`L=12` **`695.3 → 58.2 ms` (`12.0×`)** at **`MCD 0.27 dB / MelCos 0.99985`**) — with shared-event barge-in over `WS /v1/realtime`:
  - **`Qwen2.5-Omni-7B` (`2G ultrafid`)**: **`TTFA = 275.4 ms`** text (`7.19×` vs 2G BF16 `1,981 ms`), **`350.9 ms`** audio (`4.26×`), **`414.0 ms`** image (`3.95×`); **`E2E = 2.83–2.95 s` (`RTF 0.47–0.49`, `3.4×` faster)**; live **Barge-In stop `9.6 ms`**; **`-61.4%` energy** (`2,576 J`, `0% Cap`); **100% identical text** & **`MCD 2.64–4.46 dB` (`MelCos 0.987`)**.
  - **`Qwen2.5-Omni-3B` (`2G ultrafid`)**: **`TTFA = 227.5 ms`** text (`9.35×`), **`288.0 ms`** audio (`6.16×`), **`374.9 ms`** image (`6.25×` — all 3 modalities `< 400 ms`!); **`RTF 0.34–0.37` (`4.7×`)**; live **Barge-In `6.95 ms`**; **`-73.0%` energy**.
- **Real-Time Streaming Interactive Video / World Model (`zipomni/generation/streaming_world.py`, `results/unified/streaming_world_results.json`)**:
  Disaggregated 2-GPU pipeline over 4-step `Wan2.1-T2V-1.3B` (CausVid LoRA): **GPU 0** denoises rolling 21-frame chunks with Flow-Matching latent-anchor continuation while **GPU 1** runs an async resident **BF16 VAE** (verified `1.98×` vs FP32 VAE at **`52.94 dB` PSNR / `0.9975` SSIM / `0.00022` LPIPS**) + resident **`ZipScale-FP8` UMT5** (`40–70 ms` live prompt switching across 5 chunks / 101 frames):
  - **`480p` (`832×480`)**: **`15.07 FPS`** sustained (`fp16+V3 + BF16 VAE`, **`TTFF 2.53 s`**, **`PSNR 23.38 dB / SSIM 0.895 / LPIPS 0.062`**, **`-33.5%` energy**) up to **`16.58 FPS`** (`balanced`, **`TTFF 2.31 s`**, **`1.90×` vs 2G BF16 `8.73 FPS`**).
  - **`384p` (`672×384`)**: **`25.49 FPS`** sustained (`fp16+V3 + BF16 VAE`, **`TTFF 1.53 s`**, **`PSNR 22.67 dB / SSIM 0.892`**, `0% Cap`) up to **`26.11 FPS`** (`balanced`, **`TTFF 1.41 s`**, **`-42.8%` energy**).

<p align="center">
  <img src="figures/streaming_world/world_stream_480p_strip.png" width="96%" alt="ZipOmni 480p Streaming Interactive World Model (Noon -> Sunset -> Twilight)"/>
</p>

### 4. Unified Omni→DiT & Multi-Tenant Mixed-SLA Serving (`results/unified/mixed_sla_serving.json`)

- **Unified Omni→DiT Pipeline (`results/unified/phase4/phase4_unified_omni_to_dit_demo.json`)**: End-to-end **Image → `Qwen2.5-Omni-7B` Thinker (`9.29 s`) → UMT5 Text Encoder (`0.50 s`) → `Wan2.1-T2V-1.3B` 4-step DiT (`5.94 s`) → `Halo-4` Parallel VAE (`4.75 s`)** sharing physical VRAM via self-contained CUDA Driver `StageVMMManager` (`3.0 GiB` physical slabs backing `7.0 GiB` VA = `2.33×` oversubscription, **0 OOM, 0 VA pointer churn**) in **`30.50 s`** (`16.86 / 12.13 GiB`, `8,830 J`).
- **Multi-Tenant Mixed-SLA Co-Serving (`MiniCPM-o 4.5` 9B Interactive Chat \|\| `Wan2.1-1.3B` 4-step Video DiT)**:
  - **`2G Disaggregated`**: Cuts foreground 9B Chat `TPOT` from `33.31 → 13.32 ms` (**`2.50×`**, `75.1 tok/s`), `max P99 ITL` from `244.7 → 19.8 ms` (**`12.4×` lower**), queue wait from `1,044 → 0.08 ms`, and background 4-step 480p video from `24.66 → 14.66 s` (**`1.68×`**) at **`-29.9%` energy** (`7,543 J`).
  - **`1G Co-Located + 2 MiB VMM` (Naive 1G BF16 OOMs at `32.1 GiB`)**: Fits BOTH 9B Chat (`ZipDecodeGraph`) and 4-step Wan2.1 DiT + FP32 VAE on **one single 24 GiB RTX 4090** (`14.61 GiB` PyTorch + `2.0 GiB` VMM pool, `6` live 2 MiB remaps, **0 OOM**) with step-boundary preemption keeping Chat at **`13.07 ms` (`76.5 tok/s`, P99 `13.12 ms`, `100%` SLA)** while finishing the 81-frame video in **`20.84 s`**.

### 5. Standalone Packaging, OpenAI/WS Server & ComfyUI Integration

- **100% Standalone Repository (`pyproject.toml`)**: Self-contained SM89 CUDA sources (`csrc/sm89/`), pure-`libcuda` Driver VMM (`zipomni/runtime/vmm_pool.py`), zero external `ZipInfer` or hardcoded path dependencies (`pip install -e ".[all]"`).
- **Production Serving (`zipomni-serve` / `zipomni/runtime/server.py`)**: Exposes `GET /v1/models`, `POST /v1/chat/completions` (sync + SSE streaming + multimodal image/audio), `POST /v1/audio/speech`, `POST /v1/videos/generations`, `WS /v1/realtime` (with barge-in `response.cancel`), and `/health` + `/metrics` (40 Hz NVML telemetry).
- **ComfyUI Custom Node Pack (`integrations/comfyui_zipomni/`)**: Drop-in `ZipOmniModelPatcher`, `ZipOmniWanVideoGenerate`, and `ZipOmniMultimodalChat` nodes — zero calibration required.

---

## Repository Structure

```text
ZipOmni/
├── csrc/                      # Self-contained SM80-SM120 CUDA/PTX/C++ kernels (per-device JIT)
├── zipomni/
│   ├── config.py              # PrecisionPolicy, ZIPOMNI_PROFILES {lossless,ultrafid,balanced,turbo}
│   ├── kernels/               # tc_dispatcher, zip_linear, zip_moe, zip_attn, zipscale_fp8, zip_codec
│   ├── runtime/               # decode_graph (ZipDecodeGraph), vmm_bridge, green_ctx_bridge,
│   │                          # stage_graph, pp_engine, connector, offload, server
│   ├── power/                 # 40 Hz NVML telemetry, power-aware roofline, ZipPowerGovernor
│   ├── adapters/              # qwen_omni (LayerSplit + streaming), mp_stage_pp (GIL-free), dit_video
│   ├── generation/            # dit_runner (Wan2.1/Wan2.2 unified multi-precision DiT + Halo-4 VAE)
│   ├── profiling/             # 6-plane resource profiler, PSNR/SSIM/LPIPS, Kubichek DTW-MCD, SASS audit
│   └── backends/minimax_h3/   # Integrated MiniMax-H3 ZipMP v4 CUDA/C++ kernels, plugin, and report
├── benchmarks/                # bench_omni_suite.py, bench_dit_full.py, bench_unified_omni_to_dit.py, Exp 1-5
├── tests/                     # test_tc_dispatcher.py, kernel/runtime parity, ZipPower unit tests
├── results/                   # Auditable JSON provenance archives across all 9 models
├── figures/                   # Architecture plots & MiniMax-H3 visual strips + 4x residual heatmaps
├── docs/                      # ARCHITECTURE.md, BENCHMARKS.md, HARDWARE_AND_SETUP.md
└── paper/                     # arXiv preprint LaTeX sources and compiled PDF
```

---

## Quickstart

```bash
# 1. Verify unified multi-precision TC dispatcher, SASS STACK:0 LOCAL:0 audit, runtime & ZipPower tests
pytest -v tests/test_tc_dispatcher.py
make test
make test-power

# 2. Run the full 6-model Omni & Multimodal benchmark suite (serial exclusive GPU lock)
flock /tmp/zipomni_gpu.lock python benchmarks/bench_omni_suite.py

# 3. Run the Video DiT benchmark suite (Wan2.1 & Wan2.2, 20-NFE & 4-step, 1G & 2G)
flock /tmp/zipomni_gpu.lock python benchmarks/bench_dit_full.py

# 4. Run the Unified Omni -> DiT multi-stage demo with live UnifiedVMMPool
flock /tmp/zipomni_gpu.lock python benchmarks/bench_unified_omni_to_dit.py
```

### Python API Example (`ZipDecodeGraph` + Sensitivity-Aware Auto-Routing)

```python
import torch
from zipomni.kernels.tc_dispatcher import dispatch_module
from zipomni.runtime.decode_graph import ZipDecodeGraph

# 1. Zero-calibration online compression (e.g., lossless | ultrafid | balanced | turbo)
report = dispatch_module(model.llm.model, "balanced", modality="thinker", stage_name="THINKER", target_device="cuda:0")

# 2. Static-KV CUDA Graph decode (eliminates eager Python overhead, bit-exact greedy tokens)
runner = ZipDecodeGraph(model.llm, max_cache_len=2048, device="cuda:0")
res = runner.generate_greedy({"input_ids": input_ids}, max_new_tokens=64)
print(f"TPOT: {res.tpot_ms_mean:.2f} ms ({res.decode_tok_per_s:.1f} tok/s)")
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
