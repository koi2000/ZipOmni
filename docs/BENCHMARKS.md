# ZipOmni Benchmarks, Fidelity & Boundary Disclosure

Every number in this document comes directly from verified, serially executed JSON logs under `results/` on our reference `2× NVIDIA RTX 4090` (`SM89`, `P2P=False`, `Threadripper PRO 5995WX`, `503 GiB RAM`) testbed documented in [`HARDWARE_AND_SETUP.md`](HARDWARE_AND_SETUP.md).

---

## 1. Operator Roofline & SASS `STACK:0 LOCAL:0` Audit (`results/unified/phase1_operator_audit.json`)

### 1.1 Linear / GEMM Multi-Precision SM89 Engines (`M=8192, N=14336, K=3072`, RTX 4090)

| Engine | Time (ms) | Speedup vs BF16 | Achieved TFLOPS | Weight Comp. | Rel-L2 | CosSim | Target Role |
|---|---:|---:|---:|---:|---:|---:|---|
| `bf16` (cuBLAS FP32-acc) | `4.501` | `1.00×` | `160.3` | `1.00×` | `0.000%` | `1.000000` | Reference & sensitive layers |
| `zipscale_fp16` (`mma.f16`) | `3.389` | `1.33×` | `212.9` | `1.00×` | **`0.227%`** | **`0.999997`** | DiT `L0` anchor & `lossless` DiT |
| `zipmp_4pipe` (I8+2×SpI4+BF16) | `2.866` | `1.57×` | `251.8` | `1.23×` | `0.599%` | `0.999982` | High-precision multi-pipe |
| `zipscale_fp8` (E4M3 FP16-acc) | `2.601` | `1.73×` | `277.4` | `2.00×` | `3.600%` | `0.999353` | Narrow DiT QKV (`ultrafid`/`balanced`) |
| `ZipLinear` (`auto`, Bk128 INT8+TopK) | `2.508` | `1.80×` | `287.7` | `1.97×` | **`0.742%`** | **`0.999972`** | Omni Thinker/VLM single-copy dual-regime |
| `P6+++` (`ziptc_perrow`, Per-Row INT8) | `2.209` | **`2.04×`** | **`326.7`** | `2.00×` | **`0.882%`** | **`0.999961`** | Large DiT FFN (`N*K >= 12M`) |

- **Cold-L2 `M=1` Decode Linear Stack (28L Qwen2.5-7B shapes)**: BF16 `14.04 ms` (`71.2 tok/s` ceiling) → **`ZipLinear` (`real_gemv_decode_into`) `7.25 ms` (`138.0 tok/s` ceiling, `1.94×` faster)**.

### 1.2 Bidirectional Multi-Precision Attention Engines (`D=128`, RTX 4090)

| Shape | `SDPA` (BF16) | **`V3+++` INT8 (`ziptc_ring`)** | **`V5-H` INT4/8 (`v5_h_int4`)** | **`V5-Full` INT4 (`v5_full_int4`)** |
|---|---|---|---|---|
| `Wan2.2` (`S=11440, H=24`) | `10.00 ms` (`160.9 TF`) | **`4.68 ms` (`343.8 TF`, `2.14×`, Rel-L2 `0.087%`)** | `4.10 ms` (`392.6 TF`, `2.44×`, Rel-L2 `0.184%`) | **`3.27 ms` (`491.3 TF`, `3.05×`, Rel-L2 `0.380%`)** |
| `Wan2.1` (`S=16384, H=12`) | `10.09 ms` (`163.5 TF`) | **`4.53 ms` (`363.8 TF`, `2.22×`, Rel-L2 `0.081%`)** | `4.07 ms` (`405.3 TF`, `2.48×`, Rel-L2 `0.169%`) | **`3.23 ms` (`510.7 TF`, `3.12×`, Rel-L2 `0.365%`)** |

### 1.3 Automated SASS Audit (`cuobjdump -res-usage`)
All compiled `.so` extensions (`zipomni_real_engine`, `zipomni_moe`, `zipomni_perrow`, `zipomni_attn_ring`, `zipscale_fp16`, `zipmp_4pipe`, `int4_2sfwht`, `attn_v5_int4`, `dit_fused`, plus MiniMax-H3 `53/53` attention/GEMM + `5/5` fused LoRA kernels) pass **`max_stack == 0, max_local == 0` (`STACK:0 LOCAL:0`)**.

---

## 2. Omni-Modal & VLM Full Results (`results/unified/omni_full/omni_full_results.json`)

### 2.1 `Qwen2.5-Omni-3B` & `Qwen2.5-Omni-7B` (Multimodal Text + Image + Audio → Text + 24 kHz Speech)

**Single-GPU (`1× RTX 4090`) — E2E Sequential Fidelity + `ZipDecodeGraph` Thinker Decode:**

| Model | Configuration | E2E (s) | TTFT (ms) | Eager TPOT | **Graph TPOT (tok/s, P99)** | Peak VRAM (GiB) | Power / Energy | Top-1 (%) | Top-64 KL | Audio DTW-MCD (dB) | Log-Mel Cos |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| **Qwen2.5-Omni-3B** | `1G_hf_bf16` | `7.67` | `114.8` | `24.73 ms` | `12.44 ms` (`80.4`, P99 `12.79`) | `12.00` | `136 W / 1,039 J` | `100.00` | `0.00000` | `0.00` | `1.0000` |
| | **`1G_zipomni_ultrafid`** | **`7.48`** | `112.0` | `25.11 ms` | **`10.04 ms` (`99.6`, P99 `10.29`)** | `9.51` (`-20.8%`) | `123 W / 915 J` (`-11.9%`) | `95.83` | `0.00264` | **`5.42`** | `0.9885` |
| | **`1G_zipomni_balanced`** | `7.62` | **`109.3`** | `24.48 ms` | **`10.04 ms` (`99.6`, P99 `10.28`)** | **`9.17`** (`-23.6%`) | `124 W / 942 J` (`-9.3%`) | `95.83` | `0.00264` | `5.68` | `0.9863` |
| **Qwen2.5-Omni-7B** | `1G_hf_bf16` | `7.36` | `126.4` | `19.60 ms` | `19.83 ms` (`50.4`, P99 `20.18`) | `21.77` | `187 W / 1,369 J` | `100.00` | `0.00000` | `0.00` | `1.0000` |
| | **`1G_zipomni_ultrafid`** | **`7.33`** | **`120.6`** | `21.10 ms` | **`14.05 ms` (`71.2`, P99 `14.17`)** | `15.85` (`-27.2%`) | `170 W / 1,236 J` (`-9.7%`) | **`97.92`** | **`0.00121`** | `6.88`* | `0.9889` |
| | **`1G_zipomni_balanced`** | `7.54` | `121.6` | `20.63 ms` | **`14.06 ms` (`71.1`, P99 `14.30`)** | **`14.66`** (`-32.7%`) | `154 W / 1,155 J` (`-15.6%`) | **`97.92`** | **`0.00121`** | **`3.06`** | **`0.9922`** |
| *External Ref* | *`vLLM 0.26.0 BF16` (Thinker-only)* | *N/A (no Talker)* | — | — | *`15.81 ms` (`63.2 tok/s`)* | — | — | — | — | — | — |

*\*Note on `ultrafid` MCD (`6.88 dB`) vs `balanced` (`3.06 dB`): Both share identical Thinker weights (`Top-1 97.92%, KL 0.00121`); the higher average MCD on `ultrafid` comes from one autoregressive speech-prosody phrasing shift on `aud_short_5s_01` (still `Log-Mel CosSim = 0.9889`). In `results/exp4/fidelity_Qwen2.5-Omni-7B.json`, teacher-forced `ZipOmni` scores `99.31% Top-1, KL = 0.00192, MCD = 3.73 dB`.*

**Dual-GPU (`2× RTX 4090`, `P2P=False`) — GIL-Free `MultiProcessStagePP` (GPU0 Enc+Thinker || GPU1 Talker+Vocoder):**

| Model | Configuration | E2E (s) | **TTFA (s)** | TTFT (ms) | **TPOT (ms)** | RTF | Peak VRAM max / sum (GiB) | Power / Energy |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen2.5-Omni-3B** | `2G_disagg_bf16_mp_stagepp` | `7.44` | `2.07` | `163.0` | `32.94` | `1.24` | `9.40 / 11.98` | `210 W / 1,563 J` |
| | **`2G_zipomni_ultrafid_mp_stagepp`** | **`7.17`** | `1.92` | `155.8` | **`23.70`** (`1.39×`) | **`1.20`** | **`6.89 / 9.47`** (`-26.7%`) | `207 W / 1,479 J` |
| | **`2G_zipomni_balanced_mp_stagepp`** | `7.25` | **`1.88`** (`1.10×`) | **`153.7`** | `23.89` (`1.38×`) | `1.21` | **`6.89 / 9.17`** (`-26.7%`) | `205 W / 1,481 J` |
| **Qwen2.5-Omni-7B** | `2G_disagg_bf16_mp_stagepp` | `7.35` | `2.07` | `158.2` | `29.20` | `1.22` | `17.27 / 21.77` | `256 W / 1,884 J` |
| | **`2G_zipomni_ultrafid_mp_stagepp`** | **`6.83`** | **`1.60`** (`1.29×`) | **`153.7`** | **`19.25`** (`1.52×`) | **`1.14`** | **`11.32 / 15.83`** (`-34.5%`) | `253 W / 1,732 J` |
| | **`2G_zipomni_balanced_mp_stagepp`** | `7.30` | `1.93` | `162.9` | `24.17` (`1.21×`) | `1.22` | **`11.32 / 14.69`** (`-34.5%`) | `223 W / 1,631 J` (`-13.4%`) |

### 2.2 `Qwen3-Omni-30B-A3B-Instruct` (30B-A3B 128-Expert MoE, `2× RTX 4090` Layer-Split)

| Configuration | Status / Placement | Mean E2E (s) | TTFT (ms) | **TPOT (ms)** | Decode tok/s | Peak VRAM GPU0/GPU1 (GiB) | Power / Cap | Fidelity & Fluency |
|---|---|---:|---:|---:|---:|---:|---|---|
| `2G HF BF16 Resident` | **OOM on load** (`65.7 GiB > 47`) | — | — | — | — | OOM | — | — |
| `2G BF16 CPU-Offload` (`bench_new_models_2026`) | 28L resident + 20L streamed (Thinker only) | `77.70` (`51.6 s` Thinker) | `1,280` | `1,065.4` | `0.94` | `20.1 / 20.1` | `8,222 J` | Reference |
| `ZipOmni (Prior Loop-MoE)` (`exp1`) | 2G LayerSplit (24L + 24L) | `16.09` | `265.1` | `125.77` | `7.95` | `17.8 / 18.8` | `2,200 J / 0%` | Exp4 Top-1 `97.92%`, KL `0.0056` |
| **`ZipOmni (Zero-Sync MoE + Fixed LayerSplit)`** | 2G LayerSplit (24L + 24L, Text+Img+Aud→Aud) | **`14.52`** (`13.0 s` txt/img) | **`215.6`** | **`65.03`** (**`53.7–54.3 ms`** txt/img) | **`15.4`** (**`18.5`** txt/img) | **`17.6 / 18.9`** (`36.44` sum) | **`137 W / 0% Cap / 1,983 J`** | **100% fluent** across all 3 modalities + `7.9 s` speech (`16.4–19.7×` vs 2G Offload!) |

### 2.3 `MiniCPM-o 2.6`, `MiniCPM-o 4.5` & `Qwen3.5-9B` (`1× RTX 4090`, Real Prompts + `ZipDecodeGraph`)

| Model | Mode | Load / Peak VRAM (GiB) | Prefill `4×1024` (ms / tok/s) | Eager Decode (ms / tok/s) | **Graph Decode (ms / tok/s, P99)** | Power / Cap / Energy | Real-Prompt Top-1 / KL |
|---|---|---:|---:|---:|---|---|---|
| **MiniCPM-o 2.6** (Qwen2.5-7B) | `bf16` | `15.90 / 17.09` | `415.0` (`9,871`) | `17.27` (`57.9`) | `17.41` (`57.4`, P99 `17.47`) | `403 W / 63.2% / 949 J` | `100.00% / 0.00000` |
| | `lossless` (`ZipFloat`) | `12.46 / 13.78` (`-19.4%`) | `442.9` (`9,248`) | `27.07` (`36.9`) | N/A | `427 W / 87.8% / 1,305 J` | **`100.00% / 0.00000`** |
| | **`balanced` (`ZipOmni`)** | **`10.05 / 11.28`** (`-34.0%`) | **`263.0` (`15,572`, `1.58×`)** | `18.41` (`54.3`) | **`11.02` (`90.7`, `1.58×`, P99 `11.03`)** | **`315 W / 0.0% / 618 J`** (`-34.9%`) | **`96.53% / 0.00352`** |
| **MiniCPM-o 4.5** (Qwen3-8B) | `bf16` | `17.15 / 18.34` | `482.5` (`8,488`) | `29.13` (`34.3`) | `20.10` (`49.8`, P99 `20.11`) | `335 W / 45.1% / 1,107 J` | `100.00% / 0.00000` |
| | `lossless` (`ZipFloat`) | `13.46 / 14.65` (`-20.1%`) | `507.6` (`8,069`) | `43.40` (`23.0`) | N/A | `335 W / 34.9% / 1,434 J` | **`100.00% / 0.00000`** |
| | **`balanced` (`ZipOmni`)** | **`10.78 / 11.97`** (`-34.7%`) | **`313.2` (`13,078`, `1.54×`)** | `29.40` (`34.0`) | **`13.07` (`76.5`, `2.23×`, P99 `13.11`)** | **`262 W / 0.0% / 737 J`** (`-33.4%`) | **`98.61% / 0.00547`** |
| **Qwen3.5-9B** (24L GDN + 8L Attn) | `bf16` | `17.79 / 19.75` | `672.0` (`6,095`) | `38.26` (`26.1`) | `20.77` (`48.1`, P99 `20.82`) | `318 W / 44.7% / 1,420 J` | `100.00% / 0.00000` |
| | `lossless` (`ZipFloat`) | `14.05 / 16.02` (`-18.9%`) | `696.0` (`5,885`) | `48.91` (`20.4`) | N/A | `327 W / 38.3% / 1,705 J` | **`100.00% / 0.00000`** |
| | **`balanced` (`ZipOmni`)** | **`11.45 / 13.42`** (`-32.1%`) | **`503.1` (`8,142`, `1.34×`)** | `38.85` (`25.7`) | **`13.69` (`73.1`, `2.79×`, P99 `13.74`)** | **`255 W / 0.0% / 1,017 J`** (`-28.4%`) | **`98.61% / 0.00159`** |

---

## 3. Video & Joint A/V DiT Full Matrices (`results/unified/phase2/` & `results/minimax_h3/`)

### 3.1 `Wan2.1-T2V-1.3B` (`480×832`, 81 frames, `seq=32,760`)

| Configuration | GPUs | Steady E2E (s) | TE / DiT / VAE (s) | VRAM (GiB) | Power / Energy / Cap | PSNR (dB) | SSIM | LPIPS |
|---|---:|---:|---|---:|---|---:|---:|---:|
| **20-NFE Baselines** | | | | | | | | |
| `BF16` (Native Diffusers) | 1 | `106.67` | `7.20 / 90.47 / 8.99` | `13.75` | `418 W / 44,556 J / 67.6%` | `Ref` | `Ref` | `Ref` |
| `SageAttention 1.0.6` | 1 | `85.29` | `7.19 / 69.13 / 8.97` | `13.75` | `412 W / 35,083 J / 81.0%` | — | — | — |
| `Cache-DiT 1.5.1 (DBCache / TaylorSeer)` | 1 | `58.32 / 58.40` | `7.11 / 42.35 / 8.86` | `14.14` | `395 W / 23,038 J / 57.6%` | `23.64 / 23.71` | `0.772 / 0.794` | `0.180 / 0.142` |
| `Goldilocks / MagCache / TaylorSeer` (BF16) | 1 | `61.30 / 61.39 / 61.06` | `7.21 / 45.12 / 8.97` | `13.75` | `393 W / 24,062 J / 51.5%` | **`23.81`** / `23.76` / `22.21` | **`0.784`** / `0.776` / `0.764` | **`0.161`** / `0.174` / `0.161` |
| `2G BF16 CFG-PP` | 2 | `57.04` | `7.01 / 45.05 / 4.97` | `13.9 / 7.5` | `779 W / 44,362 J / 42.2%` | `56.72` | `0.9993` | `0.0002` |
| **ZipOmni 20-NFE** | | | | | | | | |
| `1G lossless` (`ZipScale-FP16`) | 1 | `101.98` | `0.04 / 93.24 / 8.69` | `19.49` | `440 W / 44,910 J / 52.5%` | **`28.77`** | **`0.9198`** | **`0.0462`** |
| `1G ultrafid` (0-Skip) | 1 | `67.48` | `0.05 / 58.74 / 8.69` | `18.40` | `428 W / 28,900 J / 88.2%` | `22.67` | `0.8285` | `0.1136` |
| `1G balanced` (0-Skip) / `+Goldilocks` | 1 | `66.85` / **`37.90`** | `0.04 / 29.21 / 8.64` | `18.54` | `421 W / 15,961 J` (`-64%` E) | `21.94` / `21.22` | `0.810` / `0.766` | `0.127` / `0.182` |
| `2G ultrafid` / `balanced` (0-Skip) | 2 | `34.12` / `33.85` | `0.04 / 29.14 / 4.67` | `15.0 / 6.6` | `827 W / 27,991 J` | `22.67` / `21.94` | `0.828` / `0.810` | `0.114` / `0.127` |
| **`2G balanced + Goldilocks`** | 2 | **`19.34`** (**`2.95×` vs 2G**) | `0.04 / 14.67 / 4.62` | `15.0 / 6.6` | `800 W / 15,470 J` | `21.22` | `0.766` | `0.182` |
| **4-Step CausVid Distilled (Strictly 0-Skip)** | | | | | | | | |
| `1G BF16 4-step` (Ref) | 1 | `24.93` | `6.94 / 9.00 / 8.98` | `13.76` | `330 W / 8,196 J / 32.2%` | `Ref` | `Ref` | `Ref` |
| `1G lossless` / `ultrafid` / `balanced` | 1 | `18.06 / 14.60 / 14.55` | `0.04 / 5.82 / 8.68` | `18.79` | `407 W / 5,910 J` | `27.63 / 19.14 / 19.13` | `0.952 / 0.773 / 0.765` | `0.022 / 0.137 / 0.142` |
| **`2G fp16+V3` (Recommended 4-step)** | 2 | **`11.17`** (`2.23×`) | `0.05 / 6.47 / 4.65` | `7.9 / 13.1` | `579 W / 6,465 J / 26.7%` | **`24.49`** | **`0.9225`** | **`0.0445`** |
| `2G balanced` / `turbo` | 2 | **`10.51`** / `9.45`* | `0.04 / 5.81 / 4.66` | `7.1 / 13.6` | `612 W / 6,426 J / 28.6%` | `19.13` / `12.93`* | `0.765` / `0.362`* | `0.142` / `0.526`* |

### 3.2 `Wan2.2-TI2V-5B` (`704×1280`, 121 frames)

| Configuration | GPUs | Steady E2E (s) | TE / DiT / VAE (s) | VRAM (GiB) | Power / Energy / Cap | PSNR (dB) | SSIM | LPIPS |
|---|---:|---:|---|---:|---|---:|---:|---:|
| **20-NFE** | | | | | | | | |
| `1G BF16` / `Sage1` | 1 | `90.60` / `86.27` | `6.44 / 57.76 / 26.39` | `20.44` | `411 W / 37,220 J / 87.8%` | `Ref` | `Ref` | `Ref` |
| `1G lossless` / `ultrafid` / `balanced` (0-Skip) | 1 | `85.20 / 72.79 / 71.42` | `3.48 / 41.62 / 26.31` | **`13.78`** (`-32.6%`) | `408 W / 29,067 J / 54.0%` | `27.06 / 24.55 / 24.23` | `0.925 / 0.909 / 0.905` | `0.090 / 0.111 / 0.114` |
| `1G balanced + Goldilocks` | 1 | **`51.06`** (`1.77×`) | `3.55 / 21.24 / 26.28` | `13.78` | `403 W / 20,534 J / 60.8%` | `22.55` | `0.8715` | `0.1632` |
| `2G BF16 CFG-PP` | 2 | `51.55` | `6.09 / 28.87 / 16.59` | `20.8 / 13.8` | `756 W / 38,829 J / 56.9%` | `72.25` | `1.0000` | `0.0000` |
| `2G balanced` (0-Skip) / **`+Goldilocks`** | 2 | `39.85` / **`29.55`** (`1.74×`) | `2.52 / 10.79 / 16.23` | `13.8 / 9.7` | `746 W / 21,975 J / 25.5%` | `24.23` / `22.55` | `0.905` / `0.871` | `0.114` / `0.163` |
| **4-Step Turbo Distilled (Strictly 0-Skip)** | | | | | | | | |
| `1G BF16 4-step` (Ref) | 1 | `38.63` | `6.57 / 5.75 / 26.32` | `20.44` | `377 W / 14,513 J / 61.0%` | `Ref` | `Ref` | `Ref` |
| `1G lossless` / `fp16+V3` / `balanced` | 1 | `34.41 / 33.98 / 33.04` | `2.64 / 4.18 / 26.22` | `13.73` | `407 W / 13,416 J` | **`38.99 / 34.13 / 27.77`** | **`0.991 / 0.977 / 0.913`** | **`0.008 / 0.022 / 0.078`** |
| **`2G fp16+V3` (Ultra-Fidelity 4-step)** | 2 | `23.95` (`1.61×`) | `2.75 / 4.89 / 16.32` | `14.7 / 8.6` | `626 W / 14,902 J / 25.3%` | **`34.13`** | **`0.9771`** | **`0.0217`** |
| **`2G balanced (non-tiled Halo-4 VAE)`** | 2 | **`20.69`** (`1.87×`) | `4.72 / 4.17 / 11.79` | `18.8 / 13.4` | `485 W / 9,994 J / 9.7%` | **`27.75`** | **`0.9124`** | **`0.0786`** |

### 3.3 `MiniMax-H3 FL2VA` (`1344×768`, 107 frames, 4.46 s stereo — `zipomni/backends/minimax_h3/REPORT_MINIMAX_H3.md`)

Full Stage-3 Go/No-Go audit, per-layer CUDA Event breakdown, and manual 5-frame + 4× residual heatmap inspection are documented in [`zipomni/backends/minimax_h3/REPORT_MINIMAX_H3.md`](../zipomni/backends/minimax_h3/REPORT_MINIMAX_H3.md) with visuals under `figures/minimax_h3/`. Key Pareto points:
- **`2G` 4-step `Turbo-SLA` (`TE-INT8`, Recommended)**: **`18.80 s`** steady (`19.89 s` raw, **`1.77×`** vs `33.3 s` 2G BF16+SLA85%, **`19.7×`** vs `370.4 s` 1G BF16), `PSNR = 20.52 dB / SSIM = 0.6817 / Audio MAD = 0.0405`.
- **`2G` 4-step `Turbo-SLA` (`TE-INT4`, Max Speed)**: **`18.05 s`** steady (`19.07 s` raw, **`20.5×`** vs 1G BF16), `PSNR = 20.18 dB / SSIM = 0.6408`.
- **`1G` 4-step `Turbo-SLA` (`TE-INT8`)**: **`30.44 s`** steady (`31.31 s` raw, **`1.34×`** faster than `v3` `40.71 s`, **`12.2×`** vs 1G 20-NFE), `PSNR = 19.80 dB / SSIM = 0.6227`.
- **`2G` 4-step `v1.3` Balanced (0-Skip)**: **`22.99 s`** steady (`2.15×` vs `49.41 s` 2G BF16), `PSNR = 19.84 dB / SSIM = 0.7027 / Audio MAD = 0.0107`.
- **`2G` 20-NFE Dense Hybrid / Goldilocks SCM-8**: **`86.67 s`** (`PSNR 22.51 dB`, lowest `Audio MAD = 0.00232`) / **`56.02 s`** (`PSNR 22.34 dB`, `Audio MAD = 0.00957`, **`3.54×`** vs 2G BF16 SHM `198.2 s`).

---

## 4. Runtime, Multi-Tenant Mixed-SLA Serving, `ZipConnector` & `ZipPower` Verification

### 4.1 Live Multi-Tenant Mixed-SLA Co-Serving (`results/unified/mixed_sla_serving.json`)

Concurrent **Foreground Interactive Agent Chat** (`MiniCPM-o 4.5`, 9B Qwen3-8B Omni, 64-tok turns, SLA: `TPOT <= 20 ms`, `P99 ITL <= 25 ms`, `TTFT <= 150 ms` on 2G) alongside **Background 4-Step Video Generation** (`Wan2.1-T2V-1.3B` CausVid LoRA, `480×832`, 81 frames):

| Configuration | GPUs | FG Chat TPOT (`tok/s`) | FG Max P99 ITL | FG Queue Wait | BG Video Wall (TE / DiT / VAE) | Peak VRAM (GiB) | Energy / Power |
|---|---:|---:|---:|---:|---|---:|---|
| `2G BF16 Naive` (Eager Chat \|\| BF16 DiT) | 2 | `33.31 ms` (`30.7 tok/s`) | `244.69 ms` (`0%` SLA) | `1,043.7 ms` | `24.66 s` (`6.94 / 8.90 / 8.81`) | `16.93 / 13.27` | `10,752 J` (`437 W`) |
| **`2G ZipOmni Mixed-SLA`** (`ZipDecodeGraph` \|\| `balanced` DiT) | 2 | **`13.32 ms` (`75.1 tok/s`, `2.50×`)** | **`19.81 ms` (`12.4×` lower)** | **`0.08 ms`** | **`14.66 s` (`1.68×`)** (`0.10 / 5.79 / 8.78`) | **`10.63`** / `17.63` | **`7,543 J` (`-29.9%`)** |
| `1G BF16 Naive` (9B Chat + Wan2.1 DiT) | 1 | **OOM** (`32.10 GiB > 24 GiB`) | — | — | **OOM** | `> 24.0` | — |
| **`1G ZipOmni Co-Located + 2 MiB VMM`** (Step-Boundary Preempt) | 1 | **`13.07 ms` (`76.5 tok/s`, `100%` SLA)** | **`13.12 ms`** | **`0.01 ms`** | **`20.84 s`** (`1` mid-DiT preemption; `6` VMM remaps) | **`14.61`** (+`2.0` VMM) | **`8,074 J` (`356 W`)** |

> *Honest systems note*: In `2G ZipOmni Mixed-SLA`, **5/5** chat turns pass `TPOT <= 20 ms` (`13.06–13.63 ms`) and `P99 ITL <= 25 ms` (`13.11–19.81 ms`), while 2/5 turns see `162–205 ms` prefill from single-process Python GIL sharing with GPU 1's DiT thread (total strict SLA `60%`, vs `0%` BF16). In `1G ZipOmni Co-Located + VMM`, both 9B Chat and Wan2.1 4-step DiT + tiled FP32 VAE co-exist on **one single 24 GiB RTX 4090** with `2.0×` VA oversubscription (`6` live 2 MiB remaps, `0` OOM, `100%` SLA pass).

### 4.2 Real-Time Full-Duplex Omni Voice/Video (`< 400 ms` TTFA, `< 10 ms` Barge-In — `results/unified/full_duplex_results.json`)

2-process GIL-free `FullDuplexOmniEngine` (`zipomni/runtime/full_duplex.py`) combining **`ThinkerGraphStreamer`** (Static-KV CUDA Graph + in-graph `hidden + emb` capture over `ZipLinear` + `SDPA`), **`TalkerDecodeGraph`** (Static-KV CUDA Graph, `17.91 → 5.22 ms/step` BF16 bit-exact or `3.72 ms/step` `ZipLinear`), and bucketed **`Token2WavGraph`** (hoisted `ECAPA` + sync-free BF16 RK4 DiT ODE + FP32 BigVGAN: `L=12` **`695.3 → 58.2 ms` (`12.0×`)** at `MCD = 0.27 dB`, `MelCos = 0.99985`):

| Model | Configuration (`2× RTX 4090`) | Text TTFA | Image TTFA | Audio TTFA | E2E (6s speech) / RTF | Barge-In Stop | Peak VRAM (GiB) | Energy / Cap | Audio Fidelity vs. BF16 Ref (`MCD / MelCos`) |
|---|---|---:|---:|---:|---|---:|---:|---|---|
| **Qwen2.5-Omni-7B** | `2G BF16 Disagg` (Eager) | `1,981.1 ms` | `1,636.3 ms` | `1,494.6 ms` | `9.41–10.13 s` (`RTF 1.57–1.69`) | — | `16.81 / 4.34` | `6,670 J` / `0%` | `Ref` |
| | **`2G ZipOmni Full-Duplex` (`ultrafid`, Rec.)** | **`275.4 ms` (`7.19×`)** | **`414.0 ms` (`3.95×`)** | **`350.9 ms` (`4.26×`)** | **`2.83–2.95 s` (`RTF 0.47–0.49`, `3.4×`)** | **`9.6 ms`** | **`10.94 / 3.76`** | **`2,576 J` (`-61.4%`)** / `0%` | **Text: `2.64 dB / 0.9976`** · Img `4.46` · Aud `4.14` (**100% identical text**) |
| | `2G ZipOmni Full-Duplex` (`balanced` Talker) | `272.6 ms` | `413.3 ms` | `341.9 ms` | **`2.43–2.57 s` (`RTF 0.40–0.43`, `3.9×`)** | — | `10.94 / 2.59` | **`2,196 J` (`-67.1%`)** / `0%` | `4.94–10.54 dB / 0.982` *(disclosed Talker W8A16 drift)* |
| **Qwen2.5-Omni-3B** | `2G BF16 Disagg` (Eager) | `2,127.5 ms` | `2,341.8 ms` | `1,774.5 ms` | `9.60–10.46 s` (`RTF 1.60–1.74`) | — | `8.99 / 2.51` | `6,214 J` / `0%` | `Ref` |
| | **`2G ZipOmni Full-Duplex` (`ultrafid`)** | **`227.5 ms` (`9.35×`)** | **`374.9 ms` (`6.25×`)** | **`288.0 ms` (`6.16×`)** | **`2.05–2.22 s` (`RTF 0.34–0.37`, `4.7×`)** | **`6.95 ms`** | **`6.50 / 1.86`** | **`1,676 J` (`-73.0%`)** / `0%` | `4.52–10.82 dB / 0.961` (`TPOT 10.1 ms`) |

### 4.3 Real-Time Streaming Interactive Video / World Model (`Wan2.1-1.3B` 4-Step CausVid — `results/unified/streaming_world_results.json`)

Disaggregated 2-GPU pipeline (`zipomni/generation/streaming_world.py`): **GPU 0** denoises rolling 21-frame chunks (`T_lat=6`, 1-latent Flow-Matching anchor continuation = 20 net new frames/chunk) concurrently while **GPU 1** runs an async resident **`AutoencoderKLWan` BF16 VAE** (Go/No-Go gate verified vs FP32 VAE: **`1.98×` faster**, **`52.94 dB` PSNR**, **`0.9975` SSIM**, **`0.00022` LPIPS**) + resident **`ZipScale-FP8` UMT5** (`40–70 ms` live prompt switching). Measured across **5 consecutive chunks (101 frames) with 2 live interactive prompt switches** (Noon → Sunset → Starry Twilight):

![Streaming World 480p 6-Frame Visual Comparison](../figures/streaming_world/world_stream_480p_strip.png)

| Resolution | Configuration | GPUs | TTFF | Sustained FPS | Overall (101f Wall) | DiT / VAE / Prompt Switch | Peak VRAM (GiB) | Energy / Cap | 101-Frame Quality vs. 1G BF16+FP32 Ref (`PSNR / SSIM / LPIPS`) |
|---|---|---:|---:|---:|---|---|---:|---|---|
| **480p** (`832×480`) | `1G BF16 Serial` (`FP32 VAE`) | 1 | `10.16 s` | `2.89 FPS` | `2.67 FPS` (`37.84 s`) | `1.51 / 2.24 / 6.31 s` | `13.77` | `8,830 J` / `0%` | `Ref` |
| | `2G BF16 Pipelined` (`FP32 VAE`) | 2 | `3.82 s` | `8.73 FPS` | `7.78 FPS` (`12.98 s`) | `1.51 / 2.24 / 0.05 s` | `3.12 / 19.00` | `8,067 J` / `0%` | `99.99 dB / 1.0000 / 0.0000` |
| | **`2G ZipOmni fp16+V3` + `BF16 VAE` (Rec.)** | 2 | **`2.53 s`** | **`15.07 FPS` (`1.73×` vs 2G)** | **`12.88 FPS` (`7.84 s`)** | `1.30 / 1.14 / 0.06 s` | **`3.19 / 11.70`** | **`5,368 J` (`-33.5%`)** / `0%` | **`23.38 dB / 0.8952 / 0.0616`** (visually audited above) |
| | **`2G ZipOmni balanced` + `BF16 VAE`** | 2 | **`2.31 s`** | **`16.58 FPS` (>16 FPS RT!)** | **`14.15 FPS` (`7.14 s`)** | `1.12 / 1.14 / 0.07 s` | **`2.03 / 11.70`** | **`4,888 J` (`-39.4%`)** / `0%` | `20.28 dB / 0.8266 / 0.1258` |
| **384p** (`672×384`) | `1G BF16 Serial` (`FP32 VAE`) | 1 | `8.44 s` | `3.74 FPS` | `3.39 FPS` (`29.82 s`) | `0.84 / 1.42 / 6.15 s` | `13.89` | `5,927 J` / `8.5%` | `Ref` |
| | `2G BF16 Pipelined` (`FP32 VAE`) | 2 | `2.28 s` | `13.76 FPS` | `12.48 FPS` (`8.09 s`) | `0.83 / 1.42 / 0.04 s` | `3.09 / 16.20` | `4,835 J` / `21.6%` | `99.99 dB / 1.0000 / 0.0000` |
| | **`2G ZipOmni fp16+V3` + `BF16 VAE` (Rec.)** | 2 | **`1.53 s`** | **`25.49 FPS` (>24 FPS RT!)** | **`21.62 FPS` (`4.67 s`)** | `0.76 / 0.72 / 0.04 s` | **`3.14 / 10.20`** | **`3,051 J` (`-36.9%`)** / **`0%`** | **`22.67 dB / 0.8916 / 0.0715`** |
| | **`2G ZipOmni balanced` + `BF16 VAE`** | 2 | **`1.41 s`** | **`26.11 FPS` (`1.90×` vs 2G)** | **`22.59 FPS` (`4.47 s`)** | `0.64 / 0.72 / 0.06 s` | **`1.90 / 10.20`** | **`2,767 J` (`-42.8%`)** / **`0%`** | `19.46 dB / 0.8195 / 0.1269` |

### 4.4 Core Runtime Primitives

- **`StageVMMManager` (`UnifiedVMMPool`, self-contained CUDA Driver VMM)**: `4.0 GiB` physical 2 MiB slabs backing `12.0 GiB` VA (`3.0×` oversubscription) across 4 omni stages with `zero_va_pointer_churn = True`.
- **`ElasticGreenContext` (CUDA 13.2)**: `96:32` SM partition created in `3.47 ms`, handoff `3.33 / 4.64 µs`, `1.186×` concurrent heavy-GEMM || light-GEMV co-execution speedup, GreenScale admission law verified across `r=0.15 (reject)`, `r=0.80 B=1 (admit)`, and `r=0.80 B=4 (reject)`.
- **`ZipConnector` (`P2P=False` PCIe Gen4, 64 MiB)**: Naive CPU bounce `1.6 GB/s` → PyTorch `.to()` `22.0 GB/s` → **`ZipConnector + ZipAct` `35.3 GB/s` (`1.60×`)**.
- **`ZipPower` Mixed-Modality Serving (`Exp 3`, Qwen2.5-Omni-7B)**: `SW_Power_Cap: 64.3% → 0.0%`, `+121.1 MHz` sustained boost (`2730 MHz`), `13.2×` lower P99 decode ITL (`408.1 → 30.9 ms`), `-35.8%` energy/req.

---

## 5. Honest Accuracy Boundaries & Negative Results (No-Go Disclosures)

1. **Aggressive INT4 (`turbo`) on Small / Distilled DiT**: On `Wan2.1-T2V-1.3B` (only 1.3B parameters), `turbo` (`2S-FWHT INT4 + V5-Full INT4`) degrades fidelity sharply (`PSNR = 12.9–15.6 dB, SSIM = 0.36–0.52, LPIPS = 0.50`). **Recommendation**: Use `fp16+V3` (`24.49 dB / 0.922 SSIM` on 4-step Wan2.1; `34.13 dB / 0.977 SSIM` on 4-step Wan2.2) or `balanced` / `ultrafid`, reserving `turbo` strictly for preview drafts.
2. **Small Talker Models under `ZipFloat` Triton GEMV**: Applying `ZipFloat` to `Qwen2.5-Omni-7B`'s tiny `~1.5 GiB` Talker over 300 sequential `M=1` steps added `+2.4 s` Triton launch overhead (`9.52 s` vs `7.14 s`); `ultrafid` now keeps Talker in exact `BF16` (zero overhead, bit-exact audio).
3. **Single-Process Threaded Stage-PP GIL Contention**: Running Thinker and Talker concurrently in Python threads (`generate_streaming`) suffers `2.7–3.5×` CPython GIL contention (`TPOT 55–79 ms`); always use `MultiProcessStagePP` (`mp_stage_pp.py`) for dual-GPU Stage-PP (`TPOT 19.3 ms, TTFA 1.60 s`).
4. **MiniMax-H3 No-Go Gates**: `ZipScale-FP8` on MiniMax-H3 20-NFE ran slower (`38.43` vs `35.89 ms/L`), hotter (`449.4 W`, `100% Cap`), and with `2–4×` higher Rel-L2 than `ZipMP-I8++` (NO-GO); zero-finetuning late-step 40% block sparsity degraded stereo `Audio MAD` by `4.5×` (NO-GO); `TE-INT8` is enabled for 4-step models (`-1.0 s`, zero PSNR loss) and disabled for 20-NFE Ultra-Fidelity.
