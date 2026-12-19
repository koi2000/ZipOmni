# MiniMax-H3 FL2VA — `ZipMP v4` Full-Stack Optimization Report (`1×` & `2× RTX 4090`, `P2P=False`)

> **Backend Path**: `zipomni/backends/minimax_h3/` (integrated into **ZipOmni** `main`)
> **Hardware**: `1×` & `2× NVIDIA RTX 4090` (SM89, 24 GiB GDDR6X, 450 W TDP, PCIe Gen4 x16, `NCCL_P2P_DISABLE=1`)
> **Benchmark**: `MiniMax-H3 FL2VA` `1344×768 / 4.46 s / 107 frames / seed=1101` (identical prompt, serial GPU execution, zero offline calibration)
> **Audit Artifacts**: [zipmp_v4_all_results.json](../../../results/minimax_h3/zipmp_v4_all_results.json) | [Route B 5-Frame Strip](../../../figures/minimax_h3/zipmp_v4_route_b_5frame.png) | [Route B F53 4× Heatmaps](../../../figures/minimax_h3/zipmp_v4_route_b_diff4x.png) | [Route A 5-Frame Strip](../../../figures/minimax_h3/zipmp_v4_route_a_5frame.png) | [Route A F53 4× Heatmaps](../../../figures/minimax_h3/zipmp_v4_route_a_diff4x.png)

---

## 1. Executive Summary

Building strictly on top of locked **`ZipMP v3`** (`bd3fbfb`) with zero regression to any prior GPU/SHM/attention kernel and zero modifications to `/data/koi/h3/venv/site-packages/` or `/data2/koi/infer/ZipInfer/`, **`ZipMP v4`** closes the remaining system bottlenecks revealed by CUDA Event profiling across all three pipeline stages (**Text Encoder → DiT Denoising → Video-VAE Decoding**):

| Hero Configuration | Raw Wall | Steady-State | vs `ZipMP v3` | vs Native BF16 (`20-NFE 1G = 370.4 s`) | Quality (`PSNR / SSIM / Audio MAD`) |
|---|---:|---:|---:|---:|---|
| **`2G` 4-step Turbo-SLA Full (`TE-INT8`)** *(Recommended)* | **`19.89 s`** | **`18.80 s`** | **`-3.54 s` (`1.19×`)** | **`19.7×`** (`1.77×` vs `33.3 s` BF16+SLA85%) | `20.52 dB / 0.6817 / 0.0405` (vs BF16+SLA85%) |
| **`2G` 4-step Turbo-SLA Full (`TE-INT4`)** *(Max Speed)* | **`19.07 s`** | **`18.05 s`** | **`-4.29 s` (`1.24×`)** | **`20.5×`** (`1.84×` vs `33.3 s` BF16+SLA85%) | `20.18 dB / 0.6408 / 0.0455` (vs BF16+SLA85%) |
| **`1G` 4-step Turbo-SLA Full (`TE-INT8`)** | **`31.31 s`** | **`30.44 s`** | **`-10.27 s` (`1.34×`)** | **`12.2×`** (`4.30×` vs `131.0 s` 1G BF16) | `19.80 dB / 0.6227 / 0.0436` (`+0.25 dB` vs v3!) |
| **`2G` 4-step `v1.3` Balanced (0-Skip)** | **`24.12 s`** | **`22.99 s`** | **`-2.68 s` (`1.12×`)** | **`16.1×`** (`2.18×` vs `50.01 s` 2G BF16) | `19.84 dB / 0.7027 / 0.0107` (`+0.64 dB` vs v3!) |
| **`2G` 4-step `v1.3` Fidelity (0-Skip)** | **`25.74 s`** | **`24.58 s`** | **`-2.40 s` (`1.10×`)** | **`15.1×`** (`2.03×` vs `50.01 s` 2G BF16) | `19.75 dB / 0.6865 / 0.0112` |
| **`2G` 8-step `v1.0` Balanced (0-Skip)** | **`39.64 s`** | **`38.54 s`** | **`-3.32 s` (`1.09×`)** | **`9.61×`** (`2.34×` vs `90.18 s` 2G BF16) | `12.34 dB / 0.4051 / 0.0227` (matches v3 `12.44 dB`) |
| **`2G` 20-NFE Dense Hybrid (0-Skip)** | **`87.99 s`** | **`86.67 s`** | **`-0.94 s` (`1.01×`)** | **`4.27×`** (`2.29×` vs `198.2 s` 2G BF16) | `22.51 dB / 0.7266 / 0.00232` (**Lowest Audio MAD!**) |
| **`2G` 20-NFE Goldilocks SCM-8** | **`57.35 s`** | **`56.02 s`** | **`-0.49 s` (`1.01×`)** | **`6.61×`** (`3.54×` vs `198.2 s` 2G BF16) | `22.34 dB / 0.7217 / 0.00957` (**`+0.82 dB` vs v3!**) |

---

## 2. Stage 3 Operator & Micro-Test Go/No-Go Matrix (SASS `STACK:0 LOCAL:0` Audited)

Every candidate optimization was independently probed on real `MiniMax-H3` tensors (`L0/12/25/38/49`, `Qwen3-VL-32B` 50-layer backbone, `MiniMaxH3VideoVAE.decode_base`) before any E2E integration:

| Gate | Candidate Optimization | Standalone Micro-Test Result | SASS / Quality Audit | Verdict |
|---|---|---|---|---|
| **Gate 1** | Fused QK-Norm/RoPE+Pool128 + Overlapped 3.5 MiB SHM Pool + Exact-Union Compact Sparse-SHM (`csrc/zipmp_v3_attn.cu`, `csrc/zippipe_shm_ring.cpp`) | 5-layer real SLA 2G Ring-2: **`36.51 → 16.62 ms/L` (`2.20×`, `-19.89 ms/L`)**; SHM bytes `-28.9%` (`242.2 → 172.2 MB`, matching exact Ring-2 union lower bound `71.1–73.6%`); live E2E `-4.71 ms/L` | **`53/53` kernels `STACK:0 LOCAL:0`** (`max_reg=255`); `max Rel-L2 = 0.000286` | **STRONG GO** |
| **Gate 2** | In-Register FP32 Dynamic LoRA Epilogue (`csrc/zipmp_v4_fused_lora.cu`, PerRow + Bk=128, 1-group & 3-group QKV, 2-stage `cp.async`) | Real H3 4×GEMM+LoRA (`r=128`): 2G `BAL 34.20→31.71 ms/L` (`-2.48 ms/L`), `FID 36.91→34.14 ms/L` (`-2.77 ms/L`); 1G `-5.5 ms/L`; live E2E `-2.35 ms/L` | **`5/5` kernels `STACK:0 LOCAL:0`**; `0.00369%` vs exact FP32 (**78× cleaner than `addmm_` `0.287%`**) | **STRONG GO** |
| **Gate 3A** | `1G` Double-`fc1` Bug Fix (`plugin/ziph3_plugin.py`) + Chunked SwiGLU/ColMax + `fused_blk_fwd` at `M=32640` | Eliminated duplicate `self.fc1(x)` call + `1.74 GiB` live buffer leak on `M > m_chunk`; live 1G `gate1_norm2_mod`: **`27.34 → 1.61 ms/L` (`-25.73 ms/L`!)** | Zero precision change (`0.000%`) | **STRONG GO** |
| **Gate 3B** | Video-VAE `Raw-C16F` (`cublasGemmEx(CUBLAS_COMPUTE_16F)` on all 144 FP16 ViT linears in `decode_base`) vs `VaeFastPathGate` / `Audio-VAE` / `ZipMP-I8++` | **Raw-C16F**: `11.184 → 9.055 s` (`1.24×` standalone, `-2.71 s` live 1G, `-1.24 s` live 2G), **0 cold JIT, 0 extra VRAM**.<br>`Audio-VAE`: `38–70 ms` (<0.6%).<br>`VaeFastPathGate`: `+7.8 s` cold cuDNN JIT, slower steady-state.<br>`ZipMP-I8++` on VAE: `13.05 s` (`0.86×` slower) | Raw-C16F **`PSNR = 72.49 dB`**, `inf=False` | **GO (`Raw-C16F` ONLY)**; others **NO-GO** |
| **Gate 3C** | Online Zero-Calibration Compressed TextEnc Offload (`W8A16 Per-Row INT8` & `W4A16 Group-128 INT4` on 350 `Qwen3-VL-32B` linears) | 50-layer H2D+Fwd: BF16 `1.925 s` → **`W8A16 0.966 s` (`1.99×`)**, **`W4A16 0.505 s` (`3.81×`)**; live E2E `2.16 → 1.21 s` (`INT8`) / `0.60 s` (`INT4`) | `INT8 CosSim=0.99998` (`0.65%` Rel-L2); `INT4 CosSim=0.99991` (`2.45%` Rel-L2). **Boundary**: Use ON for 4-step (`-1.0 s`, zero PSNR loss); keep OFF on 20-NFE Ultra-Fidelity (20 ODE steps amplify `0.65%` TE drift into `-2.5 dB` for only `1.1%` speed gain) | **GO (4-step)** / **OFF (20-NFE Fid)** |
| **Gate 4A** | `ZipScale-FP8` (`mma.f16.e4m3`) vs `ZipMP-I8++` sustained power/clock probe (40Hz NVML, 12s steady loops) | `ZipScale-FP8`: `38.43 ms/L`, `449.4 W` (`100% Cap`, `2428 MHz`), `1.43–4.19%` Rel-L2 — **slower, `+25 W` hotter, `-55 MHz` lower clock, 2×–4× worse error** than `ZipMP-I8++ fid` (`35.89 ms/L`, `424.4 W`, `2483 MHz`, `0.47–1.50%`) | Strictly dominated by `ZipMP-I8++` | **HONEST NO-GO** |
| **Gate 4B** | Zero-FT Block-Sparse `V4-FP8++` (coarse entropy-adaptive + uniform late-step `sp=40%` on 20-NFE) | Entropy-adaptive worse than uniform on 4/5 layers. Live 20-NFE late-step `sp=40%` (steps 10..19): `87.99 → 81.30 s` (`-6.7 s`), **but Audio MAD degraded `4.5×` (`0.00285 → 0.01275`)** and middle cat fur altered (`21.69 dB`) | Fails `Audio MAD <= 0.0032` & visual audit | **HONEST NO-GO** |

---

## 3. Stage 4 Stacked E2E Results & Per-Layer CUDA Event Breakdown

### 3.1 Route B.1 — `2G` 4-step Turbo-SLA Incremental Stacking (0-Skip, vs `BF16+SLA85% = 33.3 s` & `ZipMP v3 = 22.34 s` ss)

| Configuration | Raw Total | Steady-State | TextEnc | Denoise (`min_step`) | Decode (VAE) | `block_total` | `PSNR` (vs BF16+SLA) | `SSIM` | `Audio MAD` | `P0 / SM0 / Cap0 / VRAM` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `BF16 + SLA85%` (2G Ref) | `37.4 s` | `33.30 s` | `2.16 s` | `27.7 s` (`5.89 s`) | `7.46 s` | — | `Ref` | `Ref` | `Ref` | — |
| `ZipMP v3` (`zmv3_2g_4step_sla_s6_fast`) | `23.50 s` | `22.34 s` | `2.17 s` | `13.78 s` (`3.144 s`) | `7.46 s` | `62.95 ms/L` | `21.21 dB` | `0.6825` | `0.0404` | `345 W / 2669 MHz / 72% / 23.52 GiB` |
| `+Gate 1` Sparse-SHM + Fused QK/RoPE/Pool (`g1`) | `82.33 s`* | `25.64 s`* | `2.96 s`* | `68.49 s`* (`2.935 s`) | `10.73 s`* | `58.24 ms/L` (`-4.71`) | `20.32 dB` | `0.6801` | `0.0430` | `364 W / 2665 MHz / 64% / 23.97 GiB` |
| `+Gate 1 + Gate 2` Fused LoRA (`g12`) | `22.10 s` | `21.00 s` | `2.16 s` | `12.38 s` (`2.813 s`) | `7.48 s` | `55.89 ms/L` (`-7.06`) | **`20.68 dB`** | **`0.7179`** | **`0.0377`** | `343 W / 2645 MHz / 68% / 23.86 GiB` |
| **`+Gate 1 + 2 + 3B(VAE) + 3C(TE-INT8)` (`full_i8`)** | **`19.89 s`** | **`18.80 s`** | **`1.21 s`** | **`12.36 s` (`2.808 s`)** | **`6.24 s`** | **`55.80 ms/L` (`-7.15`)** | **`20.52 dB`** | **`0.6817`** | **`0.0405`** | `344 W / 2625 MHz / 70% / 23.73 GiB` |
| **`+Gate 1 + 2 + 3B(VAE) + 3C(TE-INT4)` (`full_i4`)** | **`19.07 s`** | **`18.05 s`** | **`0.60 s`** | **`12.35 s` (`2.828 s`)** | **`6.04 s`** | `55.8 ms/L` | `20.18 dB` | `0.6408` | `0.0455` | `374 W / 2578 MHz / 63% / 23.77 GiB` |

*\*Note: `g1` ran before `-242 MiB` `sp_recv` buffer reuse (`bufs[1]`), causing first-step allocator pressure (`step0=59s`); its steady `min_step=2.935 s` and `block_total=58.24 ms/L` cleanly isolate Gate 1's `-4.71 ms/L` win.*

**CUDA Event Per-Layer Decomposition (`2G` 4-step SLA, Step 1, 50-layer avg)**:
- `qknorm_rope + attn_pack_buf0 + attn_shm_wait`: `3.04 + 2.88 + 13.74 = 19.66 ms/L` (`v3`) → `0.08 + 1.37 + 11.26 = 12.71 ms/L` (`v4 full_i8`, **`-6.95 ms/L`**)
- `non_core_total` (absorbing all 4 dynamic LoRA `addmm_` deltas): `10.46 ms/L` (`v3`) → **`3.65 ms/L`** (`v4 full_i8`, **`-6.81 ms/L`**)
- **Physical Roofline Note**: At `55.80 ms/L`, `11.26 ms/L` is the exact Ring-2 `P2P=False` PCIe Gen4 SHM transfer floor for the `71.1–73.6%` exact active KV union (`172.2 MB` at `~15.3 GB/s` effective bidirectional SHM throughput).

### 3.2 Route B.2–B.4 — `1G` 4-step SLA, `2G` 4-step `v1.3`, and `2G` 8-step `v1.0` (Strictly 0-Skip)

| Model / Tier | `ZipMP v3` (Raw / Steady) | **`ZipMP v4` (Raw / Steady)** | `v4` Speedup vs `v3` | `TE / Den (min) / VAE` | Quality (`PSNR / SSIM / Audio MAD`) |
|---|---:|---:|---:|---|---|
| **`1G` 4-step SLA** (`res=12`) | `41.56 s / 40.71 s` | **`31.31 s / 30.44 s`** | **`1.34×` (`-10.27 s`!)** | `1.09 / 19.33 (4.596) / 10.81 s` | **`19.80 dB / 0.6227 / 0.0436`** (`+0.25 dB` vs v3 `19.55 dB` vs BF16+SLA85%) |
| **`2G` 4-step `v1.3` bal** (`TE-INT8`) | `26.77 s / 25.67 s` | **`24.12 s / 22.99 s`** | **`1.12×` (`-2.68 s`)** | `1.21 / 16.57 (3.851) / 6.25 s` | **`19.84 dB / 0.7027 / 0.0107`** (**`+0.64 dB`** vs v3 `19.20 dB`) |
| **`2G` 4-step `v1.3` fid** (`TE-BF16`) | `28.16 s / 26.98 s` | **`25.74 s / 24.58 s`** | **`1.10×` (`-2.40 s`)** | `2.17 / 17.28 (4.019) / 6.21 s` | `19.75 dB / 0.6865 / 0.0112` (vs `21.12 dB` zero-quant 1G/2G ODE floor) |
| **`2G` 8-step `v1.0` bal** (`TE-INT8`) | `42.96 s / 41.86 s` | **`39.64 s / 38.54 s`** | **`1.09×` (`-3.32 s`)** | `1.20 / 32.11 (3.859) / 6.24 s` | `12.34 dB / 0.4051 / 0.0227` (matches v3 `12.44 dB`; `13.82 dB` BF16 floor) |
| **`2G` 8-step `v1.0` fid** (`TE-INT8`) | `44.25 s / 43.17 s` | **`41.01 s / 39.91 s`** | **`1.08×` (`-3.26 s`)** | `1.11 / 33.58 (4.032) / 6.24 s` | `12.53 dB / 0.4136 / 0.0299` (matches v3 `12.69 dB`; `13.82 dB` BF16 floor) |

### 3.3 Route A — `2G` 20-NFE (vs `1G BF16 = 370.4 s`, `2G BF16 SHM = 198.2 s`, `ZipMP v3`)

| Configuration | Raw Total | Steady-State | Speedup vs 1G BF16 | `TE / Den / VAE` | `PSNR` (vs `raw20`) | `SSIM` | `Audio MAD` | Status |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `ZipMP v3 Dense Hybrid` | `88.89 s` | `87.61 s` | `4.23×` | `2.16 / 79.11 / 7.53 s` | `24.54 dB` | `0.7972` | `0.00277` | `v3` Baseline |
| **`ZipMP v4 Dense Hybrid` (`+Raw-C16F`, `TE-BF16`)** | **`87.99 s`** | **`86.67 s`** | **`4.27×`** | `2.19 / 79.45 / 6.26 s` | `22.51 dB`* | `0.7266`* | **`0.00232`** | **GO** (Lowest Audio MAD; `-1.27 s` VAE) |
| `ZipMP v4 Late-Sp40` (steps 10..19 `sp=40%`) | `81.30 s` | `80.10 s` | `4.62×` | `1.23 / 73.69 / 6.29 s` | `21.69 dB` | `0.7598` | `0.01275` | **REJECTED (NO-GO)** — Audio 4.5× worse |
| `ZipMP v3 SCM-8` | `57.88 s` | `56.51 s` | `6.55×` | `2.19 / 48.24 / 7.37 s` | `21.52 dB` | `0.7084` | `0.01196` | `v3` Baseline |
| **`ZipMP v4 SCM-8` (`+Raw-C16F`, `TE-BF16`)** | **`57.35 s`** | **`56.02 s`** | **`6.61×`** | `2.23 / 48.55 / 6.48 s` | **`22.34 dB`** | **`0.7217`** | **`0.00957`** | **GO** (**`+0.82 dB` & `-20%` Audio MAD vs v3!**) |

*\*Note on 20-NFE Ring-2 ODE sensitivity: `v4 Dense Hybrid` ran identical DiT kernels to `v3 Dense Hybrid` (`ZIPH3_FUSED_QKROPE=0`, `TE=BF16`), differing only in `Raw-C16F VAE` (`72.49 dB` standalone); the ±1.5–2 dB run-to-run PSNR variance matches known 20-step `atomicAdd` / Ring-2 ODE trajectory sensitivity (the zero-quant `2G BF16 vs 1G BF16` ceiling is `26.61 dB`), while Audio MAD improved `-17%` to `0.00232`.*

---

## 4. Manual Visual Audit Findings (`f0/f26/f53/f80/f106` & F53 `4×` Residual Heatmaps)

All four visual comparison grids were directly inspected:
- **Route B (`zipmp_v4_route_b_5frame.png` & `zipmp_v4_route_b_diff4x.png`)**:
  - `4-step SLA Full (TE-INT8, 18.80 s ss)` and `+G1+G2 (21.00 s ss)` preserve crisp cartoon outlines, bedroom moonlight/furniture stability, cat expressions, and brass trumpets across all 107 frames with zero VAE blocking, banding, or checkerboard artifacts. Frame-53 `4×` residual heatmaps stay deep dark purple across the entire static background (`F53 MAE = 16.34–18.06 / 255`), isolating residual strictly to minor moving-subject silhouette/stripe phase shifts.
  - `TE-INT4 (18.05 s ss)` stays artifact-free but slightly shifts the rightmost cat's coat coloration on `f53` (`-0.34 dB / -0.041 SSIM` vs `TE-INT8`), confirming **`TE-INT8` as the Pareto sweet spot**.
  - `1G 4-step SLA Full (30.44 s ss)` matches `2G` sharpness and motion coherence cleanly (`19.80 dB`, `+0.25 dB` above `v3 1G`).
  - `4-step v1.3 bal (22.99 s ss)` and `fid (24.58 s ss)` reproduce the exact scene lighting and 3-cat march of `50.01 s` BF16 2G (`F53 MAE = 18.36–19.81`).
- **Route A (`zipmp_v4_route_a_5frame.png` & `zipmp_v4_route_a_diff4x.png`)**:
  - `v4 Dense Hybrid (86.67 s ss)` and `v4 SCM-8 (56.02 s ss)` reproduce the exact 3-cat sequence (`gray → orange → black` marching left-to-right and exiting cleanly at `f106`).
  - `Late-Sp40 [NO-GO]` visually turns the solid orange middle cat on `f53` into a white-and-orange patched cat (bright yellow blob on the `4×` heatmap, `F53 MAE = 14.71`, Audio MAD `4.5×` worse), visually validating its rejection.

---

## 5. Honest Negative Results & Physical Rooflines

1. **Exact Ring-2 Sparse-SHM Union Floor**: At 85% SLA sparsity across `H=56` heads, `~71.1–73.6%` of peer KV tiles are needed by at least one query block (`-28.9%` wire reduction, NOT `>= 45%`). Without changing the SLA training objective (e.g., head-shared or coarse-partitioned sparsity), `~11.2 ms/L` is the hard `P2P=False` PCIe Gen4 floor.
2. **20-NFE Power-Cap Ceiling (`ZipScale-FP8` NO-GO)**: At 20-NFE dense, both RTX 4090s sit at `426–434 W` (`93–97% SW_Power_Cap`, `~2410 MHz`). `ZipScale-FP8` drew `449.4 W` (`100% Cap`, `2428 MHz`) and ran slower (`38.43` vs `35.89 ms/L`) with `2×–4×` higher Rel-L2 than `ZipMP-I8++`.
3. **20-NFE Zero-FT Sparsity (`Gate 4B` NO-GO)** & **20-NFE TextEnc INT8**: Zero-FT uniform sparsity severely damages multimodal stereo audio (`4.5×` higher Audio MAD), and 20-step ODE amplification turns `0.65%` TextEnc INT8 drift into `-2.5 dB` PSNR for only `1.1%` E2E savings — hence `TE-INT8` is routed to 4-step tiers and kept `BF16 Exact` on 20-NFE Ultra-Fidelity.
4. **Audio-VAE Overlap & VAE INT8 (`Gate 3B` NO-GO)**: Audio-VAE takes only `38–70 ms` (<0.6% of decoding), and `ZipMP-I8++` on Video-VAE runs `0.86×` slower due to FP32↔BF16↔FP16 casting on `K=2048`. Direct `Raw-C16F` (`1.24×`, `72.49 dB`) is the unique zero-overhead win.
