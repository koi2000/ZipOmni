# ZipOmni: Unified Zip-Native, Power-Aware, Pipeline-Parallel Omni-Modal Serving

**ZipOmni** is a model-agnostic, zero-calibration serving framework for modern omni-modal and multimodal foundation models (dense Thinker--Talker--DiT, 128-expert MoE omni, full-duplex omni, hybrid Gated-DeltaNet linear-/full-attention VLMs, and 480p--768p Video/Audio--Video Diffusion Transformers). It breaks the simultaneous **memory-bandwidth**, **compute**, **`P2P=False` inter-GPU communication**, and **power-cap downclocking** walls of commodity multi-GPU serving via three general pillars:

1. **Unified Single-Copy Dual-Regime Zip Execution (`zipomni/kernels/`)**: Stores each weight matrix once in `1.016 B/elem` (`1.97×` smaller than BF16) and dispatches dynamically on token count `M` — fused W8A16 decode GEMV (or lossless `ZipFloat`) when bandwidth-bound (`M <= M*`), and zero-spill SM89 INT8 Tensor-Core GEMM with a zero-duplicate Compact Top-K BF16 outlier epilogue when compute-bound (`M > M*`). Extends seamlessly to MoE experts (`ZipMoE`), direct-NHD Continuous-FP32 INT8 attention (`ZipAttention V3+++`), and PCIe layer offloading (`ZipLayerOffloader`).
2. **`StageDAG` Pipelining & `ZipConnector` (`zipomni/runtime/`)**: Decomposes any omni model into typed stages (`ENCODER`, `THINKER_PREFILL`, `THINKER_DECODE`, `TALKER`, `DIT_GEN`, `VOCODER`) with GIL-free multi-process Stage-PP (`mp_stage_pp.py`), online-reconfigurable asymmetric Layer-PP (`ZipPPEngine`), and pipelined pinned-host DMA / `ZipPipe-SHM` + `ZipAct` (`1.97×`) / bit-exact `ZipFloat` wire compression over `P2P=False` PCIe links.
3. **`ZipPower` Unprivileged Anti-Throttling (`zipomni/power/`)**: Uses only unprivileged 10–20 Hz `pynvml` telemetry (zero root privileges or clock locks) to combine a power-aware unified roofline model (`tau_PMU = 69 ms`, `R^2 = 0.953`, held-out `MAPE = 0.69%`), sub-PMU-window (`4–8 ms`) `HIGH_PWR <-> LOW_PWR` interleaving, and frequency-balanced asymmetric Layer-PP.

- **arXiv Preprint PDF**: [`paper/main.pdf`](paper/main.pdf) (12 pages, 354 auto-generated macros from `results/*.json`, 0 `??` placeholders)
- **arXiv Upload Tarball**: [`paper/zipomni_arxiv.tar.gz`](paper/zipomni_arxiv.tar.gz) (self-contained `.tex` + `.bbl` + `.bib` + vector PDF figures, compile-verified)
- **Architecture guide**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## Verified Strictly Equal-GPU Results (`2× NVIDIA RTX 4090`, SM89, 450 W TDP, `P2P=False`)

All metrics below are generated directly from verified JSON archives under `results/` (`scripts/generate_paper_numbers.py`). Every primary speedup compares **ZipOmni against BF16 on the exact same number of GPUs (`1G vs 1G` and `2G vs 2G`)**.

### 1. Strictly Equal-GPU Multi-Model Serving (`results/exp1/`, `results/models_2026/`, `results/wan/`, `results/wan22/`, `results/minimax_h3/`)

| Model (Year) | Workload / Placement | GPUs | Baseline BF16 | ZipOmni | Equal-GPU Spd | VRAM (GiB) | Energy (J) | Fidelity vs. BF16 |
|---|---|---:|---|---|---:|---:|---:|---|
| **Qwen2.5-Omni-3B** (2025) | Stage-PP Audio (TTFA) | 2G | TTFA 1.87 s | TTFA 1.91 s | 0.98× | 12.3 → **8.6 (-29.7%)** | 1,753 → **1,662** | Top-1 **97.22%**, KL 0.0027, MCD **4.29 dB** |
| **Qwen2.5-Omni-7B** (2025) | Stage-PP Audio (TTFA) | 2G | TTFA 1.97 s / TPOT 24.8 ms | **TTFA 1.63 s / TPOT 20.7 ms** | **1.21×** (1.20× TPOT) | 22.0 → **14.1 (-35.9%)** | 2,090 → **1,845 (-11.8%)** | Top-1 **99.31%**, KL 0.0019, MCD **3.73 dB** |
| | Layer-PP Prefill (`4×4096`) | 2G | 16.0 kTok/s | **22.9 kTok/s** | **1.43×** | 13.5 → **7.9 (-41.7%)** | 707 → **438 (-38.1%)** | — |
| **Qwen3-Omni-30B-A3B** (2025) | Layer-PP Resident | 2G | OOM (`65.7 GiB > 48`) | **Fits 2G!** | — | >65.7 → **36.6** | — | Top-1 **97.92%**, KL 0.0056 |
| | Layer-PP vs. 2G Offload (48 tok) | 2G | Thinker 51.62 s / TTFT 1.28 s | **Thinker 6.18 s / TTFT 0.27 s** | **8.36×** (4.82× TTFT) | 40.2 → **36.6** | 8,222 → **2,200 (-73.2%)**† | (0.0% SW Power Cap) |
| **MiniCPM-o 4.5** (2026) | Batched Prefill (`4×2048`) | 1G | 8.8 kTok/s (100% PwrCap) | **13.6 kTok/s (0% PwrCap)** | **1.55×** | 17.7 → **11.2 (-36.9%)** | 401 → **255 (-36.4%)** | Top-1 **99.31%**, KL 0.0020 |
| | Layer-PP Prefill (`4×4096`) | 2G | 13.9 kTok/s (56.9% PwrCap) | **16.7 kTok/s (0% PwrCap)** | **1.20×** (1.25× @ 2K) | 18.0 → **11.6 (-35.9%)** | 894 → **530 (-40.7%)** | — |
| **Qwen3.5-9B** (2026, Hybrid GDN) | Batched Prefill (`4×2048`) | 1G | 6.5 kTok/s (86.8% PwrCap) | **8.9 kTok/s (0% PwrCap)** | **1.37×** | 19.5 → **13.3 (-32.1%)** | 545 → **365 (-33.0%)** | Multimodal Top-1 **97.92%**, KL 0.0024 |
| | Layer-PP Prefill (`4×4096`) | 2G | 6.3 kTok/s (21.8% PwrCap) | **8.4 kTok/s (0% PwrCap)** | **1.32×** | 19.8 → **13.6 (-31.2%)** | 1,350 → **1,004 (-25.7%)** | — |
| **Wan2.2-TI2V-5B** (720p/49f) | 20-NFE Video DiT | 1G | 91.0 s (57.5 s DiT) | **75.9 s (42.7 s DiT)** | **1.20×** (1.35× DiT) | 20.4 → **16.2/G** | 38,624 → **30,757 (-20.4%)** | PSNR **24.95 dB**, SSIM **0.8841** |
| | 20-NFE CFG-PP Video DiT | 2G | 62.1 s (28.8 s DiT) | **54.7 s (21.5 s DiT)** | **1.14×** (1.34× DiT) | 20.4 → **16.2/G** | 38,278 → **30,094 (-21.4%)** | (2G BF16 CFG-PP pixel-identical to 1G) |
| **Wan2.1-T2V-1.3B** (480p/81f) | 20-NFE Video DiT | 1G | 106.1 s (90.4 s DiT) | **75.2 s (59.5 s DiT)** | **1.41×** (1.52× DiT) | 14.2 → **13.2/G** | 45,321 → **30,193 (-33.4%)** | PSNR **28.12 dB**, SSIM **0.9005** |
| | 20-NFE CFG-PP Video DiT | 2G | 60.8 s (45.1 s DiT) | **45.9 s (29.8 s DiT)** | **1.32×** (1.51× DiT) | 14.2 → **13.2/G** | 44,230 → **29,838 (-32.5%)** | (2G BF16 CFG-PP pixel-identical to 1G) |
| **MiniMax-H3** (37.8B, 768p) | 20-NFE Joint A/V DiT | 1G | 370.4 s | **217.2 s** | **1.71×** | 21.7 | — | PSNR **24.20 dB**, SSIM **0.8013** |
| | 20-NFE Ring-PP A/V DiT | 2G | 198.2 s (BF16 Ring L0) | **87.6 s (P6++)** | **2.26×** | 21.7/G | — | PSNR **25.46 dB**, SSIM **0.8127** |

†2-GPU ZipOmni Resident energy (`2,200 J`) includes full Talker+Code2Wav (`16.09 s` E2E), whereas the 2-GPU BF16 pinned-offload baseline (`8,222 J`, 28/48 layers resident + 20 streamed with zero D2H) runs Thinker only.

> **Lossless `ZipFloat` Verification**: `ZipFloat` decodes weights bit-identically (`0.000%` weight error), achieving `100.00%` bit-exact prefill logits (`KL = 0.0000`, `torch.equal == True`) on Qwen2.5-Omni-3B/7B, MiniCPM-o 4.5, and Qwen3.5-9B.

### 2. `ZipConnector`, 2-GPU Layer-PP & `ZipPower` Anti-Throttling (`results/exp2_pp_scaling.json`, `results/exp3_mixed_zippower.json`, `results/power/`)

- **`ZipConnector` (`P2P=False` PCIe Gen4, 64 MiB)**: Naive CPU bounce `1.6 GB/s` → PyTorch `.to()` `22.0 GB/s` → **`ZipConnector + ZipAct` `35.3 GB/s` effective (`1.60×`, `0.70%` Rel-L2)**.
- **Concurrent Mixed-Modality Serving (`Exp 3`, Qwen2.5-Omni-7B)**: `ZipOmni + ZipPower` eliminates firmware power-cap throttling (**`SW_Power_Cap: 64.3% -> 0.0%`**), holds full **`2730 MHz` boost (`+121.1 MHz`)**, cuts P99 decode ITL **`13.2×`** (`408.1 -> 30.9 ms`), and reduces energy per request **`35.8%`** (`164.5 -> 105.6 J/req`).
- **Frequency-Balanced Asymmetric PP (`Exp P3`)**: Automatically adapts to inter-GPU silicon binning skew (`+58.5 MHz`) and fixed stage overhead, cutting pipeline bubbles `22.5% -> 12.0%` and boosting equal 2-GPU throughput **`+13.0%`**.

---

## Repository Structure

```text
zipomni/
├── csrc/                 # Self-contained CUDA/PTX/C++ kernels (per-device SM80-SM120 JIT)
├── zipomni/
│   ├── config.py         # PrecisionPolicy, PPConfig, PowerConfig, OffloadConfig, ZipOmniConfig
│   ├── kernels/          # bridge, zip_codec (ZipFloat/ZipAct), zip_linear, zip_moe, zip_attn
│   ├── runtime/          # connector, stage_graph, pp_engine, offload, server
│   ├── power/            # telemetry (NVML), roofline, governor (ZipPower), workloads
│   └── adapters/         # qwen_omni, mp_stage_pp, dit_video (Wan2.1/Wan2.2), minicpm_omni
├── baselines/            # Stock HF-BF16, Disagg-BF16, and 6-rung ablation mode factory
├── benchmarks/           # Exp 1-5, bench_new_models_2026.py, Exp P1-P4, Wan2.1/Wan2.2
├── tests/                # Kernel/runtime parity (8/8), ZipPower (21/21), adapter tests
├── scripts/              # generate_paper_numbers.py, audit_repo.py, modelscope & inventory
├── figures/              # TikZ architecture (fig1.pdf) + make_figures.py (fig2..fig8.pdf)
├── results/              # Verified JSON/CSV provenance archives (zero fabrication)
├── docs/ARCHITECTURE.md  # Detailed component & systems architecture guide
├── paper/                # arXiv preprint LaTeX sources, main.pdf, and zipomni_arxiv.tar.gz
└── Makefile              # Reproducible test, benchmark, figure, paper, and audit targets
```

---

## Quickstart & Reproducibility

```bash
# 1. Verify all CUDA/Triton kernels, runtime PP/Connector/Offloader, and ZipPower tests
make test
make test-power

# 2. Re-run core equal-GPU experiments (wrapped with flock /tmp/zipomni_gpu.lock)
flock /tmp/zipomni_gpu.lock /data/koi/h3/venv/bin/python benchmarks/bench_new_models_2026.py --target all
make bench-power
make bench-wan

# 3. Regenerate LaTeX macros, vector figures, arXiv PDF, and run strict repo audit
make numbers
make figures
make paper
make audit
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
