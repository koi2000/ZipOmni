# ZipOmni: Unified Zip-Native, Power-Aware, Pipeline-Parallel Omni-Modal Serving

**ZipOmni** is a model-agnostic, zero-calibration serving framework for omni-modal foundation models (dense Thinker--Talker--DiT, 128-expert MoE Thinker--Talker--ConvNet, full-duplex streaming MLLMs, and Video/Audio--Video Diffusion Transformers). It breaks the simultaneous **memory-bandwidth**, **compute**, **`P2P=False` inter-GPU communication**, and **power-cap downclocking** walls of commodity multi-GPU serving via three general pillars:

1. **Unified Single-Copy Dual-Regime Zip Execution (`zipomni/kernels/`)**: Stores each weight matrix once in $1.016\text{ B/elem}$ (`1.97×` smaller than BF16) and dispatches dynamically on token count $M$ — fused W8A16 decode GEMV (or 100% bit-exact lossless `ZipFloat`) when bandwidth-bound ($M \le M^*$), and zero-spill SM89 INT8 Tensor-Core GEMM with a zero-duplicate Compact Top-$K$ BF16 outlier epilogue when compute-bound ($M > M^*$). Extends seamlessly to MoE experts (`ZipMoE`), direct-NHD Continuous-FP32 INT8 attention (`ZipAttention V3+++`), and PCIe layer offloading (`ZipLayerOffloader`).
2. **`StageDAG` Pipelining & `ZipConnector` (`zipomni/runtime/`)**: Decomposes any omni model into typed stages (`ENCODER`, `THINKER_PREFILL`, `THINKER_DECODE`, `TALKER`, `DIT_GEN`, `VOCODER`) with GIL-free multi-process Stage-PP (`mp_stage_pp.py`), online-reconfigurable asymmetric Layer-PP (`ZipPPEngine`), and pipelined pinned-host DMA / `ZipPipe-SHM` + `ZipAct` (`1.97×`) / bit-exact `ZipFloat` wire compression over `P2P=False` PCIe links.
3. **`ZipPower` Unprivileged Anti-Throttling (`zipomni/power/`)**: Uses only unprivileged 10–20 Hz `pynvml` telemetry (zero root privileges or clock locks) to combine a power-aware unified roofline model ($\tau_{\text{PMU}} = 69\text{ ms}$, $R^2 = 0.953$, held-out $\text{MAPE} = 0.69\%$), sub-PMU-window (`4–8 ms`) `HIGH_PWR <-> LOW_PWR` interleaving, and frequency-balanced asymmetric Layer-PP.

- **Camera-ready paper**: [`paper/main.pdf`](paper/main.pdf) (10-page ACM `sigconf`, 100% auto-generated macros from `results/*.json`, 0 `??` placeholders)
- **Architecture guide**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## Verified Key Results (`2× NVIDIA RTX 4090`, SM89, 450 W TDP, `P2P=False`)

All metrics below are generated directly from verified JSON archives under `results/` (`scripts/generate_paper_numbers.py`).

### 1. Multi-Model End-to-End Omni Serving (`results/exp1/`, `results/wan/`, `results/minimax_h3/`)

| Model | System / Mode | Placement | TTFA (s) | E2E (s) | Speedup | Peak VRAM (GiB) | Energy (J) | Fidelity vs. BF16 |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Qwen2.5-Omni-3B** | HF-BF16 (Seq) | 1-GPU | 9.61 | 8.03 | 1.00× | 12.3 | 1,215 | Exact ref |
| | Disagg-BF16 | Stage-PP (2G) | 1.87 | 7.70 | 5.15× (TTFA) | 12.3 | 1,753 | Exact ref |
| | **ZipOmni (Full)** | Stage-PP (2G) | **1.91** | **8.14** | **5.03× (TTFA)** | **8.6 (6.6/G)** | **1,662** | Top-1 **97.22%**, KL 0.0027, MCD **4.29 dB** |
| **Qwen2.5-Omni-7B** | HF-BF16 (Seq) | 1-GPU | 9.30 | 7.74 | 1.00× | 22.0 | 1,521 | Exact ref |
| | Disagg-BF16 | Stage-PP (2G) | 1.97 | 7.84 | 4.72× (TTFA) | 22.0 | 2,090 | Exact ref |
| | **ZipOmni (Full)** | Stage-PP (2G) | **1.63** | **7.76** | **5.70× (TTFA)** | **14.1 (11.1/G)** | **1,845 (-11.8%)** | Top-1 **99.31%**, KL 0.0019, MCD **3.73 dB** |
| **Qwen3-Omni-30B-A3B** | Disagg-BF16 | 2-GPU PP | OOM | OOM | OOM | >48.0 (65.7G wts) | — | — |
| | **ZipOmni (Full)** | Layer-PP (2G) | **18.51** | **16.09** | **Fits 2G!** | **36.6 (18.8/G)** | **2,200** | Top-1 **97.92%**, KL 0.0056 |
| **Wan2.1-T2V-1.3B** | Diffusers BF16 | 1-GPU | — | 106.1 | 1.00× | 14.2 | 45,321 | Exact ref (81f / 20-NFE) |
| | ZipOmni (1-GPU) | 1-GPU | — | 75.2 | 1.41× (1.52× DiT) | 13.2 | 30,193 (-33.4%) | PSNR **28.12 dB**, SSIM **0.9005** |
| | **ZipOmni (CFG-2G)** | CFG-PP (2G) | — | **45.9** | **2.31× (3.03× DiT)** | **13.2/G** | **29,838 (-34.2%)** | PSNR **28.12 dB**, SSIM **0.9005** |
| **MiniMax-H3 (37.8B)** | SGLang BF16 | 1-GPU (offload) | — | 370.4 | 1.00× | 21.7 | — | Exact ref (768p / 20-NFE) |
| | **ZipOmni (INT8+SHM)** | 2-GPU Ring | — | **87.6** | **4.23×** | **21.7/G** | — | PSNR **25.46 dB**, SSIM **0.8127** |

> **Lossless `ZipFloat` Verification**: On both Qwen2.5-Omni-3B and Qwen2.5-Omni-7B across multimodal prompts, `zipfloat_only` achieves **100.00% Top-1 agreement, KL = 0.0000, `torch.equal == True` (bit-exact logits)**.

### 2. `ZipConnector`, 2-GPU Layer-PP & `ZipPower` Anti-Throttling (`results/exp2_pp_scaling.json`, `results/exp3_mixed_zippower.json`, `results/power/`)

- **`ZipConnector` (`P2P=False` PCIe Gen4, 64 MiB)**: Naive CPU bounce `1.6 GB/s` → PyTorch `.to()` `22.0 GB/s` → **`ZipConnector + ZipAct` `35.3 GB/s` effective (`1.60×`, `0.70%` Rel-L2)**.
- **Qwen2.5-Omni-7B Thinker 2-GPU Layer-PP (`B=4, S=4096`)**: 1-GPU BF16 `9.7 kTok/s` → 2-GPU Uniform PP BF16 `16.0 kTok/s` → **`ZipOmni` Layer-PP `22.9 kTok/s` (`2.36×` vs 1G BF16, `1.43×` vs 2G PP BF16)**; sustains `21.7 kTok/s` at `B=8, S=8192` (`<6.0 GiB/GPU`) where 1-GPU BF16 OOMs.
- **Concurrent Mixed-Modality Serving (`Exp 3`, Qwen2.5-Omni-7B)**: `ZipOmni + ZipPower` eliminates firmware power-cap throttling (**`SW_Power_Cap: 64.3% -> 0.0%`**), holds full **`2730 MHz` boost (`+121.1 MHz`)**, cuts P99 decode ITL **`13.2×`** (`408.1 -> 30.9 ms`), and reduces energy per request **`35.8%`** (`164.5 -> 105.6 J/req`).
- **Frequency-Balanced Asymmetric PP (`Exp P3`)**: Automatically adapts to inter-GPU silicon binning skew (`+58.5 MHz`) and fixed stage overhead, cutting pipeline bubbles `22.5% -> 12.0%` and boosting throughput **`+13.0%`**.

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
│   └── adapters/         # qwen_omni, mp_stage_pp, dit_video, minicpm_omni
├── baselines/            # Stock HF-BF16, Disagg-BF16, and 6-rung ablation mode factory
├── benchmarks/           # Exp 1-5, Exp P1-P4 power characterization, Wan2.1, fixtures
├── tests/                # Kernel/runtime parity (8/8), ZipPower (21/21), adapter tests
├── scripts/              # generate_paper_numbers.py, audit_repo.py, modelscope & inventory
├── figures/              # TikZ architecture (fig1.pdf) + make_figures.py (fig2..fig8.pdf)
├── results/              # Verified JSON/CSV provenance archives (zero fabrication)
├── docs/ARCHITECTURE.md  # Detailed component & systems architecture guide
├── paper/                # Camera-ready ACM sigconf LaTeX sources + compiled main.pdf
└── Makefile              # Reproducible test, benchmark, figure, paper, and audit targets
```

---

## Quickstart & Reproducibility

```bash
# 1. Verify all CUDA/Triton kernels, runtime PP/Connector/Offloader, and ZipPower tests
make test
make test-power

# 2. Re-run core experiments (each wrapped with flock /tmp/zipomni_gpu.lock)
make bench-power
make bench-wan

# 3. Regenerate LaTeX macros, vector figures, camera-ready PDF, and run strict audit
make numbers
make figures
make paper
make audit
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
