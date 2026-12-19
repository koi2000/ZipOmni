# Hardware & Software Configuration, VRAM Budgets, and Reproduction Guide

This document records the exact reference machine configuration used for all **ZipOmni** benchmarks, minimum hardware requirements per model, environment setup, and exact reproduction commands.

---

## 1. Reference Benchmark Testbed

Every metric reported in [`README.md`](../README.md), [`docs/BENCHMARKS.md`](BENCHMARKS.md), and `results/` was measured serially (exclusive GPU access via `flock /tmp/zipomni_gpu.lock`) on the following workstation:

| Subsystem | Exact Specification |
|---|---|
| **GPUs** | `2× NVIDIA GeForce RTX 4090` (Ada Lovelace `SM89`, 128 SMs / GPU, `24,564 MiB` GDDR6X / GPU @ `1,008 GB/s`, `450.0 W` stock TDP, unprivileged — no clock locks or TDP edits) |
| **Inter-GPU Interconnect** | PCIe Gen4 x16 per GPU, **`P2P = False`** (`NCCL_P2P_DISABLE=1`, ~22 GB/s practical pinned DMA, ~18 GB/s full-duplex POSIX SHM ring) |
| **CPU** | `AMD Ryzen Threadripper PRO 5995WX` (64 cores / 128 threads, 8 CCDs, `256 MiB` L3 cache, AVX2) |
| **Host RAM** | `503 GiB` DDR4 ECC (supports CPU-staged layer-by-layer compression of 30B–65B checkpoints) |
| **OS & Kernel** | Linux x86_64 (Ubuntu) |
| **NVIDIA Driver & CUDA** | Driver `580.159.04`, CUDA Runtime `13.0`, CUDA Toolkit / `nvcc` `13.2` (enables CUDA 13.2 Elastic Green Contexts & VMM) |
| **Python & Core Stack** | Python `3.12.13`, PyTorch `2.14.1+cu130`, Triton `3.x`, Transformers `5.19.0`, Diffusers `0.37.0`, SGLang `0.5.23`, `torchaudio`, `scipy`, `scikit-image`, `lpips`, `pynvml` |
| **Storage Note** | All model weights, JIT extension caches (`TORCH_EXTENSIONS_DIR`, `ZIPH3_BUILD_DIR`), and `TORCH_HOME` are placed on a high-capacity NVMe volume (`/data2/` or `/data/`), keeping the root filesystem clean. |

### RTX 4090 (SM89) Reference Hardware Ceilings Used in Profiling

| Resource Plane | Consumer RTX 4090 Ceiling | Notes |
|---|---:|---|
| BF16 Tensor Core (FP32 accumulate) | `165.2 TFLOPS` | Consumer Ada runs FP32-acc at half rate vs FP16-acc |
| FP16 Tensor Core (FP16 accumulate) | `330.3 TFLOPS` | `mma.sync.m16n8k16.f16.f16.f16.f16` (`ZipScale-FP16`, `Raw-C16F`) |
| FP8 E4M3 Tensor Core (FP16 accumulate) | `660.6 TFLOPS` | `mma.sync.m16n8k32.f16.e4m3.e4m3.f16` (`ZipScale-FP8`, `V4-FP8++`) |
| INT8 Tensor Core (INT32 accumulate) | `660.6 TOPS` | `mma.sync.m16n8k32.s32.s8.s8.s32` (`ZipTC`, `P6+++`, `V3+++`) |
| INT4 Tensor Core (dense / 2:4 sparse) | `1,321 / 2,474 TOPS` | `2S-FWHT INT4`, `V5-Full INT4`, `ZipMP` |
| GDDR6X HBM Bandwidth | `1,008 GB/s` | 384-bit bus @ 21 Gbps (`ZipLinear` cuts weight reads `1.97×`) |
| PCIe Gen4 x16 (`P2P=False`) | `~25 GB/s` | Practical pinned DMA ~22 GB/s; `ZipAct` raises effective wire BW to `35.3 GB/s` |

---

## 2. Minimum Hardware Requirements & Peak VRAM Per Model

| Model | Parameters | BF16 Peak VRAM | **ZipOmni Peak VRAM** | Minimum GPU Config | Host RAM Needed |
|---|---|---:|---:|---|---:|
| **Qwen2.5-Omni-3B** | ~5.5B total | `12.3 GiB` (1G) | **`~7.8–8.6 GiB`** (1G/2G) | `1× 12–16 GiB` (or `2× 12 GiB` Stage-PP) | `32 GiB` |
| **Qwen2.5-Omni-7B** | ~10.7B total | `21.7 GiB` (1G) | **`14.6 GiB`** (1G) / **`11.1+3.4 GiB`** (2G) | `1× 16–24 GiB` (or `2× 16 GiB` Stage-PP) | `48 GiB` |
| **Qwen3-Omni-30B-A3B** | 30B-A3B (128E MoE) | **OOM on `2× 24 GiB`** (`65.7 GiB`) | **`17.6 + 18.9 GiB`** (`36.5 GiB` sum) | **`2× 24 GiB`** (CPU-staged layer-by-layer pack) | `128 GiB` |
| **MiniCPM-o 2.6** | ~8B Omni | `~16.6 GiB` (1G) | **`~10.8 GiB`** (1G) | `1× 16–24 GiB` | `32 GiB` |
| **MiniCPM-o 4.5** | ~9B Omni | `18.2 GiB` (1G) | **`11.2–11.9 GiB`** (1G) | `1× 16–24 GiB` | `32 GiB` |
| **Qwen3.5-9B** | 9B Hybrid GDN VLM | `18.2–19.5 GiB` (1G) | **`11.9–13.3 GiB`** (1G) | `1× 16–24 GiB` | `32 GiB` |
| **Wan2.1-T2V-1.3B** | 1.3B DiT + UMT5 + VAE | `13.8 GiB` (1G) | **`13.2–18.5 GiB`** (1G) / **`15.0+6.6 GiB`** (2G) | `1× 16–24 GiB` (or `2× 24 GiB`) | `48 GiB` |
| **Wan2.2-TI2V-5B** | 5B DiT + UMT5 + VAE | `20.4 GiB` (1G) | **`13.8 GiB`** (1G) / **`13.8+9.7 GiB`** (2G) | `1× 24 GiB` (or `2× 24 GiB`) | `64 GiB` |
| **MiniMax-H3 FL2VA** | 37.8B DiT + 32B TE + VAE | `~21–24 GiB` (offload) | **`23.7 GiB/GPU`** (`res=12..18` layers) | `1×` or `2× 24 GiB` (SM89) | `192 GiB` |

> **GPU Architecture Support**: All core `ZipLinear` / `ZipMoE` / `ZipAttention` / `ZipScale-FP8` / `ZipFloat` kernels support `SM89` (Ada Lovelace: RTX 4090 / L40S) and compile per-device via JIT (`SM80–SM120`). `ZipScale-FP8` FP16-acc (`mma.f16.e4m3`) and `MiniMax-H3` `ZipMP v4` kernels specifically target `SM89+` (Ada/Hopper/Blackwell).

---

## 3. Environment Setup

```bash
# 1. Clone & install ZipOmni (100% standalone, zero external repo dependencies)
git clone https://github.com/koi2000/ZipOmni.git
cd ZipOmni
pip install -e ".[models,serve,power,eval,test]"

# 2. Launch the OpenAI / Multimodal / WebSocket production server
zipomni-serve --model /path/to/Qwen2.5-Omni-7B --profile ultrafid --port 8080

# 3. Optional: install ComfyUI custom nodes
ln -s "$PWD/integrations/comfyui_zipomni" /path/to/ComfyUI/custom_nodes/comfyui_zipomni

# 4. Redirect JIT build & torch caches to a large data disk (recommended)
export ZIPOMNI_BUILD_DIR="$PWD/build/ext_cache"
export TORCH_EXTENSIONS_DIR="$PWD/build/ext_cache"
export ZIPH3_BUILD_DIR="$PWD/build/ext_cache"
export TORCH_HOME="/path/to/large_disk/.torch_cache"

# 5. On P2P=False dual-GPU PCIe systems, avoid NCCL P2P hangs
export NCCL_P2P_DISABLE=1
```

### Model Downloading (Direct ModelScope Helper)

For regions requiring proxy-free direct downloads with byte-count integrity checks, use [`scripts/download_modelscope.py`](../scripts/download_modelscope.py) (which clears all `*_proxy` environment variables automatically).

---

## 4. Verification & Benchmark Reproduction Commands

Always run GPU benchmarks serially (one process at a time) so NVML power/clock and latency measurements are interference-free:

```bash
# 1. Unit tests: Unified TC dispatcher, kernels, runtime, SASS STACK:0 LOCAL:0, and ZipPower
pytest -v tests/test_tc_dispatcher.py
make test
make test-power

# 2. Full 6-model Omni & Multimodal benchmark suite
#    (UnifiedVMMPool + GreenCtx, Qwen2.5-Omni-3B/7B 1G+2G, Qwen3-Omni-30B-A3B 2G,
#     MiniCPM-o 2.6, MiniCPM-o 4.5, Qwen3.5-9B)
flock /tmp/zipomni_gpu.lock python benchmarks/bench_omni_suite.py

# 3. Full Video DiT benchmark suite (Wan2.1-1.3B & Wan2.2-5B, 1G & 2G, 20-NFE & 4-step)
flock /tmp/zipomni_gpu.lock python benchmarks/bench_dit_profile.py
flock /tmp/zipomni_gpu.lock python benchmarks/bench_dit_full.py

# 4. Unified Omni -> DiT multi-stage pipeline with live UnifiedVMMPool (2 MiB slab remap)
flock /tmp/zipomni_gpu.lock python benchmarks/bench_unified_omni_to_dit.py

# 5. Multi-Tenant Mixed-SLA Serving (2G Disaggregated & 1G Co-Located 9B Chat + Wan2.1 DiT via VMM)
flock /tmp/zipomni_gpu.lock python benchmarks/bench_mixed_sla_serving.py

# 6. Real-Time Full-Duplex Omni (<400 ms TTFA, <10 ms Barge-In, Qwen2.5-Omni-7B & 3B)
flock /tmp/zipomni_gpu.lock python benchmarks/bench_full_duplex.py

# 7. Real-Time Streaming Interactive Video / World Model (Wan2.1 4-step 480p & 384p, 2G pipelined)
flock /tmp/zipomni_gpu.lock python benchmarks/bench_streaming_world.py

# 8. MiniMax-H3 FL2VA (768p / 107f / 4.46s stereo A/V DiT)
#    See zipomni/backends/minimax_h3/REPORT_MINIMAX_H3.md for full Route A & Route B CLI flags
```
