# ZipOmni

**面向全模态理解与视频/音视频生成模型的统一多精度 Tensor Core + Zip 原生推理加速框架**

[English](README.md) | [中文文档](README_ZH.md) | [完整评测与精度报告](docs/BENCHMARKS.md) | [系统架构详解](docs/ARCHITECTURE.md) | [硬件环境与复现指南](docs/HARDWARE_AND_SETUP.md) | [MiniMax-H3 专项报告](zipomni/backends/minimax_h3/REPORT_MINIMAX_H3.md)

**ZipOmni** 是一个**零离线校准、模型无关**的统一多精度推理与服务框架，全面覆盖本机 **9 个主流全模态与生成模型**：端到端语音/视觉全模态模型（`Qwen2.5-Omni-3B`、`Qwen2.5-Omni-7B`）、128 专家 MoE 全模态模型（`Qwen3-Omni-30B-A3B`）、全双工全模态模型（`MiniCPM-o 2.6`、`MiniCPM-o 4.5`）、混合线性/全注意力多模态模型（`Qwen3.5-9B`），以及 480p–768p 视频与音视频联合扩散模型（`Wan2.1-T2V-1.3B`、`Wan2.2-TI2V-5B`、`MiniMax-H3 FL2VA`，同时覆盖常规 20-NFE 与 4–8 步蒸馏路线）。

框架面向消费级单卡/双卡工作站（无 NVLink、`P2P=False` PCIe Gen4），系统性打通五大性能与显存瓶颈：
1. **统一多精度 SM89 Tensor Core 与 Zip 算子层（`zipomni/kernels/`、`zipomni/backends/minimax_h3/`）**：直接从原生 BF16 权重**在线零校准压缩**，统一整合无损 `OS-ZipFloat`（`11.47 b/w`，`100.0%` Top-1）、`ZipScale-FP16`（0-bit 尾数损，`323.6 TF`）、`ZipScale-FP8`（无溢出 128×128 E4M3 FP16 累加，`391.6 TF`）、单份权重双态 `ZipLinear`（`1.016 B/elem` W8A16 解码 GEMV + INT8 TC Compact Top-K 预填充）、`P6+++ Per-Row INT8`（`480 TOPS`）、`ZipMP-4Pipe`、`2S-FWHT INT4`（`800–918 TOPS`）、零同步批量活跃专家 `ZipMoEExperts`、`V3+++` INT8 / `V5-Full` INT4 / SLA 块稀疏 Ring Attention，以及 `MiniMax-H3` 寄存器内 FP32 动态 LoRA 融合与 `Raw-C16F` Video-VAE；通过统一档位 `--profile {lossless, ultrafid, balanced, turbo}` 按层/模态敏感度自动路由（自动保护 `L0`、`lm_head`、`router`、`AdaLN`、`Vocoder` 与视觉/音频编码器）。
2. **`ZipDecodeGraph` 静态 KV CUDA Graph 解码引擎（`zipomni/runtime/decode_graph.py`）**：彻底消除 HuggingFace 急切模式每 token `18–30 ms` 的 Python 调度壁垒，将 `ZipLinear` `1.94×` 的冷 L2 显存带宽优势完整转化为端到端解码速度——在稠密、M-RoPE 及混合 Gated-DeltaNet 架构上，相比 BF16 CUDA Graph 提速 **`1.41–1.60×`**，相比 HF BF16 急切模式提速 **`2.23–2.79×`**。
3. **统一全模态运行时（`zipomni/runtime/`、`zipomni/adapters/`）**：包含无 GIL 双进程 `MultiProcessStagePP`（`TTFA` 降至 **`1.60 s`**）、逐前向校验的 `LayerSplit`、CUDA 驱动级 `UnifiedVMMPool`（`StageVMMManager`，2 MiB 物理块、`3.0×` 虚拟地址超分、零 VA 指针抖动）、CUDA 13.2 `ElasticGreenContext`（`96:32` SM 动态切分、`3.3 µs` 切换、GreenScale 准入律）、`ZipConnector`（`P2P=False` 有效带宽 **`35.3 GB/s`**）、`ZipPipe-SHM` 及 `Halo-4` 双卡并行 VAE。
4. **免 Root `ZipPower` 抗功耗降频与六平面资源 Profiling（`zipomni/power/`、`zipomni/profiling/`）**：仅依赖普通用户权限 40 Hz `pynvml` 遥测，结合六平面硬件屋顶线诊断、亚 PMU 窗口交错调度（`SW_Power_Cap: 64.3% → 0.0%`，解码 P99 ITL 降低 **`13.2×`**）与频率均衡非对称流水线切分（吞吐 **`+13.0%`**）。

---

## 实验机器与软硬件配置

以下全部数据均在同一台工作站上**串行独占 GPU（`flock /tmp/zipomni_gpu.lock`）**实测获得，未锁频、未修改功耗墙，完整硬件门槛与每模型最小显存需求见 [`docs/HARDWARE_AND_SETUP.md`](docs/HARDWARE_AND_SETUP.md)：

| 子系统 | 实测机器配置 |
|---|---|
| **GPU** | `2× NVIDIA GeForce RTX 4090`（Ada Lovelace `SM89`，每卡 128 SM，`24,564 MiB` GDDR6X @ `1,008 GB/s`，默认 `450 W` TDP） |
| **卡间互联** | 每卡 PCIe Gen4 x16，**`P2P = False`**（`NCCL_P2P_DISABLE=1`，无 NVLink） |
| **CPU 与内存** | `AMD Ryzen Threadripper PRO 5995WX`（`64 核 / 128 线程`，`256 MiB` L3 缓存）· `503 GiB` DDR4 ECC 内存 |
| **驱动与 CUDA** | NVIDIA Driver `580.159.04` · CUDA Runtime `13.0` · CUDA Toolkit `13.2` |
| **软件栈** | Python `3.12.13` · PyTorch `2.14.1+cu130` · Transformers `5.19.0` · Diffusers `0.37.0` · SGLang `0.5.23` · Triton `3.x` |
| **零溢出硬审计** | 所有自研 CUDA `.so` 均通过 `cuobjdump -res-usage` **`STACK:0 LOCAL:0`**（MiniMax-H3 `53/53 + 5/5` 核，ZipOmni 核心核 `100%` 通过） |

---

## 全模型实测成绩总览（精度 · 性能 · 显存 · 功耗）

所有加速比均严格采用**同卡数公平对照（`1G vs 1G`、`2G vs 2G`）**与真实质量评估（文本：Teacher-Forced 续写 Top-1 与 Top-64 KL；音频：Kubichek 1993 Parseval 精确 13 维 MFCC DTW-MCD 与 Log-Mel 余弦；视频：全局/逐帧 PSNR、SSIM 与 AlexNet LPIPS）。完整消融与不适用边界披露见 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。

### 1. 全模态与多模态理解/对话模型（6 个模型 — `results/unified/omni_full/omni_full_results.json`）

| 模型 | 场景与卡数 | 同卡原生 BF16 基线 | **ZipOmni（`balanced` / `ultrafid`）** | 加速比 | 峰值显存 (GiB) | 功耗 / 降频 / 能耗 | 相对 BF16 实测精度 |
|---|---|---|---|---:|---:|---|---|
| **Qwen2.5-Omni-3B** | 1G Thinker 解码 (`ZipDecodeGraph`) | `24.73 ms` Eager / `12.44 ms` Graph (`80.4 tok/s`) | **`10.04 ms` (`99.6 tok/s`，P99 `10.28 ms`)** | **`2.46×`** vs Eager (`1.24×` vs Graph) | `12.00 → 9.17` (**`-23.6%`**) | `124 W` / `0%` / `915 J` (`-11.9%`) | Top-1 **`95.83%`** (Exp4 `97.2%`)，KL **`0.0026`**，MCD **`5.42 dB`** (`MelCos 0.989`) |
| | 2G 无 GIL `MultiProcessStagePP` | `E2E 7.44 s`，`TTFA 2.07 s`，`TPOT 32.9 ms` | **`E2E 7.17 s`，`TTFA 1.88 s`，`TPOT 23.7 ms`** | **`1.39×` TPOT** (`1.10×` TTFA) | `9.40 → 6.89/卡` (**`-26.7%`**) | `205 W` / `1,479 J` (`-5.4%`) | `ZipAct` 线缆压缩，语音连贯无失真 |
| **Qwen2.5-Omni-7B** | 1G Thinker 解码 (`ZipDecodeGraph`) | `19.60 ms` Eager / `19.83 ms` Graph (`vLLM BF16: 15.81 ms`) | **`14.05 ms` (`71.2 tok/s`，P99 `14.17 ms`)** | **`1.40×`** vs BF16 (**`1.13×`** vs vLLM) | `21.77 → 14.66` (**`-32.7%`**) | `154 W` / `0%` / `1,155 J` (`-15.6%`) | Top-1 **`97.92%`** (Exp4 `99.3%`)，KL **`0.0012`**，MCD **`3.06 dB`** (`MelCos 0.992`) |
| | 2G 无 GIL `MultiProcessStagePP` | `E2E 7.35 s`，`TTFA 2.07 s`，`TPOT 29.2 ms` | **`E2E 6.83 s`，`TTFA 1.60 s`，`TPOT 19.3 ms`** | **`1.52×` TPOT** (**`1.29×` TTFA**) | `17.27 → 11.32/卡` (**`-34.5%`**) | `253 W` / `1,732 J` (`-8.1%`) | `ultrafid` 保护 BF16 Talker + `ZipLinear` Thinker (`KL 0.0012`) |
| **Qwen3-Omni-30B-A3B** (128E MoE) | 2G Layer-Split 常驻（文+图+音→语音） | **2G BF16 直接 OOM**（`65.7 GiB > 47`）· 2G 卸载 `TPOT 1,065 ms` | **完整装入双卡！** 文/图 **`TPOT 53.7–54.3 ms`** (`18.5 tok/s`，三模态均 `65.0 ms`) | **`16.4–19.7×`** vs 2G 卸载 (**`1.93–2.3×`** vs 旧循环 MoE) | `>65.7 → 18.88/卡` (`36.44` 总计) | `137 W` / **`0%` 降频** / `1,983 J` | **100% 流畅输出**文/图/音+7.9s语音；Exp4 Top-1 **`97.92%`**，KL **`0.0056`** |
| **MiniCPM-o 2.6** (Qwen2.5-7B) | 1G Prefill (`4×1024`) + `ZipDecodeGraph` | PF `9,871 tok/s` (`63.2%` 降频) · Dec `17.27 ms` (`17.41 ms` Graph) | **PF `15,572 tok/s`** · **Dec `11.02 ms` (`90.7 tok/s`)** | **`1.58×` PF** · **`1.58×` Dec** | `17.09 → 11.28` (**`-34.0%`**) | `315 W` / **`0%` 降频** / `618 J` (**`-34.9%`**) | `lossless`: **`100.0%` Top-1，KL `0.0000`** (`13.78G`) · `balanced`: Top-1 **`96.53%`**，KL **`0.0035`** |
| **MiniCPM-o 4.5** (Qwen3-8B) | 1G Prefill (`4×1024`) + `ZipDecodeGraph` | PF `8,488 tok/s` (`45.1%` 降频) · Dec `29.13 ms` (`20.10 ms` Graph) | **PF `13,078 tok/s`** · **Dec `13.07 ms` (`76.5 tok/s`)** | **`1.54×` PF** · **`2.23×` Dec** (`1.54×` vs Graph) | `18.34 → 11.97` (**`-34.7%`**) | `262 W` / **`0%` 降频** / `737 J` (**`-33.4%`**) | `lossless`: **`100.0%` Top-1，KL `0.0000`** (`14.65G`) · `balanced`: Top-1 **`98.61%`**，KL **`0.0055`** |
| **Qwen3.5-9B** (24L GDN + 8L 全注意力) | 1G Prefill (`4×1024`) + `ZipDecodeGraph` | PF `6,095 tok/s` (`44.7%` 降频) · Dec `38.26 ms` (`20.77 ms` Graph) | **PF `8,142 tok/s`** · **Dec `13.69 ms` (`73.1 tok/s`)** | **`1.34×` PF** · **`2.79×` Dec** (`1.52×` vs Graph) | `19.75 → 13.42` (**`-32.1%`**) | `255 W` / **`0%` 降频** / `1,017 J` (**`-28.4%`**) | `lossless`: **`100.0%` Top-1，KL `0.0000`** (`16.02G`) · `balanced`: Top-1 **`98.61%`**，KL **`0.0016`** |

### 2. 视频与音视频联合 DiT 生成模型（3 个模型 — 常规 20-NFE 与 4/8 步蒸馏双路线）

| 模型（分辨率 / 帧数） | 路线与卡数 | 原生 BF16 / 开源基线 | **ZipOmni 方案** | 稳态耗时 | 加速比 | 峰值显存 (GiB) | 相对同源 BF16 实测画质 (`PSNR / SSIM / LPIPS 或 MAD`) |
|---|---|---|---|---:|---:|---:|---|
| **Wan2.1-T2V-1.3B** (`480×832`, 81帧) | 20-NFE · 1G | BF16 `106.67 s`（`Sage1`: `85.29 s`，`Cache-DiT`: `58.32 s`） | `balanced` (0-Skip) / **`balanced + Goldilocks`** | `66.85 s` / **`37.90 s`** | **`1.60×`** / **`2.81×`** | `18.54` | `21.94 dB / 0.810 / 0.127` · 缓存: `21.22 dB / 0.766`（`lossless`: `28.77 dB / 0.920`） |
| | 20-NFE · 2G | 2G BF16 CFG-PP `57.04 s` | `balanced` (0-Skip) / **`balanced + Goldilocks`** | `33.85 s` / **`19.34 s`** | **`1.69×`** / **`2.95×`**（`5.52×` vs 1G） | `15.0 / 6.6` | `21.94 dB / 0.810 / 0.127` · 缓存: `21.22 dB / 0.766` |
| | 4 步 CausVid · 1G/2G | 1G BF16 4步 `24.93 s` | **`2G fp16+V3`（高保真）** / **`2G balanced`**（0-Skip） | `11.17 s` / **`10.51 s`** | **`2.23×`** / **`2.37×`**（`10.1×` vs 20步） | `7.1 / 13.6` | `fp16+V3`: **`24.49 dB / 0.922 / 0.044`** · `bal`: `19.13 dB / 0.765` |
| **Wan2.2-TI2V-5B** (`704×1280`, 121帧) | 20-NFE · 1G | BF16 `90.60 s`（`Sage1`: `86.27 s`） | `balanced` (0-Skip) / **`balanced + Goldilocks`** | `71.42 s` / **`51.06 s`** | **`1.27×`** / **`1.77×`** | `20.4 → 13.78` (**`-32.6%`**) | `24.23 dB / 0.905 / 0.114` · 缓存: `22.55 dB / 0.871`（`lossless`: `27.06 dB / 0.925`） |
| | 20-NFE · 2G | 2G BF16 CFG-PP `51.55 s` | `balanced` (0-Skip) / **`balanced + Goldilocks`** | `39.85 s` / **`29.55 s`** | **`1.29×`** / **`1.74×`**（`3.07×` vs 1G） | `13.8 / 9.7` | `24.23 dB / 0.905 / 0.114` · 缓存: `22.55 dB / 0.871` |
| | 4 步 Turbo · 1G/2G | 1G BF16 4步 `38.63 s` | **`2G fp16+V3`** / **`2G bal (非分块 Halo-4 VAE)`** | `23.95 s` / **`20.69 s`** | **`1.61×`** / **`1.87×`**（`4.38×` vs 20步） | `18.8 / 13.4` | `fp16+V3`: **`34.13 dB / 0.977 / 0.022`** · `bal`: **`27.75 dB / 0.912 / 0.079`** |
| **MiniMax-H3 FL2VA** (`1344×768`, 107帧, 4.46s 立体声) | 20-NFE · 2G | 1G BF16 `370.4 s` · 2G BF16 SHM `198.2 s`（`Sage1`: `296 s`） | **Dense Hybrid (0-Skip)** / **Goldilocks SCM-8** | `86.67 s` / **`56.02 s`** | **`2.29×`** / **`3.54×`** vs 2G（`6.61×` vs 1G） | `23.8 / 23.8` | Dense: `22.51 dB / 0.727 / MAD 0.0023` · SCM-8: `22.34 dB / 0.722 / MAD 0.0096` |
| | 4 步 `v1.3` · 2G | 2G BF16 4步 `v1.3` `49.41 s` | **`ZipMP v4` Balanced（`TE-INT8` + 融合 LoRA + `Raw-C16F`）** | **`22.99 s`** | **`2.15×`**（`16.1×` vs 1G 20步） | `23.9 / 23.9` | **`19.84 dB / 0.703 / MAD 0.0107`**（0-Skip） |
| | 4 步 `Turbo-SLA` · 1G/2G | 2G BF16+SLA85% `33.30 s`（1G BF16 `131 s`） | **`1G Full`** / **`2G Full TE-INT8`** / **`2G TE-INT4`** | `30.44 s` / **`18.80 s`** / **`18.05 s`** | **`1.77–1.84×`** vs 2G SLA（**`19.7–20.5×`** vs 1G 20步） | `23.7 / 23.7` | `TE-INT8`: **`20.52 dB / 0.682 / MAD 0.0405`**（已通过人工五帧及 4× 残差热图核验） |

### 3. `< 400 ms` 实时全双工语音/视频对话与实时流式交互世界模型

- **`< 400 ms` 实时全双工 Omni（`zipomni/runtime/full_duplex.py`，`results/unified/full_duplex_results.json`）**：
  首次将静态 KV CUDA Graph 打通至 **Thinker + Talker + Token2Wav 全三段**——`ThinkerGraphStreamer`（`ZipLinear` + `SDPA`）+ `TalkerDecodeGraph`（精确 BF16 `17.91 → 5.22 ms/步`）+ 不变量外提且零同步的桶化 `Token2WavGraph`（`L=12` **`695.3 → 58.2 ms`（`12.0×`）**，`MCD 0.27 dB / MelCos 0.99985`），并接入 `WS /v1/realtime` 实时音频流与共享事件打断：
  - **`Qwen2.5-Omni-7B`（`2G ultrafid` 推荐）**：文本 **`TTFA = 275.4 ms`（`7.19×`）**、音频 **`350.9 ms`（`4.26×`）**、图像 **`414.0 ms`（`3.95×`）**；6 秒语音总耗时 **`2.83–2.95 s`（`RTF 0.47–0.49`，提速 `3.4×`）**；双卡实测实时打断 **`9.6 ms`**；能耗直降 **`61.4%`**（`2,576 J`，`0%` 降频）；文本与 BF16 **100% 完全一致**，音频 **`MCD = 2.64–4.46 dB`（`MelCos 0.987`）**。
  - **`Qwen2.5-Omni-3B`（`2G ultrafid`）**：文/音/图三模态 **`TTFA = 227.5 / 288.0 / 374.9 ms`**（全模态压入 `< 400 ms`！较 2G BF16 提速 **`6.16–9.35×`**），**`RTF 0.34–0.37`**，打断 **`6.95 ms`**，能耗下降 **`73.0%`**。
- **实时流式交互视频 / 世界模型（`zipomni/generation/streaming_world.py`，`results/unified/streaming_world_results.json`）**：
  基于 4 步 `Wan2.1-T2V-1.3B`（CausVid LoRA）构建双卡异步流水线：**GPU 0** 按 21 帧滚动块生成（Flow-Matching 隐空间锚帧续写），**GPU 1** 并行常驻 **BF16 流式 VAE**（已过 Go/No-Go 精度门控：相对 FP32 VAE 提速 **`1.98×`**、**`PSNR 52.94 dB / SSIM 0.9975 / LPIPS 0.00022`**）+ 常驻 **`ZipScale-FP8` UMT5**（实测中途动态切换提示词仅 **`40–70 ms`**），连续流式生成 5 块 101 帧（正午 → 日落 → 星空夜色两次实时交互切景）：
  - **`480p`（`832×480`）**：`fp16+V3 + BF16 VAE` 持续 **`15.07 FPS`**（`TTFF 2.53 s`，**`PSNR 23.38 dB / SSIM 0.895 / LPIPS 0.062`**，能耗 **`-33.5%`**）；`balanced + BF16 VAE` 达 **`16.58 FPS`**（**超 16 FPS 原生实时！** `TTFF 2.31 s`，相对 2G BF16 `8.73 FPS` 提速 **`1.90×`**）。
  - **`384p`（`672×384`）**：`fp16+V3 + BF16 VAE` 达 **`25.49 FPS`**（**超 24 FPS 电影级实时！** `TTFF 1.53 s`，**`PSNR 22.67 dB / SSIM 0.892`**，`0%` 降频）；`balanced` 达 **`26.11 FPS`**（`TTFF 1.41 s`，能耗 **`-42.8%`**）。

<p align="center">
  <img src="figures/streaming_world/world_stream_480p_strip.png" width="96%" alt="ZipOmni 480p 实时流式交互世界模型效果对比（正午 -> 日落 -> 星空夜色）"/>
</p>

### 4. 统一 Omni→DiT 流水线与多租户 Mixed-SLA 混部（`results/unified/mixed_sla_serving.json`）

- **统一 Omni→DiT 动态 VMM 流水线**：基于独立 CUDA 驱动级 2 MiB `StageVMMManager`（`3.0 GiB` 物理块映射 `7.0 GiB` 虚拟地址，`2.33×` 超分，零 VA 指针抖动），双卡端到端串联 **图像输入 → `Qwen2.5-Omni-7B` Thinker（`9.29 s`）→ UMT5（`0.50 s`）→ `Wan2.1` 4 步 DiT（`5.94 s`）→ `Halo-4` 并行 VAE（`4.75 s`）**，总耗时 **`30.50 s`**（`16.86 / 12.13 GiB`）。
- **多租户 Mixed-SLA 混部（前台 9B `MiniCPM-o 4.5` 交互对话 \|\| 后台 `Wan2.1` 4 步视频生成）**：
  - **双卡解耦（`2G Disaggregated`）**：前台 9B 对话 TPOT 从 `33.31 → 13.32 ms`（**`2.50×`**，`75.1 tok/s`），最大 P99 尾延迟从 `244.7 → 19.8 ms`（**降低 `12.4×`**），排队等待从 `1,044 → 0.08 ms`，后台 480p 81 帧视频从 `24.66 → 14.66 s`（**`1.68×`**），总能耗下降 **`29.9%`**（`7,543 J`）。
  - **单卡同驻（`1G Co-Located + 2 MiB VMM`，原生 BF16 32.1 GiB 直接 OOM）**：在**单张 24 GiB RTX 4090** 上同时常驻 9B 对话（`ZipDecodeGraph`）+ `Wan2.1` 4 步 DiT + FP32 VAE（`14.61 GiB` PyTorch + `2.0 GiB` VMM 共享池，6 次实时 2 MiB 重映射，零 OOM），DiT 步间抢占保障前台对话稳定 **`13.07 ms`（`76.5 tok/s`，P99 `13.12 ms`，`100%` SLA 达标）**，同时 **`20.84 s`** 完成 81 帧视频。

### 5. 独立打包、生产服务接口与 ComfyUI 生态集成

- **100% 独立自包含安装（`pyproject.toml`）**：内置 SM89 CUDA 源码（`csrc/sm89/`）与纯 `libcuda` 驱动 VMM（`zipomni/runtime/vmm_pool.py`），零外部 `ZipInfer` 或本机硬编码路径依赖，直接 `pip install -e ".[all]"` 即可运行。
- **生产级 OpenAI / WebSocket 服务（`zipomni-serve`）**：开箱支持 `/v1/models`、`/v1/chat/completions`（同步/SSE 流式/图文音输入）、`/v1/audio/speech`、`/v1/videos/generations`、`WS /v1/realtime`（支持 `response.cancel` 实时打断）及 `/health` `/metrics` 40 Hz NVML 遥测。
- **ComfyUI 原生节点包（`integrations/comfyui_zipomni/`）**：提供 `ZipOmniModelPatcher`、`ZipOmniWanVideoGenerate`、`ZipOmniMultimodalChat` 三个即插即用节点，零离线校准直接加速。

---

## 快速上手与复现

```bash
# 1. 运行全量单元测试（多精度调度器、SASS STACK:0 LOCAL:0 审计、运行时及 ZipPower）
pytest -v tests/test_tc_dispatcher.py
make test
make test-power

# 2. 运行 6 个全模态/多模态模型完整评测套件（建议加 flock 独占 GPU）
flock /tmp/zipomni_gpu.lock python benchmarks/bench_omni_suite.py

# 3. 运行视频 DiT（Wan2.1 & Wan2.2 常规 20-NFE 与 4 步蒸馏，1G & 2G）评测
flock /tmp/zipomni_gpu.lock python benchmarks/bench_dit_full.py

# 4. 运行统一 Omni -> DiT 动态 VMM 显存池端到端演示
flock /tmp/zipomni_gpu.lock python benchmarks/bench_unified_omni_to_dit.py
```

## 开源协议

Apache-2.0 — 详见 [`LICENSE`](LICENSE)。
