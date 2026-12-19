# ComfyUI-ZipOmni

Drop-in **ComfyUI custom nodes** bringing **ZipOmni**'s zero-calibration SM89 multi-precision Tensor Core acceleration (`ZipScale-FP16`, `ZipScale-FP8`, `P6+++ INT8`, `2S-FWHT INT4`, `V3+++` / `V5-Full` Attention, `Halo-4` Dual-GPU VAE, and `Goldilocks` step caching) directly into ComfyUI workflows.

## Installation

```bash
# 1. Install ZipOmni in your ComfyUI Python environment
git clone https://github.com/koi2000/ZipOmni.git
pip install -e ./ZipOmni[models]

# 2. Link the custom node folder into ComfyUI
ln -s "$PWD/ZipOmni/integrations/comfyui_zipomni" /path/to/ComfyUI/custom_nodes/ComfyUI-ZipOmni
```

## Available Nodes

| Node | Input → Output | Recommended Profile |
|---|---|---|
| **ZipOmni Multi-Precision TC Patcher** | `MODEL` → `MODEL` + JSON report | `balanced` (Pareto sweet spot: `L0` FP16 + body FP8/P6+++ INT8) or `lossless` (`ZipScale-FP16`) |
| **ZipOmni Wan2.1/2.2 Video Generator** | Prompt (+ optional 4-step LoRA) → `IMAGE` frames | `balanced` + `goldilocks` (20-NFE: `2.8–2.95×`) or `balanced` 0-Skip (4-step: `10.5 s` on 2× 4090) |
| **ZipOmni Multimodal Audio+Text Chat** | Prompt + optional `IMAGE` → `STRING` + `AUDIO` | `ultrafid` (`Qwen2.5-Omni-7B`: `-27%` VRAM, `KL 0.0012`, exact BF16 Talker) |
