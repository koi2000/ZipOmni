"""Multi-resource profiler, real fidelity evaluators (PSNR/SSIM/LPIPS, MAD/MCD, Top-1/KL),
and automated SASS zero-spill auditor for ZipOmni.

Bridges ZipOmni's high-rate NVML telemetry with a 6-plane hardware roofline classifier
(TC compute, HBM BW, PCIe H2D/D2H, SW_Power_Cap throttling, CUDA launch/sync overhead, VRAM)
so every optimization in Phases 1–4 is strictly profiling-driven and honestly measured.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

# Optional override to redirect Torch Hub caches (e.g., LPIPS AlexNet weights) off small root disks
if os.environ.get("ZIPOMNI_TORCH_HOME"):
    os.environ.setdefault("TORCH_HOME", os.environ["ZIPOMNI_TORCH_HOME"])

# Hardware reference ceilings for NVIDIA GeForce RTX 4090 (SM89, Ada Lovelace)
RTX4090_SPECS: dict[str, float] = {
    "bf16_tc_tflops": 330.3,          # dense BF16-acc-FP32 (effective ~165 TF on consumer 4090 FP32 acc!)
    "bf16_fp32acc_tflops": 165.2,     # consumer Ada FP32-acc half-rate vs FP16-acc
    "fp16_fp16acc_tflops": 330.3,     # mma.sync.m16n8k16.f16.f16.f16.f16
    "fp8_fp16acc_tflops": 660.6,      # mma.sync.m16n8k32.f16.e4m3.e4m3.f16
    "int8_tc_tops": 660.6,            # mma.sync.m16n8k32.s32.s8.s8.s32
    "int4_tc_tops": 1321.2,           # mma.sync.m16n8k64.s32.s4.s4.s32
    "hbm_bw_gbs": 1008.0,             # 384-bit GDDR6X @ 21 Gbps
    "pcie_gen4_x16_gbs": 25.0,        # practical pinned DMA ceiling
    "tdp_watts": 450.0,
    "boost_sm_mhz": 2760.0,
}


@dataclass
class StageRecord:
    name: str
    wall_s: float
    peak_vram_gib: list[float]
    flops: float = 0.0
    hbm_bytes: float = 0.0
    pcie_bytes: float = 0.0
    precision_ceiling_tf: float = 165.2
    telemetry: dict[str, Any] = field(default_factory=dict)
    bottleneck: dict[str, Any] = field(default_factory=dict)


def classify_bottleneck(
    wall_s: float,
    *,
    flops: float = 0.0,
    hbm_bytes: float = 0.0,
    pcie_bytes: float = 0.0,
    precision_ceiling_tf: float = 165.2,
    sw_power_cap_pct: float = 0.0,
    mean_sm_mhz: float = 0.0,
    gpu_util_pct: float = 100.0,
) -> dict[str, Any]:
    """Classify dominant hardware bottleneck across 6 resource planes."""
    wall_s = max(wall_s, 1e-9)
    achieved_tf = (flops / 1e12) / wall_s if flops > 0 else 0.0
    achieved_hbm_gbs = (hbm_bytes / 1e9) / wall_s if hbm_bytes > 0 else 0.0
    achieved_pcie_gbs = (pcie_bytes / 1e9) / wall_s if pcie_bytes > 0 else 0.0

    tc_util = achieved_tf / max(1e-6, precision_ceiling_tf)
    hbm_util = achieved_hbm_gbs / RTX4090_SPECS["hbm_bw_gbs"]
    pcie_util = achieved_pcie_gbs / RTX4090_SPECS["pcie_gen4_x16_gbs"]

    if sw_power_cap_pct >= 20.0 and tc_util >= 0.35:
        primary = "power_cap_throttled"
    elif pcie_util >= 0.45 and pcie_util >= max(tc_util, hbm_util):
        primary = "pcie_transfer_bound"
    elif tc_util >= 0.45 and tc_util >= hbm_util:
        primary = "tc_compute_bound"
    elif hbm_util >= 0.40:
        primary = "hbm_bw_bound"
    elif (flops > 0 or hbm_bytes > 0) and max(tc_util, hbm_util, pcie_util) < 0.15:
        primary = "cpu_sync_or_launch_bound"
    elif gpu_util_pct < 40.0 and mean_sm_mhz > 0:
        primary = "cpu_sync_or_launch_bound"
    else:
        primary = "mixed_or_memory_latency"

    return {
        "primary": primary,
        "achieved_tflops": round(achieved_tf, 2),
        "tc_util_pct": round(tc_util * 100.0, 1),
        "achieved_hbm_gbs": round(achieved_hbm_gbs, 1),
        "hbm_util_pct": round(hbm_util * 100.0, 1),
        "achieved_pcie_gbs": round(achieved_pcie_gbs, 2),
        "pcie_util_pct": round(pcie_util * 100.0, 1),
        "sw_power_cap_pct": round(float(sw_power_cap_pct), 1),
        "mean_sm_mhz": round(float(mean_sm_mhz), 1),
    }


class ResourceProfileSession:
    """High-rate NVML + per-stage synchronized GPU profiler."""

    def __init__(self, devices: Sequence[int] | None = None, hz: float = 40.0):
        n_dev = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.devices = tuple(devices) if devices is not None else tuple(range(n_dev))
        self.hz = float(hz)
        self._tel = None
        self.stages: list[StageRecord] = []
        self.t_start = 0.0
        self.t_end = 0.0
        self.summary_telemetry: dict[str, Any] = {}

    def _sync_all(self) -> None:
        for d in self.devices:
            torch.cuda.synchronize(d)

    def _peak_vram_gib(self) -> list[float]:
        return [round(torch.cuda.max_memory_allocated(d) / (1024 ** 3), 3) for d in self.devices]

    def __enter__(self) -> "ResourceProfileSession":
        from zipomni.power.telemetry import NVMLTelemetryMonitor, cuda_to_nvml_index

        nvml_devs = [cuda_to_nvml_index(d) for d in self.devices]
        self._tel = NVMLTelemetryMonitor(devices=nvml_devs, hz=self.hz)
        for d in self.devices:
            torch.cuda.reset_peak_memory_stats(d)
        self._sync_all()
        self._tel.start()
        self.t_start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._sync_all()
        self.t_end = time.perf_counter()
        if self._tel is not None:
            self._tel.stop()
            self.summary_telemetry = self._tel.summary()

    @contextmanager
    def stage(
        self,
        name: str,
        *,
        flops: float = 0.0,
        hbm_bytes: float = 0.0,
        pcie_bytes: float = 0.0,
        precision_ceiling_tf: float = 165.2,
    ):
        self._sync_all()
        t_tel_0 = self._tel.now() if (self._tel is not None and hasattr(self._tel, "now")) else None
        t0 = time.perf_counter()
        yield
        self._sync_all()
        wall_s = time.perf_counter() - t0
        t_tel_1 = self._tel.now() if (self._tel is not None and hasattr(self._tel, "now")) else None
        stage_tel: dict[str, Any] = {}
        sw_cap = 0.0
        sm_mhz = 0.0
        if self._tel is not None and t_tel_0 is not None and t_tel_1 is not None:
            try:
                s = self._tel.summary(t_tel_0, t_tel_1)
                sw_cap = float(s.get("sw_power_cap_pct") or 0.0)
                sm_mhz = float(s.get("busy_mean_sm_clock_mhz") or s.get("mean_sm_clock_mhz") or 0.0)
                gpus = s.get("gpus") or {}
                mean_w = sum(float(g.get("mean_power_w") or 0.0) for g in gpus.values())
                peak_w = sum(float(g.get("peak_power_w") or 0.0) for g in gpus.values())
                stage_tel = {
                    "energy_j": round(float(s.get("total_energy_j") or 0.0), 2),
                    "mean_power_w": round(mean_w, 1),
                    "peak_power_w": round(peak_w, 1),
                    "busy_sm_mhz": round(sm_mhz, 1),
                    "sw_power_cap_pct": round(sw_cap, 1),
                }
            except Exception:
                pass
        bn = classify_bottleneck(
            wall_s,
            flops=flops,
            hbm_bytes=hbm_bytes,
            pcie_bytes=pcie_bytes,
            precision_ceiling_tf=precision_ceiling_tf,
            sw_power_cap_pct=sw_cap,
            mean_sm_mhz=sm_mhz,
        )
        self.stages.append(
            StageRecord(
                name=name,
                wall_s=round(wall_s, 4),
                peak_vram_gib=self._peak_vram_gib(),
                flops=flops,
                hbm_bytes=hbm_bytes,
                pcie_bytes=pcie_bytes,
                precision_ceiling_tf=precision_ceiling_tf,
                telemetry=stage_tel,
                bottleneck=bn,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        ts = self.summary_telemetry
        gpus = ts.get("gpus") or {}
        mean_w = sum(float(g.get("mean_power_w") or 0.0) for g in gpus.values())
        peak_w = sum(float(g.get("peak_power_w") or 0.0) for g in gpus.values())
        return {
            "total_wall_s": round(self.t_end - self.t_start, 4),
            "peak_vram_gib": self._peak_vram_gib(),
            "telemetry": {
                "total_energy_j": round(float(ts.get("total_energy_j") or 0.0), 2),
                "mean_power_w": round(mean_w, 1),
                "peak_power_w": round(peak_w, 1),
                "mean_sm_clock_mhz": round(float(ts.get("mean_sm_clock_mhz") or 0.0), 1),
                "busy_mean_sm_clock_mhz": round(float(ts.get("busy_mean_sm_clock_mhz") or 0.0), 1),
                "sw_power_cap_pct": round(float(ts.get("sw_power_cap_pct") or 0.0), 2),
            },
            "stages": [
                {
                    "name": st.name,
                    "wall_s": st.wall_s,
                    "peak_vram_gib": st.peak_vram_gib,
                    "telemetry": st.telemetry,
                    "bottleneck": st.bottleneck,
                }
                for st in self.stages
            ],
        }


# =============================================================================
# Real Quality Evaluators (Video PSNR/SSIM/LPIPS, Audio MAD/MCD, Text Top-1/KL)
# =============================================================================
_LPIPS_MODEL = None


def _get_lpips_model(device: str = "cuda:0"):
    global _LPIPS_MODEL
    if _LPIPS_MODEL is None:
        import lpips
        dev = device if torch.cuda.is_available() else "cpu"
        _LPIPS_MODEL = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    return _LPIPS_MODEL


@torch.no_grad()
def video_quality_metrics(
    ref_u8: np.ndarray,
    test_u8: np.ndarray,
    *,
    seam_x: int | None = None,
    seam_half_w: int = 16,
    compute_lpips: bool = True,
    lpips_stride: int = 2,
    lpips_device: str = "cuda:0",
) -> dict[str, Any]:
    """Compute global & per-frame PSNR, SSIM, MAE, real LPIPS(AlexNet), and optional seam PSNR.

    Inputs: uint8 arrays of shape ``[F, H, W, 3]`` (or ``[H, W, 3]`` for single image).
    """
    from skimage.metrics import structural_similarity

    if ref_u8.ndim == 3:
        ref_u8 = ref_u8[None, ...]
        test_u8 = test_u8[None, ...]
    assert ref_u8.shape == test_u8.shape, f"Shape mismatch: {ref_u8.shape} vs {test_u8.shape}"

    rf = ref_u8.astype(np.float64)
    tf = test_u8.astype(np.float64)
    diff = rf - tf
    mse_per_f = (diff * diff).reshape(diff.shape[0], -1).mean(axis=1)
    global_mse = float(mse_per_f.mean())

    def _psnr(m: float) -> float:
        return 99.99 if m <= 1e-12 else float(10.0 * math.log10((255.0 ** 2) / m))

    fpsnr = [_psnr(float(m)) for m in mse_per_f]
    ssim_vals = [
        float(structural_similarity(ref_u8[i], test_u8[i], channel_axis=-1, data_range=255))
        for i in range(ref_u8.shape[0])
    ]

    lpips_val: float | None = None
    if compute_lpips:
        model = _get_lpips_model(lpips_device)
        dev = next(model.parameters()).device
        idxs = list(range(0, ref_u8.shape[0], max(1, lpips_stride)))
        if (ref_u8.shape[0] - 1) not in idxs:
            idxs.append(ref_u8.shape[0] - 1)
        scores = []
        # Batch small chunks to stay light on VRAM
        for s in range(0, len(idxs), 8):
            chunk = idxs[s : s + 8]
            a_t = torch.from_numpy(ref_u8[chunk]).permute(0, 3, 1, 2).float().to(dev) / 127.5 - 1.0
            b_t = torch.from_numpy(test_u8[chunk]).permute(0, 3, 1, 2).float().to(dev) / 127.5 - 1.0
            sc = model(a_t, b_t).reshape(-1).detach().cpu().tolist()
            scores.extend(sc)
        lpips_val = round(float(np.mean(scores)), 5)

    out: dict[str, Any] = {
        "pixel_identical": bool(global_mse == 0.0),
        "global_psnr_db": round(_psnr(global_mse), 3),
        "mean_frame_psnr_db": round(float(np.mean(fpsnr)), 3),
        "min_frame_psnr_db": round(float(np.min(fpsnr)), 3),
        "mean_ssim": round(float(np.mean(ssim_vals)), 5),
        "min_ssim": round(float(np.min(ssim_vals)), 5),
        "lpips_alex": lpips_val,
        "mae_u8": round(float(np.abs(diff).mean()), 4),
        "max_abs_diff_u8": int(np.abs(diff).max()),
    }
    if seam_x is not None:
        x0 = max(0, int(seam_x) - seam_half_w)
        x1 = min(ref_u8.shape[2], int(seam_x) + seam_half_w)
        sdiff = diff[:, :, x0:x1, :]
        smse = float((sdiff * sdiff).mean())
        out["seam_psnr_db"] = round(_psnr(smse), 3)
        out["seam_max_abs_diff_u8"] = int(np.abs(sdiff).max())
    return out


def _dtw_cepstral_align(c1: np.ndarray, c2: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact Dynamic Time Warping alignment between [D, T1] and [D, T2] cepstral sequences."""
    T1, T2 = c1.shape[1], c2.shape[1]
    diff = c1[:, :, None] - c2[:, None, :]
    cost = np.sqrt(np.sum(diff * diff, axis=0) + 1e-12)
    dp = np.full((T1 + 1, T2 + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, T1 + 1):
        ci = cost[i - 1]
        for j in range(1, T2 + 1):
            dp[i, j] = ci[j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    idx1, idx2 = [], []
    i, j = T1, T2
    while i > 0 and j > 0:
        idx1.append(i - 1)
        idx2.append(j - 1)
        prev = (dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1])
        m = int(np.argmin(prev))
        if m == 0:
            i -= 1
            j -= 1
        elif m == 1:
            i -= 1
        else:
            j -= 1
    idx1 = np.array(idx1[::-1], dtype=np.int64)
    idx2 = np.array(idx2[::-1], dtype=np.int64)
    return idx1, idx2, float(np.mean(cost[idx1, idx2]))


def audio_quality_metrics(
    ref_wav: np.ndarray | torch.Tensor,
    test_wav: np.ndarray | torch.Tensor,
    *,
    sample_rate: int = 24000,
    n_mfcc: int = 13,
) -> dict[str, float]:
    """Compute audio MAD, RMSE, SNR (dB), and exact Kubichek (1993) DTW-aligned MCD (dB).

    Uses Parseval-exact unnormalized DCT-II on natural-log Mel power (c1..c13 divided by 2*n_mels)
    so ``MCD_dB = (10 / ln 10) * sqrt(2 * sum_{k=1}^{13} (c1_k - c2_k)^2)`` matches SPTK/ESPnet.
    """
    import torchaudio
    from scipy.fft import dct

    r_full = torch.as_tensor(ref_wav, dtype=torch.float32).reshape(-1)
    t_full = torch.as_tensor(test_wav, dtype=torch.float32).reshape(-1)
    L = min(r_full.numel(), t_full.numel())
    if L == 0:
        return {
            "mad": 0.0, "rmse": 0.0, "snr_db": 99.99,
            "mcd_db": 0.0, "mcd_unaligned_db": 0.0, "log_mel_cosine": 1.0, "len_ratio": 0.0,
        }
    len_ratio = float(t_full.numel()) / max(1.0, float(r_full.numel()))
    r, t = r_full[:L], t_full[:L]
    diff = r - t
    mad = float(diff.abs().mean().item())
    mse = float((diff * diff).mean().item())
    rmse = math.sqrt(mse)
    sig_p = float((r * r).mean().item())
    snr_db = 99.99 if mse <= 1e-12 else float(10.0 * math.log10(max(sig_p, 1e-12) / mse))

    n_mels = 80
    n_fft = min(1024, max(256, 1 << (L - 1).bit_length())) if L < 1024 else 1024
    hop = max(64, n_fft // 4)
    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate, n_fft=n_fft, hop_length=hop,
        n_mels=n_mels, f_min=0.0, f_max=sample_rate / 2.0, power=2.0,
    )
    r_lmp = torch.log(mel_tf(r_full.unsqueeze(0)).clamp(min=1e-10)[0]).cpu().numpy()  # [80, T1]
    t_lmp = torch.log(mel_tf(t_full.unsqueeze(0)).clamp(min=1e-10)[0]).cpu().numpy()  # [80, T2]
    rcep = dct(r_lmp, type=2, axis=0, norm=None)[1 : n_mfcc + 1, :] / (2.0 * n_mels)
    tcep = dct(t_lmp, type=2, axis=0, norm=None)[1 : n_mfcc + 1, :] / (2.0 * n_mels)

    k_mcd = (10.0 * math.sqrt(2.0)) / math.log(10.0)
    fmin = min(rcep.shape[1], tcep.shape[1])
    unaligned_mcd = float(k_mcd * np.mean(np.sqrt(np.sum((rcep[:, :fmin] - tcep[:, :fmin]) ** 2, axis=0) + 1e-12)))

    # DTW alignment handles +/-40 ms autoregressive phoneme timing jitter cleanly
    if rcep.shape[1] <= 1500 and tcep.shape[1] <= 1500:
        i1, i2, mean_euclid = _dtw_cepstral_align(rcep, tcep)
        mcd_db = float(k_mcd * mean_euclid)
        rmel_a = 0.5 * r_lmp[:, i1]
        tmel_a = 0.5 * t_lmp[:, i2]
    else:
        mcd_db = unaligned_mcd
        rmel_a = 0.5 * r_lmp[:, :fmin]
        tmel_a = 0.5 * t_lmp[:, :fmin]
    r_pos = rmel_a - rmel_a.min()
    t_pos = tmel_a - tmel_a.min()
    cos = float(np.dot(r_pos.ravel(), t_pos.ravel()) / (np.linalg.norm(r_pos) * np.linalg.norm(t_pos) + 1e-12))

    return {
        "mad": round(mad, 6),
        "rmse": round(rmse, 6),
        "snr_db": round(snr_db, 2),
        "mcd_db": round(mcd_db, 4),
        "mcd_unaligned_db": round(unaligned_mcd, 4),
        "log_mel_cosine": round(cos, 5),
        "len_ratio": round(len_ratio, 4),
    }


@torch.no_grad()
def text_logit_quality_metrics(
    ref_logits: torch.Tensor,
    test_logits: torch.Tensor,
    *,
    topk: int = 64,
) -> dict[str, float]:
    """Compute Top-1 agreement (%), Top-K KL divergence, Cosine Similarity, and Rel-L2."""
    r = ref_logits.float().reshape(-1, ref_logits.shape[-1])
    t = test_logits.float().reshape(-1, test_logits.shape[-1])
    assert r.shape == t.shape, f"Shape mismatch: {r.shape} vs {t.shape}"
    top1 = float((r.argmax(dim=-1) == t.argmax(dim=-1)).float().mean().item() * 100.0)
    k = min(topk, r.shape[-1])
    r_top, idx = torch.topk(r, k=k, dim=-1)
    t_top = torch.gather(t, -1, idx)
    p = torch.softmax(r_top, dim=-1)
    log_p = torch.log_softmax(r_top, dim=-1)
    log_q = torch.log_softmax(t_top, dim=-1)
    kl = float((p * (log_p - log_q)).sum(dim=-1).mean().clamp_min(0.0).item())
    cos = float(torch.nn.functional.cosine_similarity(r, t, dim=-1).mean().item())
    rel_l2 = float((torch.linalg.vector_norm(r - t) / torch.linalg.vector_norm(r).clamp_min(1e-12)).item())
    return {
        "top1_agree_pct": round(top1, 3),
        "top64_kl": round(kl, 6),
        "cos_sim": round(cos, 6),
        "rel_l2": round(rel_l2, 6),
    }


# =============================================================================
# Automated SASS & Register-Spill Auditor (STACK:0, LOCAL:0)
# =============================================================================
def _find_cuobjdump() -> str:
    for cand in (
        os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "cuobjdump"),
        "/usr/local/cuda-13.2/bin/cuobjdump",
        "/usr/local/cuda-13/bin/cuobjdump",
        "/usr/local/cuda/bin/cuobjdump",
        shutil.which("cuobjdump") or "",
    ):
        if cand and os.path.isfile(cand):
            return cand
    raise FileNotFoundError("cuobjdump not found in CUDA_HOME or PATH")


def audit_cuda_so(so_path: str) -> dict[str, Any]:
    """Audit every device kernel in ``so_path`` via ``cuobjdump -res-usage`` for STACK:0 LOCAL:0."""
    cuobjdump = _find_cuobjdump()
    res = subprocess.run([cuobjdump, "-res-usage", so_path], check=True, text=True, capture_output=True)
    kernels: list[dict[str, Any]] = []
    cur_fn = None
    pat_fn = re.compile(r"Function\s+(\S+):")
    pat_res = re.compile(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)")
    for line in res.stdout.splitlines():
        m_fn = pat_fn.search(line)
        if m_fn:
            cur_fn = m_fn.group(1)
        m_r = pat_res.search(line)
        if m_r and cur_fn is not None:
            kernels.append({
                "name": cur_fn,
                "reg": int(m_r.group(1)),
                "stack": int(m_r.group(2)),
                "shared": int(m_r.group(3)),
                "local": int(m_r.group(4)),
            })
            cur_fn = None
    max_stack = max((k["stack"] for k in kernels), default=0)
    max_local = max((k["local"] for k in kernels), default=0)
    return {
        "so_path": so_path,
        "num_kernels": len(kernels),
        "max_stack": max_stack,
        "max_local": max_local,
        "passed": (len(kernels) > 0 and max_stack == 0 and max_local == 0),
        "kernels": kernels,
    }
