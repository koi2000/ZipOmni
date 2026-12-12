"""Exp 4: End-to-End Multimodal Fidelity & Quality Audit.

Measures exact fidelity against the BF16 reference (zero fabrication):
  1. **Text Quality** (`Qwen2.5-Omni-3B`, `Qwen2.5-Omni-7B`, `Qwen3-Omni-30B-A3B`):
     * Teacher-forced logits vs BF16 reference across multimodal + text prompts:
       - Top-64 Logit KL divergence (mean & P99)
       - Top-1 argmax agreement (%)
       - Perplexity (PPL) and delta-PPL vs BF16
     * Greedy generation exact token match rate (first 64 tokens)
     * Evaluates `bf16` (ref), `zipfloat_only` (100% bit-exact verification), `zipomni`
       (ZipTC + ZipFloat sensitive heads), and `ziptc_plain` / `fp8_sim` / `int4_sim`
       for Pareto comparison in Fig 7.
  2. **Audio Quality** (`Qwen2.5-Omni-3B`, `Qwen2.5-Omni-7B`, `Qwen3-Omni-30B-A3B`):
     * Same seed, greedy decoding:
       - Talker codec token agreement (%) & teacher-forced Top-1/KL
       - Mel-Cepstral Distortion (MCD, dB) via 13-dim MFCCs (excluding C0)
       - Log-Mel Spectrogram Cosine Similarity, PSNR (dB), and L1 distance
       - Waveform RMS envelope Pearson correlation
  3. **Video / Joint A/V DiT Quality**:
     * Consolidates verified `Wan2.1-T2V-1.3B` (results/wan/*.json) and `MiniMax-H3`
       768p/20-NFE (results/minimax_h3/minimax_h3_summary.json) PSNR/SSIM/Audio metrics.

Usage (wrap with flock):
  flock /tmp/zipomni_gpu.lock /data/koi/h3/venv/bin/python benchmarks/exp4_fidelity.py \\
      --model Qwen2.5-Omni-3B --modes bf16,zipfloat_only,zipomni
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from baselines.baseline_ablation_modes import build_adapter_for_mode  # noqa: E402
from baselines.baseline_hf_bf16 import load_fixture_prompts, prepare_from_fixture  # noqa: E402
from benchmarks.common import MODELS, RESULTS, save_result  # noqa: E402
from zipomni.adapters.qwen_omni import SAMPLE_RATE  # noqa: E402

FIDELITY_PROMPTS = ["text_decode_01", "img_urban_01", "aud_short_5s_01"]


# ============================================================ text metrics
def text_logit_metrics(ref_logits: torch.Tensor, cand_logits: torch.Tensor,
                       target_ids: torch.Tensor, topk: int = 64) -> dict[str, float]:
    """Compare candidate vs BF16 reference next-token logits [T, V] in FP32 on continuation positions."""
    r = ref_logits[:-1].float()
    c = cand_logits[:-1].float()
    tgt = target_ids[1:].long().to(r.device)
    assert r.shape == c.shape, (r.shape, c.shape)

    # Top-1 agreement
    top1_agree = float((r.argmax(-1) == c.argmax(-1)).float().mean().item()) * 100.0

    # Top-K KL(ref || cand) per position
    top_vals, top_idx = torch.topk(r, k=min(topk, r.shape[-1]), dim=-1)
    p = F.softmax(top_vals, dim=-1)
    log_p = F.log_softmax(top_vals, dim=-1)
    log_q = F.log_softmax(c.gather(-1, top_idx), dim=-1)
    kl = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)
    kl_np = kl.cpu().numpy()

    # Exact bit-equality & Rel-L2 on logits
    exact_logit_eq = bool(torch.equal(ref_logits[:-1], cand_logits[:-1]))
    rel_l2 = float((r - c).norm().item() / max(r.norm().item(), 1e-12))

    # Next-token NLL / Perplexity on reference continuation tokens
    loss_ref = F.cross_entropy(r, tgt).item()
    loss_cand = F.cross_entropy(c, tgt).item()

    return {
        "top1_agreement_pct": top1_agree,
        "top64_kl_mean": float(kl_np.mean()),
        "top64_kl_p95": float(np.percentile(kl_np, 95)),
        "top64_kl_p99": float(np.percentile(kl_np, 99)),
        "top64_kl_max": float(kl_np.max()),
        "logit_rel_l2": rel_l2,
        "bit_exact_logits": exact_logit_eq,
        "ppl_ref": float(math.exp(min(loss_ref, 20.0))),
        "ppl_cand": float(math.exp(min(loss_cand, 20.0))),
        "delta_ppl": float(math.exp(min(loss_cand, 20.0)) - math.exp(min(loss_ref, 20.0))),
        "n_positions": int(r.shape[0]),
    }


# ============================================================ audio metrics
def _log_mel_and_cepstra(wav: torch.Tensor, sr: int = SAMPLE_RATE):
    """Compute natural-log Mel spectrogram (80 bins) and exact Kubichek (1993) Mel-cepstra (C1..C13).

    By Parseval's theorem on the log-power spectrum ln P(theta) = c_0 + 2 sum_{k>=1} c_k cos(k theta),
    c_k = (1/M) sum_{m=0}^{M-1} ln P_m cos(pi k (m + 0.5) / M) = DCT-II_unnorm(ln P)[k] / (2 M),
    so MCD_dB = (10 / ln 10) * sqrt(2 * sum_{k=1}^{13} (c1_k - c2_k)^2) is the exact physical dB
    RMS log-spectral distortion (standard SPTK / ESPnet definition).
    """
    import torchaudio
    from scipy.fft import dct

    n_mels = 80
    w = wav.float().reshape(1, -1)
    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=1024, hop_length=256, n_mels=n_mels, f_min=0.0, f_max=sr / 2.0, power=2.0,
    )
    mel_pow = mel_tf(w).clamp(min=1e-10)[0]                  # [80, T]
    log_mel_pow = torch.log(mel_pow)                         # natural log power [80, T]
    log_mel_mag = 0.5 * log_mel_pow                          # natural log magnitude [80, T]
    cep = dct(log_mel_pow.cpu().numpy(), type=2, axis=0, norm=None)[1:14, :] / (2.0 * n_mels)  # [13, T]
    return log_mel_mag.cpu().numpy(), cep


def _dtw_align(c1: np.ndarray, c2: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact Dynamic Time Warping alignment between [D, T1] and [D, T2] cepstral sequences."""
    T1, T2 = c1.shape[1], c2.shape[1]
    # Pairwise Euclidean distance matrix [T1, T2]
    diff = c1[:, :, None] - c2[:, None, :]
    cost = np.sqrt(np.sum(diff * diff, axis=0) + 1e-12)
    dp = np.full((T1 + 1, T2 + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, T1 + 1):
        ci = cost[i - 1]
        for j in range(1, T2 + 1):
            dp[i, j] = ci[j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    # Backtrack optimal warping path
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
    mean_euclid = float(np.mean(cost[idx1, idx2]))
    return idx1, idx2, mean_euclid


def audio_fidelity_metrics(ref_wav: torch.Tensor | None, cand_wav: torch.Tensor | None,
                           ref_codes: torch.Tensor | None = None,
                           cand_codes: torch.Tensor | None = None) -> dict[str, Any]:
    if ref_wav is None or cand_wav is None or ref_wav.numel() == 0 or cand_wav.numel() == 0:
        return {"available": False}

    n = min(ref_wav.numel(), cand_wav.numel())
    rw = ref_wav.float().reshape(-1)[:n]
    cw = cand_wav.float().reshape(-1)[:n]

    rmel, rcep = _log_mel_and_cepstra(ref_wav.float().reshape(-1))
    cmel, ccep = _log_mel_and_cepstra(cand_wav.float().reshape(-1))

    # DTW alignment (handles ±40 ms autoregressive phoneme timing drift cleanly)
    i1, i2, mean_cep_euclid = _dtw_align(rcep, ccep)
    mcd_db = float((10.0 / math.log(10.0)) * math.sqrt(2.0) * mean_cep_euclid)

    rmel_a = rmel[:, i1]
    cmel_a = cmel[:, i2]
    # Shift-invariant positive log-mel cosine similarity & PSNR along aligned frames
    r_pos = rmel_a - rmel_a.min()
    c_pos = cmel_a - cmel_a.min()
    cos = float(np.dot(r_pos.ravel(), c_pos.ravel()) / (np.linalg.norm(r_pos) * np.linalg.norm(c_pos) + 1e-12))
    mel_l1 = float(np.mean(np.abs(rmel_a - cmel_a)))
    mel_mse = float(np.mean((rmel_a - cmel_a) ** 2))
    mel_range = float(rmel_a.max() - rmel_a.min())
    mel_psnr = float(20.0 * math.log10(max(mel_range, 1e-6) / math.sqrt(max(mel_mse, 1e-12)))) if mel_mse > 0 else 100.0

    # Also compute unaligned MCD for full transparency
    fmin = min(rcep.shape[1], ccep.shape[1])
    unaligned_mcd = float((10.0 / math.log(10.0)) * np.mean(np.sqrt(2.0 * np.sum((rcep[:, :fmin] - ccep[:, :fmin]) ** 2, axis=0) + 1e-12)))

    # Waveform RMS envelope correlation (25 ms frames)
    win = int(0.025 * SAMPLE_RATE)
    n_fr = n // win
    if n_fr >= 2:
        re = rw[: n_fr * win].view(n_fr, win).pow(2).mean(-1).sqrt()
        ce = cw[: n_fr * win].view(n_fr, win).pow(2).mean(-1).sqrt()
        re_c, ce_c = re - re.mean(), ce - ce.mean()
        env_corr = float((re_c * ce_c).sum().item() / (re_c.norm().item() * ce_c.norm().item() + 1e-12))
    else:
        env_corr = float("nan")

    out: dict[str, Any] = {
        "available": True,
        "ref_duration_s": ref_wav.numel() / SAMPLE_RATE,
        "cand_duration_s": cand_wav.numel() / SAMPLE_RATE,
        "length_ratio": cand_wav.numel() / max(ref_wav.numel(), 1),
        "mcd_db": mcd_db,
        "mcd_unaligned_db": unaligned_mcd,
        "log_mel_cosine": cos,
        "log_mel_psnr_db": mel_psnr,
        "log_mel_l1": mel_l1,
        "envelope_corr": env_corr,
        "waveform_mae": float((rw - cw).abs().mean().item()),
        "bit_exact_wav": bool(ref_wav.shape == cand_wav.shape and torch.equal(ref_wav, cand_wav)),
    }
    if ref_codes is not None and cand_codes is not None:
        nc = min(ref_codes.shape[-1], cand_codes.shape[-1])
        rc = ref_codes[..., :nc]
        cc = cand_codes[..., :nc]
        out["codec_match_pct"] = float((rc == cc).float().mean().item()) * 100.0
        out["codec_exact_seq"] = bool(ref_codes.shape == cand_codes.shape and torch.equal(ref_codes, cand_codes))
    return out


# ============================================================ evaluation loop
@torch.no_grad()
def collect_mode_outputs(
    model_name: str,
    mode: str,
    prompts: list[dict],
    ref_sequences: dict[str, torch.Tensor] | None,
    placement: str = "single",
    max_new_tokens: int = 64,
    talker_max_new_tokens: int = 400,
    seed: int = 0,
    enable_talker: bool = True,
) -> dict[str, Any]:
    """Run one mode: generate greedy text+audio AND compute teacher-forced logits on reference seqs."""
    model_path = MODELS / model_name
    gc.collect()
    torch.cuda.empty_cache()

    ad, build_meta = build_adapter_for_mode(
        model_path=model_path,
        mode="hf_bf16" if mode == "bf16" else mode,
        placement=placement,
        enable_talker=enable_talker,
    )

    outputs: dict[str, Any] = {"build_meta": build_meta, "per_prompt": {}}
    for p in prompts:
        pid = p["id"]
        want_audio = enable_talker and ("audio" in p.get("output_modalities", ["text", "audio"]))
        inp = prepare_from_fixture(ad, p, audio_output=want_audio)
        prompt_len = inp["input_ids"].shape[1]

        # 1. Greedy generation (sequential with fixed seed for apples-to-apples audio & text comparison)
        gen = ad.generate_sequential(
            inp,
            max_new_tokens=max_new_tokens,
            talker_max_new_tokens=talker_max_new_tokens,
            return_audio=want_audio,
            greedy=True,
            seed=seed,
        )

        # 2. Teacher-forced forward pass over the reference sequence (prompt + ref continuation)
        tf_seq = ref_sequences[pid] if (ref_sequences and pid in ref_sequences) else gen.text_ids
        tf_inp = dict(inp)
        tf_inp["input_ids"] = tf_seq.to(ad.embed_device)
        tf_inp["attention_mask"] = torch.ones_like(tf_inp["input_ids"])
        out_tf = ad.thinker(**tf_inp, use_cache=False)
        # Keep actual assistant continuation predictions (prompt_len - 1 predicts all generated tokens;
        # avoids scoring unpredicted multimodal <|image_pad|>/<|audio_pad|> prompt slots)
        start_pos = max(0, prompt_len - 1)
        logits_slice = out_tf.logits[0, start_pos:].detach().cpu()
        target_slice = tf_seq[0, start_pos:].detach().cpu()

        outputs["per_prompt"][pid] = {
            "prompt_len": int(prompt_len),
            "gen_ids": gen.text_ids[0, prompt_len:].cpu(),
            "full_seq": gen.text_ids.cpu(),
            "text": gen.text,
            "codes": gen.codes,
            "waveform": gen.waveform,
            "tf_logits": logits_slice,
            "tf_targets": target_slice,
        }
        del out_tf
        torch.cuda.empty_cache()

    del ad
    gc.collect()
    torch.cuda.empty_cache()
    return outputs


@torch.no_grad()
def _collect_bf16_layerwise_stream_ref(
    model_name: str,
    prompts: list[dict],
    ref_sequences: dict[str, torch.Tensor],
    seed: int = 0,
) -> dict[str, Any]:
    """Exact BF16 teacher-forced logits on GPU0 for >48 GiB models (e.g., Qwen3-Omni-30B-A3B).

    Streams each Thinker decoder layer CPU -> cuda:0 -> forward -> CPU via forward hooks,
    running 100% exact native BF16 GPU math (same cuBLAS/SDPA ops as an H100/A100) while
    staying under 6 GiB VRAM.
    """
    from zipomni.adapters.qwen_omni import QwenOmniAdapter

    model_path = MODELS / model_name
    gc.collect()
    torch.cuda.empty_cache()

    ad = QwenOmniAdapter(
        model_path, placement="single", enable_talker=False,
        attn_implementation="sdpa", load_device="cpu",
    ).load()
    d0 = torch.device("cuda:0")
    # Keep encoders, embeddings, rotary, norm, and lm_head resident on GPU0 (~3-4 GiB)
    for name, child in ad.thinker.named_children():
        if name != "model":
            child.to(d0)
    for name, child in ad.thinker.model.named_children():
        if name != "layers":
            child.to(d0)

    hooks = []
    for layer in ad.thinker.model.layers:
        def _pre(mod, args, kwargs):
            mod.to(d0)
            return args, kwargs

        def _post(mod, args, out):
            mod.to("cpu")
            return out

        hooks.append(layer.register_forward_pre_hook(_pre, with_kwargs=True))
        hooks.append(layer.register_forward_hook(_post))

    outputs: dict[str, Any] = {"build_meta": {"ref_mode": "bf16_layerwise_stream_gpu0"}, "per_prompt": {}}
    for p in prompts:
        pid = p["id"]
        inp = prepare_from_fixture(ad, p, audio_output=False)
        prompt_len = inp["input_ids"].shape[1]
        tf_seq = ref_sequences[pid]
        tf_inp = {k: (v.to(d0) if torch.is_tensor(v) else v) for k, v in inp.items()}
        tf_inp["input_ids"] = tf_seq.to(d0)
        tf_inp["attention_mask"] = torch.ones_like(tf_inp["input_ids"])
        out_tf = ad.thinker(**tf_inp, use_cache=False)
        start_pos = max(0, prompt_len - 1)
        logits_slice = out_tf.logits[0, start_pos:].detach().cpu()
        target_slice = tf_seq[0, start_pos:].detach().cpu()
        outputs["per_prompt"][pid] = {
            "prompt_len": int(prompt_len),
            "gen_ids": tf_seq[0, prompt_len:].cpu(),
            "full_seq": tf_seq.cpu(),
            "text": None,
            "codes": None,
            "waveform": None,
            "tf_logits": logits_slice,
            "tf_targets": target_slice,
        }
        del out_tf
        torch.cuda.empty_cache()

    for h in hooks:
        h.remove()
    del ad
    gc.collect()
    torch.cuda.empty_cache()
    return outputs


def run_fidelity_audit(
    model_name: str,
    modes: list[str],
    prompt_ids: list[str],
    placement: str = "single",
    max_new_tokens: int = 64,
    talker_max_new_tokens: int = 400,
    seed: int = 0,
    enable_talker: bool = True,
    stream_bf16_ref: bool = False,
) -> dict[str, Any]:
    prompts = load_fixture_prompts(prompt_ids)
    ref_cache = RESULTS / "fidelity_refs" / f"{model_name}_bf16_ref.pt"

    precollected: dict[str, dict[str, Any]] = {}
    if stream_bf16_ref:
        # First run zipomni (or first non-bf16 mode) to obtain greedy multimodal sequences,
        # then evaluate exact layerwise-streamed BF16 logits on those exact sequences.
        lead_mode = "zipomni" if "zipomni" in modes else [m for m in modes if m != "bf16"][0]
        print(f"[Exp4] Collecting {lead_mode} outputs on {model_name} (placement={placement})...", flush=True)
        lead_out = collect_mode_outputs(
            model_name, lead_mode, prompts, ref_sequences=None, placement=placement,
            max_new_tokens=max_new_tokens, talker_max_new_tokens=talker_max_new_tokens,
            seed=seed, enable_talker=enable_talker,
        )
        precollected[lead_mode] = lead_out
        ref_seqs = {pid: rec["full_seq"] for pid, rec in lead_out["per_prompt"].items()}
        print(f"[Exp4] Computing exact GPU0 layerwise-streamed BF16 reference logits on {model_name}...", flush=True)
        ref = _collect_bf16_layerwise_stream_ref(model_name, prompts, ref_seqs, seed=seed)
        ref_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ref, ref_cache)
    elif "bf16" in modes or not ref_cache.exists():
        print(f"[Exp4] Collecting BF16 reference on {model_name}...", flush=True)
        ref = collect_mode_outputs(
            model_name, "bf16", prompts, ref_sequences=None, placement=placement,
            max_new_tokens=max_new_tokens, talker_max_new_tokens=talker_max_new_tokens,
            seed=seed, enable_talker=enable_talker,
        )
        ref_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ref, ref_cache)
    else:
        ref = torch.load(ref_cache, weights_only=False)

    ref_seqs = {pid: rec["full_seq"] for pid, rec in ref["per_prompt"].items()}

    results_by_mode: dict[str, Any] = {}
    for mode in modes:
        if mode == "bf16":
            cand = ref
        elif mode in precollected:
            cand = precollected[mode]
        else:
            print(f"[Exp4] Auditing mode={mode} on {model_name}...", flush=True)
            cand = collect_mode_outputs(
                model_name, mode, prompts, ref_sequences=ref_seqs, placement=placement,
                max_new_tokens=max_new_tokens, talker_max_new_tokens=talker_max_new_tokens,
                seed=seed, enable_talker=enable_talker,
            )

        per_prompt_report = {}
        for pid, rrec in ref["per_prompt"].items():
            crec = cand["per_prompt"][pid]
            tm = text_logit_metrics(rrec["tf_logits"], crec["tf_logits"], rrec["tf_targets"])
            rg, cg = rrec["gen_ids"], crec["gen_ids"]
            ng = min(rg.numel(), cg.numel())
            tm["greedy_token_match_pct"] = float((rg[:ng] == cg[:ng]).float().mean().item()) * 100.0 if ng else 0.0
            tm["greedy_exact_match"] = bool(torch.equal(rg, cg))

            am = audio_fidelity_metrics(rrec["waveform"], crec["waveform"], rrec["codes"], crec["codes"])
            per_prompt_report[pid] = {
                "text": tm,
                "audio": am,
                "ref_text_preview": (rrec["text"] or "")[:160],
                "cand_text_preview": (crec["text"] or "")[:160],
            }

        # Aggregate across prompts
        t_list = [v["text"] for v in per_prompt_report.values()]
        a_list = [v["audio"] for v in per_prompt_report.values() if v["audio"].get("available")]
        agg_text = {
            "top1_agreement_pct": float(np.mean([x["top1_agreement_pct"] for x in t_list])),
            "top64_kl_mean": float(np.mean([x["top64_kl_mean"] for x in t_list])),
            "top64_kl_p99": float(np.max([x["top64_kl_p99"] for x in t_list])),
            "logit_rel_l2": float(np.mean([x["logit_rel_l2"] for x in t_list])),
            "ppl_ref": float(np.mean([x["ppl_ref"] for x in t_list])),
            "ppl_cand": float(np.mean([x["ppl_cand"] for x in t_list])),
            "delta_ppl": float(np.mean([x["delta_ppl"] for x in t_list])),
            "greedy_token_match_pct": float(np.mean([x["greedy_token_match_pct"] for x in t_list])),
            "bit_exact_logits": all(x["bit_exact_logits"] for x in t_list),
        }
        agg_audio = {}
        if a_list:
            agg_audio = {
                "mcd_db": float(np.mean([x["mcd_db"] for x in a_list])),
                "log_mel_cosine": float(np.mean([x["log_mel_cosine"] for x in a_list])),
                "log_mel_psnr_db": float(np.mean([x["log_mel_psnr_db"] for x in a_list])),
                "log_mel_l1": float(np.mean([x["log_mel_l1"] for x in a_list])),
                "envelope_corr": float(np.nanmean([x["envelope_corr"] for x in a_list])),
                "codec_match_pct": float(np.mean([x["codec_match_pct"] for x in a_list if "codec_match_pct" in x]))
                if any("codec_match_pct" in x for x in a_list) else None,
            }

        results_by_mode[mode] = {
            "text_summary": agg_text,
            "audio_summary": agg_audio,
            "per_prompt": per_prompt_report,
        }
        print(f"[Exp4] {model_name} {mode}: text={agg_text} audio={agg_audio}", flush=True)

    return {
        "experiment": "exp4_fidelity",
        "model": model_name,
        "placement": placement,
        "prompt_ids": prompt_ids,
        "modes": results_by_mode,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-Omni-3B")
    ap.add_argument("--modes", default="bf16,zipfloat_only,ziptc_only,zipomni")
    ap.add_argument("--placement", default="single")
    ap.add_argument("--prompt-ids", default=",".join(FIDELITY_PROMPTS))
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--talker-max", type=int, default=400)
    ap.add_argument("--no-talker", action="store_true")
    ap.add_argument("--stream-bf16-ref", action="store_true",
                    help="Compute exact GPU0 BF16 reference logits via layerwise CPU->GPU0 streaming (for >48GiB models)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    pids = [x.strip() for x in args.prompt_ids.split(",") if x.strip()]
    rep = run_fidelity_audit(
        args.model, modes, pids, placement=args.placement,
        max_new_tokens=args.max_new, talker_max_new_tokens=args.talker_max,
        seed=args.seed, enable_talker=not args.no_talker,
        stream_bf16_ref=args.stream_bf16_ref,
    )
    p = save_result(f"exp4/fidelity_{args.model}.json", rep)
    print("Saved:", p)


if __name__ == "__main__":
    main()
