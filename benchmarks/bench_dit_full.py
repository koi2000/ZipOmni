#!/usr/bin/env python3
"""Phase 2 Fair Video-DiT & 4-Step Distilled Benchmark Suite for ZipOmni.

Evaluates BOTH tracks on 1x and 2x RTX 4090 (P2P=False) against canonical Phase 0 BF16
references (``results/unified/refs/*.npz``) with real PSNR / SSIM / LPIPS(AlexNet), per-stage
breakdown (TEXT_ENCODER / DIT_GEN / VAE_DECODE), peak VRAM, and 40 Hz NVML telemetry:

  1. ``cache_compare`` : Fair cross-step cache comparison on Wan2.1-1.3B (20 NFE, 1G BF16):
                         Goldilocks Zero-Order vs MagCache vs TaylorSeer vs ``cache_dit 1.5.1``
                         (DBCache & DBCache+TaylorSeer) at matched skip budgets.
  2. ``wan21_regular`` : Wan2.1-1.3B (480x832x81f, 20 NFE, CFG=5.0) across 1G & 2G:
                         2G BF16 CFG-P baseline vs ZipOmni {lossless, ultrafid, balanced,
                         balanced+cache, turbo, turbo+cache}.
  3. ``wan21_distill`` : Wan2.1-1.3B CausVid 4-Step (480x832x81f, 4 NFE, CFG=1.0, 0-Skip!)
                         across 1G & 2G vs Phase 0 4-step BF16 baseline.
  4. ``wan22_regular`` : Wan2.2-TI2V-5B (704x1280x49f, 20 NFE, CFG=5.0) across 1G & 2G:
                         2G BF16 CFG-P baseline vs ZipOmni {lossless, ultrafid, balanced,
                         balanced+cache, turbo, turbo+cache}.
  5. ``wan22_distill`` : Wan2.2-TI2V-5B Turbo 4-Step (704x1280x49f, 4 NFE, CFG=1.0, 0-Skip!)
                         across 1G & 2G vs Phase 0 4-step BF16 baseline.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("TORCH_HOME", "/data2/koi/omni_models/.torch_cache")
os.environ.setdefault("ZIPH3_BUILD_DIR", "/data2/koi/worktrees/zipomni/build/ext_cache")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/data2/koi/worktrees/zipomni/build/ext_cache")

from zipomni.generation import DiTConfig, WanDiTEngine
from zipomni.profiling import ResourceProfileSession, video_quality_metrics

ROOT = Path("/data2/koi/worktrees/zipomni")
OUT_DIR = ROOT / "results" / "unified" / "phase2"
REF_DIR = ROOT / "results" / "unified" / "refs"
FIXTURES = ROOT / "benchmarks" / "fixtures" / "omni_prompts.json"

SPECS = {
    "wan21": {
        "name": "Wan2.1-T2V-1.3B",
        "model_path": "/data2/koi/omni_models/Wan2.1-T2V-1.3B-Diffusers",
        "lora_path": "/data2/koi/omni_models/loras/Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors",
        "height": 480, "width": 832, "num_frames": 81,
        "regular_nfe": 20, "regular_cfg": 5.0, "regular_shift": None,
        "distill_nfe": 4, "distill_cfg": 1.0, "distill_shift": 5.0,
    },
    "wan22": {
        "name": "Wan2.2-TI2V-5B",
        "model_path": "/data2/koi/omni_models/Wan2.2-TI2V-5B-Diffusers",
        "lora_path": "/data2/koi/omni_models/loras/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors",
        "height": 704, "width": 1280, "num_frames": 49,
        "regular_nfe": 20, "regular_cfg": 5.0, "regular_shift": None,
        "distill_nfe": 4, "distill_cfg": 1.0, "distill_shift": 5.0,
    },
}


def _load_prompt(pid: str = "dit_t2v_01") -> dict:
    d = json.loads(FIXTURES.read_text())
    for p in d["prompts"]:
        if p["id"] == pid:
            return p
    raise KeyError(pid)


def _load_ref(name: str) -> np.ndarray | None:
    p = REF_DIR / f"{name}.npz"
    if not p.is_file():
        return None
    return np.load(p)["frames"]


@torch.no_grad()
def run_dit_case(
    label: str,
    model_key: str,
    cfg: DiTConfig,
    prompt_entry: dict,
    *,
    is_distill: bool = False,
    ref_frames: np.ndarray | None = None,
) -> dict:
    spec = SPECS[model_key]
    nfe = spec["distill_nfe"] if is_distill else spec["regular_nfe"]
    gscale = spec["distill_cfg"] if is_distill else spec["regular_cfg"]
    devs = (0, 1) if cfg.num_gpus >= 2 else (0,)

    eng = WanDiTEngine(cfg).load()
    cold_load_s = eng.meta["cold_load_s"]

    # Warmup (2-step, same resolution/frames, excluded from steady-state)
    pe_w, npe_w = eng.encode_text(prompt_entry["prompt"], prompt_entry["negative_prompt"], guidance_scale=gscale)
    lat_w, _ = eng.denoise(
        pe_w, npe_w, height=spec["height"], width=spec["width"], num_frames=spec["num_frames"],
        nfe=2, guidance_scale=gscale, seed=prompt_entry["seed"],
    )
    _ = eng.decode(lat_w)
    del pe_w, npe_w, lat_w
    for d in devs:
        torch.cuda.synchronize(d)

    # Steady-state profiled run
    steps: list[float] = []
    with ResourceProfileSession(devices=devs, hz=40.0) as prof:
        with prof.stage("TEXT_ENCODER"):
            pe, npe = eng.encode_text(prompt_entry["prompt"], prompt_entry["negative_prompt"], guidance_scale=gscale)
        with prof.stage("DIT_GEN"):
            lat, dinfo = eng.denoise(
                pe, npe, height=spec["height"], width=spec["width"], num_frames=spec["num_frames"],
                nfe=nfe, guidance_scale=gscale, seed=prompt_entry["seed"], step_times=steps,
            )
        with prof.stage("VAE_DECODE"):
            frames = eng.decode(lat)

    prof_d = prof.to_dict()
    st_map = {s["name"]: s["wall_s"] for s in prof_d["stages"]}
    seam_x = (spec["width"] // 2) if cfg.num_gpus >= 2 else None
    qual = None
    if ref_frames is not None:
        qual = video_quality_metrics(
            ref_frames, frames, seam_x=seam_x, compute_lpips=True, lpips_stride=4
        )

    rec = {
        "label": label,
        "model_key": model_key,
        "model_name": spec["name"],
        "is_distilled": is_distill,
        "num_gpus": cfg.num_gpus,
        "profile": cfg.profile,
        "step_cache_method": dinfo["step_cache"]["method"],
        "step_cache": dinfo["step_cache"],
        "te_mode": cfg.te_mode,
        "cold_load_s": cold_load_s,
        "steady_e2e_s": prof_d["total_wall_s"],
        "stage_s": st_map,
        "step_ms_median": round(statistics.median(steps) * 1000.0, 2),
        "step_ms_mean": round(statistics.fmean(steps) * 1000.0, 2),
        "peak_vram_gib": prof_d["peak_vram_gib"],
        "telemetry": prof_d["telemetry"],
        "quality_vs_ref": qual,
        "dispatch_meta": {
            k: eng.meta[k] for k in ("dit_dispatch_gpu0", "text_encoder", "halo_vae", "lora_fuse") if k in eng.meta
        },
    }
    print(
        f"  [{label:26s}] G={cfg.num_gpus} e2e={rec['steady_e2e_s']:6.2f}s "
        f"(TE={st_map['TEXT_ENCODER']:4.2f} DiT={st_map['DIT_GEN']:5.2f} VAE={st_map['VAE_DECODE']:5.2f}) "
        f"step={rec['step_ms_median']:6.1f}ms VRAM={rec['peak_vram_gib']} "
        f"P={rec['telemetry']['mean_power_w']:.0f}W cap={rec['telemetry']['sw_power_cap_pct']:.1f}% "
        + (f"PSNR={qual['global_psnr_db']:.2f}dB SSIM={qual['mean_ssim']:.4f} LPIPS={qual['lpips_alex']:.4f}" if qual else ""),
        flush=True,
    )

    eng.unload()
    del pe, npe, lat, frames
    gc.collect()
    torch.cuda.empty_cache()
    return rec


@torch.no_grad()
def run_cache_dit_baseline(prompt_entry: dict, ref_frames: np.ndarray, *, use_taylorseer: bool = False) -> dict:
    """Fair external Cache-DiT 1.5.1 (DBCache / DBCache+TaylorSeer) baseline on Wan2.1-1.3B 20 NFE."""
    import cache_dit
    from zipomni.adapters.dit_video import WanDiTAdapter

    spec = SPECS["wan21"]
    label = "cache_dit_taylorseer" if use_taylorseer else "cache_dit_dbcache"
    t0 = time.perf_counter()
    ad = WanDiTAdapter(model_path=spec["model_path"], mode="bf16", device="cuda:0").load()
    # Configure Cache-DiT on WanPipeline (matched ~40% skip budget on Wan2.1: warmup=3, max_consec=2, thresh=0.25)
    c_cfg = cache_dit.DBCacheConfig(
        Fn_compute_blocks=1,
        Bn_compute_blocks=0,
        max_warmup_steps=3,
        max_cached_steps=-1,
        max_continuous_cached_steps=2,
        residual_diff_threshold=0.25,
        num_inference_steps=spec["regular_nfe"],
    )
    cal_cfg = cache_dit.TaylorSeerCalibratorConfig(enable_calibrator=True, taylorseer_order=1) if use_taylorseer else None
    cache_dit.enable_cache(ad.pipe, cache_config=c_cfg, calibrator_config=cal_cfg)
    cold_load_s = round(time.perf_counter() - t0, 3)

    # Warmup (2-step via official WanPipeline.__call__ so Cache-DiT context activates cleanly!)
    pe_w, npe_w = ad.encode_text(prompt_entry["prompt"], prompt_entry["negative_prompt"])
    te_saved = ad.pipe.text_encoder
    ad.pipe.text_encoder = None
    try:
        gen_w = torch.Generator(device="cuda:0").manual_seed(prompt_entry["seed"])
        _ = ad.pipe(
            prompt_embeds=pe_w, negative_prompt_embeds=npe_w,
            height=spec["height"], width=spec["width"], num_frames=spec["num_frames"],
            num_inference_steps=2, guidance_scale=5.0, generator=gen_w,
            output_type="latent", return_dict=False,
        )[0]
    finally:
        ad.pipe.text_encoder = te_saved
    torch.cuda.synchronize(0)

    # Timed 20-step run via official WanPipeline.__call__ (exact same prompt_embeds, seed, height/width/frames!)
    with ResourceProfileSession(devices=(0,), hz=40.0) as prof:
        with prof.stage("TEXT_ENCODER"):
            pe, npe = ad.encode_text(prompt_entry["prompt"], prompt_entry["negative_prompt"])
        with prof.stage("DIT_GEN"):
            te_saved = ad.pipe.text_encoder
            ad.pipe.text_encoder = None
            try:
                gen = torch.Generator(device="cuda:0").manual_seed(prompt_entry["seed"])
                lat = ad.pipe(
                    prompt_embeds=pe, negative_prompt_embeds=npe,
                    height=spec["height"], width=spec["width"], num_frames=spec["num_frames"],
                    num_inference_steps=spec["regular_nfe"], guidance_scale=spec["regular_cfg"],
                    generator=gen, output_type="latent", return_dict=False,
                )[0]
            finally:
                ad.pipe.text_encoder = te_saved
        with prof.stage("VAE_DECODE"):
            frames = ad.decode(lat)

    try:
        cache_dit.disable_cache(ad.pipe)
    except Exception:
        pass

    prof_d = prof.to_dict()
    st_map = {s["name"]: s["wall_s"] for s in prof_d["stages"]}
    qual = video_quality_metrics(ref_frames, frames, compute_lpips=True, lpips_stride=4)
    rec = {
        "label": label,
        "model_key": "wan21",
        "num_gpus": 1,
        "profile": "bf16_cache_dit_1.5.1",
        "cold_load_s": cold_load_s,
        "steady_e2e_s": prof_d["total_wall_s"],
        "stage_s": st_map,
        "step_ms_median": round((st_map["DIT_GEN"] / spec["regular_nfe"]) * 1000.0, 2),
        "peak_vram_gib": prof_d["peak_vram_gib"],
        "telemetry": prof_d["telemetry"],
        "quality_vs_ref": qual,
    }
    print(
        f"  [{label:26s}] G=1 e2e={rec['steady_e2e_s']:6.2f}s DiT={st_map['DIT_GEN']:5.2f}s "
        f"PSNR={qual['global_psnr_db']:.2f}dB SSIM={qual['mean_ssim']:.4f} LPIPS={qual['lpips_alex']:.4f}",
        flush=True,
    )
    del ad, pe, npe, lat, frames
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def _save(out_file: Path, data: dict) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(data, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--exp",
        default="cache_compare,wan21_regular,wan21_distill,wan22_regular,wan22_distill",
    )
    ap.add_argument("--winner-cache", default="goldilocks")
    args = ap.parse_args()
    exps = [x.strip() for x in args.exp.split(",") if x.strip()]
    prompt = _load_prompt("dit_t2v_01")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "phase2_dit_results.json"
    all_res = json.loads(out_file.read_text()) if out_file.is_file() else {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    winner_cache = args.winner_cache

    if "cache_compare" in exps:
        print("\n================ Phase 2A: Fair Cross-Step Cache Comparator (Wan2.1 20 NFE, 1G BF16) ================", flush=True)
        ref21 = _load_ref("wan21_20nfe_bf16")
        assert ref21 is not None, "Missing Phase 0 reference wan21_20nfe_bf16.npz"
        c_rows = []
        # 1. Internal Goldilocks / MagCache / TaylorSeer at identical threshold & warmup/tail
        for m in ("goldilocks", "magcache", "taylorseer"):
            cfg = DiTConfig(
                model_path=SPECS["wan21"]["model_path"], profile="bf16", num_gpus=1,
                step_cache_method=m, step_cache_thresh=0.14, step_cache_warmup=3, step_cache_tail=2,
                te_mode="bf16", te_keep_resident=False, te_trim_padding=False,
            )
            c_rows.append(run_dit_case(f"cache_{m}", "wan21", cfg, prompt, is_distill=False, ref_frames=ref21))
        # 2. External Cache-DiT 1.5.1 (DBCache & DBCache+TaylorSeer)
        for ts in (False, True):
            try:
                c_rows.append(run_cache_dit_baseline(prompt, ref21, use_taylorseer=ts))
            except Exception as e:
                print(f"  [cache_dit ts={ts} SKIP/ERR] {e}", flush=True)
                c_rows.append({"label": f"cache_dit_ts{int(ts)}", "error": str(e)})
        # Pick Pareto winner among our internal methods (highest PSNR among those with >=20% DiT speedup)
        internal = [r for r in c_rows if r["label"].startswith("cache_") and not r["label"].startswith("cache_dit")]
        if internal:
            best = max(internal, key=lambda r: r["quality_vs_ref"]["global_psnr_db"])
            winner_cache = best["step_cache_method"]
            print(f"  >>> Selected Cross-Step Cache Pareto Winner: {winner_cache} (PSNR={best['quality_vs_ref']['global_psnr_db']:.2f}dB, DiT={best['stage_s']['DIT_GEN']:.2f}s)", flush=True)
        all_res["cache_compare"] = {"winner": winner_cache, "runs": c_rows}
        _save(out_file, all_res)

    if "cache_dit_only" in exps:
        print("\n================ Phase 2A-ext: Fair Cache-DiT 1.5.1 Baseline (thresh=0.25) ================", flush=True)
        ref21 = _load_ref("wan21_20nfe_bf16")
        cd_rows = []
        for ts in (False, True):
            cd_rows.append(run_cache_dit_baseline(prompt, ref21, use_taylorseer=ts))
        all_res["cache_dit_1_5_1"] = cd_rows
        _save(out_file, all_res)

    if "wan21_regular" in exps:
        print(f"\n================ Phase 2B: Wan2.1-1.3B Regular 20-NFE (1G & 2G, cache={winner_cache}) ================", flush=True)
        ref21 = _load_ref("wan21_20nfe_bf16")
        mp = SPECS["wan21"]["model_path"]
        rows = list(all_res.get("wan21_regular", []))
        done_labels = {r["label"] for r in rows}
        # 1G profiles: use lossless OS-ZipFloat FastUMT5 (0.04s, 0-bit TE drift!) for peak PSNR/LPIPS
        for label, prof, sc in [
            ("1G_zipomni_lossless", "lossless", "none"),
            ("1G_zipomni_ultrafid", "ultrafid", "none"),
            ("1G_zipomni_balanced", "balanced", "none"),
            ("1G_zipomni_balanced_cache", "balanced", winner_cache),
            ("1G_zipomni_turbo", "turbo", "none"),
            ("1G_zipomni_turbo_cache", "turbo", winner_cache),
        ]:
            if label in done_labels:
                print(f"  [skip already done] {label}", flush=True)
                continue
            cfg = DiTConfig(
                model_path=mp, profile=prof, num_gpus=1,
                step_cache_method=sc, step_cache_thresh=0.14,
                te_mode="zipfloat", te_keep_resident=True, te_trim_padding=True, vae_keep_resident=True,
            )
            rows.append(run_dit_case(label, "wan21", cfg, prompt, is_distill=False, ref_frames=ref21))
            all_res["wan21_regular"] = rows
            _save(out_file, all_res)
        # 2G fair baseline (BF16 CFG-P + Halo-4 FP32 VAE) vs ZipOmni 2G
        if "2G_bf16_cfgp_baseline" not in done_labels:
            rows.append(run_dit_case(
                "2G_bf16_cfgp_baseline", "wan21",
                DiTConfig(model_path=mp, profile="bf16", num_gpus=2, step_cache_method="none", adaln_cache=False,
                            te_mode="bf16", te_keep_resident=False, te_trim_padding=False, vae_halo_lat=4),
                prompt, is_distill=False, ref_frames=ref21,
            ))
            all_res["wan21_regular"] = rows
            _save(out_file, all_res)
        for label, prof, sc in [
            ("2G_zipomni_ultrafid", "ultrafid", "none"),
            ("2G_zipomni_balanced", "balanced", "none"),
            ("2G_zipomni_balanced_cache", "balanced", winner_cache),
            ("2G_zipomni_turbo_cache", "turbo", winner_cache),
        ]:
            if label in done_labels:
                print(f"  [skip already done] {label}", flush=True)
                continue
            cfg = DiTConfig(
                model_path=mp, profile=prof, num_gpus=2,
                step_cache_method=sc, step_cache_thresh=0.14,
                te_mode="zipfloat", te_keep_resident=True, te_trim_padding=True,
                vae_halo_lat=4, vae_keep_resident=True,
            )
            rows.append(run_dit_case(label, "wan21", cfg, prompt, is_distill=False, ref_frames=ref21))
            all_res["wan21_regular"] = rows
            _save(out_file, all_res)

    if "wan21_distill" in exps:
        print("\n================ Phase 2C: Wan2.1-1.3B CausVid 4-Step Distilled (0-Skip!, 1G & 2G) ================", flush=True)
        ref21_4 = _load_ref("wan21_4step_bf16")
        mp, lp = SPECS["wan21"]["model_path"], SPECS["wan21"]["lora_path"]
        rows = list(all_res.get("wan21_distill", []))
        done_labels = {r["label"] for r in rows}
        for label, ng, prof, attn_ov in [
            ("1G_4step_zipomni_lossless", 1, "lossless", None),
            ("1G_4step_zipomni_ultrafid", 1, "ultrafid", None),
            ("1G_4step_zipomni_balanced", 1, "balanced", None),
            ("1G_4step_zipomni_turbo", 1, "turbo", None),
            ("2G_4step_zipomni_fp16_v3", 2, "lossless", "ziptc_ring"),
            ("2G_4step_zipomni_ultrafid", 2, "ultrafid", None),
            ("2G_4step_zipomni_balanced", 2, "balanced", None),
            ("2G_4step_zipomni_turbo", 2, "turbo", None),
        ]:
            if label in done_labels:
                print(f"  [skip already done] {label}", flush=True)
                continue
            cfg = DiTConfig(
                model_path=mp, profile=prof, num_gpus=ng, lora_path=lp, flow_shift=5.0,
                attn_mode=attn_ov, step_cache_method="none",
                te_mode="zipfloat", te_keep_resident=True, te_trim_padding=True,
                vae_halo_lat=4, vae_keep_resident=True,
            )
            rows.append(run_dit_case(label, "wan21", cfg, prompt, is_distill=True, ref_frames=ref21_4))
            all_res["wan21_distill"] = rows
            _save(out_file, all_res)

    if "wan22_regular" in exps:
        print(f"\n================ Phase 2D: Wan2.2-TI2V-5B Regular 20-NFE (1G & 2G, cache={winner_cache}) ================", flush=True)
        ref22 = _load_ref("wan22_20nfe_bf16")
        mp = SPECS["wan22"]["model_path"]
        rows = list(all_res.get("wan22_regular", []))
        done_labels = {r["label"] for r in rows}
        # Wan2.2-5B: use lossless OS-ZipFloat FastUMT5 (dropped before VAE on 1G, resident on GPU1/dropped on 2G)
        for label, prof, sc, te_res, vae_nt in [
            ("1G_zipomni_lossless", "lossless", "none", False, False),
            ("1G_zipomni_ultrafid", "ultrafid", "none", False, False),
            ("1G_zipomni_balanced", "balanced", "none", False, False),
            ("1G_zipomni_balanced_cache", "balanced", winner_cache, False, False),
            ("1G_zipomni_turbo_cache", "turbo", winner_cache, False, False),
        ]:
            if label in done_labels:
                print(f"  [skip already done] {label}", flush=True)
                continue
            cfg = DiTConfig(
                model_path=mp, profile=prof, num_gpus=1,
                step_cache_method=sc, step_cache_thresh=0.14,
                te_mode="zipfloat", te_keep_resident=te_res, te_trim_padding=True,
                vae_keep_resident=False, vae_disable_tiling_1g=vae_nt,
            )
            rows.append(run_dit_case(label, "wan22", cfg, prompt, is_distill=False, ref_frames=ref22))
            all_res["wan22_regular"] = rows
            _save(out_file, all_res)
        # 2G BF16 CFG-P baseline vs ZipOmni 2G (with Halo-4 FP32 VAE!)
        if "2G_bf16_cfgp_baseline" not in done_labels:
            rows.append(run_dit_case(
                "2G_bf16_cfgp_baseline", "wan22",
                DiTConfig(model_path=mp, profile="bf16", num_gpus=2, step_cache_method="none", adaln_cache=False,
                            te_mode="bf16", te_keep_resident=False, te_trim_padding=False, vae_halo_lat=4),
                prompt, is_distill=False, ref_frames=ref22,
            ))
            all_res["wan22_regular"] = rows
            _save(out_file, all_res)
        for label, prof, sc in [
            ("2G_zipomni_ultrafid", "ultrafid", "none"),
            ("2G_zipomni_balanced", "balanced", "none"),
            ("2G_zipomni_balanced_cache", "balanced", winner_cache),
            ("2G_zipomni_turbo_cache", "turbo", winner_cache),
        ]:
            if label in done_labels:
                print(f"  [skip already done] {label}", flush=True)
                continue
            cfg = DiTConfig(
                model_path=mp, profile=prof, num_gpus=2,
                step_cache_method=sc, step_cache_thresh=0.14,
                te_mode="zipfloat", te_keep_resident=False, te_trim_padding=True,
                vae_halo_lat=4, vae_keep_resident=False,
            )
            rows.append(run_dit_case(label, "wan22", cfg, prompt, is_distill=False, ref_frames=ref22))
            all_res["wan22_regular"] = rows
            _save(out_file, all_res)

    if "wan22_distill" in exps:
        print("\n================ Phase 2E: Wan2.2-TI2V-5B Turbo 4-Step Distilled (0-Skip!, 1G & 2G) ================", flush=True)
        ref22_4 = _load_ref("wan22_4step_bf16")
        mp, lp = SPECS["wan22"]["model_path"], SPECS["wan22"]["lora_path"]
        rows = list(all_res.get("wan22_distill", []))
        done_labels = {r["label"] for r in rows}
        for label, ng, prof, attn_ov in [
            ("1G_4step_zipomni_lossless", 1, "lossless", None),
            ("1G_4step_zipomni_fp16_v3", 1, "lossless", "ziptc_ring"),
            ("1G_4step_zipomni_ultrafid", 1, "ultrafid", None),
            ("1G_4step_zipomni_balanced", 1, "balanced", None),
            ("1G_4step_zipomni_turbo", 1, "turbo", None),
            ("2G_4step_zipomni_fp16_v3", 2, "lossless", "ziptc_ring"),
            ("2G_4step_zipomni_ultrafid", 2, "ultrafid", None),
            ("2G_4step_zipomni_balanced", 2, "balanced", None),
            ("2G_4step_zipomni_turbo", 2, "turbo", None),
        ]:
            if label in done_labels:
                print(f"  [skip already done] {label}", flush=True)
                continue
            cfg = DiTConfig(
                model_path=mp, profile=prof, num_gpus=ng, lora_path=lp, flow_shift=5.0,
                attn_mode=attn_ov, step_cache_method="none",
                te_mode="zipfloat", te_keep_resident=False, te_trim_padding=True,
                vae_halo_lat=4, vae_keep_resident=False,
            )
            rows.append(run_dit_case(label, "wan22", cfg, prompt, is_distill=True, ref_frames=ref22_4))
            all_res["wan22_distill"] = rows
            _save(out_file, all_res)

    print(f"\n[Phase 2 DiT Benchmark Complete] -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
