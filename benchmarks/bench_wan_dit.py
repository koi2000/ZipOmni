#!/usr/bin/env python
"""Wan2.1-T2V-1.3B Video-DiT benchmark (fixed protocol) for ZipOmni.

Protocol (recorded in every JSON):
  * 480x832, NUM_FRAMES frames (default 81 = Wan2.1's native 5 s @16 fps clip),
    guidance 5.0 (CFG => 2 DiT forwards / step), UniPC flow scheduler from the
    Diffusers repo config, NFE in {20, 50}.
  * Prompts: the three `text_to_video_dit` entries of
    `benchmarks/fixtures/omni_prompts.json` (prompt, negative_prompt, seed are taken
    from the fixture; height/width/frames/NFE are overridden by this protocol).
  * One warm-up generation (NFE=2, same shape) per process, excluded from results.
  * Metrics per run: end-to-end + per-stage latency (TEXT_ENCODER / DIT_GEN /
    VAE_DECODE), per-step latency, peak allocated VRAM per GPU, NVML energy /
    SM clock / power-cap duty (whole run and per stage), frames saved as uint8 npz.
  * Fidelity (``--aggregate``): every non-reference run is compared against the
    ``bf16`` run with identical (prompt, seed, NFE): global PSNR, mean/min frame
    PSNR, mean/min SSIM (skimage, RGB, data_range=255), MAE (uint8 units).
    LPIPS is NOT computed (lpips is not installed in the venv and must not be
    pip-installed there).

Usage (each invocation must be wrapped in the GPU lock):
  flock /tmp/zipomni_gpu.lock python benchmarks/bench_wan_dit.py --mode bf16 --nfe 20
  flock /tmp/zipomni_gpu.lock python benchmarks/bench_wan_dit.py --mode zipomni --nfe 20
  python benchmarks/bench_wan_dit.py --aggregate          # CPU only
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (FIXTURES, RESULTS, StageTimer, Telemetry, peak_vram_gib, reset_peak_vram,  # noqa: E402
                    save_result, save_trace_csv)

OUT_DIR = RESULTS / "wan"
FRAMES_DIR = OUT_DIR / "frames"
HEIGHT, WIDTH, NUM_FRAMES, GUIDANCE = 480, 832, 81, 5.0


def load_prompts(ids: list[str] | None):
    d = json.loads((FIXTURES / "omni_prompts.json").read_text())
    ps = [p for p in d["prompts"] if p.get("category") == "text_to_video_dit"]
    if ids:
        ps = [p for p in ps if p["id"] in ids]
    return ps


def run_tag(mode, nfe, tag, frames, cfgp):
    s = f"{mode}{'_' + tag if tag else ''}{'_cfgp' if cfgp else ''}_f{frames}_nfe{nfe}"
    return s


def bench(args):
    import numpy as np
    import torch
    from zipomni.adapters import dit_video

    out_dir = Path(args.out_dir).resolve() if args.out_dir else OUT_DIR
    frames_dir = out_dir / "frames"
    height, width = args.height, args.width
    model_path = args.model_path or dit_video.DEFAULT_MODEL
    bench_name = args.bench_name or Path(model_path).name.lower().replace("-", "_")

    prompts = load_prompts(args.prompts.split(",") if args.prompts else None)
    assert prompts, "no text_to_video_dit prompts found"
    devices = tuple(range(torch.cuda.device_count()))
    t_load = time.perf_counter()
    ad = dit_video.load(args.mode, "cuda:0", model_path=model_path, cfg_parallel=args.cfg_parallel, flow_shift=args.flow_shift)
    load_s = time.perf_counter() - t_load
    print(f"[load] {load_s:.1f}s model={model_path} applied={ad.applied}", flush=True)
    if args.verify:
        v = ad.verify_against_pipeline(prompts[0]["prompt"], prompts[0]["negative_prompt"], height=height, width=width)
        print(f"[verify vs WanPipeline.__call__] {v}", flush=True)
        save_result(out_dir / f"verify_loop_{args.mode}.json", {"verify_vs_pipeline": v,
                                                                "applied": ad.applied})
    # warm-up (excluded)
    p0 = prompts[0]
    ad.generate(p0["prompt"], p0["negative_prompt"], height, width, args.frames, 2, GUIDANCE, p0["seed"])
    tag = run_tag(args.mode, args.nfe, args.tag, args.frames, args.cfg_parallel)
    frames_dir.mkdir(parents=True, exist_ok=True)
    for p in prompts:
        reset_peak_vram()
        timer = StageTimer(sync=True)
        tel = Telemetry(devices=devices, hz=10.0)
        stage_tel_t = {}
        with tel:
            impl = tel.impl
            tnow = (lambda: impl.now()) if hasattr(impl, "now") else None
            t0 = time.perf_counter()
            res = _generate_with_marks(ad, p, args, timer, tnow, stage_tel_t, height=height, width=width)
            e2e = time.perf_counter() - t0
        vram = peak_vram_gib()
        tsum = tel.result if isinstance(tel.result, dict) else {}
        stage_energy = {}
        if hasattr(tel.impl, "summary") and stage_tel_t:
            for st, (a, b) in stage_tel_t.items():
                try:
                    s = tel.impl.summary(a, b)
                    stage_energy[st] = {"energy_j": s.get("total_energy_j"),
                                        "mean_sm_clock_mhz": s.get("mean_sm_clock_mhz"),
                                        "sw_power_cap_pct": s.get("sw_power_cap_pct"),
                                        "gpus": {g: {k: v.get(k) for k in ("energy_j", "mean_power_w",
                                                                         "mean_sm_clock_mhz", "busy_mean_sm_clock_mhz")}
                                                 for g, v in s.get("gpus", {}).items()}}
                except Exception as e:  # pragma: no cover
                    stage_energy[st] = {"error": repr(e)}
        name = f"{tag}_{p['id']}"
        npz = frames_dir / f"{name}.npz"
        np.savez_compressed(npz, frames=res.frames)
        rows = tel.impl.trace_rows() if hasattr(tel.impl, "trace_rows") else tel.trace()
        csv = save_trace_csv(out_dir / "traces" / f"{name}.csv", rows)
        steps = res.step_s
        payload = {
            "benchmark": bench_name,
            "run": name, "mode": args.mode, "tag": args.tag, "cfg_parallel": args.cfg_parallel,
            "applied": ad.applied,
            "protocol": {"height": height, "width": width, "num_frames": args.frames, "nfe": args.nfe,
                         "guidance_scale": GUIDANCE, "seed": p["seed"], "prompt_id": p["id"],
                         "prompt": p["prompt"], "negative_prompt": p["negative_prompt"],
                         "scheduler": type(ad.pipe.scheduler).__name__,
                         "flow_shift": ad.pipe.scheduler.config.get("flow_shift"),
                         "dit_forwards_per_step": 2 if GUIDANCE > 1 else 1,
                         "model_path": ad.model_path, "transformer_dtype": "bf16",
                         "text_encoder_dtype": "bf16", "vae_dtype": str(ad.vae_dtype),
                         "warmup": "1 generation, NFE=2, same shape, excluded"},
            "latency_s": {"e2e": e2e, **{k: v for k, v in res.stage_s.items()}},
            "step_s": {"per_step": steps, "median": statistics.median(steps), "mean": statistics.fmean(steps),
                       "min": min(steps), "max": max(steps)},
            "dit_seq_len": res.seq_len, "latents_shape": res.latents_shape,
            "peak_vram_alloc_gib": vram,
            "telemetry": {"kind": tel.kind, "summary": tsum, "per_stage": stage_energy,
                          "trace_csv": str(csv) if csv else None},
            "frames_npz": str(npz), "frames_shape": list(res.frames.shape), "load_s": load_s,
        }
        out = save_result(out_dir / f"run_{name}.json", payload)
        print(f"[run] {name}: e2e={e2e:.2f}s te={res.stage_s['TEXT_ENCODER']:.2f} "
              f"dit={res.stage_s['DIT_GEN']:.2f} vae={res.stage_s['VAE_DECODE']:.2f} "
              f"step_med={statistics.median(steps):.3f}s vram={[round(x, 2) for x in vram]} "
              f"E={tsum.get('total_energy_j')} -> {out}", flush=True)


def _generate_with_marks(ad, p, args, timer, tnow, marks, height=HEIGHT, width=WIDTH):
    """Run ad.generate while recording telemetry-clock boundaries of each stage."""
    import torch
    if tnow is None:
        return ad.generate(p["prompt"], p["negative_prompt"], height, width, args.frames, args.nfe, GUIDANCE,
                           p["seed"], timer=timer)

    class _T:
        def __init__(self, inner):
            self.inner = inner

        def stage(self, name):
            from contextlib import contextmanager

            @contextmanager
            def cm():
                torch.cuda.synchronize()
                a = tnow()
                with self.inner.stage(name):
                    yield
                b = tnow()
                marks[name] = (a, b)
            return cm()

    return ad.generate(p["prompt"], p["negative_prompt"], height, width, args.frames, args.nfe, GUIDANCE,
                       p["seed"], timer=_T(timer))


# ------------------------------------------------------------------ fidelity
def fidelity(a, b) -> dict:
    import numpy as np
    from skimage.metrics import structural_similarity
    assert a.shape == b.shape, (a.shape, b.shape)
    af, bf = a.astype(np.float64), b.astype(np.float64)
    d = af - bf
    mse_f = (d ** 2).reshape(d.shape[0], -1).mean(1)
    mse = float(mse_f.mean())
    psnr = lambda m: float("inf") if m == 0 else float(10 * np.log10(255.0 ** 2 / m))  # noqa: E731
    fpsnr = [psnr(m) for m in mse_f]
    ssim = [float(structural_similarity(a[i], b[i], channel_axis=-1, data_range=255)) for i in range(a.shape[0])]
    finite = [x for x in fpsnr if np.isfinite(x)]
    return {"pixel_identical": bool(mse == 0), "global_psnr_db": psnr(mse),
            "mean_frame_psnr_db": float(np.mean(finite)) if finite else float("inf"),
            "min_frame_psnr_db": float(np.min(fpsnr)), "mean_ssim": float(np.mean(ssim)),
            "min_ssim": float(np.min(ssim)), "mae_u8": float(np.abs(d).mean()),
            "max_abs_diff_u8": int(np.abs(d).max()), "lpips": None,
            "lpips_note": "not computed: lpips package not installed in venv (not pip-installed by policy)"}


def aggregate(args):
    import numpy as np
    out_dir = Path(args.out_dir).resolve() if args.out_dir else OUT_DIR
    runs = [json.loads(p.read_text()) for p in sorted(out_dir.glob("run_*.json"))]
    by = {}
    for r in runs:
        pr = r["protocol"]
        key = (r["mode"], r.get("tag") or "", bool(r.get("cfg_parallel")), pr["num_frames"], pr["nfe"])
        by.setdefault(key, {})[pr["prompt_id"]] = r
    fid_rows, table = [], []
    for key, rs in sorted(by.items()):
        mode, tag, cfgp, nf, nfe = key
        ref_1g = by.get(("bf16", "", False, nf, nfe), {})
        ref_same = by.get(("bf16", "", cfgp, nf, nfe), {})
        fids = {}
        for pid, r in rs.items():
            if (mode, tag, cfgp) == ("bf16", "", False):
                continue
            if pid not in ref_1g:
                continue
            a = np.load(r["frames_npz"])["frames"]
            b = np.load(ref_1g[pid]["frames_npz"])["frames"]
            f = fidelity(a, b)
            f.update({"run": r["run"], "ref_run": ref_1g[pid]["run"], "prompt_id": pid})
            fids[pid] = f
            fid_rows.append(f)
        lat = lambda k: [r["latency_s"][k] for r in rs.values()]  # noqa: E731
        row = {"mode": mode, "tag": tag, "cfg_parallel": cfgp, "num_gpus": 2 if cfgp else 1, "num_frames": nf, "nfe": nfe,
               "n_prompts": len(rs), "prompts": sorted(rs),
               "applied": next(iter(rs.values()))["applied"],
               "e2e_s_mean": statistics.fmean(lat("e2e")),
               "text_encoder_s_mean": statistics.fmean(lat("TEXT_ENCODER")),
               "dit_gen_s_mean": statistics.fmean(lat("DIT_GEN")),
               "vae_decode_s_mean": statistics.fmean(lat("VAE_DECODE")),
               "s_per_step_median_mean": statistics.fmean(r["step_s"]["median"] for r in rs.values()),
               "peak_vram_alloc_gib_max": max(max(r["peak_vram_alloc_gib"]) for r in rs.values()),
               "energy_j_mean": _mean_or_none(r["telemetry"]["summary"].get("total_energy_j") for r in rs.values()),
               "mean_sm_clock_mhz_mean": _mean_or_none(r["telemetry"]["summary"].get("mean_sm_clock_mhz")
                                                      for r in rs.values()),
               "busy_sm_clock_mhz_mean": _mean_or_none(r["telemetry"]["summary"].get("busy_mean_sm_clock_mhz")
                                                      for r in rs.values()),
               "sw_power_cap_pct_mean": _mean_or_none(r["telemetry"]["summary"].get("sw_power_cap_pct")
                                                     for r in rs.values()),
               "source_runs": [str(out_dir / f"run_{r['run']}.json") for r in rs.values()]}
        if ref_1g and (mode, tag, cfgp) != ("bf16", "", False) and set(ref_1g) >= set(rs):
            base_e2e = statistics.fmean(ref_1g[pid]["latency_s"]["e2e"] for pid in rs)
            base_dit = statistics.fmean(ref_1g[pid]["latency_s"]["DIT_GEN"] for pid in rs)
            row["speedup_e2e_vs_bf16"] = base_e2e / row["e2e_s_mean"]
            row["speedup_dit_vs_bf16"] = base_dit / row["dit_gen_s_mean"]
        if ref_same and set(ref_same) >= set(rs):
            sb_e2e = statistics.fmean(ref_same[pid]["latency_s"]["e2e"] for pid in rs)
            sb_dit = statistics.fmean(ref_same[pid]["latency_s"]["DIT_GEN"] for pid in rs)
            row["speedup_e2e_vs_same_gpu_bf16"] = sb_e2e / row["e2e_s_mean"]
            row["speedup_dit_vs_same_gpu_bf16"] = sb_dit / row["dit_gen_s_mean"]
            sb_e = _mean_or_none(ref_same[pid]["telemetry"]["summary"].get("total_energy_j") for pid in rs)
            if sb_e and row["energy_j_mean"]:
                row["energy_saving_pct_vs_same_gpu_bf16"] = (1.0 - row["energy_j_mean"] / sb_e) * 100.0
        if fids:
            for k in ("global_psnr_db", "mean_frame_psnr_db", "mean_ssim", "mae_u8"):
                vals = [f[k] for f in fids.values()]
                row[f"fid_{k}_mean"] = float(np.mean(vals))
            row["fid_min_ssim"] = float(min(f["min_ssim"] for f in fids.values()))
            row["fid_pixel_identical_all"] = all(f["pixel_identical"] for f in fids.values())
        table.append(row)
    bench_name = next((r.get("benchmark", "wan_dit") for r in runs), "wan_dit")
    out = save_result(out_dir / "wan_summary.json", {
        "benchmark": bench_name, "reference": "mode=bf16 (same prompt, seed, NFE, frames)",
        "lpips": "not computed (lpips not installed in venv)", "table": table, "fidelity": fid_rows})
    print(f"wrote {out}")
    for r in table:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
               if k not in ("source_runs", "prompts", "applied")})


def _mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bf16", "zipomni"], default="bf16")
    ap.add_argument("--nfe", type=int, default=20)
    ap.add_argument("--frames", type=int, default=NUM_FRAMES)
    ap.add_argument("--height", type=int, default=HEIGHT)
    ap.add_argument("--width", type=int, default=WIDTH)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--bench-name", default="")
    ap.add_argument("--prompts", default="", help="comma-separated prompt ids (default: all T2V prompts)")
    ap.add_argument("--tag", default="", help="extra run label (e.g. 'rep' for a bf16 determinism repeat)")
    ap.add_argument("--cfg-parallel", action="store_true")
    ap.add_argument("--flow-shift", type=float, default=None)
    ap.add_argument("--verify", action="store_true", help="check custom loop == WanPipeline.__call__")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    if args.aggregate:
        aggregate(args)
    else:
        bench(args)


if __name__ == "__main__":
    main()
