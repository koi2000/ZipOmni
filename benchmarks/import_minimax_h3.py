#!/usr/bin/env python
"""Import (copy, never re-run) the verified MiniMax-H3 768p / 20-NFE results.

Source of truth: `/data2/koi/worktrees/ziptc-h3/results/*.json` (+ the main table
of `REPORT_MINIMAX_H3.md` for cross-checking). Every number written to
`results/minimax_h3/minimax_h3_summary.json` is copied verbatim from a source JSON
and carries its provenance: source file path, sha256 of that file, and the JSON
path inside it. Nothing is computed, rounded or extrapolated here (the only
derived artefacts are the `conflicts` / `report_crosscheck` diagnostics, which
are boolean/diff annotations, not paper numbers).

Workload (as stated by the source JSONs / report): MiniMax-H3 FL2VA, 1344x768,
4.46 s = 107 frames, 20 NFE, flow_shift=12, seed=1101, 2x RTX 4090 (P2P=False).

Usage:  python benchmarks/import_minimax_h3.py
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import save_result  # noqa: E402

SRC_ROOT = Path("/data2/koi/worktrees/ziptc-h3")
SRC_RES = SRC_ROOT / "results"
REPORT = SRC_ROOT / "REPORT_MINIMAX_H3.md"
OUT = "minimax_h3/minimax_h3_summary.json"

# Normalised field -> candidate source keys (tried in order) inside one entry.
FIELD_MAP: dict[str, list[str]] = {
    "e2e_s": ["total_s", "perf_total_s", "wall_s", "e2e_s"],
    "text_encoder_s": ["te_s"],
    "denoise_s": ["denoise_s", "den_s"],
    "vae_decode_s": ["vae_s"],
    "median_step_s": ["med_step_s", "median_step_s", "step_s"],
    "min_step_s": ["min_step_s"],
    "n_steps": ["n_steps"],
    "peak_vram_gib": ["vram_gib"],
    "peak_reserved_mb": ["peak_reserved_mb"],
    "peak_allocated_mb": ["peak_allocated_mb"],
    "speedup_e2e_vs_1gpu_bf16": ["wall_x", "speedup_vs_1g", "speedup"],
    "speedup_denoise_vs_1gpu_bf16": ["den_x", "denoise_speedup_vs_1g"],
    "global_psnr_db": ["video.global_psnr_db", "vs_1g_bf16.global_psnr_db", "global_psnr_db", "psnr_db"],
    "mean_frame_psnr_db": ["video.mean_frame_psnr_db", "vs_1g_bf16.mean_frame_psnr_db",
                           "mean_frame_psnr_db", "mean_psnr_db"],
    "min_frame_psnr_db": ["video.min_frame_psnr_db", "vs_1g_bf16.min_frame_psnr_db"],
    "mean_ssim": ["video.mean_ssim", "vs_1g_bf16.mean_ssim", "mean_ssim", "ssim"],
    "min_ssim": ["video.min_ssim", "vs_1g_bf16.min_ssim"],
    "video_mean_abs_diff_u8": ["video.mean_abs_diff", "vs_1g_bf16.mean_abs_diff"],
    "video_max_abs_diff_u8": ["video.max_abs_diff", "vs_1g_bf16.max_abs_diff", "max_diff"],
    "audio_mean_abs_diff": ["audio.mean_abs_diff", "audio_vs_1g.mean_abs_diff", "audio_mae"],
    "bit_exact": ["bit_exact", "video.pixel_identical"],
}

# Canonical configurations. First locator = primary source; the rest are
# alternates used only for the cross-source consistency check.
# Locator = (file, json-path); json-path segments separated by '/', list index as [i].
CONFIGS: list[dict] = [
    dict(id="bf16_exact_1gpu", label="BF16 + FA2 exact (1 GPU, reference)", gpus=1, tier="L0 reference",
         locs=[("prior_baselines.json", "prod768_20nfe_raw"),
               ("p6pp_all_results.json", "multistep_50_20_8/ref20_1gpu_bf16"),
               ("int4_pareto_results.json", "baselines/bf16_exact_1gpu")]),
    dict(id="zipfloat_L0_offload_1gpu", label="ZipFloat L0 lossless offload (1 GPU)", gpus=1, tier="L0 lossless",
         locs=[("prior_baselines.json", "prod768_20nfe_zipfloat_L0")]),
    dict(id="cachedit_rdt004_1gpu", label="Cache-DiT RDT=0.04 (1 GPU)", gpus=1, tier="prior baseline",
         locs=[("prior_baselines.json", "cachedit_generic_20nfe")]),
    dict(id="sageattn_1_0_6_1gpu", label="SageAttention 1.0.6 (1 GPU)", gpus=1, tier="prior baseline",
         locs=[("prior_baselines.json", "sage_20nfe"),
               ("int4_pareto_results.json", "baselines/sageattn_1_0_6_1gpu")]),
    dict(id="cachedit_rdt040_1gpu", label="Cache-DiT RDT=0.40 (1 GPU)", gpus=1, tier="prior baseline",
         locs=[("prior_baselines.json", "cachedit_tuned_20nfe"),
               ("int4_pareto_results.json", "baselines/cachedit_rdt040_1gpu")]),
    dict(id="P1_2gpu_zippipe_shm_L0", label="P1: ZipPipe-SHM L0 exact (2 GPU)", gpus=2, tier="L0 lossless",
         locs=[("prod768_20nfe_all.json", "P1_2G_L0_ZipPipe_SHM"),
               ("lossless_pareto_results.json", "prod768_20nfe_2gpu_L0_zippipe_shm")]),
    dict(id="P2_1gpu_ziptc_topk64_fa2", label="P2: ZipTC-TopK64 + FA2 (1 GPU)", gpus=1, tier="L1",
         locs=[("prod768_20nfe_all.json", "P2_1G_ZipTC_TopK64_FA2")]),
    dict(id="P4_1gpu_ziptc_topk64_v3_anchor6", label="P4: ZipTC-TopK64 + V3 anchor=6 (1 GPU)", gpus=1, tier="L1",
         locs=[("prod768_20nfe_all.json", "P4_1G_ZipTC_TopK64_V3_Anchor6")]),
    dict(id="P3_1gpu_ziptc_topk64_v3_full", label="P3: ZipTC-TopK64 + V3 full (1 GPU)", gpus=1, tier="L1",
         locs=[("prod768_20nfe_all.json", "P3_1G_ZipTC_TopK64_V3_Full")]),
    dict(id="P5_2gpu_zippipe_topk64_fa2", label="P5: ZipPipe-SHM + TopK64 + FA2 (2 GPU)", gpus=2, tier="L1",
         locs=[("prod768_20nfe_all.json", "P5_2G_ZipPipe_TopK64_FA2")]),
    dict(id="P7_2gpu_zippipe_ringv3_anchor6", label="P7: ZipPipe-SHM + RingV3 anchor=6 (2 GPU)", gpus=2, tier="L1",
         locs=[("prod768_20nfe_all.json", "P7_2G_ZipPipe_RingV3_Anchor6")]),
    dict(id="P6_2gpu_zippipe_ringv3_gsk", label="P6: ZipPipe-SHM + RingV3-GSK (2 GPU)", gpus=2, tier="L1",
         locs=[("prod768_20nfe_all.json", "P6_2G_ZipPipe_RingV3_GSK_Full"),
               ("p6pp_all_results.json", "20nfe_production/P6_baseline")]),
    dict(id="P6pp_highfid_2gpu", label="P6++ High-Fid (opt5b, INT8, 2 GPU)", gpus=2, tier="L1",
         locs=[("p6pp_all_results.json", "20nfe_production/prod20_opt5b_high_fidelity"),
               ("p6pp_all_results.json", "multistep_50_20_8/p6pp_20nfe_high_fid"),
               ("int4_pareto_results.json", "baselines/p6pp_highfid_int8_2gpu")]),
    dict(id="P6pp_maxspeed_2gpu", label="P6++ MaxSpeed (winner, INT8, 2 GPU)", gpus=2, tier="L1",
         locs=[("p6pp_all_results.json", "20nfe_production/prod20_p6pp_winner"),
               ("p6pp_all_results.json", "multistep_50_20_8/p6pp_20nfe_winner"),
               ("lossless_pareto_results.json", "prod20_p6pp_winner"),
               ("int4_pareto_results.json", "baselines/p6pp_maxspeed_int8_2gpu")]),
]

# Additional 768p/20-NFE runs, imported generically (all entries, primary only).
EXTRA_GROUPS: list[tuple[str, str, str]] = [
    # (file, container json-path, key filter regex)
    ("p6pp_all_results.json", "20nfe_production", r".*"),
    ("lossless_pareto_results.json", "", r"^(prod768_20nfe|prod20_)"),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_cache: dict[str, object] = {}
_sha: dict[str, str] = {}


def load(fname: str):
    if fname not in _cache:
        p = SRC_RES / fname
        _cache[fname] = json.loads(p.read_text())
        _sha[fname] = sha256(p)
    return _cache[fname]


def walk(obj, path: str):
    if not path:
        return obj
    for seg in path.split("/"):
        m = re.fullmatch(r"(.*)\[(\d+)\]", seg)
        if m:
            obj = obj[m.group(1)] if m.group(1) else obj
            obj = obj[int(m.group(2))]
        else:
            obj = obj[seg]
    return obj


def get_dotted(entry: dict, key: str):
    cur = entry
    for k in key.split("."):
        if not isinstance(cur, dict) or k not in cur or cur[k] is None:
            return None, None
        cur = cur[k]
    return cur, key


def num_record(value, fname: str, jpath: str) -> dict:
    rec = {"source_file": str(SRC_RES / fname), "sha256": _sha[fname], "json_path": jpath}
    if isinstance(value, bool):
        rec["value"] = value
    elif isinstance(value, (int, float)) and not math.isfinite(value):
        rec["value"] = None
        rec["nonfinite"] = "Infinity" if value > 0 else ("-Infinity" if value < 0 else "NaN")
    else:
        rec["value"] = value
    return rec


def normalise(fname: str, entry_path: str) -> dict:
    entry = walk(load(fname), entry_path)
    out = {}
    for field, keys in FIELD_MAP.items():
        for k in keys:
            v, used = get_dotted(entry, k)
            if v is None or isinstance(v, (dict, list, str)):
                continue
            out[field] = num_record(v, fname, f"{entry_path}/{used.replace('.', '/')}")
            break
    return out


def _close(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if a is None or b is None:
        return a is b
    # Sources round differently (e.g. 370.41 vs 370.410); tolerate rounding to 2 dp.
    return abs(a - b) <= max(0.0051, 1e-4 * abs(a))


def parse_report_table() -> tuple[list[str], list[str]]:
    lines = REPORT.read_text().splitlines()
    rows, header = [], []
    in_sec = False
    for ln in lines:
        if ln.startswith("## 2."):
            in_sec = True
            continue
        if in_sec and ln.startswith("## "):
            break
        if in_sec and ln.startswith("|"):
            if not header:
                header = [c.strip() for c in ln.strip("|").split("|")]
            elif not set(ln.replace("|", "").strip()) <= set("-: "):
                rows.append(ln)
    return header, rows


def main():
    report_text = REPORT.read_text()
    report_sha = sha256(REPORT)
    configs_out, conflicts = [], []
    for cfg in CONFIGS:
        f0, p0 = cfg["locs"][0]
        metrics = normalise(f0, p0)
        alternates = []
        for f, p in cfg["locs"][1:]:
            alt = normalise(f, p)
            alternates.append({"source_file": str(SRC_RES / f), "sha256": _sha[f], "json_path": p})
            for field, rec in alt.items():
                if field in metrics and not _close(metrics[field]["value"], rec["value"]):
                    conflicts.append({"config": cfg["id"], "field": field,
                                      "primary": metrics[field], "alternate": rec})
                elif field not in metrics:
                    # Fill a field missing from the primary source from an alternate
                    # (still a verbatim copy with its own provenance).
                    metrics[field] = rec
        # Cross-check vs the report table text: does the 2-dp e2e value appear?
        xc = {}
        for field in ("e2e_s", "denoise_s", "median_step_s"):
            if field in metrics and isinstance(metrics[field]["value"], (int, float)):
                s = f"{metrics[field]['value']:.2f} s"
                xc[field] = {"string": s, "found_in_report": s in report_text}
        configs_out.append({"id": cfg["id"], "label": cfg["label"], "gpus": cfg["gpus"], "tier": cfg["tier"],
                            "metrics": metrics, "alternate_sources": alternates, "report_crosscheck": xc})

    # INT4 Pareto runs (list in int4_pareto_results.json)
    int4 = load("int4_pareto_results.json")
    int4_out = []
    for i, run in enumerate(int4["int4_runs"]):
        p = f"int4_runs[{i}]"
        m = normalise("int4_pareto_results.json", p)
        int4_out.append({"id": run["name"], "tier": run.get("tier"), "gpus": 2, "metrics": m})

    extras = []
    for fname, cpath, rx in EXTRA_GROUPS:
        cont = walk(load(fname), cpath)
        for k in cont:
            if re.search(rx, k) and isinstance(cont[k], dict):
                ep = f"{cpath}/{k}" if cpath else k
                extras.append({"id": k, "metrics": normalise(fname, ep),
                               "source_file": str(SRC_RES / fname)})

    header, rows = parse_report_table()
    payload = {
        "description": "MiniMax-H3 FL2VA 768p/20-NFE results imported verbatim (not re-run) from ziptc-h3.",
        "workload": {
            "model": "MiniMax-H3 FL2VA (Qwen3-VL-32B text encoder + 50-layer 33B DiT + video/audio VAE)",
            "resolution": "1344x768", "frames": 107, "duration_s": 4.46, "nfe": 20,
            "flow_shift": 12, "seed": 1101, "hardware": int4.get("hardware"),
            "benchmark_string_from_source": int4.get("benchmark"),
            "workload_provenance": {"source_file": str(SRC_RES / "int4_pareto_results.json"),
                                    "sha256": _sha["int4_pareto_results.json"],
                                    "json_path": "benchmark"},
            "fidelity_reference": "1-GPU BF16 exact run (same seed); metrics as computed by ziptc-h3 scripts",
        },
        "sources": {str(SRC_RES / f): s for f, s in sorted(_sha.items())} | {str(REPORT): report_sha},
        "configs": configs_out,
        "int4_pareto_runs": int4_out,
        "extra_768p_20nfe_runs": extras,
        "conflicts": conflicts,
        "report_main_table": {"source_file": str(REPORT), "sha256": report_sha,
                              "section": "## 2. 完整生产级 768p / 20-NFE 端到端实验主表",
                              "header": header, "rows_raw_markdown": rows,
                              "note": "Raw text only, for cross-checking; numeric values above come from JSON."},
        "notes": [
            "No numbers re-measured. nonfinite=Infinity marks PSNR of bit-identical outputs.",
            "peak_vram for the 1-GPU BF16 reference is not present in any source JSON and is therefore omitted "
            "(the report states '~21.7 GiB' in prose/table only).",
        ],
    }
    out = save_result(OUT, payload, meta_extra={"script": "benchmarks/import_minimax_h3.py", "kind": "import"})
    print(f"wrote {out}: {len(configs_out)} configs, {len(int4_out)} int4 runs, {len(extras)} extras, "
          f"{len(conflicts)} conflicts")
    for c in configs_out:
        m = c["metrics"]
        g = lambda k: (m[k]["value"] if k in m else None)  # noqa: E731
        print(f"  {c['id']:36s} e2e={g('e2e_s')} den={g('denoise_s')} step={g('median_step_s')} "
              f"psnr={g('global_psnr_db')} ssim={g('mean_ssim')} xc={all(v['found_in_report'] for v in c['report_crosscheck'].values())}")
    for cf in conflicts:
        print("  CONFLICT", cf["config"], cf["field"], cf["primary"]["value"], "vs", cf["alternate"]["value"],
              cf["alternate"]["source_file"].split("/")[-1], cf["alternate"]["json_path"])


if __name__ == "__main__":
    main()
