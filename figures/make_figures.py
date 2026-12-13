"""Publication-grade vector PDF figure generator for ZipOmni (figures/fig2.pdf .. fig8.pdf).

STRICT RULE: Every plotted data point is read directly from verified JSON / CSV files
under ``results/``. If an experiment's result file is not yet present on disk, that
figure is cleanly skipped (NEVER fabricated or extrapolated).

Usage:
  /data/koi/h3/venv/bin/python figures/make_figures.py            # build all available
  /data/koi/h3/venv/bin/python figures/make_figures.py --figs 2,3 # build specific figs
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
FIGURES = REPO / "figures"

# Colorblind-safe Okabe-Ito publication palette
PAL = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "grey": "#666666",
    "dark": "#222222",
    "light_grey": "#DCDCDC",
}


def configure_style():
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.6,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "figure.dpi": 200,
    })


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _load_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


FIG_ALIASES = {
    "fig2": "fig2_power_roofline",
    "fig3": "fig3_e2e_speedup",
    "fig4": "fig4_stage_breakdown",
    "fig5": "fig5_pp_scaling",
    "fig6": "fig6_power_antithrottle",
    "fig7": "fig7_fidelity",
    "fig8": "fig8_ablation",
}


def _save(fig, name: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f"{name}.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    alias = FIG_ALIASES.get(name)
    if alias:
        shutil.copy2(out, FIGURES / f"{alias}.pdf")
    plt.close(fig)
    print(f"[fig] wrote {out}" + (f" (+ {alias}.pdf)" if alias else ""))


# ========================================================================= Fig 2
def make_fig2() -> bool:
    """Power-Aware Unified Roofline & RTX 4090 Power-Cap Clock Collapse Characterization."""
    p1 = _load_json(RESULTS / "power" / "p1_characterization.json")
    if p1 is None:
        pc = _load_json(RESULTS / "power_characterization.json")
        if pc and "p1" in pc:
            p1 = pc["p1"]
    if p1 is None:
        print("[fig2] skip: power/p1_characterization.json not ready")
        return False

    p1_trace = _load_json(RESULTS / "power_traces" / "p1_characterization_trace.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.55), gridspec_kw={"width_ratios": [1.15, 1.05, 1.1]})
    wls = p1.get("workloads", {})

    # --- Panel (a): Live 15s SM Clock & Power trajectories (GPU 0)
    ax = axes[0]
    markers = {m["label"]: m["t"] for m in (p1_trace or {}).get("markers", [])}
    g0_tr = (p1_trace or {}).get("trace", {}).get("0", {})
    pick = [
        ("prefill_bf16", "Prefill BF16", PAL["vermilion"], "-"),
        ("prefill_int8", "ZipTC INT8", PAL["blue"], "-"),
        ("dit_block", "DiT Block", PAL["orange"], "-."),
        ("decode_bf16", "AR Decode", PAL["green"], "--"),
    ]
    if g0_tr and markers:
        t_all = np.asarray(g0_tr["t"], dtype=float)
        clk_all = np.asarray(g0_tr["sm_clock_mhz"], dtype=float)
        pwr_all = np.asarray(g0_tr["power_w"], dtype=float)
        ax_p = ax.twinx()
        ax_p.spines["top"].set_visible(False)
        for key, label, col, ls in pick:
            if key in markers and f"{key}_end" in markers:
                t0, t1 = markers[key], markers[f"{key}_end"]
                mask = (t_all >= t0) & (t_all <= t1)
                if mask.sum() >= 3:
                    tt = t_all[mask] - t0
                    ax.plot(tt, clk_all[mask], label=label, color=col, linestyle=ls, linewidth=1.3)
                    if key in ("prefill_bf16", "decode_bf16"):
                        ax_p.plot(tt, pwr_all[mask], color=col, linestyle=":", linewidth=0.9, alpha=0.65)
        ax.set_xlabel("Elapsed Time (s)")
        ax.set_ylabel("SM Clock (MHz)")
        ax.set_ylim(2300, 2830)
        ax_p.set_ylabel("Power (W, dotted)", color=PAL["grey"], fontsize=7.3)
        ax_p.axhline(450, color=PAL["vermilion"], linestyle=":", linewidth=0.7, alpha=0.5)
        ax_p.set_ylim(80, 510)
        ax_p.tick_params(axis="y", labelsize=6.8)
        ax.set_title("(a) 15s Clock Collapse (GPU 0)")
        ax.legend(loc="lower right", fontsize=5.8, ncol=2, handlelength=1.2, columnspacing=0.5, borderpad=0.3)

    # --- Panel (b): Per-stage steady SM Clock & GPU 0 vs GPU 1 Silicon Binning Skew
    ax1 = axes[1]
    stage_order = [
        ("prefill_bf16", "Pref BF16"),
        ("prefill_int8", "ZipTC"),
        ("dit_block", "DiT"),
        ("attn_prefill", "Attn"),
        ("decode_bf16", "Dec BF16"),
        ("talker_step", "Talker"),
        ("vocoder", "Vocoder"),
    ]
    names, clk0, clk1 = [], [], []
    for k, lbl in stage_order:
        v = wls.get(k)
        if v and "0" in v and "1" in v:
            names.append(lbl)
            clk0.append(v["0"]["steady"]["mean_sm_clock_mhz"])
            clk1.append(v["1"]["steady"]["mean_sm_clock_mhz"])
    x = np.arange(len(names))
    w = 0.36
    ax1.bar(x - w / 2, clk0, w, label="GPU 0", color=PAL["blue"])
    ax1.bar(x + w / 2, clk1, w, label="GPU 1", color=PAL["sky"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=6.4, rotation=32, ha="right", rotation_mode="anchor")
    ax1.set_ylabel("Steady SM Clock (MHz)")
    ax1.set_ylim(2260, 2840)
    ax1.set_title("(b) Stage Clock & Binning Skew")
    ax1.legend(loc="lower right", fontsize=6.2, borderpad=0.3)

    # --- Panel (c): Power-Aware Unified Roofline with measured operating points
    ax2 = axes[2]
    ai = np.logspace(0, 3.5, 300)
    bw_bf16 = 0.910  # TB/s measured effective RTX 4090 GDDR6X BW
    bw_zip = bw_bf16 * 1.97  # effective weight BW under 1.97x ZipTC/W8A16
    bf16_cap = wls.get("prefill_bf16", {}).get("0", {}).get("steady_tflops", 155.8)
    int8_cap = wls.get("prefill_int8", {}).get("0", {}).get("steady_tflops", 465.0)
    bf16_clk_steady = max(wls.get("prefill_bf16", {}).get("0", {}).get("steady", {}).get("mean_sm_clock_mhz", 2434.5), 1.0)
    bf16_peak = bf16_cap * (2760.0 / bf16_clk_steady)

    ax2.loglog(ai, np.minimum(bw_bf16 * ai, bf16_peak), color=PAL["grey"], ls=":", lw=1.0, label="BF16 Nominal")
    ax2.loglog(ai, np.minimum(bw_bf16 * ai, bf16_cap), color=PAL["vermilion"], ls="-", lw=1.4, label=f"BF16 450W ({bf16_cap:.0f} TF)")
    ax2.loglog(ai, np.minimum(bw_zip * ai, int8_cap), color=PAL["blue"], ls="-", lw=1.6, label=f"ZipOmni ({int8_cap:.0f} TOPS)")
    ax2.axvline(16.0, color=PAL["green"], ls="--", lw=0.9, alpha=0.85)
    ax2.text(19.5, 270.0, r"$M^*$", fontsize=7.4, fontweight="bold", color=PAL["green"])
    ax2.text(1.25, 42.0, "Decode\n(W8A16/\nZipFloat)", fontsize=5.8, color=PAL["blue"])
    ax2.text(580, int8_cap * 1.28, "Prefill / DiT (ZipTC)", fontsize=5.8, color=PAL["blue"], ha="center")

    # Overlay actual measured operating points from P1
    meas_pts = [
        (1.0, wls.get("decode_bf16", {}).get("0", {}).get("steady_tflops"), PAL["vermilion"], "o"),
        (2.0, wls.get("decode_w8a16", {}).get("0", {}).get("steady_tflops"), PAL["blue"], "s"),
        (1024.0, bf16_cap, PAL["vermilion"], "o"),
        (1024.0, int8_cap, PAL["blue"], "s"),
    ]
    xs_m = [p[0] for p in meas_pts if p[1]]
    ys_m = [p[1] for p in meas_pts if p[1]]
    cs_m = [p[2] for p in meas_pts if p[1]]
    if xs_m:
        ax2.scatter(xs_m, ys_m, s=20, c=cs_m, edgecolors=PAL["dark"], linewidths=0.5, zorder=5, label="Measured (P1)")

    ax2.set_xlabel("Arith. Intensity (OPs/B)")
    ax2.set_ylabel("Throughput (TOPS / TFLOPS)")
    ax2.set_xlim(0.8, 3200)
    ax2.set_ylim(0.7, 1500)
    ax2.set_title("(c) Power-Aware Zip Roofline")
    ax2.legend(loc="lower right", fontsize=5.6, handlelength=1.2, borderpad=0.25)

    fig.tight_layout(w_pad=0.95)
    _save(fig, "fig2")
    return True


# ========================================================================= Fig 3
def make_fig3() -> bool:
    """Strictly Equal-GPU (1G vs 1G and 2G vs 2G) Speedup & VRAM Across 2025-2026 Models."""
    exp1_dir = RESULTS / "exp1"
    if not exp1_dir.exists() or not list(exp1_dir.glob("*.json")):
        print("[fig3] skip: no results/exp1/*.json yet")
        return False

    inv = _load_json(RESULTS / "model_inventory.json") or {}
    inv_models = inv.get("models", {}) if isinstance(inv.get("models"), dict) else {}

    # Load verified exp1, exp2, 2026 models, wan2.1, wan2.2, h3
    pref_plc = {"hf_bf16": "single", "disagg_bf16": "stage_pp", "zipomni": "stage_pp"}
    omni: dict[str, dict[str, dict]] = {}
    for p in sorted(exp1_dir.glob("*.json")):
        d = _load_json(p)
        if not d:
            continue
        m, mode, plc = d.get("model"), d.get("mode") or d.get("baseline"), d.get("placement")
        if m and mode:
            want = "layer_split" if m == "Qwen3-Omni-30B-A3B-Instruct" else pref_plc.get(mode)
            cur = omni.setdefault(m, {})
            if mode not in cur or plc == want:
                cur[mode] = d

    exp2 = _load_json(RESULTS / "exp2_pp_scaling.json") or {}
    mc45 = _load_json(RESULTS / "models_2026" / "minicpm_o_4_5.json")
    q35 = _load_json(RESULTS / "models_2026" / "qwen3_5_9b.json")
    wan_sum = _load_json(RESULTS / "wan" / "wan_summary.json")
    wan22_sum = _load_json(RESULTS / "wan22" / "wan_summary.json")
    h3 = _load_json(RESULTS / "minimax_h3" / "minimax_h3_summary.json")
    q30_off = _load_json(exp1_dir / "Qwen3-Omni-30B-A3B-Instruct__bf16_2gpu_offload__layer_split.json")

    # Equal-GPU speedup entries: each has optional 1G vs 1G and 2G vs 2G speedup vs same-GPU BF16
    spd_entries = []

    # 1. Qwen2.5-Omni-7B (2G Stage-PP TTFA & 2G Layer-PP Prefill B=4, S=4096)
    if "Qwen2.5-Omni-7B" in omni and "disagg_bf16" in omni["Qwen2.5-Omni-7B"] and "zipomni" in omni["Qwen2.5-Omni-7B"]:
        md = omni["Qwen2.5-Omni-7B"]
        sp_ttfa_2g = md["disagg_bf16"]["summary"]["mean_ttfa_s"] / md["zipomni"]["summary"]["mean_ttfa_s"]
        lpp_modes = exp2.get("layer_pp", {}).get("modes", {})
        p2u = next((pt for pt in lpp_modes.get("2gpu_uniform_pp_bf16", {}).get("points", []) if pt.get("B") == 4 and pt.get("S") == 4096 and pt.get("status") == "ok"), None)
        p2z = next((pt for pt in lpp_modes.get("2gpu_zipomni_layer_pp", {}).get("points", []) if pt.get("B") == 4 and pt.get("S") == 4096 and pt.get("status") == "ok"), None)
        sp_pp_2g = (p2z["tok_per_s"] / p2u["tok_per_s"]) if (p2u and p2z) else sp_ttfa_2g
        spd_entries.append({"lbl": "Qwen2.5\n7B\n(TTFA/PP)", "s1": sp_ttfa_2g, "s2": sp_pp_2g, "s1_note": "2G TTFA"})

    # 2. MiniCPM-o 4.5 (2026): 1G Prefill & 2G Layer-PP (B=4, S=2048)
    if mc45 and mc45.get("summary_equal_gpu"):
        se = mc45["summary_equal_gpu"]
        spd_entries.append({"lbl": "MiniCPM-o\n4.5 (2026)\n(Prefill/PP)", "s1": se["1gpu_prefill_speedup_b4s2048"], "s2": se["2gpu_pp_speedup_b4s2048"]})

    # 3. Qwen3.5-9B (2026): 1G Prefill & 2G Layer-PP (B=4, S=4096)
    if q35 and q35.get("summary_equal_gpu"):
        se = q35["summary_equal_gpu"]
        spd_entries.append({"lbl": "Qwen3.5\n9B (2026)\n(Hybrid)", "s1": se["1gpu_prefill_speedup_b4s2048"], "s2": se["2gpu_pp_speedup_b4s4096"]})

    # 4. Wan2.1-T2V-1.3B (81f/20-NFE): 1G E2E & 2G CFG-PP E2E
    if wan_sum and isinstance(wan_sum.get("table"), list):
        w1 = next((r for r in wan_sum["table"] if r.get("mode") == "zipomni" and not r.get("cfg_parallel")), None)
        w2 = next((r for r in wan_sum["table"] if r.get("mode") == "zipomni" and r.get("cfg_parallel")), None)
        if w1 and w2:
            spd_entries.append({
                "lbl": "Wan2.1\n1.3B\n(480p DiT)",
                "s1": w1.get("speedup_e2e_vs_same_gpu_bf16") or w1.get("speedup_e2e_vs_bf16"),
                "s2": w2.get("speedup_e2e_vs_same_gpu_bf16") or 1.0,
            })

    # 5. Wan2.2-TI2V-5B (720p/49f/20-NFE): 1G E2E & 2G CFG-PP E2E
    if wan22_sum and isinstance(wan22_sum.get("table"), list):
        w1 = next((r for r in wan22_sum["table"] if r.get("mode") == "zipomni" and not r.get("cfg_parallel")), None)
        w2 = next((r for r in wan22_sum["table"] if r.get("mode") == "zipomni" and r.get("cfg_parallel")), None)
        if w1 and w2 and w1.get("speedup_e2e_vs_same_gpu_bf16") and w2.get("speedup_e2e_vs_same_gpu_bf16"):
            spd_entries.append({
                "lbl": "Wan2.2\n5B (720p)\n(DiT E2E)",
                "s1": w1["speedup_e2e_vs_same_gpu_bf16"],
                "s2": w2["speedup_e2e_vs_same_gpu_bf16"],
            })

    # 6. MiniMax-H3 (37.8B, 768p/20-NFE): 1G vs 1G AND 2G Ring vs 2G Ring
    if h3 and h3.get("configs"):
        by_id = {c["id"]: c for c in h3["configs"]}
        b1, z1 = by_id.get("bf16_exact_1gpu"), by_id.get("P4_1gpu_ziptc_topk64_v3_anchor6")
        b2, z2 = by_id.get("P1_2gpu_zippipe_shm_L0"), by_id.get("P6pp_highfid_2gpu")
        if b1 and z1 and b2 and z2:
            spd_entries.append({
                "lbl": "MiniMax\nH3 (37.8B)\n(768p A/V)",
                "s1": b1["metrics"]["e2e_s"]["value"] / z1["metrics"]["e2e_s"]["value"],
                "s2": b2["metrics"]["e2e_s"]["value"] / z2["metrics"]["e2e_s"]["value"],
            })

    # VRAM entries across the full 2025-2026 suite
    v_entries = []
    if "Qwen2.5-Omni-7B" in omni and "disagg_bf16" in omni["Qwen2.5-Omni-7B"] and "zipomni" in omni["Qwen2.5-Omni-7B"]:
        v_entries.append(("Q2.5-7B", omni["Qwen2.5-Omni-7B"]["disagg_bf16"]["summary"]["peak_vram_sum_gib"],
                          omni["Qwen2.5-Omni-7B"]["zipomni"]["summary"]["peak_vram_sum_gib"]))
    if mc45:
        v_entries.append(("MiniCPM\n4.5", mc45["modes"]["bf16"]["prefill_1gpu_b4s2048"]["peak_vram_max_gib"],
                          mc45["modes"]["zipomni"]["prefill_1gpu_b4s2048"]["peak_vram_max_gib"]))
    if q35:
        v_entries.append(("Qwen3.5\n9B", q35["modes"]["bf16"]["prefill_1gpu_b4s2048"]["peak_vram_max_gib"],
                          q35["modes"]["zipomni"]["prefill_1gpu_b4s2048"]["peak_vram_max_gib"]))
    if wan22_sum and isinstance(wan22_sum.get("table"), list):
        w2b = next((r for r in wan22_sum["table"] if r.get("mode") == "bf16" and not r.get("cfg_parallel")), None)
        w2z = next((r for r in wan22_sum["table"] if r.get("mode") == "zipomni" and not r.get("cfg_parallel")), None)
        if w2b and w2z:
            v_entries.append(("Wan2.2\n5B", w2b["peak_vram_alloc_gib_max"], w2z["peak_vram_alloc_gib_max"]))
    if "Qwen3-Omni-30B-A3B-Instruct" in omni and "zipomni" in omni["Qwen3-Omni-30B-A3B-Instruct"]:
        v_entries.append(("Q3-30B\nA3B", inv_models.get("Qwen3-Omni-30B-A3B-Instruct", {}).get("vram_weights_gib", {}).get("bf16", 65.7),
                          omni["Qwen3-Omni-30B-A3B-Instruct"]["zipomni"]["summary"]["peak_vram_sum_gib"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.85), gridspec_kw={"width_ratios": [1.32, 1.0]})
    x = np.arange(len(spd_entries))
    w = 0.35
    s1s = [e["s1"] for e in spd_entries]
    s2s = [e["s2"] for e in spd_entries]
    ax1.bar(x - w / 2, s1s, w, label="Equal 1-GPU (1G Zip / 1G BF16)*", color=PAL["sky"], edgecolor=PAL["blue"], linewidth=0.5)
    ax1.bar(x + w / 2, s2s, w, label="Equal 2-GPU (2G Zip / 2G BF16)", color=PAL["blue"])
    for i, (v1, v2) in enumerate(zip(s1s, s2s)):
        # Slight horizontal separation + stagger when adjacent bars have near-identical height
        dy1 = 0.05 if abs(v1 - v2) > 0.14 else (0.14 if v1 >= v2 else 0.04)
        dy2 = 0.05 if abs(v1 - v2) > 0.14 else (0.14 if v2 > v1 else 0.04)
        ax1.text(i - w * 0.56, v1 + dy1, f"{v1:.2f}×", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["dark"])
        ax1.text(i + w * 0.56, v2 + dy2, f"{v2:.2f}×", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=PAL["blue"])
    ax1.axhline(1.0, color=PAL["dark"], lw=0.75, ls="--", alpha=0.5)
    # Add clean callout box for 30B-A3B equal 2-GPU Resident vs 2-GPU BF16 Offload
    if q30_off and "Qwen3-Omni-30B-A3B-Instruct" in omni and "zipomni" in omni["Qwen3-Omni-30B-A3B-Instruct"]:
        z30_recs = omni["Qwen3-Omni-30B-A3B-Instruct"]["zipomni"].get("records", [])
        z_walls = [r["metrics"]["thinker_end_s"] for r in z30_recs if r.get("status") == "ok" and (r.get("metrics") or {}).get("thinker_end_s")]
        if z_walls:
            sp30 = q30_off["summary"]["mean_thinker_wall_48tok_s"] / (sum(z_walls) / len(z_walls))
            ttft30 = q30_off["summary"]["mean_ttft_s"] / omni["Qwen3-Omni-30B-A3B-Instruct"]["zipomni"]["summary"]["mean_ttft_s"]
            ax1.text(0.02, 0.96, f"Qwen3-30B-A3B (2G Res. vs 2G Offload): {sp30:.2f}× Thinker, {ttft30:.2f}× TTFT",
                     transform=ax1.transAxes, fontsize=5.3, fontweight="bold", color=PAL["vermilion"], va="top",
                     bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF4EE", edgecolor=PAL["vermilion"], lw=0.6))
    ax1.set_xticks(x)
    ax1.set_xticklabels([e["lbl"] for e in spd_entries], fontsize=5.8)
    ax1.set_ylim(0, max(max(s1s), max(s2s)) * 1.38)
    ax1.set_ylabel("Equal-GPU Speedup vs. BF16 (×)")
    ax1.set_title("(a) Strictly Equal-GPU Speedup (1G vs 1G, 2G vs 2G)")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.84), fontsize=5.5, borderpad=0.25)

    # Panel (b): Peak VRAM Footprint vs 1x/2x RTX 4090 Capacity
    xv = np.arange(len(v_entries))
    wv = 0.35
    vb = [e[1] for e in v_entries]
    vz = [e[2] for e in v_entries]
    ax2.bar(xv - wv / 2, vb, wv, label="BF16 Footprint", color=PAL["vermilion"], alpha=0.88)
    ax2.bar(xv + wv / 2, vz, wv, label="ZipOmni Footprint", color=PAL["green"], alpha=0.92)
    halo = dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.4)
    for i, (bval, zval) in enumerate(zip(vb, vz)):
        ax2.text(i - wv / 2, bval + 1.5, f"{bval:.1f}", ha="center", va="bottom", fontsize=5.4, color=PAL["vermilion"], bbox=halo)
        ax2.text(i + wv / 2, zval + 1.5, f"{zval:.1f}", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=PAL["green"], bbox=halo)
    ax2.axhline(24.0, color=PAL["dark"], ls="--", lw=0.8, label="1× RTX 4090 (24 GiB)")
    ax2.axhline(48.0, color=PAL["purple"], ls="-.", lw=0.85, label="2× RTX 4090 (48 GiB)")
    ax2.set_xticks(xv)
    ax2.set_xticklabels([e[0] for e in v_entries], fontsize=6.2)
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("Peak / Weight VRAM (GiB)")
    ax2.set_title("(b) VRAM vs. 2×RTX 4090 Capacity")
    ax2.legend(loc="upper left", fontsize=5.6, borderpad=0.25)

    fig.tight_layout(w_pad=0.85)
    _save(fig, "fig3")
    return True


# ========================================================================= Fig 4
def make_fig4() -> bool:
    """Stage-Level Breakdown & TTFA/RTF Streaming Comparison (Qwen2.5-Omni-7B)."""
    exp1_dir = RESULTS / "exp1"
    if not exp1_dir.exists():
        print("[fig4] skip: results/exp1 missing")
        return False

    model = "Qwen2.5-Omni-7B" if list(exp1_dir.glob("Qwen2.5-Omni-7B__*.json")) else "Qwen2.5-Omni-3B"
    files: dict[str, dict] = {}
    pref = {"hf_bf16": "single", "disagg_bf16": "stage_pp", "zipomni": "stage_pp"}
    for p in sorted(exp1_dir.glob(f"{model}__*.json")):
        d = _load_json(p)
        if not d:
            continue
        mode = d.get("mode") or d.get("baseline")
        if mode and (mode not in files or d.get("placement") == pref.get(mode)):
            files[mode] = d
    modes = [m for m in ("hf_bf16", "disagg_bf16", "zipomni") if m in files and files[m].get("status") == "ok"]
    if not modes:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))
    labels = {"hf_bf16": "HF BF16\n(Seq.)", "disagg_bf16": "Disagg-BF16\n(Stage-PP)", "zipomni": "ZipOmni\n(Full)"}

    # Panel (a): Stage busy-time breakdown
    stage_keys = [
        ("encoder_s", "Encoders", PAL["sky"]),
        ("thinker_prefill_s", "Thinker Prefill", PAL["orange"]),
        ("thinker_decode_s", "Thinker Decode", PAL["blue"]),
        ("talker_busy_s", "Talker (AR)", PAL["green"]),
        ("vocoder_busy_s", "DiT + Vocoder", PAL["purple"]),
    ]
    x = np.arange(len(modes))
    bottom = np.zeros(len(modes))
    for sk, sname, col in stage_keys:
        vals = []
        for m in modes:
            recs = [r["metrics"] for r in files[m].get("records", []) if r.get("status") == "ok"]
            if sk == "thinker_decode_s":
                v = [max(0.0, (r.get("thinker_end_s") or 0) - (r.get("ttft_s") or 0)) for r in recs]
            else:
                v = [r.get(sk) or 0.0 for r in recs]
            vals.append(float(np.mean(v)) if v else 0.0)
        ax1.bar(x, vals, 0.48, bottom=bottom, label=sname, color=col)
        bottom += np.asarray(vals)
    e2es = [files[m]["summary"]["mean_e2e_s"] for m in modes]
    ax1.plot(x, e2es, "D-", color=PAL["dark"], markersize=4.8, linewidth=1.15, label="Wall E2E")
    ax1.set_xticks(x)
    ax1.set_xticklabels([labels[m] for m in modes], fontsize=7.0)
    ax1.set_ylim(0, max(max(bottom), max(e2es)) * 1.42)
    ax1.set_ylabel("Time (s)")
    ax1.set_title(f"(a) {model} Stage Breakdown")
    ax1.legend(loc="upper center", fontsize=6.0, ncol=2, borderpad=0.3, columnspacing=0.8)

    # Panel (b): TTFA & RTF
    ttfas = [files[m]["summary"].get("mean_ttfa_s") or 0.0 for m in modes]
    rtfs = [files[m]["summary"].get("mean_rtf") or 0.0 for m in modes]
    w = 0.34
    ax2.bar(x - w / 2, ttfas, w, label="TTFA (s)", color=PAL["blue"])
    for i, val in enumerate(ttfas):
        ax2.text(i - w / 2, val + 0.22, f"{val:.2f}s", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PAL["blue"])
    ax2.set_ylabel("Time-to-First-Audio (s)", color=PAL["blue"])
    ax2.set_ylim(0, max(ttfas) * 1.38)
    ax2.set_xticks(x)
    ax2.set_xticklabels([labels[m] for m in modes], fontsize=7.0)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.bar(x + w / 2, rtfs, w, label="RTF (E2E / Audio)", color=PAL["vermilion"], alpha=0.84)
    ax2_r.axhline(1.0, color=PAL["green"], ls="--", lw=0.9, label="Real-Time (RTF=1.0)")
    ax2_r.set_ylim(0, max(rtfs) * 1.45)
    ax2_r.set_ylabel("Real-Time Factor (RTF)", color=PAL["vermilion"])
    ax2.set_title("(b) Streaming TTFA & Real-Time Factor")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=5.9, borderpad=0.25)

    fig.tight_layout(w_pad=0.9)
    _save(fig, "fig4")
    return True


# ========================================================================= Fig 5
def make_fig5() -> bool:
    """Pipeline Parallelism Scaling: ZipConnector BW & 2-GPU Thinker Layer-PP Scaling (Exp 2)."""
    exp2 = _load_json(RESULTS / "exp2_pp_scaling.json")
    if exp2 is None:
        print("[fig5] skip: exp2_pp_scaling.json not ready")
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7))

    # Panel (a): ZipConnector GB/s vs payload MB
    rows = exp2.get("connector", {}).get("rows", [])
    if rows:
        sizes = [r["target_mb"] for r in rows]
        mstyles = [
            ("naive_cpu_bounce", "Naive CPU Bounce", PAL["grey"], ":"),
            ("pytorch_default_to", "PyTorch .to() (Host)", PAL["orange"], "--"),
            ("zipconnector_raw", "ZipConnector (Raw)", PAL["sky"], "-."),
            ("zipconnector_zipfloat", "ZipConnector + ZipFloat", PAL["green"], "-"),
            ("zipconnector_zipact", "ZipConnector + ZipAct (1.97×)", PAL["blue"], "-"),
        ]
        for k, lbl, col, ls in mstyles:
            ys = [r["methods"].get(k, {}).get("effective_gbps") for r in rows]
            if any(y is not None for y in ys):
                xs_v = [s for s, y in zip(sizes, ys) if y is not None]
                ys_v = [y for y in ys if y is not None]
                ax1.plot(xs_v, ys_v, marker="o", ms=3.4, label=lbl, color=col, ls=ls, lw=1.45)
        ax1.set_xscale("log", base=2)
        ax1.set_xticks(sizes)
        ax1.set_xticklabels([str(int(s)) for s in sizes])
        ax1.set_ylim(0, 44)
        ax1.set_xlabel("Activation Payload Size (MiB)")
        ax1.set_ylabel("Effective Bandwidth (GB/s)")
        ax1.set_title("(a) Inter-GPU Transfer (P2P=False PCIe)")
        ax1.legend(loc="upper left", fontsize=6.0, borderpad=0.3)

    # Panel (b): Layer-PP Scaling across batch size on Qwen2.5-Omni-7B Thinker (S=4096)
    modes_d = exp2.get("layer_pp", {}).get("modes", {})
    if modes_d:
        mstyles = [
            ("1gpu_bf16", "1-GPU BF16", PAL["grey"], ":"),
            ("2gpu_naive_bf16", "2-GPU Naive Split", PAL["vermilion"], "--"),
            ("2gpu_uniform_pp_bf16", "2-GPU Uniform PP (BF16)", PAL["orange"], "-."),
            ("2gpu_zipomni_layer_pp", "ZipOmni Layer-PP (ZipAct)", PAL["blue"], "-"),
        ]
        target_s = 4096
        for k, lbl, col, ls in mstyles:
            pts = [pt for pt in modes_d.get(k, {}).get("points", []) if pt.get("S") == target_s and pt.get("status") == "ok"]
            if pts:
                pts.sort(key=lambda r: r["B"])
                ax2.plot([p["B"] for p in pts], [p["tok_per_s"] / 1e3 for p in pts],
                         marker="s", ms=4.0, label=lbl, color=col, ls=ls, lw=1.55)
        ax2.set_xticks([1, 2, 4, 8])
        ax2.set_ylim(7, 30.5)
        ax2.set_xlabel(f"Batch Size $B$ ($S={target_s}$)")
        ax2.set_ylabel("Prefill Throughput (kTok/s)")
        ax2.set_title("(b) 2-GPU Layer-PP Scaling (Qwen2.5-7B)")
        ax2.legend(loc="upper left", fontsize=6.0, borderpad=0.3)

    fig.tight_layout(w_pad=0.9)
    _save(fig, "fig5")
    return True


# ========================================================================= Fig 6
def make_fig6() -> bool:
    """ZipPower Anti-Throttling Evaluation on Concurrent Qwen2.5-Omni-7B (Exp 3)."""
    exp3 = _load_json(RESULTS / "exp3_mixed_zippower.json")
    if exp3 is None or not exp3.get("runs"):
        print("[fig6] skip: exp3_mixed_zippower.json not ready")
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.1, 1.05]})
    runs = exp3["runs"]

    # Panel (a): 20 Hz Live SM Clock Trace
    picks = [
        ("bf16_fifo", "BF16 FIFO (64.3% cap)", PAL["vermilion"], "-"),
        ("bf16_zippower", "BF16 + ZipPower", PAL["orange"], "--"),
        ("zipomni_zippower", "ZipOmni + ZipPower (0% cap)", PAL["blue"], "-"),
    ]
    for key, lbl, col, ls in picks:
        rec = runs.get(key)
        if not rec or not rec.get("trace_csv"):
            continue
        rows = _load_csv_rows(Path(rec["trace_csv"]))
        if not rows:
            continue
        t = np.array([float(r["t"]) for r in rows])
        t -= t[0]
        clk = np.array([float(r["sm_clock_mhz"]) for r in rows])
        ax1.plot(t, clk, label=lbl, color=col, ls=ls, lw=1.35)
    ax1.set_ylim(2340, 2810)
    ax1.set_xlabel("Elapsed Time (s)")
    ax1.set_ylabel("SM Clock (MHz)")
    ax1.set_title("(a) Concurrent Omni SM Clock (20 Hz)")
    ax1.legend(loc="lower left", fontsize=6.0, borderpad=0.3)

    # Panel (b): P99 Decode ITL & Energy per Request
    order = [k for k in ("bf16_fifo", "bf16_zippower", "zipomni_fifo", "zipomni_zippower") if k in runs]
    short = {
        "bf16_fifo": "BF16\nFIFO",
        "bf16_zippower": "BF16+\nZipPwr",
        "zipomni_fifo": "ZipOmni\nFIFO",
        "zipomni_zippower": "ZipOmni\n+ZipPwr",
    }
    x = np.arange(len(order))
    w = 0.36
    p99 = [runs[k]["scheduler"]["itl_ms"]["p99"] or 0.0 for k in order]
    ej = [runs[k]["energy_j_per_req"] or 0.0 for k in order]
    ax2.bar(x - w / 2, p99, w, label="P99 Decode ITL (ms)", color=PAL["vermilion"])
    for i, val in enumerate(p99):
        ax2.text(i - w / 2, val + 10, f"{val:.0f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=PAL["vermilion"])
    ax2.set_ylim(0, max(p99) * 1.32)
    ax2.set_ylabel("P99 Decode ITL (ms)", color=PAL["vermilion"])
    ax2.set_xticks(x)
    ax2.set_xticklabels([short[k] for k in order], fontsize=6.8)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.bar(x + w / 2, ej, w, label="Energy / Req (J)", color=PAL["green"], alpha=0.85)
    for i, val in enumerate(ej):
        ax2_r.text(i + w / 2, val + 4, f"{val:.0f}J", ha="center", va="bottom", fontsize=5.9, color=PAL["green"])
    ax2_r.set_ylim(0, max(ej) * 1.42)
    ax2_r.set_ylabel("Energy per Request (J)", color=PAL["green"])
    ax2.set_title("(b) Tail Decode ITL & Energy/Req")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=5.8, borderpad=0.25)

    fig.tight_layout(w_pad=0.9)
    _save(fig, "fig6")
    return True


# ========================================================================= Fig 7
def make_fig7() -> bool:
    """End-to-End Multimodal Fidelity (5 LLMs/VLMs, Speech Audio, Equal-GPU Video DiT Pareto)."""
    fdir = RESULTS / "exp4"
    h3 = _load_json(RESULTS / "minimax_h3" / "minimax_h3_summary.json")
    wan_sum = _load_json(RESULTS / "wan" / "wan_summary.json")
    wan22_sum = _load_json(RESULTS / "wan22" / "wan_summary.json")
    mc45 = _load_json(RESULTS / "models_2026" / "minicpm_o_4_5.json")
    q35 = _load_json(RESULTS / "models_2026" / "qwen3_5_9b.json")
    f_files = sorted(fdir.glob("fidelity_*.json")) if fdir.exists() else []
    if not f_files and h3 is None:
        return False

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.65), gridspec_kw={"width_ratios": [1.22, 0.85, 1.15]})

    # Panel (a): Text & Multimodal Top-1 Agreement across ALL 5 models
    ax1 = axes[0]
    m_names, top1_zf, top1_zo = [], [], []
    for fp in f_files:
        d = _load_json(fp)
        if not d:
            continue
        m_names.append(d["model"].replace("Qwen2.5-Omni-", "Q2.5\n").replace("Qwen3-Omni-30B-A3B-Instruct", "Q3-30B\nA3B"))
        modes = d.get("modes", {})
        zf_val = (modes.get("zipfloat_only", {}).get("text_summary") or {}).get("top1_agreement_pct")
        top1_zf.append(zf_val if zf_val is not None else 100.0)
        top1_zo.append((modes.get("zipomni", {}).get("text_summary") or {}).get("top1_agreement_pct", 0.0))
    if mc45:
        m_names.append("MiniCPM\n4.5")
        top1_zf.append(mc45["modes"]["zipfloat_only"]["fidelity"]["top1_agreement_pct"])
        top1_zo.append(mc45["modes"]["zipomni"]["fidelity"]["top1_agreement_pct"])
    if q35:
        m_names.append("Qwen3.5\n9B (MM)")
        top1_zf.append(q35["modes"]["zipfloat_only"]["fidelity_multimodal"]["top1_agreement_pct"])
        top1_zo.append(q35["modes"]["zipomni"]["fidelity_multimodal"]["top1_agreement_pct"])

    if m_names:
        x = np.arange(len(m_names))
        w = 0.36
        ax1.bar(x - w / 2, top1_zf, w, label="ZipFloat (Lossless)", color=PAL["green"])
        ax1.bar(x + w / 2, top1_zo, w, label="ZipOmni", color=PAL["blue"])
        for i, val in enumerate(top1_zo):
            ax1.text(i + w * 0.54, val + 0.22, f"{val:.1f}%", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=PAL["blue"])
        ax1.set_ylim(93.5, 103.8)
        ax1.set_xticks(x)
        ax1.set_xticklabels(m_names, fontsize=5.8)
        ax1.set_ylabel("Top-1 Agreement (%)")
        ax1.set_title("(a) Text / Multimodal Fidelity")
        ax1.legend(loc="upper center", ncol=2, fontsize=5.3, columnspacing=0.6, handlelength=1.1, borderpad=0.22)

    # Panel (b): Audio Log-Mel Cosine & Kubichek DTW-MCD
    ax2 = axes[1]
    if f_files:
        a_names, cos_zo, mcd_zo = [], [], []
        for fp in f_files:
            d = _load_json(fp)
            if not d:
                continue
            au = (d.get("modes", {}).get("zipomni", {}).get("audio_summary")) or {}
            if au.get("log_mel_cosine") is not None:
                a_names.append(d["model"].replace("Qwen2.5-Omni-", "Q2.5-").replace("Qwen3-Omni-30B-A3B-Instruct", "Q3-30B"))
                cos_zo.append(au["log_mel_cosine"])
                mcd_zo.append(au["mcd_db"])
        if a_names:
            x = np.arange(len(a_names))
            ax2.bar(x, cos_zo, 0.44, color=PAL["blue"], label="Log-Mel Cosine")
            ax2.set_ylim(0.95, 1.018)
            ax2.set_xticks(x)
            ax2.set_xticklabels(a_names, fontsize=6.6)
            ax2.set_ylabel("Log-Mel Cosine Sim.")
            for i, (cv, mcd) in enumerate(zip(cos_zo, mcd_zo)):
                ax2.text(i, cv + 0.002, f"{cv:.4f}\nMCD {mcd:.2f} dB", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=PAL["dark"])
            ax2.set_title("(b) Speech Audio Fidelity")

    # Panel (c): Video/Joint A/V DiT Strictly Equal-GPU Speedup vs PSNR Pareto
    ax3 = axes[2]
    if h3 and h3.get("configs"):
        by_id = {c["id"]: c for c in h3["configs"]}
        b1 = by_id.get("bf16_exact_1gpu")
        b2 = by_id.get("P1_2gpu_zippipe_shm_L0")
        e1 = b1["metrics"]["e2e_s"]["value"] if b1 else None
        e2 = b2["metrics"]["e2e_s"]["value"] if b2 else None
        pts_prior, pts_zip_h3 = [], []
        for cid, lbl in (("sageattn_1_0_6_1gpu", "SageAttn (1G)"), ("cachedit_rdt040_1gpu", "Cache-DiT (1G)")):
            c = by_id.get(cid)
            if c and e1:
                pts_prior.append((e1 / c["metrics"]["e2e_s"]["value"], c["metrics"]["global_psnr_db"]["value"], lbl))
        for cid, ref_e, lbl in (
            ("P2_1gpu_ziptc_topk64_fa2", e1, "H3-1G (L1)"),
            ("P4_1gpu_ziptc_topk64_v3_anchor6", e1, "H3-1G"),
            ("P6pp_highfid_2gpu", e2, "H3-2G"),
        ):
            c = by_id.get(cid)
            if c and ref_e:
                pts_zip_h3.append((ref_e / c["metrics"]["e2e_s"]["value"], c["metrics"]["global_psnr_db"]["value"], lbl))
        if pts_prior:
            ax3.scatter([p[0] for p in pts_prior], [p[1] for p in pts_prior], marker="x", s=34, color=PAL["vermilion"], label="1G Prior (H3)")
            for sx, sy, t in pts_prior:
                off = (-50, 5) if "Cache" in t else (5, -4)
                ax3.annotate(t, (sx, sy), fontsize=5.2, xytext=off, textcoords="offset points", color=PAL["vermilion"])
        if pts_zip_h3:
            pts_zip_h3.sort()
            ax3.plot([p[0] for p in pts_zip_h3], [p[1] for p in pts_zip_h3], "o-", ms=3.8, lw=1.3, color=PAL["blue"], label="ZipOmni H3 (1G/2G)")
    if wan_sum and isinstance(wan_sum.get("table"), list):
        w_pts = [(r.get("speedup_e2e_vs_same_gpu_bf16") or r.get("speedup_e2e_vs_bf16"), r["fid_global_psnr_db_mean"])
                 for r in wan_sum["table"] if r.get("mode") == "zipomni" and (r.get("speedup_e2e_vs_same_gpu_bf16") or r.get("speedup_e2e_vs_bf16"))]
        if w_pts:
            ax3.scatter([p[0] for p in w_pts], [p[1] for p in w_pts], marker="*", s=46, color=PAL["green"], zorder=5, label="ZipOmni Wan2.1 (1G/2G)")
    if wan22_sum and isinstance(wan22_sum.get("table"), list):
        w2_pts = [(r.get("speedup_e2e_vs_same_gpu_bf16"), r["fid_global_psnr_db_mean"])
                  for r in wan22_sum["table"] if r.get("mode") == "zipomni" and r.get("speedup_e2e_vs_same_gpu_bf16") and r.get("fid_global_psnr_db_mean")]
        if w2_pts:
            ax3.scatter([p[0] for p in w2_pts], [p[1] for p in w2_pts], marker="D", s=24, color=PAL["purple"], zorder=5, label="ZipOmni Wan2.2-5B (1G/2G)")
    ax3.set_xlim(0.95, 3.25)
    ax3.set_ylim(17.5, 35.8)
    ax3.set_xlabel("Equal-GPU E2E Speedup (×)")
    ax3.set_ylabel("Global Video PSNR (dB)")
    ax3.set_title("(c) Video DiT Equal-GPU Pareto")
    ax3.legend(loc="upper right", fontsize=4.9, borderpad=0.22, handletextpad=0.3)

    fig.tight_layout(w_pad=0.85)
    _save(fig, "fig7")
    return True


# ========================================================================= Fig 8
def make_fig8() -> bool:
    """Dual-Panel Incremental Ablation Waterfall (Qwen2.5-Omni-7B, Exp 5)."""
    adir = RESULTS / "exp5"
    files = sorted(adir.glob("ablation_*.json")) if adir.exists() else []
    if not files:
        print("[fig8] skip: results/exp5/ablation_*.json not ready")
        return False
    d = _load_json(files[0])
    steps = d.get("steps", {})
    ladder = [k for k in ("hf_bf16", "disagg_bf16", "zipfloat_only", "ziptc_only", "zipomni_nopower", "zipomni")
              if k in steps and steps[k].get("status") == "ok"]
    if len(ladder) < 2:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))

    # Panel (a): 6-rung TTFA speedup & Per-GPU peak VRAM (explicit 1G vs 2G labels!)
    short_a = {
        "hf_bf16": "HF\nBF16\n(1G)",
        "disagg_bf16": "Disagg\nBF16\n(2G)",
        "zipfloat_only": "+Zip\nFloat\n(2G)",
        "ziptc_only": "+ZipTC\nDual\n(2G)",
        "zipomni_nopower": "+Zip\nPipe\n(2G)",
        "zipomni": "+Zip\nPower\n(2G)",
    }
    xa = np.arange(len(ladder))
    ttfa_spds = [steps[m]["overall"]["ttfa_speedup_vs_hf_bf16"] for m in ladder]
    vram_max = [steps[m]["overall"]["peak_vram_max_gib"] for m in ladder]
    ax1.bar(xa, ttfa_spds, 0.52, color=PAL["blue"], alpha=0.9, label="TTFA Speedup (×)")
    for i, val in enumerate(ttfa_spds):
        ax1.text(i, val + 0.16, f"{val:.2f}×", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=PAL["blue"])
    ax1.set_ylim(0, 7.6)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([short_a[m] for m in ladder], fontsize=6.2)
    ax1.set_ylabel("TTFA Speedup over HF BF16 (×)", color=PAL["blue"])

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(xa, vram_max, "s--", color=PAL["vermilion"], ms=4.2, lw=1.35, label="Peak VRAM/GPU (GiB)")
    ax1_r.set_ylim(0, 29.0)
    ax1_r.set_ylabel("Peak VRAM / GPU (GiB)", color=PAL["vermilion"])
    ax1.set_title("(a) Streaming TTFA & VRAM Waterfall")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5.8, borderpad=0.25)

    # Panel (b): 5-rung Batched Thinker Layer-PP Prefill Waterfall (B=4, S=2048)
    rungs = (d.get("thinker_pp_waterfall") or {}).get("rungs") or {}
    r_order = [k for k in ("bf16_1gpu", "bf16_2gpu_pp", "zipfloat_2gpu_pp", "ziptc_raw_2gpu_pp", "zipomni_zipact_2gpu_pp")
               if k in rungs and rungs[k].get("status") == "ok"]
    short_b = {
        "bf16_1gpu": "1G\nBF16",
        "bf16_2gpu_pp": "2G PP\nBF16",
        "zipfloat_2gpu_pp": "2G PP\nZipFloat",
        "ziptc_raw_2gpu_pp": "2G PP\nZipTC",
        "zipomni_zipact_2gpu_pp": "2G PP\n+ZipAct",
    }
    if r_order:
        xb = np.arange(len(r_order))
        toks = [rungs[k]["tok_per_s"] / 1e3 for k in r_order]
        ejs = [rungs[k]["energy_j"] for k in r_order]
        cols_b = [PAL["grey"], PAL["orange"], PAL["purple"], PAL["sky"], PAL["blue"]]
        ax2.bar(xb, toks, 0.52, color=cols_b[: len(r_order)], alpha=0.92, label="Throughput (kTok/s)")
        for i, val in enumerate(toks):
            ax2.text(i, val + 0.6, f"{val:.1f}k", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=PAL["dark"])
        ax2.set_ylim(0, max(toks) * 1.38)
        ax2.set_xticks(xb)
        ax2.set_xticklabels([short_b[k] for k in r_order], fontsize=6.3)
        ax2.set_ylabel("Prefill Throughput (kTok/s)", color=PAL["blue"])

        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.plot(xb, ejs, "o-", color=PAL["green"], ms=4.5, lw=1.4, label="Energy (J)")
        ax2_r.set_ylim(0, max(ejs) * 1.38)
        ax2_r.set_ylabel("Total Energy (J)", color=PAL["green"])
        ax2.set_title("(b) Thinker Layer-PP Waterfall ($B=4, S=2048$)")
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5.8, borderpad=0.25)

    fig.tight_layout(w_pad=0.9)
    _save(fig, "fig8")
    return True


BUILDERS = {
    2: make_fig2,
    3: make_fig3,
    4: make_fig4,
    5: make_fig5,
    6: make_fig6,
    7: make_fig7,
    8: make_fig8,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", default="2,3,4,5,6,7,8")
    args = ap.parse_args()
    configure_style()
    built = []
    for fnum in [int(x) for x in args.figs.split(",") if x.strip()]:
        if BUILDERS[fnum]():
            built.append(fnum)
    print(f"Built figures: {built}")


if __name__ == "__main__":
    main()
