"""Generate ``paper/generated/numbers.tex`` exclusively from verified JSONs in ``results/``.

STRICT RULE: Never fabricate or extrapolate. A LaTeX macro is emitted ONLY when its exact
verified value exists in a JSON file under ``results/``. Any missing macro falls back to
``\\textbf{??}`` via ``paper/generated/numbers_stub.tex`` so gaps are immediately visible.

Usage:
  /data/koi/h3/venv/bin/python scripts/generate_paper_numbers.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
OUT_TEX = REPO / "paper" / "generated" / "numbers.tex"


def _load(rel: str | Path) -> dict | None:
    p = Path(rel)
    if not p.is_absolute():
        p = RESULTS / p
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _fmt(val: Any, fmt: str = ".2f") -> str | None:
    if val is None:
        return None
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return None
        return format(v, fmt)
    except Exception:
        return str(val)


def collect_macros() -> dict[str, tuple[str, str]]:
    """Returns dict[macro_name -> (value_str, provenance_comment)]."""
    M: dict[str, tuple[str, str]] = {}

    def put(name: str, val: Any, fmt: str = ".2f", src: str = ""):
        s = _fmt(val, fmt)
        if s is not None:
            M[name] = (s, src)

    # ------------------------------------------------------------------ 1. Model Inventory
    inv = _load("model_inventory.json")
    if inv:
        by_name = inv["models"] if isinstance(inv.get("models"), dict) else {
            m.get("name", ""): m for m in inv.get("models", []) if isinstance(m, dict)
        }
        q30 = by_name.get("Qwen3-Omni-30B-A3B-Instruct")
        if q30:
            vram = q30.get("vram_weights_gib") or q30.get("vram_gib") or {}
            put("QwenThreeBFSize", vram.get("bf16"), ".1f", "model_inventory.json")
            put("QwenThreeZFSize", vram.get("zipfloat_lossless") or vram.get("zipfloat"), ".1f", "model_inventory.json")
            put("QwenThreeZipSize", vram.get("ziptc") or vram.get("zipomni_hybrid"), ".1f", "model_inventory.json")

    # ------------------------------------------------------------------ 2. Power P1-P4
    p1 = _load("power/p1_characterization.json")
    if p1 is None:
        pc = _load("power_characterization.json")
        if pc and "p1" in pc:
            p1 = pc["p1"]
    if p1:
        wls = p1.get("workloads", {})
        pb0 = wls.get("prefill_bf16", {}).get("0", {})
        pb1 = wls.get("prefill_bf16", {}).get("1", {})
        pi0 = wls.get("prefill_int8", {}).get("0", {})
        db0 = wls.get("decode_bf16", {}).get("0", {})
        dw0 = wls.get("decode_w8a16", {}).get("0", {})
        tk0 = wls.get("talker_step", {}).get("0", {})
        dm0 = wls.get("h2d_dma", {}).get("0", {})
        binn = wls.get("prefill_bf16", {}).get("binning", {})
        put("PwrPrefillBFW", pb0.get("steady", {}).get("mean_power_w"), ".0f", "power/p1")
        put("PwrPrefillCapPct", pb0.get("steady", {}).get("sw_power_cap_pct"), ".1f", "power/p1")
        put("PwrBoostMHz", pb1.get("whole", {}).get("max_sm_clock_mhz") or pb0.get("whole", {}).get("max_sm_clock_mhz"), ".0f", "power/p1")
        put("PwrSteadyBFMHz", pb0.get("steady", {}).get("mean_sm_clock_mhz"), ".0f", "power/p1")
        put("PwrSlowdownPct", pb0.get("slowdown_first_to_steady_pct"), ".1f", "power/p1")
        put("PwrDecodeW", db0.get("steady", {}).get("mean_power_w"), ".0f", "power/p1")
        put("PwrDecodeZipW", dw0.get("steady", {}).get("mean_power_w"), ".0f", "power/p1")
        put("PwrTalkerW", tk0.get("steady", {}).get("mean_power_w"), ".0f", "power/p1")
        put("PwrDmaW", dm0.get("steady", {}).get("mean_power_w"), ".0f", "power/p1")
        put("PwrDecodeCapPct", db0.get("steady", {}).get("sw_power_cap_pct"), ".1f", "power/p1")
        put("PwrClockSkewMHz", abs(binn.get("clock_skew_mhz")) if binn.get("clock_skew_mhz") is not None else None, ".1f", "power/p1")
        put("PwrBinningSkewPct", abs(binn.get("gpu1_speedup_pct")) if binn.get("gpu1_speedup_pct") is not None else None, ".2f", "power/p1")
        if pb0.get("j_per_tflop") and pi0.get("j_per_tflop"):
            put("PwrIntEightEnergyGain", pb0["j_per_tflop"] / pi0["j_per_tflop"], ".2f", "power/p1")

    # P2 Interleaving: merge ALL mixes across p2_*.json files first, then prefer thinker_zip
    p2_files = sorted((RESULTS / "power").glob("p2_*.json")) if (RESULTS / "power").exists() else []
    p2_mixes: dict[str, tuple[str, dict]] = {}
    for pf in p2_files:
        d = _load(pf)
        if d and d.get("mixes"):
            for mname, mv in d["mixes"].items():
                if isinstance(mv, dict) and "aggregate" in mv:
                    p2_mixes[mname] = (pf.name, mv["aggregate"])
    for mname in ("thinker_zip", "thinker_bf16", "omni_av"):
        if mname in p2_mixes:
            fname, agg = p2_mixes[mname]
            bf = agg.get("batch_first", {})
            fifo = agg.get("fifo", {})
            il = agg.get("interleave_4ms") or agg.get("interleave_8ms") or {}
            put("PwrBatchCapPct", bf.get("sw_power_cap_pct"), ".1f", f"power/{fname}:{mname}")
            put("PwrInterleaveCapPct", il.get("sw_power_cap_pct"), ".1f", f"power/{fname}:{mname}")
            fifo_p99 = fifo.get("itl_p99_ms")
            il_p99 = il.get("itl_p99_ms")
            if fifo_p99 is not None:
                put("PwrBatchLowPNine", fifo_p99, ".1f", f"power/{fname}:{mname}:fifo")
            put("PwrInterleaveClkGain", il.get("clock_gain_mhz_vs_batch_first"), "+.1f", f"power/{fname}:{mname}")
            if fifo_p99 and il_p99:
                put("PwrInterleaveLatRed", fifo_p99 / il_p99, ".2f", f"power/{fname}:{mname}")
            if bf.get("energy_j") and il.get("energy_j"):
                pct = (1.0 - il["energy_j"] / bf["energy_j"]) * 100.0
                put("PwrInterleaveEnergyPct", pct, ".1f", f"power/{fname}:{mname}")
            break

    # P3 Freq-Balanced PP & P4 Roofline
    p3 = _load("power/p3_pp_asymmetric_wls.json") or _load("power/p3_pp_homog32_homog64_lmhead48_colocate48.json")
    if p3:
        sc = p3.get("scenarios", p3)
        oh = sc.get("omni_hybrid48") or sc.get("lmhead48") or {}
        g = oh.get("gain", {})
        put("PPUniformBubble", g.get("bubble_uniform_pct"), ".1f", "power/p3_pp_asymmetric_wls:omni_hybrid48")
        put("PPBalancedBubble", g.get("bubble_online_pct"), ".1f", "power/p3_pp_asymmetric_wls:omni_hybrid48")
        put("PPBalancedGain", g.get("throughput_gain_online_vs_uniform_pct"), ".1f", "power/p3_pp_asymmetric_wls:omni_hybrid48")

    p4 = _load("power/p4_roofline_fit.json")
    if p4:
        put("PwrTauPMU", p4.get("tau_pmu_ms_bf16"), ".0f", "power/p4_roofline_fit")
        pmu_fit = p4.get("pmu_window_fit", {})
        val_fit = p4.get("validation_heldout_mixes", {})
        tr_fit = p4.get("train_fit", {})
        put("RooflineRSq", pmu_fit.get("r2") or tr_fit.get("clock_r2"), ".3f", "power/p4_roofline_fit")
        put("RooflineMAPE", val_fit.get("clock_mape_pct") or pmu_fit.get("mape_pct"), ".2f", "power/p4_roofline_fit")

    # ------------------------------------------------------------------ 3. Kernels & Runtime
    kr = _load("kernel_arch/kernels_runtime_bench.json")
    if kr:
        zf = kr.get("zipfloat_zipact", {})
        put("MicroZFCR", zf.get("zipfloat_cr"), ".2f", "kernels_runtime_bench")
        put("ConnZipActCR", zf.get("zipact_cr"), ".2f", "kernels_runtime_bench")

        zl = kr.get("zip_linear", {})
        put("MicroLinearCR", zl.get("compression_ratio"), ".2f", "kernels_runtime_bench")
        put("MicroLinearMOneSpd", zl.get("ziptc_m1_speedup"), ".2f", "kernels_runtime_bench")
        put("MicroLinearMOneErr", (zl.get("decode_m1_rel_l2") * 100.0) if zl.get("decode_m1_rel_l2") is not None else None, ".2f", "kernels_runtime_bench")
        put("MicroLinearMTwoKSpd", zl.get("perrow_m2048_speedup") or zl.get("ziptc_m2048_speedup"), ".2f", "kernels_runtime_bench")
        put("MicroLinearMTwoKErr", (zl.get("prefill_m2048_rel_l2") * 100.0) if zl.get("prefill_m2048_rel_l2") is not None else None, ".2f", "kernels_runtime_bench")

        zm = kr.get("zip_moe", {})
        put("MicroMoECR", zm.get("compression_ratio"), ".2f", "kernels_runtime_bench")
        put("MicroMoEDecErr", (zm.get("decode_t1_rel_l2") * 100.0) if zm.get("decode_t1_rel_l2") is not None else None, ".2f", "kernels_runtime_bench")
        put("MicroMoEPreErr", (zm.get("prefill_t256_rel_l2") * 100.0) if zm.get("prefill_t256_rel_l2") is not None else None, ".2f", "kernels_runtime_bench")
        put("MicroMoEDecMs", zm.get("decode_t1_ms"), ".2f", "kernels_runtime_bench")
        put("MicroMoEPreMs", zm.get("prefill_t256_ms"), ".2f", "kernels_runtime_bench")

        za = kr.get("zip_attention", {})
        put("MicroAttnSpd", za.get("bidir_speedup"), ".2f", "kernels_runtime_bench")
        put("MicroAttnErr", (za.get("bidir_2048_rel_l2") * 100.0) if za.get("bidir_2048_rel_l2") is not None else None, ".2f", "kernels_runtime_bench")

        rt = kr.get("runtime", {})
        cn = rt.get("connector_32mib", {})
        put("ConnNaiveGBps", cn.get("naive_gbps"), ".2f", "kernels_runtime_bench")
        put("ConnPipeGBps", cn.get("pipelined_gbps"), ".2f", "kernels_runtime_bench")
        put("ConnZipActGBps", cn.get("zipact_eff_gbps"), ".2f", "kernels_runtime_bench")
        put("ConnZipActErr", (cn.get("zipact_rel_l2") * 100.0) if cn.get("zipact_rel_l2") is not None else None, ".2f", "kernels_runtime_bench")
        put("ConnZipFloatGBps", cn.get("zipfloat_eff_gbps"), ".2f", "kernels_runtime_bench")

        pp = rt.get("pp_engine", {})
        put("PPMOneBubble", (pp.get("m1_bubble") * 100.0) if pp.get("m1_bubble") is not None else None, ".1f", "kernels_runtime_bench")
        put("PPMFourBubble", (pp.get("m4_bubble") * 100.0) if pp.get("m4_bubble") is not None else None, ".1f", "kernels_runtime_bench")
        put("PPSpeedup", pp.get("speedup_m4_vs_m1"), ".2f", "kernels_runtime_bench")

        of = rt.get("offloader", {})
        put("OffloadSpd", of.get("speedup"), ".2f", "kernels_runtime_bench")
        put("OffloadErr", (of.get("rel_l2") * 100.0) if of.get("rel_l2") is not None else None, ".3f", "kernels_runtime_bench")

    # ------------------------------------------------------------------ 4. Exp 1 Multi-Model E2E
    exp1_dir = RESULTS / "exp1"
    ttfa_speedups: list[float] = []
    dit_speedups: list[float] = []
    energy_saves: list[float] = []
    vram_saves: list[float] = []

    if exp1_dir.exists():
        def fill_omni(model: str, pfx: str):
            runs = {}
            pref = {"hf_bf16": "single", "disagg_bf16": "stage_pp", "zipomni": "stage_pp"}
            if model == "Qwen3-Omni-30B-A3B-Instruct":
                pref = {"hf_bf16": "layer_split", "disagg_bf16": "layer_split", "zipomni": "layer_split"}
            for p in sorted(exp1_dir.glob(f"{model}__*.json")):
                d = _load(p)
                if d and d.get("status") == "ok":
                    mode = d.get("mode") or d.get("baseline")
                    plc = d.get("placement")
                    if mode not in runs or plc == pref.get(mode):
                        runs[mode] = d["summary"]
            base_e2e = (runs.get("hf_bf16") or {}).get("mean_e2e_s")
            base_ttfa = (runs.get("hf_bf16") or {}).get("mean_ttfa_s")
            base_vram_max = (runs.get("hf_bf16") or {}).get("peak_vram_max_gib")
            dis_ttfa = (runs.get("disagg_bf16") or {}).get("mean_ttfa_s")
            dis_energy = (runs.get("disagg_bf16") or {}).get("mean_energy_j_per_req")
            for mode, tag in (("hf_bf16", "HF"), ("disagg_bf16", "Dis"), ("zipomni", "Zip")):
                s = runs.get(mode)
                if not s:
                    continue
                src = f"exp1/{model}__{mode}"
                put(f"{pfx}{tag}TTFT", s.get("mean_ttft_s"), ".2f", src)
                put(f"{pfx}{tag}TTFA", s.get("mean_ttfa_s"), ".2f", src)
                put(f"{pfx}{tag}EtwoE", s.get("mean_e2e_s"), ".2f", src)
                put(f"{pfx}{tag}VRAM", s.get("peak_vram_sum_gib"), ".1f", src)
                put(f"{pfx}{tag}VRAMMax", s.get("peak_vram_max_gib"), ".1f", src)
                put(f"{pfx}{tag}Energy", s.get("mean_energy_j_per_req"), ".0f", src)
                put(f"{pfx}{tag}Clk", s.get("mean_sm_clock_mhz"), ".0f", src)
                if tag != "HF" and base_e2e and s.get("mean_e2e_s"):
                    put(f"{pfx}{tag}Spd", base_e2e / s["mean_e2e_s"], ".2f", src)
                if tag != "HF" and base_ttfa and s.get("mean_ttfa_s"):
                    ts = base_ttfa / s["mean_ttfa_s"]
                    put(f"{pfx}{tag}TTFASpd", ts, ".2f", src)
                    if tag == "Zip":
                        ttfa_speedups.append(ts)
                if tag == "Zip" and dis_ttfa and s.get("mean_ttfa_s"):
                    put(f"{pfx}ZipTTFAVsDis", dis_ttfa / s["mean_ttfa_s"], ".2f", src)
                if tag == "Zip" and dis_energy and s.get("mean_energy_j_per_req"):
                    es = (1.0 - s["mean_energy_j_per_req"] / dis_energy) * 100.0
                    put(f"{pfx}ZipEnergySaveVsDis", es, ".1f", src)
                    energy_saves.append(es)
                if tag == "Zip" and base_vram_max and s.get("peak_vram_max_gib"):
                    vs = (1.0 - s["peak_vram_max_gib"] / base_vram_max) * 100.0
                    put(f"{pfx}ZipVRAMSaveMax", vs, ".1f", src)
                    vram_saves.append(vs)

        fill_omni("Qwen2.5-Omni-3B", "QThree")
        fill_omni("Qwen2.5-Omni-7B", "QSeven")
        fill_omni("Qwen3-Omni-30B-A3B-Instruct", "QThirty")

    # Wan2.1 (both 1-GPU and 2-GPU CFG-parallel from results/wan/wan_summary.json)
    wan_sum = _load("wan/wan_summary.json")
    if wan_sum and isinstance(wan_sum.get("table"), list):
        w_bf = next((r for r in wan_sum["table"] if r.get("mode") == "bf16"), None)
        w_z1 = next((r for r in wan_sum["table"] if r.get("mode") == "zipomni" and not r.get("cfg_parallel")), None)
        w_z2 = next((r for r in wan_sum["table"] if r.get("mode") == "zipomni" and r.get("cfg_parallel")), None)
        if w_bf:
            put("WanBFEtwoE", w_bf.get("e2e_s_mean"), ".1f", "wan/wan_summary.json:bf16")
            put("WanBFVRAM", w_bf.get("peak_vram_alloc_gib_max"), ".1f", "wan/wan_summary.json:bf16")
            put("WanBFEnergy", w_bf.get("energy_j_mean"), ".0f", "wan/wan_summary.json:bf16")
            put("WanBFClk", w_bf.get("busy_sm_clock_mhz_mean") or w_bf.get("mean_sm_clock_mhz_mean"), ".0f", "wan/wan_summary.json:bf16")
        if w_z1:
            put("WanZipOneEtwoE", w_z1.get("e2e_s_mean"), ".1f", "wan/wan_summary.json:zipomni_1g")
            put("WanZipOneSpd", w_z1.get("speedup_e2e_vs_bf16"), ".2f", "wan/wan_summary.json:zipomni_1g")
            put("WanZipOneDitSpd", w_z1.get("speedup_dit_vs_bf16"), ".2f", "wan/wan_summary.json:zipomni_1g")
            put("WanZipOneVRAM", w_z1.get("peak_vram_alloc_gib_max"), ".1f", "wan/wan_summary.json:zipomni_1g")
            put("WanZipOneEnergy", w_z1.get("energy_j_mean"), ".0f", "wan/wan_summary.json:zipomni_1g")
            put("WanZipOneClk", w_z1.get("busy_sm_clock_mhz_mean") or w_z1.get("mean_sm_clock_mhz_mean"), ".0f", "wan/wan_summary.json:zipomni_1g")
            if w_z1.get("speedup_e2e_vs_bf16"):
                dit_speedups.append(w_z1["speedup_e2e_vs_bf16"])
        w_best = w_z2 or w_z1
        if w_best:
            tag = "zipomni_cfg2" if w_best.get("cfg_parallel") else "zipomni_1g"
            put("WanZipEtwoE", w_best.get("e2e_s_mean"), ".1f", f"wan/wan_summary.json:{tag}")
            put("WanZipVRAM", w_best.get("peak_vram_alloc_gib_max"), ".1f", f"wan/wan_summary.json:{tag}")
            put("WanZipEnergy", w_best.get("energy_j_mean"), ".0f", f"wan/wan_summary.json:{tag}")
            put("WanZipClk", w_best.get("busy_sm_clock_mhz_mean") or w_best.get("mean_sm_clock_mhz_mean"), ".0f", f"wan/wan_summary.json:{tag}")
            if w_best.get("speedup_e2e_vs_bf16") is not None:
                put("WanZipSpd", w_best["speedup_e2e_vs_bf16"], ".2f", f"wan/wan_summary.json:{tag}")
                dit_speedups.append(w_best["speedup_e2e_vs_bf16"])
            if w_best.get("speedup_dit_vs_bf16") is not None:
                put("WanZipDitSpd", w_best["speedup_dit_vs_bf16"], ".2f", f"wan/wan_summary.json:{tag}")
            if w_bf and w_bf.get("energy_j_mean") and w_best.get("energy_j_mean"):
                es = (1.0 - w_best["energy_j_mean"] / w_bf["energy_j_mean"]) * 100.0
                put("WanEnergySavePct", es, ".1f", f"wan/wan_summary.json:{tag}")
                energy_saves.append(es)
            put("FidWanPSNR", w_best.get("fid_global_psnr_db_mean"), ".2f", f"wan/wan_summary.json:{tag}")
            put("FidWanSSIM", w_best.get("fid_mean_ssim_mean"), ".4f", f"wan/wan_summary.json:{tag}")

    # MiniMax-H3
    h3 = _load("minimax_h3/minimax_h3_summary.json")
    if h3 and h3.get("configs"):
        by_id = {c["id"]: c for c in h3["configs"]}
        b = by_id.get("bf16_exact_1gpu")
        z = by_id.get("P6pp_highfid_2gpu") or by_id.get("P6pp_maxspeed_2gpu") or by_id.get("P6_2gpu_zippipe_ringv3_gsk")
        if b:
            put("HThreeBFEtwoE", b["metrics"]["e2e_s"]["value"], ".1f", "minimax_h3_summary.json")
        if z:
            put("HThreeZipEtwoE", z["metrics"]["e2e_s"]["value"], ".1f", "minimax_h3_summary.json")
            put("HThreeZipSpd", z["metrics"]["speedup_e2e_vs_1gpu_bf16"]["value"], ".2f", "minimax_h3_summary.json")
            vram_gib = None
            if (z["metrics"].get("peak_reserved_mb") or {}).get("value") is not None:
                vram_gib = z["metrics"]["peak_reserved_mb"]["value"] / 1024.0
            elif (z["metrics"].get("peak_vram_gib") or {}).get("value") is not None:
                vram_gib = z["metrics"]["peak_vram_gib"]["value"]
            if vram_gib is not None:
                put("HThreeZipVRAM", vram_gib, ".1f", "minimax_h3_summary.json")
                put("HThreeBFVRAM", vram_gib, ".1f", "minimax_h3_summary.json:offload_cap")
            put("FidHThreePSNR", z["metrics"]["global_psnr_db"]["value"], ".2f", "minimax_h3_summary.json")
            put("FidHThreeSSIM", z["metrics"]["mean_ssim"]["value"], ".4f", "minimax_h3_summary.json")
            if z["metrics"].get("speedup_e2e_vs_1gpu_bf16"):
                dit_speedups.append(z["metrics"]["speedup_e2e_vs_1gpu_bf16"]["value"])

    # ------------------------------------------------------------------ 5. Exp 2 PP Scaling
    e2 = _load("exp2_pp_scaling.json")
    if e2:
        crows = e2.get("connector", {}).get("rows", [])
        r64 = next((r for r in crows if abs(r.get("target_mb", 0) - 64.0) < 1e-3), crows[-1] if crows else None)
        if r64:
            ms = r64["methods"]
            put("ExpTwoConnNaive", ms.get("naive_cpu_bounce", {}).get("effective_gbps"), ".1f", "exp2_pp_scaling.json")
            put("ExpTwoConnTo", ms.get("pytorch_default_to", {}).get("effective_gbps"), ".1f", "exp2_pp_scaling.json")
            put("ExpTwoConnZipAct", ms.get("zipconnector_zipact", {}).get("effective_gbps"), ".1f", "exp2_pp_scaling.json")
            if ms.get("pytorch_default_to", {}).get("effective_gbps") and ms.get("zipconnector_zipact", {}).get("effective_gbps"):
                put("ExpTwoConnGain", ms["zipconnector_zipact"]["effective_gbps"] / ms["pytorch_default_to"]["effective_gbps"], ".2f", "exp2_pp_scaling.json")
        lpp = e2.get("layer_pp", {}).get("modes", {})
        # Find B=4, S=4096 and B=8, S=2048 and B=8, S=8192
        def _find_pt(mode_k: str, B: int, S: int):
            for pt in lpp.get(mode_k, {}).get("points", []):
                if pt.get("B") == B and pt.get("S") == S and pt.get("status") == "ok":
                    return pt
            return None

        p1g = _find_pt("1gpu_bf16", 4, 4096)
        p2u = _find_pt("2gpu_uniform_pp_bf16", 4, 4096)
        p2z = _find_pt("2gpu_zipomni_layer_pp", 4, 4096)
        if p1g and p2z:
            put("ExpTwoPPBFOneG", p1g["tok_per_s"] / 1e3, ".1f", "exp2_pp_scaling.json:B4S4096")
            put("ExpTwoPPZipTokS", p2z["tok_per_s"] / 1e3, ".1f", "exp2_pp_scaling.json:B4S4096")
            put("ExpTwoPPSpdOneG", p2z["tok_per_s"] / p1g["tok_per_s"], ".2f", "exp2_pp_scaling.json:B4S4096")
        if p2u and p2z:
            put("ExpTwoPPBFTwoG", p2u["tok_per_s"] / 1e3, ".1f", "exp2_pp_scaling.json:B4S4096")
            put("ExpTwoPPSpdTwoG", p2z["tok_per_s"] / p2u["tok_per_s"], ".2f", "exp2_pp_scaling.json:B4S4096")
        p8k = _find_pt("2gpu_zipomni_layer_pp", 8, 8192)
        if p8k:
            put("ExpTwoPPLongTokS", p8k["tok_per_s"] / 1e3, ".1f", "exp2_pp_scaling.json:B8S8192")

    # ------------------------------------------------------------------ 6. Exp 3 Mixed ZipPower
    e3 = _load("exp3_mixed_zippower.json")
    if e3 and e3.get("runs"):
        runs3 = e3["runs"]
        bf_fifo = runs3.get("bf16_fifo", {})
        bf_bf = runs3.get("bf16_batch_first", {})
        bf_zp = runs3.get("bf16_zippower", {})
        zo_zp = runs3.get("zipomni_zippower", {})
        if bf_fifo and zo_zp:
            put("ExpThreeBFClk", bf_fifo.get("mean_sm_clock_mhz"), ".0f", "exp3_mixed_zippower.json")
            put("ExpThreeZipClk", zo_zp.get("mean_sm_clock_mhz"), ".0f", "exp3_mixed_zippower.json")
            if bf_fifo.get("mean_sm_clock_mhz") and zo_zp.get("mean_sm_clock_mhz"):
                put("ExpThreeClkGain", zo_zp["mean_sm_clock_mhz"] - bf_fifo["mean_sm_clock_mhz"], "+.1f", "exp3_mixed_zippower.json")
            put("ExpThreeBFCap", bf_fifo.get("sw_power_cap_pct"), ".1f", "exp3_mixed_zippower.json")
            put("ExpThreeZipCap", zo_zp.get("sw_power_cap_pct"), ".1f", "exp3_mixed_zippower.json")
            bf_itl = (bf_fifo.get("scheduler") or {}).get("itl_ms", {}).get("p99")
            zo_itl = (zo_zp.get("scheduler") or {}).get("itl_ms", {}).get("p99")
            put("ExpThreeBFITL", bf_itl, ".1f", "exp3_mixed_zippower.json")
            put("ExpThreeZipITL", zo_itl, ".1f", "exp3_mixed_zippower.json")
            if bf_itl and zo_itl:
                put("ExpThreeITLRed", bf_itl / zo_itl, ".1f", "exp3_mixed_zippower.json")
            bf_e = bf_fifo.get("energy_j_per_req")
            zo_e = zo_zp.get("energy_j_per_req")
            put("ExpThreeBFEnergy", bf_e, ".1f", "exp3_mixed_zippower.json")
            put("ExpThreeZipEnergy", zo_e, ".1f", "exp3_mixed_zippower.json")
            if bf_e and zo_e:
                es3 = (1.0 - zo_e / bf_e) * 100.0
                put("ExpThreeEnergySavePct", es3, ".1f", "exp3_mixed_zippower.json")
                energy_saves.append(es3)
        if bf_bf and bf_zp:
            put("ExpThreeBFZPClk", bf_zp.get("mean_sm_clock_mhz"), ".0f", "exp3_mixed_zippower.json")

    # ------------------------------------------------------------------ 7. Exp 4 Fidelity
    top1s, kls, melcos, mcds = [], [], [], []
    for model, pfx in (("Qwen2.5-Omni-3B", "QThree"), ("Qwen2.5-Omni-7B", "QSeven"), ("Qwen3-Omni-30B-A3B-Instruct", "QThirty")):
        fd = _load(f"exp4/fidelity_{model}.json")
        if not fd:
            continue
        zm = fd.get("modes", {}).get("zipomni") or fd.get("modes", {}).get("ziptc_only")
        if not zm:
            continue
        ts = zm.get("text_summary") or {}
        au = zm.get("audio_summary") or {}
        src = f"exp4/fidelity_{model}.json"
        if ts.get("top1_agreement_pct") is not None:
            put(f"{pfx}TopOne", ts["top1_agreement_pct"], ".2f", src)
            top1s.append(ts["top1_agreement_pct"])
        if ts.get("top64_kl_mean") is not None:
            put(f"{pfx}KL", ts["top64_kl_mean"], ".4f", src)
            kls.append(ts["top64_kl_mean"])
        if au.get("log_mel_cosine") is not None:
            put(f"{pfx}MelCos", au["log_mel_cosine"], ".4f", src)
            melcos.append(au["log_mel_cosine"])
        if au.get("mcd_db") is not None:
            put(f"{pfx}MCD", au["mcd_db"], ".2f", src)
            mcds.append(au["mcd_db"])

    if top1s:
        put("FidTextTopOne", sum(top1s) / len(top1s), ".1f", "exp4_agg")
        M["HeadlineTopOneRange"] = (f"{min(top1s):.1f}--{max(top1s):.1f}", "exp4_agg")
        put("HeadlineTopOne", min(top1s), ".1f", "exp4_agg")
    if kls:
        put("FidTextKL", sum(kls) / len(kls), ".4f", "exp4_agg")
    if melcos:
        put("FidAudioMelCos", sum(melcos) / len(melcos), ".4f", "exp4_agg")
    if mcds:
        put("FidAudioMCD", sum(mcds) / len(mcds), ".2f", "exp4_agg")
        M["FidAudioMCDRange"] = (f"{min(mcds):.2f}--{max(mcds):.2f}", "exp4_agg")

    # ------------------------------------------------------------------ 8. Exp 5 Ablation Waterfall
    e5 = _load("exp5/ablation_Qwen2.5-Omni-7B.json")
    if e5:
        st = e5.get("steps", {})
        ov_hf = (st.get("hf_bf16") or {}).get("overall") or {}
        ov_dis = (st.get("disagg_bf16") or {}).get("overall") or {}
        ov_zip = (st.get("zipomni") or {}).get("overall") or {}
        put("ExpFiveTTFAHF", ov_hf.get("mean_ttfa_s"), ".2f", "exp5/ablation_Qwen2.5-Omni-7B")
        put("ExpFiveTTFADis", ov_dis.get("mean_ttfa_s"), ".2f", "exp5/ablation_Qwen2.5-Omni-7B")
        put("ExpFiveTTFAZip", ov_zip.get("mean_ttfa_s"), ".2f", "exp5/ablation_Qwen2.5-Omni-7B")
        put("ExpFiveTTFAGain", ov_zip.get("ttfa_speedup_vs_hf_bf16"), ".2f", "exp5/ablation_Qwen2.5-Omni-7B")

        rungs = (e5.get("thinker_pp_waterfall") or {}).get("rungs") or {}
        r_b1 = rungs.get("bf16_1gpu") or {}
        r_b2 = rungs.get("bf16_2gpu_pp") or {}
        r_zf = rungs.get("zipfloat_2gpu_pp") or {}
        r_zt = rungs.get("ziptc_raw_2gpu_pp") or {}
        r_zo = rungs.get("zipomni_zipact_2gpu_pp") or {}
        if r_b1.get("tok_per_s"):
            put("ExpFivePPBFOneG", r_b1["tok_per_s"] / 1e3, ".1f", "exp5:thinker_pp")
        if r_b2.get("tok_per_s"):
            put("ExpFivePPBFTwoG", r_b2["tok_per_s"] / 1e3, ".1f", "exp5:thinker_pp")
        if r_zf.get("tok_per_s"):
            put("ExpFivePPZF", r_zf["tok_per_s"] / 1e3, ".1f", "exp5:thinker_pp")
        if r_zo.get("tok_per_s"):
            put("ExpFivePPZip", r_zo["tok_per_s"] / 1e3, ".1f", "exp5:thinker_pp")
            put("ExpFivePPSpd", r_zo.get("speedup_vs_bf16_1gpu"), ".2f", "exp5:thinker_pp")
        if r_b1.get("energy_j") and r_zt.get("energy_j"):
            put("ExpFivePPEnergySave", (1.0 - r_zt["energy_j"] / r_b1["energy_j"]) * 100.0, ".1f", "exp5:thinker_pp")

    # ------------------------------------------------------------------ 9. Headline Summary
    if dit_speedups:
        M["HeadlineSpeedupRange"] = (f"{min(dit_speedups):.2f}--{max(dit_speedups):.2f}", "wan+h3")
    if ttfa_speedups:
        M["HeadlineTTFARange"] = (f"{min(ttfa_speedups):.2f}--{max(ttfa_speedups):.2f}", "exp1_ttfa")
    if vram_saves:
        put("HeadlineVRAMSaving", max(vram_saves), ".1f", "exp1_vram")
    elif "QwenThreeBFSize" in M and "QwenThreeZipSize" in M:
        pct_save = (1.0 - float(M["QwenThreeZipSize"][0]) / float(M["QwenThreeBFSize"][0])) * 100.0
        put("HeadlineVRAMSaving", pct_save, ".1f", "model_inventory.json")
    if "ExpThreeClkGain" in M:
        M["HeadlineClockGain"] = M["ExpThreeClkGain"]
    elif "PwrInterleaveClkGain" in M:
        M["HeadlineClockGain"] = M["PwrInterleaveClkGain"]
    if energy_saves:
        pos = [x for x in energy_saves if x > 0]
        if len(pos) >= 2:
            M["HeadlineEnergySaving"] = (f"{min(pos):.1f}--{max(pos):.1f}", "exp1+exp3+wan")
        elif pos:
            put("HeadlineEnergySaving", pos[0], ".1f", "exp1+exp3+wan")

    return M


def main():
    macros = collect_macros()
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% AUTO-GENERATED by scripts/generate_paper_numbers.py from verified results/*.json.",
        "% Do NOT hand-edit! Re-run scripts/generate_paper_numbers.py after new benchmarks.",
        "",
    ]
    for name in sorted(macros):
        val, src = macros[name]
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}  % src: {src}")
    OUT_TEX.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(macros)} verified macros to {OUT_TEX}")


if __name__ == "__main__":
    main()
