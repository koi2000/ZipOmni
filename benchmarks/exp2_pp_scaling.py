"""Exp 2: Pipeline Parallelism Scaling & ZipConnector Evaluation.

Measures:
  Part A (Inter-GPU Connector Microbenchmark on P2P=False 2x RTX 4090):
    Payload sizes 1 MB .. 64 MB comparing:
      * naive_cpu_bounce   (`t.cpu().to('cuda:1')`)
      * pytorch_to_default (`t.to('cuda:1')` — driver host-staged copy on P2P=False)
      * zipconnector_raw   (`ZipConnector(codec='none')`, ZipPipe-SHM / double-buffered DMA)
      * zipconnector_zipfloat (`ZipConnector(codec='zipfloat')`, ~1.45x bit-exact wire compression)
      * zipconnector_zipact   (`ZipConnector(codec='zipact')`, ~1.96x block INT8 wire compression)
  Part B (Thinker Layer-PP Scaling across Batch B in {1,2,4,8} and Seq Len S in {1024..16384}):
    Real `Qwen2.5-Omni-7B` (28L, H=3584) or `Qwen2.5-Omni-3B` (36L, H=2048) Thinker decoder:
      * 1gpu_bf16               (single GPU monolithic)
      * 2gpu_naive_bf16         (HF device_map-style sequential LayerSplit, uncompressed .to())
      * 2gpu_uniform_pp_bf16    (ZipPPEngine 1F1B micro-batched, uniform [L/2, L/2], raw transfer)
      * 2gpu_zipomni_layer_pp   (ZipLinear+ZipAttn + ZipPPEngine 1F1B + Freq-Balanced PP + ZipConnector/ZipAct)
  Part C (Stage-PP Streaming Scaling on Full Omni Pipeline):
    1-GPU Sequential BF16 vs 2-GPU Disagg Stage-PP BF16 vs 2-GPU ZipOmni Stage-PP.

Usage (wrap with flock):
  flock /tmp/zipomni_gpu.lock /data/koi/h3/venv/bin/python benchmarks/exp2_pp_scaling.py \\
      --model Qwen2.5-Omni-7B --parts connector,layer_pp
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.common import (  # noqa: E402
    MODELS,
    Telemetry,
    cuda_sync_all,
    peak_vram_gib,
    reset_peak_vram,
    save_result,
)
from zipomni.adapters.qwen_omni import QwenOmniAdapter  # noqa: E402
from zipomni.config import PPConfig, PrecisionPolicy  # noqa: E402


# ============================================================ Part A: Connector
def bench_connector(sizes_mb=(1, 4, 8, 16, 32, 64), iters: int = 30, warmup: int = 5) -> dict[str, Any]:
    if torch.cuda.device_count() < 2:
        return {"skipped": True, "reason": "<2 GPUs"}

    d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
    p2p = bool(torch.cuda.can_device_access_peer(0, 1))
    methods: dict[str, Any] = {
        "naive_cpu_bounce": lambda t: t.cpu().to(d1),
        "pytorch_default_to": lambda t: t.to(d1),
    }

    try:
        from zipomni.runtime.connector import ZipConnector  # type: ignore

        for codec, label in [("none", "zipconnector_raw"),
                             ("zipfloat", "zipconnector_zipfloat"),
                             ("zipact", "zipconnector_zipact")]:
            try:
                conn = ZipConnector("cuda:0", "cuda:1", codec=codec)
                methods[label] = conn.transfer
            except Exception as e:
                methods[f"{label}__error"] = str(e)
    except Exception as e:
        methods["zipconnector_import_error"] = str(e)

    rows = []
    for mb in sizes_mb:
        # Shape [rows, 3584] in BF16 (2 B/elem) ~ mb MiB
        n_elem = (mb * (1 << 20)) // 2
        cols = 3584
        rows_dim = max(1, n_elem // cols)
        src = torch.randn((rows_dim, cols), device=d0, dtype=torch.bfloat16)
        n_bytes = src.numel() * src.element_size()
        ref_d1 = src.to(d1)
        entry: dict[str, Any] = {"target_mb": mb, "actual_mib": n_bytes / (1 << 20), "shape": [rows_dim, cols], "methods": {}}

        for name, fn in methods.items():
            if not callable(fn):
                entry["methods"][name] = {"error": fn}
                continue
            try:
                for _ in range(warmup):
                    y = fn(src)
                cuda_sync_all()
                t0 = time.perf_counter()
                for _ in range(iters):
                    y = fn(src)
                cuda_sync_all()
                dt = (time.perf_counter() - t0) / iters
                rel_l2 = float((y.float() - ref_d1.float()).norm().item() / max(ref_d1.float().norm().item(), 1e-12))
                entry["methods"][name] = {
                    "latency_ms": dt * 1e3,
                    "effective_gbps": (n_bytes / dt) / 1e9,
                    "rel_l2": rel_l2,
                    "bit_exact": bool(torch.equal(y, ref_d1)),
                }
            except Exception as e:
                entry["methods"][name] = {"error": repr(e)}
        rows.append(entry)
        m_str = " | ".join(
            f"{k}={v['effective_gbps']:.1f}GB/s"
            for k, v in entry["methods"].items()
            if isinstance(v, dict) and "effective_gbps" in v
        )
        print(f"  {mb:>2d} MiB: {m_str}", flush=True)
        del src, ref_d1
    torch.cuda.empty_cache()
    return {"p2p_capable": p2p, "rows": rows}


# ============================================================ Part B: Layer-PP
def _run_prefill_timed(fn, warmup: int = 2, iters: int = 5, devices=(0, 1)) -> dict[str, Any]:
    reset_peak_vram()
    for _ in range(warmup):
        fn()
    cuda_sync_all()
    times = []
    with Telemetry(devices=list(devices), hz=10.0) as tel:
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            cuda_sync_all()
            times.append(time.perf_counter() - t0)
    mean_s = sum(times) / len(times)
    return {
        "mean_s": mean_s,
        "min_s": min(times),
        "times_s": times,
        "peak_vram_gib": peak_vram_gib(),
        "telemetry": tel.result,
    }


def _make_thinker_inputs(ad: QwenOmniAdapter, B: int, S: int, dev: torch.device):
    """Build inputs_embeds, position_embeddings, causal_mask for Thinker decoder layers."""
    cfg = ad.thinker.model.config
    H = cfg.hidden_size
    x = torch.randn((B, S, H), device=dev, dtype=torch.bfloat16)
    pos = torch.arange(S, device=dev).view(1, 1, S).expand(3, B, S)
    pos_emb = ad.thinker.model.rotary_emb(x, pos)
    return x, pos_emb


def _make_layer_caller(ad: QwenOmniAdapter, base_pos_emb: tuple[torch.Tensor, torch.Tensor]):
    """Adapter-level layer_call compatible with ZipPPEngine for Qwen2.5 / Qwen3 Thinker layers.

    Caches rotary (cos, sin) per (device, B_mb, S, dtype) so ZipPPEngine never copies pos_emb
    across PCIe during timed runs.
    """
    pos_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
    cos_src, sin_src = base_pos_emb

    def layer_call(layer, h: torch.Tensor, **kw):
        B, S, _ = h.shape
        dev = h.device
        key = (dev, B, S, h.dtype)
        if key not in pos_cache:
            if cos_src.ndim == 4:
                cos_b = cos_src[:, :B] if cos_src.shape[1] >= B else cos_src[:, :1].expand(-1, B, -1, -1)
                sin_b = sin_src[:, :B] if sin_src.shape[1] >= B else sin_src[:, :1].expand(-1, B, -1, -1)
            else:
                cos_b = cos_src[:B] if cos_src.shape[0] >= B else cos_src[:1].expand(B, -1, -1)
                sin_b = sin_src[:B] if sin_src.shape[0] >= B else sin_src[:1].expand(B, -1, -1)
            pos_cache[key] = (cos_b.to(dev).contiguous(), sin_b.to(dev).contiguous())
        cos_d, sin_d = pos_cache[key]
        out = layer(
            h,
            attention_mask=None,  # SDPA is_causal=True path when mask is None & q_len == kv_len
            position_embeddings=(cos_d, sin_d),
            use_cache=False,
        )
        return out[0] if isinstance(out, tuple) else out

    return layer_call


def bench_layer_pp_scaling(
    model_name: str,
    batches: list[int],
    seq_lens: list[int],
    modes: list[str],
    iters: int = 4,
) -> dict[str, Any]:
    """Compare 1-GPU BF16, 2-GPU Naive Sequential, 2-GPU Uniform PP BF16, and 2-GPU ZipOmni Layer-PP."""
    model_path = MODELS / model_name
    out: dict[str, Any] = {"model": model_name, "batches": batches, "seq_lens": seq_lens, "modes": {}}

    # Calibrate GPUs once for Freq-Balanced PP split
    freq_split = None
    cal_report = None
    if torch.cuda.device_count() >= 2 and "2gpu_zipomni_layer_pp" in modes:
        try:
            from zipomni.power.governor import ZipPowerGovernor

            gov = ZipPowerGovernor(devices=[0, 1])
            cal = gov.calibrate_gpus(duration_s=2.5, int8=True)
            cal_report = cal.to_dict()
            # Resolve layer count from config.json without loading model yet
            cfg_j = json.loads((model_path / "config.json").read_text())
            n_layers = cfg_j["thinker_config"]["text_config"]["num_hidden_layers"]
            freq_split = gov.pp_split(n_layers=n_layers)
            out["calibration"] = cal_report
            out["freq_balanced_split"] = freq_split
        except Exception as e:
            out["calibration_error"] = repr(e)

    for mode in modes:
        print(f"\n=== Exp2 Layer-PP: {model_name} mode={mode} ===", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        mode_res: dict[str, Any] = {"mode": mode, "points": []}
        try:
            placement = "single" if mode == "1gpu_bf16" else "layer_split"
            # For ZipPPEngine modes we load on CPU so ZipLinear/ZipPPEngine place partitions cleanly
            load_cpu = mode in ("2gpu_uniform_pp_bf16", "2gpu_zipomni_layer_pp")
            ad = QwenOmniAdapter(
                model_path,
                placement=placement,
                enable_talker=False,
                attn_implementation="sdpa",
                load_device="cpu" if load_cpu else None,
            ).load()
        except torch.cuda.OutOfMemoryError as e:
            mode_res["error"] = f"oom_on_load: {e}"
            out["modes"][mode] = mode_res
            continue

        layers = ad.thinker.model.layers
        n_layers = len(layers)
        pp_engine = None
        devices = (0,) if mode == "1gpu_bf16" else (0, 1)

        if mode in ("2gpu_uniform_pp_bf16", "2gpu_zipomni_layer_pp"):
            try:
                from zipomni.runtime.pp_engine import ZipPPEngine  # type: ignore

                split = tuple(freq_split) if (mode == "2gpu_zipomni_layer_pp" and freq_split) else None
                if mode == "2gpu_zipomni_layer_pp":
                    policy = PrecisionPolicy(linear_mode="auto", attn_mode="auto", moe_mode="ziptc")
                    ad.apply_precision(
                        policy,
                        stages=("thinker",),
                        layer_split=list(split) if split is not None else None,
                    )
                ad.thinker.model.rotary_emb.to("cuda:0")
                codec = "zipact" if mode == "2gpu_zipomni_layer_pp" else "none"
                pp_cfg = PPConfig(
                    devices=("cuda:0", "cuda:1"),
                    layer_split=split,
                    num_microbatches=4,
                    schedule="1f1b",
                    wire_codec=codec,
                )
                # Keep transfer=None so ZipPPEngine uses its built-in async ZipConnector (send_async/wait)
                pp_engine = ZipPPEngine(
                    layers=layers, cfg=pp_cfg, transfer=None, layer_call=None
                )
                mode_res["layer_split"] = list(pp_engine.split)
                mode_res["wire_codec"] = codec
            except Exception as e:
                mode_res["error"] = f"pp_engine_setup_failed: {e!r}"
                out["modes"][mode] = mode_res
                del ad
                gc.collect()
                torch.cuda.empty_cache()
                continue

        for B in batches:
            for S in seq_lens:
                try:
                    with torch.no_grad():
                        x, pos_emb = _make_thinker_inputs(ad, B, S, torch.device("cuda:0"))
                        lcall = _make_layer_caller(ad, pos_emb)
                        if pp_engine is not None:
                            pp_engine.layer_call = lcall
                            pp_engine.cfg.num_microbatches = min(max(B, 1), 4)

                            def step():
                                return pp_engine(x)
                        else:
                            def step():
                                h = x
                                for layer in layers:
                                    h = lcall(layer, h)
                                return h

                        res = _run_prefill_timed(step, warmup=1, iters=iters, devices=devices)
                    tok_per_s = (B * S) / max(res["mean_s"], 1e-9)
                    pt = {
                        "B": B, "S": S, "total_tokens": B * S, "status": "ok",
                        "tok_per_s": tok_per_s, **res,
                    }
                    if pp_engine is not None and hasattr(pp_engine, "stats"):
                        pt["pp_stats"] = pp_engine.stats()
                    mode_res["points"].append(pt)
                    print(f"  {mode} B={B} S={S}: {res['mean_s']*1e3:.1f} ms ({tok_per_s:,.0f} tok/s) vram={res['peak_vram_gib']}", flush=True)
                except torch.cuda.OutOfMemoryError as e:
                    cuda_sync_all()
                    torch.cuda.empty_cache()
                    mode_res["points"].append({"B": B, "S": S, "total_tokens": B * S, "status": "oom", "error": str(e)})
                    print(f"  {mode} B={B} S={S}: OOM", flush=True)
                except Exception as e:
                    cuda_sync_all()
                    mode_res["points"].append({"B": B, "S": S, "total_tokens": B * S, "status": "error", "error": repr(e)})
                    print(f"  {mode} B={B} S={S}: ERR {e!r}", flush=True)
                finally:
                    step = lcall = x = pos_emb = None
                    if pp_engine is not None:
                        pp_engine.layer_call = None

        # Micro-batch sweep M in {1, 2, 4, 8} at B=8, S=2048 for PP modes
        if pp_engine is not None and 8 in batches and 2048 in seq_lens:
            mb_sweep = []
            try:
                with torch.no_grad():
                    x_mb, pos_mb = _make_thinker_inputs(ad, 8, 2048, torch.device("cuda:0"))
                    pp_engine.layer_call = _make_layer_caller(ad, pos_mb)
                    for M in (1, 2, 4, 8):
                        pp_engine.cfg.num_microbatches = M
                        res_mb = _run_prefill_timed(lambda: pp_engine(x_mb), warmup=1, iters=iters, devices=devices)
                        tok_s = (8 * 2048) / max(res_mb["mean_s"], 1e-9)
                        mb_sweep.append({
                            "M": M, "B": 8, "S": 2048, "tok_per_s": tok_s,
                            "mean_s": res_mb["mean_s"], "pp_stats": pp_engine.stats(),
                            "peak_vram_gib": res_mb["peak_vram_gib"],
                        })
                        print(f"  {mode} MB-sweep B=8 S=2048 M={M}: {res_mb['mean_s']*1e3:.1f} ms ({tok_s:,.0f} tok/s) bubble={pp_engine.stats().get('bubble_fraction')}", flush=True)
                    del x_mb, pos_mb
                    pp_engine.layer_call = None
            except Exception as e:
                mb_sweep.append({"error": repr(e)})
            mode_res["microbatch_sweep"] = mb_sweep

        out["modes"][mode] = mode_res
        step = lcall = x = pos_emb = layers = None
        del ad, pp_engine
        gc.collect()
        cuda_sync_all()
        torch.cuda.empty_cache()

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-Omni-7B")
    ap.add_argument("--parts", default="connector,layer_pp")
    ap.add_argument("--batches", default="1,2,4,8")
    ap.add_argument("--seq-lens", default="1024,2048,4096,8192")
    ap.add_argument("--modes", default="1gpu_bf16,2gpu_naive_bf16,2gpu_uniform_pp_bf16,2gpu_zipomni_layer_pp")
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--out", default="exp2_pp_scaling.json")
    args = ap.parse_args()

    parts = {x.strip() for x in args.parts.split(",") if x.strip()}
    payload: dict[str, Any] = {"experiment": "exp2_pp_scaling"}
    if "connector" in parts:
        print("=== Exp2 Part A: ZipConnector Microbenchmark ===", flush=True)
        payload["connector"] = bench_connector()
    if "layer_pp" in parts:
        batches = [int(x) for x in args.batches.split(",") if x.strip()]
        seq_lens = [int(x) for x in args.seq_lens.split(",") if x.strip()]
        modes = [x.strip() for x in args.modes.split(",") if x.strip()]
        payload["layer_pp"] = bench_layer_pp_scaling(args.model, batches, seq_lens, modes, iters=args.iters)
    p = save_result(args.out, payload)
    print("Saved:", p)


if __name__ == "__main__":
    main()
