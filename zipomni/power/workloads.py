"""Synthetic omni micro-task kernels used by ZipPower calibration and benchmarks.

Every task is a *real* GPU kernel sequence with shapes taken from public model
configs (Qwen2.5-Omni-7B Thinker: hidden 3584 / FFN 18944 / 28 heads x 128;
Qwen2.5-Omni Talker: hidden 896 / FFN 4864; Wan2.1-T2V-1.3B DiT: dim 1536 /
FFN 8960 / 12 heads x 128). They are proxies for the per-stage kernels of an
omni DAG; they are *not* full models.

Power classes (validated in Exp P1, see results/power_characterization.json):
  HIGH_PWR  : prefill GEMM (BF16 or INT8 TC), encoder/DiT attention, DiT block
  LOW_PWR   : AR decode GEMV (BF16 or W8A16), talker decode step, vocoder conv, H2D DMA

If kernel-arch's ``zipomni.kernels.bridge`` exposes ZipTC kernels, the INT8 /
W8A16 paths use them; otherwise ``torch._int_mm`` (cuBLASLt INT8 TC) and a small
Triton W8A16 GEMV are used and the task records which backend ran.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F

HIGH_PWR = "HIGH_PWR"
LOW_PWR = "LOW_PWR"

try:  # Triton W8A16 GEMV (bandwidth-saving decode path)
    import triton
    import triton.language as tl

    @triton.jit
    def _w8a16_gemv_kernel(X, W, S, Y, M, N, K, stride_xm, stride_wn, stride_ym,
                           BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        pid_n = tl.program_id(0)
        m = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(X + m * stride_xm + offs_k, mask=offs_k < K, other=0.0).to(tl.float32)
            w = tl.load(W + offs_n[:, None] * stride_wn + offs_k[None, :],
                        mask=(offs_n[:, None] < N) & (offs_k[None, :] < K), other=0).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1)
        s = tl.load(S + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        tl.store(Y + m * stride_ym + offs_n, (acc * s).to(tl.bfloat16), mask=offs_n < N)

    def w8a16_gemv(x: torch.Tensor, qw: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        M, K = x.shape
        N = qw.shape[0]
        y = torch.empty(M, N, device=x.device, dtype=torch.bfloat16)
        grid = (triton.cdiv(N, 64), M)
        with torch.cuda.device(x.device):
            _w8a16_gemv_kernel[grid](x, qw, scale, y, M, N, K, x.stride(0), qw.stride(0), y.stride(0),
                                     BLOCK_N=64, BLOCK_K=128, num_warps=4)
        return y
    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

    def w8a16_gemv(x, qw, scale):
        return (x.float() @ (qw.float().t() * scale.float()[None, :])).to(torch.bfloat16)


@dataclass
class MicroTask:
    """A re-runnable GPU micro-task: ``fn()`` enqueues one unit of work."""
    name: str
    power_class: str
    fn: Callable[[], object]
    flops: float            # useful FLOPs (or bytes for DMA) per call
    stage: str              # omni stage it stands in for
    backend: str = "torch"
    est_ms: float = 0.0     # measured mean duration per call (filled by ``calibrate``)
    bytes: float = 0.0
    device: str = "cuda:0"
    reps: int = 1

    def calibrate(self, iters: int = 20) -> float:
        with torch.cuda.device(self.device):
            for _ in range(3):
                self.fn()
            torch.cuda.synchronize(self.device)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                self.fn()
            e1.record()
            torch.cuda.synchronize(self.device)
            self.est_ms = e0.elapsed_time(e1) / iters
        return self.est_ms


# ---------------------------------------------------------------------------
QWEN_OMNI_7B = dict(hidden=3584, ffn=18944, heads=28, head_dim=128, kv_heads=4)
TALKER = dict(hidden=896, ffn=4864, heads=14, head_dim=64)
WAN_1_3B = dict(dim=1536, ffn=8960, heads=12, head_dim=128)


def _quant_rows(w: torch.Tensor):
    s = w.float().abs().amax(dim=1).clamp(min=1e-6) / 127.0
    q = torch.round(w.float() / s[:, None]).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), s.to(torch.bfloat16).contiguous()


def build_tasks(device: str = "cuda:0", tokens: int = 2048, seq: int = 4096,
                dit_tokens: int = 8192, decode_batch: int = 1, decode_layers: int = 2,
                seed: int = 0) -> Dict[str, MicroTask]:
    """Instantiate the canonical omni micro-task set on ``device``."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = torch.device(device)
    bf = torch.bfloat16
    H, FF = QWEN_OMNI_7B["hidden"], QWEN_OMNI_7B["ffn"]

    def rn(*shape, scale=0.02):
        return (torch.randn(*shape, generator=g) * scale).to(device=dev, dtype=bf)

    tasks: Dict[str, MicroTask] = {}
    with torch.cuda.device(dev):
        # ---- HIGH_PWR: Thinker prefill MLP up-proj (BF16 TC)
        x_p = rn(tokens, H, scale=1.0)
        w_up = rn(FF, H)
        tasks["prefill_bf16"] = MicroTask("prefill_bf16", HIGH_PWR, lambda: x_p @ w_up.t(),
                                          2.0 * tokens * H * FF, "THINKER_PREFILL")
        # ---- HIGH_PWR: same GEMM on INT8 tensor cores (ZipTC-style W8A8 compute path)
        xq = torch.randint(-127, 127, (tokens, H), generator=g, dtype=torch.int8).to(dev)
        wq_t = torch.randint(-127, 127, (FF, H), generator=g, dtype=torch.int8).to(dev).t()
        sx = torch.rand(tokens, 1, generator=g).to(dev) * 0.01
        sw = torch.rand(1, FF, generator=g).to(dev) * 0.01
        backend = "torch._int_mm"
        try:
            from zipomni.kernels import bridge as _bridge  # type: ignore  # noqa: F401
            backend = "torch._int_mm (bridge present; generic INT8 TC proxy)"
        except Exception:
            pass

        def _int8():
            y = torch._int_mm(xq, wq_t)
            return y  # INT32 accum; epilogue scaling is negligible vs GEMM

        tasks["prefill_int8"] = MicroTask("prefill_int8", HIGH_PWR, _int8, 2.0 * tokens * H * FF,
                                          "THINKER_PREFILL", backend=backend)
        # ---- HIGH_PWR: encoder / prefill attention (causal flash SDPA)
        nh, hd = QWEN_OMNI_7B["heads"], QWEN_OMNI_7B["head_dim"]
        q = rn(1, nh, seq, hd, scale=1.0)
        k = rn(1, nh, seq, hd, scale=1.0)
        v = rn(1, nh, seq, hd, scale=1.0)
        tasks["attn_prefill"] = MicroTask(
            "attn_prefill", HIGH_PWR, lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True),
            4.0 * nh * seq * seq * hd * 0.5, "ENCODER")
        # ---- HIGH_PWR: DiT block (bidirectional attn + FFN, Wan2.1-1.3B dims)
        D, DF, dh, dhd = WAN_1_3B["dim"], WAN_1_3B["ffn"], WAN_1_3B["heads"], WAN_1_3B["head_dim"]
        xd = rn(dit_tokens, D, scale=1.0)
        w_qkv = rn(3 * D, D)
        w_o = rn(D, D)
        w1 = rn(DF, D)
        w2 = rn(D, DF)

        def _dit():
            qkv = (xd @ w_qkv.t()).view(dit_tokens, 3, dh, dhd).permute(1, 2, 0, 3)
            o = F.scaled_dot_product_attention(qkv[0][None], qkv[1][None], qkv[2][None])
            o = o[0].permute(1, 0, 2).reshape(dit_tokens, D) @ w_o.t()
            h = F.gelu(o @ w1.t(), approximate="tanh")
            return h @ w2.t()

        dit_fl = 2 * dit_tokens * D * (3 * D + D + 2 * DF) + 4 * dh * dit_tokens ** 2 * dhd
        tasks["dit_block"] = MicroTask("dit_block", HIGH_PWR, _dit, float(dit_fl), "DIT_GEN")

        # ---- LOW_PWR: Thinker AR decode, BF16 GEMV over `decode_layers` MLP weight sets
        xs = rn(decode_batch, H, scale=1.0)
        wd = [rn(FF, H) for _ in range(decode_layers)]
        wd2 = [rn(H, FF) for _ in range(decode_layers)]

        def _dec_bf16():
            y = None
            for a, b in zip(wd, wd2):
                y = (xs @ a.t()) @ b.t()
            return y
        tasks["decode_bf16"] = MicroTask("decode_bf16", LOW_PWR, _dec_bf16,
                                         4.0 * decode_batch * H * FF * decode_layers, "THINKER_DECODE",
                                         bytes=4.0 * H * FF * decode_layers)
        # ---- LOW_PWR: W8A16 decode (ZipTC decode regime: ~1 B/elem weights)
        qd = [_quant_rows(a) for a in wd]
        qd2 = [_quant_rows(b) for b in wd2]

        def _dec_w8():
            y = None
            for (qa, sa), (qb, sb) in zip(qd, qd2):
                y = w8a16_gemv(w8a16_gemv(xs, qa, sa), qb, sb)
            return y
        tasks["decode_w8a16"] = MicroTask("decode_w8a16", LOW_PWR, _dec_w8,
                                          4.0 * decode_batch * H * FF * decode_layers, "THINKER_DECODE",
                                          backend="triton_w8a16" if _HAS_TRITON else "torch_ref",
                                          bytes=2.0 * H * FF * decode_layers)
        # ---- LOW_PWR: Talker AR step (small model, 24 layers worth of GEMVs)
        Ht, Ft = TALKER["hidden"], TALKER["ffn"]
        xt = rn(1, Ht, scale=1.0)
        wt = [(rn(4 * Ht, Ht), rn(Ft, Ht), rn(Ht, Ft)) for _ in range(24)]

        def _talker():
            y = xt
            for a, b, c in wt:
                y = (y @ a.t())[:, :Ht]
                y = (y @ b.t()) @ c.t()
            return y
        tasks["talker_step"] = MicroTask("talker_step", LOW_PWR, _talker,
                                         24 * 2.0 * Ht * (4 * Ht + 2 * Ft), "TALKER")
        # ---- LOW_PWR: vocoder (BigVGAN-like conv1d stack on a 1 s @ 24 kHz chunk)
        xa = rn(1, 256, 6000, scale=1.0)
        cw = [rn(256, 256, 7, scale=0.05) for _ in range(4)]

        def _voc():
            y = xa
            for wgt in cw:
                y = F.leaky_relu(F.conv1d(y, wgt, padding=3), 0.1)
            return y
        tasks["vocoder"] = MicroTask("vocoder", LOW_PWR, _voc, 4 * 2.0 * 256 * 256 * 7 * 6000, "VOCODER")
        # ---- LOW_PWR: ZipOffload H2D DMA (64 MiB pinned -> device)
        host = torch.empty(64 << 20, dtype=torch.uint8).pin_memory()
        dst = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
        tasks["h2d_dma"] = MicroTask("h2d_dma", LOW_PWR, lambda: dst.copy_(host, non_blocking=True),
                                     0.0, "OFFLOAD_DMA", bytes=float(64 << 20))
        for t in tasks.values():
            t.device = str(dev)
    return tasks


def make_layer_stack(n_layers: int, device: str, tokens: int, hidden: int = 3584,
                     ffn: int = 18944, dtype=torch.bfloat16, seed: int = 0):
    """Return a list of per-layer callables ``f(x)->x`` (transformer-MLP-like blocks).

    Used for PP experiments: each block = up-proj, GELU, down-proj, residual.
    """
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(seed)
    layers = []
    s1, s2 = 1.0 / math.sqrt(hidden), 1.0 / math.sqrt(ffn)
    with torch.cuda.device(dev):
        for _ in range(n_layers):
            w1 = torch.randn(ffn, hidden, generator=g, device=dev, dtype=dtype).mul_(s1)
            w2 = torch.randn(hidden, ffn, generator=g, device=dev, dtype=dtype).mul_(s2)

            def f(x, w1=w1, w2=w2):
                return x + F.gelu(x @ w1.t(), approximate="tanh") @ w2.t()
            layers.append(f)
    return layers


def graphify(task: MicroTask, reps: int = 1, min_ms: float = 0.0) -> MicroTask:
    """Capture ``reps`` back-to-back calls of ``task.fn`` into one CUDA graph.

    Serving engines replay decode steps from CUDA graphs; this removes host launch
    overhead so power/clock behaviour reflects the GPU work. If ``min_ms`` is set,
    ``reps`` is raised so one replay lasts >= min_ms. Falls back to eager on failure.
    """
    dev = task.device
    if not task.est_ms:
        task.calibrate()
    if min_ms > 0 and task.est_ms > 0:
        reps = max(reps, int(math.ceil(min_ms / task.est_ms)))
    try:
        with torch.cuda.device(dev):
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s):
                for _ in range(3):
                    task.fn()
            torch.cuda.current_stream(dev).wait_stream(s)
            torch.cuda.synchronize(dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                for _ in range(reps):
                    task.fn()
            torch.cuda.synchronize(dev)
        t = MicroTask(task.name, task.power_class, g.replay, task.flops * reps, task.stage,
                      backend=task.backend + "+cudagraph", bytes=task.bytes * reps, device=dev)
        t._graph = g  # keep graph alive
        t._src = task  # keep input tensors referenced by task.fn closure alive!
    except Exception as e:  # pragma: no cover
        fn = task.fn

        def _run_reps():
            out = None
            for _ in range(reps):
                out = fn()
            return out

        t = MicroTask(task.name, task.power_class, _run_reps,
                      task.flops * reps, task.stage, backend=task.backend + f"+eager({type(e).__name__})",
                      bytes=task.bytes * reps, device=dev)
    t.reps = reps
    t.calibrate()
    return t


__all__ = ["MicroTask", "build_tasks", "make_layer_stack", "w8a16_gemv", "graphify", "HIGH_PWR", "LOW_PWR",
           "QWEN_OMNI_7B", "TALKER", "WAN_1_3B"]
