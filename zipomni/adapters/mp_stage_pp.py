"""True GIL-free 2-process Stage-PP runner for Qwen2.5-Omni (GPU0=Enc+Thinker, GPU1=Talker+Vocoder).

Eliminates CPython GIL contention between concurrent Thinker and Talker autoregressive loops:
  * Process 0 (cuda:0): Multimodal encoders + Thinker LLM (`ZipLinear` / `ZipAttention` or BF16).
  * Process 1 (cuda:1): Talker AR codec LM + Token2Wav DiT + BigVGAN vocoder.
  * IPC: POSIX shared-memory queues (`mp.get_context("spawn")`) with optional GPU `ZipAct`
    1.97x wire compression on the prefill hidden-state transfer (`P2P=False` PCIe Gen4).
"""
from __future__ import annotations

import gc
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


# ==================================================================== helpers
def _pack_for_ipc(t: torch.Tensor, use_zipact: bool) -> Any:
    """Move a GPU tensor to CPU pinned/shared memory, optionally ZipAct-compressed (1.97x)."""
    if use_zipact and t.numel() >= 16384 and t.is_cuda:
        from zipomni.kernels.zip_codec import encode_zipact

        with torch.cuda.device(t.device):
            pkt = encode_zipact(t.to(torch.bfloat16))
        return ("zipact", pkt.q.cpu(), pkt.scale.cpu(), pkt.orig_shape, pkt.orig_dtype, pkt.bk,
                pkt.nbytes_raw, pkt.nbytes_wire)
    c = t.detach().cpu()
    return ("raw", c, c.numel() * c.element_size(), c.numel() * c.element_size())


def _unpack_from_ipc(pkt: Any, dst: torch.device) -> tuple[torch.Tensor, int, int]:
    kind = pkt[0]
    if kind == "zipact":
        from zipomni.kernels.zip_codec import ZipActPacket, decode_zipact

        _, q, scale, orig_shape, orig_dtype, bk, raw_b, wire_b = pkt
        with torch.cuda.device(dst):
            zp = ZipActPacket(q=q.to(dst), scale=scale.to(dst), orig_shape=orig_shape, orig_dtype=orig_dtype, bk=bk)
            t = decode_zipact(zp)
        return t, raw_b, wire_b
    _, c, raw_b, wire_b = pkt
    return c.to(dst), raw_b, wire_b


# =================================================================== Worker 0
def _thinker_proc(
    model_path: str,
    mode: str,
    use_zipact: bool,
    req_q: mp.Queue,
    stream_q: mp.Queue,
    ctrl_q: mp.Queue,
):
    """Process 0: owns cuda:0 (Audio/Vision Encoders + Thinker)."""
    import transformers
    from zipomni.adapters.qwen_omni import QwenOmniAdapter, StageProbe
    from zipomni.config import ZipOmniConfig

    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    t_load0 = time.perf_counter()

    ad = QwenOmniAdapter(model_path, placement="single", enable_talker=False,
                         attn_implementation="sdpa", load_device="cpu")
    pcls = getattr(transformers, ad.spec.processor_cls)
    cls = getattr(transformers, ad.spec.model_cls)
    ad.processor = pcls.from_pretrained(ad.path)
    ad.model = cls.from_pretrained(ad.path, dtype=torch.bfloat16,
                                   attn_implementation="sdpa", enable_audio_output=False)
    ad.model.eval()
    if hasattr(ad.model, "disable_talker"):
        ad.model.disable_talker()

    # Load speaker bos tokens cleanly from spk_dict.pt
    spk_path = Path(model_path) / "spk_dict.pt"
    spk_map = torch.load(spk_path, weights_only=True) if spk_path.exists() else {}
    cfg = ad.model.config
    # Talker special text token ids from config
    tk_cfg = cfg.talker_config
    text_eos_id = getattr(tk_cfg, "tts_text_end_token_id", 151861)
    text_pad_id = getattr(tk_cfg, "tts_text_pad_token_id", 151859)

    zip_report = {}
    if mode not in ("bf16", "hf_bf16", "disagg_bf16"):
        zcfg = ZipOmniConfig.preset(mode)
        with torch.cuda.device(dev):
            zip_report = ad.apply_precision(zcfg, stages=("thinker", "audio_encoder", "vision_encoder"))
    ad.model.thinker.to(dev)
    torch.cuda.empty_cache()

    load_s = time.perf_counter() - t_load0
    load_vram = torch.cuda.max_memory_allocated(0) / (1 << 30)
    ctrl_q.put(("READY0", {"load_s": load_s, "load_vram_gib": load_vram, "zip_report": zip_report}))

    embed = ad.thinker.get_input_embeddings()
    eos_e_cpu = embed(torch.tensor([[text_eos_id]], dtype=torch.long, device=dev)).detach().cpu()
    pad_e_cpu = embed(torch.tensor([[text_pad_id]], dtype=torch.long, device=dev)).detach().cpu()

    while True:
        req = req_q.get()
        if req is None:
            break
        prompt_cfg = req["prompt"]
        max_new = req["max_new_tokens"]
        want_audio = req["want_audio"]
        seed = req["seed"]
        speaker = req.get("speaker") or ad.spec.default_speaker

        torch.cuda.reset_peak_memory_stats(0)
        torch.manual_seed(seed)

        images = [prompt_cfg["image"]] if prompt_cfg.get("image") else ()
        audios = [prompt_cfg["audio"]] if prompt_cfg.get("audio") else ()
        videos = [prompt_cfg["video"]] if prompt_cfg.get("video") else ()
        inp = ad.prepare(
            text=prompt_cfg["user_text"],
            images=images, audios=audios, videos=videos,
            audio_output=want_audio,
            use_audio_in_video=bool(prompt_cfg.get("use_audio_in_video", False)),
        )
        use_aiv = bool(inp.get("pixel_values_videos") is not None and inp.get("input_features") is not None)
        input_ids = inp["input_ids"]
        P = int(input_ids.shape[1])

        pr = StageProbe(sync=False)
        pr.attach(ad.thinker.audio_tower, "audio_encoder")
        pr.attach(ad.thinker.visual, "vision_encoder")
        pr.attach(ad.thinker.model, "thinker")

        step_idx = [0]
        fwd_ids: list[torch.Tensor | None] = []
        prefill_emb0: list[torch.Tensor] = []
        prefill_last0: list[torch.Tensor] = []
        t0_wall = time.perf_counter()

        def pre_top(mod, args, kwargs):
            ids = kwargs.get("input_ids")
            fwd_ids.append(ids[:, -1:].detach().cpu() if ids is not None else None)

        def post_model(mod, args, kwargs, out):
            if not want_audio:
                return
            emb = kwargs.get("inputs_embeds")
            last = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            s = step_idx[0]
            step_idx[0] = s + 1
            if s == 0:
                emb0 = emb.detach().clone()
                for key, tok_id in (("input_features", cfg.thinker_config.audio_token_index),
                                    ("pixel_values", cfg.thinker_config.image_token_index),
                                    ("pixel_values_videos", cfg.thinker_config.video_token_index)):
                    if inp.get(key) is not None:
                        emb0[input_ids == tok_id] = 0
                prefill_emb0.append(emb0)
                prefill_last0.append(last.detach())
            elif s == 1:
                bos_id = int(spk_map[speaker]["bos_token"])
                bos_e_cpu = embed(torch.tensor([[bos_id]], dtype=torch.long, device=dev)).detach().cpu()
                prefill_sum = prefill_last0[0] + prefill_emb0[0]
                reply0 = (last.detach() + emb.detach()).cpu()
                mm = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in inp.items()
                      if k in ("image_grid_thw", "video_grid_thw", "video_second_per_grid")}
                mm["use_audio_in_video"] = use_aiv
                if inp.get("feature_attention_mask") is not None:
                    mm["audio_feature_lengths"] = torch.sum(inp["feature_attention_mask"], dim=1).cpu()
                stream_q.put(("INIT", {
                    "t0_wall": t0_wall,
                    "input_ids": input_ids.cpu(),
                    "attention_mask": inp["attention_mask"].cpu() if "attention_mask" in inp else None,
                    "gen0": fwd_ids[1],
                    "bos_id": bos_id,
                    "bos_e": bos_e_cpu,
                    "eos_e": eos_e_cpu,
                    "pad_e": pad_e_cpu,
                    "prefill_pkt": _pack_for_ipc(prefill_sum, use_zipact),
                    "reply0": reply0,
                    "mm": mm,
                    "speaker": speaker,
                    "talker_max_new_tokens": req["talker_max_new_tokens"],
                    "seed": seed,
                }))
                prefill_emb0.clear()
                prefill_last0.clear()
            else:
                stream_q.put(("TOK", s - 2, (last.detach() + emb.detach())[:, -1].cpu()))

        h1 = ad.thinker.register_forward_pre_hook(pre_top, with_kwargs=True)
        h2 = ad.thinker.model.register_forward_hook(post_model, with_kwargs=True)
        try:
            pr.reset()
            with torch.no_grad():
                res = ad.thinker.generate(
                    **inp,
                    max_new_tokens=max_new,
                    do_sample=False,
                    return_dict_in_generate=True,
                    use_audio_in_video=use_aiv,
                )
            torch.cuda.synchronize(0)
            t_th_end = pr.now()
        finally:
            h1.remove()
            h2.remove()
            pr.detach()

        seq = res.sequences.cpu()
        n_gen = int(seq.shape[1] - P)
        text = ad.processor.batch_decode(seq[:, P:], skip_special_tokens=True)[0]
        if want_audio:
            stream_q.put(("DONE", step_idx[0]))

        th_spans = pr.by_name("thinker")
        enc_spans = pr.by_name("audio_encoder") + pr.by_name("vision_encoder")
        dec = [b.end - a.end for a, b in zip(th_spans, th_spans[1:])]
        peak0 = torch.cuda.max_memory_allocated(0) / (1 << 30)
        ctrl_q.put(("TH_DONE", {
            "t0_wall": t0_wall,
            "prompt_tokens": P,
            "gen_tokens": n_gen,
            "text": text,
            "text_ids": seq,
            "encoder_s": sum(s.end - s.start for s in enc_spans),
            "thinker_prefill_s": (th_spans[0].end - th_spans[0].start) if th_spans else 0.0,
            "ttft_s": th_spans[0].end if th_spans else t_th_end,
            "tpot_s": (sum(dec) / len(dec)) if dec else None,
            "thinker_end_s": t_th_end,
            "peak_vram_gpu0_gib": peak0,
        }))


# =================================================================== Worker 1
def _talker_proc(
    model_path: str,
    mode: str,
    vocoder_chunk: int | None,
    vocoder_first_chunk: int | None,
    stream_q: mp.Queue,
    ctrl_q: mp.Queue,
):
    """Process 1: owns cuda:1 (Talker + Token2Wav DiT + BigVGAN)."""
    import transformers
    from transformers import LogitsProcessorList
    from zipomni.adapters.qwen_omni import QwenOmniAdapter
    from zipomni.config import ZipOmniConfig

    torch.cuda.set_device(1)
    dev = torch.device("cuda:1")
    t_load0 = time.perf_counter()

    ad = QwenOmniAdapter(model_path, placement="single", enable_talker=True,
                         attn_implementation="sdpa", load_device="cpu")
    cls = getattr(transformers, ad.spec.model_cls)
    full = cls.from_pretrained(ad.path, dtype=torch.bfloat16, attn_implementation="sdpa",
                               enable_audio_output=True)
    full.eval()
    talker = full.talker
    vocoder = full.token2wav
    spk_map = full.speaker_map
    # Drop thinker completely from Process 1 memory!
    del full.thinker
    del full
    gc.collect()

    zip_report = {}
    if mode not in ("bf16", "hf_bf16", "disagg_bf16"):
        from zipomni.kernels.tc_dispatcher import dispatch_module

        zcfg = ZipOmniConfig.preset(mode)
        tk_pol = zcfg.precision_for("TALKER")
        if tk_pol.linear_mode != "bf16":
            with torch.cuda.device(dev):
                zip_report = dispatch_module(talker, tk_pol, modality="talker", target_device=dev)
    talker.to(dev)
    vocoder.to(dev).float()
    torch.cuda.empty_cache()

    load_s = time.perf_counter() - t_load0
    load_vram = torch.cuda.max_memory_allocated(1) / (1 << 30)
    ctrl_q.put(("READY1", {"load_s": load_s, "load_vram_gib": load_vram, "zip_report": zip_report}))

    while True:
        msg = stream_q.get()
        if msg is None:
            break
        assert msg[0] == "INIT", msg[0]
        init = msg[1]
        t0_wall = init["t0_wall"]
        torch.cuda.reset_peak_memory_stats(1)
        torch.manual_seed(init["seed"])

        t_xfer0 = time.perf_counter()
        prefill_sum, raw_b, wire_b = _unpack_from_ipc(init["prefill_pkt"], dev)
        xfer_s = time.perf_counter() - t_xfer0

        input_ids = init["input_ids"].to(dev)
        gen0 = init["gen0"].to(dev)
        bos_id = init["bos_id"]
        bos_e = init["bos_e"].to(dev)
        eos_e = init["eos_e"].to(dev)
        pad_e = init["pad_e"].to(dev)
        reply0 = init["reply0"].to(dev)
        mm = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in init["mm"].items()}
        spk = spk_map[init["speaker"]]

        talker_input_text_ids = torch.cat([input_ids, torch.full((1, 1), bos_id, dtype=torch.long, device=dev), gen0], dim=-1)
        talker_input_ids = torch.cat([
            torch.full_like(input_ids, talker.codec_mask_token),
            torch.full((1, 1), talker.codec_pad_token, dtype=torch.long, device=dev),
            torch.full((1, 1), talker.codec_bos_token, dtype=torch.long, device=dev),
        ], dim=1)
        talker_inputs_embeds = torch.cat([prefill_sum, bos_e, reply0], dim=1)
        talker_att = None
        if init["attention_mask"] is not None:
            att = init["attention_mask"].to(dev)
            talker_att = torch.cat([att, att.new_ones((1, 2))], dim=1)

        H = reply0.shape[-1]
        buf = torch.empty((1, 4100, H), dtype=reply0.dtype, device=dev)
        filled = [0]
        done_flag = [False]
        codes_buf: list[torch.Tensor] = []
        wavs_out: list[torch.Tensor] = []
        done_upto = [0]
        first_audio_t = [None]
        voc_busy = [0.0]
        cond = spk["cond"].to(dev).float().expand(1, -1)
        ref_mel = spk["ref_mel"].to(dev).float().expand(1, -1, -1)

        def decode_window(n_end: int):
            start = done_upto[0]
            ctx = min(25, start)
            win = torch.cat(codes_buf[start - ctx:n_end], dim=-1).reshape(1, -1)
            tv0 = time.perf_counter()
            with torch.no_grad():
                w = vocoder(win, conditioning=cond, reference_mel=ref_mel).reshape(-1).float()
            torch.cuda.synchronize(1)
            voc_busy[0] += time.perf_counter() - tv0
            if ctx:
                w = w[int(round((ctx / win.shape[-1]) * w.numel())):]
            if first_audio_t[0] is None:
                first_audio_t[0] = time.perf_counter() - t0_wall
            wavs_out.append(w.cpu())
            done_upto[0] = n_end

        def ensure(idx: int):
            while filled[0] <= idx and not done_flag[0]:
                item = stream_q.get()
                if item[0] == "TOK":
                    _, pos, vec = item
                    buf[:, pos] = vec.to(dev)
                    filled[0] = pos + 1
                elif item[0] == "DONE":
                    n_fwds = item[1]
                    buf[:, max(0, n_fwds - 2)] = eos_e[:, 0]
                    buf[:, max(0, n_fwds - 1):] = pad_e[:, 0]
                    filled[0] = max(0, n_fwds - 2)
                    done_flag[0] = True

        class _Proc:
            def __init__(self):
                self.calls = 0

            def __call__(self, ids, scores):
                self.calls += 1
                ensure(self.calls - 1)
                if vocoder_chunk and self.calls > 1:
                    codes_buf.append(ids[:, -1:])
                    pending = len(codes_buf) - done_upto[0]
                    target = (vocoder_first_chunk or vocoder_chunk) if done_upto[0] == 0 else vocoder_chunk
                    if pending >= target:
                        decode_window(len(codes_buf))
                return scores

        t_tk0 = time.perf_counter()
        with torch.no_grad():
            res = talker.generate(
                input_ids=talker_input_ids,
                input_text_ids=talker_input_text_ids,
                thinker_reply_part=buf,
                inputs_embeds=talker_inputs_embeds,
                attention_mask=talker_att,
                suppress_tokens=[talker.codec_bos_token],
                logits_processor=LogitsProcessorList([_Proc()]),
                max_new_tokens=init["talker_max_new_tokens"],
                do_sample=False,
                eos_token_id=[8292, 8294],
                pad_token_id=talker.codec_pad_token,
                repetition_penalty=1.05,
                **mm,
            )
        torch.cuda.synchronize(1)
        t_tk_end = time.perf_counter()

        # Drain DONE message if talker finished before thinker
        while not done_flag[0]:
            item = stream_q.get()
            if item[0] == "DONE":
                done_flag[0] = True

        codes = res[:, talker_input_ids.shape[1]:]
        eos_t = torch.tensor([8292, 8294], device=dev)
        is_eos = (codes.unsqueeze(-1) == eos_t).any(-1)[0]
        n_valid = int(is_eos.nonzero()[0, 0]) if is_eos.any() else codes.shape[1]
        codes = codes[:, :n_valid]

        if not vocoder_chunk:
            tv0 = time.perf_counter()
            with torch.no_grad():
                wav = vocoder(codes, conditioning=cond, reference_mel=ref_mel).reshape(-1).float()
            torch.cuda.synchronize(1)
            voc_busy[0] += time.perf_counter() - tv0
            first_audio_t[0] = time.perf_counter() - t0_wall
            wav_cpu = wav.cpu()
        else:
            for j in range(len(codes_buf), n_valid):
                codes_buf.append(codes[:, j:j + 1])
            codes_buf = codes_buf[:n_valid]
            if done_upto[0] < len(codes_buf):
                decode_window(len(codes_buf))
            wav_cpu = torch.cat(wavs_out) if wavs_out else torch.zeros(0)

        t_end_s = time.perf_counter() - t0_wall
        peak1 = torch.cuda.max_memory_allocated(1) / (1 << 30)
        ctrl_q.put(("TK_DONE", {
            "e2e_s": t_end_s,
            "talker_start_s": t_tk0 - t0_wall,
            "talker_end_s": t_tk_end - t0_wall,
            "talker_busy_s": (t_tk_end - t_tk0) - voc_busy[0],
            "talker_steps": int(codes.shape[1]),
            "vocoder_busy_s": voc_busy[0],
            "ttfa_s": first_audio_t[0],
            "audio_s": wav_cpu.numel() / 24000.0,
            "rtf": t_end_s / max(wav_cpu.numel() / 24000.0, 1e-9),
            "transfer_s": xfer_s,
            "transfer_raw_bytes": raw_b,
            "transfer_wire_bytes": wire_b,
            "peak_vram_gpu1_gib": peak1,
        }))


# =============================================================== Orchestrator
class MultiProcessStagePP:
    """GIL-free 2-process Stage-PP orchestrator for Qwen2.5-Omni."""

    def __init__(
        self,
        model_path: str | Path,
        mode: str = "zipomni",
        use_zipact: bool = True,
        vocoder_chunk: int | None = 360,
        vocoder_first_chunk: int | None = 32,
    ):
        self.model_path = str(model_path)
        self.mode = mode
        self.use_zipact = use_zipact
        self.vocoder_chunk = vocoder_chunk
        self.vocoder_first_chunk = vocoder_first_chunk
        self.ctx = mp.get_context("spawn")
        self.req_q = self.ctx.Queue()
        self.stream_q = self.ctx.Queue()
        self.ctrl_q = self.ctx.Queue()
        self.p0 = None
        self.p1 = None
        self.load_info: dict[str, Any] = {}

    def start(self):
        self.p0 = self.ctx.Process(
            target=_thinker_proc,
            args=(self.model_path, self.mode, self.use_zipact, self.req_q, self.stream_q, self.ctrl_q),
        )
        self.p1 = self.ctx.Process(
            target=_talker_proc,
            args=(self.model_path, self.mode, self.vocoder_chunk, self.vocoder_first_chunk, self.stream_q, self.ctrl_q),
        )
        self.p0.start()
        self.p1.start()
        for _ in range(2):
            tag, info = self.ctrl_q.get(timeout=300)
            self.load_info[tag] = info
        return self

    def run_prompt(self, prompt_cfg: dict, max_new_tokens: int = 64, talker_max_new_tokens: int = 400,
                   want_audio: bool = True, seed: int = 0) -> dict[str, Any]:
        self.req_q.put({
            "prompt": prompt_cfg,
            "max_new_tokens": max_new_tokens,
            "talker_max_new_tokens": talker_max_new_tokens,
            "want_audio": want_audio,
            "seed": seed,
        })
        need = 2 if want_audio else 1
        got = {}
        for _ in range(need):
            tag, data = self.ctrl_q.get(timeout=300)
            got[tag] = data
        th = got["TH_DONE"]
        tk = got.get("TK_DONE", {})
        e2e_s = max(th["thinker_end_s"], tk.get("e2e_s", 0.0))
        metrics = {
            "mode": "mp_stage_pp",
            "placement": "stage_pp_mp",
            "precision": self.mode,
            "prompt_tokens": th["prompt_tokens"],
            "gen_tokens": th["gen_tokens"],
            "e2e_s": e2e_s,
            "encoder_s": th["encoder_s"],
            "thinker_prefill_s": th["thinker_prefill_s"],
            "ttft_s": th["ttft_s"],
            "tpot_s": th["tpot_s"],
            "thinker_end_s": th["thinker_end_s"],
            **{k: v for k, v in tk.items() if k not in ("e2e_s", "peak_vram_gpu1_gib")},
        }
        vram = [th["peak_vram_gpu0_gib"], tk.get("peak_vram_gpu1_gib", self.load_info.get("READY1", {}).get("load_vram_gib", 0.0))]
        return {
            "prompt_id": prompt_cfg["id"],
            "category": prompt_cfg.get("category"),
            "workload_profile": prompt_cfg.get("workload_profile"),
            "status": "ok",
            "metrics": metrics,
            "text_preview": (th["text"] or "")[:200],
            "peak_vram_gib": vram,
            "peak_vram_max_gib": max(vram),
            "peak_vram_sum_gib": sum(vram),
        }

    def close(self):
        try:
            self.req_q.put(None)
            self.stream_q.put(None)
        except Exception:
            pass
        for p in (self.p0, self.p1):
            if p is not None:
                p.join(timeout=15)
                if p.is_alive():
                    p.terminate()
