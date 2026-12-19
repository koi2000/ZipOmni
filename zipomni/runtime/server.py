"""ZipOmni Async Multi-Stage Omni & Video Serving Engine + OpenAI/WebSocket FastAPI Server.

Exposes production endpoints compatible with OpenAI SDK, OpenWebUI, and real-time WebSocket clients:
  * ``GET  /v1/models``             — Active Omni & Video-DiT model inventory
  * ``POST /v1/chat/completions``   — Text/Image/Audio -> Text + optional WAV (SSE streaming & non-streaming)
  * ``POST /v1/audio/speech``       — Direct 24 kHz WAV speech synthesis
  * ``POST /v1/videos/generations`` — Accelerated Wan2.1/Wan2.2 Video DiT generation (1G/2G)
  * ``WS   /v1/realtime``           — Full-duplex real-time text+audio streaming with barge-in cancellation
  * ``GET  /health`` & ``GET /metrics`` — Live NVML power/clock/VRAM/SLA telemetry
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from zipomni.config import ZipOmniConfig
from zipomni.power.telemetry import NVMLTelemetryMonitor


@dataclass
class OmniRequest:
    request_id: str
    messages: list[dict[str, Any]]
    modalities: list[str] = field(default_factory=lambda: ["text", "audio"])
    max_new_tokens: int = 128
    stream: bool = False
    submitted_at: float = field(default_factory=time.perf_counter)


@dataclass
class OmniResponse:
    request_id: str
    text: str
    audio_b64: Optional[str] = None
    sample_rate: int = 24000
    metrics: dict[str, Any] = field(default_factory=dict)


class ZipOmniEngine:
    """Asynchronous omni-modal + video serving engine coordinating adapters, ZipDecodeGraph, and ZipPower."""

    def __init__(
        self,
        adapter: Any,
        cfg: Optional[ZipOmniConfig] = None,
        *,
        video_engine: Any = None,
        model_id: str = "zipomni",
        governor: Any = None,
        monitor_gpus: Optional[list[int]] = None,
    ):
        self.adapter = adapter
        self.video_engine = video_engine
        self.model_id = model_id
        self.cfg = cfg or ZipOmniConfig.from_profile("balanced")
        self.governor = governor
        self._devices = monitor_gpus if monitor_gpus is not None else list(range(max(1, torch.cuda.device_count())))
        self._monitor: Optional[NVMLTelemetryMonitor] = None
        if self.cfg.power.enable and torch.cuda.is_available():
            try:
                self._monitor = NVMLTelemetryMonitor(devices=self._devices, hz=self.cfg.power.telemetry_hz)
                self._monitor.start()
            except Exception:
                self._monitor = None
        self._served_requests = 0
        self._total_e2e_s = 0.0
        self._lock = asyncio.Lock()
        self._video_lock = asyncio.Lock()

    def close(self) -> None:
        if self._monitor is not None:
            self._monitor.stop()
            self._monitor = None

    @staticmethod
    def _encode_wav_bytes(waveform: torch.Tensor, sr: int = 24000) -> bytes:
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, waveform.detach().cpu().float().numpy(), sr, format="WAV")
        return buf.getvalue()

    @classmethod
    def _encode_wav_b64(cls, waveform: torch.Tensor, sr: int = 24000) -> str:
        return base64.b64encode(cls._encode_wav_bytes(waveform, sr)).decode("ascii")

    @staticmethod
    def _extract_prompt_and_media(messages: list[dict[str, Any]]) -> tuple[str, list[Any], list[Any]]:
        """Parse OpenAI-style messages (plain strings or content blocks with image_url/input_audio)."""
        texts: list[str] = []
        images: list[Any] = []
        audios: list[Any] = []
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, str):
                if m.get("role") != "system":
                    texts.append(content)
            elif isinstance(content, list):
                for blk in content:
                    btype = blk.get("type")
                    if btype == "text":
                        texts.append(blk.get("text", ""))
                    elif btype == "image_url":
                        url = (blk.get("image_url") or {}).get("url", "")
                        if url.startswith("data:image") and "," in url:
                            from PIL import Image

                            raw = base64.b64decode(url.split(",", 1)[1])
                            images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
                        elif url:
                            images.append(url)
                    elif btype == "input_audio":
                        aud = blk.get("input_audio") or {}
                        if aud.get("data"):
                            import soundfile as sf

                            raw = base64.b64decode(aud["data"])
                            wav, _sr = sf.read(io.BytesIO(raw), dtype="float32")
                            audios.append(wav)
        return "\n".join(t for t in texts if t).strip() or "Hello.", images, audios

    async def generate(self, req: OmniRequest) -> OmniResponse:
        want_audio = "audio" in req.modalities
        t0 = time.perf_counter()
        m_start = self._monitor.now() if self._monitor is not None else 0.0

        async with self._lock:
            out = await asyncio.to_thread(self._run_adapter_sync, req, want_audio)

        dt = time.perf_counter() - t0
        self._served_requests += 1
        self._total_e2e_s += dt

        metrics = dict(getattr(out, "metrics", {}) or {})
        metrics["server_e2e_s"] = round(dt, 4)
        if self._monitor is not None:
            m_end = self._monitor.now()
            metrics["power"] = {
                f"gpu{g}": self._monitor.stats(self._monitor.window(g, m_start, m_end)) for g in self._devices
            }

        audio_b64 = None
        wav = getattr(out, "waveform", None)
        if want_audio and wav is not None and wav.numel() > 0:
            audio_b64 = self._encode_wav_b64(wav, 24000)

        return OmniResponse(
            request_id=req.request_id,
            text=getattr(out, "text", "") or "",
            audio_b64=audio_b64,
            metrics=metrics,
        )

    def _run_adapter_sync(self, req: OmniRequest, want_audio: bool) -> Any:
        if hasattr(self.adapter, "prepare_inputs"):
            inputs = self.adapter.prepare_inputs(req.messages, use_audio_in_video=True)
            return self.adapter.generate_sequential(inputs, max_new_tokens=req.max_new_tokens, return_audio=want_audio)
        if hasattr(self.adapter, "prepare"):
            prompt, imgs, auds = self._extract_prompt_and_media(req.messages)
            inputs = self.adapter.prepare(prompt, images=imgs, audios=auds, audio_output=want_audio)
            return self.adapter.generate_sequential(
                inputs, max_new_tokens=req.max_new_tokens, greedy=True, return_audio=want_audio,
            )
        if callable(self.adapter):
            return self.adapter(req, want_audio)
        raise TypeError(f"Unsupported adapter type: {type(self.adapter).__name__}")

    async def generate_video(self, prompt: str, seed: int = 42) -> dict[str, Any]:
        if self.video_engine is None:
            raise RuntimeError("No video_engine configured on this ZipOmniEngine instance")
        async with self._video_lock:
            frames_u8, meta = await asyncio.to_thread(self.video_engine.generate, prompt, seed=seed)
        return {
            "num_frames": int(frames_u8.shape[0]),
            "height": int(frames_u8.shape[1]),
            "width": int(frames_u8.shape[2]),
            "meta": meta,
        }

    def list_models(self) -> list[dict[str, Any]]:
        now = int(time.time())
        models = [{"id": self.model_id, "object": "model", "created": now, "owned_by": "zipomni"}]
        if self.video_engine is not None:
            models.append({"id": f"{self.model_id}-video", "object": "model", "created": now, "owned_by": "zipomni"})
        return models

    def health(self) -> dict[str, Any]:
        snap = {}
        if self._monitor is not None:
            for g in self._devices:
                s = self._monitor.latest(g)
                if s is not None:
                    snap[f"gpu{g}"] = {
                        "power_w": s.power_w,
                        "sm_clock_mhz": s.sm_clock_mhz,
                        "temp_c": s.temp_c,
                        "sw_power_cap": s.sw_power_cap,
                    }
        return {
            "status": "ok",
            "model": self.model_id,
            "served_requests": self._served_requests,
            "mean_e2e_s": round(self._total_e2e_s / max(1, self._served_requests), 4),
            "video_enabled": self.video_engine is not None,
            "telemetry": snap,
        }


try:
    from fastapi import WebSocket as _WebSocket
    from pydantic import BaseModel as _BaseModel

    WebSocket = _WebSocket

    class ChatCompletionReq(_BaseModel):
        model: str = "zipomni"
        messages: list[dict[str, Any]]
        modalities: list[str] = ["text"]
        max_tokens: int = 128
        stream: bool = False

    class SpeechReq(_BaseModel):
        model: str = "zipomni"
        input: str
        voice: str = "Chelsie"

    class VideoReq(_BaseModel):
        model: str = "zipomni-video"
        prompt: str
        seed: int = 42
except ImportError:  # pragma: no cover
    WebSocket = Any  # type: ignore[misc,assignment]
    ChatCompletionReq = Any  # type: ignore[misc,assignment]
    SpeechReq = Any  # type: ignore[misc,assignment]
    VideoReq = Any  # type: ignore[misc,assignment]


def create_app(engine: ZipOmniEngine):
    """Build an OpenAI + Multimodal + Video + WebSocket FastAPI app backed by ``engine``."""
    from fastapi import FastAPI, HTTPException, WebSocketDisconnect
    from fastapi.responses import Response, StreamingResponse

    app = FastAPI(title="ZipOmni Serving Engine", version="0.2.0")

    @app.get("/health")
    async def health():
        return engine.health()

    @app.get("/metrics")
    async def metrics():
        return engine.health()

    @app.get("/v1/models")
    async def list_models():
        return {"object": "list", "data": engine.list_models()}

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionReq):
        req = OmniRequest(
            request_id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
            messages=body.messages,
            modalities=body.modalities,
            max_new_tokens=body.max_tokens,
            stream=body.stream,
        )
        resp = await engine.generate(req)
        if body.stream:
            async def _sse():
                chunk0 = {
                    "id": resp.request_id,
                    "object": "chat.completion.chunk",
                    "model": body.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": resp.text}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk0)}\n\n"
                chunk_end = {
                    "id": resp.request_id,
                    "object": "chat.completion.chunk",
                    "model": body.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(chunk_end)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(_sse(), media_type="text/event-stream")

        msg: dict[str, Any] = {"role": "assistant", "content": resp.text}
        if resp.audio_b64 is not None:
            msg["audio"] = {
                "id": f"audio-{req.request_id}",
                "data": resp.audio_b64,
                "format": "wav",
                "sample_rate": resp.sample_rate,
            }
        return {
            "id": resp.request_id,
            "object": "chat.completion",
            "model": body.model,
            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
            "zipomni_metrics": resp.metrics,
        }

    @app.post("/v1/audio/speech")
    async def audio_speech(body: SpeechReq):
        req = OmniRequest(
            request_id=f"speech-{uuid.uuid4().hex[:12]}",
            messages=[{"role": "user", "content": body.input}],
            modalities=["text", "audio"],
            max_new_tokens=64,
        )
        resp = await engine.generate(req)
        if not resp.audio_b64:
            raise HTTPException(status_code=501, detail="Adapter did not synthesize audio waveform")
        return Response(content=base64.b64decode(resp.audio_b64), media_type="audio/wav")

    @app.post("/v1/videos/generations")
    async def video_generations(body: VideoReq):
        if engine.video_engine is None:
            raise HTTPException(status_code=503, detail="Video DiT stage not enabled on this server")
        res = await engine.generate_video(body.prompt, seed=body.seed)
        return {"id": f"vid-{uuid.uuid4().hex[:12]}", "object": "video.generation", **res}

    @app.websocket("/v1/realtime")
    async def realtime_ws(ws: WebSocket):
        """Full-duplex WebSocket endpoint supporting text+audio turns and instant barge-in cancellation."""
        await ws.accept()
        active_task: asyncio.Task | None = None
        try:
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                mtype = msg.get("type", "")
                if mtype == "response.cancel":
                    t_c0 = time.perf_counter()
                    if hasattr(engine.adapter, "cancel"):
                        engine.adapter.cancel()
                    if active_task is not None and not active_task.done():
                        active_task.cancel()
                    await ws.send_json({
                        "type": "response.cancelled",
                        "cancel_dispatch_ms": round((time.perf_counter() - t_c0) * 1000.0, 3),
                        "ts": time.perf_counter(),
                    })
                elif mtype == "input.turn":
                    if hasattr(engine.adapter, "cancel"):
                        engine.adapter.cancel()
                    if active_task is not None and not active_task.done():
                        active_task.cancel()
                    req = OmniRequest(
                        request_id=f"rt-{uuid.uuid4().hex[:10]}",
                        messages=[{"role": "user", "content": msg.get("text", "")}],
                        modalities=msg.get("modalities", ["text", "audio"]),
                        max_new_tokens=int(msg.get("max_tokens", 64)),
                    )

                    async def _serve_turn(r: OmniRequest):
                        try:
                            if hasattr(engine.adapter, "run_turn"):
                                loop = asyncio.get_running_loop()

                                def _on_chunk(cidx: int, wav_np, arr_s: float):
                                    wav_b64 = engine._encode_wav_b64(torch.from_numpy(wav_np), 24000)
                                    asyncio.run_coroutine_threadsafe(
                                        ws.send_json({
                                            "type": "response.audio.delta",
                                            "request_id": r.request_id,
                                            "chunk_index": cidx,
                                            "arrival_s": arr_s,
                                            "audio_b64": wav_b64,
                                            "sample_rate": 24000,
                                        }),
                                        loop,
                                    )

                                prompt_txt = msg.get("text", "")
                                res = await asyncio.to_thread(
                                    engine.adapter.run_turn,
                                    {"id": r.request_id, "user_text": prompt_txt},
                                    max_new_tokens=r.max_new_tokens,
                                    want_audio="audio" in r.modalities,
                                    on_audio_chunk=_on_chunk,
                                )
                                await ws.send_json({
                                    "type": "response.done",
                                    "request_id": r.request_id,
                                    "text": res.text,
                                    "sample_rate": res.sample_rate,
                                    "metrics": res.metrics,
                                })
                            else:
                                out = await engine.generate(r)
                                await ws.send_json({
                                    "type": "response.done",
                                    "request_id": r.request_id,
                                    "text": out.text,
                                    "audio_b64": out.audio_b64,
                                    "sample_rate": out.sample_rate,
                                    "metrics": out.metrics,
                                })
                        except asyncio.CancelledError:
                            pass

                    active_task = asyncio.create_task(_serve_turn(req))
                elif mtype == "ping":
                    await ws.send_json({"type": "pong", "ts": time.perf_counter()})
        except WebSocketDisconnect:
            if active_task is not None and not active_task.done():
                active_task.cancel()

    return app


def main() -> None:
    """CLI entrypoint (``zipomni-serve``) launching an OpenAI + Multimodal ZipOmni server."""
    import uvicorn
    from zipomni.adapters.qwen_omni import QwenOmniAdapter

    ap = argparse.ArgumentParser(description="Launch ZipOmni OpenAI/Multimodal Serving Engine")
    ap.add_argument("--model", required=True, help="Local path or HF repo ID (e.g. Qwen2.5-Omni-7B)")
    ap.add_argument("--profile", default="ultrafid", choices=["bf16", "lossless", "ultrafid", "balanced", "turbo"])
    ap.add_argument("--placement", default="single", choices=["single", "stage_pp", "layer_split"])
    ap.add_argument("--no-talker", action="store_true", help="Disable audio Talker/Vocoder")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    ad = QwenOmniAdapter(args.model, placement=args.placement, enable_talker=not args.no_talker).load()
    if args.profile != "bf16":
        ad.apply_precision(args.profile)
    cfg = ZipOmniConfig.from_profile(args.profile) if args.profile != "bf16" else ZipOmniConfig.preset("bf16")
    engine = ZipOmniEngine(ad, cfg=cfg, model_id=args.model.rstrip("/").split("/")[-1])
    app = create_app(engine)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
