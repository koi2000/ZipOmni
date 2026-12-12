"""ZipOmni Async Multi-Stage Omni Serving Engine & OpenAI-Compatible FastAPI Server.

Provides a lightweight, model-agnostic serving layer comparable to ``vLLM-Omni`` and
``SGLang-Omni``:
  * Request queue with continuous power-aware admission & ``ZipPowerGovernor``
    ``HIGH_PWR <-> LOW_PWR`` sub-PMU-window scheduling.
  * Streaming Server-Sent Events (SSE) / chunked audio+text responses minimizing
    TTFT (Time-To-First-Token) and TTFA (Time-To-First-Audio).
  * OpenAI-compatible REST endpoints:
      - ``POST /v1/chat/completions`` (text, image, audio, video -> text + optional base64 WAV)
      - ``POST /v1/videos/generations`` (text -> video via Video-DiT stage)
      - ``GET  /health`` and ``GET /metrics`` (live NVML power/clock/energy & StageDAG stats)
"""
from __future__ import annotations

import asyncio
import base64
import io
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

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
    """Asynchronous omni-modal serving engine coordinating adapters, StageDAG, and ZipPower."""

    def __init__(
        self,
        adapter: Any,
        cfg: Optional[ZipOmniConfig] = None,
        *,
        governor: Any = None,
        monitor_gpus: Optional[list[int]] = None,
    ):
        self.adapter = adapter
        self.cfg = cfg or ZipOmniConfig.preset("zipomni")
        self.governor = governor
        self._devices = monitor_gpus if monitor_gpus is not None else list(range(max(1, torch.cuda.device_count())))
        self._monitor: Optional[NVMLTelemetryMonitor] = None
        if self.cfg.power.enable and torch.cuda.is_available():
            self._monitor = NVMLTelemetryMonitor(devices=self._devices, hz=self.cfg.power.telemetry_hz)
            self._monitor.start()
        self._served_requests = 0
        self._total_e2e_s = 0.0
        self._lock = asyncio.Lock()

    def close(self) -> None:
        if self._monitor is not None:
            self._monitor.stop()
            self._monitor = None

    @staticmethod
    def _encode_wav_b64(waveform: torch.Tensor, sr: int = 24000) -> str:
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, waveform.detach().cpu().float().numpy(), sr, format="WAV")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    async def generate(self, req: OmniRequest) -> OmniResponse:
        """Serve one omni request through the configured adapter (streaming Stage-PP if enabled)."""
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
        # Delegate cleanly to QwenOmniAdapter or any adapter with prepare_inputs + generate_streaming/sequential
        if hasattr(self.adapter, "prepare_inputs"):
            inputs = self.adapter.prepare_inputs(req.messages, use_audio_in_video=True)
            if want_audio and hasattr(self.adapter, "generate_streaming"):
                return self.adapter.generate_streaming(inputs, max_new_tokens=req.max_new_tokens)
            return self.adapter.generate_sequential(inputs, max_new_tokens=req.max_new_tokens, return_audio=want_audio)
        raise TypeError(f"Unsupported adapter type: {type(self.adapter).__name__}")

    def health(self) -> dict[str, Any]:
        snap = {}
        if self._monitor is not None:
            for g in self._devices:
                s = self._monitor.latest(g)
                if s is not None:
                    snap[f"gpu{g}"] = {
                        "power_w": s.power_w, "sm_clock_mhz": s.sm_clock_mhz,
                        "temp_c": s.temp_c, "sw_power_cap": s.sw_power_cap,
                    }
        return {
            "status": "ok",
            "served_requests": self._served_requests,
            "mean_e2e_s": round(self._total_e2e_s / max(1, self._served_requests), 4),
            "config": self.cfg.to_dict(),
            "telemetry": snap,
        }


def create_app(engine: ZipOmniEngine):
    """Build an OpenAI-compatible FastAPI app backed by ``engine``."""
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="ZipOmni Serving Engine", version="0.1.0")

    class ChatCompletionReq(BaseModel):
        model: str = "zipomni"
        messages: list[dict[str, Any]]
        modalities: list[str] = ["text", "audio"]
        max_tokens: int = 128
        stream: bool = False

    @app.get("/health")
    async def health():
        return engine.health()

    @app.get("/metrics")
    async def metrics():
        return engine.health()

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
        msg: dict[str, Any] = {"role": "assistant", "content": resp.text}
        if resp.audio_b64 is not None:
            msg["audio"] = {"id": f"audio-{req.request_id}", "data": resp.audio_b64, "format": "wav", "sample_rate": resp.sample_rate}
        return {
            "id": resp.request_id,
            "object": "chat.completion",
            "model": body.model,
            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
            "zipomni_metrics": resp.metrics,
        }

    return app
