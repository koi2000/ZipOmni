"""Unit tests for ZipOmni Real-Time Full-Duplex Omni & Streaming World Video primitives."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import torch


def test_select_codec_token_matches_hf_repetition_penalty():
    """Verify GPU-vectorized _select_codec_token matches HF RepetitionPenalty + SuppressTokens."""
    from transformers import RepetitionPenaltyLogitsProcessor, SuppressTokensLogitsProcessor
    from zipomni.runtime.full_duplex import _select_codec_token

    torch.manual_seed(0)
    V = 8448
    suppress_id = 8293
    logits = torch.randn((1, V), dtype=torch.float32)
    # Force top logit to be either repeated or suppressed
    logits[0, suppress_id] = 20.0
    logits[0, 100] = 5.0
    logits[0, 101] = 4.9

    hist = torch.tensor([[100, 42, 777]], dtype=torch.long)
    seen = torch.zeros((1, V), dtype=torch.bool)
    seen.scatter_(1, hist, True)

    got = int(_select_codec_token(logits, seen, suppress_id, rep_penalty=1.05).item())

    rp = RepetitionPenaltyLogitsProcessor(penalty=1.05)
    sp = SuppressTokensLogitsProcessor([suppress_id], device=torch.device("cpu"))
    ref_scores = sp(hist, rp(hist, logits.clone()))
    ref = int(ref_scores.argmax(dim=-1).item())
    assert got == ref == 101


def test_realtime_ws_streaming_audio_delta_and_barge_in():
    """Verify WS /v1/realtime streams live response.audio.delta chunks and dispatches engine.adapter.cancel()."""
    from fastapi.testclient import TestClient
    from zipomni.config import ZipOmniConfig
    from zipomni.runtime.full_duplex import FullDuplexTurnResult
    from zipomni.runtime.server import ZipOmniEngine, create_app

    class _MockFullDuplex:
        def __init__(self):
            self.cancel_calls = 0
            self.cancel_ev = threading.Event()

        def cancel(self):
            self.cancel_calls += 1
            self.cancel_ev.set()
            return time.perf_counter()

        def run_turn(self, prompt_cfg, *, max_new_tokens=64, want_audio=True, on_audio_chunk=None):
            self.cancel_ev.clear()
            chunks = [np.zeros(2400, dtype=np.float32), np.zeros(2400, dtype=np.float32)]
            if want_audio and on_audio_chunk is not None:
                for i, w in enumerate(chunks):
                    on_audio_chunk(i, w, 0.25 + i * 0.2)
            return FullDuplexTurnResult(
                turn_id=1,
                text="Streaming voice response.",
                waveform=np.concatenate(chunks),
                chunk_arrival_s=[0.25, 0.45],
                metrics={"ttfa_s": 0.25, "rtf": 0.35},
            )

    mock_fd = _MockFullDuplex()
    cfg = ZipOmniConfig.from_profile("balanced")
    cfg.power.enable = False
    eng = ZipOmniEngine(mock_fd, cfg=cfg, model_id="zipomni-fd-test")
    client = TestClient(create_app(eng))

    with client.websocket_connect("/v1/realtime") as ws:
        ws.send_json({"type": "input.turn", "text": "hello", "modalities": ["text", "audio"]})
        received = []
        for _ in range(3):
            msg = ws.receive_json()
            received.append(msg)
            if msg["type"] == "response.done":
                break
        types = [m["type"] for m in received]
        assert "response.audio.delta" in types
        assert types[-1] == "response.done"
        assert received[-1]["text"] == "Streaming voice response."

        ws.send_json({"type": "response.cancel"})
        cmsg = ws.receive_json()
        assert cmsg["type"] == "response.cancelled"
        assert "cancel_dispatch_ms" in cmsg
        assert mock_fd.cancel_calls >= 1

    eng.close()


def test_streaming_world_config_defaults():
    """Verify StreamingWorldConfig and exports are clean and self-contained."""
    from zipomni.generation import StreamingWorldConfig, StreamingWorldEngine

    cfg = StreamingWorldConfig(model_path="/tmp/m", lora_path="/tmp/l")
    assert cfg.chunk_frames == 21
    assert cfg.anchor_lat_frames == 1
    assert cfg.nfe == 4
    assert StreamingWorldEngine is not None
