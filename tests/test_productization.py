"""Unit & integration tests for ZipOmni standalone packaging, ComfyUI nodes, FastAPI/WS server, and Mixed-SLA."""
from __future__ import annotations

import json
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn


def test_standalone_vmm_zero_zipinfer_dep():
    """Verify StageVMMManager works purely from ZipOmni without importing ZipInfer/freetoken."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from zipomni.runtime.vmm_bridge import StageVMMManager

    with StageVMMManager(pool_gib=0.5, device="cuda:0") as vmm:
        va0 = vmm.register_stage_region("CHAT_KV", max_gib=0.5)
        va1 = vmm.register_stage_region("DIT_SCRATCH", max_gib=0.5)
        p0 = int(va0.data_ptr())
        p1 = int(va1.data_ptr())
        vmm.ensure_stage_bytes("CHAT_KV", 256 * 1024 * 1024)
        va0[:64].fill_(17)
        torch.cuda.synchronize(0)
        assert int(va0[0].item()) == 17
        with vmm.activate_stage("DIT_SCRATCH", 384 * 1024 * 1024, release_on_exit=True) as (buf, ev):
            buf[:64].fill_(93)
            torch.cuda.synchronize(0)
            assert int(buf[0].item()) == 93
            assert ev["reclaimed_slabs"] > 0
        assert int(va0.data_ptr()) == p0 and int(va1.data_ptr()) == p1
    assert "freetoken" not in sys.modules


def test_comfyui_zipomni_nodes_and_patcher():
    """Verify ComfyUI node schemas and live ZipOmniModelPatcher on a mock ComfyUI ModelPatcher."""
    from integrations.comfyui_zipomni import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    from integrations.comfyui_zipomni.nodes import ZipOmniModelPatcher

    assert set(NODE_CLASS_MAPPINGS.keys()) == {
        "ZipOmniModelPatcher",
        "ZipOmniWanVideoGenerate",
        "ZipOmniMultimodalChat",
    }
    for name, cls in NODE_CLASS_MAPPINGS.items():
        assert name in NODE_DISPLAY_NAME_MAPPINGS
        inp = cls.INPUT_TYPES()
        assert "required" in inp and hasattr(cls, "RETURN_TYPES") and hasattr(cls, "FUNCTION")

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for live patcher test")

    class _MockDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(1024, 1024, bias=False),
                    nn.Linear(1024, 1024, bias=False),
                )
                for _ in range(2)
            ])
            self.proj_out = nn.Linear(1024, 1024, bias=False)

        def forward(self, x):
            for b in self.blocks:
                x = b(x)
            return self.proj_out(x)

    class _MockComfyModelPatcher:
        def __init__(self, dit):
            self.model = SimpleNamespace(diffusion_model=dit)
            self.cloned = False

        def clone(self):
            c = _MockComfyModelPatcher(self.model.diffusion_model)
            c.cloned = True
            return c

    dit = _MockDiT().to(device="cuda:0", dtype=torch.bfloat16)
    x = torch.randn((16, 1024), device="cuda:0", dtype=torch.bfloat16)
    with torch.no_grad():
        ref = dit(x).float()

    patcher = ZipOmniModelPatcher()
    patched, rep_str = patcher.patch(_MockComfyModelPatcher(dit), profile="balanced", step_cache="none")
    rep = json.loads(rep_str)
    assert patched.cloned is True
    assert rep["replaced"] == 4  # 2 blocks * 2 linears; proj_out kept in BF16!
    assert rep["skipped"] == 1
    assert (rep["skip_reasons"].get("skip_name", 0) + rep["skip_reasons"].get("sensitive_keep_bf16", 0)) >= 1
    with torch.no_grad():
        out = patched.model.diffusion_model(x).float()
    cos = torch.nn.functional.cosine_similarity(ref.reshape(-1), out.reshape(-1), dim=0).item()
    assert cos > 0.995, f"Unexpectedly low cos={cos}"


def test_fastapi_server_rest_and_websocket():
    """Verify OpenAI /v1/models, /v1/chat/completions (sync + SSE), /v1/audio/speech, and /v1/realtime WS."""
    from fastapi.testclient import TestClient
    from zipomni.config import ZipOmniConfig
    from zipomni.runtime.server import ZipOmniEngine, create_app

    def _mock_adapter(req, want_audio):
        wav = torch.zeros(2400, dtype=torch.float32) if want_audio else None
        return SimpleNamespace(text="ZipOmni is online.", waveform=wav, metrics={"tpot_s": 0.012})

    cfg = ZipOmniConfig.from_profile("balanced")
    cfg.power.enable = False
    eng = ZipOmniEngine(_mock_adapter, cfg=cfg, model_id="zipomni-test")
    app = create_app(eng)
    client = TestClient(app)

    r_h = client.get("/health")
    assert r_h.status_code == 200 and r_h.json()["status"] == "ok"

    r_m = client.get("/v1/models")
    assert r_m.status_code == 200 and r_m.json()["data"][0]["id"] == "zipomni-test"

    r_c = client.post(
        "/v1/chat/completions",
        json={"model": "zipomni-test", "messages": [{"role": "user", "content": "hi"}], "modalities": ["text", "audio"]},
    )
    assert r_c.status_code == 200
    body = r_c.json()
    assert body["choices"][0]["message"]["content"] == "ZipOmni is online."
    assert body["choices"][0]["message"]["audio"]["format"] == "wav"

    r_sse = client.post(
        "/v1/chat/completions",
        json={"model": "zipomni-test", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert r_sse.status_code == 200 and "data: [DONE]" in r_sse.text

    r_sp = client.post("/v1/audio/speech", json={"model": "zipomni-test", "input": "hello"})
    assert r_sp.status_code == 200 and r_sp.headers["content-type"] == "audio/wav"

    with client.websocket_connect("/v1/realtime") as ws:
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"
        ws.send_json({"type": "input.turn", "text": "hello", "modalities": ["text"]})
        done = ws.receive_json()
        assert done["type"] == "response.done" and done["text"] == "ZipOmni is online."
        ws.send_json({"type": "response.cancel"})
        assert ws.receive_json()["type"] == "response.cancelled"

    eng.close()


def test_mixed_sla_scheduler_preemption():
    """Verify colocated step-boundary preemption meets foreground SLA."""
    from zipomni.runtime.mixed_sla import MixedModalitySLAScheduler, SLATarget

    sched = MixedModalitySLAScheduler(mode="colocated", sla=SLATarget(max_ttft_ms=200.0, max_tpot_ms=20.0))

    def _bg_job(maybe_yield):
        for step in range(4):
            time.sleep(0.02)
            if step == 1:
                sched.submit_foreground(
                    "fg-1",
                    lambda: {"prefill_ms": 10.0, "tpot_ms_mean": 12.0, "itl_p99_ms": 13.0, "gen_tokens": 32},
                )
            maybe_yield()
        return {"steps": 4}

    rec = sched.run_background_job("bg-dit-1", _bg_job)
    s = sched.summary()
    assert rec.preemptions == 1
    assert s["fg_requests"] == 1 and s["fg_sla_pass_rate_pct"] == 100.0
