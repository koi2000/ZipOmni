#!/usr/bin/env python3
"""Generate deterministic, realistic multimodal test fixtures for ZipOmni benchmarks (CPU-only)."""

from __future__ import annotations

import json
import math
import os
import shutil
import wave
from pathlib import Path
from typing import Any

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FIXTURE_DIR = Path(__file__).resolve().parent
IMG_DIR = FIXTURE_DIR / "images"
VID_DIR = FIXTURE_DIR / "videos"
AUD_DIR = FIXTURE_DIR / "audio"

H3_REAL_MP4 = Path("/data/koi/h3/profiling/prod768_20nfe_raw_20261127t070120z/outputs/raw20.mp4")
H3_BASE_MP4 = Path("/data/koi/h3/profiling/sage_768_20261127t162521z/baseline/outputs/baseline.mp4")


def _load_font(size: int) -> ImageFont.ImageFont:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.exists(cand):
            return ImageFont.truetype(cand, size=size)
    return ImageFont.load_default()


def generate_images() -> list[dict[str, Any]]:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    meta: list[dict[str, Any]] = []

    # 1. 1024x1024 rich urban/architectural scene with sky gradient, skyline, reflections, signage
    w, h = 1024, 1024
    y_grid = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x_grid = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    r = np.clip((28 + 190 * (y_grid ** 1.3) + 25 * np.sin(6 * x_grid)), 0, 255)
    g = np.clip((48 + 125 * (y_grid ** 1.1) + 20 * np.cos(5 * x_grid)), 0, 255)
    b = np.clip((115 + 110 * (1.0 - 0.6 * y_grid)), 0, 255)
    r, g, b = np.broadcast_arrays(r, g, b)
    bg = np.stack([r, g, b], axis=-1).astype(np.uint8)
    img = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Sun + atmospheric rings
    for rad, col in [(130, (255, 220, 150)), (95, (255, 238, 185)), (60, (255, 252, 230))]:
        draw.ellipse((740 - rad, 210 - rad, 740 + rad, 210 + rad), fill=col)

    # Distant mountains
    draw.polygon([(0, 620), (180, 440), (390, 560), (610, 400), (850, 530), (1024, 460), (1024, 700), (0, 700)], fill=(52, 62, 92))
    draw.polygon([(0, 650), (240, 500), (490, 610), (740, 470), (1024, 580), (1024, 740), (0, 740)], fill=(38, 46, 72))

    # Skyline buildings with lit window grids
    rng = np.random.default_rng(42)
    buildings = [
        (30, 380, 155, 760, (34, 42, 58)),
        (165, 300, 290, 760, (28, 36, 52)),
        (305, 420, 415, 760, (44, 52, 70)),
        (425, 250, 565, 760, (24, 32, 48)),
        (580, 360, 710, 760, (36, 44, 62)),
        (725, 440, 860, 760, (48, 56, 74)),
        (870, 320, 995, 760, (30, 38, 54)),
    ]
    for x0, y0, x1, y1, col in buildings:
        draw.rectangle((x0, y0, x1, y1), fill=col, outline=(85, 98, 122), width=2)
        for wy in range(y0 + 18, y1 - 24, 24):
            for wx in range(x0 + 14, x1 - 18, 22):
                lit = rng.random() > 0.35
                wcol = (255, 232, 160) if lit else (20, 26, 38)
                draw.rectangle((wx, wy, wx + 12, wy + 14), fill=wcol)

    # Waterfront promenade + reflected lights
    draw.rectangle((0, 760, 1024, 1024), fill=(18, 28, 48))
    for i in range(60):
        rx = int(rng.integers(20, 1004))
        ry = int(rng.integers(775, 1005))
        rw = int(rng.integers(20, 90))
        rc = (240, 210, 130) if i % 2 == 0 else (110, 180, 235)
        draw.rectangle((rx, ry, rx + rw, ry + 4), fill=rc)

    # Crisp signage banner for multimodal OCR/grounding checks
    draw.rounded_rectangle((56, 54, 560, 152), radius=14, fill=(16, 22, 34), outline=(120, 195, 255), width=3)
    draw.text((78, 72), "HARBOR STATION - PLATFORM 4", fill=(240, 248, 255), font=_load_font(28))
    draw.text((78, 112), "EXPRESS 08:45  |  24C  |  CLEAR", fill=(140, 215, 255), font=_load_font(22))

    p1 = IMG_DIR / "scene_urban_1024.png"
    img.save(p1, format="PNG")
    meta.append({"path": str(p1), "relpath": "images/scene_urban_1024.png", "width": w, "height": h, "source": "synthetic_urban_scene"})

    # 2. 768x768 scientific benchmark chart/dashboard (high-frequency text + curves + bars)
    w, h = 768, 768
    chart = Image.new("RGB", (w, h), (248, 250, 252))
    cd = ImageDraw.Draw(chart)
    cd.rectangle((0, 0, w, 72), fill=(24, 38, 66))
    cd.text((28, 20), "Systems Throughput & Latency Telemetry (2x GPU)", fill=(255, 255, 255), font=_load_font(26))

    # Top panel: Line plot
    cd.rectangle((48, 100, 720, 390), fill=(255, 255, 255), outline=(180, 192, 208), width=2)
    for gy in range(140, 390, 50):
        cd.line((48, gy, 720, gy), fill=(228, 234, 242), width=1)
    for gx in range(110, 720, 100):
        cd.line((gx, 100, gx, 390), fill=(228, 234, 242), width=1)
    xs = np.linspace(70, 700, 24)
    y_bf16 = 340 - 110 * (1 - np.exp(-np.linspace(0, 2.5, 24)))
    y_zip = 340 - 210 * (1 - np.exp(-np.linspace(0, 3.2, 24)))
    cd.line(list(zip(xs.tolist(), y_bf16.tolist())), fill=(210, 68, 68), width=4)
    cd.line(list(zip(xs.tolist(), y_zip.tolist())), fill=(28, 126, 214), width=4)
    cd.text((64, 110), "Blue: Compressed Pipeline (2.1x)   Red: Baseline BF16 (1.0x)", fill=(35, 45, 60), font=_load_font(18))

    # Bottom panel: Bar chart
    cd.rectangle((48, 430, 720, 720), fill=(255, 255, 255), outline=(180, 192, 208), width=2)
    bars = [
        ("Encoder", 115, (56, 161, 105)),
        ("Thinker", 210, (49, 130, 206)),
        ("Talker", 145, (128, 90, 213)),
        ("DiT", 185, (221, 107, 32)),
        ("Vocoder", 90, (213, 63, 140)),
    ]
    for idx, (label, val, col) in enumerate(bars):
        bx0 = 90 + idx * 120
        bx1 = bx0 + 72
        by0 = 670 - val
        cd.rectangle((bx0, by0, bx1, 670), fill=col, outline=(40, 48, 60), width=2)
        cd.text((bx0 + 2, 680), label, fill=(30, 40, 55), font=_load_font(18))
        cd.text((bx0 + 14, by0 - 24), f"{val}ms", fill=(30, 40, 55), font=_load_font(16))

    p2 = IMG_DIR / "scene_chart_768.png"
    chart.save(p2, format="PNG")
    meta.append({"path": str(p2), "relpath": "images/scene_chart_768.png", "width": w, "height": h, "source": "synthetic_scientific_chart"})

    # 3. 768x768 rich multi-object studio tabletop geometry + checker textures
    w, h = 768, 768
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    checker = (((xx // 48).astype(np.int32) + (yy // 48).astype(np.int32)) % 2) * 35
    base_r = np.clip(205 - 0.12 * yy + checker, 0, 255)
    base_g = np.clip(195 - 0.10 * yy + checker * 0.8, 0, 255)
    base_b = np.clip(185 - 0.08 * yy + checker * 0.6, 0, 255)
    studio = Image.fromarray(np.stack([base_r, base_g, base_b], axis=-1).astype(np.uint8), mode="RGB")
    sd = ImageDraw.Draw(studio)
    sd.ellipse((110, 190, 350, 430), fill=(215, 65, 55), outline=(90, 20, 20), width=4)
    sd.ellipse((165, 225, 225, 285), fill=(255, 175, 165))
    sd.rectangle((390, 220, 620, 450), fill=(42, 130, 195), outline=(18, 55, 92), width=4)
    sd.polygon([(260, 640), (410, 390), (560, 640)], fill=(50, 168, 92), outline=(18, 75, 40), width=4)
    sd.text((40, 36), "OBJECTS: RED SPHERE, BLUE CUBE, GREEN PYRAMID", fill=(30, 30, 36), font=_load_font(24))
    p3 = IMG_DIR / "scene_objects_768.png"
    studio.save(p3, format="PNG")
    meta.append({"path": str(p3), "relpath": "images/scene_objects_768.png", "width": w, "height": h, "source": "synthetic_studio_objects"})

    # 4. Real video frame extracted from H3 768p reference clip (if present)
    if H3_REAL_MP4.exists():
        container = av.open(str(H3_REAL_MP4))
        frame_img = None
        for idx, frame in enumerate(container.decode(video=0)):
            if idx == 36:
                frame_img = frame.to_image()
                break
        container.close()
        if frame_img is not None:
            # Native 1344x768 real frame + 768x768 center crop + 1024x1024 resized
            p4 = IMG_DIR / "scene_h3_real_1344x768.png"
            frame_img.save(p4, format="PNG")
            meta.append({"path": str(p4), "relpath": "images/scene_h3_real_1344x768.png", "width": frame_img.width, "height": frame_img.height, "source": str(H3_REAL_MP4)})

            fw, fh = frame_img.size
            left = (fw - fh) // 2
            crop768 = frame_img.crop((left, 0, left + fh, fh)).resize((768, 768), Image.Resampling.LANCZOS)
            p5 = IMG_DIR / "scene_h3_real_768.png"
            crop768.save(p5, format="PNG")
            meta.append({"path": str(p5), "relpath": "images/scene_h3_real_768.png", "width": 768, "height": 768, "source": str(H3_REAL_MP4)})

            crop1024 = crop768.resize((1024, 1024), Image.Resampling.LANCZOS)
            p6 = IMG_DIR / "scene_h3_real_1024.png"
            crop1024.save(p6, format="PNG")
            meta.append({"path": str(p6), "relpath": "images/scene_h3_real_1024.png", "width": 1024, "height": 1024, "source": str(H3_REAL_MP4)})

    return meta


def _synthesize_formant_speech(duration_s: float, sr: int = 16000, seed: int = 7) -> np.ndarray:
    """Synthesize clean, non-clipping 16 kHz speech-like formant & harmonic cadence."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * sr))
    t = np.arange(n_samples, dtype=np.float64) / sr
    signal = np.zeros(n_samples, dtype=np.float64)

    # Vowel formant table (F1, F2, F3 in Hz)
    vowels = [
        (730.0, 1090.0, 2440.0),  # /a/
        (530.0, 1840.0, 2480.0),  # /e/
        (270.0, 2290.0, 3010.0),  # /i/
        (570.0, 840.0, 2410.0),   # /o/
        (300.0, 870.0, 2240.0),   # /u/
    ]

    cur = 0.08
    phrase_idx = 0
    while cur < duration_s - 0.15:
        syllables = int(rng.integers(4, 9))
        for _ in range(syllables):
            syl_dur = float(rng.uniform(0.16, 0.28))
            if cur + syl_dur > duration_s - 0.08:
                break
            i0 = int(cur * sr)
            i1 = min(n_samples, int((cur + syl_dur) * sr))
            st = np.arange(i1 - i0, dtype=np.float64) / sr
            # Smooth Hann-like syllable envelope
            env = np.sin(math.pi * st / max(syl_dur, 1e-6)) ** 1.2
            f0 = 135.0 + 30.0 * math.sin(0.9 * cur + phrase_idx) + float(rng.uniform(-10.0, 10.0))
            f1, f2, f3 = vowels[int(rng.integers(0, len(vowels)))]

            # Fundamental + low harmonics + damped formant resonances
            phase0 = 2.0 * math.pi * f0 * st
            voiced = (
                0.35 * np.sin(phase0)
                + 0.22 * np.sin(2.0 * phase0)
                + 0.14 * np.sin(3.0 * phase0)
                + 0.30 * np.sin(2.0 * math.pi * f1 * st)
                + 0.18 * np.sin(2.0 * math.pi * f2 * st)
                + 0.08 * np.sin(2.0 * math.pi * f3 * st)
            )
            signal[i0:i1] += env * voiced
            cur += syl_dur + float(rng.uniform(0.03, 0.08))
        # Natural inter-phrase pause
        cur += float(rng.uniform(0.28, 0.50))
        phrase_idx += 1

    # Add gentle room-tone floor and normalize to -16 dBFS peak ~ 0.65
    signal += 0.002 * rng.standard_normal(n_samples)
    peak = float(np.max(np.abs(signal))) + 1e-9
    signal = (signal / peak) * 0.65
    return np.clip(signal, -0.99, 0.99).astype(np.float32)


def _write_wav_pcm16(path: Path, samples: np.ndarray, sr: int = 16000) -> dict[str, Any]:
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    return {
        "path": str(path),
        "relpath": f"audio/{path.name}",
        "sample_rate": sr,
        "channels": 1,
        "duration_s": round(len(samples) / sr, 3),
        "rms": round(rms, 5),
        "size_bytes": path.stat().st_size,
    }


def generate_audio() -> list[dict[str, Any]]:
    AUD_DIR.mkdir(parents=True, exist_ok=True)
    meta: list[dict[str, Any]] = []
    for dur, seed in [(5.0, 101), (15.0, 202), (30.0, 303)]:
        wav_path = AUD_DIR / f"speech_harmonic_{int(dur)}s_16k.wav"
        samples = _synthesize_formant_speech(dur, sr=16000, seed=seed)
        info = _write_wav_pcm16(wav_path, samples, sr=16000)
        info["source"] = "synthetic_formant_speech"
        meta.append(info)

    # Extract & resample real audio track from H3 profiling clip if present
    if H3_REAL_MP4.exists():
        container = av.open(str(H3_REAL_MP4))
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if audio_streams:
            resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
            chunks = []
            for frame in container.decode(audio=0):
                for rf in resampler.resample(frame):
                    chunks.append(rf.to_ndarray().reshape(-1))
            for rf in resampler.resample(None):
                chunks.append(rf.to_ndarray().reshape(-1))
            if chunks:
                arr = np.concatenate(chunks).astype(np.float32)
                peak = float(np.max(np.abs(arr))) + 1e-9
                if peak > 0.95:
                    arr = arr / peak * 0.8
                wav_path = AUD_DIR / "h3_real_audio_4s_16k.wav"
                info = _write_wav_pcm16(wav_path, arr, sr=16000)
                info["source"] = str(H3_REAL_MP4)
                meta.append(info)
        container.close()

    return meta


def _generate_synthetic_video(out_path: Path, width: int = 768, height: int = 432, fps: int = 24, duration_s: float = 4.0) -> dict[str, Any]:
    """Synthesize a 4s 24fps multi-object motion video with synchronized 16kHz audio via PyAV + PIL."""
    n_frames = int(fps * duration_s)
    sr = 16000
    audio_samples = _synthesize_formant_speech(duration_s, sr=sr, seed=404)
    font = _load_font(24)

    container = av.open(str(out_path), mode="w")
    vstream = container.add_stream("libx264", rate=fps)
    vstream.width = width
    vstream.height = height
    vstream.pix_fmt = "yuv420p"
    vstream.options = {"crf": "20", "preset": "medium"}

    astream = container.add_stream("aac", rate=sr)
    astream.layout = "mono"

    # Encode video frames
    y_grad = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    for i in range(n_frames):
        t = i / fps
        phase = 2.0 * math.pi * (t / duration_s)
        r = np.clip(24 + 75 * (1.0 - y_grad) + 25 * math.sin(phase), 0, 255)
        g = np.clip(38 + 90 * (1.0 - y_grad) + 20 * math.cos(phase), 0, 255)
        b = np.clip(72 + 120 * (1.0 - y_grad), 0, 255)
        arr = np.broadcast_to(np.stack([r, g, b], axis=-1), (height, width, 3)).astype(np.uint8).copy()
        img = Image.fromarray(arr, mode="RGB")
        d = ImageDraw.Draw(img)

        # Ground plane + moving grid lines
        d.rectangle((0, int(height * 0.72), width, height), fill=(26, 34, 48))
        offset = int((i * 10) % 64)
        for gx in range(-64 + offset, width + 64, 64):
            d.line((gx, int(height * 0.72), gx - 40, height), fill=(64, 86, 118), width=2)

        # Orbiting red sphere
        cx1 = int(width * 0.30 + 110 * math.cos(phase * 1.5))
        cy1 = int(height * 0.44 + 75 * math.sin(phase * 1.5))
        d.ellipse((cx1 - 42, cy1 - 42, cx1 + 42, cy1 + 42), fill=(230, 68, 58), outline=(255, 220, 210), width=3)

        # Gliding blue rover box
        bx = int(60 + (width - 200) * (t / duration_s))
        by = int(height * 0.60)
        d.rounded_rectangle((bx, by, bx + 120, by + 56), radius=10, fill=(48, 148, 226), outline=(215, 240, 255), width=3)
        d.ellipse((bx + 14, by + 44, bx + 42, by + 72), fill=(20, 24, 30), outline=(180, 195, 210), width=3)
        d.ellipse((bx + 78, by + 44, bx + 106, by + 72), fill=(20, 24, 30), outline=(180, 195, 210), width=3)

        # Rotating green triangle
        cx2, cy2 = int(width * 0.72), int(height * 0.38)
        pts = []
        for k in range(3):
            ang = phase * 2.0 + k * (2.0 * math.pi / 3.0)
            pts.append((cx2 + 54 * math.cos(ang), cy2 + 54 * math.sin(ang)))
        d.polygon(pts, fill=(56, 186, 108), outline=(220, 255, 232), width=3)

        # HUD timestamp
        d.rounded_rectangle((18, 16, 370, 58), radius=8, fill=(14, 20, 32), outline=(110, 185, 245), width=2)
        d.text((30, 24), f"ZIPOMNI TEST CLIP  t={t:04.2f}s  F{i:02d}", fill=(235, 245, 255), font=font)

        vframe = av.VideoFrame.from_image(img)
        for pkt in vstream.encode(vframe):
            container.mux(pkt)

    for pkt in vstream.encode():
        container.mux(pkt)

    # Encode audio in 1024-sample AAC frames
    frame_sz = 1024
    pts = 0
    for start in range(0, len(audio_samples), frame_sz):
        chunk = audio_samples[start : start + frame_sz]
        if len(chunk) < frame_sz:
            chunk = np.pad(chunk, (0, frame_sz - len(chunk)))
        aframe = av.AudioFrame.from_ndarray(chunk[None, :].astype(np.float32), format="fltp", layout="mono")
        aframe.sample_rate = sr
        aframe.pts = pts
        pts += len(chunk)
        for pkt in astream.encode(aframe):
            container.mux(pkt)
    for pkt in astream.encode():
        container.mux(pkt)

    container.close()
    return {
        "path": str(out_path),
        "relpath": f"videos/{out_path.name}",
        "width": width,
        "height": height,
        "fps": fps,
        "frames": n_frames,
        "duration_s": duration_s,
        "has_audio": True,
        "audio_sample_rate": sr,
        "size_bytes": out_path.stat().st_size,
        "source": "synthetic_multiobject_av",
    }


def generate_videos() -> list[dict[str, Any]]:
    VID_DIR.mkdir(parents=True, exist_ok=True)
    meta: list[dict[str, Any]] = []

    # 1. Synthetic 4s 24fps 768x432 multi-object AV clip
    p_syn = VID_DIR / "clip_synthetic_motion_4s_24fps.mp4"
    meta.append(_generate_synthetic_video(p_syn, width=768, height=432, fps=24, duration_s=4.0))

    # 2. Real clean 768p 24fps AV clips copied from H3 profiling runs
    for src, dst_name in [
        (H3_REAL_MP4, "clip_h3_real_768p_24fps.mp4"),
        (H3_BASE_MP4, "clip_h3_baseline_768p_24fps.mp4"),
    ]:
        if src.exists():
            dst = VID_DIR / dst_name
            shutil.copy2(src, dst)
            c = av.open(str(dst))
            vs = c.streams.video[0]
            as_ = c.streams.audio[0] if c.streams.audio else None
            dur = round(c.duration / av.time_base, 3) if c.duration else None
            meta.append(
                {
                    "path": str(dst),
                    "relpath": f"videos/{dst_name}",
                    "width": vs.width,
                    "height": vs.height,
                    "fps": float(vs.average_rate) if vs.average_rate else 24.0,
                    "frames": vs.frames,
                    "duration_s": dur,
                    "has_audio": as_ is not None,
                    "audio_sample_rate": as_.rate if as_ is not None else None,
                    "size_bytes": dst.stat().st_size,
                    "source": str(src),
                }
            )
            c.close()

    return meta


def generate_prompt_suite(images: list[dict[str, Any]], audio: list[dict[str, Any]], videos: list[dict[str, Any]]) -> Path:
    img_by_name = {Path(x["path"]).name: x for x in images}
    aud_by_name = {Path(x["path"]).name: x for x in audio}
    vid_by_name = {Path(x["path"]).name: x for x in videos}

    suite = {
        "schema_version": "1.0",
        "fixture_root": str(FIXTURE_DIR),
        "description": "Structured multimodal evaluation prompt suite for ZipOmni (Text, Image+Text, Audio+Text, Video+Audio+Text, and Text->Video DiT).",
        "assets": {
            "images": images,
            "audio": audio,
            "videos": videos,
        },
        "prompts": [
            # --- 1. Text-only (Decode-heavy & Prefill-heavy) ---
            {
                "id": "text_decode_01",
                "category": "text_only",
                "input_modalities": ["text"],
                "output_modalities": ["text", "audio"],
                "workload_profile": "decode_heavy",
                "system_prompt": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.",
                "user_text": "Explain how pipeline parallelism reduces memory pressure when serving large multimodal transformers across two GPUs, in four concise sentences.",
                "max_new_tokens": 128,
            },
            {
                "id": "text_prefill_02",
                "category": "text_only",
                "input_modalities": ["text"],
                "output_modalities": ["text"],
                "workload_profile": "prefill_heavy",
                "system_prompt": "You are a helpful systems engineering assistant.",
                "user_text": (
                    "Analyze the following GPU serving telemetry log and summarize the top three bottlenecks "
                    "across prefill compute saturation, PCIe host-staged inter-GPU transfers, and software power-cap "
                    "clock throttling. "
                )
                + " ".join(
                    f"[t={i:03d}s gpu0_pwr={425 + (i % 25)}W gpu0_clk={2310 - (i % 5)*60}MHz "
                    f"gpu1_pwr={240 + (i % 40)}W stage={'prefill' if i % 3 else 'decode'} "
                    f"itl_ms={18.4 + (i % 7)*1.3:.1f}]"
                    for i in range(64)
                ),
                "max_new_tokens": 96,
            },
            # --- 2. Image + Text -> Text + Audio ---
            {
                "id": "img_urban_01",
                "category": "image_text_to_text_audio",
                "input_modalities": ["image", "text"],
                "output_modalities": ["text", "audio"],
                "workload_profile": "balanced",
                "image": img_by_name["scene_urban_1024.png"]["path"],
                "image_relpath": img_by_name["scene_urban_1024.png"]["relpath"],
                "user_text": "Describe the waterfront skyline in this image and read out the station sign text aloud.",
                "max_new_tokens": 128,
            },
            {
                "id": "img_chart_02",
                "category": "image_text_to_text_audio",
                "input_modalities": ["image", "text"],
                "output_modalities": ["text", "audio"],
                "workload_profile": "balanced",
                "image": img_by_name["scene_chart_768.png"]["path"],
                "image_relpath": img_by_name["scene_chart_768.png"]["relpath"],
                "user_text": "Summarize the throughput trend in the top chart and identify which stage has the highest latency in the bottom bar chart.",
                "max_new_tokens": 128,
            },
            {
                "id": "img_objects_03",
                "category": "image_text_to_text_audio",
                "input_modalities": ["image", "text"],
                "output_modalities": ["text", "audio"],
                "workload_profile": "balanced",
                "image": img_by_name["scene_objects_768.png"]["path"],
                "image_relpath": img_by_name["scene_objects_768.png"]["relpath"],
                "user_text": "List the geometric objects visible in this scene, their colors, and their relative positions.",
                "max_new_tokens": 96,
            },
            *(
                [
                    {
                        "id": "img_h3_real_04",
                        "category": "image_text_to_text_audio",
                        "input_modalities": ["image", "text"],
                        "output_modalities": ["text", "audio"],
                        "workload_profile": "balanced",
                        "image": img_by_name["scene_h3_real_1024.png"]["path"],
                        "image_relpath": img_by_name["scene_h3_real_1024.png"]["relpath"],
                        "user_text": "Describe the lighting, subject, and environment in this frame in vivid spoken detail.",
                        "max_new_tokens": 128,
                    }
                ]
                if "scene_h3_real_1024.png" in img_by_name
                else []
            ),
            # --- 3. Audio + Text -> Text + Audio ---
            {
                "id": "aud_short_5s_01",
                "category": "audio_text_to_text_audio",
                "input_modalities": ["audio", "text"],
                "output_modalities": ["text", "audio"],
                "workload_profile": "streaming_audio",
                "audio": aud_by_name["speech_harmonic_5s_16k.wav"]["path"],
                "audio_relpath": aud_by_name["speech_harmonic_5s_16k.wav"]["relpath"],
                "audio_duration_s": 5.0,
                "user_text": "Listen to this 5-second audio clip and describe its acoustic rhythm, pitch contour, and cadence.",
                "max_new_tokens": 96,
            },
            {
                "id": "aud_med_15s_02",
                "category": "audio_text_to_text_audio",
                "input_modalities": ["audio", "text"],
                "output_modalities": ["text", "audio"],
                "workload_profile": "streaming_audio",
                "audio": aud_by_name["speech_harmonic_15s_16k.wav"]["path"],
                "audio_relpath": aud_by_name["speech_harmonic_15s_16k.wav"]["relpath"],
                "audio_duration_s": 15.0,
                "user_text": "Analyze the phrasing, pauses, and tonal structure of this 15-second audio recording and respond conversationally.",
                "max_new_tokens": 128,
            },
            {
                "id": "aud_long_30s_03",
                "category": "audio_text_to_text_audio",
                "input_modalities": ["audio", "text"],
                "output_modalities": ["text", "audio"],
                "workload_profile": "prefill_heavy",
                "audio": aud_by_name["speech_harmonic_30s_16k.wav"]["path"],
                "audio_relpath": aud_by_name["speech_harmonic_30s_16k.wav"]["relpath"],
                "audio_duration_s": 30.0,
                "user_text": "Provide a concise audio summary of this full 30-second clip, noting tempo shifts and silent intervals.",
                "max_new_tokens": 128,
            },
            # --- 4. Video + Audio + Text -> Text + Audio ---
            {
                "id": "vid_synthetic_av_01",
                "category": "video_audio_text_to_text_audio",
                "input_modalities": ["video", "audio", "text"],
                "output_modalities": ["text", "audio"],
                "workload_profile": "prefill_heavy",
                "video": vid_by_name["clip_synthetic_motion_4s_24fps.mp4"]["path"],
                "video_relpath": vid_by_name["clip_synthetic_motion_4s_24fps.mp4"]["relpath"],
                "use_audio_in_video": True,
                "user_text": "Describe the moving objects in this 4-second video, their trajectories, and the accompanying audio.",
                "max_new_tokens": 128,
            },
            *(
                [
                    {
                        "id": "vid_h3_real_av_02",
                        "category": "video_audio_text_to_text_audio",
                        "input_modalities": ["video", "audio", "text"],
                        "output_modalities": ["text", "audio"],
                        "workload_profile": "prefill_heavy",
                        "video": vid_by_name["clip_h3_real_768p_24fps.mp4"]["path"],
                        "video_relpath": vid_by_name["clip_h3_real_768p_24fps.mp4"]["relpath"],
                        "use_audio_in_video": True,
                        "user_text": "Watch this video and listen to its soundtrack. Summarize what happens visually and aurally from start to finish.",
                        "max_new_tokens": 128,
                    }
                ]
                if "clip_h3_real_768p_24fps.mp4" in vid_by_name
                else []
            ),
            # --- 5. Text -> Video DiT ---
            {
                "id": "dit_t2v_01",
                "category": "text_to_video_dit",
                "input_modalities": ["text"],
                "output_modalities": ["video"],
                "workload_profile": "dit_video",
                "prompt": "A golden retriever running joyfully along a sunlit ocean beach at sunset, cinematic slow motion, sparkling waves, warm volumetric lighting, 4k detailed fur.",
                "negative_prompt": "blurry, distorted, low quality, static, watermark, artifacts",
                "height": 480,
                "width": 832,
                "num_frames": 33,
                "fps": 16,
                "num_inference_steps": 20,
                "guidance_scale": 5.0,
                "seed": 42,
            },
            {
                "id": "dit_t2v_02",
                "category": "text_to_video_dit",
                "input_modalities": ["text"],
                "output_modalities": ["video"],
                "workload_profile": "dit_video",
                "prompt": "Aerial drone glide over a neon-lit cyberpunk harbor city at night after rain, reflections rippling on dark water, autonomous ferries moving smoothly, ultra-detailed cinematography.",
                "negative_prompt": "blurry, flickering, deformed, text overlay, low contrast",
                "height": 480,
                "width": 832,
                "num_frames": 49,
                "fps": 16,
                "num_inference_steps": 30,
                "guidance_scale": 5.0,
                "seed": 1337,
            },
            {
                "id": "dit_t2v_03",
                "category": "text_to_video_dit",
                "input_modalities": ["text"],
                "output_modalities": ["video"],
                "workload_profile": "dit_video",
                "prompt": "Close-up studio macro shot of a glass prism rotating on dark slate, splitting a beam of white light into crisp rainbow caustics, smooth camera dolly.",
                "negative_prompt": "grainy, jittery, overexposed, low resolution",
                "height": 480,
                "width": 832,
                "num_frames": 33,
                "fps": 16,
                "num_inference_steps": 20,
                "guidance_scale": 5.0,
                "seed": 2026,
            },
        ],
    }

    out_json = FIXTURE_DIR / "omni_prompts.json"
    out_json.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    return out_json


def main() -> None:
    images = generate_images()
    audio = generate_audio()
    videos = generate_videos()
    out_json = generate_prompt_suite(images, audio, videos)
    print(f"Generated {len(images)} images, {len(audio)} audio WAVs, {len(videos)} videos")
    print(f"Prompt suite written to {out_json}")
    for section, items in [("images", images), ("audio", audio), ("videos", videos)]:
        for item in items:
            print(f"  [{section}] {item['relpath']} ({os.path.getsize(item['path'])/1e3:.1f} KB)")


if __name__ == "__main__":
    main()
