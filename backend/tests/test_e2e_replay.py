"""End-to-end replay tests covering PCM audio streaming, closed-loop pipeline, and FastAPI /ws/session."""

from __future__ import annotations

import math
import struct
import tempfile
import wave
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.audio_replay import decode_audio_to_pcm16_16khz, pcm_duration_seconds, stream_pcm_chunks
from app.main import app


def _write_test_wav(path: Path, seconds: float = 0.4, sample_rate: int = 16000) -> None:
    n_samples = int(seconds * sample_rate)
    buf = bytearray()
    for i in range(n_samples):
        sample = int(4000 * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
        buf.extend(struct.pack("<h", sample))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(buf))


@pytest.mark.asyncio
async def test_audio_replay_pcm_chunk_sizing() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "clip.wav"
        _write_test_wav(wav_path, seconds=0.45)
        pcm = decode_audio_to_pcm16_16khz(wav_path)
        assert pytest.approx(pcm_duration_seconds(pcm), rel=0.02) == 0.45

        chunks: list[bytes] = []
        async for chunk, _, _ in stream_pcm_chunks(pcm, chunk_ms=80, speed=50.0, trailing_silence_ms=160):
            # AssemblyAI v3 requires chunks strictly between 20ms (640B) and 1000ms (32000B)
            assert 640 <= len(chunk) <= 32000
            chunks.append(chunk)
        assert len(chunks) >= 7


def test_rest_and_websocket_demo_fixture_end_to_end() -> None:
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    hjson = health.json()
    assert hjson["status"] == "ok"
    assert "assemblyai_api_key" not in hjson  # API keys never leaked to client

    fixture_res = client.get("/api/fixture")
    assert fixture_res.status_code == 200
    assert len(fixture_res.json()["events"]) >= 10

    verdicts_seen: list[dict] = []
    feedback_seen: list[dict] = []
    turns_seen: list[dict] = []

    with client.websocket_connect("/ws/session") as ws:
        initial = ws.receive_json()
        assert initial["event_type"] == "telemetry"

        ws.send_json({"action": "start_fixture", "speed": 40.0, "ab_mode": True})

        for _ in range(80):
            msg = ws.receive_json()
            etype = msg["event_type"]
            if etype == "verdict":
                verdicts_seen.append(msg["payload"])
            elif etype == "feedback_diff":
                feedback_seen.append(msg["payload"])
            elif etype == "transcript_turn":
                turns_seen.append(msg["payload"])
            elif etype == "session_ended":
                break

    verdict_statuses = {v["verdict"] for v in verdicts_seen}
    assert {"VERIFIED", "DISPUTED", "NEEDS_CONTEXT", "UNVERIFIABLE"}.issubset(verdict_statuses)
    assert len(feedback_seen) >= 3
    # Verify A/B mode emitted both static_baseline and closed_loop turns
    variants = {t["stream_variant"] for t in turns_seen}
    assert "closed_loop" in variants
    assert "static_baseline" in variants
