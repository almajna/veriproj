"""Real-time paced 16 kHz mono PCM s16le streamer from WAV/MP3/MP4/M4A files + live smoke test CLI."""

from __future__ import annotations

import argparse
import asyncio
import logging
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import AsyncIterator

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logger = logging.getLogger(__name__)

BYTES_PER_SAMPLE = 2  # s16le
DEFAULT_SAMPLE_RATE = 16000
BYTES_PER_SECOND = DEFAULT_SAMPLE_RATE * BYTES_PER_SAMPLE  # 32,000 bytes/sec


def decode_audio_to_pcm16_16khz(path: str | Path) -> bytes:
    """
    Decode WAV/MP3/MP4/M4A/AIFF audio into raw 16 kHz mono signed 16-bit little-endian PCM.
    Uses stdlib `wave` directly when already 16 kHz mono 16-bit WAV; otherwise invokes `ffmpeg`.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    if file_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(file_path), "rb") as wf:
                if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000:
                    return wf.readframes(wf.getnframes())
        except wave.Error:
            pass

    ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    if not Path(ffmpeg_bin).exists() and shutil.which("ffmpeg") is None:
        raise RuntimeError(f"ffmpeg is required to transcode {file_path.name} to 16kHz PCM.")

    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(file_path),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return proc.stdout


def pcm_duration_seconds(pcm_bytes: bytes) -> float:
    return len(pcm_bytes) / float(BYTES_PER_SECOND)


async def stream_pcm_chunks(
    pcm_bytes: bytes,
    chunk_ms: int = 80,
    speed: float = 1.0,
    trailing_silence_ms: int = 800,
) -> AsyncIterator[tuple[bytes, float, float]]:
    """
    Yield `(chunk_bytes, elapsed_audio_seconds, total_audio_seconds)` paced at `speed`x real-time.
    Note: AssemblyAI v3 WebSocket requires chunks between 20ms and 1000ms (80ms = 2560 bytes)
    and closes with code 3007 if sent faster than real-time, so live sessions use speed=1.0.
    """
    chunk_ms = max(20, min(1000, chunk_ms))
    chunk_bytes_len = int((DEFAULT_SAMPLE_RATE * BYTES_PER_SAMPLE * chunk_ms) / 1000)

    payload = pcm_bytes
    if trailing_silence_ms > 0:
        silence_bytes = b"\x00" * int((DEFAULT_SAMPLE_RATE * BYTES_PER_SAMPLE * trailing_silence_ms) / 1000)
        payload = pcm_bytes + silence_bytes

    total_sec = len(payload) / float(BYTES_PER_SECOND)
    start_wall = time.perf_counter()
    offset = 0
    chunk_idx = 0

    while offset < len(payload):
        chunk = payload[offset : offset + chunk_bytes_len]
        # Pad final runt frame to >= 20ms (640 bytes) so AssemblyAI never rejects with 3007
        if len(chunk) < 640:
            chunk = chunk + (b"\x00" * (640 - len(chunk)))

        offset += chunk_bytes_len
        elapsed_audio_sec = min(total_sec, offset / float(BYTES_PER_SECOND))
        yield chunk, elapsed_audio_sec, total_sec

        chunk_idx += 1
        if speed > 0:
            target_wall = start_wall + ((chunk_idx * (chunk_ms / 1000.0)) / speed)
            sleep_for = target_wall - time.perf_counter()
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)
        else:
            await asyncio.sleep(0)


async def stream_file_realtime(
    path: str | Path,
    chunk_ms: int = 80,
    speed: float = 1.0,
    trailing_silence_ms: int = 900,
) -> AsyncIterator[tuple[bytes, float, float]]:
    pcm = await asyncio.to_thread(decode_audio_to_pcm16_16khz, path)
    async for item in stream_pcm_chunks(
        pcm,
        chunk_ms=chunk_ms,
        speed=speed,
        trailing_silence_ms=trailing_silence_ms,
    ):
        yield item


async def run_live_smoke_test(clip_path: str | Path, topic: str = "Semiconductor and AI earnings call") -> dict:
    """
    End-to-end live smoke test: streams a WAV/MP3 clip at 1x real-time through AssemblyAI v3,
    Speculative Claim Gate, Parallel /v1/decisions (+ /v1/extract), and Closed-Loop
    UpdateConfiguration feedback, printing the real per-stage latency breakdown.
    """
    from app.claim_gate import SpeculativeClaimGate
    from app.config import get_settings
    from app.feedback_loop import EntityFeedbackController
    from app.models import AAITurnEvent, AAIUpdateConfigurationPayload, ClaimVerdict, ParallelCitation
    from app.parallel_client import CoalescingVerificationQueue, ParallelClient
    from app.stt_client import AssemblyAIStreamingClient
    from app.telemetry import SessionTelemetry

    settings = get_settings()
    telemetry = SessionTelemetry(speech_model=settings.assemblyai_speech_model)
    gate = SpeculativeClaimGate(settings=settings)
    parallel = ParallelClient(settings=settings)

    verdicts_collected: list[ClaimVerdict] = []
    turns_collected: list[str] = []

    stt_ref: dict[str, AssemblyAIStreamingClient] = {}

    async def _send_cfg(payload: AAIUpdateConfigurationPayload) -> None:
        if "client" in stt_ref:
            await stt_ref["client"].send_update_configuration(payload)

    feedback = EntityFeedbackController(session_topic=topic, on_send_update=_send_cfg)

    async def _on_verdicts(verdicts: list[ClaimVerdict], citations: list[ParallelCitation]) -> None:
        for v in verdicts:
            verdicts_collected.append(v)
            telemetry.record_claim_verdict_latency(v.latency)
            print(
                f"  [VERDICT] {v.verdict} ({v.probability:.0%}) | {v.claim_text}\n"
                f"            Latency: STT={v.latency.stt_ms:.0f}ms Gate={v.latency.gate_ms:.1f}ms "
                f"Verify={v.latency.verify_ms:.0f}ms Extract={v.latency.extract_ms:.0f}ms "
                f"Total={v.latency.total_ms:.0f}ms"
            )
        seeds = [e for v in verdicts for e in v.discovered_entities]
        _, diff = await feedback.process_citations(citations, seed_entities=seeds)
        if diff:
            telemetry.record_keyterm_update(len(diff.active_keyterms), diff.sent_to_stt)
            print(f"  [FEEDBACK -> STT UpdateConfiguration] +{len(diff.added_terms)} terms: {diff.added_terms[:8]}")

    coalescer = CoalescingVerificationQueue(
        parallel_client=parallel,
        on_verdicts_ready=_on_verdicts,
        session_topic=topic,
        on_decisions_called=telemetry.record_decisions_call,
        on_extract_called=telemetry.record_extract_call,
    )

    async def _on_turn(turn: AAITurnEvent, stt_ms: float) -> None:
        telemetry.record_stt_latency(stt_ms)
        speaker = turn.speaker_label or "A"
        tag = "FINAL" if turn.end_of_turn else "partial"
        if turn.end_of_turn and turn.transcript.strip():
            turns_collected.append(turn.transcript.strip())
            print(f"[{tag} Speaker {speaker} | STT {stt_ms:.0f}ms] {turn.transcript}")

        # Dispatch on end_of_turn so partial revisions (e.g. decimals like 30.8) never spam duplicate calls
        if not turn.end_of_turn:
            return

        dispatched, suppressed, gate_ms = await gate.process_turn(
            transcript=turn.transcript,
            turn_order=turn.turn_order,
            end_of_turn=turn.end_of_turn,
            speaker_label=speaker,
            session_topic=topic,
            t_stt_ms=stt_ms,
        )
        telemetry.record_gate_latency(gate_ms)
        for _ in range(suppressed):
            telemetry.record_claim_suppressed()
        for clm in dispatched:
            telemetry.record_claim_dispatched()
            coalescer.update_context(" ".join(turns_collected[-3:]))
            await coalescer.submit(clm, flush_immediately=False)
        if dispatched and turn.end_of_turn:
            await coalescer.flush_ready_keys()

    stt = AssemblyAIStreamingClient(
        on_turn=_on_turn,
        speech_model=settings.assemblyai_speech_model,
        speaker_labels=True,
        settings=settings,
    )
    stt_ref["client"] = stt

    telemetry.start_stt_clock()
    await stt.connect()
    try:
        async for chunk, _, _ in stream_file_realtime(clip_path, chunk_ms=80, speed=1.0, trailing_silence_ms=1400):
            await stt.send_audio_chunk(chunk)
        await stt.force_endpoint()
        await asyncio.sleep(0.8)
    finally:
        await stt.close()
        telemetry.stop_stt_clock()
        await coalescer.flush_all()
        await parallel.aclose()

    snap = telemetry.snapshot()
    print("\n=== LIVE SMOKE TEST SUMMARY ===")
    print(f"Speech Model:    {stt.applied_model or settings.assemblyai_speech_model}")
    print(f"STT Latency:     p50={snap.waterfall.stt.p50_ms}ms | p95={snap.waterfall.stt.p95_ms}ms")
    print(f"Gate Latency:    p50={snap.waterfall.gate.p50_ms}ms | p95={snap.waterfall.gate.p95_ms}ms")
    print(f"Verify Latency:  p50={snap.waterfall.verify.p50_ms}ms | p95={snap.waterfall.verify.p95_ms}ms")
    print(f"Glass-to-Glass:  p50={snap.waterfall.total.p50_ms}ms | p95={snap.waterfall.total.p95_ms}ms")
    print(f"Claims Verified: {len(verdicts_collected)} (Suppressed duplicates: {snap.claims_suppressed_dedup})")
    print(f"Keyterm Updates: {snap.keyterm_updates_sent} (Active keyterms: {snap.active_keyterm_count})")
    print(
        f"Session Cost:    ${snap.cost.total_usd:.5f} "
        f"(AAI=${snap.cost.assemblyai_usd:.5f} | Parallel=${snap.cost.parallel_usd:.5f}) "
        f"-> Projected ${snap.cost.projected_hourly_usd:.3f}/hr"
    )
    return snap.model_dump()


def main() -> None:
    parser = argparse.ArgumentParser(description="VERITAS-LOOP live audio replay smoke test")
    parser.add_argument("--clip", required=True, help="Path to WAV/MP3/MP4 clip")
    parser.add_argument("--topic", default="Semiconductor and biotech earnings verification")
    args = parser.parse_args()
    asyncio.run(run_live_smoke_test(args.clip, topic=args.topic))


if __name__ == "__main__":
    main()
