"""FastAPI application: /ws/session streaming HUD orchestrator + REST clip & fixture endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.audio_replay import pcm_duration_seconds, decode_audio_to_pcm16_16khz, stream_pcm_chunks
from app.claim_gate import (
    SpeculativeClaimGate,
    extract_normalized_numbers,
    infer_active_subject_from_turns,
    is_generic_topic_label,
    partial_has_verifiable_signal,
    preload_mlx_model,
)
from app.config import REPO_ROOT, Settings, get_settings
from app.demo_fixture import build_demo_fixture_events
from app.feedback_loop import EntityFeedbackController
from app.models import (
    AAITurnEvent,
    AAIUpdateConfigurationPayload,
    ClaimLatencyBreakdown,
    ClaimVerdict,
    ParallelCitation,
    SessionEvent,
    TranscriptTurnHUD,
)
from app.parallel_client import CoalescingVerificationQueue, ParallelClient
from app.stt_client import AssemblyAIStreamingClient
from app.telemetry import SessionTelemetry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("veritas_loop")

EVAL_CLIPS_DIR = REPO_ROOT / "data" / "eval_clips"

@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    if settings.claim_gate_backend == "local_mlx":
        await asyncio.to_thread(preload_mlx_model, settings.mlx_model_id)
    yield


app = FastAPI(
    title="VERITAS-LOOP Backend",
    version="1.0.0",
    description="Real-Time Claim Verifier with Closed-Loop Web-to-STT Adaptation",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _discover_clips() -> list[dict[str, Any]]:
    EVAL_CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = EVAL_CLIPS_DIR / "manifest.json"
    manifest_by_id: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in data.get("clips", []):
                manifest_by_id[item["clip_id"]] = item
        except Exception as exc:
            logger.warning("Failed reading manifest.json: %s", exc)

    clips: list[dict[str, Any]] = []
    for ext in ("*.wav", "*.mp3", "*.mp4", "*.m4a"):
        for fpath in sorted(EVAL_CLIPS_DIR.glob(ext)):
            clip_id = fpath.stem
            meta = manifest_by_id.get(clip_id, {})
            clips.append(
                {
                    "clip_id": clip_id,
                    "filename": fpath.name,
                    "title": meta.get("title", clip_id.replace("_", " ").title()),
                    "domain": meta.get("domain", "Earnings / Technical Briefing"),
                    "duration_seconds": meta.get("duration_seconds", 0.0),
                    "description": meta.get("description", ""),
                    "media_url": f"/api/clips/{clip_id}/media",
                }
            )
    return clips


def _resolve_clip_path(clip_id: str) -> Path:
    safe_id = Path(clip_id).name
    for suffix in (".wav", ".mp3", ".mp4", ".m4a"):
        candidate = EVAL_CLIPS_DIR / f"{safe_id}{suffix}"
        if candidate.exists():
            return candidate
    raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found in data/eval_clips/")


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    settings = get_settings()
    gate = SpeculativeClaimGate(settings=settings)
    return {
        "status": "ok",
        "speech_model": settings.assemblyai_speech_model,
        "claim_gate_backend": gate.active_backend,
        "has_assemblyai_key": bool(settings.assemblyai_api_key),
        "has_parallel_key": bool(settings.parallel_api_key),
        "clips_available": len(_discover_clips()),
    }


@app.get("/api/clips")
async def list_clips() -> dict[str, Any]:
    return {"clips": _discover_clips()}


@app.get("/api/clips/{clip_id}/media")
async def serve_clip_media(clip_id: str) -> FileResponse:
    path = _resolve_clip_path(clip_id)
    media_types = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".mp4": "video/mp4",
        ".m4a": "audio/mp4",
    }
    return FileResponse(
        path,
        media_type=media_types.get(path.suffix.lower(), "application/octet-stream"),
        filename=path.name,
    )


@app.get("/api/fixture")
async def get_demo_fixture() -> dict[str, Any]:
    return {"events": build_demo_fixture_events()}


class LiveSessionController:
    """Per-WebSocket session orchestrating STT, Claim Gate, Parallel Coalescer, and Feedback Loop."""

    def __init__(self, websocket: WebSocket, settings: Settings) -> None:
        self.ws = websocket
        self.settings = settings
        self.speech_model = settings.assemblyai_speech_model
        self.session_topic = ""
        self.dynamic_keyterms = True

        self.telemetry = SessionTelemetry(speech_model=self.speech_model)
        self.gate = SpeculativeClaimGate(settings=settings)
        self.parallel = ParallelClient(settings=settings)

        self.stt_primary: AssemblyAIStreamingClient | None = None
        self.stt_static_ab: AssemblyAIStreamingClient | None = None
        self._bg_task: asyncio.Task[None] | None = None
        self._turn_tasks: set[asyncio.Task[None]] = set()
        self._partial_eval_state: dict[int, tuple[int, tuple[str, ...]]] = {}
        self._last_claim_dispatch_mono: float = 0.0
        self._send_lock = asyncio.Lock()
        self._recent_turns: list[str] = []

        self.feedback = EntityFeedbackController(
            session_topic=self.session_topic,
            dynamic_enabled=self.dynamic_keyterms,
            on_send_update=self._forward_update_configuration,
        )
        self.coalescer = CoalescingVerificationQueue(
            parallel_client=self.parallel,
            on_verdicts_ready=self._on_verdicts_ready,
            session_topic=self.session_topic,
            on_decisions_called=self.telemetry.record_decisions_call,
            on_extract_called=self.telemetry.record_extract_call,
        )

    async def emit(self, event_type: str, payload: dict[str, Any]) -> None:
        ev = SessionEvent(
            event_type=event_type,  # type: ignore[arg-type]
            payload=payload,
            timestamp_ms=int(time.time() * 1000),
        )
        async with self._send_lock:
            await self.ws.send_text(ev.model_dump_json())

    async def emit_telemetry(self) -> None:
        await self.emit("telemetry", self.telemetry.snapshot().model_dump())

    async def _forward_update_configuration(self, payload: AAIUpdateConfigurationPayload) -> None:
        if self.stt_primary is not None:
            await self.stt_primary.send_update_configuration(payload)

    async def _on_verdicts_ready(
        self,
        verdicts: list[ClaimVerdict],
        citations: list[ParallelCitation],
    ) -> None:
        for v in verdicts:
            self.telemetry.record_claim_verdict_latency(v.latency)
            await self.emit("verdict", v.model_dump())

        seed_entities = [ent for v in verdicts for ent in v.discovered_entities]
        _, diff = await self.feedback.process_citations(citations, seed_entities=seed_entities)
        if diff is not None:
            self.telemetry.record_keyterm_update(
                active_count=len(diff.active_keyterms),
                sent_to_stt=diff.sent_to_stt,
            )
            await self.emit("feedback_diff", diff.model_dump())

        await self.emit_telemetry()

    async def _evaluate_and_dispatch_turn(
        self,
        transcript: str,
        turn_order: int,
        end_of_turn: bool,
        speaker: str,
        stt_ms: float,
    ) -> None:
        effective_topic = self.session_topic
        if not effective_topic:
            effective_topic = infer_active_subject_from_turns(self._recent_turns[-3:] + [transcript])
        self.coalescer.session_topic = effective_topic

        dispatched, suppressed, gate_ms = await self.gate.process_turn(
            transcript=transcript,
            turn_order=turn_order,
            end_of_turn=end_of_turn,
            speaker_label=speaker,
            session_topic=effective_topic,
            t_stt_ms=stt_ms,
        )
        if gate_ms > 0:
            self.telemetry.record_gate_latency(gate_ms)
        for _ in range(suppressed):
            self.telemetry.record_claim_suppressed()

        for clm in dispatched:
            now_mono = time.monotonic()
            # Enforce >= 4.0s spacing between non-revision dispatches in live streams to prevent spam
            if not clm.is_revision and self._last_claim_dispatch_mono > 0 and (now_mono - self._last_claim_dispatch_mono) < 4.0:
                self.telemetry.record_claim_suppressed()
                continue
            self._last_claim_dispatch_mono = now_mono
            self.telemetry.record_claim_dispatched()
            checking_payload = {
                "claim_id": clm.claim_id,
                "parent_claim_id": clm.parent_claim_id,
                "is_revision": clm.is_revision,
                "claim_text": clm.claim_text,
                "entity_group": clm.entity_group,
                "claim_type": clm.claim_type,
                "turn_order": clm.turn_order,
                "speaker_label": clm.speaker_label,
                "is_partial": not end_of_turn,
            }
            # Immediate mid-sentence pulsing white node signal before Parallel finishes
            await self.emit("claim_checking", checking_payload)
            await self.emit("claim_detected", checking_payload)
            self.coalescer.update_context(" ".join(self._recent_turns[-3:]))
            await self.coalescer.submit(clm, flush_immediately=not end_of_turn)

        if dispatched and end_of_turn:
            await self.coalescer.flush_ready_keys()

        await self.emit_telemetry()

    async def _handle_primary_turn(self, turn: AAITurnEvent, stt_ms: float) -> None:
        self.telemetry.record_stt_latency(stt_ms)
        speaker = turn.speaker_label or "A"
        matched_boosted = self.feedback.match_boosted_terms(turn.transcript)

        hud_turn = TranscriptTurnHUD(
            turn_order=turn.turn_order,
            speaker_label=speaker,
            transcript=turn.transcript,
            end_of_turn=turn.end_of_turn,
            stt_latency_ms=round(stt_ms, 1),
            boosted_terms_matched=matched_boosted,
            stream_variant="closed_loop" if self.stt_static_ab is not None else "primary",
            timestamp_ms=int(time.time() * 1000),
        )
        await self.emit("transcript_turn", hud_turn.model_dump())

        if turn.end_of_turn and turn.transcript.strip():
            self._recent_turns.append(turn.transcript.strip())
            self._recent_turns = self._recent_turns[-5:]
            self._partial_eval_state.pop(turn.turn_order, None)

        if not turn.end_of_turn:
            if not partial_has_verifiable_signal(turn.transcript):
                await self.emit_telemetry()
                return
            w_count = len(turn.transcript.split())
            norm_nums = tuple(extract_normalized_numbers(turn.transcript))
            prev_state = self._partial_eval_state.get(turn.turn_order)
            if prev_state is not None:
                prev_w, prev_nums = prev_state
                if w_count < prev_w + 3 and norm_nums == prev_nums:
                    await self.emit_telemetry()
                    return
            self._partial_eval_state[turn.turn_order] = (w_count, norm_nums)

        task = asyncio.create_task(
            self._evaluate_and_dispatch_turn(
                transcript=turn.transcript,
                turn_order=turn.turn_order,
                end_of_turn=turn.end_of_turn,
                speaker=speaker,
                stt_ms=stt_ms,
            )
        )
        self._turn_tasks.add(task)
        task.add_done_callback(self._turn_tasks.discard)

    async def _handle_static_ab_turn(self, turn: AAITurnEvent, stt_ms: float) -> None:
        hud_turn = TranscriptTurnHUD(
            turn_order=turn.turn_order,
            speaker_label=turn.speaker_label or "A",
            transcript=turn.transcript,
            end_of_turn=turn.end_of_turn,
            stt_latency_ms=round(stt_ms, 1),
            boosted_terms_matched=[],
            stream_variant="static_baseline",
            timestamp_ms=int(time.time() * 1000),
        )
        await self.emit("transcript_turn", hud_turn.model_dump())

    async def stop_active_streams(self) -> None:
        if self._bg_task and not self._bg_task.done():
            self._bg_task.cancel()
            try:
                await self._bg_task
            except asyncio.CancelledError:
                pass
        self._bg_task = None

        if self._turn_tasks:
            await asyncio.gather(*list(self._turn_tasks), return_exceptions=True)
            self._turn_tasks.clear()
        self._partial_eval_state.clear()
        self._last_claim_dispatch_mono = 0.0

        if self.stt_primary is not None:
            await self.stt_primary.close()
            self.stt_primary = None
        if self.stt_static_ab is not None:
            await self.stt_static_ab.close()
            self.stt_static_ab = None

        self.telemetry.stop_stt_clock()
        await self.coalescer.flush_all()

    async def _apply_topic_context_t0(self, topic_context: str | None, reset_feedback: bool = True) -> FeedbackUpdateDiff | None:
        if reset_feedback:
            self.feedback.reset()
        raw_topic = (topic_context or "").strip()
        cleaned = "" if is_generic_topic_label(raw_topic) else raw_topic
        self.session_topic = cleaned
        self.feedback.set_topic(self.session_topic)
        self.coalescer.session_topic = self.session_topic
        if cleaned:
            return await self.feedback.seed_topic_context(cleaned)
        return None

    async def start_live_mic(
        self,
        ab_mode: bool = False,
        speech_model: str | None = None,
        source: str = "live_mic",
        topic_context: str | None = None,
    ) -> None:
        await self.stop_active_streams()
        if speech_model in ("assemblyai-stt-3-7-realtime", "assemblyai-stt-3-7-realtime-agent", "universal-3-6-pro"):
            self.speech_model = speech_model
            self.telemetry.speech_model = speech_model

        self.gate.reset_session()
        t0_diff = await self._apply_topic_context_t0(topic_context, reset_feedback=True)
        init_prompt = self.feedback.build_contextual_prompt() or None
        init_keyterms = self.feedback.active_keyterms if self.dynamic_keyterms else None

        self.stt_primary = AssemblyAIStreamingClient(
            on_turn=self._handle_primary_turn,
            speech_model=self.speech_model,
            speaker_labels=True,
            initial_prompt=init_prompt,
            initial_keyterms=init_keyterms,
            settings=self.settings,
        )
        await self.stt_primary.connect()
        if init_prompt or init_keyterms:
            await self.stt_primary.send_update_configuration(
                AAIUpdateConfigurationPayload(
                    prompt=init_prompt,
                    keyterms_prompt=init_keyterms,
                )
            )

        if ab_mode:
            self.stt_static_ab = AssemblyAIStreamingClient(
                on_turn=self._handle_static_ab_turn,
                speech_model=self.speech_model,
                speaker_labels=True,
                settings=self.settings,
            )
            await self.stt_static_ab.connect()

        self.telemetry.start_stt_clock()
        run_mode = "ab_live" if ab_mode else ("capture_tab" if source == "capture_tab" else "live_mic")
        await self.emit(
            "session_started",
            {
                "mode": run_mode,
                "speech_model": self.speech_model,
                "dynamic_keyterms": self.dynamic_keyterms,
                "topic_context": self.session_topic,
            },
        )
        if t0_diff is not None:
            self.telemetry.record_keyterm_update(
                active_count=len(t0_diff.active_keyterms),
                sent_to_stt=t0_diff.sent_to_stt,
            )
            await self.emit("feedback_diff", t0_diff.model_dump())
        await self.emit_telemetry()

    async def start_clip_replay(
        self,
        clip_id: str,
        ab_mode: bool = False,
        speech_model: str | None = None,
        topic_context: str | None = None,
    ) -> None:
        await self.stop_active_streams()
        clip_path = _resolve_clip_path(clip_id)

        if not self.settings.assemblyai_api_key or not self.settings.parallel_api_key:
            await self.emit(
                "error",
                {
                    "message": "ASSEMBLYAI_API_KEY and PARALLEL_API_KEY are required for live clip streaming. Use Demo Replay Fixture for zero-key mode.",
                },
            )
            return

        if speech_model in ("assemblyai-stt-3-7-realtime", "assemblyai-stt-3-7-realtime-agent", "universal-3-6-pro"):
            self.speech_model = speech_model
            self.telemetry.speech_model = speech_model

        self.gate.reset_session()
        t0_diff = await self._apply_topic_context_t0(topic_context, reset_feedback=True)
        init_prompt = self.feedback.build_contextual_prompt() or None
        init_keyterms = self.feedback.active_keyterms if self.dynamic_keyterms else None

        self.stt_primary = AssemblyAIStreamingClient(
            on_turn=self._handle_primary_turn,
            speech_model=self.speech_model,
            speaker_labels=True,
            initial_prompt=init_prompt,
            initial_keyterms=init_keyterms,
            settings=self.settings,
        )
        await self.stt_primary.connect()
        if init_prompt or init_keyterms:
            await self.stt_primary.send_update_configuration(
                AAIUpdateConfigurationPayload(
                    prompt=init_prompt,
                    keyterms_prompt=init_keyterms,
                )
            )

        if ab_mode:
            self.stt_static_ab = AssemblyAIStreamingClient(
                on_turn=self._handle_static_ab_turn,
                speech_model=self.speech_model,
                speaker_labels=True,
                settings=self.settings,
            )
            await self.stt_static_ab.connect()

        self.telemetry.start_stt_clock()
        pcm_bytes = await asyncio.to_thread(decode_audio_to_pcm16_16khz, clip_path)
        duration_s = pcm_duration_seconds(pcm_bytes)

        await self.emit(
            "session_started",
            {
                "mode": "ab_replay" if ab_mode else "replay_clip",
                "clip_id": clip_id,
                "media_url": f"/api/clips/{clip_id}/media",
                "duration_seconds": round(duration_s, 2),
                "speech_model": self.speech_model,
                "dynamic_keyterms": self.dynamic_keyterms,
                "topic_context": self.session_topic,
            },
        )
        if t0_diff is not None:
            self.telemetry.record_keyterm_update(
                active_count=len(t0_diff.active_keyterms),
                sent_to_stt=t0_diff.sent_to_stt,
            )
            await self.emit("feedback_diff", t0_diff.model_dump())

        async def _pump_clip() -> None:
            try:
                step = 0
                async for chunk, elapsed_s, total_s in stream_pcm_chunks(
                    pcm_bytes,
                    chunk_ms=80,
                    speed=1.0,
                    trailing_silence_ms=1200,
                ):
                    if self.stt_primary:
                        await self.stt_primary.send_audio_chunk(chunk)
                    if self.stt_static_ab:
                        await self.stt_static_ab.send_audio_chunk(chunk)
                    step += 1
                    if step % 6 == 0:
                        await self.emit(
                            "replay_progress",
                            {
                                "elapsed_seconds": round(elapsed_s, 2),
                                "total_seconds": round(total_s, 2),
                            },
                        )
                        await self.emit_telemetry()

                if self.stt_primary:
                    await self.stt_primary.force_endpoint()
                if self.stt_static_ab:
                    await self.stt_static_ab.force_endpoint()
                await asyncio.sleep(0.8)
            finally:
                if self.stt_primary:
                    await self.stt_primary.close()
                    self.stt_primary = None
                if self.stt_static_ab:
                    # Extra session duration billed when running two streams in A/B mode
                    self.telemetry.add_simulated_audio_seconds(duration_s)
                    await self.stt_static_ab.close()
                    self.stt_static_ab = None
                self.telemetry.stop_stt_clock()
                await self.coalescer.flush_all()
                await self.emit_telemetry()
                await self.emit("session_ended", {"clip_id": clip_id})

        self._bg_task = asyncio.create_task(_pump_clip())

    async def start_demo_fixture(self, speed: float = 1.0, ab_mode: bool = False) -> None:
        await self.stop_active_streams()
        self.telemetry = SessionTelemetry(speech_model=self.speech_model)
        events = build_demo_fixture_events()

        await self.emit(
            "session_started",
            {
                "mode": "ab_fixture" if ab_mode else "demo_fixture",
                "speech_model": self.speech_model,
                "dynamic_keyterms": self.dynamic_keyterms,
            },
        )

        async def _play_fixture() -> None:
            sim_seconds = 0.0
            for item in events:
                delay = max(20.0, float(item["delay_ms"]) / max(0.25, speed))
                await asyncio.sleep(delay / 1000.0)
                sim_seconds += float(item["delay_ms"]) / 1000.0
                self.telemetry.add_simulated_audio_seconds(float(item["delay_ms"]) / 1000.0 * 3.5)

                etype = item["event_type"]
                payload = dict(item["payload"])
                now_ms = int(time.time() * 1000)

                if etype == "transcript_turn":
                    payload["timestamp_ms"] = now_ms
                    if not self.dynamic_keyterms:
                        payload["boosted_terms_matched"] = []
                    if ab_mode:
                        payload["stream_variant"] = "closed_loop"
                    self.telemetry.record_stt_latency(float(payload.get("stt_latency_ms", 145.0)))
                    await self.emit("transcript_turn", payload)

                    if ab_mode and payload.get("end_of_turn"):
                        # Emit realistic static STT baseline comparison showing unboosted homophones/misrecognitions
                        static_text = (
                            str(payload["transcript"])
                            .replace("CoWoS-L", "co-was L")
                            .replace("Tirzepatide", "terse peptide")
                            .replace("Zepbound", "zep bound")
                            .replace("LLY", "L L Y")
                        )
                        static_payload = dict(payload)
                        static_payload["transcript"] = static_text
                        static_payload["boosted_terms_matched"] = []
                        static_payload["stream_variant"] = "static_baseline"
                        await self.emit("transcript_turn", static_payload)

                elif etype == "claim_detected":
                    self.telemetry.record_gate_latency(1.6)
                    self.telemetry.record_claim_dispatched()
                    if payload.get("is_revision"):
                        self.telemetry.record_claim_suppressed()
                    await self.emit("claim_checking", payload)
                    await self.emit("claim_detected", payload)

                elif etype == "verdict":
                    payload["timestamp_ms"] = now_ms
                    lat = ClaimLatencyBreakdown.model_validate(payload["latency"])
                    self.telemetry.record_claim_verdict_latency(lat)
                    self.telemetry.record_decisions_call(1)
                    if payload.get("escalated_to_extract"):
                        self.telemetry.record_extract_call(1)
                    await self.emit("verdict", payload)

                elif etype == "feedback_diff":
                    payload["timestamp_ms"] = now_ms
                    payload["sent_to_stt"] = self.dynamic_keyterms
                    self.telemetry.record_keyterm_update(
                        active_count=len(payload.get("active_keyterms", [])),
                        sent_to_stt=self.dynamic_keyterms,
                    )
                    await self.emit("feedback_diff", payload)

                await self.emit_telemetry()

            await self.emit("session_ended", {"mode": "demo_fixture", "duration_seconds": round(sim_seconds, 2)})

        self._bg_task = asyncio.create_task(_play_fixture())

    async def set_dynamic_keyterms(self, enabled: bool) -> None:
        self.dynamic_keyterms = enabled
        self.feedback.set_dynamic_enabled(enabled)
        if not enabled and self.stt_primary is not None:
            # Reset biasing mid-session per AssemblyAI v3 docs (`"keyterms_prompt": []`)
            await self.stt_primary.send_update_configuration(
                AAIUpdateConfigurationPayload(keyterms_prompt=[])
            )
        elif enabled and self.stt_primary is not None and self.feedback.active_keyterms:
            await self.stt_primary.send_update_configuration(
                AAIUpdateConfigurationPayload(
                    prompt=self.feedback.build_contextual_prompt() or None,
                    keyterms_prompt=self.feedback.active_keyterms,
                )
            )
        await self.emit_telemetry()

    async def handle_binary_mic_chunk(self, pcm_bytes: bytes) -> None:
        if self.stt_primary is not None:
            await self.stt_primary.send_audio_chunk(pcm_bytes)
        if self.stt_static_ab is not None:
            await self.stt_static_ab.send_audio_chunk(pcm_bytes)

    async def shutdown(self) -> None:
        await self.stop_active_streams()
        await self.parallel.aclose()


@app.websocket("/ws/session")
async def session_websocket(websocket: WebSocket) -> None:
    await websocket.accept()
    settings = get_settings()
    controller = LiveSessionController(websocket=websocket, settings=settings)
    await controller.emit_telemetry()

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                await controller.handle_binary_mic_chunk(message["bytes"])
                continue

            raw_text = message.get("text")
            if not raw_text:
                continue

            try:
                cmd = json.loads(raw_text)
            except json.JSONDecodeError:
                continue

            action = cmd.get("action")
            if action == "start_fixture":
                await controller.start_demo_fixture(
                    speed=float(cmd.get("speed", 1.0)),
                    ab_mode=bool(cmd.get("ab_mode", False)),
                )
            elif action == "start_replay":
                clip_id = str(cmd.get("clip_id", ""))
                if "dynamic_keyterms" in cmd:
                    await controller.set_dynamic_keyterms(bool(cmd["dynamic_keyterms"]))
                await controller.start_clip_replay(
                    clip_id=clip_id,
                    ab_mode=bool(cmd.get("ab_mode", False)),
                    speech_model=cmd.get("speech_model"),
                    topic_context=cmd.get("topic_context"),
                )
            elif action in ("start_mic", "start_tab_audio"):
                if "dynamic_keyterms" in cmd:
                    await controller.set_dynamic_keyterms(bool(cmd["dynamic_keyterms"]))
                await controller.start_live_mic(
                    ab_mode=bool(cmd.get("ab_mode", False)),
                    speech_model=cmd.get("speech_model"),
                    source=str(cmd.get("source") or ("capture_tab" if action == "start_tab_audio" else "live_mic")),
                    topic_context=cmd.get("topic_context"),
                )
            elif action == "toggle_dynamic_keyterms":
                await controller.set_dynamic_keyterms(bool(cmd.get("enabled", True)))
            elif action == "set_topic":
                topic = str(cmd.get("topic") or cmd.get("topic_context") or "").strip()
                diff = await controller._apply_topic_context_t0(topic, reset_feedback=False)
                if diff is not None:
                    await controller.emit("feedback_diff", diff.model_dump())
                    await controller.emit_telemetry()
            elif action == "stop":
                await controller.stop_active_streams()
                await controller.emit_telemetry()
                await controller.emit("session_ended", {"reason": "client_stopped"})
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.error("Session WebSocket error: %s", exc)
    finally:
        await controller.shutdown()
