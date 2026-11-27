"""Async WebSocket client for AssemblyAI Streaming v3 + mid-stream UpdateConfiguration."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Awaitable, Callable
from urllib.parse import urlencode

import websockets
from websockets.asyncio.client import ClientConnection

from app.config import Settings, get_settings
from app.models import (
    AAIBeginEvent,
    AAITerminationEvent,
    AAITurnEvent,
    AAIUpdateConfigurationPayload,
)

logger = logging.getLogger(__name__)


class AssemblyAIStreamingClient:
    """
    Manages a live AssemblyAI v3 WebSocket session (`wss://streaming.assemblyai.com/v3/ws`).
    - Raw API key in `Authorization` header (never `Bearer`).
    - Supports `assemblyai-stt-3-7-realtime`, `assemblyai-stt-3-7-realtime-agent`, `universal-3-6-pro`.
    - Measures chunk-to-turn STT latency and sends `UpdateConfiguration` + graceful `Terminate`.
    """

    def __init__(
        self,
        on_turn: Callable[[AAITurnEvent, float], Awaitable[None]],
        on_begin: Callable[[AAIBeginEvent], Awaitable[None]] | None = None,
        on_termination: Callable[[AAITerminationEvent], Awaitable[None]] | None = None,
        speech_model: str | None = None,
        speaker_labels: bool = True,
        initial_prompt: str | None = None,
        initial_keyterms: list[str] | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.speech_model = speech_model or self.settings.assemblyai_speech_model or "assemblyai-stt-3-7-realtime-agent"
        self.speaker_labels = speaker_labels
        self.initial_prompt = initial_prompt
        self.initial_keyterms = initial_keyterms

        self.on_turn = on_turn
        self.on_begin = on_begin
        self.on_termination = on_termination

        self._ws: ClientConnection | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._terminated_event = asyncio.Event()
        self._begin_event = asyncio.Event()

        self.session_id: str | None = None
        self.applied_model: str | None = None
        self._total_audio_bytes_sent: int = 0
        self._last_chunk_sent_perf: float = 0.0
        self._chunk_end_send_times: list[tuple[int, float]] = []
        self.update_config_count: int = 0
        self.last_error_text: str | None = None

    def build_ws_url(self) -> str:
        params: dict[str, str] = {
            "sample_rate": str(self.settings.sample_rate),
            "encoding": "pcm_s16le",
            "speech_model": self.speech_model,
            "include_partial_turns": "true",
            "max_turn_silence": "700",
        }
        if self.speaker_labels:
            params["speaker_labels"] = "true"
        if self.initial_prompt:
            params["prompt"] = self.initial_prompt[:1750]
        if self.initial_keyterms:
            params["keyterms_prompt"] = json.dumps(self.initial_keyterms[:100])

        return f"{self.settings.assemblyai_ws_url}?{urlencode(params)}"

    async def connect(self) -> AAIBeginEvent | None:
        if not self.settings.assemblyai_api_key:
            raise RuntimeError("ASSEMBLYAI_API_KEY is not set.")

        url = self.build_ws_url()
        headers = {"Authorization": self.settings.assemblyai_api_key}
        self._terminated_event.clear()
        self._begin_event.clear()

        self._ws = await websockets.connect(
            url,
            additional_headers=headers,
            max_size=4 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=20,
        )
        self._recv_task = asyncio.create_task(self._receive_loop())
        try:
            await asyncio.wait_for(self._begin_event.wait(), timeout=8.0)
        except asyncio.TimeoutError:
            logger.warning("Timed out waiting for AssemblyAI Begin event; continuing stream.")
        return None

    async def send_audio_chunk(self, pcm_bytes: bytes) -> None:
        """Send 20-1000ms of 16kHz mono s16le PCM audio."""
        if self._ws is None or not pcm_bytes:
            return
        now = time.perf_counter()
        self._last_chunk_sent_perf = now
        self._total_audio_bytes_sent += len(pcm_bytes)
        # 16kHz s16le mono = 32 bytes per millisecond of audio
        stream_ms = int(self._total_audio_bytes_sent / 32)
        self._chunk_end_send_times.append((stream_ms, now))
        if len(self._chunk_end_send_times) > 600:
            self._chunk_end_send_times = self._chunk_end_send_times[-300:]

        await self._ws.send(pcm_bytes)

    async def send_update_configuration(self, payload: AAIUpdateConfigurationPayload) -> None:
        """Send mid-stream UpdateConfiguration JSON text frame."""
        if self._ws is None:
            return
        raw_json = payload.model_dump_json(exclude_none=True)
        await self._ws.send(raw_json)
        self.update_config_count += 1

    async def force_endpoint(self) -> None:
        if self._ws is not None:
            await self._ws.send('{"type": "ForceEndpoint"}')

    def _estimate_turn_latency_ms(self, turn: AAITurnEvent, recv_perf: float) -> float:
        """
        Measure audio-chunk-timestamp -> AssemblyAI Turn event received latency (SPEC.md §2).
        Uses the monotonic send time of the most recent audio chunk transmitted before the
        Turn event arrived on the WebSocket.
        """
        if self._last_chunk_sent_perf > 0:
            return max(12.0, (recv_perf - self._last_chunk_sent_perf) * 1000.0)
        return 0.0

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                recv_perf = time.perf_counter()
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)
                msg_type = msg.get("type")

                if msg_type == "Begin":
                    ev = AAIBeginEvent.model_validate(msg)
                    self.session_id = ev.id
                    if ev.configuration and ev.configuration.model:
                        self.applied_model = ev.configuration.model
                        if ev.configuration.model != self.speech_model:
                            logger.warning(
                                "Requested speech_model=%s but server applied model=%s",
                                self.speech_model,
                                ev.configuration.model,
                            )
                    self._begin_event.set()
                    if self.on_begin:
                        await self.on_begin(ev)

                elif msg_type == "Turn":
                    turn_ev = AAITurnEvent.model_validate(msg)
                    stt_latency_ms = self._estimate_turn_latency_ms(turn_ev, recv_perf)
                    await self.on_turn(turn_ev, stt_latency_ms)

                elif msg_type == "Termination":
                    term_ev = AAITerminationEvent.model_validate(msg)
                    self._terminated_event.set()
                    if self.on_termination:
                        await self.on_termination(term_ev)
                    return

                elif msg_type in ("SpeechStarted", "Heartbeat", "LLMGatewayResponse"):
                    continue

                elif msg_type == "Error" or "error" in msg:
                    self.last_error_text = str(msg.get("error") or msg)
                    logger.error("AssemblyAI WebSocket error message: %s", msg)
        except websockets.ConnectionClosed as exc:
            logger.info("AssemblyAI WebSocket closed (code=%s, reason=%s)", exc.code, exc.reason)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("AssemblyAI receive loop error: %s", exc)
        finally:
            self._begin_event.set()
            self._terminated_event.set()

    async def close(self) -> None:
        """Always send {"type": "Terminate"} before closing to stop billing immediately."""
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                await ws.send('{"type": "Terminate"}')
                await asyncio.wait_for(self._terminated_event.wait(), timeout=3.0)
            except Exception:
                pass
            try:
                await ws.close()
            except Exception:
                pass

        if self._recv_task and not self._recv_task.done():
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
