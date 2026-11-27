"""Per-claim latency waterfall (p50/p95) and confirmed live API cost meter."""

from __future__ import annotations

import math
import time
from collections import deque

from app.config import (
    ASSEMBLYAI_HOURLY_RATES_USD,
    PARALLEL_DECISIONS_COST_PER_REQUEST_USD,
    PARALLEL_EXTRACT_COST_PER_URL_USD,
    PARALLEL_SEARCH_ADVANCED_COST_PER_REQ_USD,
    PARALLEL_SEARCH_FAST_COST_PER_REQ_USD,
)
from app.models import (
    ClaimLatencyBreakdown,
    SessionCostTelemetry,
    StageStats,
    TelemetrySnapshot,
    WaterfallTelemetry,
)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 1)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 1)
    d0 = sorted_vals[f] * (c - k)
    d1 = sorted_vals[c] * (k - f)
    return round(d0 + d1, 1)


def _compute_stats(samples: deque[float]) -> StageStats:
    if not samples:
        return StageStats()
    vals = sorted(samples)
    return StageStats(
        p50_ms=_percentile(vals, 50.0),
        p95_ms=_percentile(vals, 95.0),
        last_ms=round(samples[-1], 1),
        count=len(vals),
    )


class SessionTelemetry:
    """Tracks rolling latency percentiles, API costs, deduplication, and keyterm loop metrics."""

    def __init__(self, speech_model: str = "assemblyai-stt-3-7-realtime", window_size: int = 200) -> None:
        self.speech_model = speech_model
        self.stt_samples: deque[float] = deque(maxlen=window_size)
        self.gate_samples: deque[float] = deque(maxlen=window_size)
        self.verify_samples: deque[float] = deque(maxlen=window_size)
        self.total_samples: deque[float] = deque(maxlen=window_size)

        self.session_start_monotonic: float | None = None
        self.accumulated_session_seconds: float = 0.0
        self.decisions_requests: int = 0
        self.extract_urls: int = 0
        self.search_fast_requests: int = 0
        self.search_advanced_requests: int = 0
        self.llm_usd: float = 0.0

        self.claims_dispatched: int = 0
        self.claims_suppressed_dedup: int = 0
        self.duplicate_dispatches: int = 0
        self.keyterm_updates_sent: int = 0
        self.active_keyterm_count: int = 0

    def start_stt_clock(self) -> None:
        if self.session_start_monotonic is None:
            self.session_start_monotonic = time.monotonic()

    def stop_stt_clock(self, reported_session_seconds: float | None = None) -> None:
        if reported_session_seconds is not None and reported_session_seconds > 0:
            self.accumulated_session_seconds = max(
                self.accumulated_session_seconds, float(reported_session_seconds)
            )
            self.session_start_monotonic = None
            return
        if self.session_start_monotonic is not None:
            elapsed = max(0.0, time.monotonic() - self.session_start_monotonic)
            self.accumulated_session_seconds += elapsed
            self.session_start_monotonic = None

    def add_simulated_audio_seconds(self, seconds: float) -> None:
        """Used for deterministic replay fixtures or offline benchmarks."""
        self.accumulated_session_seconds += max(0.0, seconds)

    def current_session_seconds(self) -> float:
        base = self.accumulated_session_seconds
        if self.session_start_monotonic is not None:
            base += max(0.0, time.monotonic() - self.session_start_monotonic)
        return base

    def record_stt_latency(self, latency_ms: float) -> None:
        if latency_ms >= 0:
            self.stt_samples.append(float(latency_ms))

    def record_gate_latency(self, latency_ms: float) -> None:
        if latency_ms >= 0:
            self.gate_samples.append(float(latency_ms))

    def record_claim_verdict_latency(self, breakdown: ClaimLatencyBreakdown) -> None:
        # SPEC.md §2: Verification latency = Claim dispatch -> Parallel Decisions response parsed
        if breakdown.verify_ms > 0:
            self.verify_samples.append(breakdown.verify_ms)
        if breakdown.total_ms > 0:
            self.total_samples.append(breakdown.total_ms)

    def record_decisions_call(self, num_requests: int = 1) -> None:
        self.decisions_requests += num_requests

    def record_extract_call(self, num_urls: int = 1) -> None:
        self.extract_urls += num_urls

    def record_search_call(self, mode: str = "fast") -> None:
        if mode in ("turbo", "fast"):
            self.search_fast_requests += 1
        else:
            self.search_advanced_requests += 1

    def record_llm_cost(self, cost_usd: float) -> None:
        self.llm_usd += max(0.0, cost_usd)

    def record_claim_dispatched(self) -> None:
        self.claims_dispatched += 1

    def record_claim_suppressed(self) -> None:
        self.claims_suppressed_dedup += 1

    def record_keyterm_update(self, active_count: int, sent_to_stt: bool = True) -> None:
        self.active_keyterm_count = active_count
        if sent_to_stt:
            self.keyterm_updates_sent += 1

    def compute_cost(self) -> SessionCostTelemetry:
        secs = self.current_session_seconds()
        hourly_rate = ASSEMBLYAI_HOURLY_RATES_USD.get(self.speech_model, 0.30)
        aai_usd = (secs / 3600.0) * hourly_rate

        parallel_usd = (
            self.decisions_requests * PARALLEL_DECISIONS_COST_PER_REQUEST_USD
            + self.extract_urls * PARALLEL_EXTRACT_COST_PER_URL_USD
            + self.search_fast_requests * PARALLEL_SEARCH_FAST_COST_PER_REQ_USD
            + self.search_advanced_requests * PARALLEL_SEARCH_ADVANCED_COST_PER_REQ_USD
        )
        total_usd = aai_usd + parallel_usd + self.llm_usd

        if secs >= 5.0:
            projected_hourly = (total_usd / secs) * 3600.0
        else:
            projected_hourly = hourly_rate + (parallel_usd * 60.0)

        return SessionCostTelemetry(
            total_usd=round(total_usd, 6),
            assemblyai_usd=round(aai_usd, 6),
            parallel_usd=round(parallel_usd, 6),
            llm_usd=round(self.llm_usd, 6),
            session_seconds=round(secs, 2),
            speech_model=self.speech_model,
            decisions_requests=self.decisions_requests,
            extract_urls=self.extract_urls,
            search_requests=self.search_fast_requests + self.search_advanced_requests,
            projected_hourly_usd=round(projected_hourly, 4),
        )

    def snapshot(self) -> TelemetrySnapshot:
        dup_rate = (
            self.duplicate_dispatches / self.claims_dispatched
            if self.claims_dispatched > 0
            else 0.0
        )
        return TelemetrySnapshot(
            waterfall=WaterfallTelemetry(
                stt=_compute_stats(self.stt_samples),
                gate=_compute_stats(self.gate_samples),
                verify=_compute_stats(self.verify_samples),
                total=_compute_stats(self.total_samples),
            ),
            cost=self.compute_cost(),
            claims_detected=self.claims_dispatched,
            claims_suppressed_dedup=self.claims_suppressed_dedup,
            duplicate_dispatch_rate=round(dup_rate, 4),
            keyterm_updates_sent=self.keyterm_updates_sent,
            active_keyterm_count=self.active_keyterm_count,
        )
