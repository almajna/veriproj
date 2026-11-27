"""Strict Pydantic v2 schemas for AssemblyAI v3, Claim Gate, Parallel v1 APIs, Feedback Loop, and HUD telemetry."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# ============================================================================
# 1. AssemblyAI Streaming v3 Schemas (wss://streaming.assemblyai.com/v3/ws)
# ============================================================================

class AAIWord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str
    start: int
    end: int
    confidence: float
    word_is_final: bool = False
    speaker: str | None = None
    speaker_confidence: float | None = None


class AAISessionConfigEcho(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    mode: str | None = None
    api_version: str | None = None
    speaker_labels: bool | None = None
    redact_pii: bool | None = None
    filter_profanity: bool | None = None
    domain: str | None = None
    voice_focus: str | None = None


class AAIBeginEvent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["Begin"] = "Begin"
    id: str
    expires_at: int
    configuration: AAISessionConfigEcho | None = None


class AAITurnEvent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["Turn"] = "Turn"
    turn_order: int
    turn_is_formatted: bool = False
    end_of_turn: bool = False
    transcript: str
    utterance: str = ""
    end_of_turn_confidence: float = 0.0
    speaker_label: str | None = None
    speaker_confidence: float | None = None
    language_code: str | None = None
    language_confidence: float | None = None
    words: list[AAIWord] = Field(default_factory=list)


class AAITerminationEvent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["Termination"] = "Termination"
    audio_duration_seconds: int = 0
    session_duration_seconds: int = 0


class AAIUpdateConfigurationPayload(BaseModel):
    """Exact AssemblyAI v3 mid-stream UpdateConfiguration client frame."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["UpdateConfiguration"] = "UpdateConfiguration"
    prompt: str | None = Field(default=None, max_length=1750)
    keyterms_prompt: list[str] | None = Field(default=None, max_length=100)
    min_turn_silence: int | None = None
    max_turn_silence: int | None = None


# ============================================================================
# 2. Speculative Claim Gate Schemas
# ============================================================================

ClaimType = Literal["numeric", "product_spec", "corporate_event", "date_milestone"]


class ExtractedClaim(BaseModel):
    model_config = ConfigDict(extra="ignore")

    claim_text: str
    entity_group: str
    claim_type: ClaimType = "corporate_event"
    verification_question: str
    extracted_entities: list[str] = Field(default_factory=list)
    attributed_source: str | None = None


class ClaimGateOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    claims: list[ExtractedClaim] = Field(default_factory=list)


class DispatchedClaim(ExtractedClaim):
    claim_id: str
    parent_claim_id: str | None = None
    is_revision: bool = False
    fingerprint_tokens: list[str] = Field(default_factory=list)
    normalized_numbers: list[str] = Field(default_factory=list)
    turn_order: int = 0
    end_of_turn: bool = False
    speaker_label: str = "A"
    t_audio_ms: float = 0.0
    t_stt_ms: float = 0.0
    t_gate_ms: float = 0.0


# ============================================================================
# 3. Parallel v1 Decisions, Extract, and Search API Schemas (Live GA Specs)
# ============================================================================

class ParallelChoiceQuestion(BaseModel):
    """GroundedChoiceQuestion for POST /v1/decisions (uses 'criteria', never 'options')."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["choice"] = "choice"
    instructions: str
    criteria: dict[str, str]


class ParallelNoulQuestion(BaseModel):
    """GroundedNoulQuestion (predicate probability) for POST /v1/decisions."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["noul"] = "noul"
    instructions: str
    criteria: dict[str, str] | None = None


class ParallelAdvancedDecisionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    location: str | None = None
    after_date: str | None = None
    include_excerpts: bool = True


class ParallelDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["fast"] = "fast"
    state: dict[str, Any]
    questions: dict[str, ParallelChoiceQuestion | ParallelNoulQuestion]
    advanced_settings: ParallelAdvancedDecisionSettings | None = None


class ParallelCitation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    url: str
    title: str | None = None
    excerpts: list[str] = Field(default_factory=list)


class ParallelDecisionUsage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    input_tokens: int = 0
    output_tokens: int = 0


class ParallelDecisionResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: str = "fast"
    answers: dict[str, dict[str, Any]] = Field(default_factory=dict)
    usage: ParallelDecisionUsage = Field(default_factory=ParallelDecisionUsage)
    citations: list[ParallelCitation] = Field(default_factory=list)
    decision_id: str = ""


class ParallelExcerptSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_chars_per_result: int | None = None


class ParallelAdvancedExtractSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    excerpt_settings: ParallelExcerptSettings | None = None
    full_content: bool = False


class ParallelExtractRequest(BaseModel):
    """GA V1ExtractRequest — excerpt_settings/full_content nested under advanced_settings."""

    model_config = ConfigDict(extra="forbid")

    urls: list[str]
    objective: str | None = None
    search_queries: list[str] | None = None
    max_chars_total: int | None = 8000
    advanced_settings: ParallelAdvancedExtractSettings | None = None


class ParallelExtractResultItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    url: str
    title: str | None = None
    publish_date: str | None = None
    excerpts: list[str] = Field(default_factory=list)
    full_content: str | None = None


class ParallelExtractResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    extract_id: str = ""
    results: list[ParallelExtractResultItem] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)
    session_id: str = ""


class ParallelAdvancedSearchSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_results: int | None = 5
    location: str | None = None


class ParallelSearchRequest(BaseModel):
    """GA V1SearchRequest — search_queries required; max_results inside advanced_settings."""

    model_config = ConfigDict(extra="forbid")

    objective: str | None = None
    search_queries: list[str]
    mode: Literal["turbo", "fast", "basic", "advanced"] = "fast"
    max_chars_total: int | None = 12000
    advanced_settings: ParallelAdvancedSearchSettings | None = None


class ParallelSearchResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    search_id: str = ""
    session_id: str = ""
    results: list[ParallelExtractResultItem] = Field(default_factory=list)


# ============================================================================
# 4. Verdict, Feedback Loop Diff, and Telemetry HUD Schemas
# ============================================================================

VerdictStatus = Literal["VERIFIED", "DISPUTED", "NEEDS_CONTEXT", "UNVERIFIABLE"]


class HUDCitation(BaseModel):
    url: str
    domain: str
    favicon_url: str
    title: str
    excerpt: str = ""
    is_primary_source: bool = False


class ClaimLatencyBreakdown(BaseModel):
    stt_ms: float = 0.0
    gate_ms: float = 0.0
    coalesce_ms: float = 0.0
    verify_ms: float = 0.0
    extract_ms: float = 0.0
    total_ms: float = 0.0


class ClaimVerdict(BaseModel):
    claim_id: str
    parent_claim_id: str | None = None
    is_revision: bool = False
    claim_text: str
    entity_group: str
    claim_type: ClaimType
    verification_question: str
    verdict: VerdictStatus
    raw_choice: str = "UNVERIFIABLE"
    probability: float = 0.0
    probabilities: dict[str, float] = Field(default_factory=dict)
    numeric_precision_prob: float | None = None
    was_refusal: bool = False
    escalated_to_extract: bool = False
    extracted_quote: str | None = None
    summary: str = ""
    citations: list[HUDCitation] = Field(default_factory=list)
    corroborating_domains: list[str] = Field(default_factory=list)
    independent_source_count: int = 0
    discovered_entities: list[str] = Field(default_factory=list)
    speaker_label: str = "A"
    turn_order: int = 0
    latency: ClaimLatencyBreakdown = Field(default_factory=ClaimLatencyBreakdown)
    decision_id: str = ""
    timestamp_ms: int = 0


class FeedbackUpdateDiff(BaseModel):
    added_terms: list[str] = Field(default_factory=list)
    evicted_terms: list[str] = Field(default_factory=list)
    active_keyterms: list[str] = Field(default_factory=list)
    updated_prompt: str = ""
    trigger_reason: str = "threshold"
    sent_to_stt: bool = True
    timestamp_ms: int = 0


class StageStats(BaseModel):
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    last_ms: float = 0.0
    count: int = 0


class WaterfallTelemetry(BaseModel):
    stt: StageStats = Field(default_factory=StageStats)
    gate: StageStats = Field(default_factory=StageStats)
    verify: StageStats = Field(default_factory=StageStats)
    total: StageStats = Field(default_factory=StageStats)


class SessionCostTelemetry(BaseModel):
    total_usd: float = 0.0
    assemblyai_usd: float = 0.0
    parallel_usd: float = 0.0
    llm_usd: float = 0.0
    session_seconds: float = 0.0
    speech_model: str = "assemblyai-stt-3-7-realtime-agent"
    decisions_requests: int = 0
    extract_urls: int = 0
    search_requests: int = 0
    projected_hourly_usd: float = 0.45


class TelemetrySnapshot(BaseModel):
    waterfall: WaterfallTelemetry = Field(default_factory=WaterfallTelemetry)
    cost: SessionCostTelemetry = Field(default_factory=SessionCostTelemetry)
    claims_detected: int = 0
    claims_suppressed_dedup: int = 0
    duplicate_dispatch_rate: float = 0.0
    keyterm_updates_sent: int = 0
    active_keyterm_count: int = 0


class TranscriptTurnHUD(BaseModel):
    turn_order: int
    speaker_label: str = "A"
    transcript: str
    end_of_turn: bool = False
    stt_latency_ms: float = 0.0
    boosted_terms_matched: list[str] = Field(default_factory=list)
    stream_variant: Literal["primary", "static_baseline", "closed_loop"] = "primary"
    timestamp_ms: int = 0


class SessionEvent(BaseModel):
    event_type: Literal[
        "session_started",
        "transcript_turn",
        "claim_checking",
        "claim_detected",
        "verdict",
        "feedback_diff",
        "telemetry",
        "replay_progress",
        "ab_comparison",
        "error",
        "session_ended",
    ]
    payload: dict[str, Any]
    timestamp_ms: int
