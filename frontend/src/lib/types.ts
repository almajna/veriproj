export type VerdictStatus = "VERIFIED" | "DISPUTED" | "NEEDS_CONTEXT" | "UNVERIFIABLE";

export type ClaimType = "numeric" | "product_spec" | "corporate_event" | "date_milestone";

export interface HUDCitation {
  url: string;
  domain: string;
  favicon_url: string;
  title: string;
  excerpt: string;
  is_primary_source: boolean;
}

export interface ClaimLatencyBreakdown {
  stt_ms: number;
  gate_ms: number;
  coalesce_ms: number;
  verify_ms: number;
  extract_ms: number;
  total_ms: number;
}

export interface ClaimVerdict {
  claim_id: string;
  parent_claim_id?: string | null;
  is_revision: boolean;
  claim_text: string;
  entity_group: string;
  claim_type: ClaimType;
  verification_question: string;
  verdict: VerdictStatus;
  raw_choice: string;
  probability: number;
  probabilities: Record<string, number>;
  numeric_precision_prob?: number | null;
  was_refusal: boolean;
  escalated_to_extract: boolean;
  extracted_quote?: string | null;
  summary: string;
  citations: HUDCitation[];
  corroborating_domains?: string[];
  independent_source_count?: number;
  discovered_entities: string[];
  speaker_label: string;
  turn_order: number;
  latency: ClaimLatencyBreakdown;
  decision_id: string;
  timestamp_ms: number;
}

export interface TranscriptTurn {
  turn_order: number;
  speaker_label: string;
  transcript: string;
  end_of_turn: boolean;
  stt_latency_ms: number;
  boosted_terms_matched: string[];
  stream_variant: "primary" | "static_baseline" | "closed_loop";
  timestamp_ms: number;
}

export interface ClaimDetectedEvent {
  claim_id: string;
  parent_claim_id?: string | null;
  is_revision: boolean;
  claim_text: string;
  entity_group: string;
  claim_type: ClaimType;
  turn_order: number;
  speaker_label: string;
  is_partial?: boolean;
  timestamp_ms?: number;
}

export interface TruthChartPoint {
  id: string;
  claimId: string | null;
  timestampMs: number;
  elapsedSec: number;
  prob: number;
  prevProb: number;
  delta: number;
  status: "baseline" | "checking" | "VERIFIED" | "DISPUTED" | "UNVERIFIABLE";
  claimText: string;
  entityGroup: string;
  sourceDomain?: string;
  sourceTitle?: string;
  sourceUrl?: string;
}

export interface FeedbackUpdateDiff {
  added_terms: string[];
  evicted_terms: string[];
  active_keyterms: string[];
  updated_prompt: string;
  trigger_reason: string;
  sent_to_stt: boolean;
  timestamp_ms: number;
}

export interface StageStats {
  p50_ms: number;
  p95_ms: number;
  last_ms: number;
  count: number;
}

export interface WaterfallTelemetry {
  stt: StageStats;
  gate: StageStats;
  verify: StageStats;
  total: StageStats;
}

export interface SessionCostTelemetry {
  total_usd: number;
  assemblyai_usd: number;
  parallel_usd: number;
  llm_usd: number;
  session_seconds: number;
  speech_model: string;
  decisions_requests: number;
  extract_urls: number;
  search_requests: number;
  projected_hourly_usd: number;
}

export interface TelemetrySnapshot {
  waterfall: WaterfallTelemetry;
  cost: SessionCostTelemetry;
  claims_detected: number;
  claims_suppressed_dedup: number;
  duplicate_dispatch_rate: number;
  keyterm_updates_sent: number;
  active_keyterm_count: number;
}

export interface EvalClipMeta {
  clip_id: string;
  filename: string;
  title: string;
  domain: string;
  duration_seconds: number;
  description: string;
  media_url: string;
}

export interface SessionEventEnvelope {
  event_type:
    | "session_started"
    | "transcript_turn"
    | "claim_checking"
    | "claim_detected"
    | "verdict"
    | "feedback_diff"
    | "telemetry"
    | "replay_progress"
    | "ab_comparison"
    | "error"
    | "session_ended";
  payload: Record<string, unknown>;
  timestamp_ms: number;
}
