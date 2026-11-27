"""Configuration, confirmed live pricing tables, and verdict thresholds for VERITAS-LOOP."""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / ".env"


def _default_claim_gate_backend() -> Literal["local_mlx", "openai_compatible", "heuristic"]:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "local_mlx"
    return "heuristic"


class Settings(BaseSettings):
    """Server-side configuration loaded from .env or environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE) if ENV_FILE.exists() else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server-side secrets (NEVER sent to browser)
    assemblyai_api_key: str = Field(default="", alias="ASSEMBLYAI_API_KEY")
    parallel_api_key: str = Field(default="", alias="PARALLEL_API_KEY")

    # Claim gate configuration
    claim_gate_backend: Literal["local_mlx", "openai_compatible", "heuristic"] = Field(
        default_factory=_default_claim_gate_backend,
        alias="CLAIM_GATE_BACKEND",
    )
    mlx_model_id: str = Field(
        default="mlx-community/Qwen2.5-3B-Instruct-4bit",
        alias="MLX_MODEL_ID",
    )

    # Optional OpenAI-compatible cloud endpoint (claim gate or Experiment B RAG synthesis)
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_base_url: str = Field(default="https://api.openai.com/v1", alias="LLM_BASE_URL")
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")

    # AssemblyAI Streaming v3 configuration
    assemblyai_ws_url: str = Field(
        default="wss://streaming.assemblyai.com/v3/ws",
        alias="ASSEMBLYAI_WS_URL",
    )
    assemblyai_speech_model: Literal[
        "assemblyai-stt-3-7-realtime",
        "assemblyai-stt-3-7-realtime-agent",
        "universal-3-6-pro",
    ] = Field(
        default="assemblyai-stt-3-7-realtime-agent",
        alias="ASSEMBLYAI_SPEECH_MODEL",
    )
    sample_rate: int = 16000

    # Parallel API endpoints (verified GA v1 paths)
    parallel_base_url: str = Field(
        default="https://api.parallel.ai",
        alias="PARALLEL_BASE_URL",
    )


# Confirmed live pricing from Phase 1 documentation verification (2026-11-25)
ASSEMBLYAI_HOURLY_RATES_USD: dict[str, float] = {
    "assemblyai-stt-3-7-realtime": 0.30,        # $0.30/hr session duration
    "assemblyai-stt-3-7-realtime-agent": 0.45,  # $0.45/hr session duration
    "universal-3-6-pro": 0.45,                  # $0.45/hr session duration
}

PARALLEL_DECISIONS_COST_PER_REQUEST_USD: float = 0.001   # $1 / 1,000 fast requests (up to 100 questions)
PARALLEL_EXTRACT_COST_PER_URL_USD: float = 0.001         # $1 / 1,000 URLs
PARALLEL_SEARCH_FAST_COST_PER_REQ_USD: float = 0.001     # $1 / 1,000 turbo/fast requests
PARALLEL_SEARCH_ADVANCED_COST_PER_REQ_USD: float = 0.005 # $5 / 1,000 basic/advanced requests

# Single source of truth for calibrated verdict probability mapping
VERDICT_HIGH_PROB_THRESHOLD: float = 0.62
VERDICT_DISPUTED_PROB_THRESHOLD: float = 0.72
VERDICT_LOW_PROB_THRESHOLD: float = 0.50

# Entity feedback controller hard guardrails (AssemblyAI v3 Prompting & Keyterms spec)
MAX_KEYTERMS: int = 100
MAX_KEYTERM_CHARS: int = 50
MAX_PROMPT_CHARS: int = 1750
FEEDBACK_THROTTLE_MS: int = 5000
FEEDBACK_BURST_ENTITY_COUNT: int = 3

# Parallel verification coalescing window (SPEC.md §3 & §4.1.3)
COALESCE_WINDOW_MS: int = 400

# Claim deduplication Jaccard similarity threshold (SPEC.md §4.1.2)
DEDUP_JACCARD_THRESHOLD: float = 0.70


def get_settings() -> Settings:
    return Settings()
