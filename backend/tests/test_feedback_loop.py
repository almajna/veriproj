"""Unit tests for EntityFeedbackController: <=100 terms, <=50 chars, dedup, LRU eviction, and 5s/3-term cooldown."""

from __future__ import annotations

import pytest

from app.config import MAX_KEYTERM_CHARS, MAX_KEYTERMS, MAX_PROMPT_CHARS
from app.feedback_loop import (
    EntityFeedbackController,
    extract_entities_from_citations,
    is_valid_keyterm,
)
from app.models import AAIUpdateConfigurationPayload, ParallelCitation


def test_keyterm_validation_guardrails() -> None:
    # Stopwords, boilerplate, pure numbers, and >50-char strings must be rejected
    assert is_valid_keyterm("the") is None
    assert is_valid_keyterm("information") is None
    assert is_valid_keyterm("Press Release") is None
    assert is_valid_keyterm("Financial Results") is None
    assert is_valid_keyterm("112%") is None
    assert is_valid_keyterm("$30.8") is None
    assert is_valid_keyterm("A" * 51) is None

    # Short common tokens, currency amounts, & <4-letter acronyms without numbers MUST be blocked
    for blocked in [
        "US", "U.S.", "UK", "EU", "FY", "FY25", "FY2025",
        "Q1", "Q2", "Q3", "Q4", "1Q", "3Q21",
        "AI", "CEO", "CFO", "LLY", "FDA", "ARM", "TDK", "IoT",
        "EX-99.1", "RMB3.0", "USD51", "THREE", "GOLD",
    ]:
        assert is_valid_keyterm(blocked) is None, f"Expected {blocked!r} to be blocked"

    # Acronyms paired with numbers (GLP-1, H100) and >=4-letter domain acronyms/proper nouns MUST pass
    assert is_valid_keyterm("GLP-1") == "GLP-1"
    assert is_valid_keyterm("H100") == "H100"
    assert is_valid_keyterm("MI300X") == "MI300X"
    assert is_valid_keyterm("SURMOUNT-1") == "SURMOUNT-1"
    assert is_valid_keyterm("NVDA") == "NVDA"
    assert is_valid_keyterm("ASML") == "ASML"
    assert is_valid_keyterm("TSMC") == "TSMC"
    assert is_valid_keyterm("Jensen Huang") == "Jensen Huang"
    assert is_valid_keyterm("CoWoS-L") == "CoWoS-L"
    assert is_valid_keyterm("revenue") is None
    assert is_valid_keyterm("tirzepatide") == "tirzepatide"
    assert is_valid_keyterm("Tirzepatide") == "Tirzepatide"
    exact_50 = "Blackwell-" + ("X" * 40)
    assert len(exact_50) == 50
    assert is_valid_keyterm(exact_50) == exact_50


@pytest.mark.asyncio
async def test_100_term_cap_and_weighted_lru_eviction() -> None:
    sent_payloads: list[AAIUpdateConfigurationPayload] = []

    async def _capture(payload: AAIUpdateConfigurationPayload) -> None:
        sent_payloads.append(payload)

    ctrl = EntityFeedbackController(
        max_terms=100,
        max_term_chars=50,
        cooldown_ms=5000,
        session_topic="Semiconductor & Biotech Conference",
        on_send_update=_capture,
    )

    # Insert a high-frequency anchor entity early so LRU+frequency keeps it alive
    ctrl.ingest_entities([("NVIDIA", 8.0)])
    ctrl.ingest_entities(["NVIDIA", "NVIDIA", "NVIDIA"])

    # Fill up to 115 unique valid entities + some invalid >50-char ones
    bulk_entities = [f"EntityAlpha{i:03d}" for i in range(1, 116)]
    bulk_entities.append("TooLongEntity_" + ("Z" * 50))
    ctrl.ingest_entities(bulk_entities)

    diff = await ctrl.maybe_flush(now_ms=10_000)
    assert diff is not None
    assert len(ctrl.active_keyterms) == MAX_KEYTERMS
    assert len(diff.active_keyterms) == MAX_KEYTERMS
    assert all(len(t) <= MAX_KEYTERM_CHARS for t in diff.active_keyterms)
    assert len(diff.updated_prompt) <= MAX_PROMPT_CHARS

    # High-frequency "NVIDIA" must survive eviction while early single-hit terms were evicted
    assert "NVIDIA" in diff.active_keyterms
    assert "EntityAlpha001" not in diff.active_keyterms
    assert len(sent_payloads) == 1
    assert sent_payloads[0].keyterms_prompt is not None
    assert len(sent_payloads[0].keyterms_prompt) == 100


@pytest.mark.asyncio
async def test_case_insensitive_deduplication() -> None:
    ctrl = EntityFeedbackController()
    added1 = ctrl.ingest_entities(["Blackwell", "blackwell", "BLACKWELL", "InfiniBand"])
    assert added1 == ["Blackwell", "InfiniBand"]
    assert len(ctrl.active_keyterms) == 2


@pytest.mark.asyncio
async def test_cooldown_throttling_and_burst_override() -> None:
    sent: list[AAIUpdateConfigurationPayload] = []

    async def _send(p: AAIUpdateConfigurationPayload) -> None:
        sent.append(p)

    ctrl = EntityFeedbackController(cooldown_ms=5000, burst_entity_threshold=3, on_send_update=_send)

    # 1. Initial entity at t=1000ms -> flushes immediately (initial_injection)
    ctrl.ingest_entities(["NVDA"])
    d1 = await ctrl.maybe_flush(now_ms=1000)
    assert d1 is not None
    assert d1.trigger_reason == "initial_injection"
    assert len(sent) == 1

    # 2. Only 1 new entity at t=2500ms (inside 5s cooldown, <3 queued) -> throttled!
    ctrl.ingest_entities(["TSMC"])
    d2 = await ctrl.maybe_flush(now_ms=2500)
    assert d2 is None
    assert len(sent) == 1

    # 3. Second new entity at t=3000ms (2 queued total < 3, still inside 5s cooldown) -> still throttled!
    ctrl.ingest_entities(["CoWoS-L"])
    d3 = await ctrl.maybe_flush(now_ms=3000)
    assert d3 is None

    # 4. Third new entity at t=3200ms (3 queued >= 3!) -> immediate burst override!
    ctrl.ingest_entities(["Jensen Huang"])
    d4 = await ctrl.maybe_flush(now_ms=3200)
    assert d4 is not None
    assert "burst_3_entities" in d4.trigger_reason
    assert set(d4.added_terms) == {"TSMC", "CoWoS-L", "Jensen Huang"}
    assert len(sent) == 2

    # 5. One entity queued at t=4000ms -> throttled at t=7000ms, then released at t=8300ms (>=5000ms after 3200ms)
    ctrl.ingest_entities(["InfiniBand"])
    assert await ctrl.maybe_flush(now_ms=7000) is None
    d5 = await ctrl.maybe_flush(now_ms=8300)
    assert d5 is not None
    assert d5.trigger_reason == "cooldown_elapsed"
    assert d5.added_terms == ["InfiniBand"]
    assert len(sent) == 3


def test_citation_entity_extraction_and_boosted_matching() -> None:
    citations = [
        ParallelCitation(
            url="https://investor.lilly.com/news-releases/zepbound",
            title="FDA Approves Eli Lilly's Zepbound (Tirzepatide) in Q4 FY23 — NYSE: LLY",
            excerpts=[
                "In the US and EU SURMOUNT-1 GLP-1 clinical trial, Zepbound and Mounjaro achieved significant weight loss under CEO David Ricks."
            ],
        )
    ]
    extracted = extract_entities_from_citations(citations)
    terms = {t for t, _ in extracted}
    # Short tokens & <4-letter acronyms must NOT leak into keyterms_prompt
    for banned in ("FDA", "LLY", "CEO", "US", "EU", "Q4", "FY23", "NYSE"):
        assert banned not in terms
    # High-signal domain entities & numbered codes must be extracted
    assert "Zepbound" in terms
    assert "GLP-1" in terms
    assert "SURMOUNT-1" in terms

    ctrl = EntityFeedbackController()
    ctrl.ingest_entities(extracted)
    matched = ctrl.match_boosted_terms("Later in the call, Eli Lilly discussed Zepbound and GLP-1 prescription volume.")
    assert "Zepbound" in matched
    assert "GLP-1" in matched
