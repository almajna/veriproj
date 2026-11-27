"""Unit tests for SpeculativeClaimGate: opinion rejection, fragment rewriting, attribution detection, 12-word partial gate, and 45s dedup."""

from __future__ import annotations

import pytest

from app.claim_gate import (
    SpeculativeClaimGate,
    detect_attributed_source,
    infer_active_subject_from_turns,
    is_generic_topic_label,
    parse_first_json_object,
)
from app.config import Settings


def test_parse_first_json_object_handles_trailing_braces_and_fences() -> None:
    raw_extra_brace = '```json\n{"claims": [{"claim_text": "Sales rose 26.3%", "entity_group": "TDK", "claim_type": "numeric", "verification_question": "Did TDK sales rise 26.3%?", "extracted_entities": ["TDK Corporation"]}]}}\n```'
    parsed = parse_first_json_object(raw_extra_brace)
    assert parsed is not None
    assert len(parsed["claims"]) == 1
    assert parsed["claims"][0]["entity_group"] == "TDK"


def test_blocks_generic_tab_audio_labels_and_infers_subject_from_turns() -> None:
    for generic in ["Tab audio", "System audio", "Chrome Tab Audio", "Screen 1", "Window", "Google Chrome", "Browser"]:
        assert is_generic_topic_label(generic) is True

    assert is_generic_topic_label("NVIDIA CES 2025 Keynote") is False
    assert is_generic_topic_label("Netflix Q4 Earnings Interview") is False

    inferred = infer_active_subject_from_turns(
        [
            "Welcome back to Las Vegas everyone.",
            "Here is our brand new GeForce RTX 5070 powered by NVIDIA Blackwell.",
        ]
    )
    assert inferred == "NVIDIA"


def test_detects_attribution_and_quotation_phrases() -> None:
    assert detect_attributed_source("According to 1X Technologies, the Neo robot costs $499 a month.") == "1X Technologies"
    assert detect_attributed_source("Rabbit claims the R1 ships with 100,000 preorders.") == "Rabbit"
    assert detect_attributed_source("On their website, the subscription starts at $500 a month.", "1X") == "1X"
    assert detect_attributed_source("NVIDIA Q3 revenue reached $30.8 billion.") is None


def _make_heuristic_gate() -> SpeculativeClaimGate:
    settings = Settings(CLAIM_GATE_BACKEND="heuristic")
    return SpeculativeClaimGate(settings=settings, backend_override="heuristic")


@pytest.mark.asyncio
async def test_rejects_opinions_predictions_and_questions() -> None:
    gate = _make_heuristic_gate()

    non_claims = [
        "Um, yeah, thank you everyone for joining the call today.",
        "I think artificial intelligence is the most exciting opportunity of our lifetime.",
        "We believe our world-class culture will likely transform enterprise software next decade.",
        "Did NVIDIA's data center revenue grow 112% year over year?",
        "Revenue might reach 100 billion dollars someday if everything goes well.",
    ]
    for utterance in non_claims:
        dispatched, suppressed, latency_ms = await gate.process_turn(
            transcript=utterance,
            turn_order=0,
            end_of_turn=True,
        )
        assert dispatched == [], f"Expected rejection for: {utterance}"
        assert suppressed == 0
        assert latency_ms < 120.0


@pytest.mark.asyncio
async def test_extracts_numeric_and_corporate_claims_with_pronoun_resolution() -> None:
    gate = _make_heuristic_gate()

    d0, _, lat0 = await gate.process_turn(
        transcript="NVIDIA reported record third quarter results across its accelerated computing division.",
        turn_order=0,
        end_of_turn=True,
    )
    assert lat0 < 120.0

    d1, suppressed1, lat1 = await gate.process_turn(
        transcript="So, like, actually, our Q3 data center revenue grew 112% year over year to $30.8 billion.",
        turn_order=1,
        end_of_turn=True,
        session_topic="NVIDIA Q3 FY25 earnings",
    )
    assert lat1 < 120.0
    assert suppressed1 == 0
    assert len(d1) == 1
    claim = d1[0]
    assert claim.entity_group == "NVIDIA"
    assert claim.claim_type == "numeric"
    assert "NVIDIA" in claim.claim_text
    assert "reported that" not in claim.claim_text.lower()
    assert not claim.claim_text.lower().startswith(("so", "like", "actually"))
    assert "$30.8b" in claim.normalized_numbers
    assert "112%" in claim.normalized_numbers


@pytest.mark.asyncio
async def test_rewrites_spoken_price_fragments_into_standalone_claims() -> None:
    gate = _make_heuristic_gate()

    await gate.process_turn(
        transcript="Here is our brand new GeForce RTX 5070 built on the NVIDIA Blackwell architecture.",
        turn_order=0,
        end_of_turn=True,
        session_topic="Tab audio",
    )

    dispatched, _, _ = await gate.process_turn(
        transcript="$549. And here's the whole family.",
        turn_order=1,
        end_of_turn=True,
        session_topic="Tab audio",
    )
    assert len(dispatched) == 1
    clm = dispatched[0]
    assert clm.entity_group == "NVIDIA"
    assert "RTX 5070" in clm.claim_text
    assert "$549" in clm.claim_text
    assert "whole family" not in clm.claim_text.lower()
    assert "reported that" not in clm.claim_text.lower()


@pytest.mark.asyncio
async def test_suppresses_duplicate_partial_to_final_rewording_and_waits_for_12_words() -> None:
    gate = _make_heuristic_gate()

    # Partial < 12 words waits so half-spoken numbers aren't dispatched prematurely
    premature, _, _ = await gate.process_turn(
        transcript="NVIDIA Q3 data center revenue grew 112 percent, driven by Hopper",
        turn_order=2,
        end_of_turn=False,
    )
    assert premature == []

    # >= 12 words with clause boundary dispatches cleanly once
    d_partial, sup_partial, _ = await gate.process_turn(
        transcript="NVIDIA Q3 data center revenue grew 112 percent year over year, driven by strong Hopper demand",
        turn_order=2,
        end_of_turn=False,
    )
    assert len(d_partial) == 1
    assert sup_partial == 0

    # Formatted end_of_turn rewords "112 percent" -> "112%" (suppressed within 45s window)
    d_final, sup_final, _ = await gate.process_turn(
        transcript="NVIDIA's Q3 data center revenue grew 112% year over year, driven by strong Hopper demand.",
        turn_order=2,
        end_of_turn=True,
    )
    assert d_final == []
    assert sup_final == 1


@pytest.mark.asyncio
async def test_deduplicates_same_gpu_entity_within_45s_even_with_secondary_number_flicker() -> None:
    gate = _make_heuristic_gate()

    d1, _, _ = await gate.process_turn(
        transcript="NVIDIA claimed the RTX 5090 delivers 2x the performance of the RTX 4095.",
        turn_order=3,
        end_of_turn=True,
    )
    assert len(d1) == 1

    d2, sup2, _ = await gate.process_turn(
        transcript="NVIDIA claimed the RTX 5090 delivers twice the performance of the RTX 4090.",
        turn_order=4,
        end_of_turn=True,
    )
    assert d2 == []
    assert sup2 == 1


@pytest.mark.asyncio
async def test_redispatches_when_number_changes_linked_to_original_claim_id() -> None:
    gate = _make_heuristic_gate()

    d_early, _, _ = await gate.process_turn(
        transcript="NVIDIA's Q3 data center revenue grew 12% year over year, reaching record hyperscaler scale",
        turn_order=5,
        end_of_turn=False,
    )
    assert len(d_early) == 1
    original_id = d_early[0].claim_id
    assert d_early[0].is_revision is False
    assert d_early[0].parent_claim_id is None

    d_corrected, suppressed, _ = await gate.process_turn(
        transcript="NVIDIA's Q3 data center revenue grew 112% year over year, reaching record hyperscaler scale.",
        turn_order=5,
        end_of_turn=True,
    )
    assert suppressed == 0
    assert len(d_corrected) == 1
    revised = d_corrected[0]
    assert revised.is_revision is True
    assert revised.parent_claim_id == original_id
    assert revised.claim_id != original_id
    assert revised.normalized_numbers == ["112%"]


@pytest.mark.asyncio
async def test_mid_sentence_partial_gate_and_topic_context_resolution() -> None:
    gate = _make_heuristic_gate()

    # Short < 12 word partial is ignored
    short_p, _, _ = await gate.process_turn(
        transcript="US and Canada revenue grew 16% year over year, and margins",
        turn_order=10,
        end_of_turn=False,
        session_topic="Netflix Q4 2024 Earnings Interview",
    )
    assert short_p == []

    # >= 12 word mid-sentence partial with clause boundary + implicit company resolves to "Netflix"
    mid_p, sup_mid, _ = await gate.process_turn(
        transcript="US and Canada revenue grew 16% year over year, and operating margin expanded across regions",
        turn_order=10,
        end_of_turn=False,
        session_topic="Netflix Q4 2024 Earnings Interview",
    )
    assert sup_mid == 0
    assert len(mid_p) == 1
    assert mid_p[0].entity_group == "Netflix"
    assert "Netflix" in mid_p[0].claim_text

    # Duplicate end_of_turn within 45s window with identical normalized number ("16%") is suppressed
    dup_p, sup_dup, _ = await gate.process_turn(
        transcript="Our US and Canada streaming revenue grew 16 percent year over year in Q4.",
        turn_order=10,
        end_of_turn=True,
        session_topic="Netflix Q4 2024 Earnings Interview",
    )
    assert dup_p == []
    assert sup_dup == 1
