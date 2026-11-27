"""Unit tests for ParallelClient: mocked /v1/decisions, anti-circular 2nd-source check, byline sanitization, thresholds, coalescing, and /v1/extract."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from app.config import Settings
from app.models import DispatchedClaim
from app.parallel_client import (
    CoalescingVerificationQueue,
    ParallelClient,
    map_decision_answer_to_verdict,
    sanitize_plain_english_summary,
)


def _sample_claim(
    claim_id: str = "clm_1",
    entity_group: str = "NVIDIA",
    claim_text: str = "NVIDIA Q3 data center revenue grew 112% year over year",
    claim_type: str = "numeric",
    end_of_turn: bool = False,
    attributed_source: str | None = None,
) -> DispatchedClaim:
    return DispatchedClaim(
        claim_id=claim_id,
        claim_text=claim_text,
        entity_group=entity_group,
        claim_type=claim_type,  # type: ignore[arg-type]
        verification_question=f"Verify: {claim_text}",
        extracted_entities=[entity_group],
        attributed_source=attributed_source,
        end_of_turn=end_of_turn,
        t_stt_ms=140.0,
        t_gate_ms=1.5,
    )


def test_sanitize_plain_english_summary_strips_bylines_and_clamps_130() -> None:
    raw = "By Jane Doe Updated Jan 6, 2025, 4:32 PM ET — NVIDIA announced the RTX 5070 starts at $549 with Blackwell architecture. Second sentence ignored."
    clean = sanitize_plain_english_summary(raw)
    assert "By Jane Doe" not in clean
    assert "4:32 PM ET" not in clean
    assert len(clean) <= 130
    assert "RTX 5070" in clean


def test_verdict_mapping_thresholds_and_refusal() -> None:
    # 1. Refusal is NEVER mapped to DISPUTED; must be UNVERIFIABLE
    verdict, raw, prob, _, was_refusal = map_decision_answer_to_verdict({"type": "refusal"})
    assert verdict == "UNVERIFIABLE"
    assert raw == "REFUSAL"
    assert prob == 0.0
    assert was_refusal is True

    # 2. VERIFIED >= 0.62 -> VERIFIED
    v_hi, _, p_hi, _, _ = map_decision_answer_to_verdict(
        {
            "type": "choice",
            "choice": "VERIFIED",
            "probabilities": {"VERIFIED": 0.64, "DISPUTED": 0.16, "PARTIALLY_TRUE": 0.12, "UNVERIFIABLE": 0.08},
        }
    )
    assert v_hi == "VERIFIED"
    assert p_hi == pytest.approx(0.64)

    # 3. DISPUTED requires >= 0.72 -> DISPUTED; 0.66 -> NEEDS_CONTEXT
    v_disp, _, _, _, _ = map_decision_answer_to_verdict(
        {
            "type": "choice",
            "choice": "DISPUTED",
            "probabilities": {"DISPUTED": 0.75, "VERIFIED": 0.10, "PARTIALLY_TRUE": 0.10, "UNVERIFIABLE": 0.05},
        }
    )
    assert v_disp == "DISPUTED"

    v_disp_low, _, _, _, _ = map_decision_answer_to_verdict(
        {
            "type": "choice",
            "choice": "DISPUTED",
            "probabilities": {"DISPUTED": 0.66, "PARTIALLY_TRUE": 0.20, "VERIFIED": 0.09, "UNVERIFIABLE": 0.05},
        }
    )
    assert v_disp_low == "NEEDS_CONTEXT"

    # 4. PARTIALLY_TRUE maps to NEEDS_CONTEXT (neutral white/gray, never crashing chart red)
    v_part, _, _, _, _ = map_decision_answer_to_verdict(
        {
            "type": "choice",
            "choice": "PARTIALLY_TRUE",
            "probabilities": {"PARTIALLY_TRUE": 0.85, "VERIFIED": 0.08, "DISPUTED": 0.05, "UNVERIFIABLE": 0.02},
        }
    )
    assert v_part == "NEEDS_CONTEXT"

    # 5. Top probability < 0.50 -> UNVERIFIABLE
    v_low, _, _, _, _ = map_decision_answer_to_verdict(
        {
            "type": "choice",
            "choice": "VERIFIED",
            "probabilities": {"VERIFIED": 0.44, "PARTIALLY_TRUE": 0.30, "DISPUTED": 0.16, "UNVERIFIABLE": 0.10},
        }
    )
    assert v_low == "UNVERIFIABLE"


@pytest.mark.asyncio
async def test_anti_circular_single_source_downgrade_and_two_domain_corroboration() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        q_keys = list(body["questions"].keys())
        choice_key = [k for k in q_keys if body["questions"][k]["type"] == "choice"][0]
        entity = body["state"]["subject_entity"]

        if entity == "1X":
            # Only first-party 1x.tech returned -> must downgrade VERIFIED to NEEDS_CONTEXT!
            cits = [{"url": "https://www.1x.tech/neo", "title": "1X Neo Home Robot", "excerpts": ["Subscription $499/mo"]}]
        else:
            # Two independent third-party domains (theverge.com + reuters.com) -> stays VERIFIED!
            cits = [
                {"url": "https://www.theverge.com/2025/rtx-5070", "title": "RTX 5070 Review", "excerpts": ["Starts at $549."]},
                {"url": "https://www.reuters.com/technology/nvidia-rtx-5070", "title": "Nvidia unveils RTX 5070", "excerpts": ["Priced at $549."]},
            ]

        return httpx.Response(
            200,
            json={
                "mode": "fast",
                "answers": {
                    choice_key: {
                        "type": "choice",
                        "choice": "VERIFIED",
                        "probabilities": {"VERIFIED": 0.91, "DISPUTED": 0.03, "PARTIALLY_TRUE": 0.04, "UNVERIFIABLE": 0.02},
                    }
                },
                "usage": {"input_tokens": 900, "output_tokens": 0},
                "citations": cits,
                "decision_id": "dec_anti_circ",
            },
        )

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(base_url="https://api.parallel.ai", transport=transport) as http_client:
        client = ParallelClient(settings=Settings(PARALLEL_API_KEY="k"), http_client=http_client)

        c_single = _sample_claim(
            claim_id="c_1x",
            entity_group="1X",
            claim_text="1X Neo robot subscription costs $499 per month",
            attributed_source="1X",
        )
        v_single, _ = await client.verify_claim_batch([c_single])
        assert v_single[0].verdict == "NEEDS_CONTEXT"
        assert "Single-source claim" in v_single[0].summary
        assert v_single[0].independent_source_count == 0

        c_multi = _sample_claim(
            claim_id="c_nv",
            entity_group="NVIDIA",
            claim_text="NVIDIA RTX 5070 starts at $549",
        )
        v_multi, _ = await client.verify_claim_batch([c_multi])
        assert v_multi[0].verdict == "VERIFIED"
        assert v_multi[0].independent_source_count == 2
        assert set(v_multi[0].corroborating_domains) == {"theverge.com", "reuters.com"}


@pytest.mark.asyncio
async def test_mocked_decisions_schema_refusal_and_selective_extract_escalation() -> None:
    captured_requests: list[tuple[str, dict[str, Any]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((request.url.path, body))
        assert request.headers.get("x-api-key") == "test_parallel_secret"

        if request.url.path == "/v1/decisions":
            q_keys = list(body["questions"].keys())
            choice_keys = [k for k in q_keys if body["questions"][k]["type"] == "choice"]
            noul_keys = [k for k in q_keys if body["questions"][k]["type"] == "noul"]
            assert len(choice_keys) == 2
            assert len(noul_keys) == 2
            for ck in choice_keys:
                assert "criteria" in body["questions"][ck]
                assert "options" not in body["questions"][ck]

            return httpx.Response(
                200,
                json={
                    "mode": "fast",
                    "answers": {
                        choice_keys[0]: {
                            "type": "choice",
                            "choice": "PARTIALLY_TRUE",
                            "probabilities": {
                                "PARTIALLY_TRUE": 0.71,
                                "VERIFIED": 0.19,
                                "DISPUTED": 0.05,
                                "UNVERIFIABLE": 0.05,
                            },
                        },
                        noul_keys[0]: {"type": "noul", "noul": 0.42},
                        choice_keys[1]: {"type": "refusal"},
                        noul_keys[1]: {"type": "refusal"},
                    },
                    "usage": {"input_tokens": 3100, "output_tokens": 0},
                    "citations": [
                        {
                            "url": "https://www.sec.gov/Archives/edgar/data/1045810/nvda-10q.htm",
                            "title": "NVIDIA Corp Form 10-Q Filing",
                            "excerpts": ["Summary excerpt on data center revenue."],
                        }
                    ],
                    "decision_id": "decisions_mock_123",
                },
            )

        if request.url.path == "/v1/extract":
            assert "advanced_settings" in body
            assert "full_content" not in body
            assert "excerpt_settings" in body["advanced_settings"]
            return httpx.Response(
                200,
                json={
                    "extract_id": "extract_mock_456",
                    "session_id": "session_mock_456",
                    "results": [
                        {
                            "url": body["urls"][0],
                            "title": "NVIDIA Corp Form 10-Q Filing",
                            "excerpts": [
                                "Exact SEC filing quote: Q3 FY25 Data Center revenue was $30,771 million, up 112% year over year."
                            ],
                        }
                    ],
                    "errors": [],
                },
            )

        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(base_url="https://api.parallel.ai", transport=transport) as http_client:
        settings = Settings(PARALLEL_API_KEY="test_parallel_secret")
        client = ParallelClient(settings=settings, http_client=http_client)

        c1 = _sample_claim(claim_id="clm_a", claim_text="NVIDIA Q3 data center revenue grew 112% YoY")
        c2 = _sample_claim(claim_id="clm_b", claim_text="NVIDIA undisclosed internal wafer yield reached 91%")

        verdicts, _ = await client.verify_claim_batch([c1, c2], session_topic="NVIDIA earnings")
        assert len(verdicts) == 2

        v1, v2 = verdicts
        assert v1.verdict == "NEEDS_CONTEXT"
        assert v1.escalated_to_extract is True
        assert v1.extracted_quote is not None
        assert "$30,771 million" in v1.extracted_quote

        assert v2.verdict == "UNVERIFIABLE"
        assert v2.was_refusal is True
        assert v2.verdict != "DISPUTED"

        paths = [p for p, _ in captured_requests]
        assert paths.count("/v1/decisions") == 1
        assert "/v1/extract" in paths


@pytest.mark.asyncio
async def test_400ms_entity_group_coalescing() -> None:
    decisions_batches: list[int] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        choice_qs = [k for k, v in body["questions"].items() if v["type"] == "choice"]
        decisions_batches.append(len(choice_qs))
        answers = {
            k: (
                {
                    "type": "choice",
                    "choice": "VERIFIED",
                    "probabilities": {"VERIFIED": 0.91, "DISPUTED": 0.03, "PARTIALLY_TRUE": 0.03, "UNVERIFIABLE": 0.03},
                }
                if v["type"] == "choice"
                else {"type": "noul", "noul": 0.92}
            )
            for k, v in body["questions"].items()
        }
        return httpx.Response(
            200,
            json={
                "mode": "fast",
                "answers": answers,
                "usage": {"input_tokens": 1200, "output_tokens": 0},
                "citations": [],
                "decision_id": "decisions_coal_1",
            },
        )

    transport = httpx.MockTransport(_handler)
    collected_verdicts = []

    async def _on_ready(verdicts, _cits) -> None:
        collected_verdicts.extend(verdicts)

    async with httpx.AsyncClient(base_url="https://api.parallel.ai", transport=transport) as http_client:
        client = ParallelClient(settings=Settings(PARALLEL_API_KEY="k"), http_client=http_client)
        queue = CoalescingVerificationQueue(client, on_verdicts_ready=_on_ready, window_ms=120)

        await queue.submit(_sample_claim("c1", "NVIDIA", "NVIDIA Q3 revenue was $35.1 billion", end_of_turn=False))
        await queue.submit(_sample_claim("c2", "NVIDIA", "NVIDIA gross margin reached 74.6%", end_of_turn=False))
        await queue.flush_all()

    assert decisions_batches == [2]
    assert len(collected_verdicts) == 2
