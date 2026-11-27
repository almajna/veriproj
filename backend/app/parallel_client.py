"""Async Parallel AI client (/v1/decisions, /v1/extract, /v1/search) + 400ms Entity Coalescer."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import re
import time
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

import httpx

from app.config import (
    COALESCE_WINDOW_MS,
    VERDICT_DISPUTED_PROB_THRESHOLD,
    VERDICT_HIGH_PROB_THRESHOLD,
    VERDICT_LOW_PROB_THRESHOLD,
    Settings,
    get_settings,
)
from app.feedback_loop import extract_entities_from_citations
from app.models import (
    ClaimLatencyBreakdown,
    ClaimVerdict,
    DispatchedClaim,
    HUDCitation,
    ParallelAdvancedExtractSettings,
    ParallelAdvancedSearchSettings,
    ParallelChoiceQuestion,
    ParallelCitation,
    ParallelDecisionRequest,
    ParallelDecisionResponse,
    ParallelExcerptSettings,
    ParallelExtractRequest,
    ParallelExtractResponse,
    ParallelNoulQuestion,
    ParallelSearchRequest,
    ParallelSearchResponse,
    VerdictStatus,
)

logger = logging.getLogger(__name__)

# Calibrated choice criteria sent to POST /v1/decisions (independent 2nd-source corroboration + spoken rounding)
CHOICE_VERDICT_CRITERIA: dict[str, str] = {
    "VERIFIED": (
        "At least 2 independent third-party authoritative domains (excluding first-party press releases "
        "and the originally quoted source) confirm the claim's core facts and specs within normal spoken "
        "rounding (e.g., $500/mo vs $499/mo, ±2% relative, or ±1 unit)."
    ),
    "DISPUTED": (
        "Independent third-party authoritative sources or benchmarks clearly contradict the claim "
        "or show materially false figures/facts beyond normal spoken rounding."
    ),
    "PARTIALLY_TRUE": (
        "Elements of the claim are true or rely on unstated caveats, or only a single/first-party "
        "source exists without independent third-party corroboration."
    ),
    "UNVERIFIABLE": (
        "No public web evidence, official documentation, or reputable reporting exists to evaluate "
        "the claim (strictly reserved for unpublished private data or genuinely unknown facts)."
    ),
}

KNOWN_FIRST_PARTY_DOMAINS: dict[str, tuple[str, ...]] = {
    "1x": ("1x.tech",),
    "1x technologies": ("1x.tech",),
    "rabbit": ("rabbit.tech",),
    "nvidia": ("nvidia.com",),
    "amd": ("amd.com",),
    "intel": ("intel.com",),
    "apple": ("apple.com",),
    "tesla": ("tesla.com",),
    "openai": ("openai.com",),
    "anthropic": ("anthropic.com",),
    "netflix": ("netflix.com",),
    "eli lilly": ("lilly.com",),
    "microsoft": ("microsoft.com",),
    "google": ("google.com", "blog.google", "abc.xyz"),
    "meta": ("meta.com", "fb.com"),
    "amazon": ("amazon.com", "aboutamazon.com"),
    "tdk": ("tdk.com",),
    "qudian": ("qudian.com",),
    "arqit": ("arqit.uk", "arqit.com"),
    "polyus": ("polyus.com",),
}

SCRAPED_BYLINE_RE = re.compile(
    r"(?:^|\s)(?:"
    r"By\s+(?!Updated\b|Published\b|Posted\b)[A-Z][a-z]+(?:\s+(?!Updated\b|Published\b|Posted\b)[A-Z][a-z.\-]+){0,2}(?:\s*[,|·•\-–—]\s*)?|"
    r"(?:Updated|Published|Posted)\s+(?:on\s+)?(?:[A-Za-z]{3,9}\.?\s+)?\d{1,2},?\s+\d{4}(?:[^—–\-.]{0,35}?\b(?:ET|EST|EDT|PT|PST|PDT|UTC|GMT)\b)?\s*[—–\-|·]*|"
    r"(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+)?\d{1,2},?\s+\d{4},?\s*\d{1,2}:\d{2}\s*(?:AM|PM)?\s*(?:ET|EST|EDT|PT|PST|PDT|UTC|GMT)\s*[—–\-|·]*|"
    r"^[A-Z\s]{3,20}\s*(?:\(Reuters\)|\(Bloomberg\)|\(AP\)|—|–|-)\s*"
    r")",
    re.IGNORECASE,
)


def _base_domain(domain: str) -> str:
    d = domain.lower().strip().removeprefix("www.")
    parts = d.split(".")
    if len(parts) >= 3 and parts[-2] in ("co", "com", "org", "gov", "ac"):
        return ".".join(parts[-3:])
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return d


def _excluded_domains_for_claim(entity_group: str, attributed_source: str | None) -> set[str]:
    excluded: set[str] = set()
    for raw in (entity_group, attributed_source or ""):
        low = raw.lower().strip()
        if not low:
            continue
        if low in KNOWN_FIRST_PARTY_DOMAINS:
            excluded.update(KNOWN_FIRST_PARTY_DOMAINS[low])
        if "." in low and " " not in low:
            excluded.add(_base_domain(low))
        slug = re.sub(r"[^a-z0-9]", "", low)
        if len(slug) >= 2:
            for tld in ("com", "tech", "ai", "io", "org"):
                excluded.add(f"{slug}.{tld}")
    return excluded


def sanitize_plain_english_summary(text: str, max_chars: int = 130) -> str:
    """Strip scraped article bylines, timestamps, and duplicate clauses; clamp to 1 clean sentence (<=130 chars)."""
    if not text:
        return ""
    s = re.sub(r"\[[^\]]*\]\([^)]*\)", "", text)
    s = re.sub(r"\s+", " ", s).strip()
    # Iteratively strip leading bylines/datelines
    for _ in range(3):
        cleaned = SCRAPED_BYLINE_RE.sub(" ", s).strip(" \t\r\n,:;-–—|·•")
        if cleaned == s:
            break
        s = re.sub(r"\s+", " ", cleaned).strip()
    # Deduplicate repeated adjacent phrases separated by punctuation
    parts = [p.strip() for p in re.split(r"(?<!\d)[.!?](?!\d)\s+", s) if p.strip()]
    deduped: list[str] = []
    seen_low: set[str] = set()
    for p in parts:
        key = re.sub(r"[^a-z0-9 ]", "", p.lower()).strip()
        if key and key not in seen_low:
            seen_low.add(key)
            deduped.append(p)
    first_sentence = deduped[0] if deduped else s
    first_sentence = first_sentence.strip(" \t\r\n\"'")
    if not first_sentence:
        return ""
    if len(first_sentence) > max_chars:
        first_sentence = first_sentence[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;:-") + "…"
    elif not first_sentence.endswith((".", "!", "?", "…")):
        first_sentence += "."
    return first_sentence

PRIMARY_SOURCE_HOST_HINTS: tuple[str, ...] = (
    "sec.gov",
    "fda.gov",
    "nih.gov",
    "clinicaltrials.gov",
    "europa.eu",
    "investor.",
    "investors.",
    "ir.",
    "nvidianews.nvidia.com",
    "newsroom.",
    "press.",
    "abc.xyz",
    "microsoft.com/en-us/investor",
    "apple.com/newsroom",
    "lilly.com",
    "investor.lilly.com",
    "tsmc.com",
    "asml.com",
    "amd.com",
    "openai.com",
    "anthropic.com",
    "docs.",
)

PRIMARY_SOURCE_PATH_HINTS: tuple[str, ...] = (
    "/Archives/edgar/",
    "/financial-information",
    "/investor",
    "/earnings",
    "/press-release",
    "/news-releases",
    "/pricing",
    "/docs",
    "10-k",
    "10-q",
    "8-k",
)

FILING_OR_NUMERIC_KEYWORDS: re.Pattern[str] = re.compile(
    r"\b(?:10-k|10-q|8-k|sec\b|filing|earnings|revenue|margin|eps|gaap|guidance|pricing|fda)\b",
    re.IGNORECASE,
)


def is_primary_source_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        host = (parsed.netloc or "").lower()
        path = (parsed.path or "").lower()
    except Exception:
        return False
    if host.endswith((".gov", ".edu")):
        return True
    if any(h in host for h in PRIMARY_SOURCE_HOST_HINTS):
        return True
    if any(p in path for p in PRIMARY_SOURCE_PATH_HINTS):
        return True
    return False


def map_decision_answer_to_verdict(
    answer: dict[str, Any] | None,
) -> tuple[VerdictStatus, str, float, dict[str, float], bool]:
    """
    Calibrated Verdict Mapping:
    - Refusal ({"type": "refusal"}) or missing -> UNVERIFIABLE (never DISPUTED)
    - Top probability < 0.50 -> UNVERIFIABLE
    - choice == "UNVERIFIABLE" -> UNVERIFIABLE
    - choice == "PARTIALLY_TRUE" -> NEEDS_CONTEXT (neutral white/gray; never crashes chart red)
    - choice == "VERIFIED" and probability >= 0.62 -> VERIFIED
    - choice == "DISPUTED" and probability >= 0.72 -> DISPUTED
    - Otherwise -> NEEDS_CONTEXT
    """
    if not answer or answer.get("type") == "refusal":
        return "UNVERIFIABLE", "REFUSAL", 0.0, {}, True

    raw_choice = str(answer.get("choice") or "UNVERIFIABLE").upper()
    raw_probs = answer.get("probabilities") or {}
    probs: dict[str, float] = {str(k): float(v) for k, v in raw_probs.items()}

    if raw_choice in probs:
        top_prob = probs[raw_choice]
    elif probs:
        top_prob = max(probs.values())
    else:
        top_prob = float(answer.get("confidence") or 0.0)

    if top_prob < VERDICT_LOW_PROB_THRESHOLD:
        return "UNVERIFIABLE", raw_choice, top_prob, probs, False

    if raw_choice == "UNVERIFIABLE":
        return "UNVERIFIABLE", raw_choice, top_prob, probs, False

    if raw_choice == "PARTIALLY_TRUE":
        return "NEEDS_CONTEXT", raw_choice, top_prob, probs, False

    if raw_choice == "VERIFIED":
        if top_prob >= VERDICT_HIGH_PROB_THRESHOLD:
            return "VERIFIED", raw_choice, top_prob, probs, False
        return "NEEDS_CONTEXT", raw_choice, top_prob, probs, False

    if raw_choice == "DISPUTED":
        if top_prob >= VERDICT_DISPUTED_PROB_THRESHOLD:
            return "DISPUTED", raw_choice, top_prob, probs, False
        return "NEEDS_CONTEXT", raw_choice, top_prob, probs, False

    return "UNVERIFIABLE", raw_choice, top_prob, probs, False


def _sanitize_question_key(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", raw)
    return cleaned[:64] or "q_0"


def _rank_citations_for_claim(
    claim: DispatchedClaim,
    citations: list[ParallelCitation],
    limit: int = 5,
) -> list[HUDCitation]:
    claim_tokens = {
        t.lower()
        for t in re.findall(r"[A-Za-z0-9.\-%$]{2,}", f"{claim.entity_group} {claim.claim_text}")
        if len(t) >= 2
    }

    scored: list[tuple[float, HUDCitation]] = []
    for cit in citations:
        parsed = urlparse(cit.url)
        domain = (parsed.netloc or "web").removeprefix("www.")
        primary = is_primary_source_url(cit.url)
        excerpt = (cit.excerpts[0] if cit.excerpts else "").strip()
        if len(excerpt) > 360:
            excerpt = excerpt[:357].rsplit(" ", 1)[0] + "..."
        title = (cit.title or domain).strip()

        haystack = f"{title} {excerpt}".lower()
        overlap = sum(1 for tok in claim_tokens if tok in haystack)
        score = overlap + (2.5 if primary else 0.0) + (0.5 if excerpt else 0.0)

        scored.append(
            (
                score,
                HUDCitation(
                    url=cit.url,
                    domain=domain,
                    favicon_url=f"https://www.google.com/s2/favicons?domain={domain}&sz=32",
                    title=title,
                    excerpt=excerpt,
                    is_primary_source=primary,
                ),
            )
        )

    scored.sort(key=lambda item: item[0], reverse=True)
    # Deduplicate by URL
    seen_urls: set[str] = set()
    out: list[HUDCitation] = []
    for _, hcit in scored:
        if hcit.url not in seen_urls:
            seen_urls.add(hcit.url)
            out.append(hcit)
        if len(out) >= limit:
            break
    return out


def _synthesize_verdict_summary(
    verdict: VerdictStatus,
    raw_choice: str,
    probability: float,
    was_refusal: bool,
    numeric_prob: float | None,
    citations: list[HUDCitation],
    extracted_quote: str | None,
    single_source_downgrade: bool = False,
) -> str:
    pct = int(round(probability * 100))
    top_source = citations[0].domain if citations else "independent sources"

    if was_refusal:
        return "Public sources were insufficient to issue a grounded verdict."

    if single_source_downgrade:
        return "Single-source claim; no independent 2nd source yet."

    if verdict == "VERIFIED":
        if extracted_quote:
            clean_q = sanitize_plain_english_summary(extracted_quote)
            if clean_q:
                return clean_q
        return sanitize_plain_english_summary(
            f"Confirmed ({pct}%) across independent reporting including {top_source}."
        )

    if verdict == "DISPUTED":
        if extracted_quote:
            clean_q = sanitize_plain_english_summary(extracted_quote)
            if clean_q:
                return clean_q
        if citations and citations[0].excerpt:
            clean_ex = sanitize_plain_english_summary(citations[0].excerpt)
            if clean_ex:
                return clean_ex
        return sanitize_plain_english_summary(
            f"Contradicted ({pct}%) by independent evidence on {top_source}."
        )

    if verdict == "NEEDS_CONTEXT":
        if extracted_quote:
            clean_q = sanitize_plain_english_summary(extracted_quote)
            if clean_q:
                return clean_q
        if citations and citations[0].excerpt:
            clean_ex = sanitize_plain_english_summary(citations[0].excerpt)
            if clean_ex:
                return clean_ex
        if raw_choice == "PARTIALLY_TRUE":
            return sanitize_plain_english_summary(
                f"Partially accurate ({pct}%) on {top_source}, but depends on omitted caveats."
            )
        if raw_choice == "DISPUTED":
            return sanitize_plain_english_summary(
                f"Sources on {top_source} lean against this claim ({pct}%), with conflicting details."
            )
        return sanitize_plain_english_summary(
            f"Leans supported ({pct}%) on {top_source}, but lacks broad independent confirmation."
        )

    return "No public filings or independent benchmarks found to confirm or refute this claim."


class ParallelClient:
    """Direct async HTTPX wrapper for Parallel /v1/decisions, /v1/extract, and /v1/search."""

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(
            base_url=self.settings.parallel_base_url,
            timeout=httpx.Timeout(20.0, connect=5.0),
        )

    async def aclose(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-api-key": self.settings.parallel_api_key,
        }

    async def decisions(self, req: ParallelDecisionRequest) -> ParallelDecisionResponse:
        payload = req.model_dump(exclude_none=True)
        resp = await self._client.post("/v1/decisions", headers=self._headers(), json=payload)
        resp.raise_for_status()
        return ParallelDecisionResponse.model_validate(resp.json())

    async def extract(self, req: ParallelExtractRequest) -> ParallelExtractResponse:
        payload = req.model_dump(exclude_none=True)
        resp = await self._client.post("/v1/extract", headers=self._headers(), json=payload)
        resp.raise_for_status()
        return ParallelExtractResponse.model_validate(resp.json())

    async def search(self, req: ParallelSearchRequest) -> ParallelSearchResponse:
        payload = req.model_dump(exclude_none=True)
        resp = await self._client.post("/v1/search", headers=self._headers(), json=payload)
        resp.raise_for_status()
        return ParallelSearchResponse.model_validate(resp.json())

    async def verify_claim_batch(
        self,
        claims: list[DispatchedClaim],
        session_topic: str = "",
        recent_context: str = "",
        as_of_date: str | None = None,
        on_decisions_called: Callable[[int], None] | None = None,
        on_extract_called: Callable[[int], None] | None = None,
    ) -> tuple[list[ClaimVerdict], list[ParallelCitation]]:
        """
        Verify a coalesced batch of claims sharing an entity_group in ONE POST /v1/decisions
        request, with selective escalation to POST /v1/extract on primary sources.
        """
        if not claims:
            return [], []

        today_str = as_of_date or dt.date.today().isoformat()
        entity_group = claims[0].entity_group

        questions: dict[str, ParallelChoiceQuestion | ParallelNoulQuestion] = {}
        key_map: dict[str, tuple[str, str | None]] = {}

        for idx, clm in enumerate(claims):
            base_key = _sanitize_question_key(f"c{idx}_{clm.claim_id}")
            v_key = f"{base_key}_v"
            topic_note = (
                f" Active stream subject context: {session_topic}."
                if session_topic and session_topic.lower() not in clm.claim_text.lower()
                else ""
            )
            excluded_list = sorted(_excluded_domains_for_claim(clm.entity_group, clm.attributed_source))
            excl_note = (
                f" Exclude first-party marketing sites and the originally quoted source ({', '.join(excluded_list[:4])}); "
                f"require at least 2 independent third-party authoritative domains to confirm or refute."
            )
            questions[v_key] = ParallelChoiceQuestion(
                instructions=(
                    f"Verify the factual accuracy of this statement about {clm.entity_group}: "
                    f"\"{clm.claim_text}\".{topic_note}{excl_note} "
                    f"Allow normal spoken rounding on true specs (e.g., $500/mo vs $499/mo, ±2%). "
                    f"If only the first-party or quoted source exists without independent corroboration, select PARTIALLY_TRUE."
                ),
                criteria=CHOICE_VERDICT_CRITERIA,
            )
            n_key: str | None = None
            if clm.claim_type == "numeric":
                n_key = f"{base_key}_num"
                questions[n_key] = ParallelNoulQuestion(
                    instructions=(
                        f"Do official filings, releases, or primary data confirm the numerical figure(s) "
                        f"in \"{clm.claim_text}\" within reasonable rounding (±2% relative or ±1 percentage point)?"
                    )
                )
            key_map[clm.claim_id] = (v_key, n_key)

        state_obj: dict[str, Any] = {
            "subject_entity": entity_group,
            "claims_to_verify": [c.claim_text for c in claims],
            "reference_date": today_str,
        }
        if session_topic:
            state_obj["active_topic_context"] = session_topic[:240]
        if recent_context:
            state_obj["speaker_turn_context"] = recent_context[:400]

        dec_req = ParallelDecisionRequest(state=state_obj, questions=questions)

        t_verify_start = time.perf_counter()
        dec_resp = await self.decisions(dec_req)
        verify_ms = (time.perf_counter() - t_verify_start) * 1000.0
        if on_decisions_called:
            on_decisions_called(1)

        verdicts: list[ClaimVerdict] = []

        for clm in claims:
            v_key, n_key = key_map[clm.claim_id]
            ans = dec_resp.answers.get(v_key)
            verdict_status, raw_choice, prob, probs_map, was_refusal = map_decision_answer_to_verdict(ans)

            numeric_prob: float | None = None
            if n_key and n_key in dec_resp.answers:
                n_ans = dec_resp.answers[n_key]
                if n_ans.get("type") == "noul" and "noul" in n_ans:
                    numeric_prob = float(n_ans["noul"])

            ranked_citations = _rank_citations_for_claim(clm, dec_resp.citations)
            primary_cits = [c for c in ranked_citations if c.is_primary_source]

            # Independent 2nd-source anti-circular check: exclude first-party & attributed source domains
            excluded_domains = _excluded_domains_for_claim(clm.entity_group, clm.attributed_source)
            independent_domains: list[str] = []
            seen_base: set[str] = set()
            for cit in ranked_citations:
                base = _base_domain(cit.domain)
                if base in excluded_domains or base in seen_base:
                    continue
                seen_base.add(base)
                independent_domains.append(cit.domain)

            single_source_downgrade = False
            if verdict_status == "VERIFIED" and (clm.attributed_source or len(ranked_citations) > 0):
                required_independent = 2 if clm.attributed_source else 1
                if len(independent_domains) < required_independent:
                    verdict_status = "NEEDS_CONTEXT"
                    single_source_downgrade = True

            corroborating_domains = independent_domains[:2]
            if not corroborating_domains:
                corroborating_domains = [c.domain for c in ranked_citations[:2]]

            is_numeric_or_filing = (
                clm.claim_type == "numeric"
                or bool(FILING_OR_NUMERIC_KEYWORDS.search(clm.claim_text))
            )
            escalated = False
            extracted_quote: str | None = None
            extract_ms = 0.0

            if (
                verdict_status == "NEEDS_CONTEXT"
                and not single_source_downgrade
                and not was_refusal
                and is_numeric_or_filing
                and primary_cits
            ):
                top_primary_url = primary_cits[0].url
                short_kw = " ".join(re.findall(r"[A-Za-z0-9%$]+", clm.claim_text)[:5])
                ext_req = ParallelExtractRequest(
                    urls=[top_primary_url],
                    objective=f"Find exact figures and verbatim supporting passage for: {clm.claim_text}",
                    search_queries=[f"{clm.entity_group} {short_kw}".strip()[:80]],
                    max_chars_total=6000,
                    advanced_settings=ParallelAdvancedExtractSettings(
                        excerpt_settings=ParallelExcerptSettings(max_chars_per_result=3000),
                        full_content=False,
                    ),
                )
                try:
                    t_ext_start = time.perf_counter()
                    ext_resp = await self.extract(ext_req)
                    extract_ms = (time.perf_counter() - t_ext_start) * 1000.0
                    escalated = True
                    if on_extract_called:
                        on_extract_called(1)
                    if ext_resp.results and ext_resp.results[0].excerpts:
                        raw_quote = ext_resp.results[0].excerpts[0].strip()
                        extracted_quote = (
                            raw_quote[:420].rsplit(" ", 1)[0] + "..."
                            if len(raw_quote) > 420
                            else raw_quote
                        )
                        primary_cits[0].excerpt = extracted_quote
                except Exception as exc:
                    logger.warning("Selective /v1/extract escalation failed for %s: %s", top_primary_url, exc)

            discovered_pairs = extract_entities_from_citations(
                dec_resp.citations,
                seed_entities=clm.extracted_entities,
                max_candidates=12,
            )
            discovered_entities = [term for term, _ in discovered_pairs]

            now_wall_ms = int(time.time() * 1000)
            coalesce_ms = max(0.0, getattr(clm, "_coalesce_wait_ms", 0.0))
            total_ms = clm.t_stt_ms + clm.t_gate_ms + coalesce_ms + verify_ms + extract_ms

            summary = _synthesize_verdict_summary(
                verdict=verdict_status,
                raw_choice=raw_choice,
                probability=prob,
                was_refusal=was_refusal,
                numeric_prob=numeric_prob,
                citations=ranked_citations,
                extracted_quote=extracted_quote,
                single_source_downgrade=single_source_downgrade,
            )

            verdicts.append(
                ClaimVerdict(
                    claim_id=clm.claim_id,
                    parent_claim_id=clm.parent_claim_id,
                    is_revision=clm.is_revision,
                    claim_text=clm.claim_text,
                    entity_group=clm.entity_group,
                    claim_type=clm.claim_type,
                    verification_question=clm.verification_question,
                    verdict=verdict_status,
                    raw_choice=raw_choice,
                    probability=round(prob, 4),
                    probabilities={k: round(v, 4) for k, v in probs_map.items()},
                    numeric_precision_prob=round(numeric_prob, 4) if numeric_prob is not None else None,
                    was_refusal=was_refusal,
                    escalated_to_extract=escalated,
                    extracted_quote=extracted_quote,
                    summary=summary,
                    citations=ranked_citations,
                    corroborating_domains=corroborating_domains,
                    independent_source_count=len(independent_domains),
                    discovered_entities=discovered_entities,
                    speaker_label=clm.speaker_label,
                    turn_order=clm.turn_order,
                    latency=ClaimLatencyBreakdown(
                        stt_ms=round(clm.t_stt_ms, 1),
                        gate_ms=round(clm.t_gate_ms, 1),
                        coalesce_ms=round(coalesce_ms, 1),
                        verify_ms=round(verify_ms, 1),
                        extract_ms=round(extract_ms, 1),
                        total_ms=round(total_ms, 1),
                    ),
                    decision_id=dec_resp.decision_id,
                    timestamp_ms=now_wall_ms,
                )
            )

        return verdicts, dec_resp.citations


class CoalescingVerificationQueue:
    """
    Coalesces DispatchedClaims sharing an entity_group within a 400ms window
    (or flushes immediately at end_of_turn, whichever comes first) into a single
    batched Parallel /v1/decisions call.
    """

    def __init__(
        self,
        parallel_client: ParallelClient,
        on_verdicts_ready: Callable[[list[ClaimVerdict], list[ParallelCitation]], Awaitable[None]],
        window_ms: int = COALESCE_WINDOW_MS,
        session_topic: str = "",
        on_decisions_called: Callable[[int], None] | None = None,
        on_extract_called: Callable[[int], None] | None = None,
    ) -> None:
        self.client = parallel_client
        self.on_verdicts_ready = on_verdicts_ready
        self.window_ms = window_ms
        self.session_topic = session_topic
        self.on_decisions_called = on_decisions_called
        self.on_extract_called = on_extract_called

        self._buckets: dict[str, list[tuple[DispatchedClaim, float]]] = {}
        self._timers: dict[str, asyncio.Task[None]] = {}
        self._inflight: set[asyncio.Task[None]] = set()
        self._recent_context: str = ""

    def update_context(self, recent_context: str) -> None:
        self._recent_context = recent_context

    async def submit(self, claim: DispatchedClaim, flush_immediately: bool = False) -> None:
        key = claim.entity_group.strip().lower() or "general"
        now = time.perf_counter()
        self._buckets.setdefault(key, []).append((claim, now))

        if flush_immediately or self.window_ms <= 0:
            timer = self._timers.pop(key, None)
            if timer and not timer.done():
                timer.cancel()
            await self._flush_key(key)
            return

        if key not in self._timers or self._timers[key].done():
            self._timers[key] = asyncio.create_task(self._delayed_flush(key))

    async def _delayed_flush(self, key: str) -> None:
        try:
            await asyncio.sleep(self.window_ms / 1000.0)
            await self._flush_key(key)
        except asyncio.CancelledError:
            return

    async def _flush_key(self, key: str) -> None:
        items = self._buckets.pop(key, [])
        self._timers.pop(key, None)
        if not items:
            return

        flush_time = time.perf_counter()
        batch: list[DispatchedClaim] = []
        for clm, enqueued_at in items:
            object.__setattr__(clm, "_coalesce_wait_ms", (flush_time - enqueued_at) * 1000.0)
            batch.append(clm)

        task = asyncio.create_task(self._execute_batch(batch))
        self._inflight.add(task)
        task.add_done_callback(self._inflight.discard)

    async def _execute_batch(self, batch: list[DispatchedClaim]) -> None:
        try:
            verdicts, citations = await self.client.verify_claim_batch(
                claims=batch,
                session_topic=self.session_topic,
                recent_context=self._recent_context,
                on_decisions_called=self.on_decisions_called,
                on_extract_called=self.on_extract_called,
            )
            await self.on_verdicts_ready(verdicts, citations)
        except Exception as exc:
            logger.error("Parallel verification batch failed: %s", exc)

    async def flush_ready_keys(self) -> None:
        """Flush all currently queued entity_group buckets immediately (e.g. at end_of_turn)."""
        for key, timer in list(self._timers.items()):
            if not timer.done():
                timer.cancel()
        self._timers.clear()
        for key in list(self._buckets.keys()):
            await self._flush_key(key)

    async def flush_all(self) -> None:
        for key, timer in list(self._timers.items()):
            if not timer.done():
                timer.cancel()
        self._timers.clear()

        for key in list(self._buckets.keys()):
            await self._flush_key(key)

        if self._inflight:
            await asyncio.gather(*list(self._inflight), return_exceptions=True)
