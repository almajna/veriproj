"""Closed-loop web-to-STT entity feedback controller (LRU keyterm registry + UpdateConfiguration emitter)."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from app.config import (
    FEEDBACK_BURST_ENTITY_COUNT,
    FEEDBACK_THROTTLE_MS,
    MAX_KEYTERM_CHARS,
    MAX_KEYTERMS,
    MAX_PROMPT_CHARS,
)
from app.models import (
    AAIUpdateConfigurationPayload,
    FeedbackUpdateDiff,
    ParallelCitation,
)

logger = logging.getLogger(__name__)

# Stop words and generic English / web boilerplate excluded from keyterms_prompt
STOPWORDS_AND_BOILERPLATE: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "done", "for", "from", "had", "has",
    "have", "having", "he", "her", "here", "hers", "him", "his", "how", "i",
    "if", "in", "into", "is", "it", "its", "just", "may", "me", "might", "more",
    "most", "must", "my", "new", "no", "nor", "not", "now", "of", "on", "once",
    "only", "or", "other", "our", "ours", "out", "over", "own", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "then", "there", "these", "they", "this", "those", "through", "to",
    "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would",
    "you", "your", "yours",
    # Generic financial / web / press boilerplate
    "about", "access", "account", "adjusted", "all", "also", "annual", "announcement",
    "announces", "april", "article", "august", "available", "based", "billion",
    "blog", "business", "call", "cash", "center", "chairman", "chief", "click",
    "cloud", "company", "compared", "conference", "contact", "content", "continue",
    "cookie", "cookies", "copyright", "corporate", "cost", "current", "customer",
    "customers", "data", "date", "day", "december", "details", "development",
    "director", "disclosure", "dividend", " docs", "document", "documentation",
    "dollar", "dollars", "download", "earnings", "executive", "expected", "february",
    "filing", "filings", "financial", "first", "fiscal", "form", "fourth", "free",
    "full", "future", " GAAP", "gaap", "general", "global", "growth", "guidance",
    "half", "head", "help", "high", "history", "home", "http", "https", "inc",
    "income", "increase", "increased", "index", "industry", "information",
    "investor", "investors", "january", "july", "june", "last", "latest", "learn",
    "legal", "limited", "link", "live", "login", "ltd", "main", "management",
    "march", "margin", "market", "markets", "media", "member", "million", "model",
    "models", "month", "months", "more", "national", "net", "news", "next",
    "non-gaap", "note", "notes", "november", "number", "october", "official",
    "officer", "operating", "operations", "overview", "page", "pages", "part",
    "partner", "percent", "percentage", "period", "platform", "policy", "post",
    "president", "press", "price", "pricing", "primary", "privacy", "product",
    "products", "program", "public", "quarter", "quarterly", "rate", "read",
    "record", "reference", "related", "release", "releases", "report", "reported",
    "reports", "research", "reserved", "resource", "resources", "result", "results",
    "revenue", "revenues", "review", "right", "rights", "risk", "sales", "search",
    "second", "sec", "section", "security", "see", "segment", "september", "server",
    "service", "services", "share", "shares", "sign", "site", "skip", "software",
    "solution", "solutions", "source", "sources", "statement", "statements", "stock",
    " subscribe", "summary", "support", "system", "systems", "table", "tax", "team",
    "technology", "term", "terms", "test", "third", "thousand", "time", "title",
    "today", "total", "trading", "trillion", "true", "type", "united", "update",
    "updated", "usa", "use", "user", "users", "value", "version", "video", "view",
    "website", "week", "well", "world", "www", "year", "years",
    # Common TitleCase words that are not domain entities on their own
    "press release", "financial results", "third quarter", "fourth quarter",
    "first quarter", "second quarter", "fiscal year", "investor relations",
    "united states", "privacy policy", "terms of service", "all rights reserved",
    "annual report", "chief executive", "executive officer", "read more",
    "year over year", "quarter over quarter", "form 10-k", "form 10-q", "form 8-k",
    "approval", "approves", "approved", "accelerated", "accelerated approval",
    "phase", "clinical", "trial", "trials", "study", "studies", "drug", "drugs",
    "drug name", "obesity", "weight", "loss", "therapy", "therapeutics", "treatment",
    "patients", "adults", "chronic", "management", "works", "stay", "kit",
    "biopharma", "healthcare", "discovery", "timeline", "status", "actual",
    "without", "pill", "conditionsearch", "lastupdatepostdate", "fda approves",
    "non diabetic", "food and drug", "drug administration", "exchange", "commission",
    # Ordinary English / headline / web-aggregator chrome words
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "ended", "gold", "kids", "mine", "road", "prod", "across", "slightly", "group",
    "updates", "mineral", "profile", "phone", "distribution", "audited", "workbook",
    "powerpoint", "slides", "wikipedia", "sharealike", "marketscreener", "zoominfo",
    "execatlas", "hotcopper", "sunsirs", "fastmarkets", "earningscall", "calculation",
    "formulas", "roundup", "origins", "falls", "locations", "headquarters",
}

PHARMA_OR_TECH_LOWER_STEM_RE = re.compile(
    r"^[a-z]{5,24}(?:tide|mab|nib|vir|tirom|cept|cel|sib|parib|ciclib|platin|flozin|gliptin|lukast|statin|zumab|ximab|umab)$"
)

# Ticker symbol pattern: e.g. (NASDAQ: NVDA), (NYSE: LLY), $NVDA, NVDA
EXCHANGE_TICKER_RE = re.compile(
    r"\b(?:NASDAQ|NYSE|AMEX|LSE|TSX|HKEX)\s*:\s*([A-Z]{1,5})\b|\$([A-Z]{2,5})\b"
)
# Alphanumeric technical / drug / chip / model / trial codes: H100, H200, GB200, CoWoS-L, HBM3e, GLP-1, SURMOUNT-1
ALPHANUM_CODE_RE = re.compile(
    r"\b(?:[A-Z]{1,12}[-]?[0-9]{1,4}[A-Za-z0-9.\-]{0,8}|[A-Z][a-z]+[A-Z][A-Za-z0-9\-]*)\b"
)
# Uppercase acronyms (2-6 letters): TSMC, ASML, CUDA, NVDA, FDA, SEC, HIPAA, MRNA
ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
# Multi-word or single TitleCase proper nouns (up to 3 words): Jensen Huang, Colette Kress, Eli Lilly, Blackwell
PROPER_NOUN_RE = re.compile(
    r"\b[A-Z][a-zA-Z0-9'.\-]{1,22}(?:\s+[A-Z][a-zA-Z0-9'.\-]{1,22}){0,2}\b"
)

GENERIC_ACRONYMS: set[str] = {
    "THE", "AND", "FOR", "ARE", "NOT", "YOU", "ALL", "NEW", "NOW", "OUT", "OUR",
    "PDF", "URL", "API", "FAQ", "CEO", "CFO", "CTO", "COO", "EVP", "SVP", "USA",
    "US", "UK", "EU", "FY", "AI", "IR", "VP", "HR", "PR", "IT", "TV", "PC",
    "Q1", "Q2", "Q3", "Q4", "1Q", "2Q", "3Q", "4Q", "H1", "H2", "1H", "2H",
    "USD", "EUR", "GBP", "RMB", "JPY", "AUD", "INC", "LLC", "LTD", "PLC", "CORP",
    "YOY", "QOQ", "EPS", "IFRS", "GAAP", "HTML", "HTTP", "HTTPS", "JSON", "REST",
    "TRUE", "FALSE", "NULL", "NYSE", "AMEX", "HKEX", "IOT",
    "JAN", "FEB", "MAR", "APR", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
    "MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN", "EST", "PST", "UTC", "GMT",
}

# Fiscal quarter/year shorthand, currency figures, & filing exhibit codes blocked even though they contain digits
BLOCKED_SHORT_ALPHANUM_RE = re.compile(
    r"^(?:"
    r"(?:Q[1-4]|[1-4]Q)(?:[-/\s]?(?:FY)?\d{2,4})?"
    r"|(?:FY|CY)[-/\s]?\d{0,4}"
    r"|(?:H[12]|[12]H)(?:[-/\s]?(?:FY)?20\d{2})?"
    r"|\d{1,2}M[-/\s]?\d{0,4}"
    r"|EX-\d+(?:\.\d+)?"
    r"|(?:10|20|40|6|8)-[KQF]"
    r"|(?:USD|EUR|GBP|RMB|CNY|JPY|AUD|CAD|CHF|HKD|INR|RUB|ARS|BRL|ZAR|KRW|R)[-/\s]?\d[\d.,]*[A-Za-z]?"
    r")$",
    re.IGNORECASE,
)


@dataclass
class KeytermEntry:
    term: str
    normalized: str
    frequency: int
    last_seen_seq: int
    priority_boost: float = 0.0

    def score(self, current_seq: int) -> float:
        recency = self.last_seen_seq / max(1, current_seq)
        return (self.frequency * 4.0) + (recency * 10.0) + self.priority_boost


def is_valid_keyterm(raw: str) -> str | None:
    """Validate and clean a candidate keyterm under AssemblyAI v3 guardrails."""
    if not raw:
        return None
    cleaned = re.sub(r"\s+", " ", raw.strip(" \t\r\n.,;:!?\"'()[]{}<>|/\\"))
    if not cleaned or len(cleaned) < 3:
        return None
    if len(cleaned) > MAX_KEYTERM_CHARS:
        return None
    low = cleaned.lower()
    if low in STOPWORDS_AND_BOILERPLATE:
        return None
    if cleaned.upper() in GENERIC_ACRONYMS:
        return None
    if BLOCKED_SHORT_ALPHANUM_RE.match(cleaned):
        return None
    # Reject pure numbers, percentages, dollar figures, dates
    if re.fullmatch(r"[\d$€£¥%,.\-+/xX\s]+", cleaned):
        return None
    if low.startswith(("http://", "https://", "www.")):
        return None
    words = cleaned.split()
    # Block any single-token all-caps (or 3-char multi-cap like IoT) acronym under 4 letters unless paired with a number (e.g. GLP-1, H100)
    if len(words) == 1:
        alpha_chars = [c for c in cleaned if c.isalpha()]
        has_digit = any(c.isdigit() for c in cleaned)
        upper_cnt = sum(1 for c in alpha_chars if c.isupper())
        if alpha_chars and not has_digit and len(alpha_chars) < 4:
            if upper_cnt == len(alpha_chars) or upper_cnt >= 2:
                return None
    # Single word that is purely lowercase common text -> reject unless hyphenated or pharmaceutical/biotech INN stem
    if len(words) == 1 and cleaned.islower() and "-" not in cleaned:
        if not PHARMA_OR_TECH_LOWER_STEM_RE.match(cleaned):
            return None
    # Reject CamelCase URL query parameter artifacts like ConditionSearch or LastUpdatePostDate
    if len(words) == 1 and re.search(r"(?:Search|Date|Update|Page|View|List|Post|Item|Index)$", cleaned):
        return None
    # Reject multi-word phrases if every word is a stopword/boilerplate
    if all(w.lower() in STOPWORDS_AND_BOILERPLATE for w in words):
        return None
    # Trim leading/trailing stopwords or blocked short tokens on multi-word spans
    while len(words) > 1 and (
        words[0].lower() in STOPWORDS_AND_BOILERPLATE
        or words[0].upper() in GENERIC_ACRONYMS
        or BLOCKED_SHORT_ALPHANUM_RE.match(words[0])
    ):
        words = words[1:]
    while len(words) > 1 and (
        words[-1].lower() in STOPWORDS_AND_BOILERPLATE
        or words[-1].upper() in GENERIC_ACRONYMS
        or BLOCKED_SHORT_ALPHANUM_RE.match(words[-1])
    ):
        words = words[:-1]
    cleaned = " ".join(words)
    if len(cleaned) < 3 or len(cleaned) > MAX_KEYTERM_CHARS:
        return None
    if cleaned.lower() in STOPWORDS_AND_BOILERPLATE or cleaned.upper() in GENERIC_ACRONYMS:
        return None
    if BLOCKED_SHORT_ALPHANUM_RE.match(cleaned):
        return None
    # Re-apply single-token <4-letter all-caps acronym check after trimming
    if " " not in cleaned:
        alpha_chars2 = [c for c in cleaned if c.isalpha()]
        has_digit2 = any(c.isdigit() for c in cleaned)
        if alpha_chars2 and all(c.isupper() for c in alpha_chars2) and not has_digit2 and len(alpha_chars2) < 4:
            return None
    return cleaned


def extract_entities_from_citations(
    citations: list[ParallelCitation],
    seed_entities: list[str] | None = None,
    max_candidates: int = 25,
) -> list[tuple[str, float]]:
    """
    Extract high-signal domain entities (tickers, product/drug/chip codes, executive names,
    proper nouns) from Parallel citations, returning (term, priority_boost) pairs.
    """
    scored: dict[str, tuple[str, float]] = {}

    def _add(raw_term: str, boost: float) -> None:
        valid = is_valid_keyterm(raw_term)
        if not valid:
            return
        norm = valid.lower()
        prev = scored.get(norm)
        if prev is None or boost > prev[1]:
            scored[norm] = (valid, boost)
        else:
            scored[norm] = (prev[0], prev[1] + 0.5)

    for seed in seed_entities or []:
        _add(seed, 6.0)

    for cit in citations:
        # 1. Domain brand signal from URL hostname (e.g. nvidianews.nvidia.com -> nvidia is lowercase, skip unless capitalized in title)
        texts: list[tuple[str, float]] = []
        if cit.title:
            texts.append((cit.title, 4.5))
        for ex in cit.excerpts[:3]:
            texts.append((ex[:1200], 2.5))

        for blob, base_boost in texts:
            # Exchange tickers: highest priority
            for m in EXCHANGE_TICKER_RE.finditer(blob):
                ticker = m.group(1) or m.group(2)
                if ticker:
                    _add(ticker, base_boost + 5.0)

            # Alphanumeric / CamelCase product, chip, model, and drug identifiers
            for m in ALPHANUM_CODE_RE.finditer(blob):
                _add(m.group(0), base_boost + 4.0)

            # Domain acronyms
            for m in ACRONYM_RE.finditer(blob):
                acr = m.group(0)
                if acr not in GENERIC_ACRONYMS:
                    _add(acr, base_boost + 2.5)

            # Proper nouns / executive names / brand names
            for m in PROPER_NOUN_RE.finditer(blob):
                phrase = m.group(0)
                word_cnt = len(phrase.split())
                if word_cnt > 2:
                    continue
                extra = 3.0 if word_cnt == 2 else 1.0
                _add(phrase, base_boost + extra)

            # Pharmaceutical INN generic names (often lowercase in scientific/FDA excerpts, e.g. tirzepatide, pembrolizumab, resmetirom)
            for lw in re.findall(r"\b[a-z]{6,24}\b", blob):
                if PHARMA_OR_TECH_LOWER_STEM_RE.match(lw):
                    _add(lw, base_boost + 4.5)

    ranked = sorted(scored.values(), key=lambda item: item[1], reverse=True)
    return ranked[: min(max_candidates, 10)]


class EntityFeedbackController:
    """
    Maintains bounded LRU + frequency weighted keyterms registry (<=100 terms, <=50 chars),
    synthesizes contextual prompt (<=1750 chars), and throttles UpdateConfiguration frames
    to at most 1 per 5s OR sooner once >=3 new entities are queued.
    """

    def __init__(
        self,
        max_terms: int = MAX_KEYTERMS,
        max_term_chars: int = MAX_KEYTERM_CHARS,
        cooldown_ms: int = FEEDBACK_THROTTLE_MS,
        burst_entity_threshold: int = FEEDBACK_BURST_ENTITY_COUNT,
        session_topic: str = "",
        dynamic_enabled: bool = True,
        on_send_update: Callable[[AAIUpdateConfigurationPayload], Awaitable[None]] | None = None,
    ) -> None:
        self.max_terms = min(max_terms, MAX_KEYTERMS)
        self.max_term_chars = min(max_term_chars, MAX_KEYTERM_CHARS)
        self.cooldown_ms = cooldown_ms
        self.burst_entity_threshold = burst_entity_threshold
        self.session_topic = session_topic.strip()
        self.dynamic_enabled = dynamic_enabled
        self.on_send_update = on_send_update

        self._registry: dict[str, KeytermEntry] = {}
        self._seq: int = 0
        self._last_emit_ms: int | None = None
        self._pending_added: dict[str, str] = {}   # norm -> display term
        self._pending_evicted: dict[str, str] = {} # norm -> display term
        self._history: list[FeedbackUpdateDiff] = []

    @property
    def active_keyterms(self) -> list[str]:
        """Returns current keyterms ordered by composite recency+frequency score descending."""
        entries = sorted(
            self._registry.values(),
            key=lambda e: e.score(self._seq),
            reverse=True,
        )
        return [e.term for e in entries[: self.max_terms]]

    @property
    def history(self) -> list[FeedbackUpdateDiff]:
        return list(self._history)

    @property
    def pending_new_count(self) -> int:
        return len(self._pending_added)

    def set_dynamic_enabled(self, enabled: bool) -> None:
        self.dynamic_enabled = enabled

    def set_topic(self, topic: str) -> None:
        self.session_topic = topic.strip()

    def reset(self) -> None:
        self._registry.clear()
        self._seq = 0
        self._last_emit_ms = None
        self._pending_added.clear()
        self._pending_evicted.clear()
        self._history.clear()

    async def seed_topic_context(
        self,
        topic_context: str,
        now_ms: int | None = None,
    ) -> FeedbackUpdateDiff | None:
        """
        Seed session_topic + initial keyterms/prompt immediately at session start (t=0)
        from the captured browser tab title or Watching input pill.
        """
        cleaned_topic = topic_context.strip()
        self.session_topic = cleaned_topic
        if not cleaned_topic:
            return None

        synthetic_cit = ParallelCitation(
            url="https://context.local/watching",
            title=cleaned_topic,
            excerpts=[cleaned_topic],
        )
        extracted = extract_entities_from_citations([synthetic_cit], seed_entities=[cleaned_topic])
        # Also seed clean capitalized words >= 4 chars from topic title (e.g., "Netflix")
        for tok in re.findall(r"\b[A-Z][A-Za-z0-9.\-]{3,24}\b", cleaned_topic):
            extracted.append((tok, 7.0))

        self.ingest_entities(extracted, now_ms=now_ms)
        if self._pending_added:
            return await self.maybe_flush(now_ms=now_ms, force=True)

        # Even if topic had no extra keyterms, still push contextual prompt at t=0
        ts = now_ms if now_ms is not None else int(time.time() * 1000)
        prompt = self.build_contextual_prompt()
        if prompt and self.dynamic_enabled and self.on_send_update is not None:
            await self.on_send_update(
                AAIUpdateConfigurationPayload(
                    prompt=prompt,
                    keyterms_prompt=self.active_keyterms,
                )
            )
        return FeedbackUpdateDiff(
            added_terms=[],
            evicted_terms=[],
            active_keyterms=self.active_keyterms,
            updated_prompt=prompt,
            trigger_reason="topic_context_t0",
            sent_to_stt=bool(prompt and self.dynamic_enabled),
            timestamp_ms=ts,
        )

    def build_contextual_prompt(self) -> str:
        """
        Constructs a plain descriptive 1-2 sentence contextual prompt (<=1750 chars)
        per AssemblyAI Streaming v3 Prompting guidelines (no formatting commands).
        """
        top_terms = self.active_keyterms[:12]
        if self.session_topic and top_terms:
            prompt = (
                f"English-language corporate earnings call about {self.session_topic}. "
                f"Key organizations, people, tickers, and technical terms discussed include "
                f"{', '.join(top_terms)}."
            )
        elif top_terms:
            prompt = (
                f"English-language technical and financial discussion referencing "
                f"{', '.join(top_terms)}."
            )
        elif self.session_topic:
            prompt = f"English-language corporate earnings call about {self.session_topic}."
        else:
            prompt = ""

        if len(prompt) > MAX_PROMPT_CHARS:
            prompt = prompt[: MAX_PROMPT_CHARS - 1].rsplit(" ", 1)[0] + "."
        return prompt

    def ingest_entities(
        self,
        candidates: list[str] | list[tuple[str, float]],
        now_ms: int | None = None,
    ) -> list[str]:
        """
        Validates, deduplicates, and inserts/refreshes entities in the bounded LRU registry.
        Returns the list of newly added terms in this batch.
        """
        newly_added: list[str] = []
        for item in candidates:
            if isinstance(item, tuple):
                raw_term, boost = item
            else:
                raw_term, boost = item, 2.0

            valid = is_valid_keyterm(raw_term)
            if valid is None or len(valid) > self.max_term_chars:
                continue

            norm = valid.lower()
            self._seq += 1

            if norm in self._registry:
                existing = self._registry[norm]
                existing.frequency += 1
                existing.last_seen_seq = self._seq
                existing.priority_boost = max(existing.priority_boost, boost)
                # Prefer mixed/uppercase canonical form over all-lowercase if upgraded
                if existing.term.islower() and not valid.islower():
                    existing.term = valid
                continue

            # Capacity check: evict lowest weighted LRU+frequency entry if at max_terms
            if len(self._registry) >= self.max_terms:
                victim_norm, victim_entry = min(
                    self._registry.items(),
                    key=lambda kv: (kv[1].score(self._seq), kv[1].last_seen_seq),
                )
                del self._registry[victim_norm]
                if victim_norm in self._pending_added:
                    del self._pending_added[victim_norm]
                else:
                    self._pending_evicted[victim_norm] = victim_entry.term

            entry = KeytermEntry(
                term=valid,
                normalized=norm,
                frequency=1,
                last_seen_seq=self._seq,
                priority_boost=boost,
            )
            self._registry[norm] = entry
            self._pending_added[norm] = valid
            self._pending_evicted.pop(norm, None)
            newly_added.append(valid)

        return newly_added

    def should_flush(self, now_ms: int | None = None) -> tuple[bool, str]:
        if not self._pending_added:
            return False, "no_new_entities"

        ts = now_ms if now_ms is not None else int(time.time() * 1000)

        # Burst override: >= 3 new entities queued triggers immediate update even inside cooldown
        if len(self._pending_added) >= self.burst_entity_threshold:
            return True, f"burst_{len(self._pending_added)}_entities"

        # First-ever update in session or cooldown elapsed
        if self._last_emit_ms is None:
            return True, "initial_injection"
        if (ts - self._last_emit_ms) >= self.cooldown_ms:
            return True, "cooldown_elapsed"

        return False, "throttled_cooldown"

    async def maybe_flush(
        self,
        now_ms: int | None = None,
        force: bool = False,
    ) -> FeedbackUpdateDiff | None:
        ts = now_ms if now_ms is not None else int(time.time() * 1000)
        if force and self._pending_added:
            ready, reason = True, "forced_flush"
        else:
            ready, reason = self.should_flush(now_ms=ts)

        if not ready:
            return None

        keyterms = self.active_keyterms
        assert len(keyterms) <= MAX_KEYTERMS
        assert all(len(t) <= MAX_KEYTERM_CHARS for t in keyterms)

        prompt = self.build_contextual_prompt()
        added = list(self._pending_added.values())
        evicted = list(self._pending_evicted.values())

        self._pending_added.clear()
        self._pending_evicted.clear()
        self._last_emit_ms = ts

        sent_to_stt = False
        if self.dynamic_enabled and self.on_send_update is not None:
            payload = AAIUpdateConfigurationPayload(
                prompt=prompt if prompt else None,
                keyterms_prompt=keyterms,
            )
            await self.on_send_update(payload)
            sent_to_stt = True
        elif self.dynamic_enabled and self.on_send_update is None:
            sent_to_stt = True

        diff = FeedbackUpdateDiff(
            added_terms=added,
            evicted_terms=evicted,
            active_keyterms=keyterms,
            updated_prompt=prompt,
            trigger_reason=reason,
            sent_to_stt=sent_to_stt and self.dynamic_enabled,
            timestamp_ms=ts,
        )
        self._history.append(diff)
        logger.info(
            "Feedback UpdateConfiguration diff (%s): +%d/-%d terms (active=%d, sent=%s)",
            reason,
            len(added),
            len(evicted),
            len(keyterms),
            diff.sent_to_stt,
        )
        return diff

    async def process_citations(
        self,
        citations: list[ParallelCitation],
        seed_entities: list[str] | None = None,
        now_ms: int | None = None,
    ) -> tuple[list[str], FeedbackUpdateDiff | None]:
        """End-to-end helper: extract entities from citations -> ingest -> maybe emit UpdateConfiguration."""
        extracted = extract_entities_from_citations(citations, seed_entities=seed_entities)
        added = self.ingest_entities(extracted, now_ms=now_ms)
        diff = await self.maybe_flush(now_ms=now_ms)
        return added, diff

    def match_boosted_terms(self, transcript: str) -> list[str]:
        """Return active keyterms that appear in the given transcript turn (for cyan HUD badges)."""
        if not transcript or not self._registry:
            return []
        matched: list[str] = []
        for term in self.active_keyterms:
            pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE)
            if pattern.search(transcript):
                matched.append(term)
        return matched
