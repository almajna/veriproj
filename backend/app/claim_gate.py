"""Speculative Claim Gate (local_mlx | openai_compatible | heuristic) + Fingerprint Deduplicator."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import httpx

from app.config import DEDUP_JACCARD_THRESHOLD, Settings, get_settings
from app.models import ClaimGateOutput, ClaimType, DispatchedClaim, ExtractedClaim

logger = logging.getLogger(__name__)

# Patterns indicating subjective opinions, forward-looking predictions, hedging, or filler
OPINION_OR_PREDICTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"^\s*(?:i\s+think|i\s+believe|in\s+my\s+opinion|we\s+believe|we\s+think|honestly|frankly|"
        r"i\s+feel\s+like|it\s+seems\s+like|personally|if\s+you\s+ask\s+me)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:will\s+likely|could\s+potentially|might\s+reach|may\s+reach|hope\s+to|hoping\s+to|"
        r"expect\s+to|expects\s+to|projected\s+to|aiming\s+to|plan\s+to\s+reach|going\s+to\s+transform|"
        r"someday|in\s+the\s+future|next\s+decade)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:is\s+the\s+best|most\s+exciting|most\s+innovative|incredible\s+opportunity|"
        r"amazing\s+team|world[- ]class\s+culture|super\s+excited|thrilled\s+to\s+be\s+here|"
        r"better\s+than\s+any\s+previous|best\s+ever|feels\s+like|looks\s+like|kind\s+of|"
        r"sort\s+of|pretty\s+much|probably|honestly\s+think)\b",
        re.IGNORECASE,
    ),
]

FILLER_LEAD_RE = re.compile(
    r"^(?:\s*(?:um+|uh+|so|like|well|get|i\s+mean|you\s+know|actually|basically|right|"
    r"and|but|yeah|yes|okay|ok|look|listen|now|hey|and\s+so)[,\s]+)+",
    re.IGNORECASE,
)

ATTRIBUTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\baccording\s+to\s+([A-Z0-9][A-Za-z0-9.&'\-]*(?:\s+[A-Z0-9][A-Za-z0-9.&'\-]*){0,2})", re.IGNORECASE),
    re.compile(r"\breported\s+by\s+([A-Z0-9][A-Za-z0-9.&'\-]*(?:\s+[A-Z0-9][A-Za-z0-9.&'\-]*){0,2})", re.IGNORECASE),
    re.compile(r"\b([A-Z0-9][A-Za-z0-9.&'\-]*(?:\s+[A-Z0-9][A-Za-z0-9.&'\-]*){0,1})\s+(?:claims|claimed|says|said|states|stated)\b"),
    re.compile(r"\bon\s+(?:their|its)\s+(?:website|blog|press\s+release)\b", re.IGNORECASE),
]


def detect_attributed_source(text: str, entity_group: str = "") -> str | None:
    """Detect quotation/attribution phrases ('according to...', 'X claims...', 'on their website')."""
    if not text:
        return None
    for pat in ATTRIBUTION_PATTERNS:
        m = pat.search(text)
        if m:
            if m.lastindex and m.group(1):
                cand = m.group(1).strip(" .,;:'\"")
                if cand.lower() not in {"it", "they", "we", "he", "she", "the", "a"}:
                    return cand
            elif entity_group and entity_group != "General":
                return entity_group
            else:
                return "first-party website"
    return None

# Numeric & financial patterns
NUMERIC_SIGNAL_RE = re.compile(
    r"(?:\$\s?\d+(?:[.,]\d+)?(?:\s*(?:trillion|billion|million|thousand|[TBMKtbmk])\b)?|"
    r"\b\d+(?:[.,]\d+)?\s*(?:%|(?:percent|percentage\s+points|basis\s+points|bps|x|times)\b)|"
    r"\b\d+(?:[.,]\d+)?\s*(?:trillion|billion|million|thousand|gigabytes|GB|terabytes|TB|"
    r"megawatts|MW|gigawatts|GW|nanometers|nm|parameters|tokens|GPUs|chips|patients|users|"
    r"subscribers|employees|countries|stores|vehicles|aircraft|mg|milligrams)\b)",
    re.IGNORECASE,
)

DATE_MILESTONE_RE = re.compile(
    r"\b(?:founded|launched|acquired|approved|released|announced|opened|ipo'd|went\s+public|"
    r"completed|signed|closed|shipped|introduced)\b.*?\b(?:in\s+(?:19|20)\d{2}|"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+(?:19|20)\d{2}|"
    r"Q[1-4]\s+(?:FY)?(?:19|20)?\d{2})\b",
    re.IGNORECASE,
)

CORPORATE_EVENT_RE = re.compile(
    r"\b(?:acquired|merged\s+with|headquartered\s+in|co-founded|appointed|partnered\s+with|"
    r"listed\s+on\s+(?:the\s+)?(?:NASDAQ|NYSE)|received\s+FDA\s+approval|filed\s+(?:its|a)\s+10-[KQ])\b",
    re.IGNORECASE,
)

PRODUCT_SPEC_RE = re.compile(
    r"\b(?:built\s+on|manufactured\s+on|uses\s+TSMC|uses\s+CoWoS|features\s+HBM\d[a-z]?|"
    r"supports\s+\d+|dual[- ]agonist|triple[- ]agonist|context\s+window|open[- ]weights|"
    r"licensed\s+under\s+(?:Apache|MIT))\b",
    re.IGNORECASE,
)

# Number normalization for deduplicator
NUMBER_TOKEN_RE = re.compile(
    r"(?P<curr>\$)?\s*(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(?P<unit>%|(?:percent|bps|basis\s+points|trillion|billion|million|thousand|tb|gb|mw|gw|nm|b|m|k|t|x)\b)?",
    re.IGNORECASE,
)

WORD_NUMBER_MAP: dict[str, str] = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100",
}

DEDUP_STOPWORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "had", "has", "have", "in", "into", "is", "it", "its", "of", "on", "or",
    "our", "over", "that", "the", "their", "this", "to", "up", "was", "we",
    "were", "with", "approximately", "about", "around", "roughly", "nearly",
    "almost", "than", "more", "year", "quarter", "most", "recent", "total",
}

UNIT_CANONICAL: dict[str, str] = {
    "percent": "%",
    "%": "%",
    "basis points": "bps",
    "bps": "bps",
    "trillion": "t",
    "t": "t",
    "billion": "b",
    "b": "b",
    "million": "m",
    "m": "m",
    "thousand": "k",
    "k": "k",
    "gigabytes": "gb",
    "gb": "gb",
    "terabytes": "tb",
    "tb": "tb",
    "nanometers": "nm",
    "nm": "nm",
    "x": "x",
    "times": "x",
}

PRONOUN_SUBJECT_RE = re.compile(r"^\s*(?:We|Our|They|Their|It|Its|The\s+company)\b", re.IGNORECASE)

PRODUCT_MODEL_RE = re.compile(
    r"\b(?:(?:GeForce\s+)?(?:RTX|GTX)\s?\d{3,4}(?:\s?(?:Ti|SUPER))?|"
    r"Radeon\s+RX\s?\d{3,4}(?:\s?XT[X]?)?|DLSS\s?\d(?:\.\d)?|"
    r"Core\s+Ultra\s?\d|Ryzen\s?\d(?:\s?\d{3,4}X3D?)?|"
    r"(?:H100|H200|B100|B200|GB200|GH200|MI300X|MI325X|Blackwell|Hopper|Grace\s+Hopper)|"
    r"iPhone\s?\d{1,2}(?:\s?(?:Pro|Max|Plus))*|SURMOUNT-\d|GLP-1)\b",
    re.IGNORECASE,
)

KNOWN_PRIMARY_COMPANIES: set[str] = {
    "nvidia", "amd", "intel", "apple", "microsoft", "google", "alphabet", "meta",
    "amazon", "tesla", "netflix", "eli lilly", "openai", "anthropic", "tsmc",
    "asml", "qualcomm", "broadcom", "softbank", "arm", "qudian", "polyus",
    "loma negra", "arqit", "arqit quantum", "gold road", "tdk",
}

MODEL_SKU_TOKEN_RE = re.compile(
    r"\b(?:5090|5080|5070|5060|4095|4090|4080|4070|3090|h100|h200|b200|gb200|mi300x|dlss\s?\d|zepbound|tirzepatide)\b",
    re.IGNORECASE,
)

GENERIC_TOPIC_LABEL_RE = re.compile(
    r"^(?:tab(?:\s*audio)?|chrome\s*tab(?:\s*audio)?|system(?:\s*audio)?|"
    r"audio(?:\s*output|\s*input|\s*capture)?|screen(?:\s*\d+)?|entire\s*screen|"
    r"display(?:\s*\d+)?|monitor(?:\s*\d+)?|window(?:\s*\d+)?|browser(?:\s*tab)?|"
    r"google\s*chrome|chrome|chromium|mozilla\s*firefox|firefox|safari|microsoft\s*edge|"
    r"edge|brave|arc|desktop|default|live\s*stream|financial\s*earnings.*|"
    r"corporate\s*earnings.*|live\s*conversation.*)$",
    re.IGNORECASE,
)

STAGE_BANTER_CLAUSE_RE = re.compile(
    r"^(?:and\s+)?(?:here(?:'s|\s+is)\s+the\s+whole\s+family|here\s+it\s+is|"
    r"take\s+a\s+look(?:\s+at\s+this)?|look\s+at\s+that|ladies\s+and\s+gentlemen|"
    r"thank\s+you(?:\s+very\s+much)?|let\s+me\s+show\s+you|isn't\s+that\s+amazing)\b.*$",
    re.IGNORECASE,
)

BARE_PRICE_FRAGMENT_RE = re.compile(
    r"^(?:starting\s+at|priced\s+at|for\s+just|at\s+just|just|only|at|for)?\s*"
    r"(?P<price>\$\s?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:billion|million|thousand))?)"
    r"(?:\s*(?:dollars|usd|msrp|today|starting\s+price))?$",
    re.IGNORECASE,
)

CLAUSE_BOUNDARY_RE = re.compile(
    r"(?:[,.;:—–]|\b(?:and|but|while|whereas|which|because|so|compared\s+to|versus|vs\.?)\b)",
    re.IGNORECASE,
)

ENTITY_CANDIDATE_RE = re.compile(
    r"\b(?:[A-Z]{2,6}(?:\s+\d{3,4}(?:\s+(?:Ti|SUPER))?)?|[A-Z][a-zA-Z0-9.\-']+(?:\s+[A-Z0-9][a-zA-Z0-9.\-']+){0,2})\b"
)
NON_ENTITY_LEAD_WORDS: set[str] = {
    "In", "On", "At", "During", "For", "With", "From", "By", "Over", "Under",
    "Today", "Yesterday", "Last", "This", "Next", "First", "Second", "Third",
    "Fourth", "Record", "Total", "Revenue", "Data", "Center", "Gross", "Operating",
    "Net", "Income", "Quarter", "Fiscal", "Year", "Users", "Customers", "Patients",
    "Phase", "Trial", "Study", "Our", "We", "They", "Their", "It", "Its", "The",
    "And", "But", "However", "Meanwhile", "According", "Welcome", "Hello", "Thank",
    "Here", "Starting", "Twice", "Double", "Meet", "Introducing", "Whole", "Family",
}

# Geographic regions and generic accounting terms that should NOT override an active topic_context subject
NON_SUBJECT_REGIONS_AND_METRICS: set[str] = {
    "us", "u.s.", "uk", "eu", "usa", "canada", "us and canada", "north america",
    "latin america", "south america", "europe", "asia", "apac", "emea", "latam",
    "ucan", "china", "japan", "india", "australia", "germany", "france", "brazil",
    "gaap", "non-gaap", "ifrs", "ebitda", "adjusted ebitda", "free cash flow",
    "operating margin", "gross margin", "net sales", "operating income",
    "tab audio", "system audio", "chrome", "browser", "screen", "window",
}

DEDUP_NUMBER_WINDOW_SEC: float = 45.0
DEDUP_ENTITY_WINDOW_SEC: float = 45.0

PARTIAL_VERIFIABLE_SIGNAL_RE = re.compile(
    r"(?:\$\s?\d|\b\d+(?:[.,]\d+)?\s*(?:%|percent|bps|trillion|billion|million|thousand|x|times)\b|"
    r"\b(?:19|20)\d{2}\b|\b\d+(?:[.,]\d+)?\b)",
    re.IGNORECASE,
)


def is_generic_topic_label(topic: str) -> bool:
    cleaned = topic.strip()
    if not cleaned:
        return True
    if cleaned.lower().startswith(("web-contents-media-stream", "screen:", "window:", "tab-audio")):
        return True
    if GENERIC_TOPIC_LABEL_RE.match(cleaned):
        return True
    if re.search(r"\b(?:tab\s+audio|system\s+audio)\b", cleaned, re.IGNORECASE) and len(cleaned.split()) <= 4:
        return True
    return False


def _extract_subject_from_topic(session_topic: str) -> str:
    """Extract primary company/subject from a clean tab title or Watching topic (e.g. 'Netflix Q4 2024 Earnings' -> 'Netflix')."""
    cleaned = session_topic.strip()
    if is_generic_topic_label(cleaned):
        return ""
    # Strip trailing quarter/earnings boilerplate to isolate the subject name
    head = re.split(
        r"\s+(?:Q[1-4]\b|[1-4]Q\b|FY\s?\d{2,4}\b|(?:19|20)\d{2}\b|earnings\b|quarterly\b|"
        r"financial\b|conference\b|keynote\b|interview\b|call\b|webcast\b|results\b|–|—|\||:|-)",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" ,.-:")
    if 2 <= len(head) <= 42 and head.lower() not in NON_SUBJECT_REGIONS_AND_METRICS and not is_generic_topic_label(head):
        return head
    first_part = cleaned.split(",")[0].strip()[:40]
    return "" if is_generic_topic_label(first_part) else first_part


def _extract_context_entities_and_products(turns: list[str]) -> tuple[list[str], list[str]]:
    """Return (company_or_proper_entities, product_models) discovered across recent turns."""
    orgs: list[str] = []
    products: list[str] = []
    for t in turns:
        if not t:
            continue
        for pm in PRODUCT_MODEL_RE.finditer(t):
            prod = re.sub(r"\s+", " ", pm.group(0).strip())
            if prod and prod not in products:
                products.append(prod)
        for m in ENTITY_CANDIDATE_RE.finditer(t):
            cand = m.group(0).replace("'s", "").strip()
            words = [w for w in cand.split() if w not in NON_ENTITY_LEAD_WORDS]
            joined = " ".join(words).strip()
            if (
                len(joined) >= 2
                and not joined.startswith("Q")
                and joined.lower() not in NON_SUBJECT_REGIONS_AND_METRICS
                and not is_generic_topic_label(joined)
            ):
                if PRODUCT_MODEL_RE.fullmatch(joined):
                    if joined not in products:
                        products.append(joined)
                elif not joined[0].isdigit() and joined not in orgs:
                    orgs.append(joined)
    # Infer NVIDIA automatically if GeForce / RTX / DLSS / Blackwell is mentioned without explicit company
    joined_all = " ".join(turns)
    if re.search(r"\b(?:GeForce|RTX\s?\d{3,4}|DLSS|Blackwell)\b", joined_all, re.IGNORECASE):
        if not any(o.upper() == "NVIDIA" for o in orgs):
            orgs.insert(0, "NVIDIA")
    return orgs, products


def infer_active_subject_from_turns(turns: list[str]) -> str:
    """
    When topic_context is empty, infer the active subject from entities in the last 3 turns
    (e.g., 'NVIDIA', 'RTX 5070', 'RTX 5090').
    """
    orgs, products = _extract_context_entities_and_products(turns[-4:])
    for o in reversed(orgs):
        if o.lower() in KNOWN_PRIMARY_COMPANIES:
            return o
    if orgs:
        return orgs[-1]
    if products:
        return products[-1]
    return ""


def partial_has_verifiable_signal(transcript: str) -> bool:
    """
    True when a partial STT turn has >= 12 words, contains a clause boundary
    (comma/period/conjunction) so half-spoken numbers aren't sent prematurely,
    AND contains a verifiable number, percentage, dollar amount, date, or proper noun.
    """
    if not transcript:
        return False
    words = transcript.strip().split()
    if len(words) < 12:
        return False
    # Require a clause boundary after the opening words so mid-number partials wait
    tail_after_lead = " ".join(words[3:])
    if not CLAUSE_BOUNDARY_RE.search(tail_after_lead):
        return False
    prepped = _replace_simple_spoken_numbers(transcript)
    if PARTIAL_VERIFIABLE_SIGNAL_RE.search(prepped):
        return True
    if DATE_MILESTONE_RE.search(transcript) or CORPORATE_EVENT_RE.search(transcript):
        return True
    tail_text = " ".join(words[1:])
    for m in ENTITY_CANDIDATE_RE.finditer(tail_text):
        cand = m.group(0).strip("'s ")
        cwords = [w for w in cand.split() if w not in NON_ENTITY_LEAD_WORDS]
        joined = " ".join(cwords).strip()
        if len(joined) >= 3 and joined.lower() not in NON_SUBJECT_REGIONS_AND_METRICS:
            return True
    return False


def _replace_simple_spoken_numbers(text: str) -> str:
    """Convert simple spoken numbers & multipliers (e.g. 'twelve percent' -> '12 percent', 'twice' -> '2 times')."""
    s = re.sub(r"\btwice\b", "2 times", text, flags=re.IGNORECASE)
    s = re.sub(r"\bdouble\s+the\b", "2 times the", s, flags=re.IGNORECASE)
    s = re.sub(r"\btriple\s+the\b", "3 times the", s, flags=re.IGNORECASE)
    tokens = s.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        clean = tokens[i].lower().strip(".,;:!?")
        if clean in WORD_NUMBER_MAP:
            val = int(WORD_NUMBER_MAP[clean])
            # Handle compound like "twenty four" or "one hundred twelve"
            j = i + 1
            while j < len(tokens):
                nxt = tokens[j].lower().strip(".,;:!?")
                if nxt == "and":
                    j += 1
                    continue
                if nxt == "hundred":
                    val = max(1, val) * 100
                    j += 1
                elif nxt in WORD_NUMBER_MAP and int(WORD_NUMBER_MAP[nxt]) < 100:
                    val += int(WORD_NUMBER_MAP[nxt])
                    j += 1
                else:
                    break
            suffix = tokens[j - 1][len(tokens[j - 1].rstrip(".,;:!?")) :]
            out.append(f"{val}{suffix}")
            i = j
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


def extract_normalized_numbers(text: str) -> list[str]:
    """Extract canonicalized numbers (e.g. '$30.8 billion' -> '$30.8b', '112 percent' -> '112%')."""
    prepped = _replace_simple_spoken_numbers(text)
    nums: list[str] = []
    # Ignore quarter/year labels like Q3, FY25, 2024 when normalizing primary metric numbers?
    # Keep years too as numbers, or canonicalize Q1..Q4 separately so Q3 stays consistent.
    cleaned_for_nums = re.sub(r"\b(?:Q[1-4]|FY\d{2,4})\b", " ", prepped, flags=re.IGNORECASE)
    for m in NUMBER_TOKEN_RE.finditer(cleaned_for_nums):
        raw_num = m.group("num").replace(",", "")
        try:
            fval = float(raw_num)
            num_str = str(int(fval)) if fval.is_integer() else f"{fval:g}"
        except ValueError:
            num_str = raw_num
        curr = "$" if m.group("curr") else ""
        raw_unit = (m.group("unit") or "").lower().strip()
        raw_unit = re.sub(r"\s+", " ", raw_unit)
        unit = UNIT_CANONICAL.get(raw_unit, "")
        # Avoid treating bare single-letter 'b'/'m'/'t' as unit if it wasn't adjacent or currency-Context
        if raw_unit in ("b", "m", "k", "t") and not curr and " " in m.group(0):
            unit = ""
        nums.append(f"{curr}{num_str}{unit}")
    return nums


def compute_content_fingerprint(entity_group: str, claim_text: str) -> list[str]:
    """
    Build normalized token + 2-shingle fingerprint of entity_group + key nouns/predicates
    (excluding numbers and stopwords) per SPEC.md §4.1.2.
    """
    combined = f"{entity_group} {claim_text}".lower()
    # Strip numeric tokens so number revisions still match on semantic predicate tokens
    combined = _replace_simple_spoken_numbers(combined)
    combined = NUMBER_TOKEN_RE.sub(" ", combined)
    raw_tokens = re.findall(r"[a-z][a-z0-9\-]{1,}", combined)
    tokens = [t for t in raw_tokens if t not in DEDUP_STOPWORDS]
    # Deduplicate preserving order
    seen: set[str] = set()
    unigrams: list[str] = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            unigrams.append(t)
    shingles: list[str] = list(unigrams)
    for i in range(len(tokens) - 1):
        sh = f"{tokens[i]}_{tokens[i + 1]}"
        if sh not in seen:
            seen.add(sh)
            shingles.append(sh)
    return unigrams if len(unigrams) <= 4 else shingles


def jaccard_similarity(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _infer_entity_from_text(text: str, fallback_entities: list[str], session_topic: str) -> str:
    topic_subject = _extract_subject_from_topic(session_topic)
    # Look for proper nouns / tickers in the sentence (skipping geographic regions / accounting labels)
    for m in ENTITY_CANDIDATE_RE.finditer(text):
        cand = m.group(0).strip("'s ")
        words = cand.split()
        while words and words[0] in NON_ENTITY_LEAD_WORDS:
            words = words[1:]
        cand = " ".join(words).strip()
        if (
            len(cand) >= 2
            and cand not in NON_ENTITY_LEAD_WORDS
            and not cand.startswith("Q")
            and cand.lower() not in NON_SUBJECT_REGIONS_AND_METRICS
        ):
            return cand
    if fallback_entities:
        for ent in reversed(fallback_entities):
            if ent.lower() in KNOWN_PRIMARY_COMPANIES:
                return ent
        if topic_subject:
            return topic_subject
        for ent in reversed(fallback_entities):
            if ent.lower() not in NON_SUBJECT_REGIONS_AND_METRICS:
                return ent
    if topic_subject:
        return topic_subject
    if session_topic:
        first_topic = session_topic.split(",")[0].strip()
        if first_topic:
            return first_topic[:40]
    return "General"


def _rewrite_fragment_to_standalone(
    clause: str,
    entity_group: str,
    context_orgs: list[str],
    context_products: list[str],
) -> str | None:
    """
    Rewrite spoken keynote/earnings fragments (e.g. '$549', 'Starting at $549',
    '4090 performance at $549') into complete, self-contained factual sentences,
    or return None if the clause is pure stage banter / unresolvable fragment.
    """
    cleaned = FILLER_LEAD_RE.sub("", clause).strip(" \t\r\n.,;:")
    if not cleaned:
        return None
    if STAGE_BANTER_CLAUSE_RE.match(cleaned):
        return None

    preferred_orgs = [o for o in context_orgs if o.lower() in KNOWN_PRIMARY_COMPANIES]
    org = preferred_orgs[-1] if preferred_orgs else (context_orgs[-1] if context_orgs else (entity_group if entity_group != "General" else ""))
    gpu_or_sku_prods = [p for p in context_products if any(ch.isdigit() for ch in p)]
    prod = gpu_or_sku_prods[-1] if gpu_or_sku_prods else (context_products[-1] if context_products else "")

    # 1. Bare price announcement fragment (e.g., "$549" or "Starting at $549")
    m_price = BARE_PRICE_FRAGMENT_RE.match(cleaned)
    if m_price:
        price_str = re.sub(r"\s+", "", m_price.group("price"))
        if org and prod and org.lower() not in prod.lower():
            return f"{org} announced the {prod} starting at {price_str}"
        if prod:
            return f"The {prod} was announced starting at {price_str}"
        if org:
            return f"{org} announced pricing starting at {price_str}"
        return None

    # 2. Comparative shorthand fragment (e.g., "RTX 4090 performance at $549" or "twice the performance of RTX 4090")
    has_verb = bool(
        re.search(
            r"\b(?:is|are|was|were|has|have|had|grew|rose|fell|dropped|increased|decreased|"
            r"reached|achieved|reported|announced|launched|acquired|completed|signed|delivers|"
            r"delivered|offers|offered|starts|started|priced|costs|features|uses|built|"
            r"manufactured|approved|listed|closed|shipped|introduced|doubled|tripled|equals)\b",
            cleaned,
            re.IGNORECASE,
        )
    )
    if not has_verb:
        if re.search(r"\b(?:performance|faster|speed|throughput)\b", cleaned, re.IGNORECASE):
            if org and prod and prod.lower() not in cleaned.lower():
                return f"{org} claimed the {prod} delivers {cleaned}"
            if prod and prod.lower() not in cleaned.lower():
                return f"The {prod} delivers {cleaned}"
            if org:
                return f"{org} claimed {cleaned}"
        return None

    # 3. Pronoun or implicit-subject resolution into clean, neutral standalone English (never '<word> reported that...')
    resolved = cleaned
    subject = org or prod or (entity_group if entity_group != "General" else "")
    if PRONOUN_SUBJECT_RE.match(cleaned) and subject:
        if re.match(r"^\s*(?:Our|Their|Its)\b", cleaned, re.IGNORECASE):
            resolved = re.sub(
                r"^\s*(?:Our|Their|Its)\b",
                f"{subject}'s",
                cleaned,
                count=1,
                flags=re.IGNORECASE,
            )
        elif re.match(r"^\s*(?:It)\b", cleaned, re.IGNORECASE) and prod:
            resolved = re.sub(r"^\s*It\b", f"The {prod}", cleaned, count=1, flags=re.IGNORECASE)
        elif re.match(r"^\s*(?:We|They|It|The\s+company)\b", cleaned, re.IGNORECASE):
            resolved = re.sub(
                r"^\s*(?:We|They|It|The\s+company)\b",
                subject,
                cleaned,
                count=1,
                flags=re.IGNORECASE,
            )
    elif subject and subject.lower() not in cleaned.lower():
        if re.match(r"^(?:US|U\.S\.|UK|EU|North America|EMEA|APAC|Q[1-4]|FY|Data Center|Operating|Gross|Net|Total)\b", cleaned, re.IGNORECASE):
            resolved = f"{subject}'s {cleaned}"
        elif prod and prod.lower() in cleaned.lower():
            resolved = cleaned
        else:
            resolved = f"{subject} {cleaned[0].lower() + cleaned[1:]}" if re.match(r"^(?:has|have|had|is|are|was|were|grew|rose|fell|announced|launched|acquired|completed|signed|delivers|offers|starts|costs)\b", cleaned, re.IGNORECASE) else cleaned

    resolved = FILLER_LEAD_RE.sub("", resolved).strip(" \t\r\n.,;:")
    if len(resolved.split()) < 6 or re.match(r"^\$?\d", resolved):
        return None
    return resolved


def _heuristic_extract_claims(
    current_turn: str,
    last_3_turns: list[str],
    session_topic: str = "",
) -> ClaimGateOutput:
    """Fast (<2ms) rule-based claim gate that rewrites fragments into standalone claims using 3-turn context."""
    if not current_turn or not current_turn.strip():
        return ClaimGateOutput(claims=[])

    topic_subj = _extract_subject_from_topic(session_topic)
    context_orgs, context_products = _extract_context_entities_and_products(last_3_turns[-3:])
    if topic_subj and topic_subj not in context_orgs:
        context_orgs.append(topic_subj)

    clauses = re.split(
        r"[.!;](?!\d)\s+|,\s+(?:and\s+here(?:'s|\s+is)\b|while\s+(?:noting\s+that\s+|noting\s+|also\s+)?)|\s+(?:whereas|while\s+also)\s+",
        current_turn.strip(),
        flags=re.IGNORECASE,
    )
    extracted: list[ExtractedClaim] = []

    for raw_clause in clauses:
        clause = FILLER_LEAD_RE.sub("", raw_clause).strip(" \t\r\n.")
        if not clause or STAGE_BANTER_CLAUSE_RE.match(clause):
            continue

        # Update intra-turn org/product context before evaluating short price fragments
        c_orgs, c_prods = _extract_context_entities_and_products([clause])
        for o in c_orgs:
            if o not in context_orgs:
                context_orgs.append(o)
        for p in c_prods:
            if p not in context_products:
                context_products.append(p)

        is_price_frag = bool(BARE_PRICE_FRAGMENT_RE.match(clause))
        if len(clause.split()) < 5 and not is_price_frag:
            continue

        if "?" in raw_clause or re.match(
            r"^(?:what|how|why|when|where|who|did|does|do|is|are|can|could|would|should)\b",
            clause,
            re.IGNORECASE,
        ):
            continue
        if any(pat.search(clause) for pat in OPINION_OR_PREDICTION_PATTERNS):
            continue

        prepped_clause = _replace_simple_spoken_numbers(clause)
        has_numeric = bool(NUMERIC_SIGNAL_RE.search(prepped_clause)) or is_price_frag
        has_date = bool(DATE_MILESTONE_RE.search(clause))
        has_product = bool(PRODUCT_SPEC_RE.search(clause)) or bool(PRODUCT_MODEL_RE.search(clause) and has_numeric)
        has_corp = bool(CORPORATE_EVENT_RE.search(clause))

        if not (has_numeric or has_date or has_product or has_corp):
            continue

        if has_numeric:
            ctype: ClaimType = "numeric"
        elif has_date:
            ctype = "date_milestone"
        elif has_product:
            ctype = "product_spec"
        else:
            ctype = "corporate_event"

        entity_group = _infer_entity_from_text(clause, context_orgs + context_products, session_topic)
        resolved_claim = _rewrite_fragment_to_standalone(
            clause=clause,
            entity_group=entity_group,
            context_orgs=context_orgs,
            context_products=context_products,
        )
        if not resolved_claim:
            continue

        if entity_group == "General":
            entity_group = _infer_entity_from_text(resolved_claim, context_orgs + context_products, session_topic)

        found_entities: list[str] = [entity_group] if entity_group != "General" else []
        for p in context_products[-2:]:
            if p.lower() in resolved_claim.lower() and p not in found_entities:
                found_entities.append(p)
        for m in ENTITY_CANDIDATE_RE.finditer(resolved_claim):
            ent = m.group(0).replace("'s", "").strip()
            words = [w for w in ent.split() if w not in NON_ENTITY_LEAD_WORDS]
            clean_ent = " ".join(words)
            if len(clean_ent) >= 2 and clean_ent not in found_entities:
                found_entities.append(clean_ent)

        attributed = detect_attributed_source(clause, entity_group)
        verification_q = f"Is this statement accurate: \"{resolved_claim}\"?"
        extracted.append(
            ExtractedClaim(
                claim_text=resolved_claim,
                entity_group=entity_group,
                claim_type=ctype,
                verification_question=verification_q,
                extracted_entities=found_entities[:6],
                attributed_source=attributed,
            )
        )

    return ClaimGateOutput(claims=extracted)


def _extract_model_skus(text: str) -> set[str]:
    out: set[str] = set()
    for m in MODEL_SKU_TOKEN_RE.finditer(text):
        tok = re.sub(r"\s+", "", m.group(0).lower())
        # Normalize minor STT digit flicker on RTX 4090 ("4095" -> "4090") for model-key matching
        if tok == "4095":
            tok = "4090"
        out.add(tok)
    return out


def _numbers_slightly_shifted(nums_a: list[str], nums_b: list[str]) -> bool:
    """True when two numeric lists have the same length and only differ by <= 3% (e.g. 4090 vs 4095)."""
    if not nums_a or len(nums_a) != len(nums_b):
        return False
    for a, b in zip(nums_a, nums_b):
        if a == b:
            continue
        ma = re.fullmatch(r"(\$?)(\d+(?:\.\d+)?)([a-z%]*)", a)
        mb = re.fullmatch(r"(\$?)(\d+(?:\.\d+)?)([a-z%]*)", b)
        if not ma or not mb or ma.group(1) != mb.group(1) or ma.group(3) != mb.group(3):
            return False
        va, vb = float(ma.group(2)), float(mb.group(2))
        denom = max(abs(va), abs(vb), 1.0)
        if abs(va - vb) / denom > 0.03:
            return False
    return True


@dataclass
class _TrackedClaimRecord:
    claim_id: str
    entity_group: str
    unigrams: list[str]
    fingerprint: list[str]
    normalized_numbers: list[str]
    claim_text: str
    model_skus: set[str] = field(default_factory=set)
    timestamp_mono: float = field(default_factory=time.monotonic)


class ClaimDeduplicator:
    """
    Suppresses duplicate dispatches across revised partial/final turns while re-dispatching
    when primary numerical values materially change (linked via parent_claim_id).
    """

    def __init__(self, jaccard_threshold: float = DEDUP_JACCARD_THRESHOLD) -> None:
        self.jaccard_threshold = jaccard_threshold
        self._records: list[_TrackedClaimRecord] = []
        self._counter: int = 0

    def reset(self) -> None:
        self._records.clear()
        self._counter = 0

    def _mint_id(self, entity_group: str, claim_text: str) -> str:
        self._counter += 1
        digest = hashlib.sha1(f"{self._counter}:{entity_group}:{claim_text}".encode()).hexdigest()[:8]
        return f"clm_{self._counter}_{digest}"

    def evaluate(
        self,
        claim: ExtractedClaim,
        turn_order: int = 0,
        end_of_turn: bool = False,
        speaker_label: str = "A",
        t_audio_ms: float = 0.0,
        t_stt_ms: float = 0.0,
        t_gate_ms: float = 0.0,
    ) -> DispatchedClaim | None:
        """
        Returns DispatchedClaim if the claim should be verified, or None if suppressed as duplicate.
        """
        now_mono = time.monotonic()
        fp = compute_content_fingerprint(claim.entity_group, claim.claim_text)
        unigrams = [tok for tok in fp if "_" not in tok]
        nums = extract_normalized_numbers(claim.claim_text)
        skus = _extract_model_skus(f"{claim.entity_group} {claim.claim_text}")

        # 0. Rolling 45-second window: deduplicate claims sharing the same primary number, core noun phrase,
        # or product SKU (5090, 5070, 4090) even if a secondary comparison number slightly shifts
        for rec in reversed(self._records):
            if (now_mono - rec.timestamp_mono) <= DEDUP_ENTITY_WINDOW_SEC:
                same_ent = rec.entity_group.lower() == claim.entity_group.lower()
                sim_u = jaccard_similarity(unigrams, rec.unigrams)
                if nums and nums == rec.normalized_numbers and (same_ent or sim_u >= 0.30):
                    return None
                if nums and rec.normalized_numbers and nums[0] == rec.normalized_numbers[0] and (same_ent and sim_u >= 0.30):
                    return None
                if not nums and not rec.normalized_numbers and same_ent and sim_u >= 0.58:
                    return None
                if skus and rec.model_skus and (skus & rec.model_skus) and sim_u >= 0.35:
                    if nums == rec.normalized_numbers or _numbers_slightly_shifted(nums, rec.normalized_numbers):
                        return None
                    primary_prices_a = [n for n in nums if n.startswith("$") or n.endswith("%")]
                    primary_prices_b = [n for n in rec.normalized_numbers if n.startswith("$") or n.endswith("%")]
                    if primary_prices_a == primary_prices_b:
                        return None
                if same_ent and sim_u >= 0.50 and _numbers_slightly_shifted(nums, rec.normalized_numbers):
                    return None

        best_match: _TrackedClaimRecord | None = None
        best_sim: float = 0.0

        for rec in reversed(self._records):
            sim_fp = jaccard_similarity(fp, rec.fingerprint)
            sim_uni = jaccard_similarity(unigrams, rec.unigrams)
            sim = max(sim_fp, sim_uni)
            if sim > best_sim:
                best_sim = sim
                best_match = rec

        if best_match is not None:
            same_entity = best_match.entity_group.lower() == claim.entity_group.lower()
            if nums == best_match.normalized_numbers and best_sim >= self.jaccard_threshold:
                return None

            if (
                nums
                and best_match.normalized_numbers
                and nums != best_match.normalized_numbers
                and not _numbers_slightly_shifted(nums, best_match.normalized_numbers)
                and (best_sim >= self.jaccard_threshold or (same_entity and best_sim >= 0.55))
            ):
                new_id = self._mint_id(claim.entity_group, claim.claim_text)
                best_match.normalized_numbers = nums
                best_match.fingerprint = fp
                best_match.unigrams = unigrams
                best_match.claim_text = claim.claim_text
                best_match.model_skus = skus
                best_match.timestamp_mono = now_mono
                return DispatchedClaim(
                    **claim.model_dump(),
                    claim_id=new_id,
                    parent_claim_id=best_match.claim_id,
                    is_revision=True,
                    fingerprint_tokens=fp,
                    normalized_numbers=nums,
                    turn_order=turn_order,
                    end_of_turn=end_of_turn,
                    speaker_label=speaker_label,
                    t_audio_ms=t_audio_ms,
                    t_stt_ms=t_stt_ms,
                    t_gate_ms=t_gate_ms,
                )

        claim_id = self._mint_id(claim.entity_group, claim.claim_text)
        self._records.append(
            _TrackedClaimRecord(
                claim_id=claim_id,
                entity_group=claim.entity_group,
                unigrams=unigrams,
                fingerprint=fp,
                normalized_numbers=nums,
                claim_text=claim.claim_text,
                model_skus=skus,
                timestamp_mono=now_mono,
            )
        )
        return DispatchedClaim(
            **claim.model_dump(),
            claim_id=claim_id,
            parent_claim_id=None,
            is_revision=False,
            fingerprint_tokens=fp,
            normalized_numbers=nums,
            turn_order=turn_order,
            end_of_turn=end_of_turn,
            speaker_label=speaker_label,
            t_audio_ms=t_audio_ms,
            t_stt_ms=t_stt_ms,
            t_gate_ms=t_gate_ms,
        )


CLAIM_GATE_SYSTEM_PROMPT = """Combine current_turn with last_3_turns and session_topic to rewrite spoken statements into clean, neutral, standalone factual claims (minimum 6 words, explicit subject + verb + metric/fact).
Strip conversational fillers ("So", "Like", "Well", "Get", "I mean", "You know", "Actually", "Basically", "Right", "And", "But") and NEVER write "<X> reported that..." or emit raw speech fragments like "$549. And here's the whole family.".
If the speaker attributes a claim ("according to...", "X claims...", "X says...", "reported by...", "on their website"), set attributed_source to that quoted entity/outlet; otherwise null.
Ignore greetings, stage banter, opinions, questions, and future predictions.
If no complete verifiable claim exists, output {"claims": []}.
Output ONLY one valid JSON object:
{"claims": [{"claim_text": "...", "entity_group": "Company or Product", "claim_type": "numeric|product_spec|corporate_event|date_milestone", "verification_question": "...", "extracted_entities": ["..."], "attributed_source": null}]}"""

_MLX_SINGLETON_CACHE: dict[str, tuple[object, object]] = {}
_MLX_LOCK = threading.Lock()
_MLX_METAL_USABLE: bool | None = None


def _check_mlx_metal_usable() -> bool:
    """
    Verify once in a lightweight child process that `import mlx.core` can access the Metal
    GPU device without triggering a C++ IOKit SIGABRT in restricted sandboxes/headless CI.
    """
    global _MLX_METAL_USABLE
    if _MLX_METAL_USABLE is not None:
        return _MLX_METAL_USABLE
    try:
        proc = subprocess.run(
            [sys.executable, "-c", "import mlx.core as mx; mx.eval(mx.zeros((1,)))"],
            capture_output=True,
            timeout=8.0,
        )
        _MLX_METAL_USABLE = proc.returncode == 0
    except Exception:
        _MLX_METAL_USABLE = False
    return _MLX_METAL_USABLE


def preload_mlx_model(model_id: str = "mlx-community/Qwen2.5-3B-Instruct-4bit") -> tuple[object, object] | None:
    """Load and warm up the MLX instruct model once per process so per-turn inference stays fast."""
    with _MLX_LOCK:
        if model_id in _MLX_SINGLETON_CACHE:
            return _MLX_SINGLETON_CACHE[model_id]
        if not _check_mlx_metal_usable():
            logger.info("Metal GPU unavailable in current process sandbox; skipping local_mlx load.")
            return None
        try:
            import mlx_lm  # type: ignore
            from huggingface_hub import snapshot_download  # type: ignore

            try:
                local_dir = snapshot_download(model_id, local_files_only=True)
            except Exception:
                local_dir = model_id

            try:
                model, tokenizer = mlx_lm.load(local_dir, tokenizer_config={"trust_remote_code": False})
            except TypeError:
                model, tokenizer = mlx_lm.load(local_dir)

            warmup_prompt = "Return JSON: {}"
            if hasattr(tokenizer, "apply_chat_template"):
                warmup_prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": "Output {}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            mlx_lm.generate(model, tokenizer, prompt=warmup_prompt, max_tokens=4, verbose=False)
            _MLX_SINGLETON_CACHE[model_id] = (model, tokenizer)
            logger.info("Preloaded and warmed local_mlx model %s", model_id)
            return model, tokenizer
        except Exception as exc:
            logger.warning("Failed to preload local_mlx model %s (%s)", model_id, exc)
            return None


def parse_first_json_object(raw: str) -> dict | None:
    """Extract and parse the first complete JSON object from model output, tolerating trailing braces/markdown."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    idx = cleaned.find("{")
    if idx == -1:
        return None
    sub = cleaned[idx:]
    try:
        obj, _ = json.JSONDecoder().raw_decode(sub)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        # Handle occasional single extra closing brace before array/object end
        trimmed = sub.rstrip("} \t\r\n") + "}"
        try:
            obj, _ = json.JSONDecoder().raw_decode(trimmed)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


def generate_with_local_mlx(
    system_prompt: str,
    user_prompt: str,
    model_id: str = "mlx-community/Qwen2.5-3B-Instruct-4bit",
    max_tokens: int = 220,
) -> str | None:
    """Shared synchronous helper using the preloaded local_mlx singleton (used by ClaimGate & Baseline RAG)."""
    pair = preload_mlx_model(model_id)
    if pair is None:
        return None
    import mlx_lm  # type: ignore

    model, tokenizer = pair
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = f"{system_prompt}\n\n{user_prompt}\nJSON:"
    with _MLX_LOCK:
        return str(mlx_lm.generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False))


class SpeculativeClaimGate:
    """
    Rolling 3-turn context buffer + pluggable claim extraction backend + deduplicator.
    Uses preloaded local_mlx (Qwen2.5-3B-Instruct-4bit) by default with graceful fallback
    to heuristic only if MLX cannot load in a restricted environment.
    """

    def __init__(self, settings: Settings | None = None, backend_override: str | None = None) -> None:
        self.settings = settings or get_settings()
        requested = backend_override or self.settings.claim_gate_backend
        self.active_backend: str = requested
        self._mlx_pair: tuple[object, object] | None = None
        self._recent_final_turns: deque[str] = deque(maxlen=3)
        self.deduplicator = ClaimDeduplicator()
        self.suppressed_count: int = 0

        if requested == "local_mlx":
            self._init_mlx_or_fallback()
        elif requested == "openai_compatible" and not self.settings.llm_api_key:
            logger.info("No LLM_API_KEY configured for openai_compatible gate; falling back to heuristic.")
            self.active_backend = "heuristic"

    def _init_mlx_or_fallback(self) -> None:
        pair = preload_mlx_model(self.settings.mlx_model_id)
        if pair is None:
            logger.info("local_mlx unavailable in current environment; falling back to heuristic claim gate.")
            self.active_backend = "heuristic"
            return
        self._mlx_pair = pair

    def reset_session(self) -> None:
        self._recent_final_turns.clear()
        self.deduplicator.reset()
        self.suppressed_count = 0

    async def extract_raw(
        self,
        current_turn: str,
        last_3_turns: list[str] | None = None,
        session_topic: str = "",
    ) -> tuple[ClaimGateOutput, float]:
        t0 = time.perf_counter()
        context_turns = last_3_turns if last_3_turns is not None else list(self._recent_final_turns)

        if not current_turn or (len(current_turn.split()) < 5 and not BARE_PRICE_FRAGMENT_RE.match(current_turn.strip(" .!"))):
            # Allow turns like "$549. And here's the whole family." (6 words) through; reject tiny <5 word non-price turns
            return ClaimGateOutput(claims=[]), (time.perf_counter() - t0) * 1000.0

        if self.active_backend == "openai_compatible" and self.settings.llm_api_key:
            try:
                out = await self._call_openai_compatible(current_turn, context_turns, session_topic)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return out, elapsed_ms
            except Exception as exc:
                logger.warning("openai_compatible claim gate failed (%s); using heuristic fallback.", exc)

        if self.active_backend == "local_mlx" and self._mlx_pair is not None:
            try:
                out = await asyncio.to_thread(
                    self._call_local_mlx, current_turn, context_turns, session_topic
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return out, elapsed_ms
            except Exception as exc:
                logger.warning("local_mlx generation failed (%s); using heuristic fallback.", exc)

        out = _heuristic_extract_claims(current_turn, context_turns, session_topic)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out, elapsed_ms

    def _call_local_mlx(
        self,
        current_turn: str,
        context_turns: list[str],
        session_topic: str,
    ) -> ClaimGateOutput:
        user_payload = json.dumps(
            {
                "session_topic": session_topic,
                "last_3_turns": context_turns[-3:],
                "current_turn": current_turn,
            }
        )
        raw = generate_with_local_mlx(
            system_prompt=CLAIM_GATE_SYSTEM_PROMPT,
            user_prompt=user_payload,
            model_id=self.settings.mlx_model_id,
            max_tokens=240,
        )
        if not raw:
            return _heuristic_extract_claims(current_turn, context_turns, session_topic)
        parsed = parse_first_json_object(raw)
        if parsed is None:
            return ClaimGateOutput(claims=[])
        return ClaimGateOutput.model_validate(parsed)

    async def _call_openai_compatible(
        self,
        current_turn: str,
        context_turns: list[str],
        session_topic: str,
    ) -> ClaimGateOutput:
        url = f"{self.settings.llm_base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self.settings.llm_model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": CLAIM_GATE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "session_topic": session_topic,
                            "last_3_turns": context_turns[-3:],
                            "current_turn": current_turn,
                        }
                    ),
                },
            ],
        }
        async with httpx.AsyncClient(timeout=4.0) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {self.settings.llm_api_key}"},
                json=payload,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return ClaimGateOutput.model_validate_json(content)

    async def process_turn(
        self,
        transcript: str,
        turn_order: int = 0,
        end_of_turn: bool = False,
        speaker_label: str = "A",
        session_topic: str = "",
        t_audio_ms: float = 0.0,
        t_stt_ms: float = 0.0,
    ) -> tuple[list[DispatchedClaim], int, float]:
        """
        Process a partial or final STT turn, returning (dispatched_claims, suppressed_count, gate_latency_ms).
        - Partial turns require >= 10 words + a clause boundary so half-spoken prices/numbers wait.
        - Auto-infers active subject from last 3 turns when session_topic is empty or generic ('Tab audio').
        - Rewrites spoken fragments into standalone factual sentences.
        """
        if not end_of_turn and not partial_has_verifiable_signal(transcript):
            return [], 0, 0.0

        recent_list = list(self._recent_final_turns)
        clean_topic = "" if is_generic_topic_label(session_topic) else session_topic.strip()
        effective_topic = clean_topic or infer_active_subject_from_turns(recent_list + [transcript])

        # On partial turns, trim any unfinished trailing words after the last clause boundary
        eval_text = transcript
        if not end_of_turn:
            last_boundary = None
            for m in CLAUSE_BOUNDARY_RE.finditer(transcript):
                if m.start() >= 18:
                    last_boundary = m
            if last_boundary is not None:
                prefix = transcript[: last_boundary.start()].strip(" ,.;:—–")
                if len(prefix.split()) >= 6:
                    eval_text = prefix

        if not end_of_turn and self.active_backend == "local_mlx" and _MLX_LOCK.locked():
            t0_fast = time.perf_counter()
            raw_output = _heuristic_extract_claims(eval_text, recent_list, effective_topic)
            gate_ms = (time.perf_counter() - t0_fast) * 1000.0
        else:
            raw_output, gate_ms = await self.extract_raw(
                current_turn=eval_text,
                last_3_turns=recent_list,
                session_topic=effective_topic,
            )
            if not raw_output.claims:
                raw_output = _heuristic_extract_claims(eval_text, recent_list, effective_topic)

        topic_subject = _extract_subject_from_topic(effective_topic)
        ctx_orgs, ctx_prods = _extract_context_entities_and_products(recent_list + [transcript])
        if topic_subject and topic_subject not in ctx_orgs:
            ctx_orgs.append(topic_subject)

        dispatched: list[DispatchedClaim] = []
        suppressed_this_turn = 0

        for candidate in raw_output.claims:
            # Strip stage banter from LLM-generated candidates too & rewrite fragments into standalone sentences
            sub_clauses = re.split(r"[.!;](?!\d)\s+", candidate.claim_text.strip())
            kept_clauses = [sc for sc in sub_clauses if sc and not STAGE_BANTER_CLAUSE_RE.match(sc.strip())]
            cleaned_claim_text = ". ".join(kept_clauses).strip(" .")
            if not cleaned_claim_text:
                continue

            if (
                not candidate.entity_group
                or candidate.entity_group == "General"
                or candidate.entity_group.lower() in NON_SUBJECT_REGIONS_AND_METRICS
                or is_generic_topic_label(candidate.entity_group)
            ):
                candidate.entity_group = (
                    topic_subject
                    or (ctx_orgs[-1] if ctx_orgs else "")
                    or (ctx_prods[-1] if ctx_prods else "General")
                )

            if not candidate.attributed_source:
                candidate.attributed_source = detect_attributed_source(transcript, candidate.entity_group)

            rewritten = _rewrite_fragment_to_standalone(
                clause=cleaned_claim_text,
                entity_group=candidate.entity_group,
                context_orgs=ctx_orgs,
                context_products=ctx_prods,
            )
            if not rewritten:
                continue
            candidate.claim_text = rewritten

            # Enforce minimum standalone length and block dangling incomplete tails
            cwords = candidate.claim_text.split()
            if len(cwords) < 6:
                continue
            last_w = cwords[-1].lower().strip(",;:")
            if last_w in {
                "in", "on", "at", "to", "of", "for", "with", "by", "from", "after",
                "before", "under", "over", "into", "up", "down", "the", "a", "an",
                "and", "or", "while", "clinical", "trial", "phase", "quarter", "fiscal",
            } or (not end_of_turn and re.fullmatch(r"\d+(?:\.\d+)?", last_w)):
                continue

            result = self.deduplicator.evaluate(
                claim=candidate,
                turn_order=turn_order,
                end_of_turn=end_of_turn,
                speaker_label=speaker_label,
                t_audio_ms=t_audio_ms,
                t_stt_ms=t_stt_ms,
                t_gate_ms=gate_ms,
            )
            if result is None:
                suppressed_this_turn += 1
                self.suppressed_count += 1
            else:
                dispatched.append(result)

        if end_of_turn and transcript.strip():
            self._recent_final_turns.append(transcript.strip())

        return dispatched, suppressed_this_turn, gate_ms
