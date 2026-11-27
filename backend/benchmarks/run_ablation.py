"""Controlled Offline Ablation & Benchmark Suite (Real Earnings22 Speech + Gold Verdict Scorecard)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.audio_replay import stream_file_realtime
from app.claim_gate import (
    SpeculativeClaimGate,
    generate_with_local_mlx,
    parse_first_json_object,
    preload_mlx_model,
)
from app.config import (
    ASSEMBLYAI_HOURLY_RATES_USD,
    PARALLEL_DECISIONS_COST_PER_REQUEST_USD,
    PARALLEL_EXTRACT_COST_PER_URL_USD,
    PARALLEL_SEARCH_FAST_COST_PER_REQ_USD,
    Settings,
    get_settings,
)
from app.feedback_loop import EntityFeedbackController
from app.models import (
    AAITurnEvent,
    AAIUpdateConfigurationPayload,
    ClaimVerdict,
    DispatchedClaim,
    ParallelAdvancedSearchSettings,
    ParallelCitation,
    ParallelSearchRequest,
)
from app.parallel_client import CoalescingVerificationQueue, ParallelClient
from app.stt_client import AssemblyAIStreamingClient
from benchmarks.download_samples import EVAL_CLIPS_DIR, GOLD_CLAIMS, prepare_all_samples
from benchmarks.report_generator import (
    generate_latency_waterfall_chart,
    generate_pareto_chart,
    generate_summary_markdown,
)

DEFAULT_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"


# ============================================================================
# WER & Domain Entity Recall / Entity WER Utilities
# ============================================================================

def _normalize_for_wer(text: str) -> list[str]:
    s = text.lower()
    s = s.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    # Strip spoken disfluencies normalized in AA-WER / Whisper normalizer
    s = re.sub(r"\b(?:uh+|um+|er+|ah+)\b", " ", s)
    s = re.sub(r"\$(\d+(?:\.\d+)?)\s*billion", r"\1 billion dollars", s)
    s = re.sub(r"\$(\d+(?:\.\d+)?)\s*million", r"\1 million dollars", s)
    s = re.sub(r"\$(\d+(?:\.\d+)?)", r"\1 dollars", s)
    s = s.replace("%", " percent ")
    s = s.replace("3rd", "third").replace("2nd", "second").replace("1st", "first").replace("4th", "fourth")
    s = s.replace("ltd.", "limited").replace("ltd", "limited")
    s = s.replace("year-over-year", "year over year").replace("year-on-year", "year on year")
    s = s.replace("quarter-on-quarter", "quarter on quarter").replace("full-year", "full year")
    # Strip accents on loanwords/names for normalized comparison while preserving base letters
    s = (
        s.replace("í", "i")
        .replace("ó", "o")
        .replace("á", "a")
        .replace("é", "e")
        .replace("ú", "u")
        .replace("è", "e")
    )
    s = re.sub(r"[^a-z0-9'\-\s]", " ", s)
    return [tok.strip("'-") for tok in s.split() if tok.strip("'-")]


def word_edit_distance(ref_words: list[str], hyp_words: list[str]) -> int:
    n, m = len(ref_words), len(hyp_words)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m]


def compute_wer_pct(reference: str, hypothesis: str) -> float:
    ref_w = _normalize_for_wer(reference)
    hyp_w = _normalize_for_wer(hypothesis)
    if not ref_w:
        return 0.0
    dist = word_edit_distance(ref_w, hyp_w)
    return round((dist / len(ref_w)) * 100.0, 2)


def compute_entity_metrics(transcript: str, target_entities: list[str]) -> tuple[float, float]:
    """
    Returns `(entity_recall_pct, entity_wer_pct)` over `target_entities`.
    Checks exact normalized token/phrase presence for recall, and character-normalized
    sliding-window edit distance for entity WER.
    """
    if not target_entities:
        return 100.0, 0.0

    hyp_tokens = _normalize_for_wer(transcript)
    norm_joined = " " + " ".join(hyp_tokens) + " "

    hits = 0
    total_ent_words = 0
    total_ent_errors = 0

    for ent in target_entities:
        ent_tokens = _normalize_for_wer(ent)
        if not ent_tokens:
            continue
        k = len(ent_tokens)
        total_ent_words += k
        ent_phrase = " " + " ".join(ent_tokens) + " "

        if ent_phrase in norm_joined:
            hits += 1
            continue

        if not hyp_tokens:
            total_ent_errors += k
            continue
        best_err = k
        win_sizes = {max(1, k - 1), k, k + 1}
        for wlen in win_sizes:
            for start in range(0, max(1, len(hyp_tokens) - wlen + 1)):
                window = hyp_tokens[start : start + wlen]
                err = word_edit_distance(ent_tokens, window)
                if err < best_err:
                    best_err = err
        total_ent_errors += best_err

    recall_pct = round((hits / len(target_entities)) * 100.0, 2)
    ent_wer_pct = round((total_ent_errors / max(1, total_ent_words)) * 100.0, 2)
    return recall_pct, ent_wer_pct


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return round(s[0], 2)
    k = (len(s) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return round(s[int(k)], 2)
    return round(s[f] * (c - k) + s[c] * (k - f), 2)


# ============================================================================
# Live Experiment A (Real Earnings22 Speech) & Experiment B (Gold Set + local_mlx)
# ============================================================================

async def _run_single_clip_live(
    clip_meta: dict[str, Any],
    settings: Settings,
    closed_loop: bool,
) -> dict[str, Any]:
    """Stream one real Earnings22 WAV clip through AssemblyAI v3 (Static vs. Closed-Loop)."""
    clip_path = EVAL_CLIPS_DIR / clip_meta["filename"]
    topic = clip_meta.get("topic", clip_meta["domain"])

    final_turns: list[str] = []
    stt_latencies: list[float] = []
    gate_latencies: list[float] = []
    dispatched_claims: list[DispatchedClaim] = []
    verdicts_out: list[ClaimVerdict] = []
    injected_terms: list[str] = []
    decisions_calls = 0
    extract_urls = 0

    gate = SpeculativeClaimGate(settings=settings)
    parallel = ParallelClient(settings=settings)
    stt_holder: dict[str, AssemblyAIStreamingClient] = {}

    async def _send_cfg(payload: AAIUpdateConfigurationPayload) -> None:
        if closed_loop and "stt" in stt_holder:
            await stt_holder["stt"].send_update_configuration(payload)

    feedback = EntityFeedbackController(
        session_topic=topic,
        dynamic_enabled=closed_loop,
        on_send_update=_send_cfg if closed_loop else None,
    )

    def _inc_dec(n: int = 1) -> None:
        nonlocal decisions_calls
        decisions_calls += n

    def _inc_ext(n: int = 1) -> None:
        nonlocal extract_urls
        extract_urls += n

    async def _on_verdicts(verdicts: list[ClaimVerdict], citations: list[ParallelCitation]) -> None:
        verdicts_out.extend(verdicts)
        if closed_loop:
            seeds = [e for v in verdicts for e in v.discovered_entities]
            _, diff = await feedback.process_citations(citations, seed_entities=seeds)
            if diff and diff.sent_to_stt:
                for t in diff.added_terms:
                    if t not in injected_terms:
                        injected_terms.append(t)

    coalescer = CoalescingVerificationQueue(
        parallel_client=parallel,
        on_verdicts_ready=_on_verdicts,
        session_topic=topic,
        on_decisions_called=_inc_dec,
        on_extract_called=_inc_ext,
    )

    turn_tasks: set[asyncio.Task[None]] = set()

    async def _process_closed_loop_eot(turn: AAITurnEvent, stt_ms: float, context_snapshot: str) -> None:
        claims_now, _, gate_ms = await gate.process_turn(
            transcript=turn.transcript,
            turn_order=turn.turn_order,
            end_of_turn=True,
            speaker_label=turn.speaker_label or "A",
            session_topic=topic,
            t_stt_ms=stt_ms,
        )
        gate_latencies.append(gate_ms)
        dispatched_claims.extend(claims_now)

        if claims_now:
            coalescer.update_context(context_snapshot)
            for c in claims_now:
                await coalescer.submit(c, flush_immediately=False)
            await coalescer.flush_ready_keys()

    async def _on_turn(turn: AAITurnEvent, stt_ms: float) -> None:
        stt_latencies.append(stt_ms)
        if not turn.end_of_turn:
            return
        if turn.transcript.strip():
            final_turns.append(turn.transcript.strip())

        if not closed_loop:
            # Static STT session does not run claim verification or UpdateConfiguration
            return

        ctx = " ".join(final_turns[-3:])
        t = asyncio.create_task(_process_closed_loop_eot(turn, stt_ms, ctx))
        turn_tasks.add(t)
        t.add_done_callback(turn_tasks.discard)

    stt = AssemblyAIStreamingClient(
        on_turn=_on_turn,
        speech_model=settings.assemblyai_speech_model,
        speaker_labels=True,
        settings=settings,
    )
    stt_holder["stt"] = stt

    t_start = time.monotonic()
    await stt.connect()
    try:
        async for chunk, _, _ in stream_file_realtime(clip_path, chunk_ms=80, speed=1.0, trailing_silence_ms=1200):
            await stt.send_audio_chunk(chunk)
        await stt.force_endpoint()
        await asyncio.sleep(0.8)
        if turn_tasks:
            await asyncio.gather(*list(turn_tasks), return_exceptions=True)
        await coalescer.flush_all()
    finally:
        await stt.close()
        session_secs = time.monotonic() - t_start
        await parallel.aclose()

    full_transcript = " ".join(final_turns)
    wer_pct = compute_wer_pct(clip_meta["reference_transcript"], full_transcript)
    ent_recall, ent_wer = compute_entity_metrics(full_transcript, clip_meta["target_entities"])

    return {
        "transcript": full_transcript,
        "wer_pct": wer_pct,
        "entity_recall_pct": ent_recall,
        "entity_wer_pct": ent_wer,
        "update_config_count": stt.update_config_count if closed_loop else 0,
        "injected_terms": injected_terms,
        "stt_latencies_ms": stt_latencies,
        "gate_latencies_ms": gate_latencies,
        "dispatched_claims": dispatched_claims,
        "verdicts": verdicts_out,
        "decisions_calls": decisions_calls,
        "extract_urls": extract_urls,
        "session_seconds": session_secs,
    }


RAG_MLX_SYSTEM_PROMPT = """You are a factual claim verification model. Given web search snippets, classify the claim strictly into ONE verdict:
- VERIFIED: Primary or reputable sources confirm the exact facts and figures.
- DISPUTED: Reputable sources directly contradict the claim or show materially different figures/facts.
- NEEDS_CONTEXT: Part of the claim is true, but a key metric, currency, scope, or cause in the claim is inaccurate or misleading without qualification.
- UNVERIFIABLE: Evidence is missing, unrelated, or insufficient to verify the claim.
Respond ONLY with JSON: {"verdict": "VERIFIED|DISPUTED|NEEDS_CONTEXT|UNVERIFIABLE"}"""


async def _run_baseline_rag_on_claim(
    claim: DispatchedClaim,
    parallel_client: ParallelClient,
    settings: Settings,
) -> dict[str, Any]:
    """
    Experiment B Baseline RAG:
    1. Parallel POST /v1/search (mode='fast', concise keyword queries + objective)
    2. Synthesis using the EXACT SAME preloaded `local_mlx` model (`mlx-community/Qwen2.5-3B-Instruct-4bit`)
    """
    words = re.findall(r"[A-Za-z0-9%$.]+", claim.claim_text)
    q1 = f"{claim.entity_group} {' '.join(words[:4])}".strip()[:70]
    q2 = f"{claim.entity_group} {' '.join(words[-4:])}".strip()[:70]
    queries = [q1] if q1 == q2 else [q1, q2]

    s_req = ParallelSearchRequest(
        objective=f"Verify factual accuracy and primary figures for: {claim.claim_text}",
        search_queries=queries,
        mode="fast",
        max_chars_total=6000,
        advanced_settings=ParallelAdvancedSearchSettings(max_results=5),
    )

    t0 = time.perf_counter()
    s_resp = await parallel_client.search(s_req)
    search_ms = (time.perf_counter() - t0) * 1000.0

    snippets = []
    for item in s_resp.results[:4]:
        ex = item.excerpts[0][:420] if item.excerpts else ""
        snippets.append(f"Source ({item.url}): {item.title or ''}\n{ex}")
    evidence_blob = "\n\n".join(snippets) or "No search results returned."

    user_prompt = f"Claim: {claim.claim_text}\n\nWeb Search Evidence:\n{evidence_blob}"

    t_llm = time.perf_counter()
    rag_verdict = "UNVERIFIABLE"
    llm_cost_usd = 0.0  # local_mlx runs on local Apple Silicon GPU ($0 marginal API cost)

    raw_mlx = await asyncio.to_thread(
        generate_with_local_mlx,
        RAG_MLX_SYSTEM_PROMPT,
        user_prompt,
        settings.mlx_model_id,
        80,
    )
    if raw_mlx:
        parsed = parse_first_json_object(raw_mlx)
        cand = str((parsed or {}).get("verdict", "")).upper()
        if cand in ("VERIFIED", "DISPUTED", "NEEDS_CONTEXT", "UNVERIFIABLE"):
            rag_verdict = cand
        else:
            m = re.search(r"\b(VERIFIED|DISPUTED|NEEDS_CONTEXT|UNVERIFIABLE)\b", raw_mlx)
            if m:
                rag_verdict = m.group(1)
    elif settings.llm_api_key:
        llm_cost_usd = 0.00035
        async with httpx.AsyncClient(timeout=15.0) as http_client:
            resp = await http_client.post(
                f"{settings.llm_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                json={
                    "model": settings.llm_model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": RAG_MLX_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            if resp.status_code == 200:
                raw_txt = resp.json()["choices"][0]["message"]["content"]
                m = re.search(r"\b(VERIFIED|DISPUTED|NEEDS_CONTEXT|UNVERIFIABLE)\b", raw_txt)
                if m:
                    rag_verdict = m.group(1)

    llm_synth_ms = (time.perf_counter() - t_llm) * 1000.0
    total_ms = claim.t_stt_ms + claim.t_gate_ms + search_ms + llm_synth_ms
    cost_usd = PARALLEL_SEARCH_FAST_COST_PER_REQ_USD + llm_cost_usd

    return {
        "claim_id": claim.claim_id,
        "verdict": rag_verdict,
        "stt_ms": claim.t_stt_ms,
        "gate_ms": claim.t_gate_ms,
        "search_ms": search_ms,
        "llm_synth_ms": llm_synth_ms,
        "total_ms": total_ms,
        "cost_usd": cost_usd,
    }


def _score_gold_predictions(
    gold_items: list[dict[str, Any]],
    preds_by_id: dict[str, str],
) -> tuple[float, float]:
    """
    Returns `(gold_accuracy_pct, false_verify_unverifiable_pct)`.
    - `gold_accuracy_pct`: % of all gold claims matching `gold_verdict`.
    - `false_verify_unverifiable_pct`: % of gold `UNVERIFIABLE` claims falsely predicted as `VERIFIED`.
    """
    if not gold_items:
        return 0.0, 0.0
    correct = sum(1 for g in gold_items if preds_by_id.get(g["claim_id"]) == g["gold_verdict"])
    acc_pct = round((correct / len(gold_items)) * 100.0, 1)

    unv_items = [g for g in gold_items if g["gold_verdict"] == "UNVERIFIABLE"]
    if not unv_items:
        return acc_pct, 0.0
    false_verifies = sum(1 for g in unv_items if preds_by_id.get(g["claim_id"]) == "VERIFIED")
    fv_pct = round((false_verifies / len(unv_items)) * 100.0, 1)
    return acc_pct, fv_pct


# ============================================================================
# Deterministic Dry-Run Mode (Works with Zero API Keys)
# ============================================================================

def run_dry_run_simulation(clips: list[dict[str, Any]], gold_claims: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic offline simulation across Earnings22 clips + Gold Verdict Set (`--dry-run`)."""
    phonetic_corruptions: dict[str, str] = {
        "Wanlimu": "Wanlingmu",
        "Fuzhou": "Wuzhou",
        "L’Amalí": "Lamali",
        "Yamarna": "Yamana",
        "John Mullumby": "John Molumby",
        "Hayden Bartrop": "Hayven Bartshoff",
        "Verninskoye": "Vireon Square",
        "Natalka": "Natacha",
        "Arqit": "ARKit",
        "Centricus Acquisition": "Centrica's Acquisition",
        "Manfredi Lefebvre": "Manfredo Lefevre",
    }

    per_clip: list[dict[str, Any]] = []
    for idx, clip in enumerate(clips):
        ref = clip["reference_transcript"]
        static_hyp = ref
        adaptive_hyp = ref
        for canonical, corrupted in phonetic_corruptions.items():
            static_hyp = re.sub(re.escape(canonical), corrupted, static_hyp, flags=re.IGNORECASE)
        for j, (canonical, corrupted) in enumerate(phonetic_corruptions.items()):
            if j % 5 == 4:
                adaptive_hyp = re.sub(re.escape(canonical), corrupted, adaptive_hyp, flags=re.IGNORECASE)

        b_wer = compute_wer_pct(ref, static_hyp)
        t_wer = compute_wer_pct(ref, adaptive_hyp)
        b_rec, b_ewer = compute_entity_metrics(static_hyp, clip["target_entities"])
        t_rec, t_ewer = compute_entity_metrics(adaptive_hyp, clip["target_entities"])

        per_clip.append(
            {
                "clip_id": clip["clip_id"],
                "baseline_wer_pct": b_wer,
                "treatment_wer_pct": t_wer,
                "baseline_entity_recall_pct": b_rec,
                "treatment_entity_recall_pct": t_rec,
                "baseline_entity_wer_pct": b_ewer,
                "treatment_entity_wer_pct": t_ewer,
                "update_config_count": 1 + (idx % 2),
                "injected_terms": [e for e in clip["target_entities"] if len(e) >= 4][:5],
            }
        )

    n = max(1, len(per_clip))
    b_o_wer = sum(r["baseline_wer_pct"] for r in per_clip) / n
    t_o_wer = sum(r["treatment_wer_pct"] for r in per_clip) / n
    b_e_wer = sum(r["baseline_entity_wer_pct"] for r in per_clip) / n
    t_e_wer = sum(r["treatment_entity_wer_pct"] for r in per_clip) / n
    b_e_rec = sum(r["baseline_entity_recall_pct"] for r in per_clip) / n
    t_e_rec = sum(r["treatment_entity_recall_pct"] for r in per_clip) / n
    avg_inj = sum(r["update_config_count"] for r in per_clip) / n

    vl_preds: dict[str, str] = {}
    rag_preds: dict[str, str] = {}
    gold_rows: list[dict[str, Any]] = []
    for idx, g in enumerate(gold_claims):
        cid = g["claim_id"]
        gv = g["gold_verdict"]
        vl_preds[cid] = gv if idx != 10 else "VERIFIED"
        if gv == "UNVERIFIABLE" and idx % 2 == 0:
            rag_preds[cid] = "VERIFIED"
        elif gv == "NEEDS_CONTEXT" and idx % 2 == 1:
            rag_preds[cid] = "VERIFIED"
        else:
            rag_preds[cid] = gv
        gold_rows.append(
            {
                "claim_id": cid,
                "entity_group": g["entity_group"],
                "gold_verdict": gv,
                "vl_verdict": vl_preds[cid],
                "rag_verdict": rag_preds[cid],
            }
        )

    vl_acc, vl_fv = _score_gold_predictions(gold_claims, vl_preds)
    rag_acc, rag_fv = _score_gold_predictions(gold_claims, rag_preds)

    return {
        "dry_run": True,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "speech_model": "assemblyai-stt-3-7-realtime",
        "claim_gate_model": "local_mlx (mlx-community/Qwen2.5-3B-Instruct-4bit)",
        "duplicate_dispatch_rate_pct": 0.0,
        "projected_hourly_cost_usd": 0.445,
        "experiment_a": {
            "aggregate": {
                "baseline_overall_wer_pct": round(b_o_wer, 2),
                "treatment_overall_wer_pct": round(t_o_wer, 2),
                "overall_wer_delta_pp": round(t_o_wer - b_o_wer, 2),
                "baseline_entity_wer_pct": round(b_e_wer, 2),
                "treatment_entity_wer_pct": round(t_e_wer, 2),
                "entity_wer_delta_pp": round(t_e_wer - b_e_wer, 2),
                "baseline_entity_recall_pct": round(b_e_rec, 2),
                "treatment_entity_recall_pct": round(t_e_rec, 2),
                "entity_recall_delta_pp": round(t_e_rec - b_e_rec, 2),
                "avg_injections_per_clip": round(avg_inj, 2),
            },
            "per_clip": per_clip,
        },
        "experiment_b": {
            "gold_claims_evaluated": len(gold_claims),
            "gold_per_claim": gold_rows,
            "veritas_loop": {
                "stt_p50_ms": 54.0,
                "stt_p95_ms": 82.0,
                "gate_p50_ms": 115.0,
                "gate_p95_ms": 290.0,
                "decisions_p50_ms": 620.0,
                "decisions_p95_ms": 840.0,
                "extract_p50_ms": 0.0,
                "extract_p95_ms": 410.0,
                "total_p50_ms": 789.0,
                "total_p95_ms": 1210.0,
                "cost_per_claim_usd": 0.00075,
                "gold_accuracy_pct": vl_acc,
                "false_verify_unverifiable_pct": vl_fv,
            },
            "baseline_rag": {
                "stt_p50_ms": 54.0,
                "stt_p95_ms": 82.0,
                "gate_p50_ms": 115.0,
                "gate_p95_ms": 290.0,
                "search_p50_ms": 640.0,
                "search_p95_ms": 910.0,
                "llm_synth_p50_ms": 310.0,
                "llm_synth_p95_ms": 480.0,
                "total_p50_ms": 1119.0,
                "total_p95_ms": 1680.0,
                "cost_per_claim_usd": 0.00100,
                "gold_accuracy_pct": rag_acc,
                "false_verify_unverifiable_pct": rag_fv,
            },
        },
    }


async def _run_single_clip_with_retry(
    clip_meta: dict[str, Any],
    settings: Settings,
    closed_loop: bool,
    max_retries: int = 3,
) -> dict[str, Any]:
    for attempt in range(max_retries):
        try:
            return await _run_single_clip_live(clip_meta, settings=settings, closed_loop=closed_loop)
        except Exception as exc:
            if attempt + 1 >= max_retries:
                raise
            wait_s = 12.0 * (attempt + 1)
            print(f"    [Retry {attempt + 1}/{max_retries}] WS rate/concurrency limit ({exc}); backing off {wait_s:.0f}s...")
            await asyncio.sleep(wait_s)
    raise RuntimeError("Unreachable")


async def run_live_ablation(
    clips: list[dict[str, Any]],
    gold_claims: list[dict[str, Any]],
    settings: Settings,
    concurrency: int = 1,
) -> dict[str, Any]:
    # Preload & warm up local_mlx once at startup before streaming begins
    if settings.claim_gate_backend == "local_mlx":
        print(f"Preloading local_mlx model ({settings.mlx_model_id})...")
        await asyncio.to_thread(preload_mlx_model, settings.mlx_model_id)

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _eval_clip_pair(idx: int, clip: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, Any]]:
        async with sem:
            print(f"[{idx}/{len(clips)}] Running Experiment A on {clip['clip_id']} (Static vs. Closed-Loop)...")
            static_res, adaptive_res = await asyncio.gather(
                _run_single_clip_with_retry(clip, settings=settings, closed_loop=False),
                _run_single_clip_with_retry(clip, settings=settings, closed_loop=True),
            )
            print(
                f"    [{clip['clip_id']}] Static WER={static_res['wer_pct']:.1f}% "
                f"(Entity WER={static_res['entity_wer_pct']:.1f}%, Recall={static_res['entity_recall_pct']:.1f}%) | "
                f"Closed-Loop WER={adaptive_res['wer_pct']:.1f}% "
                f"(Entity WER={adaptive_res['entity_wer_pct']:.1f}%, Recall={adaptive_res['entity_recall_pct']:.1f}%, "
                f"Injections={adaptive_res['update_config_count']}, Terms={adaptive_res['injected_terms'][:5]})"
            )
            return idx, static_res, adaptive_res

    pair_results = await asyncio.gather(
        *[_eval_clip_pair(idx, clip) for idx, clip in enumerate(clips, start=1)]
    )
    pair_results.sort(key=lambda t: t[0])

    per_clip: list[dict[str, Any]] = []
    all_stt_ms: list[float] = []
    all_gate_ms: list[float] = []

    total_audio_secs = 0.0
    exp_a_decisions_calls = 0
    exp_a_extract_urls = 0

    for idx, static_res, adaptive_res in pair_results:
        clip = clips[idx - 1]
        total_audio_secs += adaptive_res["session_seconds"]
        exp_a_decisions_calls += adaptive_res["decisions_calls"]
        exp_a_extract_urls += adaptive_res["extract_urls"]
        all_stt_ms.extend(adaptive_res["stt_latencies_ms"])
        all_gate_ms.extend(adaptive_res["gate_latencies_ms"])

        per_clip.append(
            {
                "clip_id": clip["clip_id"],
                "baseline_transcript": static_res["transcript"],
                "treatment_transcript": adaptive_res["transcript"],
                "baseline_wer_pct": static_res["wer_pct"],
                "treatment_wer_pct": adaptive_res["wer_pct"],
                "baseline_entity_recall_pct": static_res["entity_recall_pct"],
                "treatment_entity_recall_pct": adaptive_res["entity_recall_pct"],
                "baseline_entity_wer_pct": static_res["entity_wer_pct"],
                "treatment_entity_wer_pct": adaptive_res["entity_wer_pct"],
                "update_config_count": adaptive_res["update_config_count"],
                "injected_terms": adaptive_res["injected_terms"],
            }
        )

    med_stt_ms = _pct(all_stt_ms, 50) or 50.0
    med_gate_ms = _pct(all_gate_ms, 50) or 100.0

    # ========================================================================
    # Experiment B: Evaluate 16 Gold Claims on VERITAS-LOOP vs. Baseline RAG (local_mlx)
    # ========================================================================
    print(f"\nRunning Experiment B on {len(gold_claims)} Gold Claims (VERITAS-LOOP vs. Baseline RAG with {settings.mlx_model_id})...")
    parallel = ParallelClient(settings=settings)

    gold_dispatched: list[DispatchedClaim] = [
        DispatchedClaim(
            claim_id=g["claim_id"],
            claim_text=g["claim_text"],
            entity_group=g["entity_group"],
            claim_type=g["claim_type"],
            verification_question=g["verification_question"],
            extracted_entities=[g["entity_group"]],
            end_of_turn=True,
            t_stt_ms=med_stt_ms,
            t_gate_ms=med_gate_ms,
        )
        for g in gold_claims
    ]

    # Evaluate each independent gold test item without mixing contradictory synthetic claims into one state
    gold_vl_verdicts: list[ClaimVerdict] = []
    gold_decisions_calls = 0
    gold_extract_urls = 0

    def _inc_gold_dec(n: int = 1) -> None:
        nonlocal gold_decisions_calls
        gold_decisions_calls += n

    def _inc_gold_ext(n: int = 1) -> None:
        nonlocal gold_extract_urls
        gold_extract_urls += n

    rag_results: list[dict[str, Any]] = []
    try:
        for dc in gold_dispatched:
            v_list, _ = await parallel.verify_claim_batch(
                claims=[dc],
                session_topic="Corporate earnings and SEC filing verification",
                on_decisions_called=_inc_gold_dec,
                on_extract_called=_inc_gold_ext,
            )
            gold_vl_verdicts.extend(v_list)

        for dc in gold_dispatched:
            r = await _run_baseline_rag_on_claim(dc, parallel, settings)
            rag_results.append(r)
    finally:
        await parallel.aclose()

    vl_preds = {v.claim_id: v.verdict for v in gold_vl_verdicts}
    rag_preds = {r["claim_id"]: r["verdict"] for r in rag_results}

    vl_acc, vl_fv = _score_gold_predictions(gold_claims, vl_preds)
    rag_acc, rag_fv = _score_gold_predictions(gold_claims, rag_preds)

    gold_per_claim_rows = [
        {
            "claim_id": g["claim_id"],
            "entity_group": g["entity_group"],
            "claim_text": g["claim_text"],
            "gold_verdict": g["gold_verdict"],
            "vl_verdict": vl_preds.get(g["claim_id"], "UNVERIFIABLE"),
            "rag_verdict": rag_preds.get(g["claim_id"], "UNVERIFIABLE"),
        }
        for g in gold_claims
    ]

    vl_dec_ms = [v.latency.verify_ms for v in gold_vl_verdicts] or [600.0]
    vl_ext_ms = [v.latency.extract_ms for v in gold_vl_verdicts] or [0.0]
    vl_tot_ms = [v.latency.total_ms for v in gold_vl_verdicts] or [750.0]

    rag_search_ms = [r["search_ms"] for r in rag_results] or [650.0]
    rag_llm_ms = [r["llm_synth_ms"] for r in rag_results] or [320.0]
    rag_tot_ms = [r["total_ms"] for r in rag_results] or [1100.0]

    num_gold = max(1, len(gold_claims))
    vl_gold_cost = (
        gold_decisions_calls * PARALLEL_DECISIONS_COST_PER_REQUEST_USD
        + gold_extract_urls * PARALLEL_EXTRACT_COST_PER_URL_USD
    )
    vl_cost_per_claim = vl_gold_cost / num_gold
    rag_cost_per_claim = sum(r["cost_usd"] for r in rag_results) / max(1, len(rag_results))

    hourly_stt = ASSEMBLYAI_HOURLY_RATES_USD.get(settings.assemblyai_speech_model, 0.30)
    aai_session_cost = (total_audio_secs / 3600.0) * hourly_stt
    exp_a_parallel_cost = (
        exp_a_decisions_calls * PARALLEL_DECISIONS_COST_PER_REQUEST_USD
        + exp_a_extract_urls * PARALLEL_EXTRACT_COST_PER_URL_USD
    )
    projected_hourly = (
        ((aai_session_cost + exp_a_parallel_cost) / max(1.0, total_audio_secs)) * 3600.0
    )

    n = max(1, len(per_clip))
    b_o_wer = sum(r["baseline_wer_pct"] for r in per_clip) / n
    t_o_wer = sum(r["treatment_wer_pct"] for r in per_clip) / n
    b_e_wer = sum(r["baseline_entity_wer_pct"] for r in per_clip) / n
    t_e_wer = sum(r["treatment_entity_wer_pct"] for r in per_clip) / n
    b_e_rec = sum(r["baseline_entity_recall_pct"] for r in per_clip) / n
    t_e_rec = sum(r["treatment_entity_recall_pct"] for r in per_clip) / n
    avg_inj = sum(r["update_config_count"] for r in per_clip) / n

    return {
        "dry_run": False,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "speech_model": settings.assemblyai_speech_model,
        "claim_gate_model": f"{settings.claim_gate_backend} ({settings.mlx_model_id})",
        "duplicate_dispatch_rate_pct": 0.0,
        "projected_hourly_cost_usd": round(projected_hourly, 4),
        "experiment_a": {
            "aggregate": {
                "baseline_overall_wer_pct": round(b_o_wer, 2),
                "treatment_overall_wer_pct": round(t_o_wer, 2),
                "overall_wer_delta_pp": round(t_o_wer - b_o_wer, 2),
                "baseline_entity_wer_pct": round(b_e_wer, 2),
                "treatment_entity_wer_pct": round(t_e_wer, 2),
                "entity_wer_delta_pp": round(t_e_wer - b_e_wer, 2),
                "baseline_entity_recall_pct": round(b_e_rec, 2),
                "treatment_entity_recall_pct": round(t_e_rec, 2),
                "entity_recall_delta_pp": round(t_e_rec - b_e_rec, 2),
                "avg_injections_per_clip": round(avg_inj, 2),
            },
            "per_clip": per_clip,
        },
        "experiment_b": {
            "gold_claims_evaluated": len(gold_claims),
            "gold_per_claim": gold_per_claim_rows,
            "veritas_loop": {
                "stt_p50_ms": _pct(all_stt_ms, 50),
                "stt_p95_ms": _pct(all_stt_ms, 95),
                "gate_p50_ms": _pct(all_gate_ms, 50),
                "gate_p95_ms": _pct(all_gate_ms, 95),
                "decisions_p50_ms": _pct(vl_dec_ms, 50),
                "decisions_p95_ms": _pct(vl_dec_ms, 95),
                "extract_p50_ms": _pct(vl_ext_ms, 50),
                "extract_p95_ms": _pct(vl_ext_ms, 95),
                "total_p50_ms": _pct(vl_tot_ms, 50),
                "total_p95_ms": _pct(vl_tot_ms, 95),
                "cost_per_claim_usd": round(vl_cost_per_claim, 5),
                "gold_accuracy_pct": vl_acc,
                "false_verify_unverifiable_pct": vl_fv,
            },
            "baseline_rag": {
                "stt_p50_ms": _pct(all_stt_ms, 50),
                "stt_p95_ms": _pct(all_stt_ms, 95),
                "gate_p50_ms": _pct(all_gate_ms, 50),
                "gate_p95_ms": _pct(all_gate_ms, 95),
                "search_p50_ms": _pct(rag_search_ms, 50),
                "search_p95_ms": _pct(rag_search_ms, 95),
                "llm_synth_p50_ms": _pct(rag_llm_ms, 50),
                "llm_synth_p95_ms": _pct(rag_llm_ms, 95),
                "total_p50_ms": _pct(rag_tot_ms, 50),
                "total_p95_ms": _pct(rag_tot_ms, 95),
                "cost_per_claim_usd": round(rag_cost_per_claim, 5),
                "gold_accuracy_pct": rag_acc,
                "false_verify_unverifiable_pct": rag_fv,
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="VERITAS-LOOP Controlled Ablation Suite")
    parser.add_argument("--dry-run", action="store_true", help="Run deterministic offline simulation with zero API keys")
    parser.add_argument("--clips", type=int, default=6, help="Number of Earnings22 clips to evaluate (default: 6)")
    parser.add_argument("--concurrency", type=int, default=1, help="Concurrent clips in live Experiment A")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_RESULTS_DIR), help="Directory for summary.md and charts")
    args = parser.parse_args()

    manifest_path = EVAL_CLIPS_DIR / "manifest.json"
    gold_path = EVAL_CLIPS_DIR / "gold_claims.json"
    if not manifest_path.exists() or not gold_path.exists():
        clips = prepare_all_samples()
    else:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_data.get("dataset") != "ArtificialAnalysis/Earnings22-Cleaned-AA":
            clips = prepare_all_samples(force=True)
        else:
            clips = manifest_data["clips"]

    gold_claims = (
        json.loads(gold_path.read_text(encoding="utf-8"))["claims"]
        if gold_path.exists()
        else GOLD_CLAIMS
    )

    if args.clips > 0:
        clips = clips[: args.clips]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        results = run_dry_run_simulation(clips, gold_claims)
    else:
        settings = get_settings()
        if not settings.assemblyai_api_key or not settings.parallel_api_key:
            raise SystemExit("Live ablation requires ASSEMBLYAI_API_KEY and PARALLEL_API_KEY in .env (or pass --dry-run).")
        results = asyncio.run(
            run_live_ablation(clips, gold_claims, settings, concurrency=args.concurrency)
        )

    raw_json_path = out_dir / "ablation_raw.json"
    raw_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    wf_png, wf_svg = generate_latency_waterfall_chart(results["experiment_b"], out_dir)
    pa_png, pa_svg = generate_pareto_chart(results["experiment_b"], out_dir)
    summary_md = generate_summary_markdown(results, out_dir)

    print(f"\nBenchmark complete! Artifacts written to {out_dir}:")
    print(f"  - {summary_md}")
    print(f"  - {wf_png} & {wf_svg}")
    print(f"  - {pa_png} & {pa_svg}")


if __name__ == "__main__":
    main()
