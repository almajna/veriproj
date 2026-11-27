# VERITAS-LOOP — Real-Time Claim Verifier with Closed-Loop Web-to-STT Adaptation

## 0. Agent Operating Instructions (READ FIRST)

You are building VERITAS-LOOP from scratch to completion: backend, automated tests, a browser-verified UI, and an offline ablation benchmark harness. Execute the phases in Section 6 in order and do not skip verification gates.

### 0.1 Source of truth
- Every API name, model ID, endpoint, field name, price and limit in this spec is **unverified**. The live docs below are the source of truth. Where they disagree with this spec, follow the docs and log the difference in the Phase 1 plan artifact.
- If a required capability does not exist in the docs (for example, mid-stream `UpdateConfiguration` on AssemblyAI, or the Parallel `/v1/decisions` endpoint), **stop after Phase 1** and report what is missing and the closest available substitute. Do not invent an API.

### 0.2 Mandatory pre-flight documentation fetch
Before writing any API client code, fetch and read:
1. AssemblyAI coding-agent reference: `https://www.assemblyai.com/docs/coding-agent-prompts`
2. AssemblyAI Streaming WebSocket spec: `https://www.assemblyai.com/docs/streaming/api-spec/streaming-websocket`
3. AssemblyAI prompting and keyterms: `https://www.assemblyai.com/docs/streaming/prompting-and-keyterms`
4. Parallel docs index: `https://docs.parallel.ai/llms.txt`
5. Parallel Decisions quickstart: `https://docs.parallel.ai/decisions/decisions-quickstart`

### 0.3 Environment variables (`.env`, never committed)
| Variable | Required | Notes |
|---|---|---|
| `ASSEMBLYAI_API_KEY` | Yes | Server-side only; never sent to the browser |
| `PARALLEL_API_KEY` | Yes | Server-side only |
| `CLAIM_GATE_BACKEND` | No | `local_mlx` \| `openai_compatible` \| `heuristic`. Default `local_mlx` on Apple Silicon, automatic fallback to `heuristic` |
| `LLM_API_KEY`, `LLM_BASE_URL` | No | Only for a cloud claim-gate model or the naive-RAG baseline |

Create `.env.example` with placeholder values and add `.env` to `.gitignore` in Phase 1.

---

## 1. Objective

Build a real-time split-screen web HUD that:
1. Ingests live mic audio or a replayed recording (earnings calls, founder pitches, technical podcasts).
2. Detects verifiable factual and numerical claims mid-conversation.
3. Verifies each claim against the live web with primary-source citations and calibrated confidence.
4. Feeds domain entities discovered during verification (names, tickers, acronyms, product and drug names) back into the active speech recognizer, so later transcription of those terms improves during the same session.

### 1.1 What makes this project different (build priorities)
1. **Closed-loop web-to-STT feedback.** Standard pipelines are one-way (audio → STT → web). Here, entities found by web verification are injected back into the live STT session via `UpdateConfiguration` (`prompt` + `keyterms_prompt`). This loop is the core feature; build it first-class and make it visible in the UI.
2. **Single-shot decision verification instead of an agentic RAG loop.** One batched Parallel Decisions call per claim group, with selective escalation to `/v1/extract`, instead of a multi-step search-and-synthesize agent.
3. **Calibrated abstention.** Refusals and low-probability answers become `UNVERIFIABLE` or `NEEDS_CONTEXT`, never a forced verdict.
4. **Controlled ablations.** The benchmark suite (Section 5) produces measured numbers, not just a demo.

---

## 2. Quantitative Targets (measure and log all of these)

| Metric | Target | How it is measured |
|---|---|---|
| STT partial/turn latency (p50) | ≤ 250 ms | Audio chunk timestamp → AssemblyAI turn event received |
| Claim gate latency (p50) | ≤ 120 ms | Turn received → structured claim JSON emitted |
| Verification latency (p50) | ≤ 800 ms | Claim dispatch → Parallel Decisions response parsed |
| Glass-to-glass verdict (p50) | ≤ 1,250 ms | End of spoken claim → HUD card rendered with citations |
| Duplicate dispatch rate | 0% | No duplicate Parallel calls for revised partials of the same claim |
| Closed-loop entity WER delta | Report exact % | Ablation: static STT vs. web-adaptive STT on 10+ domain clips |
| Cost per hour of audio | ≤ $0.65/hr | Logged from actual AssemblyAI duration + Parallel request count, using prices confirmed in Phase 1 |

---

## 3. Architecture

Pipeline, in order:

1. **Audio source** — mic, system audio, or WAV/MP3/MP4 replay streamer. Output: 16 kHz PCM s16le chunks of 50–100 ms.
2. **AssemblyAI Streaming v3 WebSocket** — `wss://streaming.assemblyai.com/v3/ws`, `speech_model=assemblyai-stt-3-7-realtime`. Emits partial turns, end-of-turn events.
3. **Speculative claim gate + deduplicator** — rolling 3-turn context buffer; filters filler, opinions, predictions and hedging; emits atomic verifiable claims with `entity_group` and fingerprint; suppresses duplicates.
4. **Parallel verification engine** — claims sharing an `entity_group` are coalesced in a **400 ms window** (or flushed at end-of-turn, whichever comes first) into one `POST /v1/decisions` request. Selective escalation to `POST /v1/extract`.
5. Verification results fan out to two consumers:
   - **5a. Closed-loop entity feedback controller** — extracts proper nouns, tickers, acronyms and people from citations; maintains an LRU registry (≤ 100 terms, each ≤ 50 chars); sends `UpdateConfiguration` back to the AssemblyAI WebSocket (step 2); throttled to at most one update per 5 s, or sooner once ≥ 3 new entities are queued.
   - **5b. Frontend HUD** — transcript with claim highlights and injected-term badges, verdict cards, live latency waterfall and cost meter.

```
Audio source
   │ 16 kHz PCM chunks
   ▼
AssemblyAI v3 WS  ◄──────────── UpdateConfiguration (prompt + keyterms) ──┐
   │ partial / end-of-turn                                                │
   ▼                                                                      │
Claim gate + dedup                                                        │
   │ claims (coalesced 400 ms by entity_group)                            │
   ▼                                                                      │
Parallel /v1/decisions ──► (escalate) /v1/extract                         │
   │                                                                      │
   ├──► Entity feedback controller ───────────────────────────────────────┘
   └──► Frontend HUD
```

---

## 4. Component Specifications

### 4.1 Backend (`backend/`, Python 3.11+, FastAPI + asyncio)

```
backend/
├── app/
│   ├── main.py            # FastAPI app; WS endpoint /ws/session; REST replay endpoints
│   ├── config.py          # Pydantic settings, cost tables, thresholds
│   ├── audio_replay.py    # Real-time paced 16 kHz PCM streamer from MP3/WAV/MP4 (1x or Nx speed)
│   ├── stt_client.py      # Async WS client for AssemblyAI v3 + UpdateConfiguration sender
│   ├── claim_gate.py      # Claim extractor + fingerprint deduplicator
│   ├── parallel_client.py # Async HTTPX client: /v1/decisions, /v1/search, /v1/extract
│   ├── feedback_loop.py   # Entity extractor + LRU keyterm registry + prompt updater
│   ├── telemetry.py       # Per-claim latency waterfall (t_audio, t_stt, t_gate, t_verify, t_render) + $ meter
│   └── models.py          # Strict Pydantic schemas: events, claims, verdicts, feedback diffs
├── benchmarks/
│   ├── download_samples.py  # Fetch/prepare public test clips, or generate synthetic fixtures
│   ├── run_ablation.py      # Experiments A and B (Section 5)
│   └── report_generator.py  # Markdown tables + matplotlib PNG/SVG charts
└── tests/
    ├── test_feedback_loop.py    # ≤100 terms, ≤50 chars, dedup, cooldown
    ├── test_claim_gate.py       # Opinion rejection, numeric extraction, revision dedup
    ├── test_parallel_client.py  # Mocked Decisions API incl. refusal + probability thresholds
    └── test_e2e_replay.py       # Recorded clip end-to-end, mocked or live APIs
```

#### 4.1.1 `stt_client.py` — AssemblyAI Streaming v3
- Connect to `wss://streaming.assemblyai.com/v3/ws?sample_rate=16000&speech_model=assemblyai-stt-3-7-realtime`. Config toggle for `assemblyai-stt-3-7-realtime-agent` and `universal-3-6-pro`.
- Auth: `Authorization: <ASSEMBLYAI_API_KEY>` header, server-side only.
- Handle `Begin`, `Turn` (partial and `end_of_turn`) and `Termination` events. Always send `{"type": "Terminate"}` on shutdown.
- Mid-stream configuration updates:
  ```json
  {
    "type": "UpdateConfiguration",
    "prompt": "<1–2 sentence live topic/speaker context>",
    "keyterms_prompt": ["<term1>", "<term2>"]
  }
  ```
- Hard guardrails on `keyterms_prompt`:
  - At most 100 unique terms. Evict by LRU weighted by recency and entity frequency.
  - Each term at most 50 characters.
  - Exclude stop words and generic English. Prioritize proper nouns, tickers, product names, drug/chemical names, acronyms, executive surnames.
  - Log every update diff (`added_terms`, `evicted_terms`, `updated_prompt`, `timestamp_ms`) and emit it to the frontend.

#### 4.1.2 `claim_gate.py` — Speculative claim gate
- Latency target ≤ 120 ms p50.
- Pluggable backends:
  - `local_mlx`: `mlx-lm` with a small quantized instruct model (e.g. `Qwen2.5-3B-Instruct-4bit`), JSON-constrained output.
  - `openai_compatible`: fast cloud endpoint (e.g. Gemini Flash, Groq, OpenAI mini) with strict JSON schema.
  - `heuristic`: regex + spaCy/rule-based; zero cost; used for unit tests and offline dev.
- Input: `current_turn`, `last_3_turns`, `session_topic`.
- Output:
  ```json
  {
    "claims": [
      {
        "claim_text": "NVIDIA's Q3 data center revenue grew 112% year over year",
        "entity_group": "NVIDIA",
        "claim_type": "numeric | product_spec | corporate_event | date_milestone",
        "verification_question": "Did NVIDIA's most recent Q3 data center revenue grow approximately 112% year over year?",
        "extracted_entities": ["NVIDIA", "Q3 data center revenue"]
      }
    ]
  }
  ```
- Deduplication:
  - Fingerprint = normalized token shingles of `entity_group` + normalized numbers + key nouns.
  - If a finalized turn rewords a claim already dispatched from a partial (Jaccard ≥ 0.70, identical numbers): suppress re-dispatch.
  - If a number changes (e.g. "12%" corrected to "112%"): dispatch a new verification linked to the original `claim_id`.

#### 4.1.3 `parallel_client.py` — Verification and escalation
- Coalescing: claims with the same `entity_group` within 400 ms (or until end-of-turn) go into ONE `POST https://api.parallel.ai/v1/decisions` call. Header: `x-api-key: $PARALLEL_API_KEY`.
- Per claim, ask a `choice` question with options `["VERIFIED", "DISPUTED", "PARTIALLY_TRUE", "UNVERIFIABLE"]`. For numeric claims, optionally add a yes/no question on numerical precision (confirm the exact question type name in the docs).
- Include the current date and speaker/company/topic context in the request's shared state field.
- Verdict mapping (single source of truth for all thresholds):
  | Verdict | Condition |
  |---|---|
  | `VERIFIED` | choice = `VERIFIED` and probability ≥ 0.75 |
  | `DISPUTED` | choice = `DISPUTED` and probability ≥ 0.75 |
  | `NEEDS_CONTEXT` | choice = `PARTIALLY_TRUE`, or top probability in [0.50, 0.75) |
  | `UNVERIFIABLE` | refusal, or top probability < 0.50 |
- Refusals: a `{"type": "refusal"}` answer is NEVER mapped to `DISPUTED` or false. It is `UNVERIFIABLE`.
- Escalation: when a `numeric` or filing-related claim ends as `NEEDS_CONTEXT` or `UNVERIFIABLE` AND its citations include a primary source (SEC filing, earnings release, official pricing/docs page), call `POST https://api.parallel.ai/v1/extract` on the top primary URL to pull the exact supporting quote for the HUD card.
- Feedback extraction: parse citation titles, URLs and excerpts for high-signal entities and push them to `feedback_loop.py`.

### 4.2 Frontend HUD (`frontend/`, Next.js + TypeScript + Tailwind CSS)

Visual direction: Bloomberg Terminal meets Linear. High contrast, monospace telemetry, no purple AI gradients. Layout must work for recording a 35-second split-screen demo.

1. **Top telemetry bar (always visible)**
   - Rolling p50/p95 waterfall: `STT: 148ms | Gate: 64ms | Verify: 540ms | Total: 752ms`
   - Session cost meter: `Session Cost: $0.014 (AAI: $0.011 | Parallel: $0.003)`
   - Mode toggle: `Live Mic` | `Replay Clip` | `A/B Mode (Static vs. Closed-Loop)`
   - `Dynamic Keyterms: ON / OFF` toggle, so the demo can show the loop's effect.
2. **Left pane (45%): source media + live transcript**
   - Synced `<video>`/`<audio>` player for replays; waveform visualizer for live mic.
   - Streaming transcript with speaker diarization badges.
   - Claims underlined and color-coded by verdict, clickable.
   - Cyan badge on words boosted via `UpdateConfiguration`.
   - Collapsible **Live Vocabulary drawer** at the bottom showing current `keyterms_prompt` pills, flashing green when new terms are injected.
3. **Right pane (55%): verdict feed**
   - Cards animate in with a per-card latency badge (e.g. `740ms`) and confidence bar (e.g. `91%`).
   - Status pill colors: `VERIFIED` emerald, `DISPUTED` rose, `NEEDS CONTEXT` amber, `UNVERIFIABLE` slate.
   - Card content: spoken quote → verdict summary → citation chips (favicon + title + hover excerpt).
   - Filter bar: `All` | `Disputed Only` | `Verified`.
4. **Demo Replay Fixture button** — replays a pre-recorded telemetry trace with no API keys required.

---

## 5. Offline Ablation and Benchmark Suite (`backend/benchmarks/`)

`run_ablation.py` runs two controlled experiments on `data/eval_clips/` (audio clips with reference transcripts or reference entity lists).

### Experiment A — Closed-loop STT accuracy
- Run each clip twice through AssemblyAI v3 streaming:
  - **Baseline:** static session, no mid-stream `UpdateConfiguration`.
  - **Treatment:** closed-loop session with Parallel-discovered entities injected mid-stream.
- Report: overall WER, domain entity recall / entity WER (proper nouns, tickers, acronyms, product names), number of `UpdateConfiguration` injections per clip.

### Experiment B — Latency and cost Pareto
- Run the same extracted claims through:
  - **VERITAS-LOOP:** batched Parallel Decisions + selective Extract.
  - **Baseline RAG:** Parallel Search + one standard LLM synthesis call.
- Report latency (p50/p95 by stage), cost per claim, and verdict agreement between the two.

### Outputs
- `benchmarks/results/summary.md`
- Latency waterfall stacked bar chart (p50 and p95 by stage), PNG + SVG.
- Cost vs. latency vs. agreement scatter / Pareto chart, PNG + SVG.
- `run_ablation.py --dry-run` must work with no API keys.

---

## 6. Phased Execution Plan

### Phase 1 — Planning and live schema verification
- Fetch all five documentation URLs in Section 0.2.
- Produce an implementation plan artifact that confirms:
  - Exact AssemblyAI v3 WebSocket parameters, event names, and `UpdateConfiguration` schema and limits.
  - Exact Parallel `/v1/decisions` and `/v1/extract` request/response schemas, question types, refusal format, and pricing.
  - Every place this spec disagreed with the docs.
- Scaffold `backend/`, `frontend/`, `.env.example`, `.gitignore`.
- **Gate:** if a required API capability is missing, stop here and report (Section 0.1).

### Phase 2 — Backend core + unit tests
- Implement `stt_client.py`, `claim_gate.py`, `parallel_client.py`, `feedback_loop.py`, `audio_replay.py`, `telemetry.py`, `main.py`, `models.py`.
- All `pytest` tests pass, including: mocked refusal handling, 100-term / 50-char keyterm caps, cooldown throttling, duplicate-partial suppression, number-change re-dispatch.
- If API keys are present, run a live smoke test with `audio_replay.py` on a 30-second clip and print the real per-stage latency breakdown.

### Phase 3 — Frontend HUD + browser verification
- Build the Next.js HUD streaming from `/ws/session`.
- Include the Demo Replay Fixture (no keys) and full live replay mode with real audio/video files.
- Start backend and frontend, open the app in the browser, trigger a replay, and verify:
  - Zero console errors.
  - Verdict cards, latency waterfall, cost meter and keyterm drawer render and update.
- Capture a screenshot artifact.

### Phase 4 — Benchmark harness + release docs
- Build `run_ablation.py` and `report_generator.py`.
- Verify `--dry-run`. If keys and clips are present, run a 3-clip validation pass and generate `summary.md` and charts.
- Write `README.md` with: architecture diagram, one-command startup (`make dev`), exact benchmark reproduction commands, and a cost estimator showing how to reproduce results for under $5.
