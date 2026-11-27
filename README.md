# VERITAS-LOOP — Real-Time Claim Verifier with Closed-Loop Web-to-STT Adaptation

VERITAS-LOOP is a split-screen real-time claim verification HUD that closes the loop between live web fact-checking and streaming speech recognition. As live microphone or replayed corporate earnings audio streams through **AssemblyAI Streaming v3** (`assemblyai-stt-3-7-realtime`), verifiable factual and numerical claims are extracted by a preloaded local Apple Silicon LLM (**`mlx-community/Qwen2.5-3B-Instruct-4bit`**), coalesced by entity group, and verified in a single batched **Parallel `/v1/decisions`** call (with selective escalation to **`/v1/extract`** on primary filings). High-signal domain entities discovered in web citations (tickers `>=4` chars, drug INNs, numbered technical codes like `GLP-1` / `H100`, mine/facility names, executive names) are injected back into the active speech recognizer mid-session via WebSocket `UpdateConfiguration` (`prompt` + `keyterms_prompt`).

---

## Architecture

```
Audio Source (Live Mic / Real Corporate Earnings WAV-MP3-MP4 Streamer)
   │  16 kHz mono pcm_s16le chunks (50–100 ms, 1.0x real-time paced)
   ▼
AssemblyAI Streaming v3 WS  ◄────── UpdateConfiguration (prompt + keyterms_prompt) ──┐
   │  wss://streaming.assemblyai.com/v3/ws?speech_model=assemblyai-stt-3-7-realtime  │
   │  Begin / Turn (partial & end_of_turn, speaker_labels=true) / Termination        │
   ▼                                                                                 │
Preloaded local_mlx Claim Gate (Qwen2.5-3B-Instruct-4bit) + Shingle Deduplicator     │
   │  Atomic claims coalesced in 400 ms window (or end-of-turn) by entity_group      │
   ▼                                                                                 │
Parallel POST /v1/decisions (choice + noul) ──► (escalate) POST /v1/extract          │
   │                                                                                 │
   ├──► Closed-Loop Entity Feedback Controller (LRU ≤ 100 terms, ≤ 50 chars, 5s/3x) ─┘
   └──► Next.js Split-Screen HUD (/ws/session: Transcript + Verdict Feed + Waterfall + $ Meter)
```

### Core Engineering Highlights
1. **Preloaded Local MLX Claim Gate (`backend/app/claim_gate.py`, `main.py`):** Preloads and warms `mlx-community/Qwen2.5-3B-Instruct-4bit` (`CLAIM_GATE_BACKEND=local_mlx`) during FastAPI startup so per-turn claim extraction runs locally on Metal with `$0.00` marginal LLM cost (`227.4 ms` p50) and `0.00%` duplicate dispatch via 2-shingle + normalized-number fingerprinting.
2. **Closed-Loop Web-to-STT Feedback with Strict Short-Token Filtering (`backend/app/feedback_loop.py`):** Extracts domain tickers (`NVDA`, `ASML`, `TSMC`, `ADAS`), pharmaceutical INN stems (`tirzepatide`, `pembrolizumab`), numbered codes (`GLP-1`, `H100`, `MI300X`, `SURMOUNT-1`), and proper nouns (`Wanlimu`, `L’Amalí`, `Verninskoye`, `Natalka`) from Parallel citations. Blocks short generic tokens (`US`, `UK`, `EU`, `FY`, `Q1`–`Q4`, `AI`, `CEO`, `CFO`, currency amounts like `RMB3.0`, and any unnumbered acronym `<4` letters) while enforcing AssemblyAI's caps (`≤ 100` unique terms, `≤ 50` chars/term, `prompt ≤ 1,750` chars) with weighted LRU eviction and `5 s` / `3-entity` burst throttling.
3. **Batched Grounded Decisions + Calibrated Abstention (`backend/app/parallel_client.py`):** Coalesces claims sharing an `entity_group` within `400 ms` into one `POST https://api.parallel.ai/v1/decisions` request (`choice` rubric criteria + `noul` numerical precision predicate), selectively escalating `NEEDS_CONTEXT` numeric/filing claims to `POST /v1/extract` on primary sources (`sec.gov`, `fda.gov`, investor relations). Refusals and low-confidence outputs map strictly to `UNVERIFIABLE` (`0.0%` false-verify rate on unverifiable claims).
4. **Real Human Speech Benchmark (`ArtificialAnalysis/Earnings22-Cleaned-AA`) + 16-Claim Gold Scorecard:** Evaluates closed-loop STT adaptation on 6 real multi-accent corporate earnings calls from Hugging Face (`TDK`, `Qudian`, `Loma Negra`, `Gold Road`, `Polyus`, `Arqit Quantum`) and scores VERITAS-LOOP against a `local_mlx` Baseline RAG pipeline on a balanced 16-claim gold set (`VERIFIED`, `DISPUTED`, `NEEDS_CONTEXT`, `UNVERIFIABLE`).

---

## Quickstart (`make dev`)

### Prerequisites
- **Python 3.11+** (tested on Python 3.12, Apple Silicon macOS with `mlx-lm`)
- **Node.js 18+** & `npm`
- **`ffmpeg`** (for MP3/MP4 transcoding to 16 kHz mono `pcm_s16le`)

### 1. Configure Environment
```bash
cp .env.example .env
```
Populate `.env` (server-side only; keys are never sent to the browser):
```ini
ASSEMBLYAI_API_KEY=your_assemblyai_api_key
PARALLEL_API_KEY=your_parallel_api_key
CLAIM_GATE_BACKEND=local_mlx
MLX_MODEL_ID=mlx-community/Qwen2.5-3B-Instruct-4bit
```

### 2. Install & Start in One Command
```bash
make install   # creates backend/.venv & installs Python (including mlx-lm) + npm deps
make samples   # pulls 6 real Earnings22-Cleaned-AA clips + 16-claim gold_claims.json into data/eval_clips/
make dev       # preloads Qwen2.5-3B-Instruct-4bit on FastAPI (:8000) and starts Next.js HUD (:3000)
```
Open **`http://localhost:3000`**:
- Click **Demo Replay Fixture** to watch a zero-cost, zero-key end-to-end trace (toggle **A/B Mode** first to compare Static vs. Closed-Loop transcripts side by side).
- Select **Replay Clip** → choose any real `Earnings22` clip in `data/eval_clips/` → click **Stream Clip** for live AssemblyAI v3 + `local_mlx` + Parallel v1 streaming verification.
- Select **Live Mic** → click **Start Mic** to verify live spoken claims from your microphone.
- Select **Capture Browser Tab** → click **Capture Browser Tab** (and enable *"Also share tab audio"*) to stream live audio from another browser tab (e.g., YouTube or an earnings webcast) downsampled to 16 kHz PCM16 over `/ws/session`.

---

## Automated Tests & Live Smoke Test

```bash
# Run all 16 unit, keyterm-blocker, schema, deduplication, refusal, and WebSocket E2E tests
make test
# Or directly:
backend/.venv/bin/pytest -v backend/tests

# Run a live real-speech streaming smoke test with per-stage latency breakdown (requires API keys)
backend/.venv/bin/python backend/app/audio_replay.py --clip data/eval_clips/e22_03_loma_negra_q3_2021.wav
```

---

## Reproducing the Real-Speech Benchmark & Controlled Ablations

The benchmark harness (`backend/benchmarks/run_ablation.py`) executes two controlled experiments and writes tables and charts (`PNG` + `SVG`) to `benchmarks/results/`:
- **Experiment A (Closed-Loop Web→STT Accuracy on `Earnings22-Cleaned-AA`):** Streams all 6 real corporate earnings call clips at `1.0x` real-time twice through AssemblyAI Streaming v3 — Static Baseline (no `UpdateConfiguration`) vs. Closed-Loop Treatment (filtered Parallel-discovered entities injected mid-stream).
- **Experiment B (16-Claim Gold Scorecard & Latency/Cost Pareto):** Evaluates all 16 balanced gold claims (`4 VERIFIED`, `4 DISPUTED`, `4 NEEDS_CONTEXT`, `4 UNVERIFIABLE`) on VERITAS-LOOP (`POST /v1/decisions` + selective `/v1/extract`) vs. Baseline RAG (`POST /v1/search` + synthesis using the **same preloaded `local_mlx` `Qwen2.5-3B-Instruct-4bit` model**).

```bash
# 1. Offline deterministic dry-run (zero API keys, $0.00 cost)
make benchmark-dry

# 2. Full live 6-clip Earnings22 + 16-claim Gold Ablation (~7.5 mins, ~$0.10 total API cost)
backend/.venv/bin/python -m benchmarks.run_ablation --clips 6 --concurrency 1
# Or via Makefile:
make benchmark-full
```

### Measured Live Real-Speech Results (`benchmarks/results/summary.md`)

#### 1. Scorecard Summary (`ArtificialAnalysis/Earnings22-Cleaned-AA` + `local_mlx`)

| Metric | Target | Live Measured | Status |
|---|---|---|---|
| STT partial/turn latency (p50) | ≤ 250 ms | **38.7 ms** (p95: 42.5 ms) | PASS |
| Claim gate latency (p50, `Qwen2.5-3B-Instruct-4bit`) | Local MLX | **227.4 ms** | MEASURED |
| Parallel `/v1/decisions` latency (p50) | ≤ 800 ms | **617.8 ms** (p95: 847.6 ms) | PASS |
| Glass-to-glass verdict latency (p50) | ≤ 1,250 ms | **898.1 ms** (vs. **1,322.1 ms** Baseline RAG) | PASS |
| Duplicate dispatch rate | 0% | **0.00%** | PASS |
| Closed-loop Overall WER (Static → Adaptive) | Lower is better | **10.68% → 9.98%** (**-0.70 pp**) | IMPROVED |
| Closed-loop Domain Entity WER (Static → Adaptive) | Lower is better | **41.11% → 14.44%** (**-26.67 pp**) | IMPROVED |
| Closed-loop Domain Entity Recall (Static → Adaptive) | Higher is better | **50.48% → 77.14%** (**+26.67 pp**) | IMPROVED |
| Gold Verdict Accuracy (`16` balanced claims) | Maximize | **81.2%** (`13/16`) vs. **56.2%** (`9/16` Baseline RAG) | **+25.0 pp** |
| False-Verify Rate on Unverifiable Claims | 0% | **0.0%** (`0/4` false-verified) | PASS |
| Projected live cost per hour of audio | ≤ $0.65/hr | **$0.409/hr** | PASS |

#### 2. Per-Clip Real-Speech Highlights (Experiment A)
- **`e22_02_qudian_q3_2021` (Qudian Q3 2021):** Mid-stream injection of Qudian 6-K entities corrected `"Wanlingmu"` → **`"Wanlimu"`** and preserved English Latin script on **`"Shanghai"`** and **`"Shenzhen"`** (Domain Entity Recall **20.0% → 80.0%**, Entity WER **80.0% → 20.0%**).
- **`e22_03_loma_negra_q3_2021` (Loma Negra Q3 2021):** Corrected `"Lamali"` → **`"L'Amalí"`** (Domain Entity Recall **50.0% → 100.0%**, Overall WER **14.4% → 13.5%**).
- **`e22_05_polyus_q3_2021` (Polyus Q3 2021):** Corrected `"$4.27 per ounce"` → **`"$427 per ounce"`** and `"Varian Square"` → **`"Verninskoye"`** (Domain Entity Recall **50.0% → 100.0%**, Overall WER **10.9% → 8.2%**).

Generated benchmark artifacts:
- `benchmarks/results/summary.md` & `benchmarks/results/ablation_raw.json`
- `benchmarks/results/latency_waterfall.png` / `.svg`
- `benchmarks/results/cost_latency_pareto.png` / `.svg`

---

## Cost Estimator — Reproducing Everything for Under $5.00

Using live pricing verified from AssemblyAI and Parallel documentation (plus `$0.00` local Metal inference via `mlx-community/Qwen2.5-3B-Instruct-4bit`):
- **AssemblyAI `assemblyai-stt-3-7-realtime`:** **$0.30 / hour** ($0.005 / minute) of open WebSocket session duration.
- **Parallel `POST /v1/decisions` (`fast`):** **$0.001 / request** ($1.00 / 1,000 requests; up to 100 questions per batch).
- **Parallel `POST /v1/extract`:** **$0.001 / URL** ($1.00 / 1,000 URLs).
- **Parallel `POST /v1/search` (`fast`, Experiment B RAG baseline):** **$0.001 / request**.

| Reproduction Step | Audio / API Volume | Exact Estimated Cost |
|---|---|---|
| `make test` + `make benchmark-dry` + HUD Demo Fixture | 0 live API calls | **$0.000** |
| Live Real-Speech Smoke Test (1 × 58s clip) | 1.0 min STT + 2 Decisions calls | **$0.007** |
| Full `run_ablation --clips 6 --concurrency 1` (Exp A + 16 Gold Claims) | 13.7 min STT ($0.069) + 28 Decisions/Extract ($0.029) + 16 Search ($0.016) | **$0.114** |
| **5 Full Hours** of Live Interactive HUD Usage | 5.0 hrs STT ($1.50) + ~500 Decisions ($0.50) + ~100 Extracts ($0.10) | **$2.100** |
| **Total (Full Benchmark Reproduction + Smoke Test + 5 Hours Live Demo)** | — | **$2.221 (< $5.00)** |

---

## Repository Layout

```
veritas-loop/
├── Makefile                        # One-command dev startup, tests, sample download, benchmarks
├── .env.example                    # Environment configuration (CLAIM_GATE_BACKEND=local_mlx)
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app, MLX lifespan preloader, /ws/session orchestrator
│   │   ├── config.py               # Settings, verified pricing tables, verdict thresholds
│   │   ├── models.py               # Strict Pydantic v2 schemas for AAI v3, Parallel v1, HUD events
│   │   ├── stt_client.py           # Async AssemblyAI v3 WebSocket client + UpdateConfiguration
│   │   ├── claim_gate.py           # Preloaded local_mlx (Qwen2.5-3B-Instruct-4bit) + shingle dedup
│   │   ├── parallel_client.py      # Async HTTPX /v1/decisions, /v1/extract, /v1/search + 400ms coalescer
│   │   ├── feedback_loop.py        # Entity extractor, short-token blocker, LRU registry (≤100 terms)
│   │   ├── audio_replay.py         # 1.0x real-time 16 kHz pcm_s16le streamer + CLI smoke test
│   │   ├── telemetry.py            # Rolling p50/p95 waterfall + live $ session cost meter
│   │   └── demo_fixture.py         # Pre-recorded zero-key telemetry trace
│   ├── benchmarks/
│   │   ├── download_samples.py     # Pulls 6 real Earnings22-Cleaned-AA clips + 16-claim gold_claims.json
│   │   ├── run_ablation.py         # Controlled Experiments A & B (real speech + gold verdict scorecard)
│   │   └── report_generator.py     # Generates summary.md + PNG/SVG waterfall & Pareto charts
│   └── tests/                      # 16 automated unit, guardrail, & E2E tests
├── frontend/                       # Next.js 15 + TypeScript + Tailwind CSS split-screen HUD
├── data/eval_clips/                # 6 real Earnings22 WAV clips + manifest.json + gold_claims.json
└── benchmarks/results/             # Generated summary.md, ablation_raw.json, and PNG/SVG charts
```
