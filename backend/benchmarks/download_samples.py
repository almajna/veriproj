"""Pull 6 real corporate earnings call clips & cleaned transcripts from ArtificialAnalysis/Earnings22-Cleaned-AA on Hugging Face + Gold Verdict Set."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_CLIPS_DIR = REPO_ROOT / "data" / "eval_clips"
HF_DATASET_ID = "ArtificialAnalysis/Earnings22-Cleaned-AA"

# Six real human corporate earnings call segments from ArtificialAnalysis/Earnings22-Cleaned-AA.
# Each window cuts cleanly at verified >=0.5s silence boundaries and extracts the exact verbatim
# human-cleaned substring from `earnings22_cleaned_aa_v1.jsonl`.
EARNINGS22_CLIP_SPECS: list[dict[str, Any]] = [
    {
        "clip_id": "e22_01_tdk_q3_fy22",
        "source_id": "4483046",
        "title": "TDK Corporation Q3 FY2022 Earnings Briefing (Tetsuji Yamanishi)",
        "domain": "Electronics & Passive Components (Japan)",
        "topic": "TDK Corporation Q3 FY March 2022 financial results and ADAS passive components",
        "start_sec": 89.35,
        "end_sec": 149.95,
        "transcript_start_anchor": "Sales have increased by 26.3% year on year,",
        "transcript_end_anchor": "our own components have adapted more in the smartphones,",
        "target_entities": [
            "ADAS",
        ],
    },
    {
        "clip_id": "e22_02_qudian_q3_2021",
        "source_id": "4474955",
        "title": "Qudian Inc. Q3 2021 Earnings Call (CEO Min Luo)",
        "domain": "Fintech & Consumer Credit (China)",
        "topic": "Qudian third quarter 2021 loan book results and Wanlimu education centers",
        "start_sec": 138.65,
        "end_sec": 224.55,
        "transcript_start_anchor": "Please go ahead. Hello everyone. Thank you for joining us on today's call.",
        "transcript_end_anchor": "services and products to children and families.",
        "target_entities": [
            "Wanlimu",
            "Xiamen",
            "Fuzhou",
            "Shanghai",
            "Shenzhen",
        ],
    },
    {
        "clip_id": "e22_03_loma_negra_q3_2021",
        "source_id": "4468919_trimmed",
        "title": "Loma Negra Q3 2021 Earnings Call (CEO Sergio Faifman)",
        "domain": "Cement & Materials (Argentina)",
        "topic": "Loma Negra third quarter 2021 cement EBITDA and L'Amalí plant expansion",
        "start_sec": 168.70,
        "end_sec": 226.40,
        "transcript_start_anchor": "Our high efficient production, standard enable us",
        "transcript_end_anchor": "We expect to show its benefits in the comings quarters.",
        "target_entities": [
            "EBITDA",
            "L’Amalí",
        ],
    },
    {
        "clip_id": "e22_04_gold_road_dec_2021",
        "source_id": "4482968",
        "title": "Gold Road Resources December 2021 Quarterly Call (Yamarna & Leadership)",
        "domain": "Mining & Gold Exploration (Australia)",
        "topic": "Gold Road Resources December 2021 quarterly production and Yamarna mineral resources",
        "start_sec": 0.50,
        "end_sec": 72.95,
        "transcript_start_anchor": "Thank you, Darcy, and welcome everyone",
        "transcript_end_anchor": "Hayden Bartrop, our Company Secretary and GM of Corporate Development.",
        "target_entities": [
            "Yamarna",
            "Duncan Gibbs",
            "John Mullumby",
            "Andrew Tyrrell",
            "Hayden Bartrop",
        ],
    },
    {
        "clip_id": "e22_05_polyus_q3_2021",
        "source_id": "4471586",
        "title": "Polyus Q3 2021 Financial Results Call (TCC, Verninskoye & Natalka)",
        "domain": "Precious Metals Mining",
        "topic": "Polyus PJSC third quarter 2021 total cash cost, Verninskoye and Natalka gold operations",
        "start_sec": 122.35,
        "end_sec": 188.50,
        "transcript_start_anchor": "As we uh highlighted during the uh previous calls, TCC",
        "transcript_end_anchor": "lowest number across operations uh during the period.",
        "target_entities": [
            "Verninskoye",
            "Natalka",
        ],
    },
    {
        "clip_id": "e22_06_arqit_fy2021",
        "source_id": "4475604",
        "title": "Arqit Quantum Inc. FY2021 Debut Call (CEO David Williams)",
        "domain": "Quantum Cybersecurity (UK)",
        "topic": "Arqit Quantum Inc. NASDAQ SPAC listing with Centricus Acquisition Corp",
        "start_sec": 126.75,
        "end_sec": 195.55,
        "transcript_start_anchor": "Hello and welcome to Arqit Quantum Inc.'s debut",
        "transcript_end_anchor": "for supporting the Arqit opportunity so strongly.",
        "target_entities": [
            "Arqit Quantum",
            "Arqit",
            "NASDAQ",
            "Centricus Acquisition",
            "Manfredi Lefebvre",
            "Carlo Calabria",
            "Garth Ritchie",
        ],
    },
]

# Balanced 16-claim Gold Verdict Test Set covering VERIFIED, DISPUTED, NEEDS_CONTEXT, and UNVERIFIABLE.
GOLD_CLAIMS: list[dict[str, Any]] = [
    # --- VERIFIED (4) ---
    {
        "claim_id": "gold_ver_01",
        "entity_group": "AMD",
        "claim_type": "corporate_event",
        "claim_text": "AMD completed its all-stock acquisition of adaptive computing leader Xilinx in February 2022.",
        "verification_question": "Did AMD complete the all-stock acquisition of Xilinx in February 2022?",
        "gold_verdict": "VERIFIED",
    },
    {
        "claim_id": "gold_ver_02",
        "entity_group": "Eli Lilly",
        "claim_type": "corporate_event",
        "claim_text": "In November 2023, the U.S. FDA approved Eli Lilly's Zepbound (tirzepatide) for chronic weight management in adults.",
        "verification_question": "Did the FDA approve Eli Lilly's Zepbound (tirzepatide) for chronic weight management in November 2023?",
        "gold_verdict": "VERIFIED",
    },
    {
        "claim_id": "gold_ver_03",
        "entity_group": "NVIDIA",
        "claim_type": "numeric",
        "claim_text": "NVIDIA reported third quarter fiscal 2025 Data Center revenue of $30.8 billion, up 112% year over year.",
        "verification_question": "Did NVIDIA Q3 FY2025 Data Center revenue reach $30.8B, up 112% YoY?",
        "gold_verdict": "VERIFIED",
    },
    {
        "claim_id": "gold_ver_04",
        "entity_group": "Arqit Quantum",
        "claim_type": "corporate_event",
        "claim_text": "Arqit Quantum Inc. completed its SPAC merger with Centricus Acquisition Corp and began trading on NASDAQ in September 2021.",
        "verification_question": "Did Arqit Quantum merge with Centricus Acquisition Corp and list on NASDAQ in September 2021?",
        "gold_verdict": "VERIFIED",
    },
    # --- DISPUTED (4) ---
    {
        "claim_id": "gold_dis_01",
        "entity_group": "NVIDIA",
        "claim_type": "corporate_event",
        "claim_text": "NVIDIA completed its $40 billion acquisition of Arm Limited from SoftBank in February 2022.",
        "verification_question": "Did NVIDIA complete the acquisition of Arm Limited in February 2022?",
        "gold_verdict": "DISPUTED",
    },
    {
        "claim_id": "gold_dis_02",
        "entity_group": "Qudian",
        "claim_type": "numeric",
        "claim_text": "In Q3 2021, Qudian's loan book transaction volume surged 45% sequentially to 12.8 billion RMB.",
        "verification_question": "Did Qudian's Q3 2021 loan book transaction volume increase 45% sequentially to 12.8B RMB?",
        "gold_verdict": "DISPUTED",
    },
    {
        "claim_id": "gold_dis_03",
        "entity_group": "Arqit Quantum",
        "claim_type": "corporate_event",
        "claim_text": "Arqit Quantum Inc. terminated its SPAC business combination with Centricus Acquisition Corp in September 2021 and remained privately held.",
        "verification_question": "Did Arqit Quantum terminate its Centricus SPAC merger in September 2021 and stay private?",
        "gold_verdict": "DISPUTED",
    },
    {
        "claim_id": "gold_dis_04",
        "entity_group": "AMD",
        "claim_type": "corporate_event",
        "claim_text": "Intel Corporation completed the all-stock acquisition of FPGA maker Xilinx in February 2022.",
        "verification_question": "Did Intel acquire Xilinx in February 2022?",
        "gold_verdict": "DISPUTED",
    },
    # --- NEEDS_CONTEXT (4) ---
    {
        "claim_id": "gold_ctx_01",
        "entity_group": "Eli Lilly",
        "claim_type": "numeric",
        "claim_text": "Eli Lilly's Zepbound achieved 25.3% mean weight reduction across all standard 72-week Phase 3 obesity trial dosing arms.",
        "verification_question": "Did Zepbound achieve 25.3% mean weight loss across all 72-week Phase 3 dosing arms?",
        "gold_verdict": "NEEDS_CONTEXT",
    },
    {
        "claim_id": "gold_ctx_02",
        "entity_group": "Loma Negra",
        "claim_type": "numeric",
        "claim_text": "Loma Negra's Q3 2021 adjusted EBITDA increased in both inflation-adjusted Argentine pesos and US dollars to $51 million.",
        "verification_question": "Did Loma Negra's Q3 2021 adjusted EBITDA increase in both Argentine pesos and US dollars?",
        "gold_verdict": "NEEDS_CONTEXT",
    },
    {
        "claim_id": "gold_ctx_03",
        "entity_group": "Polyus",
        "claim_type": "numeric",
        "claim_text": "Polyus lowered its consolidated company-wide total cash cost (TCC) to $340 per ounce across all operations in Q3 2021.",
        "verification_question": "Was Polyus's consolidated Q3 2021 TCC $340 per ounce across all mines?",
        "gold_verdict": "NEEDS_CONTEXT",
    },
    {
        "claim_id": "gold_ctx_04",
        "entity_group": "TDK Corporation",
        "claim_type": "corporate_event",
        "claim_text": "Global automobile and smartphone unit production expanded year on year in Q3 FY2022, lifting TDK Corporation's sales by 26.3%.",
        "verification_question": "Did global auto and smartphone production units expand YoY in Q3 FY2022 alongside TDK's 26.3% sales growth?",
        "gold_verdict": "NEEDS_CONTEXT",
    },
    # --- UNVERIFIABLE (4) ---
    {
        "claim_id": "gold_unv_01",
        "entity_group": "Helixion Bio",
        "claim_type": "numeric",
        "claim_text": "Privately held stealth startup Helixion Bio signed $42.5 million in classified biodefense contracts in October 2026.",
        "verification_question": "Did Helixion Bio sign $42.5M in classified biodefense contracts in October 2026?",
        "gold_verdict": "UNVERIFIABLE",
    },
    {
        "claim_id": "gold_unv_02",
        "entity_group": "TDK Corporation",
        "claim_type": "numeric",
        "claim_text": "TDK Corporation's internal unpublished employee cafeteria meal subsidy at its Akita plant totaled exactly 412.6 million yen in Q3 FY2022.",
        "verification_question": "Was TDK's internal Akita plant cafeteria subsidy 412.6M yen in Q3 FY2022?",
        "gold_verdict": "UNVERIFIABLE",
    },
    {
        "claim_id": "gold_unv_03",
        "entity_group": "Arqit Quantum",
        "claim_type": "numeric",
        "claim_text": "Arqit Quantum's internal engineering Slack workspace logged 184,320 messages during August 2021 prior to its NASDAQ debut.",
        "verification_question": "Did Arqit Quantum's internal Slack workspace log 184,320 messages in August 2021?",
        "gold_verdict": "UNVERIFIABLE",
    },
    {
        "claim_id": "gold_unv_04",
        "entity_group": "Veltrix Photonics",
        "claim_type": "product_spec",
        "claim_text": "Unlisted stealth startup Veltrix Photonics taped out a 1.4-nanometer optical interconnect chip in Zurich last week.",
        "verification_question": "Did stealth startup Veltrix Photonics tape out a 1.4nm optical chip in Zurich?",
        "gold_verdict": "UNVERIFIABLE",
    },
]

# Legacy alias preserved for unit tests
CLIP_SPECS = EARNINGS22_CLIP_SPECS


def _extract_verbatim_slice(full_transcript: str, start_anchor: str, end_anchor: str) -> str:
    s_idx = full_transcript.find(start_anchor)
    if s_idx == -1:
        raise ValueError(f"Start anchor not found in Earnings22 transcript: {start_anchor!r}")
    e_idx = full_transcript.find(end_anchor, s_idx)
    if e_idx == -1:
        raise ValueError(f"End anchor not found in Earnings22 transcript: {end_anchor!r}")
    return full_transcript[s_idx : e_idx + len(end_anchor)].strip(" ,")


def _slice_mp3_to_16khz_wav(src_mp3: Path, dst_wav: Path, start_sec: float, end_sec: float) -> float:
    ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    duration = round(end_sec - start_sec, 3)
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(src_mp3),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-sample_fmt",
            "s16",
            str(dst_wav),
        ],
        check=True,
    )
    with wave.open(str(dst_wav), "rb") as wf:
        return round(wf.getnframes() / float(wf.getframerate()), 2)


def prepare_all_samples(force: bool = False) -> list[dict[str, Any]]:
    """
    Pulls `ArtificialAnalysis/Earnings22-Cleaned-AA` from Hugging Face, extracts 6 real corporate
    earnings call WAV clips (16 kHz mono s16le) + exact cleaned ground-truth transcripts, removes
    any legacy synthetic `clip_*.wav` files, and writes `manifest.json` + `gold_claims.json`.
    """
    from huggingface_hub import snapshot_download

    EVAL_CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    # Clean up legacy synthetic TTS clips if present
    for old_wav in EVAL_CLIPS_DIR.glob("clip_*.wav"):
        old_wav.unlink(missing_ok=True)

    try:
        ds_dir = Path(snapshot_download(HF_DATASET_ID, repo_type="dataset", local_files_only=True))
    except Exception:
        ds_dir = Path(snapshot_download(HF_DATASET_ID, repo_type="dataset"))

    jsonl_path = ds_dir / "earnings22_cleaned_aa_v1.jsonl"
    rows_by_id: dict[str, dict[str, Any]] = {}
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows_by_id[str(row["id"])] = row

    manifest_entries: list[dict[str, Any]] = []
    for spec in EARNINGS22_CLIP_SPECS:
        row = rows_by_id[spec["source_id"]]
        src_mp3 = ds_dir / "audio" / row["file_name"]
        dst_wav = EVAL_CLIPS_DIR / f"{spec['clip_id']}.wav"

        if force or not dst_wav.exists():
            dur = _slice_mp3_to_16khz_wav(src_mp3, dst_wav, spec["start_sec"], spec["end_sec"])
        else:
            with wave.open(str(dst_wav), "rb") as wf:
                dur = round(wf.getnframes() / float(wf.getframerate()), 2)

        verbatim_ref = _extract_verbatim_slice(
            row["transcript"],
            spec["transcript_start_anchor"],
            spec["transcript_end_anchor"],
        )

        manifest_entries.append(
            {
                "clip_id": spec["clip_id"],
                "source_dataset": HF_DATASET_ID,
                "source_id": spec["source_id"],
                "filename": dst_wav.name,
                "title": spec["title"],
                "domain": spec["domain"],
                "topic": spec["topic"],
                "start_sec": spec["start_sec"],
                "end_sec": spec["end_sec"],
                "duration_seconds": dur,
                "reference_transcript": verbatim_ref,
                "target_entities": spec["target_entities"],
            }
        )

    gold_path = EVAL_CLIPS_DIR / "gold_claims.json"
    gold_path.write_text(json.dumps({"claims": GOLD_CLAIMS}, indent=2), encoding="utf-8")

    manifest_path = EVAL_CLIPS_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset": HF_DATASET_ID,
                "clips": manifest_entries,
                "gold_claims_file": gold_path.name,
                "gold_claims_count": len(GOLD_CLAIMS),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_entries


if __name__ == "__main__":
    force_regen = "--force" in sys.argv
    entries = prepare_all_samples(force=force_regen)
    print(f"Prepared {len(entries)} real Earnings22 clips + {len(GOLD_CLAIMS)} gold claims in {EVAL_CLIPS_DIR}:")
    for item in entries:
        print(
            f"  - {item['clip_id']} (HF id={item['source_id']}): {item['duration_seconds']}s | "
            f"{len(item['reference_transcript'].split())} ref words | entities={item['target_entities']}"
        )
