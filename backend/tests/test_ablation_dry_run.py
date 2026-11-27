"""Tests offline --dry-run execution of the ablation benchmark suite with zero API keys."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from benchmarks.download_samples import EARNINGS22_CLIP_SPECS, GOLD_CLAIMS
from benchmarks.report_generator import (
    generate_latency_waterfall_chart,
    generate_pareto_chart,
    generate_summary_markdown,
)
from benchmarks.run_ablation import run_dry_run_simulation


def test_dry_run_generates_summary_and_charts_without_keys() -> None:
    clips = [
        {
            "clip_id": s["clip_id"],
            "filename": f"{s['clip_id']}.wav",
            "title": s["title"],
            "domain": s["domain"],
            "topic": s["topic"],
            "reference_transcript": f"{s['transcript_start_anchor']} {' '.join(s['target_entities'])} {s['transcript_end_anchor']}",
            "target_entities": s["target_entities"],
        }
        for s in EARNINGS22_CLIP_SPECS
    ]

    # Ensure Gold Verdict Set covers all 4 required classes
    gold_classes = {g["gold_verdict"] for g in GOLD_CLAIMS}
    assert gold_classes == {"VERIFIED", "DISPUTED", "NEEDS_CONTEXT", "UNVERIFIABLE"}

    results = run_dry_run_simulation(clips, GOLD_CLAIMS)
    assert results["dry_run"] is True
    assert len(results["experiment_a"]["per_clip"]) == 6
    assert results["experiment_a"]["aggregate"]["entity_recall_delta_pp"] > 0

    vl = results["experiment_b"]["veritas_loop"]
    rag = results["experiment_b"]["baseline_rag"]
    assert "gold_accuracy_pct" in vl and "false_verify_unverifiable_pct" in vl
    assert "gold_accuracy_pct" in rag and "false_verify_unverifiable_pct" in rag
    assert "verdict_agreement_pct" not in results["experiment_b"]

    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir)
        wf_png, wf_svg = generate_latency_waterfall_chart(results["experiment_b"], out)
        pa_png, pa_svg = generate_pareto_chart(results["experiment_b"], out)
        summary_md = generate_summary_markdown(results, out)

        assert wf_png.exists() and wf_png.stat().st_size > 1000
        assert wf_svg.exists() and wf_svg.stat().st_size > 1000
        assert pa_png.exists() and pa_png.stat().st_size > 1000
        assert pa_svg.exists() and pa_svg.stat().st_size > 1000
        md_text = summary_md.read_text(encoding="utf-8")
        assert "Gold Verdict Accuracy (%)" in md_text
        assert "False-Verify Rate on Unverifiable" in md_text
        assert json.dumps(results)
