"""Run buffalo_l + antelopev2 complementary comparisons on same-person pairs.

Recommendation:
  * Best open-source pack stronger than buffalo_l → antelopev2 (glintr100).
  * Complement mode → keep buffalo_l as calibrated primary; use antelopev2 to confirm.
  * Commercial InsightFace models are above both open packs (licence required).
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dedup_pipeline.face_recognition.dual_comparer import DualFacePairComparer  # noqa: E402


def main() -> int:
    run = Path(sys.argv[1] if len(sys.argv) > 1 else
               "output/manual_review/fresh_face_validation_20261029_075358")
    base = run / "same_person_matches"
    pairs = json.loads((base / "same_person_match_pairs.json").read_text(encoding="utf-8"))
    images = base / "images"
    out = base / "dual_complement"
    out.mkdir(parents=True, exist_ok=True)

    dual = DualFacePairComparer()
    dual.preflight()
    dual.verify()

    rows = []
    for pair in pairs:
        a = images / pair["local_file_a"]
        b = images / pair["local_file_b"]
        if not a.is_file() or not b.is_file():
            continue
        result = dual.compare(a.read_bytes(), b.read_bytes())
        rows.append({
            "person_id_redacted": pair["person_id_redacted"],
            "local_file_a": pair["local_file_a"],
            "local_file_b": pair["local_file_b"],
            "buffalo_l_cosine": result.primary_cosine,
            "buffalo_l_mapped": result.primary_mapped,
            "buffalo_l_criterion": result.primary_criterion,
            "antelopev2_cosine": result.complement_cosine,
            "antelopev2_mapped": result.complement_mapped,
            "antelopev2_criterion": result.complement_criterion,
            "agreement": result.agreement,
            "combined_verdict": result.combined_verdict,
            "face_pass_threshold": result.face_pass_threshold,
            "note": "buffalo_l=primary (validated); antelopev2=complement (stronger OSS)",
        })

    with (out / "dual_complement_pairs.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "pairs": len(rows),
        "recommendation": {
            "best_open_source_stronger_than_buffalo_l": "antelopev2",
            "complement_to_buffalo_l": "antelopev2 (confirm / challenge primary)",
            "above_open_source": "InsightFace commercial models (licence required)",
            "production_default_unchanged": "buffalo_l",
        },
        "combined_verdict_counts": dict(Counter(r["combined_verdict"] for r in rows)),
        "agreement_counts": dict(Counter(r["agreement"] for r in rows if r["agreement"])),
        "high_confidence_matches": sum(1 for r in rows if r["combined_verdict"] == "high_confidence_match"),
        "needs_review": sum(1 for r in rows if r["combined_verdict"] == "needs_review"),
    }
    (out / "dual_complement_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = [
        "# Complementary face models (buffalo_l + antelopev2)",
        "",
        "## Recommendation",
        "",
        "| Role | Model | Why |",
        "|---|---|---|",
        "| **Primary (keep)** | `buffalo_l` | FR-DOPAMS parity, Phase-10 validated, score-final anchors calibrated |",
        "| **Best OSS upgrade / complement** | `antelopev2` (`glintr100`) | Stronger open-source recognition backbone than buffalo_l's `w600k_r50` |",
        "| **Above both** | InsightFace commercial | Licence required; use after labelled eval |",
        "",
        "## How complement works",
        "",
        "- Both models must **agree pass** → `high_confidence_match`",
        "- Both **agree fail** → `high_confidence_nonmatch`",
        "- They **disagree** → `needs_review` (do not auto-merge)",
        "",
        f"## Results on {len(rows)} same-person pairs",
        "",
        f"- Combined verdicts: `{summary['combined_verdict_counts']}`",
        f"- Agreement: `{summary['agreement_counts']}`",
        f"- High-confidence matches: **{summary['high_confidence_matches']}**",
        f"- Needs review (disagreement): **{summary['needs_review']}**",
        "",
        "CSV: `dual_complement_pairs.csv`",
        "",
        "Production scoring default remains **buffalo_l**. Weights/threshold unchanged.",
        "",
    ]
    (out / "DUAL_COMPLEMENT_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("DONE", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
