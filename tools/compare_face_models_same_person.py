"""Side-by-side buffalo_l vs antelopev2 on existing same-person image pairs.

Does not change production defaults. Writes evidence under
``<run>/same_person_matches/model_accuracy/``.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dedup_pipeline.face_recognition.errors import FrPairRejected  # noqa: E402
from dedup_pipeline.face_recognition.local_comparer import LocalFacePairComparer  # noqa: E402
from dedup_pipeline.face_recognition.local_config import LocalFaceConfig  # noqa: E402
from dedup_pipeline.scoring.config import ScoringConfig  # noqa: E402
from dedup_pipeline.scoring.face import face_field_score  # noqa: E402


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _compare_pack(model_name: str, pairs: list[dict[str, Any]], images_root: Path, threshold: float) -> list[dict[str, Any]]:
    kwargs: dict[str, Any] = {"model_name": model_name, "provider": "cpu"}
    if model_name != "buffalo_l":
        kwargs["accept_unvalidated_model"] = True
    comparer = LocalFacePairComparer(LocalFaceConfig(**kwargs))
    comparer.preflight()
    comparer.verify()
    config = ScoringConfig(rule_version="score-final")
    rows = []
    for pair in pairs:
        path_a = images_root / pair["local_file_a"]
        path_b = images_root / pair["local_file_b"]
        if not path_a.is_file() or not path_b.is_file():
            rows.append({**pair, "model": model_name, "comparer_status": "missing_file", "criterion": None})
            continue
        try:
            outcome = comparer.compare(path_a.read_bytes(), path_b.read_bytes())
            cosine = float(outcome.similarity)
            mapped = round(face_field_score(cosine, config), 4)
            criterion = "pass" if mapped > threshold else "fail"
            rows.append({
                "person_id_redacted": pair["person_id_redacted"],
                "local_file_a": pair["local_file_a"],
                "local_file_b": pair["local_file_b"],
                "model": model_name,
                "comparer_status": "compared",
                "raw_cosine": cosine,
                "mapped_score": mapped,
                "face_pass_threshold": threshold,
                "criterion": criterion,
                "same_bytes": pair.get("same_bytes"),
            })
        except FrPairRejected as exc:
            rows.append({
                "person_id_redacted": pair["person_id_redacted"],
                "local_file_a": pair["local_file_a"],
                "local_file_b": pair["local_file_b"],
                "model": model_name,
                "comparer_status": "pair_rejected",
                "raw_cosine": None,
                "mapped_score": None,
                "face_pass_threshold": threshold,
                "criterion": None,
                "error": str(exc)[:240],
            })
        except Exception as exc:  # noqa: BLE001
            rows.append({
                "person_id_redacted": pair["person_id_redacted"],
                "local_file_a": pair["local_file_a"],
                "local_file_b": pair["local_file_b"],
                "model": model_name,
                "comparer_status": "error",
                "raw_cosine": None,
                "mapped_score": None,
                "face_pass_threshold": threshold,
                "criterion": None,
                "error": f"{type(exc).__name__}: {str(exc)[:200]}",
            })
    return rows


def main() -> int:
    run = Path(sys.argv[1] if len(sys.argv) > 1 else
               "output/manual_review/fresh_face_validation_20261029_075358")
    base = run / "same_person_matches"
    pairs_path = base / "same_person_match_pairs.json"
    images_root = base / "images"
    if not pairs_path.is_file():
        raise SystemExit(f"missing {pairs_path}")
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    threshold = 0.90
    out = base / "model_accuracy"
    out.mkdir(parents=True, exist_ok=True)

    print("=== buffalo_l (validated default) ===")
    buffalo = _compare_pack("buffalo_l", pairs, images_root, threshold)
    print("=== antelopev2 (opt-in higher-accuracy pack) ===")
    antelope = _compare_pack("antelopev2", pairs, images_root, threshold)

    # Join on person + files
    key = lambda r: (r["person_id_redacted"], r["local_file_a"], r["local_file_b"])
    bmap = {key(r): r for r in buffalo}
    amap = {key(r): r for r in antelope}
    joined = []
    for k in sorted(set(bmap) | set(amap)):
        b, a = bmap.get(k), amap.get(k)
        joined.append({
            "person_id_redacted": k[0],
            "local_file_a": k[1],
            "local_file_b": k[2],
            "buffalo_l_cosine": None if not b else b.get("raw_cosine"),
            "buffalo_l_mapped": None if not b else b.get("mapped_score"),
            "buffalo_l_criterion": None if not b else b.get("criterion"),
            "antelopev2_cosine": None if not a else a.get("raw_cosine"),
            "antelopev2_mapped": None if not a else a.get("mapped_score"),
            "antelopev2_criterion": None if not a else a.get("criterion"),
            "agreement": (
                None if not b or not a or b.get("criterion") is None or a.get("criterion") is None
                else ("agree" if b.get("criterion") == a.get("criterion") else "disagree")
            ),
        })

    with (out / "model_comparison_pairs.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(joined[0].keys()))
        writer.writeheader()
        writer.writerows(joined)

    def tally(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "compared": sum(1 for r in rows if r.get("comparer_status") == "compared"),
            "pass": sum(1 for r in rows if r.get("criterion") == "pass"),
            "fail": sum(1 for r in rows if r.get("criterion") == "fail"),
            "rejected_or_error": sum(1 for r in rows if r.get("comparer_status") not in ("compared",)),
        }

    summary = {
        "pairs": len(pairs),
        "face_pass_threshold_mapped": threshold,
        "buffalo_l": tally(buffalo),
        "antelopev2": tally(antelope),
        "agreement_counts": dict(
            __import__("collections").Counter(r["agreement"] for r in joined if r["agreement"])
        ),
        "notes": [
            "buffalo_l remains the FR-DOPAMS-parity / Phase-10 validated default.",
            "antelopev2 is opt-in (accept_unvalidated_model); embeddings differ; score-final anchors were calibrated for buffalo_l-style cosines.",
            "Mapped >0.90 criterion uses the existing score-final piecewise map; treat antelopev2 pass/fail as comparative evidence, not a new calibrated threshold.",
            "Production scoring weights/thresholds were not changed.",
        ],
    }
    _write_json(out / "model_comparison_summary.json", summary)
    _write_json(out / "buffalo_l_pairs.json", buffalo)
    _write_json(out / "antelopev2_pairs.json", antelope)

    lines = [
        "# Face model accuracy comparison (same-person pairs)",
        "",
        f"Pairs: **{len(pairs)}** (same accused, distinct portraits).",
        "",
        "| Model | Compared | Pass (mapped>0.90) | Fail | Rejected/error |",
        "|---|---:|---:|---:|---:|",
        f"| buffalo_l (default, validated) | {summary['buffalo_l']['compared']} | {summary['buffalo_l']['pass']} | {summary['buffalo_l']['fail']} | {summary['buffalo_l']['rejected_or_error']} |",
        f"| antelopev2 (opt-in) | {summary['antelopev2']['compared']} | {summary['antelopev2']['pass']} | {summary['antelopev2']['fail']} | {summary['antelopev2']['rejected_or_error']} |",
        "",
        f"Criterion agreement: `{summary['agreement_counts']}`",
        "",
        "CSV: `model_comparison_pairs.csv`",
        "",
        "Default production model is still **buffalo_l**. To use antelopev2 in tooling, construct",
        "`LocalFaceConfig(model_name='antelopev2', accept_unvalidated_model=True)`.",
        "",
    ]
    (out / "MODEL_ACCURACY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("DONE", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
