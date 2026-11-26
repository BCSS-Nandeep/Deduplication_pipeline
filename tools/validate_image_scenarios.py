"""Exercise and document non-portrait / no-photo image scenarios from a fresh validation run.

Uses the existing image_resolution + scoring outputs under a run directory, plus a
production read-only probe for persons with no media records. Writes evidence under
``<run_dir>/image_scenarios/``.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dedup_pipeline.db import connect_read_only, load_connection_settings  # noqa: E402
from dedup_pipeline.image_resolution.media_classifier import MediaClass, classify_media_image  # noqa: E402
from tests.conftest import (  # noqa: E402
    make_aadhaar_card_with_large_photo,
    make_ambiguous_header_image,
    make_blank_image,
    make_cropped_id_photograph,
    make_document_image,
    make_group_image,
    make_portrait_image,
)


def _load_dotenv() -> None:
    path = ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, _, value = text.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _redact(value: str | None, keep: int = 8) -> str:
    text = value or ""
    return text if len(text) <= keep else text[:keep] + "…"


def _person_scenario(rows: list[dict[str, Any]]) -> str:
    classes = {(x.get("media_class") or "none") for x in rows}
    statuses = {x.get("resolution_status") for x in rows}
    usable = any(x.get("usable_for_face_recognition") for x in rows)
    if usable:
        return "has_usable_portrait"
    failure_statuses = {
        "file_not_found", "fetch_error", "corrupt_image", "no_file_path",
        "availability_not_verified", "invalid_path", "unknown_format", "file_too_large",
        "access_denied", "pdf_skipped",
    }
    if classes <= {"none"} and statuses & failure_statuses:
        if statuses <= {"pdf_skipped", "none"} or statuses == {"pdf_skipped"}:
            return "pdf_only"
        if "availability_not_verified" in statuses and not (statuses - {"availability_not_verified", "pdf_skipped"}):
            return "availability_not_verified"
        return "resolution_failure"
    if "CANDIDATE_PORTRAIT" not in classes and "IDENTITY_DOCUMENT" in classes and "UNKNOWN" in classes:
        return "docs_and_unknown"
    if "CANDIDATE_PORTRAIT" not in classes and "IDENTITY_DOCUMENT" in classes:
        return "documents_only"
    if "CANDIDATE_PORTRAIT" not in classes and "UNKNOWN" in classes:
        return "unknown_only"
    if classes <= {"none"}:
        return "unresolved_empty"
    return "other"


def _clear_prod_dedup_pg() -> None:
    for key in (
        "DEDUP_PG_HOST", "DEDUP_PG_PORT", "DEDUP_PG_DATABASE", "DEDUP_PG_USER", "DEDUP_PG_PASSWORD",
        "DEDUP_ENV_FILE",
    ):
        os.environ.pop(key, None)


def probe_no_media_persons(out: Path, limit: int = 25) -> dict[str, Any]:
    """Production RO: persons with no person-media rows (true no-photo)."""
    _clear_prod_dedup_pg()
    settings = load_connection_settings(str(ROOT / ".env"))
    with connect_read_only(settings, "image_scenario_no_media") as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT current_database(), current_setting('transaction_read_only'), "
            "current_setting('default_transaction_read_only')"
        )
        database, tx_ro, default_ro = cur.fetchone()
        if tx_ro != "on" or default_ro != "on":
            raise SystemExit(f"refusing: not read-only tx_ro={tx_ro} default_ro={default_ro}")
        cur.execute(
            "SELECT COUNT(*) FROM public.persons_unified p WHERE NOT EXISTS ("
            "SELECT 1 FROM public.media_unified m WHERE m.parent_entity_type='person' "
            "AND m.parent_entity_id=p.person_id)"
        )
        total = cur.fetchone()[0]
        cur.execute(
            "SELECT person_id, source_system FROM public.persons_unified p WHERE NOT EXISTS ("
            "SELECT 1 FROM public.media_unified m WHERE m.parent_entity_type='person' "
            "AND m.parent_entity_id=p.person_id) "
            "AND person_id ~ '^[0-9a-z]+$' ORDER BY person_id LIMIT %s",
            (limit,),
        )
        rows = [{"person_id_redacted": _redact(pid), "source_system": src, "scenario": "no_person_media_records",
                 "evidence_label": "observed"} for pid, src in cur.fetchall()]
        cur.close()
    summary = {
        "database": database,
        "transaction_read_only": tx_ro,
        "persons_with_no_media": total,
        "sample_limit": limit,
        "sample_count": len(rows),
        "note": "These persons have no media_unified rows; face evidence is unavailable, not a mismatch.",
        "evidence_label": "observed",
    }
    _write_json(out / "no_media_persons_summary.json", summary)
    with (out / "no_media_persons_sample.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["person_id_redacted", "source_system", "scenario", "evidence_label"])
        writer.writeheader()
        writer.writerows(rows)
    return summary


def build_person_scenario_sheets(run_dir: Path, out: Path) -> dict[str, Any]:
    manifest = _read_jsonl(run_dir / "image_resolution" / "image_manifest.jsonl")
    persons = _read_jsonl(run_dir / "image_resolution" / "person_summary.jsonl")
    by_person: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in manifest:
        by_person[row["person_id"]].append(row)

    person_status = {p["person_id"]: p for p in persons}
    scenario_counts: Counter[str] = Counter()
    sheet_rows: list[dict[str, Any]] = []
    media_rows: list[dict[str, Any]] = []

    for person_id, rows in sorted(by_person.items()):
        scenario = _person_scenario(rows)
        scenario_counts[scenario] += 1
        summary = person_status.get(person_id, {})
        classes = Counter((r.get("media_class") or "none") for r in rows)
        statuses = Counter(r.get("resolution_status") for r in rows)
        sheet_rows.append({
            "person_id_redacted": _redact(person_id),
            "person_status": summary.get("person_status"),
            "scenario": scenario,
            "media_row_count": len(rows),
            "usable_image_count": summary.get("usable_image_count"),
            "selected_media_id_redacted": _redact(summary.get("selected_media_id"), 10),
            "media_class_counts": json.dumps(dict(classes), sort_keys=True),
            "resolution_status_counts": json.dumps(dict(statuses), sort_keys=True),
            "evidence_label": "observed",
        })
        for r in rows:
            if scenario == "has_usable_portrait" and not r.get("selected_for_person"):
                continue
            if scenario != "has_usable_portrait" and r.get("media_class") in (None, "none") and r.get("resolution_status") == "availability_not_verified":
                # Keep a thin sample of availability failures per person later via counters.
                pass
            media_rows.append({
                "person_id_redacted": _redact(person_id),
                "media_id_redacted": _redact(r.get("media_id"), 10),
                "scenario": scenario,
                "attachment_category": r.get("attachment_category"),
                "media_class": r.get("media_class") or "none",
                "media_class_confidence": r.get("media_class_confidence"),
                "resolution_status": r.get("resolution_status"),
                "usable_for_face_recognition": r.get("usable_for_face_recognition"),
                "selected_for_person": r.get("selected_for_person"),
                "skip_reason": (r.get("skip_reason") or "")[:160],
                "evidence_label": "observed",
            })

    # Cap bulky availability_not_verified media rows for Excel readability.
    capped: list[dict[str, Any]] = []
    avail_kept = 0
    for row in media_rows:
        if row["scenario"] == "availability_not_verified" and row["resolution_status"] == "availability_not_verified":
            if avail_kept >= 80:
                continue
            avail_kept += 1
        capped.append(row)

    with (out / "person_scenario_sheet.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = list(sheet_rows[0].keys()) if sheet_rows else ["scenario"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sheet_rows)

    with (out / "media_scenario_samples.csv").open("w", newline="", encoding="utf-8") as fh:
        # Prefer interesting classes first for inspection.
        priority = {
            "documents_only": 0, "unknown_only": 1, "docs_and_unknown": 2, "pdf_only": 3,
            "has_usable_portrait": 4, "availability_not_verified": 5, "resolution_failure": 6,
        }
        ordered = sorted(capped, key=lambda r: (priority.get(r["scenario"], 9), r["person_id_redacted"]))
        fields = list(ordered[0].keys()) if ordered else ["scenario"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(ordered)

    summary = {
        "persons_in_image_sample": len(by_person),
        "scenario_counts": dict(sorted(scenario_counts.items())),
        "person_status_counts": dict(Counter(p.get("person_status") for p in persons)),
        "resolution_status_counts": dict(Counter(m.get("resolution_status") for m in manifest)),
        "media_class_counts": dict(Counter((m.get("media_class") or "none") for m in manifest)),
        "evidence_label": "observed",
    }
    _write_json(out / "scenario_counts.json", summary)
    return {"scenario_counts": scenario_counts, "by_person": by_person, "person_status": person_status}


def score_scenario_pairs(run_dir: Path, out: Path, by_person: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Map scored candidate pairs onto person image scenarios."""
    person_scenario = {pid: _person_scenario(rows) for pid, rows in by_person.items()}
    scored = _read_jsonl(run_dir / "scoring" / "runs" / "fresh_face_validation" / "scored_candidates.jsonl")
    rows_out: list[dict[str, Any]] = []
    combo_counts: Counter[str] = Counter()
    face_by_combo: dict[str, Counter[str]] = defaultdict(Counter)

    for rec in scored:
        a = rec.get("person_a_id") or (rec.get("candidate_id", "").split(":")[0] if rec.get("candidate_id") else "")
        b = rec.get("person_b_id") or (rec.get("candidate_id", "").split(":")[-1] if rec.get("candidate_id") else "")
        # candidate_id is a:b; prefer explicit fields when present
        cid = rec.get("candidate_id") or ""
        if ":" in cid and (not a or not b):
            a, b = cid.split(":", 1)
        sa = person_scenario.get(a, "outside_image_sample")
        sb = person_scenario.get(b, "outside_image_sample")
        combo = " + ".join(sorted([sa, sb]))
        face = rec.get("face") or {}
        field = (rec.get("fields") or {}).get("face") or {}
        combo_counts[combo] += 1
        face_by_combo[combo][face.get("status") or "unknown"] += 1
        rows_out.append({
            "candidate_id_redacted": _redact(cid, 12),
            "scenario_a": sa,
            "scenario_b": sb,
            "scenario_pair": combo,
            "face_status": face.get("status"),
            "comparison_attempted": face.get("comparison_attempted"),
            "applicable": field.get("applicable"),
            "field_score": field.get("score"),
            "not_applicable_reason": field.get("not_applicable_reason"),
            "match_score": rec.get("match_score"),
            "note": (
                "missing face evidence excluded from denominator; not a mismatch"
                if face.get("status") == "skipped_no_image"
                else ""
            ),
            "evidence_label": "observed",
        })

    with (out / "scoring_by_image_scenario.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = list(rows_out[0].keys()) if rows_out else ["scenario_pair"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows_out)

    # Focused samples: one CSV per interesting scenario involving non-portraits
    interesting = [
        "documents_only", "unknown_only", "docs_and_unknown", "pdf_only",
        "availability_not_verified", "has_usable_portrait",
    ]
    for name in interesting:
        subset = [r for r in rows_out if name in (r["scenario_a"], r["scenario_b"])]
        path = out / f"scoring_pairs_involving_{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as fh:
            fields = list(subset[0].keys()) if subset else ["scenario_pair"]
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(subset[:200])

    summary = {
        "scored_pairs": len(scored),
        "scenario_pair_counts": dict(sorted(combo_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "face_status_by_scenario_pair": {k: dict(v) for k, v in sorted(face_by_combo.items())},
        "missing_face_never_mismatch": all(
            (r.get("applicable") is False) or (r.get("face_status") != "skipped_no_image")
            for r in rows_out
            if r.get("face_status") == "skipped_no_image"
        ),
        "evidence_label": "observed",
    }
    # Fix the all() logic - for skipped_no_image, applicable must be false
    summary["missing_face_never_mismatch"] = all(
        r.get("applicable") is False
        for r in rows_out
        if r.get("face_status") == "skipped_no_image"
    )
    _write_json(out / "scoring_by_scenario_summary.json", summary)
    return summary


def run_synthetic_classifier_scenarios(out: Path) -> dict[str, Any]:
    cases = [
        ("standalone_portrait", make_portrait_image, MediaClass.CANDIDATE_PORTRAIT),
        ("aadhaar_like_document", make_document_image, MediaClass.IDENTITY_DOCUMENT),
        ("aadhaar_card_large_photo", make_aadhaar_card_with_large_photo, MediaClass.IDENTITY_DOCUMENT),
        ("cropped_id_photograph", make_cropped_id_photograph, MediaClass.UNKNOWN),
        ("ambiguous_header_band", make_ambiguous_header_image, MediaClass.UNKNOWN),
        ("group_scene", make_group_image, MediaClass.UNKNOWN),
        ("blank_image", make_blank_image, MediaClass.UNKNOWN),
    ]
    rows = []
    for name, factory, expected in cases:
        result = classify_media_image(factory())
        rows.append({
            "fixture": name,
            "expected": expected.value,
            "observed": result.label.value,
            "confidence": result.confidence,
            "reason": result.reason,
            "pass": result.label is expected,
            "evidence_label": "synthetic",
        })
    with (out / "synthetic_classifier_scenarios.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "cases": len(rows),
        "passed": sum(1 for r in rows if r["pass"]),
        "failed": [r["fixture"] for r in rows if not r["pass"]],
        "evidence_label": "synthetic",
    }
    _write_json(out / "synthetic_classifier_summary.json", summary)
    return summary


def write_report(run_dir: Path, out: Path, pieces: dict[str, Any]) -> None:
    scen = pieces["scenario_counts"]
    score = pieces["scoring"]
    no_media = pieces["no_media"]
    synth = pieces["synthetic"]
    lines = [
        "# Image Scenario Validation",
        "",
        f"**Parent run:** `{run_dir.as_posix()}`",
        f"**Evidence dir:** `{out.as_posix()}`",
        "",
        "Labels: **observed** (production/sample pipeline), **synthetic** (fixtures).",
        "",
        "## Scenario counts (image-resolution sample)",
        "",
        "| Scenario | Persons | Label |",
        "|---|---:|---|",
    ]
    for key, count in sorted(scen["scenario_counts"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| `{key}` | {count} | observed |")
    lines += [
        "",
        f"- Person status: `{json.dumps(scen.get('person_status_counts'))}`",
        f"- Media class: `{json.dumps(scen.get('media_class_counts'))}`",
        "",
        "## True no-media (production RO)",
        "",
        f"- Persons with no media rows: **{no_media.get('persons_with_no_media')}** (observed).",
        f"- Sample written: **{no_media.get('sample_count')}** (`no_media_persons_sample.csv`).",
        "- Face evidence for these persons is unavailable; must not score as a face mismatch.",
        "",
        "## Scoring behaviour by image scenario",
        "",
        f"- Scored pairs mapped: **{score.get('scored_pairs')}**.",
        f"- All `skipped_no_image` pairs have `applicable=false`: **{score.get('missing_face_never_mismatch')}**.",
        "",
        "| Scenario pair | Count | Face statuses |",
        "|---|---:|---|",
    ]
    face_map = score.get("face_status_by_scenario_pair") or {}
    for combo, count in (score.get("scenario_pair_counts") or {}).items():
        lines.append(f"| `{combo}` | {count} | `{json.dumps(face_map.get(combo, {}))}` |")
    lines += [
        "",
        "## Synthetic classifier scenarios",
        "",
        f"- Passed **{synth.get('passed')}/{synth.get('cases')}**.",
        f"- Failed: {synth.get('failed') or 'none'}.",
        "",
        "## Artifacts",
        "",
        "| File | Purpose |",
        "|---|---|",
        "| `person_scenario_sheet.csv` | Every sample person → scenario |",
        "| `media_scenario_samples.csv` | Media rows by scenario |",
        "| `scoring_by_image_scenario.csv` | All scored pairs tagged by scenario |",
        "| `scoring_pairs_involving_*.csv` | Focused pair subsets |",
        "| `no_media_persons_sample.csv` | Prod persons with zero media |",
        "| `synthetic_classifier_scenarios.csv` | Fixture pass/fail |",
        "| `scenario_counts.json` / `scoring_by_scenario_summary.json` | Machine summaries |",
        "",
    ]
    (out / "IMAGE_SCENARIOS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _load_dotenv()
    run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else
                   "output/manual_review/fresh_face_validation_20261029_075358")
    if not run_dir.is_dir():
        raise SystemExit(f"run dir not found: {run_dir}")
    out = run_dir / "image_scenarios"
    out.mkdir(parents=True, exist_ok=True)

    print("=== person/media scenario sheets ===")
    built = build_person_scenario_sheets(run_dir, out)
    print(dict(built["scenario_counts"]))

    print("=== prod RO no-media probe ===")
    no_media = probe_no_media_persons(out)
    print(json.dumps({k: no_media[k] for k in ("database", "transaction_read_only", "persons_with_no_media", "sample_count")}, indent=2))

    print("=== scoring mapped onto scenarios ===")
    scoring = score_scenario_pairs(run_dir, out, built["by_person"])
    print("pairs", scoring["scored_pairs"], "missing_face_ok", scoring["missing_face_never_mismatch"])

    print("=== synthetic classifier scenarios ===")
    synth = run_synthetic_classifier_scenarios(out)
    print(synth)

    scen_summary = json.loads((out / "scenario_counts.json").read_text(encoding="utf-8"))
    write_report(run_dir, out, {
        "scenario_counts": scen_summary,
        "scoring": scoring,
        "no_media": no_media,
        "synthetic": synth,
    })
    print("DONE", out / "IMAGE_SCENARIOS_REPORT.md")
    return 0 if synth.get("failed") == [] else 1


if __name__ == "__main__":
    raise SystemExit(main())
