"""Build the folder-based manual audit export from an existing score-final run.

Reuses ``scored_candidates.jsonl`` from a real ``dedup_pipeline.scoring`` run verbatim: every
field-level comparison (name, relative-name, phone, address, gender, face) is read, never
recomputed. This module only re-aggregates those results with the audit weight tables, groups
them per accused, writes Excel workbooks, and copies eligible portrait images used in each face
comparison. Read-only with respect to the pipeline's own data; all writes are local files under
the chosen output directory.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Optional

from .aggregate import AuditScore, aggregate_candidate
from .excel import write_audit_summary_workbook, write_component_comparison_workbook
from .images import ManifestEntry, copy_matched_images, load_manifest_index
from .weights import (
    AUDIT_WEIGHTS_WITH_FACE, AUDIT_WEIGHTS_WITHOUT_FACE, CATEGORY_WITH_FACE, CATEGORY_WITHOUT_FACE, FIELD_LABELS,
)

WITH_FACE_DIR = "with_face"
WITHOUT_FACE_DIR = "without_face"
MATCHED_IMAGES_DIR = "matched_images"
COMPONENT_FILE = "component_comparison.xlsx"
SUMMARY_FILE = "audit_summary.xlsx"
MANIFEST_FILE = "export_manifest.json"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


@dataclass
class AccusedEntry:
    person_id: str
    candidate_ids: list[str] = dc_field(default_factory=list)
    has_face_applicable: bool = False


@dataclass
class BuildResult:
    accused_total: int
    accused_with_face: int
    accused_without_face: int
    candidate_pairs_exported: int
    candidate_pairs_total_in_run: int
    candidates_omitted: list[dict[str, Any]]
    images_copied: int
    face_status_counts: dict[str, int]
    score_distribution: dict[str, int]
    input_scoring_run: str
    input_image_manifest: str
    input_local_images_root: Optional[str]


def _candidate_generation_rules(record: dict[str, Any]) -> str:
    rules = (record.get("candidate_generation") or {}).get("rule_names") or []
    return ",".join(rules)


def _face_status_label(record: dict[str, Any]) -> str:
    return (record.get("face") or {}).get("status", "unknown")


def _score_bucket(outcome: AuditScore) -> str:
    if outcome.insufficient_evidence:
        return "insufficient_evidence"
    score = outcome.final_score_percent or 0.0
    if score >= 85:
        return "A (>=85)"
    if score >= 70:
        return "B (70-84)"
    if score >= 50:
        return "C (50-69)"
    return "D (<50)"


def build_audit_export(
    scoring_run_dir: Path,
    image_manifest_path: Path,
    output_dir: Path,
    local_images_root: Optional[Path] = None,
    limit_accused: Optional[int] = None,
) -> BuildResult:
    records = _read_jsonl(scoring_run_dir / "scored_candidates.jsonl")
    manifest_index: dict[str, ManifestEntry] = load_manifest_index(image_manifest_path)

    accused: dict[str, AccusedEntry] = {}
    by_candidate: dict[str, dict[str, Any]] = {}
    by_candidate_outcome: dict[str, AuditScore] = {}
    for record in records:
        cid = record["candidate_id"]
        by_candidate[cid] = record
        outcome = aggregate_candidate(record)
        by_candidate_outcome[cid] = outcome
        for pid in (record["person_a_id"], record["person_b_id"]):
            entry = accused.setdefault(pid, AccusedEntry(person_id=pid))
            entry.candidate_ids.append(cid)
            if outcome.category == CATEGORY_WITH_FACE:
                entry.has_face_applicable = True

    all_accused_ids = sorted(accused)
    omitted: list[dict[str, Any]] = []
    if limit_accused is not None and len(all_accused_ids) > limit_accused:
        kept = set(all_accused_ids[:limit_accused])
        for pid in all_accused_ids[limit_accused:]:
            omitted.append({"accused_person_id": pid, "reason": f"limit_accused={limit_accused} applied for this export run"})
        all_accused_ids = sorted(kept)

    output_dir.mkdir(parents=True, exist_ok=True)
    images_copied_total = 0
    accused_rows: list[list[Any]] = []
    candidate_index_rows: list[list[Any]] = []
    face_status_counts: dict[str, int] = defaultdict(int)
    score_distribution: dict[str, int] = defaultdict(int)
    seen_pair_ids: set[str] = set()

    for pid in all_accused_ids:
        entry = accused[pid]
        category_dir = WITH_FACE_DIR if entry.has_face_applicable else WITHOUT_FACE_DIR
        accused_dir = output_dir / category_dir / f"accused_{pid}"
        accused_dir.mkdir(parents=True, exist_ok=True)

        candidate_rows, component_rows, face_rows = [], [], []
        images_copied_here = 0
        for cid in entry.candidate_ids:
            record = by_candidate[cid]
            outcome = by_candidate_outcome[cid]
            other_id = record["person_b_id"] if record["person_a_id"] == pid else record["person_a_id"]
            face_status = _face_status_label(record)
            face_status_counts[face_status] += 1
            if cid not in seen_pair_ids:
                seen_pair_ids.add(cid)
                score_distribution[_score_bucket(outcome)] += 1
                candidate_index_rows.append([
                    cid, record["person_a_id"], record["person_b_id"], outcome.category,
                    outcome.final_score_percent, outcome.evidence_coverage_percent, face_status,
                    outcome.insufficient_evidence,
                ])

            candidate_rows.append([
                cid, pid, other_id, record.get("source_pair"), _candidate_generation_rules(record),
                outcome.category, outcome.final_score_percent, outcome.evidence_coverage_percent,
                outcome.insufficient_evidence, face_status, outcome.face_technical_error, "", "",
            ])
            for comp in outcome.components:
                component_rows.append([
                    cid, pid, other_id, comp.field, round(comp.weight * 100, 1), comp.source_value,
                    comp.matched_value, comp.score, comp.status, comp.weighted_contribution, comp.explanation,
                ])
            face_block = record.get("face") or {}
            copied = []
            if outcome.category == CATEGORY_WITH_FACE and local_images_root is not None:
                copied = copy_matched_images(record, pid, manifest_index, local_images_root, accused_dir / MATCHED_IMAGES_DIR)
                images_copied_here += len(copied)
            face_rows.append([
                cid, pid, other_id, face_status, face_block.get("raw_cosine"), face_block.get("mapped_score"),
                face_block.get("pass_threshold"), face_block.get("threshold_outcome"), face_block.get("model"),
                face_block.get("media_id_a") if record["person_a_id"] == pid else face_block.get("media_id_b"),
                face_block.get("media_id_b") if record["person_a_id"] == pid else face_block.get("media_id_a"),
                ";".join(c.destination_filename for c in copied),
            ])

        config_rows = [[CATEGORY_WITH_FACE, FIELD_LABELS[f], round(w * 100, 1)] for f, w in AUDIT_WEIGHTS_WITH_FACE.items()]
        config_rows += [[CATEGORY_WITHOUT_FACE, FIELD_LABELS[f], round(w * 100, 1)] for f, w in AUDIT_WEIGHTS_WITHOUT_FACE.items()]
        write_component_comparison_workbook(accused_dir / COMPONENT_FILE, candidate_rows, component_rows, face_rows, config_rows)
        images_copied_total += images_copied_here
        accused_rows.append([pid, category_dir, len(entry.candidate_ids), images_copied_here])

    summary_rows = [
        ["accused_folders_total", len(all_accused_ids)],
        ["accused_with_face", sum(1 for pid in all_accused_ids if accused[pid].has_face_applicable)],
        ["accused_without_face", sum(1 for pid in all_accused_ids if not accused[pid].has_face_applicable)],
        ["candidate_pairs_in_input_run", len(records)],
        ["candidate_pairs_exported", len(seen_pair_ids)],
        ["candidates_omitted", len(omitted)],
        ["images_copied", images_copied_total],
        ["input_scoring_run", str(scoring_run_dir)],
        ["input_image_manifest", str(image_manifest_path)],
    ]
    write_audit_summary_workbook(
        output_dir / SUMMARY_FILE, summary_rows, accused_rows, candidate_index_rows,
        sorted(score_distribution.items()), sorted(face_status_counts.items()),
    )

    result = BuildResult(
        accused_total=len(all_accused_ids),
        accused_with_face=sum(1 for pid in all_accused_ids if accused[pid].has_face_applicable),
        accused_without_face=sum(1 for pid in all_accused_ids if not accused[pid].has_face_applicable),
        candidate_pairs_exported=len(seen_pair_ids), candidate_pairs_total_in_run=len(records),
        candidates_omitted=omitted, images_copied=images_copied_total,
        face_status_counts=dict(face_status_counts), score_distribution=dict(score_distribution),
        input_scoring_run=str(scoring_run_dir), input_image_manifest=str(image_manifest_path),
        input_local_images_root=str(local_images_root) if local_images_root else None,
    )
    (output_dir / MANIFEST_FILE).write_text(json.dumps(result.__dict__, indent=2, default=str), encoding="utf-8")
    return result
