"""Excel workbook writers for the manual audit export. Uses openpyxl only (no formulas, no macros)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.worksheet.worksheet import Worksheet

HEADER_FONT = Font(bold=True)
REVIEW_DECISIONS_NOTE = "Allowed values: confirm_same_person | reject_match | needs_further_review | unable_to_verify (leave blank until reviewed)"


def _write_sheet(wb: Workbook, title: str, headers: Sequence[str], rows: Iterable[Sequence[Any]], first: bool = False) -> Worksheet:
    ws = wb.active if first and wb.active.title == "Sheet" else wb.create_sheet(title=title)
    ws.title = title
    ws.append(list(headers))
    for cell in ws[1]:
        cell.font = HEADER_FONT
    for row in rows:
        ws.append(list(row))
    for col in ws.columns:
        width = min(60, max((len(str(c.value)) for c in col if c.value is not None), default=10) + 2)
        ws.column_dimensions[col[0].column_letter].width = width
    ws.freeze_panes = "A2"
    return ws


# --------------------------------------------------------------------- per-accused workbook

CANDIDATE_HEADERS = (
    "candidate_id", "accused_person_id", "counterpart_person_id", "source_pair",
    "candidate_generation_rules", "audit_category", "final_score_percent", "evidence_coverage_percent",
    "insufficient_evidence", "face_status", "face_technical_error",
    "reviewer_decision", "reviewer_notes",
)
COMPONENT_HEADERS = (
    "candidate_id", "accused_person_id", "counterpart_person_id", "field", "configured_weight_percent",
    "source_value", "matched_value", "field_score", "status", "weighted_contribution_points", "explanation",
)
FACE_HEADERS = (
    "candidate_id", "accused_person_id", "counterpart_person_id", "face_status", "raw_cosine",
    "mapped_score", "pass_threshold", "threshold_outcome", "model", "media_id_self", "media_id_counterpart",
    "images_copied",
)
CONFIG_HEADERS = ("category", "field", "weight_percent")


def write_component_comparison_workbook(
    path: Path,
    candidate_rows: list[Sequence[Any]],
    component_rows: list[Sequence[Any]],
    face_rows: list[Sequence[Any]],
    config_rows: list[Sequence[Any]],
) -> None:
    wb = Workbook()
    _write_sheet(wb, "Candidates", CANDIDATE_HEADERS, candidate_rows, first=True)
    _write_sheet(wb, "Component Breakdown", COMPONENT_HEADERS, component_rows)
    _write_sheet(wb, "Face Detail", FACE_HEADERS, face_rows)
    cfg_ws = _write_sheet(wb, "Scoring Configuration", CONFIG_HEADERS, config_rows)
    cfg_ws.append([])
    cfg_ws.append(["Face pass rule", "mapped score strictly greater than 0.90", ""])
    cfg_ws.append(["Excluded from score", "age_dob, alias (not used by this audit export)", ""])
    cfg_ws.append(["Reviewer decision values", REVIEW_DECISIONS_NOTE, ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


# --------------------------------------------------------------------- top-level summary workbook

SUMMARY_HEADERS = ("metric", "value")
ACCUSED_INDEX_HEADERS = ("accused_person_id", "audit_category_folder", "candidate_count", "images_copied")
CANDIDATE_INDEX_HEADERS = (
    "candidate_id", "person_a_id", "person_b_id", "audit_category", "final_score_percent",
    "evidence_coverage_percent", "face_status", "insufficient_evidence",
)


def write_audit_summary_workbook(
    path: Path,
    summary_rows: list[Sequence[Any]],
    accused_rows: list[Sequence[Any]],
    candidate_rows: list[Sequence[Any]],
    score_distribution_rows: list[Sequence[Any]],
    face_status_rows: list[Sequence[Any]],
) -> None:
    wb = Workbook()
    _write_sheet(wb, "Summary", SUMMARY_HEADERS, summary_rows, first=True)
    _write_sheet(wb, "Score Distribution", ("score_band_or_bucket", "count"), score_distribution_rows)
    _write_sheet(wb, "Face Comparison Outcomes", ("face_status", "count"), face_status_rows)
    _write_sheet(wb, "Accused Index", ACCUSED_INDEX_HEADERS, accused_rows)
    _write_sheet(wb, "Candidate Index", CANDIDATE_INDEX_HEADERS, candidate_rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
