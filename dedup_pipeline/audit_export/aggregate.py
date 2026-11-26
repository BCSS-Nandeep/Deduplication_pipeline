"""Re-aggregate an existing score-final record's per-field results with the audit weight tables.

Every comparison value (score, applicable, status, source/matched text) is read verbatim from a
``scored_candidates.jsonl`` record produced by the real ``dedup_pipeline.scoring`` pipeline. Nothing
here recomputes a name, phone, address or face similarity -- this module only re-weights results
that already exist, using the two tables in :mod:`dedup_pipeline.audit_export.weights` instead of
score-final's own flat 25/25/20/15/10/5 table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .weights import (
    AUDIT_WEIGHTS_WITH_FACE, AUDIT_WEIGHTS_WITHOUT_FACE, CATEGORY_WITH_FACE, CATEGORY_WITHOUT_FACE,
)

# Status values a reviewer must be able to tell apart (requirement: distinguish genuine mismatch,
# missing evidence, skipped comparison, and technical error).
STATUS_MATCHING = "matching"
STATUS_CONFLICTING = "conflicting"
STATUS_UNAVAILABLE = "unavailable"
STATUS_TECHNICAL_ERROR = "technical_error"
STATUS_PARTIAL = "partial"


@dataclass(frozen=True)
class AuditComponent:
    field: str
    label: str
    weight: float  # the audit table's configured weight for this field (fraction of 1.0)
    applicable: bool
    score: Optional[float]
    status: str
    weighted_contribution: Optional[float]
    source_value: Optional[str]
    matched_value: Optional[str]
    explanation: str
    reason_not_applicable: Optional[str]


@dataclass(frozen=True)
class AuditScore:
    category: str  # "with_face" | "without_face"
    components: tuple[AuditComponent, ...]
    final_score_percent: Optional[float]
    evidence_coverage_percent: float
    insufficient_evidence: bool
    applicable_count: int
    face_technical_error: bool  # face comparison could not be evaluated at all (service/model failure)


def _face_status(field_block: dict[str, Any], applicable: bool) -> str:
    detail = field_block.get("detail") or {}
    status = detail.get("status")
    if status in (STATUS_MATCHING, STATUS_CONFLICTING, STATUS_TECHNICAL_ERROR):
        return status
    return STATUS_UNAVAILABLE if not applicable else STATUS_MATCHING


def _name_like_status(field_block: dict[str, Any], applicable: bool) -> str:
    detail = field_block.get("detail") or {}
    status = detail.get("status")
    if status in (STATUS_MATCHING, STATUS_CONFLICTING, STATUS_PARTIAL, STATUS_UNAVAILABLE):
        return status
    return STATUS_UNAVAILABLE if not applicable else STATUS_PARTIAL


def _plain_status(field_block: dict[str, Any], applicable: bool) -> str:
    if not applicable:
        return STATUS_UNAVAILABLE
    score = field_block.get("score")
    if field_block.get("conflict") or score == 0.0:
        return STATUS_CONFLICTING
    return STATUS_MATCHING


def _values_for(field: str, field_block: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    values = field_block.get("values") or {}
    if field == "address":
        detail = field_block.get("detail") or {}
        kind = detail.get("address_kind")
        if kind == "present":
            return values.get("a_present_text"), values.get("b_present_text")
        if kind == "permanent":
            return values.get("a_permanent_text"), values.get("b_permanent_text")
        a = values.get("a_present_text") or values.get("a_permanent_text")
        b = values.get("b_present_text") or values.get("b_permanent_text")
        return a, b
    return values.get("a"), values.get("b")


def _component(field: str, weight: float, label: str, field_block: dict[str, Any]) -> AuditComponent:
    applicable = bool(field_block.get("applicable"))
    score = field_block.get("score") if applicable else None
    if field == "face":
        status = _face_status(field_block, applicable)
    elif field in ("name", "relative_name", "address"):
        status = _name_like_status(field_block, applicable)
    else:
        status = _plain_status(field_block, applicable)
    source_value, matched_value = (None, None) if field == "face" else _values_for(field, field_block)
    contribution = round(weight * score, 4) if applicable and score is not None else None
    return AuditComponent(
        field=field, label=label, weight=weight, applicable=applicable, score=score, status=status,
        weighted_contribution=contribution, source_value=source_value, matched_value=matched_value,
        explanation=field_block.get("explanation", ""),
        reason_not_applicable=field_block.get("not_applicable_reason"),
    )


def aggregate_candidate(record: dict[str, Any]) -> AuditScore:
    """Build the audit presentation score for one already-scored candidate record."""
    fields = record.get("fields") or {}
    face_block = fields.get("face") or {}
    face_applicable = bool(face_block.get("applicable"))
    face_detail = face_block.get("detail") or {}
    face_technical_error = (not face_applicable) and face_detail.get("status") == STATUS_TECHNICAL_ERROR

    if face_applicable:
        category, weight_table = CATEGORY_WITH_FACE, AUDIT_WEIGHTS_WITH_FACE
    else:
        category, weight_table = CATEGORY_WITHOUT_FACE, AUDIT_WEIGHTS_WITHOUT_FACE

    from .weights import FIELD_LABELS
    components = tuple(
        _component(name, weight, FIELD_LABELS[name], fields.get(name) or {"applicable": False})
        for name, weight in weight_table.items()
    )
    applicable = [c for c in components if c.applicable and c.weighted_contribution is not None]
    applicable_weight = sum(c.weight for c in applicable)
    final_score = (sum(c.weighted_contribution for c in applicable) / applicable_weight * 100) if applicable_weight > 0 else None
    coverage = round(applicable_weight * 100, 1)  # weight_table always sums to 1.0 (enforced in weights.py)
    return AuditScore(
        category=category, components=components,
        final_score_percent=None if final_score is None else round(final_score, 1),
        evidence_coverage_percent=coverage, insufficient_evidence=final_score is None,
        applicable_count=len(applicable), face_technical_error=face_technical_error,
    )
