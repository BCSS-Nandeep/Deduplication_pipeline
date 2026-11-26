"""Authoritative audit-export weight tables.

These are a separate, explicitly-scoped weighting used only to RE-AGGREGATE the per-field
comparison results that ``dedup_pipeline.scoring`` (score-final) already computed. They do not
change score-final's own weights (``dedup_pipeline.scoring.config.FINAL_WEIGHTS``), its own
0.90 face threshold, or any field-level comparison logic (name/relative-name/phone/address/
gender/face similarity are all read verbatim from an existing scoring run). Only the top-level
weighted-aggregate for this audit deliverable uses the two tables below, selected per candidate
pair by whether face evidence was applicable for that pair.

Age/DOB and alias are not present in either table, so they can never contribute to the audit
score, regardless of what a given rule_version's own field list contains.
"""

from __future__ import annotations

AUDIT_FIELDS_WITH_FACE = ("name", "face", "relative_name", "phone", "address", "gender")
AUDIT_WEIGHTS_WITH_FACE = {
    "name": 0.25, "face": 0.25, "relative_name": 0.20, "phone": 0.15, "address": 0.10, "gender": 0.05,
}

AUDIT_FIELDS_WITHOUT_FACE = ("name", "relative_name", "phone", "address", "gender")
AUDIT_WEIGHTS_WITHOUT_FACE = {
    "name": 0.30, "relative_name": 0.25, "phone": 0.20, "address": 0.15, "gender": 0.10,
}

EXCLUDED_FIELDS = ("age_dob", "alias")

FIELD_LABELS = {
    "name": "Full Name", "face": "Face Matching", "relative_name": "Father / Relative Name",
    "phone": "Phone Number", "address": "Address", "gender": "Gender",
}

CATEGORY_WITH_FACE = "with_face"
CATEGORY_WITHOUT_FACE = "without_face"


def _validate() -> None:
    for name, table, fields_ in (
        (CATEGORY_WITH_FACE, AUDIT_WEIGHTS_WITH_FACE, AUDIT_FIELDS_WITH_FACE),
        (CATEGORY_WITHOUT_FACE, AUDIT_WEIGHTS_WITHOUT_FACE, AUDIT_FIELDS_WITHOUT_FACE),
    ):
        if set(table) != set(fields_):
            raise AssertionError(f"{name}: weight table keys do not match the declared field order")
        total = sum(table.values())
        if abs(total - 1.0) > 1e-9:
            raise AssertionError(f"{name}: weights sum to {total!r}, not 1.0")
        for excluded in EXCLUDED_FIELDS:
            if excluded in table:
                raise AssertionError(f"{name}: {excluded!r} must not carry a weight")


_validate()
