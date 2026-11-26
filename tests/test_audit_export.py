"""Tests for the manual audit export (dedup_pipeline.audit_export).

Covers: both weightage configurations, missing-photo handling, the >0.90 face threshold boundary,
technical-error vs missing-image vs genuine-mismatch distinction, image-eligibility gating
(portraits only), and end-to-end Excel/image output correctness.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from openpyxl import load_workbook

from dedup_pipeline.audit_export import (
    AUDIT_WEIGHTS_WITH_FACE, AUDIT_WEIGHTS_WITHOUT_FACE, CATEGORY_WITH_FACE, CATEGORY_WITHOUT_FACE,
    aggregate_candidate, build_audit_export,
)
from dedup_pipeline.audit_export.images import copy_matched_images, eligible_media_for_candidate, load_manifest_index

from .conftest import make_document_image, make_portrait_image


def _field(applicable, score=None, values=None, detail=None, explanation="", conflict=None, reason=None):
    block = {"applicable": applicable, "score": score, "explanation": explanation}
    if values is not None:
        block["values"] = values
    if detail is not None:
        block["detail"] = detail
    if conflict is not None:
        block["conflict"] = conflict
    if reason is not None:
        block["not_applicable_reason"] = reason
    return block


def _record(candidate_id, a="p1", b="p2", fields=None, face=None, candidate_rules=None):
    return {
        "candidate_id": candidate_id, "person_a_id": a, "person_b_id": b,
        "source_pair": "V2-V2",
        "fields": fields or {},
        "face": face or {},
        "candidate_generation": {"rule_names": candidate_rules or ["name_exact"]},
    }


# ------------------------------------------------------------------------------- weight tables

def test_weight_tables_sum_to_100_and_exclude_age_and_alias():
    assert sum(AUDIT_WEIGHTS_WITH_FACE.values()) == pytest.approx(1.0)
    assert sum(AUDIT_WEIGHTS_WITHOUT_FACE.values()) == pytest.approx(1.0)
    assert "age_dob" not in AUDIT_WEIGHTS_WITH_FACE and "alias" not in AUDIT_WEIGHTS_WITH_FACE
    assert "age_dob" not in AUDIT_WEIGHTS_WITHOUT_FACE and "alias" not in AUDIT_WEIGHTS_WITHOUT_FACE
    assert AUDIT_WEIGHTS_WITH_FACE["face"] == 0.25 and AUDIT_WEIGHTS_WITH_FACE["name"] == 0.25
    assert AUDIT_WEIGHTS_WITHOUT_FACE["name"] == 0.30 and AUDIT_WEIGHTS_WITHOUT_FACE["gender"] == 0.10


# ------------------------------------------------------------------------------- aggregation

def _full_match_fields(face_block):
    return {
        "name": _field(True, 1.0, {"a": "Ravi Teja Nalla", "b": "Ravi Teja Nalla"}, {"status": "matching"}, "Exact match."),
        "relative_name": _field(True, 1.0, {"a": "X", "b": "X"}, {"status": "matching"}, "Exact match."),
        "phone": _field(True, 1.0, {"a": "******1111", "b": "******1111"}, explanation="Same phone number."),
        "address": _field(True, 1.0, {"a_present_text": "Town A", "b_present_text": "Town A"},
                          {"status": "matching", "address_kind": "present"}, "Address matches."),
        "gender": _field(True, 1.0, {"a": "Male", "b": "Male"}, explanation="Same gender."),
        "face": face_block,
    }


def test_with_face_category_and_full_score_when_everything_matches():
    face = _field(True, 1.0, detail={"status": "matching", "raw_cosine": 0.92, "mapped_score": 1.0,
                                     "pass_threshold": 0.90, "threshold_outcome": "passed"})
    record = _record("c1", fields=_full_match_fields(face))
    outcome = aggregate_candidate(record)
    assert outcome.category == CATEGORY_WITH_FACE
    assert outcome.final_score_percent == 100.0
    assert outcome.evidence_coverage_percent == 100.0
    assert not outcome.insufficient_evidence
    assert outcome.applicable_count == 6


def test_completed_face_comparison_that_fails_threshold_keeps_weight_and_scores_zero():
    """Mapped score at/below 0.90 is a genuine, completed comparison -- not unavailable evidence."""
    face = _field(True, 0.0, detail={"status": "conflicting", "raw_cosine": 0.03, "mapped_score": 0.0,
                                     "pass_threshold": 0.90, "threshold_outcome": "failed"})
    record = _record("c2", fields=_full_match_fields(face))
    outcome = aggregate_candidate(record)
    assert outcome.category == CATEGORY_WITH_FACE  # face WAS applicable (a real comparison happened)
    assert outcome.evidence_coverage_percent == 100.0  # face weight is still in the denominator
    face_component = next(c for c in outcome.components if c.field == "face")
    assert face_component.score == 0.0 and face_component.weighted_contribution == 0.0
    assert face_component.status == "conflicting"
    # 5 of 6 fields score 1.0, face scores 0 -> (0.25*1+0.20*1+0.15*1+0.10*1+0.05*1+0.25*0)/1.0*100 = 75.0
    assert outcome.final_score_percent == pytest.approx(75.0)


def test_boundary_mapped_score_exactly_0_90_is_a_failed_not_passed_threshold():
    face = _field(True, 0.0, detail={"status": "conflicting", "raw_cosine": 0.4692, "mapped_score": 0.90,
                                     "pass_threshold": 0.90, "threshold_outcome": "failed"})
    record = _record("c3", fields=_full_match_fields(face))
    outcome = aggregate_candidate(record)
    face_component = next(c for c in outcome.components if c.field == "face")
    assert face_component.score == 0.0
    assert outcome.category == CATEGORY_WITH_FACE


def test_missing_image_uses_without_face_weights_and_is_not_a_mismatch():
    face = _field(False, None, detail={"status": "unavailable"}, reason="skipped_no_image",
                  explanation="No usable image on at least one side.")
    record = _record("c4", fields=_full_match_fields(face))
    outcome = aggregate_candidate(record)
    assert outcome.category == CATEGORY_WITHOUT_FACE
    assert not outcome.face_technical_error
    assert "face" not in [c.field for c in outcome.components]
    # 5 non-face fields all score 1.0 under the without-face table -> 100%
    assert outcome.final_score_percent == pytest.approx(100.0)
    assert outcome.evidence_coverage_percent == 100.0


def test_technical_error_is_distinguished_from_missing_image():
    face = _field(False, None, detail={"status": "technical_error", "error_kind": "service_timeout"},
                  reason="error", explanation="The face service failed.")
    record = _record("c5", fields=_full_match_fields(face))
    outcome = aggregate_candidate(record)
    assert outcome.category == CATEGORY_WITHOUT_FACE
    assert outcome.face_technical_error is True  # distinct flag from the plain missing-image case


def test_insufficient_evidence_when_nothing_is_applicable():
    fields = {
        "name": _field(False, reason="name_missing", explanation="Missing."),
        "relative_name": _field(False, reason="relative_name_missing", explanation="Missing."),
        "phone": _field(False, reason="no_usable_phone", explanation="Missing."),
        "address": _field(False, reason="no_comparable_address", explanation="Missing."),
        "gender": _field(False, reason="gender_not_definite", explanation="Missing."),
        "face": _field(False, detail={"status": "unavailable"}, reason="skipped_no_image", explanation="Missing."),
    }
    outcome = aggregate_candidate(_record("c6", fields=fields))
    assert outcome.final_score_percent is None
    assert outcome.insufficient_evidence
    assert outcome.applicable_count == 0
    assert outcome.evidence_coverage_percent == 0.0


# ------------------------------------------------------------------------------- image eligibility

def test_only_candidate_portrait_media_is_eligible_for_copying(tmp_path):
    manifest_path = tmp_path / "image_manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r) for r in [
            {"person_id": "p1", "media_id": "m1", "path_ref": "p1.jpg", "resolved_suffix": "",
             "media_class": "CANDIDATE_PORTRAIT", "usable_for_face_recognition": True},
            {"person_id": "p2", "media_id": "m2", "path_ref": "p2.jpg", "resolved_suffix": "",
             "media_class": "IDENTITY_DOCUMENT", "usable_for_face_recognition": False},
        ]), encoding="utf-8",
    )
    index = load_manifest_index(manifest_path)
    record = _record("c1", a="p1", b="p2", face={"media_id_a": "m1", "media_id_b": "m2"})
    eligible = eligible_media_for_candidate(record, index)
    assert eligible == [("p1", "m1")]  # the IDENTITY_DOCUMENT media (m2) is excluded


def test_copy_matched_images_never_copies_a_document_even_if_referenced(tmp_path):
    images_root = tmp_path / "local_files"
    images_root.mkdir()
    (images_root / "p1.jpg").write_bytes(make_portrait_image())
    (images_root / "p2.jpg").write_bytes(make_document_image())
    manifest_path = tmp_path / "image_manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r) for r in [
            {"person_id": "p1", "media_id": "m1", "path_ref": "p1.jpg", "resolved_suffix": "",
             "media_class": "CANDIDATE_PORTRAIT", "usable_for_face_recognition": True},
            {"person_id": "p2", "media_id": "m2", "path_ref": "p2.jpg", "resolved_suffix": "",
             "media_class": "IDENTITY_DOCUMENT", "usable_for_face_recognition": False},
        ]), encoding="utf-8",
    )
    index = load_manifest_index(manifest_path)
    record = _record("c1", a="p1", b="p2", face={"media_id_a": "m1", "media_id_b": "m2"})
    dest = tmp_path / "matched_images"
    copied = copy_matched_images(record, "p1", index, images_root, dest)
    assert len(copied) == 1
    assert copied[0].media_id == "m1"
    assert (dest / "README.txt").is_file()  # explains presence here is not itself a face-match claim
    assert "face_" in copied[0].destination_filename  # outcome tag, e.g. face_unavailable
    image_files = [p for p in dest.iterdir() if p.name != "README.txt"]
    assert image_files == [dest / copied[0].destination_filename]


# ------------------------------------------------------------------------------- end-to-end builder

def _write_manifest(path: Path, entries: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(e) for e in entries), encoding="utf-8")


def test_build_audit_export_end_to_end(tmp_path):
    scoring_run = tmp_path / "scoring_run"
    scoring_run.mkdir()
    images_root = tmp_path / "local_files"
    images_root.mkdir()
    for name, bytes_fn in (("alpha.jpg", make_portrait_image), ("beta.jpg", make_portrait_image), ("gamma.jpg", make_portrait_image)):
        (images_root / name).write_bytes(bytes_fn())

    face_pass = _field(True, 1.0, detail={"status": "matching", "raw_cosine": 0.9, "mapped_score": 1.0,
                                          "pass_threshold": 0.90, "threshold_outcome": "passed"})
    face_pass_block = {"status": "compared", "raw_cosine": 0.9, "mapped_score": 1.0, "pass_threshold": 0.90,
                       "threshold_outcome": "passed", "model": "buffalo_l", "media_id_a": "ma", "media_id_b": "mb"}
    face_missing = _field(False, detail={"status": "unavailable"}, reason="skipped_no_image")
    face_missing_block = {"status": "skipped_no_image"}

    rec1 = _record("alpha:beta", a="alpha", b="beta", fields=_full_match_fields(face_pass), candidate_rules=["name_exact"])
    rec1["face"] = face_pass_block
    rec2 = _record("alpha:gamma", a="alpha", b="gamma", fields={**_full_match_fields(face_missing)}, candidate_rules=["phone_exact"])
    rec2["face"] = face_missing_block

    (scoring_run / "scored_candidates.jsonl").write_text(
        "\n".join(json.dumps(r) for r in (rec1, rec2)), encoding="utf-8",
    )
    manifest_path = tmp_path / "image_manifest.jsonl"
    _write_manifest(manifest_path, [
        {"person_id": "alpha", "media_id": "ma", "path_ref": "alpha.jpg", "resolved_suffix": "",
         "media_class": "CANDIDATE_PORTRAIT", "usable_for_face_recognition": True},
        {"person_id": "beta", "media_id": "mb", "path_ref": "beta.jpg", "resolved_suffix": "",
         "media_class": "CANDIDATE_PORTRAIT", "usable_for_face_recognition": True},
    ])

    output_dir = tmp_path / "dedup_audit"
    result = build_audit_export(scoring_run, manifest_path, output_dir, local_images_root=images_root)

    assert result.accused_total == 3  # alpha, beta, gamma
    # alpha: in alpha:beta (face available) and alpha:gamma (face missing) -> has_face_applicable=True -> with_face
    # beta: only in alpha:beta (face available) -> with_face
    # gamma: only in alpha:gamma (face missing) -> without_face
    assert result.accused_with_face == 2  # alpha, beta
    assert result.accused_without_face == 1  # gamma
    assert result.candidate_pairs_exported == 2
    # Each accused folder is self-contained: alpha:beta's two portraits are copied once into alpha's
    # own matched_images/ and once into beta's own matched_images/ (image-to-accused provenance is
    # per folder, by design, so a reviewer never has to leave one accused's dossier).
    assert result.images_copied == 4

    alpha_dir = output_dir / "with_face" / "accused_alpha"
    assert alpha_dir.is_dir()
    assert (alpha_dir / "component_comparison.xlsx").is_file()
    assert (alpha_dir / "matched_images").is_dir()
    assert (alpha_dir / "matched_images" / "README.txt").is_file()
    image_files = [p for p in (alpha_dir / "matched_images").iterdir() if p.name != "README.txt"]
    assert len(image_files) == 2  # alpha's own portrait + beta's portrait, both used in the alpha:beta comparison
    assert all("face_pass" in p.name for p in image_files)  # this pair's comparison passed the threshold

    wb = load_workbook(alpha_dir / "component_comparison.xlsx")
    assert "Candidates" in wb.sheetnames and "Component Breakdown" in wb.sheetnames
    assert "Face Detail" in wb.sheetnames and "Scoring Configuration" in wb.sheetnames
    candidates_sheet = wb["Candidates"]
    header = [c.value for c in candidates_sheet[1]]
    assert "reviewer_decision" in header and "reviewer_notes" in header
    data_rows = list(candidates_sheet.iter_rows(min_row=2, values_only=True))
    assert len(data_rows) == 2  # alpha participates in both candidates
    decision_idx = header.index("reviewer_decision")
    notes_idx = header.index("reviewer_notes")
    assert all(row[decision_idx] in (None, "") for row in data_rows)
    assert all(row[notes_idx] in (None, "") for row in data_rows)

    beta_dir = output_dir / "with_face" / "accused_beta"
    assert beta_dir.is_dir()
    beta_image_files = [p for p in (beta_dir / "matched_images").iterdir() if p.name != "README.txt"]
    assert len(beta_image_files) == 2

    gamma_dir = output_dir / "without_face" / "accused_gamma"
    assert gamma_dir.is_dir()
    assert not (gamma_dir / "matched_images").exists()

    summary_wb = load_workbook(output_dir / "audit_summary.xlsx")
    assert set(summary_wb.sheetnames) >= {"Summary", "Score Distribution", "Face Comparison Outcomes", "Accused Index", "Candidate Index"}
    candidate_index_rows = list(summary_wb["Candidate Index"].iter_rows(min_row=2, values_only=True))
    assert len(candidate_index_rows) == 2
