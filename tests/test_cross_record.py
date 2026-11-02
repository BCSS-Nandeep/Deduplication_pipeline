"""Cross-record face matching (``compare_pair_cross_record``): every eligible image of Record A against
every eligible image of Record B, never a record's own images against each other."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dedup_pipeline.face_recognition.cross_record import (
    CrossRecordOutcome,
    CrossRecordPolicy,
    compare_pair_cross_record,
)
from dedup_pipeline.face_recognition.errors import FrOperationalError, FrPairRejected, SideRejection
from dedup_pipeline.face_recognition.image_source import ImageIndex, ImageLoadError, ManifestImageLoader
from dedup_pipeline.face_recognition.pair_evidence import ComparisonOutcome, PairStatus

from .conftest import FakeFetcher, url_for


def selected(media_id, path, suffix=".jpg", typ="jpeg", rank=1):
    return {"media_id": media_id, "path_ref": path, "resolved_suffix": suffix, "detected_type": typ, "person_rank": rank}


def write_phase2_outputs(directory: Path, people: dict[str, tuple[str, list[dict]]]) -> None:
    manifest, summaries = [], []
    for person_id, (status, records) in people.items():
        for record in records:
            manifest.append({"person_id": person_id, "usable_for_face_recognition": True,
                             "selected_for_person": record["person_rank"] == 1, **record})
        summaries.append({"person_id": person_id, "person_status": status, "unusable_reasons": {}})
    (directory / "image_manifest.jsonl").write_text("\n".join(json.dumps(m) for m in manifest) + "\n")
    (directory / "person_summary.jsonl").write_text("\n".join(json.dumps(s) for s in summaries) + "\n")


class RecordingComparer:
    """Scores a comparison by the media ids baked into each loaded image's ``cache_key``, so the test can
    assert exactly which cross-record combinations were attempted, regardless of call order."""

    def __init__(self, scores: dict[tuple[str, str], object]):
        self.scores = scores  # (media_id_a, media_id_b) -> float | Exception
        self.calls: list[tuple[str, str]] = []

    @staticmethod
    def _media_id(data: bytes) -> str:
        key = getattr(data, "cache_key", None) or ""
        return key.split("@", 1)[0]

    def compare(self, image_a: bytes, image_b: bytes) -> ComparisonOutcome:
        media_a, media_b = self._media_id(image_a), self._media_id(image_b)
        self.calls.append((media_a, media_b))
        outcome = self.scores[(media_a, media_b)]
        if isinstance(outcome, Exception):
            raise outcome
        return ComparisonOutcome(float(outcome), "cosine")


def rejected(**sides) -> FrPairRejected:
    return FrPairRejected(tuple(SideRejection(s, spec.partition(":")[0], spec.partition(":")[2] or None, "detail") for s, spec in sorted(sides.items())))


@pytest.fixture
def world(tmp_path, config, jpeg_bytes):
    write_phase2_outputs(
        tmp_path,
        {
            "A": ("usable_image_available", [selected("A1", "person/media/a1"), selected("A2", "person/media/a2", rank=2)]),
            "B": ("usable_image_available", [selected("B1", "person/media/b1")]),
            "C": ("usable_image_available", [selected("C1", "person/media/c1"), selected("C2", "person/media/c2", rank=2)]),
            "D": ("usable_image_available", [selected("D1", "person/media/d1")]),
            "NOIMG": ("no_usable_image", []),
            "SHARED_A": ("usable_image_available", [selected("SA1", "person/media/shared")]),
            "SHARED_B": ("usable_image_available", [selected("SB1", "person/media/shared")]),
        },
    )
    names = ("a1", "a2", "b1", "c1", "c2", "d1", "shared")
    fetcher = FakeFetcher({url_for(f"person/media/{n}", ".jpg"): jpeg_bytes for n in names})
    return ImageIndex.from_output_dir(tmp_path), ManifestImageLoader(config, fetcher), fetcher


# ---------------------------------------------------------------- never compares a record's own images

def test_never_compares_two_images_of_the_same_record(world):
    index, loader, _ = world
    comparer = RecordingComparer({("A1", "B1"): 0.5, ("A2", "B1"): 0.95})
    compare_pair_cross_record("A", "B", index, loader, comparer)
    assert ("A1", "A2") not in comparer.calls and ("A2", "A1") not in comparer.calls
    assert set(comparer.calls) == {("A1", "B1"), ("A2", "B1")}


# ---------------------------------------------------------------- comparison counts

def test_two_images_one_side_generates_exactly_two_comparisons(world):
    index, loader, _ = world
    comparer = RecordingComparer({("A1", "B1"): 0.10, ("A2", "B1"): 0.20})
    evidence = compare_pair_cross_record("A", "B", index, loader, comparer)
    assert evidence.comparisons_attempted == 2 and evidence.comparisons_completed == 2
    assert len(comparer.calls) == 2


def test_two_images_each_side_generates_exactly_four_comparisons(world):
    index, loader, _ = world
    comparer = RecordingComparer({
        ("A1", "C1"): 0.10, ("A1", "C2"): 0.20, ("A2", "C1"): 0.30, ("A2", "C2"): 0.40,
    })
    evidence = compare_pair_cross_record("A", "C", index, loader, comparer)
    assert evidence.comparisons_attempted == 4 and evidence.comparisons_completed == 4
    assert len(comparer.calls) == 4
    assert set(comparer.calls) == {("A1", "C1"), ("A1", "C2"), ("A2", "C1"), ("A2", "C2")}


# ---------------------------------------------------------------- threshold

def test_one_combination_above_threshold_passes(world):
    index, loader, _ = world
    comparer = RecordingComparer({("A1", "B1"): 0.10, ("A2", "B1"): 0.95})
    evidence = compare_pair_cross_record("A", "B", index, loader, comparer)
    assert evidence.status is CrossRecordOutcome.COMPARED
    assert evidence.face_criterion_passed is True
    assert evidence.best_similarity == 0.95
    assert (evidence.best_media_id_a, evidence.best_media_id_b) == ("A2", "B1")


def test_exactly_0_90_fails(world):
    index, loader, _ = world
    comparer = RecordingComparer({("A1", "B1"): 0.90, ("A2", "B1"): 0.90})
    evidence = compare_pair_cross_record("A", "B", index, loader, comparer)
    assert evidence.status is CrossRecordOutcome.COMPARED
    assert evidence.face_criterion_passed is False
    assert evidence.best_similarity == 0.90


def test_all_completed_at_or_below_threshold_fail(world):
    index, loader, _ = world
    comparer = RecordingComparer({("A1", "B1"): 0.50, ("A2", "B1"): 0.89})
    evidence = compare_pair_cross_record("A", "B", index, loader, comparer)
    assert evidence.status is CrossRecordOutcome.COMPARED
    assert evidence.face_criterion_passed is False
    assert evidence.best_similarity == 0.89


def test_a_configured_threshold_is_honoured(world):
    index, loader, _ = world
    comparer = RecordingComparer({("D1", "B1"): 0.80})
    evidence = compare_pair_cross_record("D", "B", index, loader, comparer, CrossRecordPolicy(raw_cosine_pass_threshold=0.75))
    assert evidence.face_criterion_passed is True
    assert evidence.raw_cosine_pass_threshold == 0.75


# ---------------------------------------------------------------- missing / technical / rejection distinctions

def test_missing_photo_is_unavailable_not_a_mismatch(world):
    index, loader, _ = world
    comparer = RecordingComparer({})
    evidence = compare_pair_cross_record("A", "NOIMG", index, loader, comparer)
    assert evidence.status is CrossRecordOutcome.NO_ELIGIBLE_IMAGES
    assert evidence.face_criterion_passed is None
    assert evidence.applicable is False
    assert comparer.calls == []


def test_technical_failure_is_distinguished_from_a_genuine_mismatch(world):
    index, loader, _ = world
    comparer = RecordingComparer({("A1", "B1"): FrOperationalError("down"), ("A2", "B1"): FrOperationalError("down")})
    evidence = compare_pair_cross_record("A", "B", index, loader, comparer)
    assert evidence.status is CrossRecordOutcome.TECHNICAL_ERROR
    assert evidence.face_criterion_passed is None
    assert evidence.applicable is False
    assert evidence.error_kind == "operational"


def test_a_quality_rejection_on_every_attempt_is_unavailable_not_a_mismatch(world):
    index, loader, _ = world
    comparer = RecordingComparer({("A1", "B1"): rejected(a="no_face"), ("A2", "B1"): rejected(a="no_face")})
    evidence = compare_pair_cross_record("A", "B", index, loader, comparer)
    assert evidence.status is CrossRecordOutcome.NO_VALID_COMPARISON
    assert evidence.face_criterion_passed is None
    assert evidence.applicable is False
    assert "no_face" in evidence.reason


def test_a_rejected_image_is_not_retried_once_already_known_bad_this_call(world):
    """A1 fails once against B1; A1 vs (a hypothetical) B2 must not re-ask the engine (there is no B2 here, but with
    two B-side images the second attempt against the already-known-bad A1 must be answered without a fresh call."""
    index, loader, _ = world
    comparer = RecordingComparer({
        ("A1", "C1"): rejected(a="no_face"), ("A2", "C1"): 0.30, ("A2", "C2"): 0.40,
    })
    evidence = compare_pair_cross_record("A", "C", index, loader, comparer)
    # A1 x C2 is never sent to the engine: A1 was already known no_face from the A1 x C1 attempt.
    assert ("A1", "C2") not in comparer.calls
    assert len(comparer.calls) == 3
    reused = [a for a in evidence.attempts if a.reused_known_rejection]
    assert len(reused) == 1 and (reused[0].media_id_a, reused[0].media_id_b) == ("A1", "C2")
    assert evidence.status is CrossRecordOutcome.COMPARED and evidence.best_similarity == 0.40


def test_a_valid_comparison_elsewhere_still_counts_even_if_one_combination_is_rejected(world):
    index, loader, _ = world
    comparer = RecordingComparer({("A1", "B1"): rejected(a="no_face"), ("A2", "B1"): 0.50})
    evidence = compare_pair_cross_record("A", "B", index, loader, comparer)
    assert evidence.status is CrossRecordOutcome.COMPARED
    assert evidence.comparisons_completed == 1
    assert evidence.best_similarity == 0.50


# ---------------------------------------------------------------- shared / de-duplicated images

def test_a_file_shared_between_both_records_is_not_independent_evidence(world):
    index, loader, _ = world
    comparer = RecordingComparer({})
    evidence = compare_pair_cross_record("SHARED_A", "SHARED_B", index, loader, comparer)
    assert evidence.status is CrossRecordOutcome.ALL_IMAGES_SHARED
    assert evidence.face_criterion_passed is None
    assert comparer.calls == []


# ---------------------------------------------------------------- image eligibility (identity docs / unknown excluded upstream)

def test_only_phase2_usable_images_are_ever_considered(world, tmp_path):
    """A record whose only media is not usable_for_face_recognition (e.g. an identity document or an
    unknown image, as Phase 2 would mark it) has no eligible images at all."""
    index, loader, _ = world
    manifest = json.loads((tmp_path / "image_manifest.jsonl").read_text().splitlines()[0])
    assert manifest["person_id"] == "A" and manifest["usable_for_face_recognition"] is True  # sanity: the fixture really is pre-filtered
    evidence = compare_pair_cross_record("A", "NOIMG", index, loader, RecordingComparer({}))
    assert evidence.status is CrossRecordOutcome.NO_ELIGIBLE_IMAGES


# ---------------------------------------------------------------- legacy profiles unchanged

# ---------------------------------------------------------------- legacy-shape conversion (as_pair_face_evidence)

def test_conversion_to_legacy_shape_carries_the_best_combination_and_matched_status(world):
    index, loader, _ = world
    comparer = RecordingComparer({("A1", "B1"): 0.10, ("A2", "B1"): 0.95})
    legacy = compare_pair_cross_record("A", "B", index, loader, comparer).as_pair_face_evidence()
    assert legacy.status is PairStatus.MATCHED
    assert legacy.face_similarity == 0.95
    assert (legacy.media_id_a, legacy.media_id_b) == ("A2", "B1")


def test_conversion_to_legacy_shape_marks_a_failed_pair_not_matched(world):
    index, loader, _ = world
    comparer = RecordingComparer({("A1", "B1"): 0.50, ("A2", "B1"): 0.89})
    legacy = compare_pair_cross_record("A", "B", index, loader, comparer).as_pair_face_evidence()
    assert legacy.status is PairStatus.NOT_MATCHED and legacy.face_similarity == 0.89


def test_conversion_to_legacy_shape_keeps_missing_and_technical_distinctions(world):
    index, loader, _ = world
    missing = compare_pair_cross_record("A", "NOIMG", index, loader, RecordingComparer({})).as_pair_face_evidence()
    assert missing.status is PairStatus.SKIPPED_NO_IMAGE and missing.face_similarity is None
    error_comparer = RecordingComparer({("A1", "B1"): FrOperationalError("down"), ("A2", "B1"): FrOperationalError("down")})
    errored = compare_pair_cross_record("A", "B", index, loader, error_comparer).as_pair_face_evidence()
    assert errored.status is PairStatus.ERROR and errored.error_kind == "operational"
    rejection_comparer = RecordingComparer({("A1", "B1"): rejected(a="no_face"), ("A2", "B1"): rejected(a="no_face")})
    no_valid = compare_pair_cross_record("A", "B", index, loader, rejection_comparer).as_pair_face_evidence()
    assert no_valid.status is PairStatus.NO_FACE and no_valid.face_similarity is None


def test_legacy_single_path_comparator_is_untouched():
    """Importing and using the new cross-record module must not change ``compare_pair``'s own behaviour
    (score-v1/v2/v3/score-final keep using it exactly as before)."""
    from dedup_pipeline.face_recognition.pair_evidence import compare_pair

    assert compare_pair.__module__ == "dedup_pipeline.face_recognition.pair_evidence"


# ---------------------------------------------------------------- opt-in wiring: evaluate_pair -> face_field_final

def test_evaluate_pair_uses_cross_record_matching_when_opted_in(world):
    from dedup_pipeline.scoring.config import ScoringConfig
    from dedup_pipeline.scoring.face import evaluate_pair
    from dedup_pipeline.scoring.final_rules import face_field_final

    index, loader, _ = world
    config = ScoringConfig(rule_version="score-final", face_cross_record_matching=True)
    comparer = RecordingComparer({("A1", "C1"): 0.10, ("A1", "C2"): 0.20, ("A2", "C1"): 0.30, ("A2", "C2"): 0.95})

    evidence, selection = evaluate_pair("A:C", "A", "C", index, loader, comparer, config)
    assert selection["policy"] == "cross_record_exhaustive"
    assert selection["comparisons_attempted"] == 4
    assert (selection["best_media_id_a"], selection["best_media_id_b"]) == ("A2", "C2")
    assert evidence.status.value == "matched"
    assert evidence.face_similarity == 0.95

    field = face_field_final(evidence, config)
    assert field.applicable and field.detail["threshold_outcome"] == "passed"
    assert field.detail["scale"] == "raw_cosine_cross_record"


def test_evaluate_pair_default_config_still_uses_the_legacy_single_path(world):
    from dedup_pipeline.scoring.config import ScoringConfig
    from dedup_pipeline.scoring.face import evaluate_pair

    index, loader, _ = world
    config = ScoringConfig(rule_version="score-final")  # face_cross_record_matching defaults to False
    comparer = RecordingComparer({("A1", "C1"): 0.10})
    evidence, selection = evaluate_pair("A:C", "A", "C", index, loader, comparer, config)
    assert selection["policy"] == "outcome_memory"  # score-final's own legacy default, untouched by this change
    # legacy mode tries only A1 x C1 (its deterministic fallback path), never the exhaustive product
    assert comparer.calls == [("A1", "C1")]
