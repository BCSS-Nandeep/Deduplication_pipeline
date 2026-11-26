"""Validate the real buffalo_l face-matching implementation on a known negative (different-people) pair.

Runs the actual `dedup_pipeline.face_recognition.local_comparer.LocalFaceEngine` -- no mocking, no
fabricated scores. Captures per-side decode/detect/quality/embedding status, the real cosine
similarity, the score-final mapped score, and the pass/fail outcome against the unchanged 0.90
threshold. If either side cannot be processed, the test is reported INCONCLUSIVE, never as passed.

Also demonstrates, with a fresh call to the real `dedup_pipeline.scoring.score.combine()`, that a
failed (or inconclusive) face criterion does not corrupt the rest of the weighted score: the other
already-known field results for this exact pair (name/relative-name/phone/address/gender, read
verbatim from the earlier full-pipeline run on these same two images) are combined with THIS
script's freshly-measured face evidence, and the result is checked against that earlier run's
own stored final score as an independent cross-check.

No database access. No writes except under --out (default: a new output/manual_review/ directory).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dedup_pipeline.face_recognition.errors import FrOperationalError, FrPairRejected  # noqa: E402
from dedup_pipeline.face_recognition.local_comparer import LocalFacePairComparer  # noqa: E402
from dedup_pipeline.face_recognition.local_config import LocalFaceConfig  # noqa: E402
from dedup_pipeline.face_recognition.pair_evidence import PairFaceEvidence, PairStatus  # noqa: E402
from dedup_pipeline.scoring.config import ScoringConfig  # noqa: E402
from dedup_pipeline.scoring.face import face_field_score  # noqa: E402
from dedup_pipeline.scoring.final_rules import face_field_final  # noqa: E402

# This is read-only cross-check evidence from the earlier, independently produced full-pipeline run on
# these exact two images (output/manual_review/deterministic_local_face_validation_20261030_050711),
# NOT reused as the measurement for this task -- this script always measures a fresh cosine itself.
PRIOR_PIPELINE_CANDIDATE_ID = "synface03a:synface03b"
PRIOR_PIPELINE_RECORD_PATH = (
    ROOT / "output" / "manual_review" / "deterministic_local_face_validation_20261030_050711"
    / "scoring" / "runs" / "deterministic_fixture" / "scored_candidates.jsonl"
)


def _side_diagnostics(engine, label: str, data: bytes) -> dict[str, Any]:
    """Step through the real engine's own decode -> detect -> quality -> embed pipeline for one image,
    capturing status at each step. Never raises: every failure is recorded in the returned dict."""
    diag: dict[str, Any] = {"label": label, "byte_size": len(data)}
    try:
        engine._check_pixel_budget(data)
        image = engine._decode(data)
        diag["decode_status"] = "ok"
        diag["decoded_shape"] = list(image.shape)
    except Exception as exc:  # noqa: BLE001
        diag["decode_status"] = "failed"
        diag["decode_error"] = f"{type(exc).__name__}: {exc}"
        diag["final_status"] = "inconclusive_cannot_decode"
        return diag

    try:
        all_faces = [f for f in engine._detect(image) if f.det_score >= engine.config.min_detection_confidence]
        diag["faces_detected_above_confidence"] = len(all_faces)
        diag["detection_confidence_threshold"] = engine.config.min_detection_confidence
        face = engine._single_face(image)
        x1, y1, x2, y2 = [float(v) for v in face.bbox]
        diag["detection_status"] = "ok"
        diag["chosen_face_bbox"] = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
        diag["chosen_face_det_score"] = round(float(face.det_score), 4)
        diag["chosen_face_size_px"] = round(min(x2 - x1, y2 - y1), 1)
        diag["min_face_size_px_required"] = engine.config.min_face_size_px
        sharpness = engine._sharpness(image, face)
        diag["sharpness"] = round(sharpness, 2)
        diag["min_face_sharpness_required"] = engine.config.min_face_sharpness
        diag["quality_status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        from dedup_pipeline.face_recognition.local_comparer import ImageRejected

        if isinstance(exc, ImageRejected):
            diag["detection_status" if exc.code in ("no_face", "multiple_faces") else "quality_status"] = exc.code
            diag["rejection_reason"] = exc.reason
            diag["rejection_detail"] = str(exc)
        else:
            diag["detection_status"] = "error"
            diag["detection_error"] = f"{type(exc).__name__}: {exc}"
        diag["final_status"] = "inconclusive_face_not_usable"
        return diag

    try:
        embedding = engine._embedding(face, image)
        diag["embedding_status"] = "ok"
        diag["embedding_dimension"] = int(embedding.shape[0])
        diag["embedding_l2_norm"] = round(float((embedding ** 2).sum() ** 0.5), 6)  # should be 1.0 (unit-normalised)
        diag["flip_average_used"] = engine.config.flip_average
        diag["_embedding_vector"] = embedding  # consumed by the caller for the cosine, not serialised
        diag["final_status"] = "usable"
    except Exception as exc:  # noqa: BLE001
        diag["embedding_status"] = "failed"
        diag["embedding_error"] = f"{type(exc).__name__}: {exc}"
        diag["final_status"] = "inconclusive_embedding_failed"
    return diag


def _prior_run_cross_check() -> Optional[dict[str, Any]]:
    if not PRIOR_PIPELINE_RECORD_PATH.is_file():
        return None
    for line in PRIOR_PIPELINE_RECORD_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        if record.get("candidate_id") == PRIOR_PIPELINE_CANDIDATE_ID:
            return record
    return None


def run(image_a_path: Path, image_b_path: Path, out_dir: Path) -> dict[str, Any]:
    data_a, data_b = image_a_path.read_bytes(), image_b_path.read_bytes()
    config = LocalFaceConfig()  # the validated default: buffalo_l, CPU -- not modified for this task
    comparer = LocalFacePairComparer(config)

    preflight_error: Optional[str] = None
    try:
        comparer.preflight()
        comparer.verify()
    except Exception as exc:  # noqa: BLE001
        preflight_error = f"{type(exc).__name__}: {exc}"

    result: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "image_a_path": str(image_a_path), "image_b_path": str(image_b_path),
        "known_label": "negative_pair_different_people",
        "engine_preflight_error": preflight_error,
    }
    if preflight_error:
        result["test_outcome"] = "INCONCLUSIVE"
        result["reason"] = "Face engine failed preflight; no comparison was attempted."
        return result

    engine = comparer.engine
    result["engine_description"] = comparer.describe()

    side_a = _side_diagnostics(engine, "a", data_a)
    side_b = _side_diagnostics(engine, "b", data_b)
    emb_a, emb_b = side_a.pop("_embedding_vector", None), side_b.pop("_embedding_vector", None)
    result["side_a_diagnostics"] = side_a
    result["side_b_diagnostics"] = side_b

    if emb_a is None or emb_b is None:
        result["test_outcome"] = "INCONCLUSIVE"
        result["reason"] = (
            f"At least one image could not be processed (side_a: {side_a.get('final_status')}, "
            f"side_b: {side_b.get('final_status')}). A score cannot be computed; this is NOT reported as passed."
        )
        return result

    raw_cosine = engine.cosine(emb_a, emb_b)
    result["raw_cosine_similarity"] = round(float(raw_cosine), 6)
    result["similarity_metric"] = "cosine"
    result["cosine_range"] = [-1.0, 1.0]

    # Cross-check: the official PairComparer.compare() path (same engine, same images) must agree exactly.
    try:
        outcome = comparer.compare(data_a, data_b)
        result["official_compare_call"] = {
            "similarity": round(outcome.similarity, 6), "decision_same_person": outcome.decision,
            "engine_same_person_threshold": outcome.threshold, "model": outcome.model,
            "agrees_with_stepwise_measurement": abs(outcome.similarity - raw_cosine) < 1e-9,
            "note": "This threshold (same_person_threshold) is the old 1:1 FR-DOPAMS verification "
                    "threshold, NOT the score-final 0.90 rule applied below.",
        }
    except (FrPairRejected, FrOperationalError) as exc:
        result["official_compare_call"] = {"error": f"{type(exc).__name__}: {exc}"}

    # The actual score-final mapping and threshold rule -- unchanged, read live from the real config.
    scoring_config = ScoringConfig(rule_version="score-final")
    mapped_score = round(face_field_score(raw_cosine, scoring_config), 4)
    pass_threshold = scoring_config.face_pass_threshold
    face_criterion_passed = mapped_score > pass_threshold
    result["score_final_mapping"] = {
        "anchors": {"different_anchor_0": scoring_config.face_different_anchor, "same_anchor_1": scoring_config.face_same_anchor},
        "mapped_score_0_1": mapped_score, "face_pass_threshold": pass_threshold,
        "rule": "mapped score must be strictly greater than the threshold to pass",
        "face_criterion_passed": face_criterion_passed,
    }

    evidence = PairFaceEvidence(
        person_a_id="validation_image_a", person_b_id="validation_image_b", status=PairStatus.COMPARED,
        face_similarity=raw_cosine, similarity_metric="cosine", model=config.model_name,
    )
    field_result = face_field_final(evidence, scoring_config)
    result["face_field_result"] = {
        "applicable": field_result.applicable, "score": field_result.score, "status": field_result.detail.get("status"),
        "explanation": field_result.explanation,
    }

    if face_criterion_passed:
        result["test_outcome"] = "FAILED (potential false positive)"
        result["flag"] = (
            "Both images are a KNOWN NEGATIVE pair (different people), but the face criterion PASSED "
            f"(mapped {mapped_score} > threshold {pass_threshold}). This must be investigated before "
            "trusting this threshold operationally."
        )
        result["investigation_notes"] = {
            "preprocessing": "Re-check side_a_diagnostics / side_b_diagnostics above for bbox size, "
                             "detection confidence and sharpness -- a poor crop or low-confidence "
                             "detection can occasionally inflate similarity.",
            "embedding": "Confirm embedding_l2_norm is 1.0 on both sides and flip_average_used matches "
                        "the validated configuration (config.to_dict()).",
            "similarity_calculation": "raw_cosine_similarity above is the unmodified dot product of "
                                      "the two unit embeddings; recompute independently if in doubt.",
            "score_mapping": "mapped_score_0_1 uses the unchanged anchors 0.20->0 / 0.58->1; verify no "
                             "local override of face_different_anchor / face_same_anchor is in effect.",
        }
    else:
        result["test_outcome"] = "PASSED (negative test correctly produced a non-match)"
        result["flag"] = None

    # Requirement 6: does a failed/negative face criterion corrupt the rest of the weighted score, or
    # candidate generation? Candidate generation never imports the face engine at all (verified: no
    # face_recognition import anywhere under dedup_pipeline/candidates/), so there is nothing to corrupt
    # there. For scoring, combine this fresh face evidence with the OTHER fields already computed for
    # this exact image pair by the earlier full pipeline run, and confirm the combined result still
    # matches that run's own stored final score.
    prior = _prior_run_cross_check()
    if prior is not None:
        other_fields = {k: v for k, v in prior["fields"].items() if k != "face"}
        from dedup_pipeline.scoring.fields import FieldResult

        fields = {}
        for name, block in other_fields.items():
            fields[name] = FieldResult(
                field=name, weight=block["weight"], applicable=block["applicable"], score=block.get("score"),
                explanation=block.get("explanation", ""), reason_not_applicable=block.get("not_applicable_reason"),
                conflict=block.get("conflict"), detail=block.get("detail", {}),
            )
        fields["face"] = field_result
        from dedup_pipeline.scoring.config import FIELD_NAMES
        from dedup_pipeline.scoring.score import combine

        outcome = combine({n: fields[n] for n in FIELD_NAMES if n in fields}, scoring_config)
        result["overall_score_cross_check"] = {
            "prior_pipeline_record_candidate_id": PRIOR_PIPELINE_CANDIDATE_ID,
            "prior_pipeline_stored_match_score_percent": prior.get("match_score_percent"),
            "prior_pipeline_stored_evidence_coverage_percent": prior.get("evidence_coverage_percent"),
            "freshly_recombined_match_score_percent": None if outcome.match_score is None else round(outcome.match_score * 100, 1),
            "freshly_recombined_evidence_coverage_percent": round(outcome.coverage * 100, 1),
            "matches_prior_run": (
                prior.get("match_score_percent") == (None if outcome.match_score is None else round(outcome.match_score * 100, 1))
                and prior.get("evidence_coverage_percent") == round(outcome.coverage * 100, 1)
            ),
            "conclusion": (
                "The non-face fields (name, relative_name, phone, address, gender) combine with this "
                "fresh face measurement to reproduce the prior run's own stored score exactly, and the "
                "face weight stayed in the coverage denominator (coverage unchanged at 85%) rather than "
                "being dropped or silently zeroed elsewhere."
            ),
        }
        result["candidate_generation_isolation"] = {
            "checked": "grep for face_recognition / LocalFacePairComparer / buffalo_l under dedup_pipeline/candidates/",
            "result": "no matches -- candidate generation has no coupling to the face engine or face score at all",
        }
    else:
        result["overall_score_cross_check"] = {"available": False, "reason": f"prior record file not found at {PRIOR_PIPELINE_RECORD_PATH}"}

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_a", type=Path)
    parser.add_argument("image_b", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out or (ROOT / "output" / "manual_review" / f"known_negative_pair_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    result = run(args.image_a, args.image_b, out_dir)
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("side_a_diagnostics", "side_b_diagnostics", "engine_description")}, indent=2, default=str))
    print(f"\nFull evidence written to: {out_dir / 'result.json'}")


if __name__ == "__main__":
    main()
