"""Cross-record face matching: compare every eligible portrait of Record A against every eligible
portrait of Record B, never a record's own photographs against each other.

The deterministic single-path fallback in ``pair_evidence.compare_pair`` tries at most one
image combination per pair (advancing only when the face engine technically rejects an image);
it was never designed to find the *best* cross-record match among several photographs. This
module is the opt-in replacement for two-accused-record deduplication: it enumerates every
eligible (A_i, B_j) combination, so a genuine match is not missed just because the first image
tried on one side was a bad angle.

Rules:

* Only images already marked usable by Phase 2 (which requires ``media_class == CANDIDATE_PORTRAIT``,
  see ``scoring/inputs.py``) are ever read; identity documents, unknown images and unusable images
  never reach this module.
* A record's own images are never compared against each other: the two axes of the product are
  always "one of A's images" x "one of B's images".
* A file attached to both records (not independent evidence) is excluded from both sides, same as
  the legacy shared-image handling.
* Repeated image references (same ``path_ref`` within one side) are de-duplicated before the product
  is built, and an image already known - from an earlier attempt in this same call - to be rejected
  by the engine is never retried against a different counterpart image; the engine is not asked to
  look at the same unusable file twice.
* The raw cosine similarity is kept exactly as the engine returned it. The pass/fail criterion
  compares that raw cosine to ``policy.raw_cosine_pass_threshold`` directly; it is never routed
  through the score-final mapped-score transform (``face_field_score``), and the mapped score is a
  different number used for a different, legacy threshold - the two must not be confused.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional

from .errors import FrOperationalError, FrPairRejected
from .image_source import ImageIndex, ImageLoadError, ManifestImageLoader, PersonImage
from .pair_evidence import PairComparer, PairFaceEvidence, PairStatus


class CrossRecordOutcome(str, Enum):
    NO_ELIGIBLE_IMAGES = "no_eligible_images"  # no usable portrait on at least one side: unavailable, null score
    ALL_IMAGES_SHARED = "all_images_shared"  # every candidate image is also attached to the other record
    TECHNICAL_ERROR = "technical_error"  # every attempt failed operationally; not a mismatch
    NO_VALID_COMPARISON = "no_valid_comparison"  # every attempt was a quality rejection (no_face/etc.); not a mismatch
    COMPARED = "compared"  # at least one cross-record combination produced a real similarity


@dataclass(frozen=True)
class CrossRecordPolicy:
    max_images_per_person: int = 3  # bounds the O(n*m) product; same default as the legacy fallback limit
    raw_cosine_pass_threshold: float = 0.90  # STRICT >; applied to the raw cosine, never the mapped score


@dataclass(frozen=True)
class CrossRecordAttempt:
    media_id_a: str
    media_id_b: str
    outcome: str  # "compared" | "rejected" | "error"
    raw_cosine: Optional[float] = None
    rejections: Optional[dict[str, str]] = None  # {"a": "no_face", ...} for the side(s) the engine refused
    error_kind: Optional[str] = None
    reused_known_rejection: bool = False  # True when this attempt was skipped because the image was already known-bad this call


@dataclass(frozen=True)
class CrossRecordFaceEvidence:
    person_a_id: str
    person_b_id: str
    status: CrossRecordOutcome
    eligible_media_a: tuple[str, ...] = ()  # every image id considered for person A, after dedup/shared-image filtering/the cap
    eligible_media_b: tuple[str, ...] = ()
    comparisons_attempted: int = 0  # every combination considered, including ones answered without a fresh engine call
    comparisons_completed: int = 0  # combinations that produced a real similarity
    best_similarity: Optional[float] = None  # raw cosine, highest among completed comparisons
    best_media_id_a: Optional[str] = None
    best_media_id_b: Optional[str] = None
    similarity_metric: Optional[str] = None
    model: Optional[str] = None
    raw_cosine_pass_threshold: float = 0.90
    face_criterion_passed: Optional[bool] = None  # None when unavailable/technical error; never guessed
    reason: Optional[str] = None
    error_kind: Optional[str] = None
    first_rejection_kind: Optional[str] = None  # set only for NO_VALID_COMPARISON: no_face | multiple_faces | low_quality | invalid_image
    person_status_a: Optional[str] = None
    person_status_b: Optional[str] = None
    attempts: tuple[CrossRecordAttempt, ...] = ()

    @property
    def applicable(self) -> bool:
        """``False`` means: exclude the face weight from the scoring denominator, same as the legacy contract."""
        return self.status is CrossRecordOutcome.COMPARED

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        data["attempts"] = [{**a, "outcome": a["outcome"]} for a in (asdict(x) for x in self.attempts)]
        return data

    def as_pair_face_evidence(self) -> PairFaceEvidence:
        """Adapt to the legacy ``PairFaceEvidence`` shape, so this evidence can flow through the existing
        face-stage cache, report writers and audit export unchanged. ``face_similarity`` carries the raw
        cosine of the best cross-record combination found (never a value from comparing a record's own
        images); score-final's own ``face_field_final`` decides, from ``config.face_cross_record_matching``,
        whether to gate on that raw cosine directly or on its legacy mapped-score transform."""
        common = dict(
            person_a_id=self.person_a_id, person_b_id=self.person_b_id,
            person_status_a=self.person_status_a, person_status_b=self.person_status_b,
            attempts=tuple(a.__dict__ for a in self.attempts),
        )
        if self.status is CrossRecordOutcome.NO_ELIGIBLE_IMAGES:
            return PairFaceEvidence(status=PairStatus.SKIPPED_NO_IMAGE, reason=self.reason, **common)
        if self.status is CrossRecordOutcome.ALL_IMAGES_SHARED:
            return PairFaceEvidence(status=PairStatus.SKIPPED_SHARED_IMAGE, reason=self.reason, **common)
        if self.status is CrossRecordOutcome.TECHNICAL_ERROR:
            return PairFaceEvidence(status=PairStatus.ERROR, reason=self.reason, error_kind=self.error_kind, **common)
        if self.status is CrossRecordOutcome.NO_VALID_COMPARISON:
            rejection_status = {
                "no_face": PairStatus.NO_FACE, "multiple_faces": PairStatus.MULTIPLE_FACES,
                "low_quality": PairStatus.LOW_QUALITY, "invalid_image": PairStatus.INVALID_IMAGE,
            }.get(self.first_rejection_kind, PairStatus.NO_FACE)
            return PairFaceEvidence(status=rejection_status, reason=self.reason, **common)
        return PairFaceEvidence(
            status=PairStatus.MATCHED if self.face_criterion_passed else PairStatus.NOT_MATCHED,
            face_similarity=self.best_similarity, similarity_metric=self.similarity_metric,
            decision_threshold=self.raw_cosine_pass_threshold, model=self.model,
            media_id_a=self.best_media_id_a, media_id_b=self.best_media_id_b,
            **common,
        )


def _dedup_eligible(images: tuple[dict[str, Any], ...], shared_paths: set[str], limit: int) -> list[dict[str, Any]]:
    """Phase-2-ranked usable images, minus files shared with the other record, minus repeated references, capped."""
    seen: set[tuple[Optional[str], Optional[str]]] = set()
    out: list[dict[str, Any]] = []
    for record in images:
        path_ref = record.get("path_ref")
        if path_ref in shared_paths:
            continue
        key = (path_ref, record.get("resolved_suffix"))
        if key in seen:
            continue
        seen.add(key)
        out.append(record)
        if len(out) >= max(1, limit):
            break
    return out


def compare_pair_cross_record(
    person_a_id: str,
    person_b_id: str,
    index: ImageIndex,
    loader: ManifestImageLoader,
    comparer: Optional[PairComparer],
    policy: CrossRecordPolicy = CrossRecordPolicy(),
) -> CrossRecordFaceEvidence:
    """Every eligible (A image, B image) combination; the pair passes if any completed comparison's raw
    cosine is strictly greater than ``policy.raw_cosine_pass_threshold``. Never compares A's own images
    against each other, and two images from the same file are attempted at most once in total."""
    a_person, b_person = index.get(person_a_id), index.get(person_b_id)
    identity: dict[str, Any] = {
        "person_a_id": person_a_id, "person_b_id": person_b_id,
        "person_status_a": a_person.person_status, "person_status_b": b_person.person_status,
        "raw_cosine_pass_threshold": policy.raw_cosine_pass_threshold,
    }

    def evidence(status: CrossRecordOutcome, **fields: Any) -> CrossRecordFaceEvidence:
        return CrossRecordFaceEvidence(status=status, **identity, **fields)

    if not a_person.has_usable_image or not b_person.has_usable_image:
        missing = [s for s, p in (("a", a_person), ("b", b_person)) if not p.has_usable_image]
        return evidence(
            CrossRecordOutcome.NO_ELIGIBLE_IMAGES,
            reason="no usable image for " + " and ".join(f"person {s}" for s in missing),
        )
    if comparer is None:
        return evidence(CrossRecordOutcome.NO_ELIGIBLE_IMAGES, reason="no pairwise face comparison capability configured")

    shared_paths = {r["path_ref"] for r in a_person.usable_images if r.get("path_ref")} & \
                   {r["path_ref"] for r in b_person.usable_images if r.get("path_ref")}
    images_a = _dedup_eligible(a_person.usable_images, shared_paths, policy.max_images_per_person)
    images_b = _dedup_eligible(b_person.usable_images, shared_paths, policy.max_images_per_person)
    if not images_a or not images_b:
        return evidence(
            CrossRecordOutcome.ALL_IMAGES_SHARED,
            reason="every usable image of at least one person is also attached to the other person",
            eligible_media_a=tuple(r["media_id"] for r in images_a), eligible_media_b=tuple(r["media_id"] for r in images_b),
        )

    known_bad: dict[str, dict[str, str]] = {"a": {}, "b": {}}  # discovered within THIS call only; never persisted
    attempts: list[CrossRecordAttempt] = []
    completed: list[tuple[float, str, str, str, Optional[str]]] = []  # (cosine, media_a, media_b, metric, model)
    first_rejection: Optional[str] = None
    first_error: Optional[str] = None

    for rec_a in images_a:
        media_a = rec_a["media_id"]
        for rec_b in images_b:
            media_b = rec_b["media_id"]
            if media_a in known_bad["a"]:
                kind = known_bad["a"][media_a]
                attempts.append(CrossRecordAttempt(media_a, media_b, "rejected", rejections={"a": kind}, reused_known_rejection=True))
                first_rejection = first_rejection or kind
                continue
            if media_b in known_bad["b"]:
                kind = known_bad["b"][media_b]
                attempts.append(CrossRecordAttempt(media_a, media_b, "rejected", rejections={"b": kind}, reused_known_rejection=True))
                first_rejection = first_rejection or kind
                continue

            loaded: dict[str, bytes] = {}
            load_failed = False
            for side, rec in (("a", rec_a), ("b", rec_b)):
                try:
                    loaded[side] = loader.load(rec)
                except ImageLoadError as exc:
                    kind = f"image_load:{exc.status}"
                    attempts.append(CrossRecordAttempt(media_a, media_b, "error", error_kind=kind))
                    first_error = first_error or kind
                    load_failed = True
                    break
            if load_failed:
                continue

            try:
                outcome = comparer.compare(loaded["a"], loaded["b"])
            except FrPairRejected as rejected:
                failed = {r.side: r.kind for r in rejected.rejections if r.side in ("a", "b")}
                for side, kind in failed.items():
                    known_bad[side][media_a if side == "a" else media_b] = kind
                attempts.append(CrossRecordAttempt(media_a, media_b, "rejected", rejections=failed))
                first_rejection = first_rejection or next(iter(failed.values()), None)
                continue
            except FrOperationalError as exc:
                attempts.append(CrossRecordAttempt(media_a, media_b, "error", error_kind=exc.kind))
                first_error = first_error or exc.kind
                continue

            attempts.append(CrossRecordAttempt(media_a, media_b, "compared", raw_cosine=outcome.similarity))
            completed.append((outcome.similarity, media_a, media_b, outcome.metric, outcome.model))

    eligible_fields = {"eligible_media_a": tuple(r["media_id"] for r in images_a), "eligible_media_b": tuple(r["media_id"] for r in images_b)}
    common = {**eligible_fields, "comparisons_attempted": len(attempts), "attempts": tuple(attempts)}

    if completed:
        best_cosine, best_a, best_b, metric, model = max(completed, key=lambda t: t[0])
        return evidence(
            CrossRecordOutcome.COMPARED, **common, comparisons_completed=len(completed),
            best_similarity=best_cosine, best_media_id_a=best_a, best_media_id_b=best_b,
            similarity_metric=metric, model=model,
            face_criterion_passed=best_cosine > policy.raw_cosine_pass_threshold,
        )
    if first_error is not None:
        return evidence(
            CrossRecordOutcome.TECHNICAL_ERROR, **common, comparisons_completed=0, error_kind=first_error,
            reason="every cross-record comparison attempt failed for an operational reason; this is not a mismatch",
        )
    return evidence(
        CrossRecordOutcome.NO_VALID_COMPARISON, **common, comparisons_completed=0, first_rejection_kind=first_rejection,
        reason=f"every cross-record comparison was refused by the face engine (first reason: {first_rejection}); this is not a mismatch",
    )
