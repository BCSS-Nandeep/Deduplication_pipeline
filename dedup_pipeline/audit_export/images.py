"""Select and copy only the portrait images actually used in a face comparison.

Never copies an ``IDENTITY_DOCUMENT`` or ``UNKNOWN`` image, and never copies a media item that was
not actually used in the comparison it is filed under (image-to-accused and image-to-comparison
provenance is kept in the output filename and in the manifest written alongside the copies).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

ELIGIBLE_MEDIA_CLASS = "CANDIDATE_PORTRAIT"


@dataclass(frozen=True)
class ManifestEntry:
    person_id: str
    media_id: str
    path_ref: str
    resolved_suffix: str
    media_class: Optional[str]
    usable_for_face_recognition: bool


def load_manifest_index(image_manifest_path: Path) -> dict[str, ManifestEntry]:
    """``media_id`` -> manifest entry, read from ``image_manifest.jsonl``."""
    index: dict[str, ManifestEntry] = {}
    if not image_manifest_path.is_file():
        return index
    for line in image_manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        media_id = rec.get("media_id")
        if not media_id or "person_id" not in rec:
            continue
        index[media_id] = ManifestEntry(
            person_id=rec["person_id"], media_id=media_id, path_ref=rec.get("path_ref", ""),
            resolved_suffix=rec.get("resolved_suffix") or "", media_class=rec.get("media_class"),
            usable_for_face_recognition=bool(rec.get("usable_for_face_recognition")),
        )
    return index


@dataclass(frozen=True)
class CopiedImage:
    accused_person_id: str
    candidate_id: str
    counterpart_person_id: str
    media_id: str
    source_path: str
    destination_filename: str
    media_class: str
    reason: str
    face_outcome: str  # face_pass | face_fail | face_unavailable | face_technical_error -- NOT an identity decision


def face_outcome_label(record: dict[str, Any]) -> str:
    """A short, unambiguous tag for the filename: being copied here means "used in a comparison",
    never "confirmed as the same face". A candidate pair can be formed by name/phone/relative-name
    matching alone, with the face comparison itself failing -- the filename must say so, not just the
    folder name, so a reviewer cannot mistake presence in this folder for a face match."""
    face = record.get("face") or {}
    outcome = face.get("threshold_outcome")
    if outcome == "passed":
        return "face_pass"
    if outcome == "failed":
        return "face_fail"
    status = face.get("status")
    if status in ("technical_error",) or (face.get("exclusion_reason") or "").startswith("error"):
        return "face_technical_error"
    return "face_unavailable"


def _resolve_source_file(entry: ManifestEntry, local_images_root: Path) -> Optional[Path]:
    candidates = []
    if entry.path_ref:
        candidates.append(local_images_root / entry.path_ref)
        if entry.resolved_suffix and not entry.path_ref.endswith(entry.resolved_suffix):
            candidates.append(local_images_root / (entry.path_ref + entry.resolved_suffix))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def eligible_media_for_candidate(
    record: dict[str, Any], manifest_index: dict[str, ManifestEntry],
) -> list[tuple[str, str]]:
    """``(person_id, media_id)`` pairs actually used in this candidate's face comparison.

    Only media classified ``CANDIDATE_PORTRAIT`` and marked usable are returned. A media id that is
    not in the manifest, or whose class is not a portrait, is skipped and never copied -- this is the
    control that keeps identity documents and unknown images out of ``matched_images/``.
    """
    face = record.get("face") or {}
    out: list[tuple[str, str]] = []
    for media_id in (face.get("media_id_a"), face.get("media_id_b")):
        if not media_id:
            continue
        entry = manifest_index.get(media_id)
        if entry is None:
            continue
        if entry.media_class != ELIGIBLE_MEDIA_CLASS or not entry.usable_for_face_recognition:
            continue
        out.append((entry.person_id, media_id))
    return out


README_TEXT = (
    "These images were used in an ATTEMPTED face comparison for a candidate pair.\n"
    "Being in this folder does NOT mean the faces matched.\n"
    "\n"
    "The candidate pair itself may have been formed by name, phone, or relative-name matching alone --\n"
    "the face comparison is only one of several scoring criteria and can genuinely fail even though the\n"
    "pair is a candidate for other reasons.\n"
    "\n"
    "Each filename ends with the actual outcome of that comparison:\n"
    "  face_pass              - mapped score strictly greater than 0.90 (the approved threshold)\n"
    "  face_fail              - a real comparison ran and did NOT pass the threshold (genuine non-match)\n"
    "  face_unavailable       - no comparison could be made (missing/unusable image on at least one side)\n"
    "  face_technical_error   - the comparison could not be completed due to a technical failure\n"
    "\n"
    "See component_comparison.xlsx > 'Face Detail' in this same accused folder for the measured\n"
    "cosine similarity, mapped score, and threshold outcome for each candidate.\n"
)


def write_compared_images_readme(destination_dir: Path) -> None:
    destination_dir.mkdir(parents=True, exist_ok=True)
    (destination_dir / "README.txt").write_text(README_TEXT, encoding="utf-8")


def copy_matched_images(
    record: dict[str, Any], accused_person_id: str, manifest_index: dict[str, ManifestEntry],
    local_images_root: Path, destination_dir: Path,
) -> list[CopiedImage]:
    """Copy the eligible portrait(s) actually used in this candidate's comparison into ``destination_dir``.

    Copies images for BOTH sides of the comparison (this accused's own image and the matched
    counterpart's image) so a reviewer can see what was actually compared, each filename carrying
    accused id, candidate id, media id, and the comparison's actual pass/fail outcome for provenance.
    Presence here is never itself a face-match claim -- see ``README_TEXT``.
    """
    other_id = record["person_b_id"] if record["person_a_id"] == accused_person_id else record["person_a_id"]
    eligible = eligible_media_for_candidate(record, manifest_index)
    copied: list[CopiedImage] = []
    if not eligible:
        return copied
    destination_dir.mkdir(parents=True, exist_ok=True)
    write_compared_images_readme(destination_dir)
    outcome = face_outcome_label(record)
    for person_id, media_id in eligible:
        entry = manifest_index[media_id]
        source = _resolve_source_file(entry, local_images_root)
        if source is None:
            continue
        role = "self" if person_id == accused_person_id else "counterpart"
        suffix = source.suffix or ".jpg"
        dest_name = f"{accused_person_id}__{record['candidate_id'].replace(':', '_')}__{role}_{media_id}__{outcome}{suffix}"
        shutil.copyfile(source, destination_dir / dest_name)
        copied.append(CopiedImage(
            accused_person_id=accused_person_id, candidate_id=record["candidate_id"],
            counterpart_person_id=other_id, media_id=media_id, source_path=str(source),
            destination_filename=dest_name, media_class=entry.media_class or "",
            reason=f"used_in_face_comparison_{role}", face_outcome=outcome,
        ))
    return copied
