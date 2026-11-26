"""Build a local-only face-validation dataset for score-final integration checks.

Overlap diagnosis (fixed facts):
  * Local ``dopams_dedup_test`` parity rows use V1-style numeric person_id values
    (e.g. 201100102014467001).
  * The 500-person image-resolution sample walked persons_unified ordered by
    person_id and therefore drew V2 ObjectId-style ids (e.g. 629f7248...), so
    overlap with the local parity set is zero by construction.

This tool does NOT rewrite production identifiers. It:
  1. Reads CANDIDATE_PORTRAIT rows from a prior local image-resolution output
     (path refs only).
  2. Fetches those image bytes from the media file server (read-only HTTP).
  3. Re-runs Phase 1 classification and keeps only CANDIDATE_PORTRAIT.
  4. Links a small set of local parity person_ids to those portraits.
  5. Writes a local image-resolution package + a tiny candidate file for scoring.
  6. Optionally builds clearly labelled synthetic portrait fixtures (InsightFace
     demo face placed into a tall portrait canvas) when real fetches are short.

All writes are under output/manual_review/... and optional local DB person rows
already present in dopams_dedup_test. Production DB is never written.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dedup_pipeline.candidates.config import final_candidate_config  # noqa: E402
from dedup_pipeline.image_resolution.file_server import DEFAULT_FILE_SERVER_BASE_URL, HttpFetcher, build_candidates  # noqa: E402
from dedup_pipeline.image_resolution.manifest import MANIFEST_FILE, PERSON_SUMMARY_FILE, write_json_atomic, write_jsonl_atomic  # noqa: E402
from dedup_pipeline.image_resolution.media_classifier import MediaClass, classify_media_image  # noqa: E402

OUT = ROOT / "output" / "manual_review" / "e2e_phase1_validation" / "face_validation"
PRIOR_MANIFEST = (
    ROOT / "output" / "manual_review" / "e2e_phase1_validation" / "image_resolution" / "image_manifest.jsonl"
)
INSIGHT_IMAGES = ROOT / ".face-venv" / "Lib" / "site-packages" / "insightface" / "data" / "images"


def _load_env() -> None:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, _, value = text.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _local_person_ids() -> list[str]:
    import psycopg2

    conn = psycopg2.connect(
        host=os.environ.get("DEDUP_LOCAL_PG_HOST", "127.0.0.1"),
        port=int(os.environ.get("DEDUP_LOCAL_PG_PORT", "5432")),
        dbname=os.environ["DEDUP_LOCAL_PG_DATABASE"],
        user=os.environ["DEDUP_LOCAL_PG_USER"],
        password=os.environ["DEDUP_LOCAL_PG_PASSWORD"],
        application_name="dedup_local_face_validation_ids",
    )
    cur = conn.cursor()
    cur.execute(
        "SELECT person_id FROM public.persons_unified "
        "WHERE person_id ~ '^[0-9a-z]+$' ORDER BY person_id"
    )
    ids = [r[0] for r in cur.fetchall()]
    cur.close()
    conn.close()
    return ids


def _portrait_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if (
            record.get("media_class") == "CANDIDATE_PORTRAIT"
            and record.get("usable_for_face_recognition")
            and record.get("path_ref")
        ):
            rows.append(record)
    return rows


def _fetch_portrait(record: dict[str, Any], fetcher: HttpFetcher, base_url: str) -> bytes | None:
    suffix = record.get("resolved_suffix") or ".jpg"
    candidates = build_candidates(record["path_ref"], base_url, (".jpg", ".jpeg", ".png", ".webp"))
    url = next((c.url for c in candidates if c.suffix == suffix), None)
    if url is None and candidates:
        url = candidates[0].url
    if url is None:
        return None
    result = fetcher.fetch(url, 10_485_760)
    if result.status not in (200, 206) or not result.body:
        return None
    return result.body


def _make_synthetic_portrait(face_path: Path, size: tuple[int, int] = (360, 480)) -> bytes:
    """Tall canvas with a centred face crop — labelled synthetic, not production media."""
    width, height = size
    canvas = Image.new("RGB", size, (35, 50, 65))
    face = Image.open(face_path).convert("RGB")
    face_w = int(width * 0.55)
    face_h = int(height * 0.45)
    face = face.resize((face_w, face_h))
    x0 = (width - face_w) // 2
    y0 = int(height * 0.18)
    canvas.paste(face, (x0, y0))
    # shoulders band
    pixels = canvas.load()
    for y in range(int(height * 0.62), int(height * 0.95)):
        for x in range(int(width * 0.28), int(width * 0.72)):
            pixels[x, y] = (50, 65, 100)
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _write_image_package(
    out_dir: Path,
    assignments: list[dict[str, Any]],
    files_dir: Path,
) -> None:
    """Write Phase-2-shaped outputs so scoring validate_images accepts them."""
    image_dir = out_dir / "image_resolution"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for item in assignments:
        media_id = item["media_id"]
        person_id = item["person_id"]
        # Extensionless path_ref + resolved_suffix matches ManifestImageLoader/build_candidates.
        rel = f"validation/{media_id}"
        dest = files_dir / f"{media_id}.jpg"
        dest.write_bytes(item["bytes"])
        classification = classify_media_image(item["bytes"])
        if classification.label is not MediaClass.CANDIDATE_PORTRAIT:
            raise SystemExit(
                f"{media_id} classified as {classification.label.value}, not CANDIDATE_PORTRAIT"
            )
        manifest.append({
            "person_id": person_id,
            "source_system": item["source_system"],
            "media_id": media_id,
            "attachment_category": "person/MEDIA",
            "availability_status": "VERIFIED_ACCESSIBLE",
            "path_ref": rel,
            "path_source": "resolved_relative_path",
            "resolved_suffix": ".jpg",
            "detected_type": "jpeg",
            "width": item.get("width"),
            "height": item.get("height"),
            "byte_size": len(item["bytes"]),
            "resolution_status": "usable",
            "usable_for_face_recognition": True,
            "skip_reason": None,
            "face_check_status": "not_checked",
            "media_class": "CANDIDATE_PORTRAIT",
            "media_class_confidence": classification.confidence,
            "media_class_reason": classification.reason,
            "person_rank": 1,
            "selected_for_person": True,
            "shared_path_flag": False,
            "shared_path_person_count": 1,
        })
        # Document / unknown siblings must never become usable.
        if item.get("exclude_doc"):
            manifest.append({
                "person_id": person_id,
                "source_system": item["source_system"],
                "media_id": f"{media_id}_doc_excluded",
                "attachment_category": "person/IDENTITY_DETAILS",
                "availability_status": "VERIFIED_ACCESSIBLE",
                "path_ref": rel,
                "path_source": "resolved_relative_path",
                "resolved_suffix": ".jpg",
                "detected_type": "jpeg",
                "width": item.get("width"),
                "height": item.get("height"),
                "byte_size": len(item["bytes"]),
                "resolution_status": "identity_document_excluded",
                "usable_for_face_recognition": False,
                "skip_reason": "excluded from face matching: IDENTITY_DOCUMENT fixture marker",
                "face_check_status": "not_checked",
                "media_class": "IDENTITY_DOCUMENT",
                "media_class_confidence": 0.95,
                "media_class_reason": "validation fixture: document sibling must not be selected",
                "person_rank": 2,
                "selected_for_person": False,
                "shared_path_flag": False,
                "shared_path_person_count": 1,
            })
        summaries.append({
            "person_id": person_id,
            "source_system": item["source_system"],
            "person_status": "usable_image_available",
            "media_record_count": 2 if item.get("exclude_doc") else 1,
            "usable_image_count": 1,
            "selected_media_id": media_id,
            "unusable_reasons": {"identity_document_excluded": 1} if item.get("exclude_doc") else {},
        })

    # Person with no image (skipped_no_image control).
    no_image_id = assignments[0]["no_image_person_id"]
    summaries.append({
        "person_id": no_image_id,
        "source_system": "V1",
        "person_status": "no_usable_image",
        "media_record_count": 0,
        "usable_image_count": 0,
        "selected_media_id": None,
        "unusable_reasons": {},
    })

    write_jsonl_atomic(image_dir / MANIFEST_FILE, manifest)
    write_jsonl_atomic(image_dir / PERSON_SUMMARY_FILE, summaries)
    write_json_atomic(image_dir / "run_summary.json", {
        "generated_at": "2026-10-29T00:00:00+00:00",
        "database": {"database": "dopams_dedup_test", "transaction_read_only": "on", "server_version": "local-validation"},
        "parameters": {
            "media_classification": True,
            "limit_persons": len(summaries),
            "source_system": None,
            "only_with_media": False,
            "fresh": True,
            "validation_dataset": True,
        },
        "persons": len(summaries),
        "media_records": len(manifest),
        "usable_images": sum(1 for m in manifest if m["usable_for_face_recognition"]),
        "media_classification": "applied",
        "media_class": {
            "CANDIDATE_PORTRAIT": sum(1 for m in manifest if m["media_class"] == "CANDIDATE_PORTRAIT"),
            "IDENTITY_DOCUMENT": sum(1 for m in manifest if m["media_class"] == "IDENTITY_DOCUMENT"),
        },
        "notes": [
            "Local face-validation package. Portrait bytes are either file-server copies of prior "
            "CANDIDATE_PORTRAIT media or labelled synthetic fixtures. Not an authorised labelled "
            "identity-match evaluation set."
        ],
    })


def _write_candidates(out_dir: Path, pairs: list[tuple[str, str, str]], people: dict[str, dict[str, str]]) -> None:
    cand_dir = out_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    run_id = "local-face-validation-candidates"
    lines = []
    for a, b, rules in pairs:
        left, right = (a, b) if a < b else (b, a)
        cid = f"{left}:{right}"
        rule_names = rules.split("+")
        lines.append({
            "candidate_id": cid,
            "person_a_id": left,
            "person_b_id": right,
            "source_a": people[left]["source_system"],
            "source_b": people[right]["source_system"],
            "source_pair": f"{people[left]['source_system']}-{people[right]['source_system']}",
            "source_record_a": people[left]["source_record_id"],
            "source_record_b": people[right]["source_record_id"],
            "rule_names": rule_names,
            "rules": [{"rule": r, "block_size": 2, "hint": {"tokens": 2}} for r in rule_names],
            "images": {},
        })
    lines.sort(key=lambda row: row["candidate_id"])
    (cand_dir / "candidates.jsonl").write_text(
        "\n".join(json.dumps(x, separators=(",", ":")) for x in lines) + "\n", encoding="utf-8"
    )
    (cand_dir / "deferred_blocks.jsonl").write_text("", encoding="utf-8")
    import psycopg2

    conn = psycopg2.connect(
        host=os.environ.get("DEDUP_LOCAL_PG_HOST", "127.0.0.1"),
        dbname=os.environ["DEDUP_LOCAL_PG_DATABASE"],
        user=os.environ["DEDUP_LOCAL_PG_USER"],
        password=os.environ["DEDUP_LOCAL_PG_PASSWORD"],
    )
    cur = conn.cursor()
    cur.execute(
        "SELECT (SELECT count(*) FROM public.persons_unified), "
        "(SELECT max(computed_at) FROM public.persons_unified), "
        "(SELECT count(*) FROM public.person_enrichment), "
        "(SELECT max(computed_at) FROM public.person_enrichment)"
    )
    persons_n, persons_at, enrich_n, enrich_at = cur.fetchone()
    cur.close()
    conn.close()
    stamp = {
        "persons": persons_n,
        "persons_max_computed_at": persons_at.isoformat() if hasattr(persons_at, "isoformat") else persons_at,
        "person_enrichment": enrich_n,
        "person_enrichment_max_computed_at": enrich_at.isoformat() if hasattr(enrich_at, "isoformat") else enrich_at,
    }
    summary = {
        "status": "completed",
        "complete": True,
        "run_id": run_id,
        "generator_version": "candidates-v2",
        "database": {"database": "dopams_dedup_test", "transaction_read_only": "on", "server_version": "local-validation"},
        "dataset_stamp": stamp,
        "source_policy": "all",
        "config": final_candidate_config().to_dict(),
        "union": {"candidate_pairs": len(lines), "by_source_pair": {}},
        "strategies": {},
        "deferred": {"blocks": 0, "impact": {}},
        "elapsed_seconds": 0.0,
        "image_resolution": {"linked": True},
    }
    (cand_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (cand_dir / "run_state.json").write_text(
        json.dumps({"status": "completed", "run_id": run_id}, indent=2), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("FILE_SERVER_BASE_URL") or DEFAULT_FILE_SERVER_BASE_URL)
    parser.add_argument("--max-portraits", type=int, default=6)
    args = parser.parse_args()
    _load_env()

    local_ids = _local_person_ids()
    if len(local_ids) < 6:
        raise SystemExit(f"need >=6 local persons, found {len(local_ids)}")

    prior = _portrait_rows(PRIOR_MANIFEST) if PRIOR_MANIFEST.is_file() else []
    print(f"prior_CANDIDATE_PORTRAIT_rows={len(prior)}")
    print(
        "overlap_diagnosis: local parity ids are numeric V1-style; "
        "500-person image sample used early ObjectId-style V2 ids; overlap=0 by construction"
    )

    out = OUT
    if out.exists():
        shutil.rmtree(out)
    files_dir = out / "files" / "validation"
    files_dir.mkdir(parents=True, exist_ok=True)

    fetched: list[tuple[dict[str, Any], bytes]] = []
    fetcher = HttpFetcher(timeout=20.0, retries=1)
    for record in prior[: args.max_portraits * 2]:
        if len(fetched) >= args.max_portraits:
            break
        body = _fetch_portrait(record, fetcher, args.base_url)
        if not body:
            print("fetch_failed", record.get("media_id"))
            continue
        classification = classify_media_image(body)
        if classification.label is not MediaClass.CANDIDATE_PORTRAIT:
            print("reclass_rejected", record.get("media_id"), classification.label.value)
            continue
        fetched.append((record, body))
        print("fetched_portrait", record["media_id"], "bytes", len(body), "conf", round(classification.confidence, 3))

    # Synthetic labelled fixtures (InsightFace demo faces composited into portrait frames).
    synthetic_sources = [
        INSIGHT_IMAGES / "Tom_Hanks_54745.png",
        INSIGHT_IMAGES / "t1.jpg",
    ]
    synthetics: list[bytes] = []
    for src in synthetic_sources:
        if not src.is_file():
            continue
        # For t1 (often multi-face), crop a central square first.
        img = Image.open(src).convert("RGB")
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        crop = img.crop((left, top, left + side, top + side))
        crop_path = out / f"_tmp_{src.stem}.png"
        out.mkdir(parents=True, exist_ok=True)
        crop.save(crop_path)
        data = _make_synthetic_portrait(crop_path)
        crop_path.unlink(missing_ok=True)
        classification = classify_media_image(data)
        print("synthetic", src.name, "class", classification.label.value, round(classification.confidence, 3))
        if classification.label is MediaClass.CANDIDATE_PORTRAIT:
            synthetics.append(data)

    # Assign local persons:
    # A,B -> same portrait bytes (expect high mapped face score / pass)
    # C,D -> two different portraits (expect low mapped score / fail) when available
    # E -> portrait, F -> no image (skipped_no_image)
    people_meta = {}
    import psycopg2

    conn = psycopg2.connect(
        host=os.environ.get("DEDUP_LOCAL_PG_HOST", "127.0.0.1"),
        dbname=os.environ["DEDUP_LOCAL_PG_DATABASE"],
        user=os.environ["DEDUP_LOCAL_PG_USER"],
        password=os.environ["DEDUP_LOCAL_PG_PASSWORD"],
    )
    cur = conn.cursor()
    cur.execute(
        "SELECT person_id, source_system, source_record_id FROM public.persons_unified "
        "WHERE person_id = ANY(%s)",
        (local_ids[:8],),
    )
    for pid, src, rec in cur.fetchall():
        people_meta[pid] = {"source_system": src, "source_record_id": rec}
    cur.close()
    conn.close()

    ids = local_ids[:6]
    a, b, c, d, e, f = ids
    portrait_bytes: list[bytes] = [body for _, body in fetched] + synthetics
    if len(portrait_bytes) < 1:
        raise SystemExit("no CANDIDATE_PORTRAIT bytes available (fetch+synthetic both empty)")
    while len(portrait_bytes) < 2:
        portrait_bytes.append(portrait_bytes[0])

    assignments = [
        {
            "person_id": a,
            "source_system": people_meta[a]["source_system"],
            "media_id": "local_face_same_a",
            "bytes": portrait_bytes[0],
            "exclude_doc": True,
            "origin": "same_pair_left",
            "no_image_person_id": f,
        },
        {
            "person_id": b,
            "source_system": people_meta[b]["source_system"],
            "media_id": "local_face_same_b",
            "bytes": portrait_bytes[0],  # identical bytes -> high cosine
            "exclude_doc": False,
            "origin": "same_pair_right",
            "no_image_person_id": f,
        },
        {
            "person_id": c,
            "source_system": people_meta[c]["source_system"],
            "media_id": "local_face_diff_c",
            "bytes": portrait_bytes[0],
            "exclude_doc": False,
            "origin": "diff_pair_left",
            "no_image_person_id": f,
        },
        {
            "person_id": d,
            "source_system": people_meta[d]["source_system"],
            "media_id": "local_face_diff_d",
            "bytes": portrait_bytes[1],
            "exclude_doc": False,
            "origin": "diff_pair_right",
            "no_image_person_id": f,
        },
        {
            "person_id": e,
            "source_system": people_meta[e]["source_system"],
            "media_id": "local_face_present_e",
            "bytes": portrait_bytes[0],
            "exclude_doc": False,
            "origin": "missing_partner_present_side",
            "no_image_person_id": f,
        },
    ]
    # Attach shared no_image id onto first assignment only for writer helper
    assignments[0]["no_image_person_id"] = f

    _write_image_package(out, assignments, files_dir)
    pairs = [
        (a, b, "name_exact"),          # same image bytes
        (c, d, "name_exact"),          # different portraits
        (e, f, "name_exact"),          # missing image on f
    ]
    used_people = {pid: people_meta[pid] for pid in ids}
    _write_candidates(out, pairs, used_people)

    meta = {
        "overlap_root_cause": (
            "Local parity extract uses numeric V1-style person_id values; the 500-person "
            "image-resolution sample selected the first persons-with-media by person_id order, "
            "which are V2 ObjectId-style ids. Sets are disjoint (overlap=0)."
        ),
        "local_person_ids_used": ids,
        "fetched_prior_portraits": len(fetched),
        "synthetic_portraits": len(synthetics),
        "pairs": [{"a": x, "b": y, "intent": intent} for (x, y, _), intent in zip(pairs, ["same_bytes_expect_pass", "different_expect_fail_or_low", "missing_image_skip"])],
        "outputs": {
            "image_resolution": str(out / "image_resolution"),
            "candidates": str(out / "candidates"),
            "files": str(files_dir),
        },
        "accuracy_claim": "none — fixtures are operational / synthetic, not an authorised labelled evaluation set",
    }
    (out / "dataset_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
