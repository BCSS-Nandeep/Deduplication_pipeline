"""Fresh end-to-end face-validation orchestration (production read-only + local writes).

Uses the real pipeline modules:
  * dedup_pipeline.image_resolution.run_image_resolution
  * dedup_pipeline.candidates.run_candidate_generation
  * dedup_pipeline.scoring.run_scoring + LocalFacePairComparer

Production DB: SELECT only via connect_read_only. All outputs under the run directory.
Local DB: optional person rows for candidate/scoring when prod candidate preflight blocks.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import psycopg2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dedup_pipeline.candidates.config import final_candidate_config  # noqa: E402
from dedup_pipeline.candidates.runner import PreflightError, RunOptions as CandOptions, run_candidate_generation  # noqa: E402
from dedup_pipeline.db import (  # noqa: E402
    LOCAL_APPROVED_ENV,
    connect_read_only,
    load_connection_settings,
)
from dedup_pipeline.face_recognition.image_source import ManifestImageLoader  # noqa: E402
from dedup_pipeline.face_recognition.local_comparer import LocalFacePairComparer  # noqa: E402
from dedup_pipeline.face_recognition.local_config import LocalFaceConfig  # noqa: E402
from dedup_pipeline.image_resolution.file_server import (  # noqa: E402
    DEFAULT_FILE_SERVER_BASE_URL,
    HttpFetcher,
    build_candidates,
)
from dedup_pipeline.image_resolution.media_classifier import MediaClass, classify_media_image  # noqa: E402
from dedup_pipeline.image_resolution.resolver import ResolverConfig  # noqa: E402
from dedup_pipeline.image_resolution.runner import RunOptions as ImgOptions, run_image_resolution  # noqa: E402
from dedup_pipeline.scoring.config import ScoringConfig  # noqa: E402
from dedup_pipeline.scoring.runner import CountingComparer, CountingFetcher, FaceBackend, ScoringOptions, run_scoring  # noqa: E402


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _load_dotenv() -> None:
    path = ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, _, value = text.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _clear_prod_dedup_pg() -> None:
    for key in (
        "DEDUP_PG_HOST", "DEDUP_PG_PORT", "DEDUP_PG_DATABASE", "DEDUP_PG_USER", "DEDUP_PG_PASSWORD",
        "DEDUP_ENV_FILE", LOCAL_APPROVED_ENV,
    ):
        os.environ.pop(key, None)


def _prod_settings():
    _clear_prod_dedup_pg()
    return load_connection_settings(str(ROOT / ".env"))


def _local_settings():
    return {
        "host": os.environ.get("DEDUP_LOCAL_PG_HOST", "127.0.0.1"),
        "port": int(os.environ.get("DEDUP_LOCAL_PG_PORT", "5432")),
        "dbname": os.environ["DEDUP_LOCAL_PG_DATABASE"],
        "user": os.environ["DEDUP_LOCAL_PG_USER"],
        "password": os.environ["DEDUP_LOCAL_PG_PASSWORD"],
    }


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def step_extraction_probe(run_dir: Path) -> dict[str, Any]:
    settings = _prod_settings()
    with connect_read_only(settings, "fresh_val_extract_probe") as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT current_database(), current_setting('transaction_read_only'), "
            "current_setting('default_transaction_read_only'), "
            "COALESCE(inet_server_addr()::text, 'local')"
        )
        database, tx_ro, default_ro, address = cur.fetchone()
        if tx_ro != "on" or default_ro != "on":
            raise SystemExit(f"refusing: not read-only tx_ro={tx_ro} default_ro={default_ro}")
        cur.execute("SELECT COUNT(*) FROM public.persons_unified")
        persons = cur.fetchone()[0]
        cur.execute(
            "SELECT COUNT(*) FROM public.persons_unified p WHERE EXISTS ("
            "SELECT 1 FROM public.media_unified m WHERE m.parent_entity_type='person' "
            "AND m.parent_entity_id=p.person_id)"
        )
        with_media = cur.fetchone()[0]
        cur.execute(
            "SELECT COUNT(*) FROM public.persons_unified WHERE person_id !~ '^[0-9a-z]+$'"
        )
        bad_ids = cur.fetchone()[0]
        cur.execute(
            "SELECT COUNT(*) FROM public.persons_unified "
            "WHERE person_id ~ '^[0-9]{18}:split:[0-9a-f]{24}$'"
        )
        audited_split_ids = cur.fetchone()[0]
        cur.execute(
            "SELECT COUNT(*) FROM public.persons_unified "
            "WHERE person_id !~ '^[0-9a-z]+$' "
            "AND person_id !~ '^[0-9]{18}:split:[0-9a-f]{24}$'"
        )
        unexpected_ids = cur.fetchone()[0]
        cur.execute(
            "SELECT availability_status, COUNT(*) FROM public.media_unified "
            "WHERE parent_entity_type='person' GROUP BY 1 ORDER BY 2 DESC"
        )
        avail = cur.fetchall()
        cur.close()
    summary = {
        "database": database,
        "transaction_read_only": tx_ro,
        "default_transaction_read_only": default_ro,
        "server_address": address,
        "persons_unified": persons,
        "persons_with_media": with_media,
        "person_ids_outside_charset_contract": bad_ids,
        "person_ids_audited_v1_split_composite": audited_split_ids,
        "person_ids_unexpected_charset": unexpected_ids,
        "person_id_preflight_policy": (
            "Eligible ids must match ^[0-9a-z]+$. Audited V1 :split: composites are excluded from "
            "blocking SQL without rewriting production ids; any other charset fails closed."
        ),
        # Backward-compatible alias used by earlier reports.
        "person_ids_failing_candidate_preflight_regex": bad_ids,
        "media_availability": [{"status": a, "count": c} for a, c in avail],
        "sample_policy": {
            "image_resolution": "only_with_media=true, limit_persons=1500, ordered by person_id, media_classification=true",
            "note": "Deterministic prefix sample; not a random census of all portraits.",
        },
    }
    _write_json(run_dir / "extraction" / "extraction_summary.json", summary)
    return summary


def step_image_resolution(run_dir: Path, limit_persons: int) -> dict[str, Any]:
    out = run_dir / "image_resolution"
    out.mkdir(parents=True, exist_ok=True)
    settings = _prod_settings()
    config = ResolverConfig(
        base_url=os.environ.get("FILE_SERVER_BASE_URL") or DEFAULT_FILE_SERVER_BASE_URL,
        media_classification=True,
    )
    options = ImgOptions(
        output_dir=out,
        source_system=None,
        limit_persons=limit_persons,
        only_with_media=True,
        workers=8,
        fresh=True,
    )
    with connect_read_only(settings, "fresh_val_image_resolution") as conn:
        summary = run_image_resolution(conn, config, options, HttpFetcher(timeout=20.0))
    _write_json(out / "orchestration_image_summary.json", summary)
    return summary


def _classify_counts(run_dir: Path) -> dict[str, Any]:
    manifest = _read_jsonl(run_dir / "image_resolution" / "image_manifest.jsonl")
    persons = _read_jsonl(run_dir / "image_resolution" / "person_summary.jsonl")
    from collections import Counter

    classes = Counter(r.get("media_class") or "none" for r in manifest)
    statuses = Counter(r.get("resolution_status") for r in manifest)
    person_status = Counter(p.get("person_status") for p in persons)
    portraits = [
        r for r in manifest
        if r.get("media_class") == "CANDIDATE_PORTRAIT" and r.get("usable_for_face_recognition")
    ]
    docs = [r for r in manifest if r.get("media_class") == "IDENTITY_DOCUMENT"]
    unknown = [r for r in manifest if r.get("media_class") == "UNKNOWN"]
    no_usable = [p for p in persons if p.get("person_status") != "usable_image_available"]
    return {
        "media_class_counts": dict(classes),
        "resolution_status_counts": dict(statuses),
        "person_status_counts": dict(person_status),
        "usable_portraits": len(portraits),
        "portrait_person_ids": sorted({r["person_id"] for r in portraits}),
        "identity_document_count": len(docs),
        "unknown_count": len(unknown),
        "persons_without_usable_portrait": len(no_usable),
        "selected_portraits": [
            {
                "person_id_redacted": r["person_id"][:8] + "…",
                "person_id": r["person_id"],
                "media_id": r["media_id"],
                "path_ref": r.get("path_ref"),
                "resolved_suffix": r.get("resolved_suffix"),
                "confidence": r.get("media_class_confidence"),
                "width": r.get("width"),
                "height": r.get("height"),
            }
            for r in portraits
            if r.get("selected_for_person")
        ],
    }


def step_portrait_review_sheet(run_dir: Path) -> dict[str, Any]:
    """Audit every selected portrait: class, confidence, source category, media reference."""
    manifest = _read_jsonl(run_dir / "image_resolution" / "image_manifest.jsonl")
    selected = [
        r for r in manifest
        if r.get("selected_for_person") and r.get("usable_for_face_recognition")
    ]
    all_portraits = [r for r in manifest if r.get("media_class") == "CANDIDATE_PORTRAIT"]
    identity_details = [r for r in manifest if r.get("attachment_category") == "person/IDENTITY_DETAILS"]
    sheet_path = run_dir / "image_resolution" / "selected_portrait_review_sheet.csv"
    with sheet_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "person_id_redacted", "media_id_redacted", "source_system", "attachment_category",
            "media_class", "media_class_confidence", "media_class_reason",
            "resolution_status", "usable_for_face_recognition", "selected_for_person",
            "path_ref_redacted", "width", "height", "byte_size",
            "category_vs_class_note", "evidence_label",
        ])
        writer.writeheader()
        for r in sorted(selected, key=lambda x: (x.get("person_id") or "", x.get("media_id") or "")):
            category = r.get("attachment_category") or ""
            media_class = r.get("media_class") or ""
            if category == "person/IDENTITY_DETAILS" and media_class == "CANDIDATE_PORTRAIT":
                note = "IDENTITY_DETAILS category does not imply document; content classified as portrait"
            elif category == "person/MEDIA" and media_class == "CANDIDATE_PORTRAIT":
                note = "MEDIA category + content portrait; eligible only because class is CANDIDATE_PORTRAIT"
            else:
                note = "selected usable image"
            path_ref = r.get("path_ref") or ""
            writer.writerow({
                "person_id_redacted": (r.get("person_id") or "")[:8] + "…",
                "media_id_redacted": (r.get("media_id") or "")[:10] + "…",
                "source_system": r.get("source_system"),
                "attachment_category": category,
                "media_class": media_class,
                "media_class_confidence": r.get("media_class_confidence"),
                "media_class_reason": r.get("media_class_reason"),
                "resolution_status": r.get("resolution_status"),
                "usable_for_face_recognition": r.get("usable_for_face_recognition"),
                "selected_for_person": r.get("selected_for_person"),
                "path_ref_redacted": (path_ref[:24] + "…") if len(path_ref) > 24 else path_ref,
                "width": r.get("width"),
                "height": r.get("height"),
                "byte_size": r.get("byte_size"),
                "category_vs_class_note": note,
                "evidence_label": "observed",
            })

    id_review_path = run_dir / "image_resolution" / "identity_details_category_review.csv"
    with id_review_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "person_id_redacted", "media_id_redacted", "attachment_category", "media_class",
            "media_class_confidence", "usable_for_face_recognition", "selected_for_person",
            "resolution_status", "review_note", "evidence_label",
        ])
        writer.writeheader()
        for r in sorted(identity_details, key=lambda x: (x.get("person_id") or "", x.get("media_id") or "")):
            media_class = r.get("media_class") or "none"
            if media_class == "IDENTITY_DOCUMENT":
                note = "content classified as identity document; excluded from face matching"
            elif media_class == "CANDIDATE_PORTRAIT":
                note = "IDENTITY_DETAILS alone did not exclude; content is eligible portrait"
            elif media_class == "UNKNOWN":
                note = "uncertain content; excluded pending review"
            else:
                note = "no media_class (fetch/format failure or classification disabled)"
            writer.writerow({
                "person_id_redacted": (r.get("person_id") or "")[:8] + "…",
                "media_id_redacted": (r.get("media_id") or "")[:10] + "…",
                "attachment_category": r.get("attachment_category"),
                "media_class": media_class,
                "media_class_confidence": r.get("media_class_confidence"),
                "usable_for_face_recognition": r.get("usable_for_face_recognition"),
                "selected_for_person": r.get("selected_for_person"),
                "resolution_status": r.get("resolution_status"),
                "review_note": note,
                "evidence_label": "observed",
            })

    summary = {
        "selected_usable_count": len(selected),
        "all_candidate_portrait_count": len(all_portraits),
        "selected_from_identity_details": sum(
            1 for r in selected if r.get("attachment_category") == "person/IDENTITY_DETAILS"
        ),
        "selected_from_media": sum(
            1 for r in selected if r.get("attachment_category") == "person/MEDIA"
        ),
        "identity_details_rows": len(identity_details),
        "identity_details_by_class": {},
        "sheet": str(sheet_path.relative_to(run_dir)).replace("\\", "/"),
        "identity_details_sheet": str(id_review_path.relative_to(run_dir)).replace("\\", "/"),
        "policy": (
            "Attachment category ranks preference only. Classification uses image content. "
            "Only CANDIDATE_PORTRAIT is usable for face matching."
        ),
    }
    from collections import Counter
    summary["identity_details_by_class"] = dict(
        Counter((r.get("media_class") or "none") for r in identity_details)
    )
    _write_json(run_dir / "image_resolution" / "portrait_audit_summary.json", summary)
    return summary


def step_try_prod_candidates(run_dir: Path, *, primary: bool = False) -> dict[str, Any]:
    out = run_dir / "candidates" if primary else (run_dir / "candidates" / "prod_attempt")
    out.mkdir(parents=True, exist_ok=True)
    settings = _prod_settings()
    config = final_candidate_config()
    options = CandOptions(output_dir=out, image_dir=run_dir / "image_resolution", resume=False, fresh=True)
    result: dict[str, Any] = {"attempted": True, "succeeded": False, "output_dir": str(out)}
    try:
        with connect_read_only(settings, "fresh_val_candidates_prod") as conn:
            summary = run_candidate_generation(conn, config, options)
        result["succeeded"] = True
        result["summary"] = {
            "status": summary.get("status"),
            "candidate_pairs": summary.get("union", {}).get("candidate_pairs"),
            "both_usable_images": summary.get("union", {}).get("pairs_where_both_persons_have_a_usable_image"),
            "person_id_charset": summary.get("person_id_charset"),
            "persons_covered": summary.get("union", {}).get("persons_covered"),
        }
        _write_json(out / "prod_candidates_ok.json", result)
    except PreflightError as exc:
        result["blocker"] = str(exc)
        result["limitation"] = (
            "Production candidate generation refused: person_id values outside ^[0-9a-z]+$ that are "
            "not the audited V1 :split: composite. Charset contract was not weakened; production "
            "ids were not rewritten. Local fallback may be used for scoring evidence."
        )
        blocker_dir = run_dir / "candidates" / "prod_attempt"
        blocker_dir.mkdir(parents=True, exist_ok=True)
        _write_json(blocker_dir / "preflight_blocker.json", result)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        blocker_dir = run_dir / "candidates" / "prod_attempt"
        blocker_dir.mkdir(parents=True, exist_ok=True)
        _write_json(blocker_dir / "preflight_blocker.json", result)
    return result


def _ensure_local_person_columns(conn) -> None:
    stmts = [
        "ALTER TABLE public.persons_unified ADD COLUMN IF NOT EXISTS age integer",
        "ALTER TABLE public.persons_unified ADD COLUMN IF NOT EXISTS date_of_birth date",
        "ALTER TABLE public.persons_unified ADD COLUMN IF NOT EXISTS gender character varying(50)",
        "ALTER TABLE public.persons_unified ADD COLUMN IF NOT EXISTS present_address_text text",
        "ALTER TABLE public.persons_unified ADD COLUMN IF NOT EXISTS permanent_address_text text",
        "ALTER TABLE public.persons_unified ADD COLUMN IF NOT EXISTS computed_at timestamptz",
        "ALTER TABLE public.person_enrichment ADD COLUMN IF NOT EXISTS address_resolution jsonb",
        "ALTER TABLE public.person_enrichment ADD COLUMN IF NOT EXISTS computed_at timestamptz",
    ]
    cur = conn.cursor()
    for sql in stmts:
        cur.execute(sql)
    cur.close()


def _candidate_person_ids(run_dir: Path, max_pairs: int = 5000) -> set[str]:
    path = run_dir / "candidates" / "candidates.jsonl"
    ids: set[str] = set()
    if not path.is_file():
        return ids
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if index >= max_pairs or not line.strip():
            break
        rec = json.loads(line)
        for key in ("person_a_id", "person_b_id", "a", "b"):
            if rec.get(key):
                ids.add(rec[key])
    return ids


def step_prod_person_id_preflight_audit(run_dir: Path) -> dict[str, Any]:
    """Exercise the real candidate preflight against production (read-only); write exclusion audit."""
    from dedup_pipeline.candidates.runner import preflight as candidates_preflight

    settings = _prod_settings()
    out = run_dir / "candidates" / "prod_preflight_audit"
    out.mkdir(parents=True, exist_ok=True)
    with connect_read_only(settings, "fresh_val_cand_preflight") as conn:
        info, stamp, audit = candidates_preflight(conn)
    _write_json(out / "person_id_charset_exclusions.json", audit)
    _write_json(out / "preflight_ok.json", {
        "database": info,
        "dataset_stamp": stamp,
        "person_id_charset": {
            "contract": audit["person_id_contract"],
            "outside_contract_count": audit["outside_contract_count"],
            "audited_excluded_count": audit["audited_excluded_count"],
            "unexpected_count": audit["unexpected_count"],
        },
        "evidence_label": "observed",
        "note": (
            "Preflight succeeded. Audited V1 :split: composites are excluded from blocking SQL; "
            "production person_id values were not rewritten; charset contract unchanged."
        ),
    })
    return {
        "succeeded": True,
        "audited_excluded_count": audit["audited_excluded_count"],
        "unexpected_count": audit["unexpected_count"],
        "outside_contract_count": audit["outside_contract_count"],
        "audit_dir": str(out),
    }


def step_load_local_subset(
    run_dir: Path,
    class_info: dict[str, Any],
    max_no_photo: int = 40,
    extra_person_ids: set[str] | None = None,
    *,
    full_image_sample: bool = False,
) -> dict[str, Any]:
    """Load portrait + no-photo (+ candidate) persons from prod RO into local DB (local write only)."""
    persons = _read_jsonl(run_dir / "image_resolution" / "person_summary.jsonl")
    portrait_ids = set(class_info["portrait_person_ids"])
    if full_image_sample:
        # Same cohort as image resolution so candidates, selection, and scoring share one population.
        sample_ids = {p["person_id"] for p in persons if p.get("person_id")}
        no_photo_ids = sorted(sample_ids - portrait_ids)
    else:
        no_photo_ids = [
            p["person_id"] for p in persons
            if p["person_id"] not in portrait_ids and p.get("person_status") != "usable_image_available"
        ][:max_no_photo]
    # Prefer clean ids only
    wanted = sorted(
        pid for pid in (portrait_ids | set(no_photo_ids) | set(extra_person_ids or ()))
        if pid and __import__("re").fullmatch(r"[0-9a-z]+", pid)
    )
    if not wanted:
        raise SystemExit("no clean person ids available for local subset")

    settings = _prod_settings()
    rows: list[dict[str, Any]] = []
    enrich: dict[str, dict[str, Any]] = {}
    with connect_read_only(settings, "fresh_val_person_extract") as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT person_id, source_system, source_record_id, full_name, alias, relative_name, "
            "phone_number, age, date_of_birth, gender, present_address_text, permanent_address_text "
            "FROM public.persons_unified WHERE person_id = ANY(%s) ORDER BY person_id",
            (wanted,),
        )
        cols = [
            "person_id", "source_system", "source_record_id", "full_name", "alias", "relative_name",
            "phone_number", "age", "date_of_birth", "gender", "present_address_text", "permanent_address_text",
        ]
        for row in cur.fetchall():
            rows.append(dict(zip(cols, row)))
        cur.execute(
            "SELECT person_id, cleaned_full_name, cleaned_alias, cleaned_relative_name, "
            "address_resolution FROM public.person_enrichment WHERE person_id = ANY(%s)",
            (wanted,),
        )
        for person_id, cfn, ca, crn, addr in cur.fetchall():
            enrich[person_id] = {
                "cleaned_full_name": cfn,
                "cleaned_alias": ca,
                "cleaned_relative_name": crn,
                "address_resolution": addr,
            }
        cur.close()

    # Redacted extract for evidence (no full phones / addresses)
    extract_public = []
    for r in rows:
        extract_public.append({
            "person_id": r["person_id"],
            "source_system": r["source_system"],
            "has_name": bool(r.get("full_name")),
            "has_relative": bool(r.get("relative_name")),
            "has_phone": bool(r.get("phone_number")),
            "has_gender": bool(r.get("gender")),
            "cohort": "portrait" if r["person_id"] in portrait_ids else "no_usable_portrait",
        })
    _write_json(run_dir / "extraction" / "local_subset_persons.json", {
        "count": len(rows),
        "portrait_ids": sorted(portrait_ids),
        "no_photo_sample_ids": no_photo_ids,
        "persons_redacted": extract_public,
    })

    loc = _local_settings()
    if loc["host"] not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit("refusing local load to non-loopback host")
    conn = psycopg2.connect(**loc, application_name="fresh_val_local_load")
    conn.autocommit = True
    _ensure_local_person_columns(conn)
    cur = conn.cursor()
    cur.execute("SELECT COALESCE(inet_server_addr()::text, 'local')")
    address = cur.fetchone()[0]
    if address != "local" and not str(address).startswith(("127.0.0.1", "::1")):
        raise SystemExit(f"refusing local load address={address}")

    upserted = 0
    for r in rows:
        cur.execute(
            """
            INSERT INTO public.persons_unified (
              person_id, source_system, source_record_id, full_name, alias, relative_name,
              phone_number, age, date_of_birth, gender, present_address_text, permanent_address_text, computed_at
            ) VALUES (
              %(person_id)s, %(source_system)s, %(source_record_id)s, %(full_name)s, %(alias)s, %(relative_name)s,
              %(phone_number)s, %(age)s, %(date_of_birth)s, %(gender)s, %(present_address_text)s,
              %(permanent_address_text)s, NOW()
            )
            ON CONFLICT (person_id) DO UPDATE SET
              source_system=EXCLUDED.source_system,
              source_record_id=EXCLUDED.source_record_id,
              full_name=EXCLUDED.full_name,
              alias=EXCLUDED.alias,
              relative_name=EXCLUDED.relative_name,
              phone_number=EXCLUDED.phone_number,
              age=EXCLUDED.age,
              date_of_birth=EXCLUDED.date_of_birth,
              gender=EXCLUDED.gender,
              present_address_text=EXCLUDED.present_address_text,
              permanent_address_text=EXCLUDED.permanent_address_text,
              computed_at=NOW()
            """,
            r,
        )
        e = enrich.get(r["person_id"], {})
        cur.execute(
            """
            INSERT INTO public.person_enrichment (
              person_id, cleaned_full_name, cleaned_alias, cleaned_relative_name, address_resolution, computed_at
            ) VALUES (%s, %s, %s, %s, %s, NOW())
            ON CONFLICT (person_id) DO UPDATE SET
              cleaned_full_name=EXCLUDED.cleaned_full_name,
              cleaned_alias=EXCLUDED.cleaned_alias,
              cleaned_relative_name=EXCLUDED.cleaned_relative_name,
              address_resolution=EXCLUDED.address_resolution,
              computed_at=NOW()
            """,
            (
                r["person_id"],
                e.get("cleaned_full_name"),
                e.get("cleaned_alias"),
                e.get("cleaned_relative_name"),
                json.dumps(e["address_resolution"]) if e.get("address_resolution") is not None and not isinstance(e.get("address_resolution"), str) else e.get("address_resolution"),
            ),
        )
        upserted += 1
    cur.close()
    conn.close()
    return {
        "local_database": loc["dbname"],
        "upserted_persons": upserted,
        "portrait_persons": len(portrait_ids),
        "no_photo_persons_loaded": len(no_photo_ids),
        "extra_candidate_persons_requested": len(extra_person_ids or ()),
        "wanted_clean_ids": len(wanted),
    }


def step_local_candidates(run_dir: Path) -> dict[str, Any]:
    out = run_dir / "candidates"
    out.mkdir(parents=True, exist_ok=True)
    os.environ[LOCAL_APPROVED_ENV] = "dopams_dedup_test"
    os.environ["DEDUP_PG_HOST"] = os.environ.get("DEDUP_LOCAL_PG_HOST", "127.0.0.1")
    os.environ["DEDUP_PG_PORT"] = os.environ.get("DEDUP_LOCAL_PG_PORT", "5432")
    os.environ["DEDUP_PG_DATABASE"] = os.environ["DEDUP_LOCAL_PG_DATABASE"]
    os.environ["DEDUP_PG_USER"] = os.environ["DEDUP_LOCAL_PG_USER"]
    os.environ["DEDUP_PG_PASSWORD"] = os.environ["DEDUP_LOCAL_PG_PASSWORD"]
    settings = load_connection_settings()
    config = final_candidate_config()
    options = CandOptions(output_dir=out, image_dir=run_dir / "image_resolution", resume=False, fresh=True)
    with connect_read_only(settings, "fresh_val_candidates_local") as conn:
        summary = run_candidate_generation(conn, config, options)
    return {
        "status": summary.get("status"),
        "candidate_pairs": summary.get("union", {}).get("candidate_pairs"),
        "database": summary.get("database"),
        "deferred_blocks": summary.get("deferred", {}).get("blocks"),
    }


def _stage_portrait_files(run_dir: Path, class_info: dict[str, Any], max_fetch: int = 24) -> dict[str, Any]:
    """Fetch selected CANDIDATE_PORTRAIT bytes to a local file tree for ManifestImageLoader."""
    files_root = run_dir / "scoring" / "local_files"
    if files_root.exists():
        shutil.rmtree(files_root)
    files_root.mkdir(parents=True, exist_ok=True)
    base_url = os.environ.get("FILE_SERVER_BASE_URL") or DEFAULT_FILE_SERVER_BASE_URL
    fetcher = HttpFetcher(timeout=20.0, retries=1)
    manifest = _read_jsonl(run_dir / "image_resolution" / "image_manifest.jsonl")
    selected = [
        r for r in manifest
        if r.get("media_class") == MediaClass.CANDIDATE_PORTRAIT.value
        and r.get("usable_for_face_recognition")
        and r.get("path_ref")
    ][:max_fetch]
    ok, fail, reclass_fail = 0, 0, 0
    for record in selected:
        suffix = record.get("resolved_suffix") or ".jpg"
        try:
            candidates = build_candidates(record["path_ref"], base_url, (".jpg", ".jpeg", ".png", ".webp"))
        except Exception:  # noqa: BLE001
            fail += 1
            continue
        url = next((c.url for c in candidates if c.suffix == suffix), None) or (candidates[0].url if candidates else None)
        if not url:
            fail += 1
            continue
        result = fetcher.fetch(url, 10_485_760)
        if result.status not in (200, 206) or not result.body:
            fail += 1
            continue
        classification = classify_media_image(result.body)
        if classification.label is not MediaClass.CANDIDATE_PORTRAIT:
            reclass_fail += 1
            continue
        # Store under path_ref + suffix so loader can find it via local server
        rel = record["path_ref"].lstrip("/")
        dest = files_root / (rel + suffix)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(result.body)
        ok += 1
    return {"fetched_ok": ok, "fetch_failed": fail, "reclass_rejected": reclass_fail, "files_root": str(files_root)}


def step_scoring(run_dir: Path, files_root: Path) -> dict[str, Any]:
    os.environ[LOCAL_APPROVED_ENV] = "dopams_dedup_test"
    os.environ["DEDUP_PG_HOST"] = os.environ.get("DEDUP_LOCAL_PG_HOST", "127.0.0.1")
    os.environ["DEDUP_PG_PORT"] = os.environ.get("DEDUP_LOCAL_PG_PORT", "5432")
    os.environ["DEDUP_PG_DATABASE"] = os.environ["DEDUP_LOCAL_PG_DATABASE"]
    os.environ["DEDUP_PG_USER"] = os.environ["DEDUP_LOCAL_PG_USER"]
    os.environ["DEDUP_PG_PASSWORD"] = os.environ["DEDUP_LOCAL_PG_PASSWORD"]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            rel = self.path.split("?", 1)[0]
            if rel.startswith("/files/"):
                rel = rel[len("/files/") :]
            target = (files_root / rel).resolve()
            if not str(target).startswith(str(files_root.resolve())) or not target.is_file():
                self.send_response(404)
                self.end_headers()
                return
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *args):  # noqa: A003
            return

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{httpd.server_address[1]}/files/"

    comparer = LocalFacePairComparer(LocalFaceConfig(provider="cpu"))
    comparer.preflight()
    comparer.verify()
    config = ScoringConfig.from_dict({
        "rule_version": "score-final",
        "reference_date": datetime.now(timezone.utc).date().isoformat(),
        "file_server_base_url": base_url,
    })
    assert config.face_pass_threshold == 0.90
    assert abs(float(config.weights["face"]) - 0.25) < 1e-9

    fetcher = CountingFetcher(HttpFetcher(timeout=15.0, retries=0))
    counted = CountingComparer(comparer)
    loader = ManifestImageLoader(ResolverConfig(base_url=base_url), fetcher)
    backend = FaceBackend(
        counted, loader, verify=comparer.verify, comparer_counter=counted, fetch_counter=fetcher,
        signature_fields=comparer.signature_fields, engine_info=comparer.describe,
    )
    out_root = run_dir / "scoring"
    options = ScoringOptions(
        run_dir / "candidates",
        run_dir / "image_resolution",
        out_root,
        "fresh_face_validation",
        resume=False,
    )
    settings = load_connection_settings()
    with connect_read_only(settings, "fresh_val_scoring") as conn:
        summary = run_scoring(conn, config, options, backend)
    httpd.shutdown()
    return summary


def step_evidence_tables(run_dir: Path, summary: dict[str, Any], class_info: dict[str, Any]) -> None:
    run_scoring_dir = run_dir / "scoring" / "runs" / "fresh_face_validation"
    records = _read_jsonl(run_scoring_dir / "scored_candidates.jsonl")
    photo_csv = run_dir / "reports" / "face_comparison_pairs.csv"
    no_photo_csv = run_dir / "no_photo_cases" / "no_photo_scoring.csv"
    with photo_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "candidate_id_redacted", "face_status", "comparison_attempted", "raw_cosine",
            "mapped_score", "field_score", "applicable", "pass_threshold", "detail_status",
            "not_applicable_reason", "match_score",
        ])
        writer.writeheader()
        for rec in records:
            face = rec.get("face") or {}
            field = (rec.get("fields") or {}).get("face") or {}
            detail = field.get("detail") or {}
            cid = rec.get("candidate_id", "")
            writer.writerow({
                "candidate_id_redacted": (cid[:12] + "…") if len(cid) > 12 else cid,
                "face_status": face.get("status"),
                "comparison_attempted": face.get("comparison_attempted"),
                "raw_cosine": face.get("raw_cosine"),
                "mapped_score": detail.get("mapped_score"),
                "field_score": field.get("score"),
                "applicable": field.get("applicable"),
                "pass_threshold": detail.get("pass_threshold"),
                "detail_status": detail.get("status"),
                "not_applicable_reason": field.get("not_applicable_reason"),
                "match_score": rec.get("match_score"),
            })

    # No-photo: pairs where face skipped_no_image
    with no_photo_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "candidate_id_redacted", "face_status", "applicable", "field_score",
            "not_applicable_reason", "detail_status", "match_score", "note",
        ])
        writer.writeheader()
        for rec in records:
            face = rec.get("face") or {}
            field = (rec.get("fields") or {}).get("face") or {}
            if face.get("status") != "skipped_no_image" and field.get("applicable") is not False:
                continue
            if face.get("status") != "skipped_no_image":
                continue
            cid = rec.get("candidate_id", "")
            writer.writerow({
                "candidate_id_redacted": (cid[:12] + "…") if len(cid) > 12 else cid,
                "face_status": face.get("status"),
                "applicable": field.get("applicable"),
                "field_score": field.get("score"),
                "not_applicable_reason": field.get("not_applicable_reason"),
                "detail_status": (field.get("detail") or {}).get("status"),
                "match_score": rec.get("match_score"),
                "note": "missing face evidence excluded from denominator; not a mismatch",
            })

    # Classification summary CSV
    class_csv = run_dir / "image_resolution" / "classification_counts.csv"
    with class_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["media_class", "count"])
        for k, v in sorted((class_info.get("media_class_counts") or {}).items()):
            writer.writerow([k, v])

    _write_json(run_dir / "reports" / "scoring_face_summary.json", {
        "run_status": summary.get("status"),
        "complete": summary.get("complete"),
        "face": summary.get("face"),
        "weights": (summary.get("score") or {}).get("weights"),
        "face_pass_threshold": 0.90,
        "pair_count": len(records),
        "compared": sum(1 for r in records if (r.get("face") or {}).get("status") == "compared"),
        "skipped_no_image": sum(1 for r in records if (r.get("face") or {}).get("status") == "skipped_no_image"),
        "errors": sum(1 for r in records if (r.get("face") or {}).get("status") == "error"),
        "criterion_pass_gt_085": sum(
            1 for r in records
            if (r.get("fields") or {}).get("face", {}).get("applicable")
            and (r.get("fields") or {}).get("face", {}).get("score") not in (None, 0)
            and ((r.get("fields") or {}).get("face", {}).get("detail") or {}).get("mapped_score", 0) > 0.90
        ),
        "criterion_fail_le_085": sum(
            1 for r in records
            if (r.get("fields") or {}).get("face", {}).get("applicable")
            and (r.get("fields") or {}).get("face", {}).get("score") == 0
        ),
    })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--limit-persons", type=int, default=1500)
    parser.add_argument(
        "--prod-candidates",
        action="store_true",
        help="Also run full production candidate generation (large; optional).",
    )
    args = parser.parse_args()
    _load_dotenv()
    run_dir = args.run_dir
    for name in ("extraction", "image_resolution", "candidates", "scoring", "no_photo_cases", "tests", "reports"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)

    print("=== extraction probe (prod RO) ===")
    extract = step_extraction_probe(run_dir)
    print(json.dumps({k: extract[k] for k in ("database", "transaction_read_only", "persons_with_media", "person_ids_failing_candidate_preflight_regex")}, indent=2))

    print("=== image resolution (prod RO) ===")
    img_summary = step_image_resolution(run_dir, args.limit_persons)
    print("persons", img_summary.get("persons"), "usable", img_summary.get("usable_images"), "media_class", img_summary.get("media_class"))
    class_info = _classify_counts(run_dir)
    _write_json(run_dir / "image_resolution" / "classification_analysis.json", class_info)

    print("=== selected portrait + IDENTITY_DETAILS audit sheets ===")
    portrait_audit = step_portrait_review_sheet(run_dir)
    print(json.dumps({k: portrait_audit[k] for k in (
        "selected_usable_count", "selected_from_media", "selected_from_identity_details",
        "identity_details_rows", "identity_details_by_class",
    )}, indent=2))

    print("=== prod person_id preflight audit (read-only; no blocking scan) ===")
    prod_preflight = step_prod_person_id_preflight_audit(run_dir)
    print(json.dumps(prod_preflight, indent=2))

    # Full production blocking over ~54k persons is too large for this manual evidence package.
    # After preflight is proven, run the real candidate generator on a local cohort that mirrors
    # the deterministic image-resolution sample (same person_ids, sourced from prod RO).
    print("=== load image-resolution cohort into local DB (prod RO extract) ===")
    local_load = step_load_local_subset(run_dir, class_info, full_image_sample=True)
    print(json.dumps(local_load, indent=2))

    print("=== candidate generation on local cohort (real generator + image_resolution) ===")
    local_cand = step_local_candidates(run_dir)
    local_cand["used"] = True
    local_cand["cohort"] = "image_resolution_sample_mirror"
    local_cand["prod_preflight_resolved"] = bool(prod_preflight.get("succeeded"))
    print(json.dumps(local_cand, indent=2))

    if args.prod_candidates:
        print("=== full production candidate generation (--prod-candidates) ===")
        # Write to a sibling dir so the integrated cohort candidates remain the scoring input.
        prod_cand = step_try_prod_candidates(run_dir, primary=False)
        prod_cand["preflight_audit"] = prod_preflight
        print(json.dumps({k: prod_cand.get(k) for k in ("succeeded", "summary", "blocker", "error")}, indent=2)[:1200])
    else:
        prod_cand = {
            "attempted": False,
            "succeeded": False,
            "skipped": True,
            "reason": (
                "Full production blocking deferred for package size/runtime (pass --prod-candidates to enable). "
                "Production preflight audit succeeded with audited :split: exclusion; integrated candidates "
                "ran on the mirrored image-resolution sample cohort."
            ),
            "preflight_audit": prod_preflight,
        }

    print("=== stage portrait files ===")
    staged = _stage_portrait_files(run_dir, class_info)
    print(json.dumps(staged, indent=2))

    print("=== scoring score-final + buffalo_l ===")
    summary = step_scoring(run_dir, Path(staged["files_root"]))
    print("status", summary.get("status"), "scored", summary.get("candidates", {}).get("scored"), "face", summary.get("face", {}).get("status_counts"))

    step_evidence_tables(run_dir, summary, class_info)
    _write_json(run_dir / "reports" / "orchestration_result.json", {
        "extraction": extract,
        "image_resolution": {
            "persons": img_summary.get("persons"),
            "media_records": img_summary.get("media_records"),
            "usable_images": img_summary.get("usable_images"),
            "media_classification": img_summary.get("media_classification"),
            "media_class": img_summary.get("media_class"),
        },
        "classification": class_info,
        "portrait_audit": portrait_audit,
        "prod_person_id_preflight": prod_preflight,
        "prod_candidates": prod_cand,
        "local_load": local_load,
        "local_candidates": local_cand,
        "staged_portraits": staged,
        "scoring_status": summary.get("status"),
        "scoring_complete": summary.get("complete"),
        "scoring_weights_unchanged": True,
        "face_pass_threshold": 0.90,
        "auto_merge": False,
    })
    print("DONE", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
