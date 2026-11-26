"""Find accused persons with 2+ distinct usable portraits and compare those images.

Production is read-only. Images and scores are written under the run directory.
Goal: at least 3 unique accused with same-person multi-image face comparisons.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import threading
from collections import defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dedup_pipeline.db import connect_read_only, load_connection_settings  # noqa: E402
from dedup_pipeline.face_recognition.local_comparer import LocalFacePairComparer  # noqa: E402
from dedup_pipeline.face_recognition.local_config import LocalFaceConfig  # noqa: E402
from dedup_pipeline.face_recognition.errors import FrPairRejected  # noqa: E402
from dedup_pipeline.image_resolution.file_server import (  # noqa: E402
    DEFAULT_FILE_SERVER_BASE_URL,
    HttpFetcher,
    build_candidates,
)
from dedup_pipeline.image_resolution.media_classifier import MediaClass, classify_media_image  # noqa: E402
from dedup_pipeline.image_resolution.resolver import ResolverConfig, resolve_media  # noqa: E402
from dedup_pipeline.image_resolution.models import MediaRow  # noqa: E402
from dedup_pipeline.scoring.config import ScoringConfig  # noqa: E402
from dedup_pipeline.scoring.face import face_field_score  # noqa: E402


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


def _clear_prod() -> None:
    for key in (
        "DEDUP_PG_HOST", "DEDUP_PG_PORT", "DEDUP_PG_DATABASE", "DEDUP_PG_USER",
        "DEDUP_PG_PASSWORD", "DEDUP_ENV_FILE",
    ):
        os.environ.pop(key, None)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _redact(value: str | None, n: int = 8) -> str:
    text = value or ""
    return text if len(text) <= n else text[:n] + "…"


def _media_columns(cur) -> set[str]:
    cur.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema='public' AND table_name='media_unified'"
    )
    return {r[0] for r in cur.fetchall()}


def _path_expr(cols: set[str]) -> str:
    parts = [c for c in ("resolved_relative_path", "source_local_path", "original_attach_path") if c in cols]
    if not parts:
        raise SystemExit("media_unified has no recognised path columns")
    return "COALESCE(" + ", ".join(parts) + ")"


def find_multi_image_candidates(conn, limit_persons: int = 80) -> list[str]:
    """Person ids with >=2 distinct verified-accessible path refs."""
    cur = conn.cursor()
    cols = _media_columns(cur)
    path_expr = _path_expr(cols)
    cur.execute(
        f"""
        SELECT parent_entity_id
        FROM public.media_unified
        WHERE parent_entity_type = 'person'
          AND availability_status = 'VERIFIED_ACCESSIBLE'
          AND {path_expr} IS NOT NULL
          AND btrim({path_expr}::text) <> ''
          AND parent_entity_id ~ '^[0-9a-z]+$'
        GROUP BY parent_entity_id
        HAVING COUNT(DISTINCT {path_expr}) >= 2
        ORDER BY COUNT(DISTINCT {path_expr}) DESC, parent_entity_id
        LIMIT %s
        """,
        (limit_persons,),
    )
    ids = [r[0] for r in cur.fetchall()]
    cur.close()
    return ids


def load_media_rows(conn, person_ids: list[str]) -> list[MediaRow]:
    cur = conn.cursor()
    cols = _media_columns(cur)
    path_cols = [c for c in ("resolved_relative_path", "source_local_path", "original_attach_path") if c in cols]
    select = (
        "media_id, parent_entity_id, attachment_category, availability_status, "
        + ", ".join(path_cols)
    )
    cur.execute(
        f"""
        SELECT {select}
        FROM public.media_unified
        WHERE parent_entity_type = 'person'
          AND parent_entity_id = ANY(%s)
        ORDER BY parent_entity_id, media_id
        """,
        (person_ids,),
    )
    rows = []
    for rec in cur.fetchall():
        media_id, person_id, category, availability = rec[0], rec[1], rec[2], rec[3]
        paths = dict(zip(path_cols, rec[4:]))
        rows.append(
            MediaRow(
                media_id=media_id,
                person_id=person_id,
                attachment_category=category,
                availability_status=availability,
                resolved_relative_path=paths.get("resolved_relative_path"),
                source_local_path=paths.get("source_local_path"),
                original_attach_path=paths.get("original_attach_path"),
            )
        )
    cur.close()
    return rows


def resolve_portraits(
    rows: list[MediaRow], config: ResolverConfig, fetcher: HttpFetcher,
) -> dict[str, list[dict[str, Any]]]:
    """Resolve media; keep CANDIDATE_PORTRAIT with distinct path_ref per person."""
    by_person: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_paths: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        result = resolve_media(row, config, fetcher)
        if not result.usable or result.media_class != MediaClass.CANDIDATE_PORTRAIT.value:
            continue
        path_ref = result.path_ref or ""
        if not path_ref or path_ref in seen_paths[row.person_id]:
            continue
        # download full bytes for local compare
        try:
            candidates = build_candidates(path_ref, config.base_url, config.extensions)
        except Exception:
            continue
        suffix = result.resolved_suffix or ".jpg"
        url = next((c.url for c in candidates if c.suffix == suffix), None) or (
            candidates[0].url if candidates else None
        )
        if not url:
            continue
        full = fetcher.fetch(url, config.max_image_bytes)
        if full.status not in (200, 206) or not full.body:
            continue
        # re-confirm portrait on full bytes
        if classify_media_image(full.body).label is not MediaClass.CANDIDATE_PORTRAIT:
            continue
        seen_paths[row.person_id].add(path_ref)
        by_person[row.person_id].append({
            "person_id": row.person_id,
            "media_id": row.media_id,
            "attachment_category": row.attachment_category,
            "path_ref": path_ref,
            "resolved_suffix": suffix,
            "media_class": result.media_class,
            "media_class_confidence": result.media_class_confidence,
            "byte_size": len(full.body),
            "width": result.width,
            "height": result.height,
            "bytes": full.body,
        })
    return by_person


def compare_same_person_pairs(
    portraits: dict[str, list[dict[str, Any]]],
    files_root: Path,
    min_persons: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    comparer = LocalFacePairComparer(LocalFaceConfig(provider="cpu"))
    comparer.preflight()
    comparer.verify()
    config = ScoringConfig.from_dict({
        "rule_version": "score-final",
        "reference_date": datetime.now(timezone.utc).date().isoformat(),
    })
    threshold = float(config.face_pass_threshold)

    files_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    persons_with_pair = 0

    for person_id, images in sorted(portraits.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(images) < 2:
            continue
        # persist images
        local_paths = []
        for index, img in enumerate(images):
            rel = f"same_person/{person_id[:12]}_{index}{img['resolved_suffix']}"
            dest = files_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(img["bytes"])
            local_paths.append(dest)
            img["local_rel"] = rel

        person_pairs = 0
        for (i, a), (j, b) in combinations(list(enumerate(images)), 2):
            same_bytes = a["bytes"] == b["bytes"]
            cosine = None
            mapped = None
            criterion = None
            comparer_status = "compared"
            reject_detail = None
            try:
                outcome = comparer.compare(a["bytes"], b["bytes"])
                cosine = float(outcome.similarity)
                mapped = round(face_field_score(cosine, config), 4)
                criterion = "pass" if mapped > threshold else "fail"
                comparer_status = "compared"
            except FrPairRejected as exc:
                comparer_status = "pair_rejected"
                reject_detail = str(exc)[:300]
            except Exception as exc:  # noqa: BLE001
                comparer_status = "error"
                reject_detail = f"{type(exc).__name__}: {str(exc)[:200]}"
            row = {
                "person_id_redacted": _redact(person_id),
                "person_id": person_id,
                "image_index_a": i,
                "image_index_b": j,
                "media_id_a_redacted": _redact(a["media_id"], 10),
                "media_id_b_redacted": _redact(b["media_id"], 10),
                "path_ref_a": a["path_ref"],
                "path_ref_b": b["path_ref"],
                "category_a": a["attachment_category"],
                "category_b": b["attachment_category"],
                "local_file_a": a["local_rel"],
                "local_file_b": b["local_rel"],
                "same_bytes": same_bytes,
                "comparer_status": comparer_status,
                "raw_cosine": cosine,
                "mapped_score": mapped,
                "face_pass_threshold": threshold,
                "criterion": criterion,
                "reject_or_error": reject_detail,
                "intent": "same_person_multi_image",
                "evidence_label": "observed",
                "note": (
                    "identical file bytes"
                    if same_bytes
                    else "two distinct media rows for one accused; same person_id only — not an external labelled benchmark"
                ),
            }
            results.append(row)
            person_pairs += 1

        if person_pairs:
            persons_with_pair += 1
        if persons_with_pair >= max(min_persons, 3) and len([p for p in portraits.values() if len(p) >= 2]) >= min_persons:
            # keep going a bit for more evidence, but stop after enough persons processed
            if persons_with_pair >= 8:
                break

    summary = {
        "unique_accused_with_multi_portrait": persons_with_pair,
        "pair_comparisons": len(results),
        "criterion_pass": sum(1 for r in results if r.get("criterion") == "pass"),
        "criterion_fail": sum(1 for r in results if r.get("criterion") == "fail"),
        "same_bytes_pairs": sum(1 for r in results if r.get("same_bytes")),
        "face_pass_threshold": threshold,
        "engine": "buffalo_l",
        "evidence_label": "observed",
    }
    return results, summary


def main() -> int:
    _load_dotenv()
    run_root = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        ROOT / "output" / "manual_review" / "fresh_face_validation_20261029_075358"
    )
    out = run_root / "same_person_matches"
    files_root = out / "images"
    out.mkdir(parents=True, exist_ok=True)

    _clear_prod()
    settings = load_connection_settings(str(ROOT / ".env"))
    base_url = os.environ.get("FILE_SERVER_BASE_URL") or DEFAULT_FILE_SERVER_BASE_URL
    config = ResolverConfig(base_url=base_url, media_classification=True)
    fetcher = HttpFetcher(timeout=25.0, retries=1)

    print("=== prod RO: find multi-image accused ===")
    with connect_read_only(settings, "same_person_multi_img") as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT current_database(), current_setting('transaction_read_only'), "
            "current_setting('default_transaction_read_only')"
        )
        database, tx_ro, default_ro = cur.fetchone()
        if tx_ro != "on" or default_ro != "on":
            raise SystemExit(f"refusing: not read-only {tx_ro}/{default_ro}")
        cur.close()
        person_ids = find_multi_image_candidates(conn, limit_persons=120)
        print(f"database={database} multi-path persons sampled={len(person_ids)}")
        media_rows = load_media_rows(conn, person_ids)
        print(f"media rows loaded={len(media_rows)}")

    print("=== resolve + classify portraits (need >=2 distinct per person) ===")
    portraits = resolve_portraits(media_rows, config, fetcher)
    multi = {pid: imgs for pid, imgs in portraits.items() if len(imgs) >= 2}
    print(f"persons with >=2 distinct CANDIDATE_PORTRAIT: {len(multi)}")
    for pid, imgs in list(sorted(multi.items(), key=lambda kv: -len(kv[1])))[:15]:
        print(f"  {_redact(pid)} portraits={len(imgs)} paths={[i['path_ref'][-20:] for i in imgs]}")

    # Also include multi-portrait persons already known from the parent image_manifest if missing.
    manifest_path = run_root / "image_resolution" / "image_manifest.jsonl"
    if manifest_path.is_file() and len(multi) < 3:
        print("=== supplement from existing image_manifest ===")
        by = defaultdict(list)
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("usable_for_face_recognition") and rec.get("media_class") == "CANDIDATE_PORTRAIT":
                by[rec["person_id"]].append(rec)
        need_ids = [pid for pid, rows in by.items() if len({r.get("path_ref") for r in rows if r.get("path_ref")}) >= 2]
        need_ids = [pid for pid in need_ids if pid not in multi][:20]
        if need_ids:
            with connect_read_only(settings, "same_person_multi_img_supp") as conn:
                extra_rows = load_media_rows(conn, need_ids)
            extra = resolve_portraits(extra_rows, config, fetcher)
            for pid, imgs in extra.items():
                if len(imgs) >= 2:
                    multi[pid] = imgs
        print(f"after supplement: {len(multi)}")

    if len(multi) < 3:
        _write_json(out / "limitation.json", {
            "unique_accused_with_multi_portrait": len(multi),
            "required": 3,
            "note": "Fewer than 3 accused with 2+ distinct CANDIDATE_PORTRAIT images after resolution/classification.",
            "persons": { _redact(k): len(v) for k, v in multi.items()},
        })
        print("LIMITATION: fewer than 3 multi-portrait accused after classification")
        # still compare what we have

    # Drop bytes from inventory JSON
    inventory = {
        pid: [
            {k: v for k, v in img.items() if k != "bytes"}
            for img in imgs
        ]
        for pid, imgs in multi.items()
    }
    _write_json(out / "same_person_portrait_inventory.json", {
        "count_persons": len(multi),
        "persons": {
            _redact(pid): {
                "portrait_count": len(imgs),
                "media": [
                    {
                        "media_id_redacted": _redact(i["media_id"], 10),
                        "path_ref": i["path_ref"],
                        "category": i["attachment_category"],
                        "confidence": i["media_class_confidence"],
                        "local_rel": f"same_person/{pid[:12]}_{idx}{i['resolved_suffix']}",
                    }
                    for idx, i in enumerate(imgs)
                ],
            }
            for pid, imgs in multi.items()
        },
    })

    print("=== buffalo_l same-person comparisons ===")
    # Limit to first N persons with most images for runtime
    selected = dict(sorted(multi.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:12])
    pairs, summary = compare_same_person_pairs(selected, files_root, min_persons=3)
    summary["unique_accused_in_inventory"] = len(multi)
    summary["unique_accused_compared"] = len({r["person_id"] for r in pairs})
    _write_json(out / "same_person_match_summary.json", summary)

    csv_path = out / "same_person_match_pairs.csv"
    if pairs:
        # omit raw person_id from CSV for slightly safer sharing; keep redacted + paths
        export = []
        for r in pairs:
            export.append({k: v for k, v in r.items() if k != "person_id"})
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(export[0].keys()))
            writer.writeheader()
            writer.writerows(export)
    # full JSON with person_id for internal audit
    _write_json(out / "same_person_match_pairs.json", pairs)

    report = [
        "# Same-person multi-image face matches",
        "",
        f"Run evidence: `{out.as_posix()}`",
        "",
        f"- Unique accused with ≥2 distinct `CANDIDATE_PORTRAIT` images: **{len(multi)}**",
        f"- Accused compared: **{summary.get('unique_accused_compared')}**",
        f"- Pair comparisons: **{summary.get('pair_comparisons')}**",
        f"- Criterion pass (mapped > {summary.get('face_pass_threshold')}): **{summary.get('criterion_pass')}**",
        f"- Criterion fail: **{summary.get('criterion_fail')}**",
        f"- Same-bytes trivial pairs: **{summary.get('same_bytes_pairs')}**",
        "",
        "Images: `images/same_person/`",
        "Pairs CSV: `same_person_match_pairs.csv`",
        "",
        "Label: **observed** same `person_id` with multiple media rows — not an external labelled identity benchmark.",
        "",
    ]
    (out / "SAME_PERSON_MATCH_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("DONE", out)
    return 0 if summary.get("unique_accused_compared", 0) >= 3 else 2


if __name__ == "__main__":
    raise SystemExit(main())
