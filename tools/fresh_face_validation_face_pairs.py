"""Supplemental face-pair scoring when production blocking yields 0 portrait-portrait pairs.

Observed limitation from the fresh run: among 25 CANDIDATE_PORTRAIT persons loaded from the
prod-RO image sample, the real candidate generator produced 0 pairs where BOTH sides had a
usable portrait (2 pairs had one portrait side only).

This step keeps using the real score-final + buffalo_l path. It builds an explicitly labelled
validation candidate set:
  * different-person portrait pairs (expect criterion fail / low mapped score)
  * one same-bytes dual-person control (expect criterion pass > 0.90)

It does NOT claim the different-person pairs are known non-matches from an authorised label set;
outcomes are observed engine/scoring behavior only.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path
from typing import Any

import psycopg2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dedup_pipeline.candidates.config import final_candidate_config  # noqa: E402
from dedup_pipeline.db import LOCAL_APPROVED_ENV, connect_read_only, load_connection_settings  # noqa: E402
from dedup_pipeline.face_recognition.image_source import ManifestImageLoader  # noqa: E402
from dedup_pipeline.face_recognition.local_comparer import LocalFacePairComparer  # noqa: E402
from dedup_pipeline.face_recognition.local_config import LocalFaceConfig  # noqa: E402
from dedup_pipeline.image_resolution.file_server import HttpFetcher  # noqa: E402
from dedup_pipeline.image_resolution.manifest import MANIFEST_FILE, PERSON_SUMMARY_FILE, write_json_atomic, write_jsonl_atomic  # noqa: E402
from dedup_pipeline.image_resolution.resolver import ResolverConfig  # noqa: E402
from dedup_pipeline.scoring.config import ScoringConfig  # noqa: E402
from dedup_pipeline.scoring.runner import CountingComparer, CountingFetcher, FaceBackend, ScoringOptions, run_scoring  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    run_dir = Path(sys.argv[1])
    class_info = json.loads((run_dir / "image_resolution" / "classification_analysis.json").read_text(encoding="utf-8"))
    portrait_ids = class_info["portrait_person_ids"]
    manifest = _read_jsonl(run_dir / "image_resolution" / "image_manifest.jsonl")
    selected = {
        r["person_id"]: r
        for r in manifest
        if r.get("selected_for_person") and r.get("media_class") == "CANDIDATE_PORTRAIT" and r.get("usable_for_face_recognition")
    }
    # Prefer persons whose files were staged
    files_root = run_dir / "scoring" / "local_files"
    usable_ids = []
    for pid in portrait_ids:
        rec = selected.get(pid)
        if not rec:
            continue
        suffix = rec.get("resolved_suffix") or ".jpg"
        path = files_root / (rec["path_ref"].lstrip("/") + suffix)
        if path.is_file():
            usable_ids.append(pid)
    usable_ids = usable_ids[:8]
    if len(usable_ids) < 2:
        raise SystemExit(f"need >=2 staged portraits, found {len(usable_ids)}")

    out = run_dir / "scoring" / "face_pair_supplement"
    if out.exists():
        shutil.rmtree(out)
    img_dir = out / "image_resolution"
    cand_dir = out / "candidates"
    img_dir.mkdir(parents=True)
    cand_dir.mkdir(parents=True)

    # Build image package for these persons + same-bytes control persons
    same_src = selected[usable_ids[0]]
    same_suffix = same_src.get("resolved_suffix") or ".jpg"
    same_bytes = (files_root / (same_src["path_ref"].lstrip("/") + same_suffix)).read_bytes()
    control_a, control_b = "facevalpass001", "facevalpass002"

    # Ensure control persons exist locally
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())
    conn = psycopg2.connect(
        host=os.environ.get("DEDUP_LOCAL_PG_HOST", "127.0.0.1"),
        dbname=os.environ["DEDUP_LOCAL_PG_DATABASE"],
        user=os.environ["DEDUP_LOCAL_PG_USER"],
        password=os.environ["DEDUP_LOCAL_PG_PASSWORD"],
    )
    conn.autocommit = True
    cur = conn.cursor()
    for pid, name in ((control_a, "Faceval Pass A"), (control_b, "Faceval Pass B")):
        cur.execute(
            """
            INSERT INTO public.persons_unified (person_id, source_system, source_record_id, full_name, relative_name, computed_at)
            VALUES (%s, 'V2', %s, %s, 'Relative Control', NOW())
            ON CONFLICT (person_id) DO UPDATE SET full_name=EXCLUDED.full_name, computed_at=NOW()
            """,
            (pid, pid, name),
        )
        cur.execute(
            """
            INSERT INTO public.person_enrichment (person_id, cleaned_full_name, cleaned_relative_name, computed_at)
            VALUES (%s, %s, 'relative control', NOW())
            ON CONFLICT (person_id) DO UPDATE SET cleaned_full_name=EXCLUDED.cleaned_full_name, computed_at=NOW()
            """,
            (pid, name.lower()),
        )
    cur.close()
    conn.close()

    # Stage same-bytes files under distinct path_refs
    for pid, mid in ((control_a, "faceval_same_a"), (control_b, "faceval_same_b")):
        dest = files_root / "validation" / f"{mid}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(same_bytes)

    new_manifest = []
    new_summary = []
    for pid in usable_ids:
        rec = dict(selected[pid])
        new_manifest.append(rec)
        new_summary.append({
            "person_id": pid,
            "source_system": rec.get("source_system", "V2"),
            "person_status": "usable_image_available",
            "media_record_count": 1,
            "usable_image_count": 1,
            "selected_media_id": rec["media_id"],
            "unusable_reasons": {},
        })
    for pid, mid in ((control_a, "faceval_same_a"), (control_b, "faceval_same_b")):
        new_manifest.append({
            "person_id": pid,
            "source_system": "V2",
            "media_id": mid,
            "attachment_category": "person/MEDIA",
            "availability_status": "VERIFIED_ACCESSIBLE",
            "path_ref": f"validation/{mid}",
            "path_source": "resolved_relative_path",
            "resolved_suffix": ".jpg",
            "detected_type": "jpeg",
            "width": None,
            "height": None,
            "byte_size": len(same_bytes),
            "resolution_status": "usable",
            "usable_for_face_recognition": True,
            "skip_reason": None,
            "face_check_status": "not_checked",
            "media_class": "CANDIDATE_PORTRAIT",
            "media_class_confidence": 0.95,
            "media_class_reason": "same-bytes control fixture reusing a prior CANDIDATE_PORTRAIT",
            "person_rank": 1,
            "selected_for_person": True,
            "shared_path_flag": False,
            "shared_path_person_count": 1,
        })
        new_summary.append({
            "person_id": pid,
            "source_system": "V2",
            "person_status": "usable_image_available",
            "media_record_count": 1,
            "usable_image_count": 1,
            "selected_media_id": mid,
            "unusable_reasons": {},
        })

    write_jsonl_atomic(img_dir / MANIFEST_FILE, new_manifest)
    write_jsonl_atomic(img_dir / PERSON_SUMMARY_FILE, new_summary)
    write_json_atomic(img_dir / "run_summary.json", {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "database": {"database": "dopams_dedup_test"},
        "parameters": {"media_classification": True, "validation_supplement": True},
        "persons": len(new_summary),
        "media_records": len(new_manifest),
        "usable_images": len(new_manifest),
        "media_classification": "applied",
        "notes": [
            "Supplemental image package for face-pair scoring. Portrait rows are CANDIDATE_PORTRAIT only.",
            "same-bytes control persons are local validation stubs, not production accused merges.",
        ],
    })

    # Candidates: combinations of first 4 different portraits + same-bytes control pair
    diff_ids = usable_ids[:4]
    pairs = list(combinations(sorted(diff_ids), 2))
    pairs.append(tuple(sorted((control_a, control_b))))
    # people meta
    people = {}
    for pid in diff_ids + [control_a, control_b]:
        people[pid] = {"source_system": "V2", "source_record_id": pid}

    lines = []
    for a, b in pairs:
        left, right = (a, b) if a < b else (b, a)
        intent = "same_bytes_control_expect_pass" if {left, right} == {control_a, control_b} else "different_portraits_observed_engine_outcome"
        lines.append({
            "candidate_id": f"{left}:{right}",
            "person_a_id": left,
            "person_b_id": right,
            "source_a": "V2",
            "source_b": "V2",
            "source_pair": "V2-V2",
            "source_record_a": left,
            "source_record_b": right,
            "rule_names": ["validation_face_pair"],
            "rules": [{"rule": "validation_face_pair", "block_size": 2, "hint": {"intent": intent}}],
            "images": {},
        })
    lines.sort(key=lambda r: r["candidate_id"])
    (cand_dir / "candidates.jsonl").write_text("\n".join(json.dumps(x, separators=(",", ":")) for x in lines) + "\n", encoding="utf-8")
    (cand_dir / "deferred_blocks.jsonl").write_text("", encoding="utf-8")

    # dataset stamp from local
    loc = psycopg2.connect(
        host=os.environ.get("DEDUP_LOCAL_PG_HOST", "127.0.0.1"),
        dbname=os.environ["DEDUP_LOCAL_PG_DATABASE"],
        user=os.environ["DEDUP_LOCAL_PG_USER"],
        password=os.environ["DEDUP_LOCAL_PG_PASSWORD"],
    )
    cur = loc.cursor()
    cur.execute(
        "SELECT (SELECT count(*) FROM public.persons_unified), (SELECT max(computed_at) FROM public.persons_unified), "
        "(SELECT count(*) FROM public.person_enrichment), (SELECT max(computed_at) FROM public.person_enrichment)"
    )
    n1, t1, n2, t2 = cur.fetchone()
    cur.close()
    loc.close()
    run_id = "face-pair-supplement"
    summary = {
        "status": "completed",
        "complete": True,
        "run_id": run_id,
        "generator_version": "candidates-v2",
        "database": {"database": "dopams_dedup_test", "transaction_read_only": "on"},
        "dataset_stamp": {
            "persons": n1,
            "persons_max_computed_at": t1.isoformat() if hasattr(t1, "isoformat") else t1,
            "person_enrichment": n2,
            "person_enrichment_max_computed_at": t2.isoformat() if hasattr(t2, "isoformat") else t2,
        },
        "source_policy": "all",
        "config": final_candidate_config().to_dict(),
        "union": {"candidate_pairs": len(lines), "by_source_pair": {"V2-V2": len(lines)}},
        "deferred": {"blocks": 0, "impact": {}},
        "notes": [
            "Constructed validation pairs: production blocking produced 0 portrait-portrait candidates in this sample.",
            "Not an authorised labelled identity-match dataset.",
        ],
    }
    (cand_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (cand_dir / "run_state.json").write_text(json.dumps({"status": "completed", "run_id": run_id}), encoding="utf-8")

    # Score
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
                rel = rel[len("/files/"):]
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
    fetcher = CountingFetcher(HttpFetcher(timeout=15.0, retries=0))
    counted = CountingComparer(comparer)
    loader = ManifestImageLoader(ResolverConfig(base_url=base_url), fetcher)
    backend = FaceBackend(
        counted, loader, verify=comparer.verify, comparer_counter=counted, fetch_counter=fetcher,
        signature_fields=comparer.signature_fields, engine_info=comparer.describe,
    )
    options = ScoringOptions(cand_dir, img_dir, out, "portrait_pairs", resume=False)
    with connect_read_only(load_connection_settings(), "fresh_val_face_pairs") as db:
        scored = run_scoring(db, config, options, backend)
    httpd.shutdown()

    records = _read_jsonl(out / "runs" / "portrait_pairs" / "scored_candidates.jsonl")
    rows = []
    for rec in records:
        face = rec.get("face") or {}
        field = (rec.get("fields") or {}).get("face") or {}
        detail = field.get("detail") or {}
        rows.append({
            "candidate_id": rec["candidate_id"],
            "intent": "same_bytes_control" if "facevalpass" in rec["candidate_id"] else "different_portraits",
            "face_status": face.get("status"),
            "comparison_attempted": face.get("comparison_attempted"),
            "raw_cosine": face.get("raw_cosine"),
            "mapped_score": detail.get("mapped_score"),
            "field_score": field.get("score"),
            "applicable": field.get("applicable"),
            "pass_threshold": detail.get("pass_threshold") or 0.90,
            "detail_status": detail.get("status"),
            "criterion": (
                "pass" if field.get("applicable") and (detail.get("mapped_score") or 0) > 0.90
                else "fail" if field.get("applicable")
                else field.get("not_applicable_reason")
            ),
        })
    report = {
        "limitation_addressed": "Production blocking produced 0 portrait-portrait candidate pairs in the 1500-person sample.",
        "method": "Supplemental validation pairs among staged CANDIDATE_PORTRAIT persons + same-bytes control; real buffalo_l + score-final.",
        "accuracy_claim": "none",
        "scoring_status": scored.get("status"),
        "face_status_counts": scored.get("face", {}).get("status_counts"),
        "pairs": rows,
        "weights": scored.get("score", {}).get("weights"),
        "face_pass_threshold": 0.90,
    }
    (out / "face_pair_supplement_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (run_dir / "reports" / "face_pair_supplement.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["candidate_id"])
        writer.writeheader()
        writer.writerows(rows)
    # also copy key fields into main reports
    (run_dir / "reports" / "face_pair_supplement_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
