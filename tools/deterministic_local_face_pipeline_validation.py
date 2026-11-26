"""Deterministic, local-only validation of the real candidate-generation -> image-resolution ->
face-scoring path, using real (previously, legitimately, read-only fetched) accused portrait
bytes attached to clearly-synthetic duplicate-person fixture rows.

Why this exists: a 1,500-person production-derived sample produced zero candidate pairs where
both sides had a usable portrait (see output/manual_review/fresh_face_validation_20261029_122740/).
That was traced to sample composition (no two of the 25 portrait-bearing sampled persons shared a
name/phone/relative-name key), not a candidate-generation defect, and separately to the then-blocked
production preflight (19 ``:split:`` person_id values). This script does not depend on either: it
builds its own deterministic local fixture so the real pipeline code has something to actually pair
and compare.

Runs ONLY against the local PostgreSQL test database (loopback-gated by dedup_pipeline.db). Never
connects to production. No person_id is invented to look like a real production id, and every
synthetic row is clearly labelled as such in this script and in the written report. No automatic
merge: this exercises scoring, not identity-linking.

Requires: DEDUP_LOCAL_PG_USER / DEDUP_LOCAL_PG_PASSWORD / DEDUP_LOCAL_PG_DATABASE in the
environment or .env, a running local PostgreSQL on loopback, and a working local face engine
(.face-venv with buffalo_l models) to actually execute face comparisons.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import psycopg2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dedup_pipeline.candidates.config import final_candidate_config  # noqa: E402
from dedup_pipeline.candidates.runner import RunOptions as CandOptions, run_candidate_generation  # noqa: E402
from dedup_pipeline.db import LOCAL_APPROVED_ENV, ConnectionSettings, connect_read_only  # noqa: E402
from dedup_pipeline.face_recognition.image_source import ManifestImageLoader  # noqa: E402
from dedup_pipeline.face_recognition.local_comparer import LocalFacePairComparer  # noqa: E402
from dedup_pipeline.face_recognition.local_config import LocalFaceConfig  # noqa: E402
from dedup_pipeline.image_resolution.file_server import HttpFetcher  # noqa: E402
from dedup_pipeline.image_resolution.resolver import ResolverConfig  # noqa: E402
from dedup_pipeline.image_resolution.runner import RunOptions as ImgOptions, run_image_resolution  # noqa: E402
from dedup_pipeline.scoring.config import ScoringConfig  # noqa: E402
from dedup_pipeline.scoring.runner import (  # noqa: E402
    CountingComparer, CountingFetcher, FaceBackend, ScoringOptions, run_scoring,
)

PRODUCTION_HOST = "192.168.103.106"

# Nine clearly-synthetic person rows. Prefix makes them unmistakable in any output. None of these
# ids, names, phones or relative names were read from production; only the portrait IMAGE BYTES
# (copied below from an earlier legitimate read-only extraction) are real accused photographs.
SYNTHETIC_PREFIX = "synface"
PERSONS: list[dict[str, Any]] = [
    # Pair 1: blocks on exact accused name.
    {"id": "synface01a", "name": "Ravi Teja Nalla", "phone": "9000011111", "relative": "Lakshman Rao", "image": True},
    {"id": "synface01b", "name": "Ravi Teja Nalla", "phone": "9000022222", "relative": "Ganga Bhavani", "image": True},
    # Pair 2: blocks on phone only (different names/relatives).
    {"id": "synface02a", "name": "Kotha Srinivas", "phone": "9000033333", "relative": "Padma", "image": True},
    {"id": "synface02b", "name": "Vemula Ganesh", "phone": "9000033333", "relative": "Rajamma", "image": True},
    # Pair 3: blocks on relative/father name only.
    {"id": "synface03a", "name": "Bontha Sai Kumar", "phone": "9000044444", "relative": "Narsing Rao", "image": True},
    {"id": "synface03b", "name": "Chintala Ajay", "phone": "9000055555", "relative": "Narsing Rao", "image": True},
    # Pair 4: blocks on exact accused name; 04b has NO media row at all (missing-image control).
    {"id": "synface04a", "name": "Peddapalli Manohar", "phone": "9000066666", "relative": "Shanthi", "image": True},
    {"id": "synface04b", "name": "Peddapalli Manohar", "phone": "9000077777", "relative": "Lalitha", "image": False},
    # Negative control: no shared name/phone/relative key with anyone else here. Both have portraits.
    {"id": "synface05a", "name": "Doddapaneni Vamsi", "phone": "9000088888", "relative": "Krishna Veni", "image": True},
    {"id": "synface05b", "name": "Oruganti Charan", "phone": "9000099999", "relative": "Sarojini", "image": True},
]
EXPECTED_BLOCKING_PAIRS = {
    ("synface01a", "synface01b"): "name_exact",
    ("synface02a", "synface02b"): "phone_exact",
    ("synface03a", "synface03b"): "relative_exact",
    ("synface04a", "synface04b"): "name_exact",
}
EXPECTED_NO_PAIR = {("synface05a", "synface05b")}

SOURCE_PORTRAIT_FILES_GLOBS = [
    ROOT / "output" / "manual_review" / "fresh_face_validation_20261029_075358" / "same_person_matches" / "images" / "same_person",
]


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


def _local_settings() -> ConnectionSettings:
    host = os.environ.get("DEDUP_LOCAL_PG_HOST", "127.0.0.1")
    if host not in {"127.0.0.1", "localhost", "::1"} or host == PRODUCTION_HOST:
        raise SystemExit(f"Refusing: host {host!r} is not loopback")
    missing = [n for n in ("DEDUP_LOCAL_PG_USER", "DEDUP_LOCAL_PG_PASSWORD", "DEDUP_LOCAL_PG_DATABASE") if not os.environ.get(n)]
    if missing:
        raise SystemExit("Missing local PostgreSQL credentials: " + ", ".join(missing))
    os.environ[LOCAL_APPROVED_ENV] = os.environ["DEDUP_LOCAL_PG_DATABASE"]
    return ConnectionSettings(
        host=host, port=int(os.environ.get("DEDUP_LOCAL_PG_PORT", "5432")),
        database=os.environ["DEDUP_LOCAL_PG_DATABASE"], user=os.environ["DEDUP_LOCAL_PG_USER"],
        password=os.environ["DEDUP_LOCAL_PG_PASSWORD"],
    )


def _assert_loopback(conn) -> None:
    cur = conn.cursor()
    cur.execute("SELECT COALESCE(inet_server_addr()::text, 'local')")
    address = str(cur.fetchone()[0])
    cur.close()
    if address != "local" and not address.startswith(("127.0.0.1", "::1")):
        raise SystemExit(f"Refusing: server address {address!r} is not loopback")


def collect_source_portraits(n: int) -> list[Path]:
    found: list[Path] = []
    for folder in SOURCE_PORTRAIT_FILES_GLOBS:
        if folder.is_dir():
            found.extend(sorted(folder.glob("*.jpg")))
    if len(found) < n:
        raise SystemExit(
            f"Need {n} distinct source portrait files for the fixture; found {len(found)} under "
            f"{SOURCE_PORTRAIT_FILES_GLOBS}. Re-run an earlier validation step that fetches real "
            "accused portraits (read-only) before this script."
        )
    return found[:n]


def install_fixture(conn, files_root: Path) -> dict[str, Any]:
    """Add media_unified if absent (schema-additive only) and insert the 9 synthetic persons.

    Deletes only rows with the synface prefix first, so a re-run is idempotent and nothing
    belonging to the pre-existing local parity fixture is touched.
    """
    cur = conn.cursor()
    cur.execute(
        "CREATE TABLE IF NOT EXISTS public.media_unified ("
        "media_id character varying(100) PRIMARY KEY, "
        "parent_entity_type character varying(20) NOT NULL, "
        "parent_entity_id character varying(100) NOT NULL, "
        "attachment_category character varying(50), "
        "availability_status character varying(30), "
        "resolved_relative_path text, "
        "source_local_path text, "
        "original_attach_path text"
        ")"
    )
    cur.execute("DELETE FROM public.media_unified WHERE parent_entity_id LIKE %s", (SYNTHETIC_PREFIX + "%",))
    cur.execute("DELETE FROM public.person_enrichment WHERE person_id LIKE %s", (SYNTHETIC_PREFIX + "%",))
    cur.execute("DELETE FROM public.persons_unified WHERE person_id LIKE %s", (SYNTHETIC_PREFIX + "%",))

    needing_image = [p for p in PERSONS if p["image"]]
    portraits = collect_source_portraits(len(needing_image))
    files_root.mkdir(parents=True, exist_ok=True)
    image_map: dict[str, str] = {}
    for person, source in zip(needing_image, portraits):
        filename = f"{person['id']}.jpg"
        shutil.copyfile(source, files_root / filename)
        image_map[person["id"]] = filename

    for person in PERSONS:
        cur.execute(
            "INSERT INTO public.persons_unified "
            "(person_id, source_system, source_record_id, full_name, alias, relative_name, phone_number) "
            "VALUES (%s, 'V2', %s, %s, NULL, %s, %s)",
            (person["id"], person["id"], person["name"], person["relative"], person["phone"]),
        )
        cur.execute(
            "INSERT INTO public.person_enrichment (person_id, cleaned_full_name, cleaned_alias, cleaned_relative_name) "
            "VALUES (%s, NULL, NULL, NULL)",
            (person["id"],),
        )
        if person["image"]:
            cur.execute(
                "INSERT INTO public.media_unified "
                "(media_id, parent_entity_type, parent_entity_id, attachment_category, availability_status, "
                "resolved_relative_path, source_local_path, original_attach_path) "
                "VALUES (%s, 'person', %s, 'person/MEDIA', 'VERIFIED_ACCESSIBLE', %s, NULL, NULL)",
                (f"{person['id']}_m1", person["id"], image_map[person["id"]]),
            )
    conn.commit()
    cur.close()
    return {"persons_inserted": len(PERSONS), "media_rows_inserted": len(needing_image), "image_files": image_map}


def remove_fixture(conn) -> None:
    """Undo: delete only the synface rows this script added. Leaves the parity fixture untouched."""
    cur = conn.cursor()
    cur.execute("DELETE FROM public.media_unified WHERE parent_entity_id LIKE %s", (SYNTHETIC_PREFIX + "%",))
    cur.execute("DELETE FROM public.person_enrichment WHERE person_id LIKE %s", (SYNTHETIC_PREFIX + "%",))
    cur.execute("DELETE FROM public.persons_unified WHERE person_id LIKE %s", (SYNTHETIC_PREFIX + "%",))
    conn.commit()
    cur.close()


def run_validation(run_dir: Path, keep_fixture: bool) -> dict[str, Any]:
    _load_dotenv()
    settings = _local_settings()
    files_root = run_dir / "local_files"

    admin = psycopg2.connect(host=settings.host, port=settings.port, dbname=settings.database,
                              user=settings.user, password=settings.password, connect_timeout=10,
                              application_name="dedup_det_face_fixture")
    _assert_loopback(admin)
    fixture_info = install_fixture(admin, files_root)
    admin.close()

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

    try:
        # ---- 1. image resolution (real resolver + real media classifier, local DB, local HTTP server)
        img_dir = run_dir / "image_resolution"
        resolver_config = ResolverConfig(base_url=base_url)
        with connect_read_only(settings, "det_face_val_imgres") as conn:
            img_summary = run_image_resolution(
                conn, resolver_config, ImgOptions(img_dir, fresh=True), HttpFetcher(timeout=10.0, retries=0),
            )

        # ---- 2. candidate generation (real blocking SQL/Python, final profile, local DB)
        cand_dir = run_dir / "candidates"
        cand_config = final_candidate_config()
        with connect_read_only(settings, "det_face_val_candidates") as conn:
            cand_summary = run_candidate_generation(
                conn, cand_config, CandOptions(cand_dir, image_dir=img_dir, fresh=True),
            )

        # ---- 3. scoring (real score-final + real buffalo_l via LocalFacePairComparer)
        comparer = LocalFacePairComparer(LocalFaceConfig(provider="cpu"))
        comparer.preflight()
        comparer.verify()
        score_config = ScoringConfig.from_dict({
            "rule_version": "score-final",
            "reference_date": datetime.now(timezone.utc).date().isoformat(),
        })
        assert score_config.face_pass_threshold == 0.90
        fetcher = CountingFetcher(HttpFetcher(timeout=10.0, retries=0))
        counted = CountingComparer(comparer)
        loader = ManifestImageLoader(resolver_config, fetcher)
        backend = FaceBackend(
            counted, loader, verify=comparer.verify, comparer_counter=counted, fetch_counter=fetcher,
            signature_fields=comparer.signature_fields, engine_info=comparer.describe,
        )
        score_dir = run_dir / "scoring"
        with connect_read_only(settings, "det_face_val_scoring") as conn:
            score_summary = run_scoring(
                conn, score_config, ScoringOptions(cand_dir, img_dir, score_dir, "deterministic_fixture", resume=False),
                backend,
            )
    finally:
        httpd.shutdown()
        if not keep_fixture:
            admin2 = psycopg2.connect(host=settings.host, port=settings.port, dbname=settings.database,
                                       user=settings.user, password=settings.password, connect_timeout=10,
                                       application_name="dedup_det_face_fixture_cleanup")
            _assert_loopback(admin2)
            remove_fixture(admin2)
            admin2.close()

    return {
        "fixture": fixture_info,
        "image_resolution_summary": img_summary,
        "candidate_summary": cand_summary,
        "score_summary": score_summary,
        "expected_blocking_pairs": {f"{a}:{b}": rule for (a, b), rule in EXPECTED_BLOCKING_PAIRS.items()},
        "expected_no_pair": [list(pair) for pair in EXPECTED_NO_PAIR],
    }


def main() -> None:
    run_dir = ROOT / "output" / "manual_review" / f"deterministic_local_face_validation_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    keep = "--keep-fixture" in sys.argv
    result = run_validation(run_dir, keep_fixture=keep)
    (run_dir / "orchestration_result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), **{k: result[k] for k in ("expected_blocking_pairs", "expected_no_pair")}}, indent=2))


if __name__ == "__main__":
    main()
