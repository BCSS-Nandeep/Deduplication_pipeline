"""Serve local validation images and run score-final with the real face engine."""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dedup_pipeline.db import connect_read_only, load_connection_settings  # noqa: E402
from dedup_pipeline.face_recognition.image_source import ManifestImageLoader  # noqa: E402
from dedup_pipeline.face_recognition.local_comparer import LocalFacePairComparer  # noqa: E402
from dedup_pipeline.face_recognition.local_config import LocalFaceConfig  # noqa: E402
from dedup_pipeline.image_resolution.file_server import HttpFetcher  # noqa: E402
from dedup_pipeline.image_resolution.resolver import ResolverConfig  # noqa: E402
from dedup_pipeline.scoring.config import ScoringConfig  # noqa: E402
from dedup_pipeline.scoring.runner import CountingComparer, CountingFetcher, FaceBackend, ScoringOptions, run_scoring  # noqa: E402

VAL = ROOT / "output" / "manual_review" / "e2e_phase1_validation" / "face_validation"
FILES_ROOT = VAL / "files"


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        # path like /files/validation/local_face_same_a.jpg
        rel = self.path.split("?", 1)[0]
        if rel.startswith("/files/"):
            rel = rel[len("/files/") :]
        target = (FILES_ROOT / rel).resolve()
        if not str(target).startswith(str(FILES_ROOT.resolve())) or not target.is_file():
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


def _load_env() -> None:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, _, value = text.partition("=")
        key, value = key.strip(), value.strip().strip("\"'")
        if key.startswith("DEDUP_LOCAL_PG_"):
            os.environ.setdefault(key, value)
    os.environ["DEDUP_APPROVED_LOCAL_DATABASES"] = "dopams_dedup_test"
    os.environ["DEDUP_PG_HOST"] = os.environ.get("DEDUP_LOCAL_PG_HOST", "127.0.0.1")
    os.environ["DEDUP_PG_PORT"] = os.environ.get("DEDUP_LOCAL_PG_PORT", "5432")
    os.environ["DEDUP_PG_DATABASE"] = os.environ["DEDUP_LOCAL_PG_DATABASE"]
    os.environ["DEDUP_PG_USER"] = os.environ["DEDUP_LOCAL_PG_USER"]
    os.environ["DEDUP_PG_PASSWORD"] = os.environ["DEDUP_LOCAL_PG_PASSWORD"]


def main() -> int:
    _load_env()
    if not (VAL / "candidates" / "run_summary.json").is_file():
        raise SystemExit("validation dataset missing; run tools/build_local_face_validation_dataset.py first")

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{httpd.server_address[1]}/files/"
    print("local_file_server", base_url)

    comparer = LocalFacePairComparer(LocalFaceConfig(provider="cpu"))
    comparer.preflight()
    comparer.verify()
    print("face_engine", comparer.describe()["provider"], comparer.describe()["model"])

    config = ScoringConfig.from_dict({
        "rule_version": "score-final",
        "reference_date": "2026-10-29",
        "file_server_base_url": base_url,
    })
    assert config.face_pass_threshold == 0.90
    assert abs(config.weights["face"] - 0.25) < 1e-9

    fetcher = CountingFetcher(HttpFetcher(timeout=10.0, retries=0))
    counted = CountingComparer(comparer)
    loader = ManifestImageLoader(ResolverConfig(base_url=base_url), fetcher)
    backend = FaceBackend(
        counted, loader, verify=comparer.verify, comparer_counter=counted, fetch_counter=fetcher,
        signature_fields=comparer.signature_fields, engine_info=comparer.describe,
    )
    options = ScoringOptions(
        VAL / "candidates",
        VAL / "image_resolution",
        VAL / "scoring",
        "face_validation_run",
        resume=False,
    )
    settings = load_connection_settings()
    print("db", settings)
    with connect_read_only(settings, "dedup_local_face_validation_scoring") as conn:
        summary = run_scoring(conn, config, options, backend)
    httpd.shutdown()

    run_dir = VAL / "scoring" / "runs" / "face_validation_run"
    records = [
        json.loads(line)
        for line in (run_dir / "scored_candidates.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = {
        "status": summary["status"],
        "complete": summary["complete"],
        "scored": summary["candidates"]["scored"],
        "face_summary": summary.get("face"),
        "weights": summary["score"]["weights"],
        "face_pass_threshold": config.face_pass_threshold,
        "pairs": [],
    }
    for rec in records:
        face = rec.get("face") or {}
        field = (rec.get("fields") or {}).get("face") or {}
        report["pairs"].append({
            "candidate_id": rec["candidate_id"],
            "face_status": face.get("status"),
            "comparison_attempted": face.get("comparison_attempted"),
            "raw_cosine": face.get("raw_cosine"),
            "field_applicable": field.get("applicable"),
            "field_score": field.get("score"),
            "not_applicable_reason": field.get("not_applicable_reason"),
            "detail_status": (field.get("detail") or {}).get("status"),
            "mapped_score": (field.get("detail") or {}).get("mapped_score"),
            "pass_threshold": (field.get("detail") or {}).get("pass_threshold"),
        })
    (VAL / "face_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if summary.get("complete") else 3


if __name__ == "__main__":
    raise SystemExit(main())
