"""Archive prior manual-review run, create a fresh evidence directory, orchestrate validation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "output" / "manual_review"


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


def main() -> int:
    _load_dotenv()
    MANUAL.mkdir(parents=True, exist_ok=True)
    stamp = _utc()
    run_dir = MANUAL / f"fresh_face_validation_{stamp}"
    archive = run_dir / "_archive"
    archive.mkdir(parents=True, exist_ok=True)

    inventory = []
    for child in list(MANUAL.iterdir()):
        if child.resolve() == run_dir.resolve():
            continue
        if child.name.startswith("fresh_face_validation_") or child.name in {
            "scenario1_photo_available", "scenario2_photo_unavailable",
            "media_classification_phase1", "phase1_validation", "e2e_phase1_validation",
        }:
            dest = archive / child.name
            if dest.exists():
                dest = archive / f"{child.name}_{stamp}"
            shutil.move(str(child), str(dest))
            inventory.append({"moved": child.name, "to": str(dest.relative_to(run_dir)).replace("\\", "/")})
    (run_dir / "reports").mkdir(parents=True, exist_ok=True)
    (run_dir / "reports" / "cleanup_inventory.json").write_text(
        json.dumps({"archived": inventory, "run_dir": str(run_dir)}, indent=2), encoding="utf-8",
    )

    for name in ("extraction", "image_resolution", "candidates", "scoring", "no_photo_cases", "tests", "reports"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)

    face_py = ROOT / ".face-venv" / "Scripts" / "python.exe"
    if not face_py.is_file():
        face_py = ROOT / ".face-venv" / "bin" / "python"
    orch_py = str(face_py if face_py.is_file() else sys.executable)
    print("RUN_DIR", run_dir)
    print("ORCH_PYTHON", orch_py)
    orch = subprocess.run(
        [orch_py, str(ROOT / "tools" / "fresh_face_validation_orchestrate.py"),
         "--run-dir", str(run_dir), "--limit-persons", "1500"],
        cwd=str(ROOT),
    )
    if orch.returncode != 0:
        return orch.returncode

    # Supplemental face pairs when blocking yields few portrait-portrait comparisons.
    supp = ROOT / "tools" / "fresh_face_validation_face_pairs.py"
    if supp.is_file():
        subprocess.run([orch_py, str(supp), str(run_dir)], cwd=str(ROOT), check=False)

    # Regression suite (base interpreter; face stack not required)
    tests_dir = run_dir / "tests"
    result = subprocess.run(
        [sys.executable, "-m", "pytest",
         "tests/test_media_classifier.py", "tests/test_candidates.py",
         "tests/test_score_final.py", "tests/test_scoring_run.py",
         "tests/test_resolver.py", "tests/test_manifest_and_runs.py",
         "-q", "--tb=line"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    (tests_dir / "pytest_summary.txt").write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
    (tests_dir / "TEST_RESULTS.md").write_text(
        f"# Test results\n\nExit code: {result.returncode}\n\n```\n{result.stdout}\n```\n",
        encoding="utf-8",
    )

    # Write validation report
    subprocess.run(
        [sys.executable, str(ROOT / "tools" / "write_face_validation_report_v2.py"), str(run_dir)],
        cwd=str(ROOT),
        check=False,
    )
    print("COMPLETE", run_dir)
    return 0 if orch.returncode == 0 else orch.returncode


if __name__ == "__main__":
    raise SystemExit(main())
