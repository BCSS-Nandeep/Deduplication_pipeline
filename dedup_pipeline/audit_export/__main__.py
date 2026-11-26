"""CLI: python -m dedup_pipeline.audit_export --scoring-run <dir> --image-manifest <path> [...]

Reads an already-produced ``dedup_pipeline.scoring`` run directory and image manifest from local
disk only. Makes no database connection (production or local) and performs no candidate generation
or scoring -- it only re-aggregates and formats results that already exist on disk.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .builder import build_audit_export


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring-run", type=Path, required=True,
                        help="a run directory under .../scoring/runs/<label>/ containing scored_candidates.jsonl")
    parser.add_argument("--image-manifest", type=Path, required=True,
                        help="path to the image_resolution image_manifest.jsonl used for that run")
    parser.add_argument("--local-images-root", type=Path, default=None,
                        help="directory holding the actual image bytes, keyed by each manifest entry's path_ref "
                             "(omit to build the workbooks without copying images)")
    parser.add_argument("--output", type=Path, default=Path("output/manual_review/dedup_audit"),
                        help="default: output/manual_review/dedup_audit")
    parser.add_argument("--limit-accused", type=int, default=None,
                        help="export at most this many accused folders (for a bounded/test run)")
    args = parser.parse_args()

    result = build_audit_export(
        scoring_run_dir=args.scoring_run, image_manifest_path=args.image_manifest, output_dir=args.output,
        local_images_root=args.local_images_root, limit_accused=args.limit_accused,
    )
    print(json.dumps(result.__dict__, indent=2, default=str))


if __name__ == "__main__":
    main()
