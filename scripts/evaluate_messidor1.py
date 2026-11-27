"""CLI script to execute authentic unseen external evaluation on Messidor-1.

Usage:
    # Verify Messidor-1 directory structure and image/workbook matching without inference:
    .venv\\Scripts\\python.exe scripts\\evaluate_messidor1.py --messidor-dir C:\\path\\to\\messidor1 --dry-run

    # Run full locked ResNet50 external binary evaluation:
    .venv\\Scripts\\python.exe scripts\\evaluate_messidor1.py --messidor-dir C:\\path\\to\\messidor1 --output-dir external_eval_outputs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retiscan.config import BINARY_RESEARCH_THRESHOLD, DEFAULT_CHECKPOINT_PATH
from retiscan.external_eval import (
    index_messidor1_directory,
    run_messidor1_external_evaluation,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run locked external binary evaluation of RetiScan-AI on unseen Messidor-1 data."
    )
    parser.add_argument(
        "--messidor-dir",
        type=Path,
        required=True,
        help="Path to the official Messidor-1 directory containing images and annotation workbooks.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "external_eval_outputs",
        help="Directory where external metrics JSON and predictions CSV will be written.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Path to trained checkpoint (default: deploy/best_model.pt).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Inference device ('cpu' or 'cuda'). Defaults to auto-detect.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=BINARY_RESEARCH_THRESHOLD,
        help="Fixed research binary threshold (default: 0.50; do not tune on external test set).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only index and verify Messidor-1 images and annotations without running inference.",
    )
    args = parser.parse_args()

    if args.dry_run:
        idx = index_messidor1_directory(args.messidor_dir)
        print(
            json.dumps(
                {
                    "messidor_root": str(idx.root),
                    "images_indexed": idx.images_indexed,
                    "annotation_files": list(idx.annotation_files),
                    "annotation_rows": idx.annotation_rows,
                    "matched_pairs": len(idx.matched_records),
                },
                indent=2,
            )
        )
        return 0 if len(idx.matched_records) > 0 else 1

    metrics = run_messidor1_external_evaluation(
        messidor_root=args.messidor_dir,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        device=args.device,
        threshold=args.threshold,
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
