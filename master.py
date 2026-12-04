"""Entry point for the master node.

Usage:
    python master.py
"""

import argparse
import sys
from pathlib import Path

from distributed.config import load_master_config
from distributed.master import run_master
from ocr_pipeline.accuracy import LABELS_NAME, format_accuracy, load_labels, score

OUTPUT_CSV = Path("outputs") / "ocr_results.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description="Distributed OCR master node")
    parser.add_argument(
        "--wait-for",
        type=int,
        default=0,
        metavar="N",
        help="benchmarking: hand out no images until N worker processes have "
        "registered (nodes x n_workers); default 0 = start immediately",
    )
    args = parser.parse_args()

    config_path = "master_config.txt"
    config = load_master_config(config_path)

    print("=== Distributed OCR: master ===")
    print(f"images: {config.image_dir}")
    print(f"port:   {config.port}")

    summary = run_master(config, OUTPUT_CSV, wait_for=args.wait_for)

    if summary.complete:
        print(f"all images done in {summary.elapsed:.3f} s")
    else:
        print(
            f"run INCOMPLETE: {summary.done}/{summary.total} images "
            f"({summary.reason or 'stopped early'})",
            file=sys.stderr,
        )
    print(f"output: {OUTPUT_CSV.resolve()}")

    # results (for an incomplete run this scores only the rows that were written)
    labels_path = config.image_dir / LABELS_NAME
    if labels_path.is_file():
        print(format_accuracy(score(OUTPUT_CSV, load_labels(labels_path))))
    else:
        print(f"accuracy: skipped ({labels_path} not found)")
    return 0 if summary.complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
