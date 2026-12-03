"""Entry point for the master node.

Usage:
    python master.py
"""

from pathlib import Path

from distributed.config import load_master_config
from distributed.master import run_master
from ocr_pipeline.accuracy import LABELS_NAME, format_accuracy, load_labels, score

OUTPUT_CSV = Path("outputs") / "ocr_results.csv"


def main() -> int:
    config_path = "master_config.txt"
    config = load_master_config(config_path)

    print("=== Distributed OCR: master ===")
    print(f"images: {config.image_dir}")
    print(f"port:   {config.port}")

    elapsed = run_master(config, OUTPUT_CSV)

    print(f"all images done in {elapsed:.3f} s")
    print(f"output: {OUTPUT_CSV.resolve()}")

    # results
    labels_path = config.image_dir / LABELS_NAME
    if labels_path.is_file():
        print(format_accuracy(score(OUTPUT_CSV, load_labels(labels_path))))
    else:
        print(f"accuracy: skipped ({labels_path} not found)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
