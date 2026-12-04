"""Benchmark the distributed pipeline across different number of worker nodes.

speedup S = T1 / Tn 
efficiency E = S / n
pick the optimal configuration.

"""
"""Speedup and efficiency for the distributed OCR pipeline.

Usage:
    python scripts/benchmark_distributed.py 1=5.12,5.08,5.20 2=2.81,2.77,2.90

Each argument is NODES=T,T,... where each T is the number of seconds in the
master's "all images done in X s" line, one per run.

    speedup    S = T1 / Tn   (T1 = mean time with 1 worker node)
    efficiency E = S / n
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse(specs: list[str]) -> dict[int, list[float]]:
    runs: dict[int, list[float]] = {}
    for spec in specs:
        nodes, _, times = spec.partition("=")
        values = [float(t) for t in times.split(",") if t.strip()]
        if not nodes.isdigit() or not values:
            raise ValueError(f"expected NODES=T1,T2,... but got {spec!r}")
        runs[int(nodes)] = values
    if 1 not in runs:
        raise ValueError("need a 1-node entry (1=...) as the baseline")
    return runs


def summarize(runs: dict[int, list[float]]) -> list[dict]:
    baseline = statistics.mean(runs[1])
    rows = []
    for nodes in sorted(runs):
        times = runs[nodes]
        mean = statistics.mean(times)
        speedup = baseline / mean
        rows.append(
            {
                "nodes": nodes,
                "runs": len(times),
                "mean_s": round(mean, 3),
                "stdev_s": round(statistics.stdev(times), 3) if len(times) > 1 else 0.0,
                "speedup": round(speedup, 2),
                "efficiency": round(speedup / nodes, 2),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("runs", nargs="+", metavar="NODES=T,T,...")
    parser.add_argument("--output-dir", default=str(ROOT / "benchmarks"))
    args = parser.parse_args(argv)

    try:
        rows = summarize(parse(args.runs))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    folder = Path(args.output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / "benchmark_distributed.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("| Nodes | Runs | Mean time (s) | Std dev (s) | Speedup S | Efficiency E |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {row['nodes']} | {row['runs']} | {row['mean_s']:.3f} | {row['stdev_s']:.3f} "
            f"| {row['speedup']:.2f}x | {row['efficiency']:.2f} |"
        )
    best = max(rows, key=lambda row: row["speedup"])
    print(f"\nfastest: {best['nodes']} node(s), S={best['speedup']:.2f}, E={best['efficiency']:.2f}")
    print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
