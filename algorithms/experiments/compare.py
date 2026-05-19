#!/usr/bin/env python3
"""Compare results across methods.

Usage:
    python experiments/compare.py results/compare_5t/ltn results/compare_5t/baselines/dense_sgd results/compare_5t/baselines/ewc
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load_result(result_dir: Path) -> dict:
    metrics_path = result_dir / "metrics.json"
    info_path = result_dir / "run_info.json"

    with open(metrics_path) as f:
        metrics = json.load(f)

    name = result_dir.name
    elapsed = None
    if info_path.exists():
        with open(info_path) as f:
            info = json.load(f)
            name = info.get("method", name)
            elapsed = info.get("elapsed_seconds")

    return {
        "name": name,
        "avg_accuracy": metrics["average_accuracy"],
        "backward_transfer": metrics["backward_transfer"],
        "elapsed": elapsed,
        "num_tasks": metrics["num_tasks"],
        "accuracy_matrix": metrics["accuracy_matrix"],
        "flops_log": metrics.get("flops_log"),
    }


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    results = []
    for path in sys.argv[1:]:
        p = Path(path)
        if not (p / "metrics.json").exists():
            print(f"Warning: {p}/metrics.json not found, skipping")
            continue
        results.append(load_result(p))

    if not results:
        print("No results found.")
        sys.exit(1)

    # Summary table
    print(f"\n{'='*70}")
    print("COMPARISON")
    print(f"{'='*70}")

    header = f"{'Method':<15} {'Avg Acc':>10} {'BWT':>10} {'FLOPs':>12} {'Time':>10}"
    print(header)
    print("-" * 70)

    for r in sorted(results, key=lambda x: x["avg_accuracy"], reverse=True):
        flops_str = "—"
        if r["flops_log"]:
            flops_str = f"{r['flops_log'][-1]['sparse_ratio']:.4f}"

        time_str = f"{r['elapsed']:.1f}s" if r["elapsed"] else "—"
        print(
            f"{r['name']:<15} {r['avg_accuracy']:>10.4f} "
            f"{r['backward_transfer']:>+10.4f} {flops_str:>12} {time_str:>10}"
        )

    # Per-task final accuracy
    print(f"\n{'='*70}")
    print("Final accuracy per task")
    print(f"{'='*70}")

    num_tasks = results[0]["num_tasks"]
    header = f"{'Method':<15}" + "".join(f"{'T'+str(i):>8}" for i in range(num_tasks))
    print(header)
    print("-" * (15 + 8 * num_tasks))

    for r in results:
        last_row = r["accuracy_matrix"][-1]
        row_str = "".join(f"{last_row[j]:>8.3f}" for j in range(num_tasks))
        print(f"{r['name']:<15}{row_str}")


if __name__ == "__main__":
    main()
