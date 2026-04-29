#!/usr/bin/env python3
"""P0 Sweep: LTN+EWC across λ × δ × ρ.

Runs 24 configurations and produces a comparison table sorted by avg accuracy.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.common import evaluate
from baselines.ltn_ewc import LTNEWCTrainer
from data.loaders import PermutedMNIST
from metrics.continual import ContinualMetrics

SWEEP = {
    "ewc_lambda": [100, 400, 1000, 4000],
    "delta_mode": ["loss_proxy", "centroid_sup"],
    "initial_sparsity": [0.02, 0.05, 0.10],
}

FIXED = {
    "layer_sizes": [784, 400, 400, 10],
    "lr": 1e-3,
    "activation": "relu",
    "tau_act": 0.1,
    "lambda_decay": 0.9,
    "threshold": 0.5,
    "seed": 42,
    "num_tasks": 5,
    "epochs": 3,
    "batch_size": 64,
}


def run_config(ewc_lambda, delta_mode, initial_sparsity, output_dir, device):
    torch.manual_seed(FIXED["seed"])

    stream = PermutedMNIST(
        batch_size=FIXED["batch_size"],
        num_tasks=FIXED["num_tasks"],
        seed=FIXED["seed"],
    )

    trainer = LTNEWCTrainer(
        FIXED["layer_sizes"],
        lr=FIXED["lr"],
        ewc_lambda=ewc_lambda,
        activation=FIXED["activation"],
        delta_mode=delta_mode,
        tau_act=FIXED["tau_act"],
        lambda_decay=FIXED["lambda_decay"],
        threshold=FIXED["threshold"],
        initial_sparsity=initial_sparsity,
        seed=FIXED["seed"],
    )

    metrics = ContinualMetrics(FIXED["num_tasks"])
    num_classes = 10
    test_loaders = []
    task_classes = []
    t0 = time.time()

    for task in stream:
        test_loaders.append(task.test_loader)
        task_classes.append(task.classes)

        trainer.train_task(
            task.train_loader, task.task_id, FIXED["epochs"], device
        )

        for eid in range(task.task_id + 1):
            acc = evaluate(
                trainer.model, test_loaders[eid], task_classes[eid],
                device, num_classes,
            )
            metrics.record(task.task_id, eid, acc)

        metrics.log_flops(trainer.model)

    elapsed = time.time() - t0

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.save(output_dir / "metrics.json")

    run_info = {
        "method": "ltn_ewc",
        "ewc_lambda": ewc_lambda,
        "delta_mode": delta_mode,
        "initial_sparsity": initial_sparsity,
        "elapsed_seconds": elapsed,
        "avg_accuracy": metrics.average_accuracy(),
        "backward_transfer": metrics.backward_transfer(),
        "flops_ratio": metrics.flops_log[-1]["sparse_ratio"] if metrics.flops_log else None,
    }
    with open(output_dir / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)

    return run_info


def main():
    device = torch.device("cpu")
    base_dir = Path("results/p0_sweep")

    configs = list(itertools.product(
        SWEEP["ewc_lambda"],
        SWEEP["delta_mode"],
        SWEEP["initial_sparsity"],
    ))

    print(f"P0 Sweep: {len(configs)} configurations")
    print(f"{'='*80}\n")

    results = []
    for i, (lam, delta, rho) in enumerate(configs):
        tag = f"lam{lam}_d{delta}_rho{rho}"
        print(f"[{i+1}/{len(configs)}] λ={lam}  δ={delta}  ρ={rho}")

        info = run_config(lam, delta, rho, base_dir / tag, device)
        results.append(info)

        print(
            f"  → acc={info['avg_accuracy']:.4f}  "
            f"bwt={info['backward_transfer']:+.4f}  "
            f"flops={info['flops_ratio']:.4f}  "
            f"time={info['elapsed_seconds']:.1f}s\n"
        )

    # EWC baseline for comparison
    ewc_acc = 0.9434
    ewc_bwt = -0.0341

    results.sort(key=lambda r: r["avg_accuracy"], reverse=True)

    print(f"\n{'='*80}")
    print("P0 SWEEP RESULTS (sorted by avg accuracy)")
    print(f"{'='*80}")
    print(f"EWC baseline: acc={ewc_acc:.4f}  bwt={ewc_bwt:+.4f}  flops=1.00")
    print(f"Success criterion: within 2% of EWC ({ewc_acc - 0.02:.4f}) at ≤0.35 FLOPs")
    print(f"{'='*80}")
    print(f"{'λ':>6} {'δ mode':<14} {'ρ':>6} {'Acc':>8} {'gap':>7} {'BWT':>8} {'FLOPs':>7} {'Time':>7}")
    print("-" * 80)

    for r in results:
        gap = r["avg_accuracy"] - ewc_acc
        marker = " ✓" if gap >= -0.02 and r["flops_ratio"] <= 0.35 else ""
        print(
            f"{r['ewc_lambda']:>6} {r['delta_mode']:<14} {r['initial_sparsity']:>6.2f} "
            f"{r['avg_accuracy']:>8.4f} {gap:>+7.4f} {r['backward_transfer']:>+8.4f} "
            f"{r['flops_ratio']:>7.4f} {r['elapsed_seconds']:>6.1f}s{marker}"
        )

    # Save summary
    summary = {
        "ewc_baseline": {"avg_accuracy": ewc_acc, "backward_transfer": ewc_bwt},
        "results": results,
        "best": results[0],
        "meets_criterion": any(
            r["avg_accuracy"] >= ewc_acc - 0.02 and r["flops_ratio"] <= 0.35
            for r in results
        ),
    }
    with open(base_dir / "sweep_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest: λ={results[0]['ewc_lambda']} δ={results[0]['delta_mode']} "
          f"ρ={results[0]['initial_sparsity']} → {results[0]['avg_accuracy']:.4f}")
    print(f"Criterion met: {summary['meets_criterion']}")
    print(f"\nAll results saved to {base_dir}/")


if __name__ == "__main__":
    main()
