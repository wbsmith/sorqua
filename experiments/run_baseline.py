#!/usr/bin/env python3
"""Run a continual learning baseline on a sequential task stream.

Usage:
    python experiments/run_baseline.py --method dense_sgd --dataset permuted_mnist
    python experiments/run_baseline.py --method ewc --dataset split_cifar100
    python experiments/run_baseline.py --method all --dataset permuted_mnist
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.common import evaluate
from baselines.dense_sgd import DenseSGDTrainer
from baselines.ewc import EWCTrainer
from baselines.ltn_ewc import LTNEWCTrainer
from data.loaders import PermutedMNIST, SplitCIFAR100
from metrics.continual import ContinualMetrics

METHODS = {
    "dense_sgd": "Dense SGD (no mitigation)",
    "ewc": "Online EWC",
    "ltn_ewc": "LTN + EWC (hybrid)",
}


def create_trainer(method: str, layer_sizes: list[int], cfg: dict):
    lr = cfg["training"]["lr"]
    act = cfg["network"]["activation"]
    seed = cfg["training"]["seed"]
    if method == "dense_sgd":
        return DenseSGDTrainer(layer_sizes, lr=lr, activation=act)
    elif method == "ewc":
        ewc_lambda = cfg.get("ewc", {}).get("lambda", 400.0)
        return EWCTrainer(layer_sizes, lr=lr, ewc_lambda=ewc_lambda, activation=act)
    elif method == "ltn_ewc":
        ewc_lambda = cfg.get("ewc", {}).get("lambda", 400.0)
        ltn_cfg = cfg.get("ltn", {})
        return LTNEWCTrainer(
            layer_sizes, lr=lr, ewc_lambda=ewc_lambda, activation=act,
            delta_mode=cfg.get("ltn_ewc", {}).get("delta_mode", "centroid_sup"),
            tau_act=ltn_cfg.get("tau_act", 0.1),
            lambda_decay=ltn_cfg.get("lambda_decay", 0.9),
            threshold=ltn_cfg.get("threshold", 0.5),
            initial_sparsity=ltn_cfg.get("initial_sparsity", 0.02),
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown method: {method}")


def run_one(method: str, cfg: dict, args) -> dict:
    device = torch.device(args.device)
    seed = cfg["training"]["seed"]
    torch.manual_seed(seed)

    batch_size = cfg["training"]["batch_size"]
    if args.dataset == "split_cifar100":
        num_tasks = args.tasks or 20
        stream = SplitCIFAR100(batch_size=batch_size, num_tasks=num_tasks)
        layer_sizes = cfg["network"]["cifar100"]
        num_classes = 100
    else:
        num_tasks = args.tasks or 10
        stream = PermutedMNIST(batch_size=batch_size, num_tasks=num_tasks, seed=seed)
        layer_sizes = cfg["network"]["mnist"]
        num_classes = 10

    epochs = args.epochs or cfg["training"]["epochs_per_task"]

    trainer = create_trainer(method, layer_sizes, cfg)
    metrics = ContinualMetrics(num_tasks)

    test_loaders = []
    task_classes = []
    t0 = time.time()

    for task in stream:
        test_loaders.append(task.test_loader)
        task_classes.append(task.classes)

        print(f"\n{'='*50}")
        print(f"Task {task.task_id}  classes={task.classes}")
        print(f"{'='*50}")

        trainer.train_task(task.train_loader, task.task_id, epochs, device)

        for eid in range(task.task_id + 1):
            acc = evaluate(
                trainer.model, test_loaders[eid], task_classes[eid],
                device, num_classes,
            )
            metrics.record(task.task_id, eid, acc)

        accs = [f"{metrics.acc_matrix[task.task_id][j]:.3f}" for j in range(task.task_id + 1)]
        print(f"  Accuracies: {accs}")
        print(f"  Avg accuracy: {metrics.average_accuracy(task.task_id):.4f}")

        if hasattr(trainer.model, "get_layer_stats"):
            flops = metrics.log_flops(trainer.model)
            print(f"  FLOPs ratio: {flops['sparse_ratio']:.4f}")

    elapsed = time.time() - t0

    print(f"\n{'='*60}")
    print(f"[{method}] Completed in {elapsed:.1f}s\n")
    print(metrics.summary())

    out_dir = Path(args.output) / method
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.save(out_dir / "metrics.json")

    run_info = {
        "method": method,
        "description": METHODS[method],
        "dataset": args.dataset,
        "elapsed_seconds": elapsed,
        "num_tasks": num_tasks,
        "epochs_per_task": epochs,
    }
    with open(out_dir / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)

    return {
        "method": method,
        "avg_accuracy": metrics.average_accuracy(),
        "backward_transfer": metrics.backward_transfer(),
        "elapsed": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=list(METHODS) + ["all"], default="all")
    parser.add_argument("--dataset", choices=["split_cifar100", "permuted_mnist"],
                        default="permuted_mnist")
    parser.add_argument("--config", default="configs/baselines.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="results/baselines")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--tasks", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    methods = list(METHODS) if args.method == "all" else [args.method]
    results = []

    for method in methods:
        print(f"\n{'#'*60}")
        print(f"# Method: {METHODS[method]}")
        print(f"{'#'*60}")
        results.append(run_one(method, cfg, args))

    if len(results) > 1:
        print(f"\n{'='*60}")
        print("COMPARISON")
        print(f"{'='*60}")
        print(f"{'Method':<15} {'Avg Acc':>10} {'BWT':>10} {'Time':>10}")
        print("-" * 50)
        for r in results:
            print(f"{r['method']:<15} {r['avg_accuracy']:>10.4f} {r['backward_transfer']:>+10.4f} {r['elapsed']:>9.1f}s")


if __name__ == "__main__":
    main()
