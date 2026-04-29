#!/usr/bin/env python3
"""Experiment 1a: Binary LTN with centroid heuristic δ.

Two variants:
  --mode supervised    δ = ||h - μ_y|| / max inter-centroid dist (uses label)
  --mode unsupervised  δ = min_c ||h - μ_c|| / max inter-centroid dist (label-free)

The supervised variant is the upper bound on centroid quality.
The unsupervised variant is the fair comparison to the full memory module.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders import PermutedMNIST, SplitCIFAR100
from ltn import LTNNetwork, MaskedOptimizer
from ltn.memory.centroid import CentroidTracker
from metrics.continual import ContinualMetrics


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def train_task(
    net: LTNNetwork,
    opt: MaskedOptimizer,
    tracker: CentroidTracker,
    train_loader,
    epochs: int,
    device: torch.device,
    supervised: bool,
):
    net.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_delta = 0.0
        n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()

            h = net.forward_features(x)
            out = net.forward_head(h)
            loss = F.cross_entropy(out, y)

            if supervised:
                delta = tracker.delta_supervised(h, y)
            else:
                delta = tracker.delta_unsupervised(h)

            tracker.update(h, y)
            net.update_recruitment(delta)

            loss.backward()
            opt.step()

            epoch_loss += loss.item()
            epoch_delta += delta
            n += 1

        print(f"    epoch {epoch + 1}/{epochs}  loss={epoch_loss / n:.4f}  δ={epoch_delta / n:.3f}")


@torch.no_grad()
def evaluate(
    net: LTNNetwork,
    test_loader,
    classes: list[int],
    device: torch.device,
    num_total_classes: int,
) -> float:
    net.eval()
    correct = total = 0
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        out = net(x)
        mask = torch.full((num_total_classes,), float("-inf"), device=device)
        mask[classes] = 0.0
        pred = (out + mask).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / total if total else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["supervised", "unsupervised"],
                        default="unsupervised")
    parser.add_argument("--dataset", choices=["split_cifar100", "permuted_mnist"],
                        default="permuted_mnist")
    parser.add_argument("--config", default="configs/exp1a.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--tasks", type=int, default=None)
    args = parser.parse_args()

    if args.output is None:
        args.output = f"results/exp1a_{args.mode}"

    cfg = load_config(args.config)
    device = torch.device(args.device)
    torch.manual_seed(cfg["training"]["seed"])

    batch_size = cfg["training"]["batch_size"]
    if args.dataset == "split_cifar100":
        num_tasks = args.tasks or 20
        stream = SplitCIFAR100(batch_size=batch_size, num_tasks=num_tasks)
        layer_sizes = cfg["network"]["cifar100"]
        num_classes = 100
    else:
        num_tasks = args.tasks or 10
        stream = PermutedMNIST(
            batch_size=batch_size, num_tasks=num_tasks,
            seed=cfg["training"]["seed"],
        )
        layer_sizes = cfg["network"]["mnist"]
        num_classes = 10

    epochs = args.epochs or cfg["training"]["epochs_per_task"]
    supervised = args.mode == "supervised"

    ltn_cfg = cfg["ltn"]
    net = LTNNetwork(
        layer_sizes,
        activation=cfg["network"]["activation"],
        tau_act=ltn_cfg["tau_act"],
        lambda_decay=ltn_cfg["lambda_decay"],
        threshold=ltn_cfg["threshold"],
        initial_sparsity=ltn_cfg.get("initial_sparsity", 0.02),
        seed=cfg["training"]["seed"],
    ).to(device)

    opt = MaskedOptimizer(
        torch.optim.Adam(net.parameters(), lr=cfg["training"]["lr"]),
        net,
    )

    penultimate_dim = layer_sizes[-2]
    tracker = CentroidTracker(
        dim=penultimate_dim,
        num_classes=num_classes,
        momentum=cfg.get("centroid", {}).get("momentum", 0.99),
    ).to(device)

    metrics = ContinualMetrics(num_tasks)
    test_loaders = []
    task_classes = []
    t0 = time.time()

    for task in stream:
        test_loaders.append(task.test_loader)
        task_classes.append(task.classes)

        print(f"\n{'='*50}")
        print(f"Task {task.task_id}  classes={task.classes}  mode={args.mode}")
        print(f"{'='*50}")

        train_task(net, opt, tracker, task.train_loader, epochs, device, supervised)

        for eid in range(task.task_id + 1):
            acc = evaluate(net, test_loaders[eid], task_classes[eid], device, num_classes)
            metrics.record(task.task_id, eid, acc)

        stats = net.get_layer_stats()
        metrics.log_recruitment(stats)
        flops = metrics.log_flops(net)

        accs = [f"{metrics.acc_matrix[task.task_id][j]:.3f}" for j in range(task.task_id + 1)]
        print(f"  Accuracies: {accs}")
        print(f"  Avg accuracy: {metrics.average_accuracy(task.task_id):.4f}")
        for s in stats:
            print(f"  Layer {s['layer']}: {s['recruited_frac']*100:.1f}% recruited")
        print(f"  FLOPs ratio: {flops['sparse_ratio']:.4f}")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Completed in {elapsed:.1f}s\n")
    print(metrics.summary())

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.save(out_dir / "metrics.json")
    torch.save(net.state_dict(), out_dir / "model.pt")

    run_info = {
        "method": f"ltn_centroid_{args.mode}",
        "dataset": args.dataset,
        "config": cfg,
        "mode": args.mode,
        "elapsed_seconds": elapsed,
        "num_tasks": num_tasks,
    }
    with open(out_dir / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)

    print(f"\nResults saved to {out_dir}/")


if __name__ == "__main__":
    main()
