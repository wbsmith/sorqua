#!/usr/bin/env python3
"""Unified experiment runner with config overrides.

Supports all methods (dense_sgd, ewc, ltn, ltn_ewc, ltn_centroid, ltn_full)
with YAML config + JSON override mechanism for sweep integration.

Usage:
    python experiments/run_experiment.py --method ltn_ewc --config configs/baselines.yaml
    python experiments/run_experiment.py --method ltn_ewc --config configs/baselines.yaml \
        --override '{"ewc": {"lambda": 1000}, "ltn": {"initial_sparsity": 0.05}}'
    python experiments/run_experiment.py --method ltn_ewc --output_dir results/sweep/run1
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

from baselines.common import evaluate
from baselines.dense_sgd import DenseSGDTrainer
from baselines.ewc import EWCTrainer
from baselines.ltn_ewc import LTNEWCTrainer
from data.loaders import PermutedMNIST, SplitCIFAR100, SplitCIFAR100Conv, SplitCIFAR100ResNet
from ltn import LTNNetwork, MaskedOptimizer
from ltn.memory.centroid import CentroidTracker
from metrics.continual import ContinualMetrics


def deep_update(base: dict, override: dict) -> dict:
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def create_trainer(method: str, layer_sizes: list[int], cfg: dict):
    lr = cfg["training"]["lr"]
    act = cfg["network"]["activation"]
    seed = cfg["training"]["seed"]

    if method == "dense_sgd":
        return DenseSGDTrainer(layer_sizes, lr=lr, activation=act)

    elif method == "ewc":
        return EWCTrainer(
            layer_sizes, lr=lr,
            ewc_lambda=cfg.get("ewc", {}).get("lambda", 400.0),
            activation=act,
        )

    elif method == "ltn_ewc":
        ltn = cfg.get("ltn", {})
        ternary = cfg.get("ltn_ewc", {}).get("ternary", False)
        return LTNEWCTrainer(
            layer_sizes, lr=lr,
            ewc_lambda=cfg.get("ewc", {}).get("lambda", 400.0),
            activation=act,
            delta_mode=cfg.get("ltn_ewc", {}).get("delta_mode", "centroid_sup"),
            tau_act=ltn.get("tau_act", 0.1),
            lambda_decay=ltn.get("lambda_decay", 0.9),
            threshold=ltn.get("threshold", 0.5),
            initial_sparsity=ltn.get("initial_sparsity", 0.02),
            seed=seed,
            ternary=ternary,
            eta_s_plus=ltn.get("eta_s_plus", 0.001),
            eta_s_minus=ltn.get("eta_s_minus", 0.0001),
            epsilon=ltn.get("epsilon", 0.01),
            ternary_decay=ltn.get("ternary_decay", 0.99),
        )

    elif method == "ltn_resnet":
        from ltn.ternary import TernaryResNet18
        ltn = cfg.get("ltn", {})
        model = TernaryResNet18(
            num_classes=layer_sizes[-1] if layer_sizes else 100,
            eta_s_plus=ltn.get("eta_s_plus", 0.05),
            eta_s_minus=ltn.get("eta_s_minus", 0.0),
            epsilon=ltn.get("epsilon", 0.5),
            lambda_decay=ltn.get("ternary_decay", 0.99),
            tau_act=ltn.get("tau_act", 0.1),
            initial_sparsity=ltn.get("initial_sparsity", 0.05),
            seed=seed,
        )
        # Wrap in a simple trainer-like object
        class _ResNetEWCTrainer:
            def __init__(self, model, lr, ewc_lambda, delta_mode):
                self.model = model
                self.optimizer = MaskedOptimizer(
                    torch.optim.Adam(model.parameters(), lr=lr), model,
                )
                self.ewc_lambda = ewc_lambda
                self.delta_mode = delta_mode
                self._max_loss = math.log(100)
                self._fisher = {}
                self._star_params = {}
                # Sparse Fisher: only compute penalty on nonzero entries.
                # Silent weights have zero gradient → zero Fisher, so the
                # vast majority of 11M params can be skipped.
                self._fisher_mask = {}
                self._fisher_sparse = {}
                self.ternary = True
                self.centroid_tracker = None
                if delta_mode in ("centroid_sup", "centroid_unsup"):
                    from ltn.memory.centroid import CentroidTracker
                    self.centroid_tracker = CentroidTracker(512, 100)

            def train_task(self, train_loader, task_id, epochs, device):
                self.model.to(device)
                self.model.train()
                if self.centroid_tracker:
                    self.centroid_tracker.to(device)
                self.model.start_task_tracking()
                for epoch in range(epochs):
                    eloss = 0.0
                    edelta = 0.0
                    n = 0
                    for x, y in train_loader:
                        x, y = x.to(device), y.to(device)
                        self.optimizer.zero_grad()
                        if self.centroid_tracker:
                            h = self.model.forward_features(x)
                            out = self.model.forward_head(h)
                        else:
                            out = self.model(x)
                            h = None
                        task_loss = F.cross_entropy(out, y)
                        if self.delta_mode == "loss_proxy":
                            delta = min(task_loss.item() / self._max_loss, 1.0)
                        elif self.delta_mode == "centroid_sup":
                            delta = self.centroid_tracker.delta_supervised(h, y)
                            self.centroid_tracker.update(h, y)
                        else:
                            delta = self.centroid_tracker.delta_unsupervised(h)
                            self.centroid_tracker.update(h, y)
                        self.model.update_recruitment(delta)
                        ewc_pen = self._ewc_penalty()
                        (task_loss + ewc_pen).backward()
                        self.optimizer.step()
                        eloss += task_loss.item()
                        edelta += delta
                        n += 1
                    stats = self.model.get_layer_stats()
                    total_c = sum(s["committed"] for s in stats)
                    total_w = sum(s["total"] for s in stats)
                    print(f"    epoch {epoch+1}/{epochs}  loss={eloss/n:.4f}  "
                          f"δ={edelta/n:.3f}  committed={total_c}/{total_w} "
                          f"({100*total_c/total_w:.1f}%)")
                self.model.end_task_tracking()
                self._update_fisher(train_loader, device)

            def _ewc_penalty(self):
                if not self._fisher_sparse:
                    return torch.tensor(0.0)
                dev = next(self.model.parameters()).device
                penalty = torch.tensor(0.0, device=dev)
                for n, p in self.model.named_parameters():
                    if n in self._fisher_sparse:
                        mask = self._fisher_mask[n]
                        # Only index into nonzero Fisher entries — skips
                        # the ~85-95% of weights that are silent and have
                        # zero Fisher by construction.
                        penalty = penalty + (
                            self._fisher_sparse[n] *
                            (p[mask] - self._star_params[n]).pow(2)
                        ).sum()
                return (self.ewc_lambda / 2) * penalty

            def _update_fisher(self, train_loader, device):
                fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()}
                self.model.eval()
                nb = 0
                for x, y in train_loader:
                    x, y = x.to(device), y.to(device)
                    self.model.zero_grad()
                    F.cross_entropy(self.model(x), y).backward()
                    for n, p in self.model.named_parameters():
                        if p.grad is not None:
                            fisher[n] += p.grad.data.pow(2)
                    nb += 1
                for n in fisher:
                    fisher[n] /= nb
                    if n in self._fisher:
                        self._fisher[n] = self._fisher[n] + fisher[n]
                    else:
                        self._fisher[n] = fisher[n]

                # Build sparse Fisher masks: boolean mask of nonzero entries,
                # plus the Fisher values at those entries only. This converts
                # the per-step penalty from O(total_params) to O(recruited_params).
                self._fisher_mask = {}
                self._fisher_sparse = {}
                total_f = 0
                nonzero_f = 0
                for n, f in self._fisher.items():
                    mask = f > 1e-10
                    total_f += f.numel()
                    nz = int(mask.sum().item())
                    nonzero_f += nz
                    if nz > 0:
                        self._fisher_mask[n] = mask
                        self._fisher_sparse[n] = f[mask]
                print(f"    Fisher sparsity: {nonzero_f}/{total_f} "
                      f"({100*nonzero_f/total_f:.1f}% nonzero)")

                self._star_params = {
                    n: p.data[self._fisher_mask[n]].clone()
                    for n, p in self.model.named_parameters()
                    if n in self._fisher_mask
                }

        ewc_lam = cfg.get("ewc", {}).get("lambda", 1000)
        delta_mode = cfg.get("ltn_ewc", {}).get("delta_mode", "centroid_sup")
        return _ResNetEWCTrainer(model, lr, ewc_lam, delta_mode)

    else:
        raise ValueError(f"Unknown method: {method}")


def run(method, cfg, dataset, num_tasks, epochs, device_str, output_dir, run_name=None):
    device = torch.device(device_str)
    seed = cfg["training"]["seed"]
    torch.manual_seed(seed)

    batch_size = cfg["training"]["batch_size"]
    if dataset == "split_cifar100_conv":
        num_tasks = num_tasks or 20
        stream = SplitCIFAR100Conv(batch_size=batch_size, num_tasks=num_tasks)
        layer_sizes = [100]  # just num_classes; ResNet handles feature dims internally
        num_classes = 100
    elif dataset == "split_cifar100_resnet":
        num_tasks = num_tasks or 20
        stream = SplitCIFAR100ResNet(batch_size=batch_size, num_tasks=num_tasks)
        layer_sizes = cfg["network"].get("cifar100_resnet", [512, 256, 100])
        num_classes = 100
    elif dataset == "split_cifar100":
        num_tasks = num_tasks or 20
        stream = SplitCIFAR100(batch_size=batch_size, num_tasks=num_tasks)
        layer_sizes = cfg["network"]["cifar100"]
        num_classes = 100
    else:
        num_tasks = num_tasks or 10
        stream = PermutedMNIST(batch_size=batch_size, num_tasks=num_tasks, seed=seed)
        layer_sizes = cfg["network"]["mnist"]
        num_classes = 10

    epochs = epochs or cfg["training"]["epochs_per_task"]
    trainer = create_trainer(method, layer_sizes, cfg)
    metrics = ContinualMetrics(num_tasks)

    test_loaders = []
    task_classes = []
    t0 = time.time()

    for task in stream:
        test_loaders.append(task.test_loader)
        task_classes.append(task.classes)

        trainer.train_task(task.train_loader, task.task_id, epochs, device)

        for eid in range(task.task_id + 1):
            acc = evaluate(
                trainer.model, test_loaders[eid], task_classes[eid],
                device, num_classes,
            )
            metrics.record(task.task_id, eid, acc)

        if hasattr(trainer.model, "get_layer_stats"):
            metrics.log_flops(trainer.model)

    elapsed = time.time() - t0

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics.save(out / "metrics.json")

    flops = metrics.flops_log[-1]["sparse_ratio"] if metrics.flops_log else None

    run_info = {
        "method": method,
        "run_name": run_name or method,
        "dataset": dataset,
        "config": cfg,
        "elapsed_seconds": elapsed,
        "avg_accuracy": metrics.average_accuracy(),
        "backward_transfer": metrics.backward_transfer(),
        "flops_ratio": flops,
        "num_tasks": num_tasks,
        "epochs_per_task": epochs,
    }
    with open(out / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)

    return run_info


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True,
                        choices=["dense_sgd", "ewc", "ltn_ewc", "ltn_resnet"])
    parser.add_argument("--config", default="configs/baselines.yaml")
    parser.add_argument("--override", default=None,
                        help="JSON string of config overrides")
    parser.add_argument("--dataset", default="permuted_mnist",
                        choices=["permuted_mnist", "split_cifar100", "split_cifar100_resnet",
                                 "split_cifar100_conv"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output_dir", default="results/experiment")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--tasks", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.override:
        override = json.loads(args.override)
        deep_update(cfg, override)

    info = run(
        args.method, cfg, args.dataset, args.tasks, args.epochs,
        args.device, args.output_dir, args.run_name,
    )

    print(json.dumps({
        "run_name": info["run_name"],
        "avg_accuracy": info["avg_accuracy"],
        "backward_transfer": info["backward_transfer"],
        "flops_ratio": info["flops_ratio"],
        "elapsed": info["elapsed_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
