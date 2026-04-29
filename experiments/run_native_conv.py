#!/usr/bin/env python3
"""Native ternary conv ResNet-18 on Split-CIFAR-100.

Runs on MPS (Apple Silicon GPU). Logs per-task commit/return diagnostics
for the ternary provisional mechanism.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.common import evaluate
from data.loaders import SplitCIFAR100Conv
from ltn import MaskedOptimizer
from ltn.ternary import TernaryResNet18


def run_ternary_resnet(
    num_tasks: int = 20,
    epochs: int = 10,
    ewc_lambda: float = 1000,
    eta_s_plus: float = 0.01,
    epsilon: float = 0.99,
    lambda_decay: float = 0.99,
    initial_sparsity: float = 0.02,
    target_rho: float | None = None,
    lr: float = 1e-3,
    device_str: str = "mps",
    output_dir: str = "results/native_conv",
    run_name: str = "ternary_conv",
):
    device = torch.device(device_str)
    torch.manual_seed(42)

    model = TernaryResNet18(
        num_classes=100,
        target_rho=target_rho,
        eta_s_plus=eta_s_plus,
        epsilon=epsilon,
        lambda_decay=lambda_decay,
        initial_sparsity=initial_sparsity,
        seed=42,
    ).to(device)

    opt = MaskedOptimizer(torch.optim.Adam(model.parameters(), lr=lr), model)
    stream = SplitCIFAR100Conv(batch_size=64, num_tasks=num_tasks)

    # Sparse EWC state
    fisher_mask: dict[str, torch.Tensor] = {}
    fisher_sparse: dict[str, torch.Tensor] = {}
    star_params: dict[str, torch.Tensor] = {}
    fisher_full: dict[str, torch.Tensor] = {}

    test_loaders = []
    task_classes = []
    acc_matrix = [[0.0] * num_tasks for _ in range(num_tasks)]
    task_diagnostics = []
    warmup_done = False
    t0 = time.time()

    for task_id, task in enumerate(stream):
        if task_id >= num_tasks:
            break
        test_loaders.append(task.test_loader)
        task_classes.append(task.classes)

        # Warmup calibration on first task
        if not warmup_done and target_rho is not None:
            print("Warmup calibration (2 epochs, no commitment)...", flush=True)
            epsilons = model.warmup_calibrate(
                task.train_loader, target_rho=target_rho,
                warmup_epochs=2, device=device,
            )
            stats = model.get_layer_stats()
            committed = sum(s["committed"] for s in stats)
            total_w = sum(s["total"] for s in stats)
            print(f"  Post-warmup: committed={100*committed/total_w:.1f}%  "
                  f"time={time.time()-t0:.0f}s", flush=True)
            warmup_done = True

        model.train()
        model.start_task_tracking()

        for epoch in range(epochs):
            eloss = edelta = 0.0
            n = 0
            for x, y in task.train_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                out = model(x)
                task_loss = F.cross_entropy(out, y)

                if fisher_sparse:
                    ewc_pen = torch.tensor(0.0, device=device)
                    for name, p in model.named_parameters():
                        if name in fisher_sparse:
                            mask = fisher_mask[name]
                            ewc_pen = ewc_pen + (
                                fisher_sparse[name]
                                * (p[mask] - star_params[name]).pow(2)
                            ).sum()
                    ewc_pen = (ewc_lambda / 2) * ewc_pen
                else:
                    ewc_pen = torch.tensor(0.0, device=device)

                delta = min(task_loss.item() / math.log(100), 1.0)
                model.update_recruitment(delta)
                (task_loss + ewc_pen).backward()
                opt.step()
                eloss += task_loss.item()
                edelta += delta
                n += 1

            if device_str == "mps":
                torch.mps.synchronize()

            # One-way tightening: if committed exceeds 2× target, tighten
            if target_rho is not None:
                stats_epoch = model.get_layer_stats()
                committed_frac = sum(s["committed"] for s in stats_epoch) / sum(s["total"] for s in stats_epoch)
                if committed_frac > target_rho * 2:
                    for layer in model._all_ternary_conv_layers():
                        layer.epsilon *= 0.9
                        layer.epsilon = max(0.001, layer.epsilon)
                    model.fc.epsilon = max(0.001, model.fc.epsilon * 0.9)

        model.end_task_tracking()

        # Fisher (sparse)
        f_new = {name: torch.zeros_like(p) for name, p in model.named_parameters()}
        model.eval()
        nb = 0
        for x, y in task.train_loader:
            x, y = x.to(device), y.to(device)
            model.zero_grad()
            F.cross_entropy(model(x), y).backward()
            for name, p in model.named_parameters():
                if p.grad is not None:
                    f_new[name] += p.grad.data.pow(2)
            nb += 1

        for name in f_new:
            f_new[name] /= nb
            if name in fisher_full:
                fisher_full[name] = fisher_full[name] + f_new[name]
            else:
                fisher_full[name] = f_new[name]

        fisher_mask.clear()
        fisher_sparse.clear()
        total_f = nonzero_f = 0
        for name, f in fisher_full.items():
            mask = f > 1e-10
            total_f += f.numel()
            nz = int(mask.sum().item())
            nonzero_f += nz
            if nz > 0:
                fisher_mask[name] = mask
                fisher_sparse[name] = f[mask]
        star_params = {
            name: p.data[fisher_mask[name]].clone()
            for name, p in model.named_parameters()
            if name in fisher_mask
        }

        # Evaluate
        for eid in range(task_id + 1):
            acc = evaluate(model, test_loaders[eid], task_classes[eid], device, 100)
            acc_matrix[task_id][eid] = acc

        # Diagnostics
        stats = model.get_layer_stats()
        committed = sum(s["committed"] for s in stats)
        provisional = sum(s["provisional"] for s in stats)
        total_w = sum(s["total"] for s in stats)
        commits = sum(s["commits_this_task"] for s in stats)
        returns = sum(s["returns_this_task"] for s in stats)
        total_resolved = commits + returns
        commit_rate = commits / total_resolved if total_resolved > 0 else 0
        return_rate = returns / total_resolved if total_resolved > 0 else 0

        accs = [acc_matrix[task_id][j] for j in range(task_id + 1)]
        avg_acc = sum(accs) / len(accs)

        diag = {
            "task_id": task_id,
            "avg_accuracy": avg_acc,
            "committed_frac": committed / total_w,
            "provisional": provisional,
            "commits": commits,
            "returns": returns,
            "commit_rate": commit_rate,
            "return_rate": return_rate,
            "fisher_nonzero_frac": nonzero_f / total_f,
        }
        task_diagnostics.append(diag)

        # Get representative ε (from first conv layer)
        repr_eps = model.conv1.epsilon

        print(
            f"Task {task_id:>2}: acc={avg_acc:.4f}  T0={accs[0]:.3f}  "
            f"latest={accs[-1]:.3f}  "
            f"committed={100*committed/total_w:.1f}%  "
            f"commits={commits}  returns={returns}  "
            f"return_rate={100*return_rate:.0f}%  "
            f"Fisher={100*nonzero_f/total_f:.1f}%  "
            f"ε={repr_eps:.4f}  "
            f"time={time.time()-t0:.0f}s",
            flush=True,
        )

    elapsed = time.time() - t0

    # BWT
    T = min(num_tasks, len(acc_matrix))
    bwt = sum(acc_matrix[T-1][j] - acc_matrix[j][j] for j in range(T-1)) / max(T-1, 1)

    accs_final = [acc_matrix[T-1][j] for j in range(T)]
    avg_final = sum(accs_final) / T

    print(f"\nAvg accuracy: {avg_final:.4f}  BWT: {bwt:+.4f}  Time: {elapsed:.0f}s")

    # Save
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_info = {
        "run_name": run_name,
        "avg_accuracy": avg_final,
        "backward_transfer": bwt,
        "elapsed_seconds": elapsed,
        "num_tasks": T,
        "epochs_per_task": epochs,
        "accuracy_matrix": acc_matrix[:T],
        "task_diagnostics": task_diagnostics,
        "config": {
            "eta_s_plus": eta_s_plus,
            "epsilon": epsilon,
            "lambda_decay": lambda_decay,
            "initial_sparsity": initial_sparsity,
            "ewc_lambda": ewc_lambda,
            "lr": lr,
        },
    }
    with open(out / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)
    print(f"Saved to {out}/")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--tasks", type=int, default=20)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--device", default="mps")
    p.add_argument("--output", default="results/native_conv")
    p.add_argument("--name", default="ternary_conv")
    p.add_argument("--epsilon", type=float, default=0.99)
    p.add_argument("--eta_s", type=float, default=0.01)
    p.add_argument("--ewc_lambda", type=float, default=1000)
    p.add_argument("--initial_sparsity", type=float, default=0.02)
    p.add_argument("--target_rho", type=float, default=None,
                   help="Target committed fraction. Enables adaptive ε.")
    args = p.parse_args()

    run_ternary_resnet(
        epsilon=args.epsilon,
        eta_s_plus=args.eta_s,
        ewc_lambda=args.ewc_lambda,
        initial_sparsity=args.initial_sparsity,
        target_rho=args.target_rho,
        num_tasks=args.tasks,
        epochs=args.epochs,
        device_str=args.device,
        output_dir=args.output,
        run_name=args.name,
    )
