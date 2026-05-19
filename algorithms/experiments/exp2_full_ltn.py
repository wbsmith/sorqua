#!/usr/bin/env python3
"""Experiment 2: Full LTN with hippocampal memory module.

Adds pattern separation, Hopfield associative memory, novelty comparator,
and consolidation to the base LTN architecture.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders import PermutedMNIST, SplitCIFAR100
from ltn import LTNNetwork, MaskedOptimizer
from ltn.memory import MemoryModule
from metrics.continual import ContinualMetrics


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def train_task(
    net: LTNNetwork,
    opt: MaskedOptimizer,
    memory: MemoryModule,
    train_loader,
    epochs: int,
    recon_weight: float,
    device: torch.device,
):
    net.train()
    memory.train()

    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_delta = 0.0
        epoch_recon = 0.0
        n = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()

            h = net.forward_features(x)
            out = net.forward_head(h)
            task_loss = F.cross_entropy(out, y)

            delta, z = memory.compute_delta(h)
            memory.maybe_write(z, delta, logits=out.detach())

            recon_loss = memory.reconstruction_loss(z, h)
            total_loss = task_loss + recon_weight * recon_loss

            net.update_recruitment(delta)

            total_loss.backward()
            opt.step()

            cons = memory.consolidation_step(net)

            epoch_loss += task_loss.item()
            epoch_recon += recon_loss.item()
            epoch_delta += delta
            n += 1

        avg_l = epoch_loss / n
        avg_r = epoch_recon / n
        avg_d = epoch_delta / n
        stored = memory.hopfield.num_stored
        print(
            f"    epoch {epoch + 1}/{epochs}  "
            f"loss={avg_l:.4f}  recon={avg_r:.4f}  δ={avg_d:.3f}  "
            f"mem={stored}"
        )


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["split_cifar100", "permuted_mnist"],
        default="permuted_mnist",
    )
    parser.add_argument("--config", default="configs/exp2.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="results/exp2")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--tasks", type=int, default=None)
    parser.add_argument(
        "--strategy",
        choices=["distillation", "direct_write"],
        default=None,
    )
    parser.add_argument("--override", default=None,
                        help="JSON string of config overrides")
    parser.add_argument("--run_name", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.override:
        from experiments.run_experiment import deep_update
        deep_update(cfg, json.loads(args.override))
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

    # LTN network
    ltn_cfg = cfg["ltn"]
    net = LTNNetwork(
        layer_sizes,
        activation=cfg["network"]["activation"],
        tau_act=ltn_cfg["tau_act"],
        lambda_decay=ltn_cfg["lambda_decay"],
        threshold=ltn_cfg["threshold"],
        initial_sparsity=ltn_cfg.get("initial_sparsity", 0.02),
        seed=seed,
    ).to(device)

    # Memory module
    mem_cfg = cfg["memory"]
    cons_cfg = cfg["consolidation"]
    strategy = args.strategy or cons_cfg["strategy"]
    strategy_kwargs = cons_cfg.get(strategy, {})

    penultimate_dim = layer_sizes[-2]
    D = mem_cfg["D"]
    k = max(1, int(D * mem_cfg["k_fraction"]))

    memory = MemoryModule(
        d=penultimate_dim,
        D=D,
        k=k,
        random_fraction=mem_cfg["random_fraction"],
        capacity=mem_cfg["capacity"],
        beta=mem_cfg["beta"],
        delta_write=mem_cfg["delta_write"],
        consolidation_period=cons_cfg["period"],
        consolidation_strategy=strategy,
        consolidation_kwargs=strategy_kwargs,
    ).to(device)

    # Single optimizer for main net + memory module params
    all_params = list(net.parameters()) + list(memory.parameters())
    opt = MaskedOptimizer(
        torch.optim.Adam(all_params, lr=cfg["training"]["lr"]),
        net,
    )

    recon_weight = mem_cfg.get("recon_weight", 0.1)
    metrics = ContinualMetrics(num_tasks)

    test_loaders = []
    task_classes = []
    t0 = time.time()

    for task in stream:
        test_loaders.append(task.test_loader)
        task_classes.append(task.classes)

        print(f"\n{'='*55}")
        print(f"Task {task.task_id}  classes={task.classes}  strategy={strategy}")
        print(f"{'='*55}")

        train_task(net, opt, memory, task.train_loader, epochs, recon_weight, device)

        # Checkpoint decoder after each task
        memory.checkpoint_decoder()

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

        diag = memory.get_diagnostics()
        print(f"  Memory: {diag['num_stored']}/{diag['capacity']} ({diag['occupancy']:.0%})")
        print(f"  Writes: {diag['total_writes']}  Evictions: {diag['total_evictions']}  "
              f"Write rate: {diag['write_rate']:.3f}/step")
        print(f"  δ: mean={diag['delta_mean']:.3f}  std={diag['delta_std']:.3f}  "
              f"above δ_write={diag['delta_frac_above_write']:.1%}")
        memory.reset_delta_stats()

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Completed in {elapsed:.1f}s\n")
    print(metrics.summary())

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.save(out_dir / "metrics.json")
    torch.save(net.state_dict(), out_dir / "model.pt")

    final_diag = memory.get_diagnostics()
    run_info = {
        "method": f"ltn_full_{strategy}",
        "run_name": f"ltn_full_{strategy}",
        "dataset": args.dataset,
        "config": cfg,
        "strategy": strategy,
        "elapsed_seconds": elapsed,
        "num_tasks": num_tasks,
        "avg_accuracy": metrics.average_accuracy(),
        "backward_transfer": metrics.backward_transfer(),
        "flops_ratio": metrics.flops_log[-1]["sparse_ratio"] if metrics.flops_log else None,
        "memory_diagnostics": final_diag,
    }
    with open(out_dir / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)

    print(f"\nResults saved to {out_dir}/")


if __name__ == "__main__":
    main()
