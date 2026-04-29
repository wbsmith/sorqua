from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn


class ContinualMetrics:
    """Accuracy matrix and derived continual-learning metrics."""

    def __init__(self, num_tasks: int):
        self.num_tasks = num_tasks
        self.acc_matrix = [[0.0] * num_tasks for _ in range(num_tasks)]
        self.flops_log: list[dict] = []
        self.recruitment_log: list[list[dict]] = []

    def record(self, trained_up_to: int, eval_task: int, accuracy: float):
        self.acc_matrix[trained_up_to][eval_task] = accuracy

    def average_accuracy(self, after_task: int | None = None) -> float:
        t = after_task if after_task is not None else self.num_tasks - 1
        return sum(self.acc_matrix[t][: t + 1]) / (t + 1)

    def backward_transfer(self) -> float:
        T = self.num_tasks
        if T < 2:
            return 0.0
        bt = sum(
            self.acc_matrix[T - 1][j] - self.acc_matrix[j][j]
            for j in range(T - 1)
        )
        return bt / (T - 1)

    def forward_transfer(self, random_baseline: float | None = None) -> float:
        T = self.num_tasks
        if T < 2:
            return 0.0
        base = random_baseline if random_baseline is not None else 0.0
        ft = sum(
            self.acc_matrix[j - 1][j] - base
            for j in range(1, T)
        )
        return ft / (T - 1)

    def log_recruitment(self, layer_stats: list[dict]):
        self.recruitment_log.append(layer_stats)

    def log_flops(self, net: nn.Module):
        stats = _theoretical_flops(net)
        self.flops_log.append(stats)
        return stats

    def summary(self) -> str:
        T = self.num_tasks
        last = T - 1
        lines = [
            f"Tasks: {T}",
            f"Average accuracy (final): {self.average_accuracy():.4f}",
            f"Backward transfer: {self.backward_transfer():+.4f}",
        ]
        if self.flops_log:
            lines.append(f"Final sparse FLOPs ratio: {self.flops_log[-1]['sparse_ratio']:.4f}")
        lines.append("")
        lines.append("Accuracy matrix (rows=after training task, cols=eval task):")
        for i in range(T):
            row = " ".join(f"{self.acc_matrix[i][j]:.3f}" for j in range(T))
            lines.append(f"  [{row}]")
        return "\n".join(lines)

    def save(self, path: str | Path):
        data = {
            "num_tasks": self.num_tasks,
            "accuracy_matrix": self.acc_matrix,
            "average_accuracy": self.average_accuracy(),
            "backward_transfer": self.backward_transfer(),
            "flops_log": self.flops_log,
            "recruitment_log": self.recruitment_log,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)


def _theoretical_flops(net: nn.Module) -> dict:
    """Compute theoretical FLOPs from recruitment state.

    For a sparse linear layer with R recruited weights out of N total,
    theoretical forward FLOPs = R multiply-adds (vs N for dense).
    """
    total_weights = 0
    recruited_weights = 0

    for module in net.modules():
        if hasattr(module, "weight_state"):
            total_weights += module.weight_state.total
            recruited_weights += module.weight_state.num_recruited
        elif hasattr(module, "committed_mask"):
            total = module.state.numel()
            committed = int(module.committed_mask.sum().item())
            total_weights += total
            recruited_weights += committed

    dense_flops = total_weights
    sparse_flops = recruited_weights
    ratio = sparse_flops / dense_flops if dense_flops > 0 else 0.0

    return {
        "dense_flops": dense_flops,
        "sparse_flops": sparse_flops,
        "sparse_ratio": ratio,
    }
