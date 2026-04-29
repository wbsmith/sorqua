from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import MLP


class EWCTrainer:
    """Online EWC (Schwarz et al. 2018).

    After each task, computes diagonal Fisher information and stores
    parameter snapshot. Subsequent tasks add a quadratic penalty
    discouraging movement from important parameters.
    """

    def __init__(
        self,
        layer_sizes: list[int],
        lr: float = 1e-3,
        ewc_lambda: float = 400.0,
        activation: str = "relu",
    ):
        self.model = MLP(layer_sizes, activation=activation)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.ewc_lambda = ewc_lambda

        self._fisher: dict[str, torch.Tensor] = {}
        self._star_params: dict[str, torch.Tensor] = {}

    def train_task(self, train_loader, task_id: int, epochs: int, device: torch.device):
        self.model.to(device)
        self.model.train()

        for epoch in range(epochs):
            epoch_loss = 0.0
            n = 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                self.optimizer.zero_grad()

                loss = F.cross_entropy(self.model(x), y)
                penalty = self._ewc_penalty()
                total = loss + penalty
                total.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                n += 1

            print(f"    epoch {epoch + 1}/{epochs}  loss={epoch_loss / n:.4f}")

        self._update_fisher(train_loader, device)

    def _ewc_penalty(self) -> torch.Tensor:
        if not self._fisher:
            return torch.tensor(0.0)
        penalty = torch.tensor(0.0, device=next(self.model.parameters()).device)
        for name, param in self.model.named_parameters():
            if name in self._fisher:
                diff = param - self._star_params[name]
                penalty = penalty + (self._fisher[name] * diff.pow(2)).sum()
        return (self.ewc_lambda / 2) * penalty

    def _update_fisher(self, train_loader, device: torch.device):
        fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()}
        self.model.eval()
        n_batches = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            self.model.zero_grad()
            loss = F.cross_entropy(self.model(x), y)
            loss.backward()
            for n, p in self.model.named_parameters():
                fisher[n] += p.grad.data.pow(2)
            n_batches += 1

        # Online EWC: accumulate Fisher across tasks
        for n in fisher:
            fisher[n] /= n_batches
            if n in self._fisher:
                self._fisher[n] = self._fisher[n] + fisher[n]
            else:
                self._fisher[n] = fisher[n]

        self._star_params = {
            n: p.data.clone() for n, p in self.model.named_parameters()
        }
