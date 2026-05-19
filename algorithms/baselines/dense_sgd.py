from __future__ import annotations

import torch
import torch.nn.functional as F

from .common import MLP


class DenseSGDTrainer:
    """Standard dense MLP trained with SGD. No continual learning mitigation."""

    def __init__(self, layer_sizes: list[int], lr: float = 1e-3, activation: str = "relu"):
        self.model = MLP(layer_sizes, activation=activation)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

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
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
                n += 1
            print(f"    epoch {epoch + 1}/{epochs}  loss={epoch_loss / n:.4f}")
