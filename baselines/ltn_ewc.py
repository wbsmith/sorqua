from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ltn import LTNNetwork, MaskedOptimizer
from ltn.memory.centroid import CentroidTracker
from ltn.ternary import TernaryLTNNetwork


class LTNEWCTrainer:
    """LTN + Online EWC hybrid.

    Structural commitment (LTN recruitment gate) for sparse topology
    discovery. Value protection (EWC Fisher penalty) for preventing
    parametric forgetting on recruited weights. Fisher is naturally
    zero for silent weights — no explicit masking needed.

    Set ternary=True for continuous s_ij ∈ [-1,+1] with asymmetric
    rates and adjacency-constrained frontier.
    """

    def __init__(
        self,
        layer_sizes: list[int],
        lr: float = 1e-3,
        ewc_lambda: float = 400.0,
        activation: str = "relu",
        delta_mode: str = "centroid_sup",
        tau_act: float = 0.1,
        lambda_decay: float = 0.9,
        threshold: float | list[float] = 0.5,
        initial_sparsity: float = 0.02,
        seed: int = 42,
        ternary: bool = False,
        eta_s_plus: float = 0.001,
        eta_s_minus: float = 0.0001,
        epsilon: float = 0.01,
        ternary_decay: float = 0.99,
    ):
        if ternary:
            self.model = TernaryLTNNetwork(
                layer_sizes,
                activation=activation,
                tau_act=tau_act,
                eta_s_plus=eta_s_plus,
                eta_s_minus=eta_s_minus,
                epsilon=epsilon,
                lambda_decay=ternary_decay,
                initial_sparsity=initial_sparsity,
                seed=seed,
            )
        else:
            self.model = LTNNetwork(
                layer_sizes,
                activation=activation,
                tau_act=tau_act,
                lambda_decay=lambda_decay,
                threshold=threshold,
                initial_sparsity=initial_sparsity,
                seed=seed,
            )
        self.ternary = ternary
        self.optimizer = MaskedOptimizer(
            torch.optim.Adam(self.model.parameters(), lr=lr),
            self.model,
        )
        self.ewc_lambda = ewc_lambda
        self.delta_mode = delta_mode
        self._max_loss = math.log(layer_sizes[-1])

        self._fisher: dict[str, torch.Tensor] = {}
        self._star_params: dict[str, torch.Tensor] = {}
        self._fisher_mask: dict[str, torch.Tensor] = {}
        self._fisher_sparse: dict[str, torch.Tensor] = {}

        self.centroid_tracker: CentroidTracker | None = None
        if delta_mode in ("centroid_sup", "centroid_unsup"):
            self.centroid_tracker = CentroidTracker(
                dim=layer_sizes[-2], num_classes=layer_sizes[-1]
            )

    def train_task(
        self, train_loader, task_id: int, epochs: int, device: torch.device
    ):
        self.model.to(device)
        self.model.train()
        if self.centroid_tracker:
            self.centroid_tracker.to(device)
        if self.ternary:
            self.model.start_task_tracking()

        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_delta = 0.0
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

                ewc_penalty = self._ewc_penalty()
                total_loss = task_loss + ewc_penalty
                total_loss.backward()
                self.optimizer.step()

                epoch_loss += task_loss.item()
                epoch_delta += delta
                n += 1

            stats = self.model.get_layer_stats()
            recruited = sum(s["recruited"] for s in stats)
            total = sum(s["total"] for s in stats)
            extra = ""
            if self.ternary:
                prov = sum(s.get("provisional", 0) for s in stats)
                extra = f"  prov={prov}"
            print(
                f"    epoch {epoch + 1}/{epochs}  "
                f"loss={epoch_loss / n:.4f}  δ={epoch_delta / n:.3f}  "
                f"recruited={recruited}/{total} ({100*recruited/total:.1f}%){extra}"
            )

        if self.ternary:
            self.model.end_task_tracking()
        self._update_fisher(train_loader, device)

    def _get_committed_masks(self) -> dict[str, torch.Tensor]:
        """Build per-parameter committed masks from model's sealed state."""
        masks = {}
        for layer in self.model.ltn_layers:
            if hasattr(layer, "linear"):
                name = None
                for n, p in self.model.named_parameters():
                    if p is layer.linear.weight:
                        name = n
                        break
                if name is not None:
                    if hasattr(layer, "weight_state"):
                        masks[name] = layer.weight_state.state
                    elif hasattr(layer, "sealed"):
                        masks[name] = layer.sealed
            elif hasattr(layer, "conv"):
                for n, p in self.model.named_parameters():
                    if p is layer.conv.weight:
                        if hasattr(layer, "sealed"):
                            masks[n] = layer.sealed
                        break
        return masks

    def _ewc_penalty(self) -> torch.Tensor:
        if not self._fisher_sparse:
            return torch.tensor(0.0)
        device = next(self.model.parameters()).device
        penalty = torch.tensor(0.0, device=device)
        for name, param in self.model.named_parameters():
            if name in self._fisher_sparse:
                mask = self._fisher_mask[name]
                penalty = penalty + (
                    self._fisher_sparse[name] *
                    (param[mask] - self._star_params[name]).pow(2)
                ).sum()
        return (self.ewc_lambda / 2) * penalty

    def _update_fisher(self, train_loader, device: torch.device):
        fisher = {
            n: torch.zeros_like(p) for n, p in self.model.named_parameters()
        }
        self.model.eval()
        n_batches = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            self.model.zero_grad()
            loss = F.cross_entropy(self.model(x), y)
            loss.backward()
            for n, p in self.model.named_parameters():
                if p.grad is not None:
                    fisher[n] += p.grad.data.pow(2)
            n_batches += 1

        for n in fisher:
            fisher[n] /= n_batches
            if n in self._fisher:
                self._fisher[n] = self._fisher[n] + fisher[n]
            else:
                self._fisher[n] = fisher[n]

        # Build sparse masks: only committed weights (sealed), not
        # provisional weights with small nonzero Fisher
        committed_masks = self._get_committed_masks()
        self._fisher_mask = {}
        self._fisher_sparse = {}
        for n, f in self._fisher.items():
            if n in committed_masks:
                mask = committed_masks[n]
            else:
                mask = f > 1e-10
            if mask.any():
                self._fisher_mask[n] = mask
                self._fisher_sparse[n] = f[mask]

        self._star_params = {
            n: p.data[self._fisher_mask[n]].clone()
            for n, p in self.model.named_parameters()
            if n in self._fisher_mask
        }
