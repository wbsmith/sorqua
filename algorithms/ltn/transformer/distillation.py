"""Representation distillation for continual learning in LTN ViT.

Two levels of distillation:
  - Logit-level: KL divergence on softmax outputs (temperature-scaled)
  - Representation-level: L2 on per-layer hidden states

Logit distillation alone allows memorization of exemplar outputs
without preserving underlying representations. Per-layer distillation
constrains the representations directly — the model can't satisfy
an intermediate representation constraint while letting those
representations drift.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class ExemplarBuffer:
    """Class-balanced exemplar buffer with representation targets."""

    def __init__(
        self,
        per_class: int = 40,
        temperature: float = 2.0,
        rep_weight: float = 1.0,
        logit_weight: float = 1.0,
        cls_only: bool = False,
    ):
        self.per_class = per_class
        self.temperature = temperature
        self.cls_only = cls_only
        self.rep_weight = rep_weight
        self.logit_weight = logit_weight

        self.inputs: list[torch.Tensor] = []
        self.target_logits: list[torch.Tensor] = []
        self.target_hiddens: list[list[torch.Tensor]] = []

    @torch.no_grad()
    def store_task(
        self,
        model: nn.Module,
        loader: DataLoader,
        classes: list[int],
        device: torch.device,
    ):
        """Store class-balanced exemplars with logit and representation targets."""
        model.eval()

        by_class: dict[int, list[torch.Tensor]] = {c: [] for c in classes}
        for x, y in loader:
            for i in range(x.size(0)):
                c = y[i].item()
                if c in by_class and len(by_class[c]) < self.per_class:
                    by_class[c].append(x[i])

        selected = []
        for c in classes:
            selected.extend(by_class[c][:self.per_class])

        if not selected:
            return

        x_buf = torch.stack(selected).to(device)
        logits, hiddens = model.forward_with_intermediates(x_buf)

        self.inputs.append(x_buf.cpu())
        self.target_logits.append(logits.cpu())
        if self.cls_only:
            self.target_hiddens.append([h[:, 0:1, :].cpu() for h in hiddens])
        else:
            self.target_hiddens.append([h.cpu() for h in hiddens])

    def distillation_loss(
        self,
        model: nn.Module,
        device: torch.device,
        sample_size: int = 64,
    ) -> torch.Tensor:
        """Combined logit + representation distillation loss.

        Samples a fixed-size mini-batch from the full buffer each call.
        Constant cost regardless of buffer size.
        """
        if not self.inputs:
            return torch.tensor(0.0, device=device)

        # Sample from buffer: pick a random task, then random indices
        n_tasks = len(self.inputs)
        sizes = [self.inputs[t].size(0) for t in range(n_tasks)]
        n_total = sum(sizes)
        n_sample = min(sample_size, n_total)

        # Uniform sampling across all tasks via flat index
        flat_idx = torch.randperm(n_total)[:n_sample]

        # Map flat indices to (task, local_idx) pairs
        x_parts, logit_parts, hidden_parts = [], [], [[] for _ in range(len(self.target_hiddens[0]))]
        offset = 0
        for t in range(n_tasks):
            mask = (flat_idx >= offset) & (flat_idx < offset + sizes[t])
            local = flat_idx[mask] - offset
            if local.numel() > 0:
                x_parts.append(self.inputs[t][local])
                logit_parts.append(self.target_logits[t][local])
                for l in range(len(hidden_parts)):
                    hidden_parts[l].append(self.target_hiddens[t][l][local])
            offset += sizes[t]

        x = torch.cat(x_parts, dim=0).to(device)
        current_logits, current_hiddens = model.forward_with_intermediates(x)

        loss = torch.tensor(0.0, device=device)

        if self.logit_weight > 0:
            tl = torch.cat(logit_parts, dim=0).to(device)
            kl = F.kl_div(
                F.log_softmax(current_logits / self.temperature, dim=-1),
                F.softmax(tl / self.temperature, dim=-1),
                reduction='batchmean',
            ) * (self.temperature ** 2)
            loss = loss + self.logit_weight * kl

        if self.rep_weight > 0:
            n_layers = len(current_hiddens)
            rep_loss = torch.tensor(0.0, device=device)
            for l_idx in range(n_layers):
                target_h = torch.cat(hidden_parts[l_idx], dim=0).to(device)
                current_h = current_hiddens[l_idx]
                if self.cls_only:
                    current_h = current_h[:, 0:1, :]
                rep_loss = rep_loss + F.mse_loss(current_h, target_h)
            loss = loss + self.rep_weight * (rep_loss / n_layers)

        return loss

    @property
    def num_exemplars(self) -> int:
        return sum(x.size(0) for x in self.inputs)

    @property
    def num_tasks(self) -> int:
        return len(self.inputs)
