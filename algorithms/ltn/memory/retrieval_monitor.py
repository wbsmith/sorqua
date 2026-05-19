"""Retrieval degradation monitor for event-driven consolidation.

Replaces the fixed-schedule consolidation with interference detection:
periodically sample a stored pattern, check if the current network can
still reconstruct it, and fire selective consolidation if quality dropped.

The key property: consolidation is selective at TWO levels:
  1. Pattern-selective: only fires when a specific pattern has degraded
  2. Weight-selective: only updates committed weights whose gradient
     magnitude indicates involvement in encoding that pattern

This matches Fisher's selectivity without computing the full diagonal.
"""

from __future__ import annotations

import random

import torch
import torch.nn as nn
import torch.nn.functional as F


class RetrievalDegradationMonitor:
    """Monitors stored patterns for interference and fires selective consolidation.

    After each training step (or every check_interval steps), samples a
    stored pattern from the memory module, re-encodes it through the
    current network, and checks whether the sparse code has degraded.
    If degradation exceeds threshold, fires a targeted consolidation
    pass that updates only the committed weights most involved in
    encoding that pattern.
    """

    def __init__(
        self,
        check_interval: int = 10,
        degradation_threshold: float = 0.1,
        consolidation_lr: float = 1e-4,
    ):
        self.base_check_interval = check_interval
        self.degradation_threshold = degradation_threshold
        self.consolidation_lr = consolidation_lr

        self.step_count: int = 0
        self.steps_since_check: int = 0
        self.current_interval: int = check_interval
        self.total_consolidations: int = 0
        self.total_checks: int = 0
        self.total_degradations: int = 0

        # Adaptive frequency: track recent degradation rate
        self.degradation_ema: float = 0.0
        self.ema_alpha: float = 0.1

        # Stored representations at task boundaries
        # List of (input_batch, target_logits) tuples
        self.stored_exemplars: list[tuple[torch.Tensor, torch.Tensor]] = []

        # Baseline per-exemplar loss (updated after consolidation)
        self.baseline_losses: list[float] = []

    def store_exemplars(self, model: nn.Module, task_loader, device: torch.device,
                        num_exemplars: int = 5):
        """Store a few exemplars from the current task at task boundary.

        Stores both the input and the model's current output (logits)
        so we can detect when the model's response to these inputs drifts.
        """
        model.eval()
        count = 0
        with torch.no_grad():
            for x, y in task_loader:
                x = x.to(device)
                logits = model(x).detach().cpu()
                # Store individual samples
                for i in range(min(x.size(0), num_exemplars - count)):
                    self.stored_exemplars.append((
                        x[i:i+1].cpu(),
                        logits[i:i+1],
                    ))
                    self.baseline_losses.append(0.0)
                    count += 1
                if count >= num_exemplars:
                    break
        model.train()

        # Compute baseline losses for the new exemplars
        self._update_baselines(model, device, range(len(self.stored_exemplars) - count,
                                                      len(self.stored_exemplars)))

    def _update_baselines(self, model: nn.Module, device: torch.device,
                          indices):
        """Recompute baseline loss for specified exemplars."""
        model.eval()
        with torch.no_grad():
            for idx in indices:
                x_stored, target_logits = self.stored_exemplars[idx]
                x_stored = x_stored.to(device)
                current_logits = model(x_stored).cpu()
                loss = F.kl_div(
                    F.log_softmax(current_logits, dim=-1),
                    F.softmax(target_logits, dim=-1),
                    reduction='batchmean',
                ).item()
                self.baseline_losses[idx] = loss
        model.train()

    def step(self, model: nn.Module, device: torch.device) -> int:
        """Check for interference. Call after each training step.

        Returns the number of consolidation events fired (0 or 1).
        """
        self.step_count += 1
        self.steps_since_check += 1
        if self.steps_since_check < self.current_interval:
            return 0
        if len(self.stored_exemplars) == 0:
            return 0

        self.steps_since_check = 0
        self.total_checks += 1

        # Sample one stored exemplar at random
        idx = random.randint(0, len(self.stored_exemplars) - 1)
        x_stored, target_logits = self.stored_exemplars[idx]
        x_stored = x_stored.to(device)

        # Check current response
        model.eval()
        with torch.no_grad():
            current_logits = model(x_stored).cpu()
        model.train()

        current_loss = F.kl_div(
            F.log_softmax(current_logits, dim=-1),
            F.softmax(target_logits, dim=-1),
            reduction='batchmean',
        ).item()

        degradation = current_loss - self.baseline_losses[idx]

        # Update degradation EMA and adapt check frequency
        self.degradation_ema = (
            self.ema_alpha * max(degradation, 0.0)
            + (1 - self.ema_alpha) * self.degradation_ema
        )
        self._adapt_interval()

        if degradation > self.degradation_threshold:
            self.total_degradations += 1
            self._selective_consolidate(model, x_stored, target_logits.to(device), device)
            self.total_consolidations += 1

            # Update baseline after consolidation
            self._update_baselines(model, device, [idx])
            return 1

        return 0

    def _adapt_interval(self):
        """Adapt check frequency based on recent degradation rate.

        High degradation → check every step (maximum vigilance).
        Low degradation → check infrequently (save compute).
        """
        if self.degradation_ema > 0.15:
            self.current_interval = 1
        elif self.degradation_ema > 0.10:
            self.current_interval = 3
        elif self.degradation_ema > 0.05:
            self.current_interval = 10
        else:
            self.current_interval = 50

    def _selective_consolidate(
        self, model: nn.Module,
        x_stored: torch.Tensor,
        target_logits: torch.Tensor,
        device: torch.device,
    ):
        """Selective consolidation: update only committed weights most
        involved in encoding this specific pattern.

        Two levels of selectivity:
          1. Only committed (sealed) weights are candidates
          2. Among committed weights, only those whose gradient magnitude
             exceeds the median for sealed weights in that layer

        The gradient magnitude during the consolidation backward pass
        is a cheap proxy for "how much does this weight contribute to
        the output for this specific input." High gradient = high
        involvement = should be corrected.
        """
        model.train()
        model.zero_grad()

        current_logits = model(x_stored)
        loss = F.kl_div(
            F.log_softmax(current_logits, dim=-1),
            F.softmax(target_logits, dim=-1),
            reduction='batchmean',
        )
        loss.backward()

        with torch.no_grad():
            for module in model.modules():
                # Find layers with sealed masks and trainable weights.
                # Handles both binary LTN (weight_state.state) and
                # ternary LTN (committed_mask property on the layer).
                sealed = None
                weight = None

                if hasattr(module, 'linear'):
                    weight = module.linear.weight
                    if hasattr(module, 'weight_state'):
                        sealed = module.weight_state.state
                    elif hasattr(module, 'committed_mask'):
                        sealed = module.committed_mask
                elif hasattr(module, 'conv') and hasattr(module, 'sealed'):
                    sealed = module.sealed
                    weight = module.conv.weight

                if sealed is None or weight is None:
                    continue
                if weight.grad is None:
                    continue

                grad_mag = weight.grad.abs()

                # Selectivity: only update sealed weights with
                # above-median gradient magnitude (most involved
                # in encoding this pattern)
                sealed_grads = grad_mag[sealed]
                if sealed_grads.numel() == 0:
                    continue
                median_grad = sealed_grads.median()
                involved = grad_mag > median_grad

                update_mask = sealed & involved
                if update_mask.any():
                    weight.data -= self.consolidation_lr * weight.grad * update_mask.float()

        model.zero_grad()

    def get_stats(self) -> dict:
        return {
            "total_checks": self.total_checks,
            "total_degradations": self.total_degradations,
            "total_consolidations": self.total_consolidations,
            "stored_exemplars": len(self.stored_exemplars),
            "degradation_rate": self.total_degradations / max(self.total_checks, 1),
            "degradation_ema": self.degradation_ema,
            "current_interval": self.current_interval,
        }
