from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationStrategy:
    """Strategy A: KL divergence between current and stored outputs.

    Very low lr to avoid disturbing committed topology.
    Updates only recruited weights.
    """

    def __init__(self, lr: float = 1e-5, temperature: float = 2.0):
        self.lr = lr
        self.temperature = temperature

    def consolidate_pattern(
        self,
        net,
        decoder: nn.Module,
        z: torch.Tensor,
        stored_logits: torch.Tensor,
    ):
        h_recon = decoder(z.unsqueeze(0)).detach()
        current_logits = net.forward_head(h_recon)

        t = self.temperature
        loss = F.kl_div(
            F.log_softmax(current_logits / t, dim=1),
            F.softmax(stored_logits.unsqueeze(0) / t, dim=1),
            reduction="batchmean",
        ) * (t * t)

        net.zero_grad()
        loss.backward()

        with torch.no_grad():
            for module in net.modules():
                if hasattr(module, "weight_state") and hasattr(module, "linear"):
                    grad = module.linear.weight.grad
                    if grad is not None:
                        active = module.weight_state.get_active_mask()
                        module.linear.weight -= self.lr * grad * active

        net.zero_grad()
        return loss.item()


class DirectWriteStrategy:
    """Strategy B: cosine similarity gradient applied to originally-active weights.

    Uses versioned decoder to reconstruct from old sparse codes.
    No new recruitment triggered.
    """

    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha

    def consolidate_pattern(
        self,
        net,
        decoder: nn.Module,
        z: torch.Tensor,
        stored_logits: torch.Tensor,
        decoder_version_mgr,
        decoder_version: int,
    ):
        working_decoder = copy.deepcopy(decoder)
        decoder_version_mgr.load_into(working_decoder, decoder_version)

        h_recon = working_decoder(z.unsqueeze(0)).detach()
        current_logits = net.forward_head(h_recon)

        loss = -F.cosine_similarity(
            current_logits, stored_logits.unsqueeze(0), dim=1
        ).mean()

        net.zero_grad()
        loss.backward()

        with torch.no_grad():
            for module in net.modules():
                if hasattr(module, "weight_state") and hasattr(module, "linear"):
                    grad = module.linear.weight.grad
                    if grad is not None:
                        active = module.weight_state.get_active_mask()
                        module.linear.weight -= self.alpha * grad * active

        net.zero_grad()
        return loss.item()


class ConsolidationScheduler:
    """Runs offline consolidation every T gradient steps.

    Identifies high-retrieval-frequency patterns and applies the
    chosen strategy. Prunes low-frequency patterns afterward.
    """

    def __init__(
        self,
        period: int = 1000,
        tau_freq: float = 0.01,
        strategy: str = "distillation",
        strategy_kwargs: dict | None = None,
    ):
        self.period = period
        self.tau_freq = tau_freq
        self.step_count = 0

        kwargs = strategy_kwargs or {}
        if strategy == "distillation":
            self.strategy = DistillationStrategy(**kwargs)
        elif strategy == "direct_write":
            self.strategy = DirectWriteStrategy(**kwargs)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        self.strategy_name = strategy

    def step(self, net, memory_module) -> dict | None:
        self.step_count += 1
        if self.step_count % self.period != 0:
            return None
        return self.run(net, memory_module)

    def run(self, net, memory_module) -> dict:
        hopfield = memory_module.hopfield
        candidates = hopfield.get_consolidation_candidates(self.tau_freq)

        total_loss = 0.0
        n_consolidated = 0

        net.eval()
        for idx in candidates:
            z, dec_ver, logits = hopfield.get_pattern(idx)
            z = z.to(next(net.parameters()).device)

            if logits is None:
                continue
            logits = logits.to(z.device)

            if isinstance(self.strategy, DistillationStrategy):
                loss = self.strategy.consolidate_pattern(
                    net, memory_module.decoder, z, logits,
                )
            else:
                loss = self.strategy.consolidate_pattern(
                    net, memory_module.decoder, z, logits,
                    memory_module.decoder_versions, dec_ver,
                )

            total_loss += loss
            n_consolidated += 1

        # Prune low-frequency patterns
        n_pruned = 0
        counts = hopfield.retrieval_counts[: hopfield.num_stored]
        if counts.sum() > 0:
            normalized = counts / counts.sum()
            to_prune = (normalized < self.tau_freq / 10).nonzero(as_tuple=True)[0]
            for idx in sorted(to_prune.tolist(), reverse=True):
                hopfield.remove_pattern(idx)
                n_pruned += 1

        hopfield.reset_retrieval_counts()
        net.train()

        return {
            "consolidated": n_consolidated,
            "pruned": n_pruned,
            "avg_loss": total_loss / max(n_consolidated, 1),
            "patterns_remaining": hopfield.num_stored,
        }
