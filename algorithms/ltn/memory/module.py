from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .comparator import NoveltyComparator
from .consolidation import ConsolidationScheduler
from .hopfield import SparseHopfieldMemory
from .pattern_sep import DecoderVersionManager, LearnedDecoder, PatternSeparationLayer


class MemoryModule(nn.Module):
    """Full hippocampal memory module.

    Integrates pattern separation, Hopfield associative memory,
    novelty comparator, learned decoder, and consolidation scheduling.
    """

    def __init__(
        self,
        d: int,
        D: int = 4096,
        k: int | None = None,
        random_fraction: float = 0.5,
        capacity: int = 500,
        beta: float = 8.0,
        delta_write: float = 0.3,
        consolidation_period: int = 1000,
        consolidation_strategy: str = "distillation",
        consolidation_kwargs: dict | None = None,
    ):
        super().__init__()
        if k is None:
            k = max(1, int(D * 0.03))

        self.delta_write = delta_write

        self.pattern_sep = PatternSeparationLayer(d, D, k, random_fraction)
        self.decoder = LearnedDecoder(D, d)
        self.hopfield = SparseHopfieldMemory(D, capacity, beta)
        self.comparator = NoveltyComparator()
        self.decoder_versions = DecoderVersionManager()

        self.consolidation = ConsolidationScheduler(
            period=consolidation_period,
            strategy=consolidation_strategy,
            strategy_kwargs=consolidation_kwargs,
        )

        self.decoder_versions.checkpoint(self.decoder)

        self._delta_history: list[float] = []
        self._delta_above_write: int = 0
        self._delta_total: int = 0

    def compute_delta(self, h: torch.Tensor) -> tuple[float, torch.Tensor]:
        """Compute novelty δ from penultimate representation h.

        Returns (δ scalar, z sparse code for reconstruction loss).
        """
        h_det = h.detach()
        z = self.pattern_sep(h_det)

        if self.hopfield.num_stored == 0:
            delta = 1.0
        else:
            z_star = self.hopfield.retrieve(z.detach())
            delta = self.comparator.compute_delta(z, z_star)

        self._delta_history.append(delta)
        self._delta_total += 1
        if delta > self.delta_write:
            self._delta_above_write += 1
        self.hopfield.tick()

        return delta, z

    @torch.no_grad()
    def maybe_write(
        self,
        z: torch.Tensor,
        delta: float,
        logits: torch.Tensor | None = None,
    ):
        if delta > self.delta_write and z.size(0) > 0:
            idx = torch.randint(z.size(0), (1,)).item()
            sample_logits = logits[idx] if logits is not None else None
            self.hopfield.write(
                z[idx].detach(),
                self.decoder_versions.current_version - 1,
                sample_logits,
            )

    def reconstruction_loss(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        h_recon = self.decoder(z)
        return F.mse_loss(h_recon, h.detach())

    def consolidation_step(self, net: nn.Module) -> dict | None:
        return self.consolidation.step(net, self)

    def checkpoint_decoder(self) -> int:
        return self.decoder_versions.checkpoint(self.decoder)

    def get_diagnostics(self) -> dict:
        import statistics
        deltas = self._delta_history[-500:]
        diag = self.hopfield.get_diagnostics()
        diag.update({
            "delta_write_threshold": self.delta_write,
            "delta_mean": statistics.mean(deltas) if deltas else 0.0,
            "delta_std": statistics.stdev(deltas) if len(deltas) > 1 else 0.0,
            "delta_frac_above_write": self._delta_above_write / max(self._delta_total, 1),
        })
        return diag

    def reset_delta_stats(self):
        self._delta_history.clear()
        self._delta_above_write = 0
        self._delta_total = 0
