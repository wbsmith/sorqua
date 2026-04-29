from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseHopfieldMemory(nn.Module):
    """Fixed-capacity sparse associative memory with modern Hopfield retrieval.

    Retrieval: z* = softmax(β · Z^T · z_q) · Z
    Write gate: external (caller decides via δ > δ_write)
    Eviction: redundancy-based (highest Jaccard to nearest neighbor)
    """

    def __init__(self, D: int, capacity: int = 500, beta: float = 8.0):
        super().__init__()
        self.D = D
        self.capacity = capacity
        self.beta = beta

        self.register_buffer("patterns", torch.zeros(capacity, D))
        self.register_buffer("retrieval_counts", torch.zeros(capacity))
        self.register_buffer("stored_logits", torch.zeros(capacity, 0))

        self.decoder_versions: list[int] = []
        self.num_stored: int = 0
        self._logits_dim: int = 0

        self.total_writes: int = 0
        self.total_evictions: int = 0
        self.total_steps: int = 0

    def _init_logits(self, num_classes: int):
        if self._logits_dim != num_classes:
            self._logits_dim = num_classes
            self.stored_logits = torch.zeros(
                self.capacity, num_classes, device=self.patterns.device
            )

    @torch.no_grad()
    def write(
        self,
        z: torch.Tensor,
        decoder_version: int,
        logits: torch.Tensor | None = None,
    ):
        z = z.detach()
        if logits is not None:
            self._init_logits(logits.shape[-1])

        if self.num_stored >= self.capacity:
            self._evict_one()
            self.total_evictions += 1

        self.total_writes += 1
        idx = self.num_stored
        self.patterns[idx] = z
        self.retrieval_counts[idx] = 0.0
        if logits is not None:
            self.stored_logits[idx] = logits.detach()

        if idx < len(self.decoder_versions):
            self.decoder_versions[idx] = decoder_version
        else:
            self.decoder_versions.append(decoder_version)

        self.num_stored += 1

    @torch.no_grad()
    def retrieve(self, z_q: torch.Tensor) -> torch.Tensor:
        if self.num_stored == 0:
            return z_q

        batched = z_q.dim() > 1
        if not batched:
            z_q = z_q.unsqueeze(0)

        stored = self.patterns[: self.num_stored]
        sims = z_q @ stored.T
        weights = F.softmax(self.beta * sims, dim=1)

        self.retrieval_counts[: self.num_stored] += weights.sum(dim=0)

        z_star = weights @ stored
        return z_star if batched else z_star.squeeze(0)

    def get_consolidation_candidates(self, tau_freq: float) -> list[int]:
        counts = self.retrieval_counts[: self.num_stored]
        if counts.sum() == 0:
            return []
        normalized = counts / counts.sum()
        return (normalized > tau_freq).nonzero(as_tuple=True)[0].tolist()

    def get_pattern(self, idx: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        return (
            self.patterns[idx].clone(),
            self.decoder_versions[idx],
            self.stored_logits[idx].clone() if self._logits_dim > 0 else None,
        )

    def remove_pattern(self, idx: int):
        if idx >= self.num_stored:
            return
        last = self.num_stored - 1
        if idx != last:
            self.patterns[idx] = self.patterns[last]
            self.retrieval_counts[idx] = self.retrieval_counts[last]
            if self._logits_dim > 0:
                self.stored_logits[idx] = self.stored_logits[last]
            self.decoder_versions[idx] = self.decoder_versions[last]
        self.patterns[last] = 0
        self.retrieval_counts[last] = 0
        self.num_stored -= 1

    def reset_retrieval_counts(self):
        self.retrieval_counts.zero_()

    def tick(self):
        self.total_steps += 1

    @property
    def occupancy(self) -> float:
        return self.num_stored / self.capacity if self.capacity > 0 else 0.0

    @property
    def write_rate(self) -> float:
        return self.total_writes / max(self.total_steps, 1)

    def get_diagnostics(self) -> dict:
        return {
            "num_stored": self.num_stored,
            "capacity": self.capacity,
            "occupancy": self.occupancy,
            "total_writes": self.total_writes,
            "total_evictions": self.total_evictions,
            "total_steps": self.total_steps,
            "write_rate": self.write_rate,
        }

    @torch.no_grad()
    def _evict_one(self):
        if self.num_stored < 2:
            return

        stored = self.patterns[: self.num_stored]
        supports = stored != 0

        intersection = supports.float() @ supports.float().T
        sizes = supports.float().sum(dim=1)
        union = sizes.unsqueeze(1) + sizes.unsqueeze(0) - intersection
        jaccard = intersection / union.clamp(min=1)

        jaccard.fill_diagonal_(-1.0)
        max_j = jaccard.max(dim=1).values
        evict_idx = max_j.argmax().item()

        self.remove_pattern(evict_idx)
