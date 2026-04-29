from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatternSeparationLayer(nn.Module):
    """Projects penultimate representation h to high-dimensional sparse code z.

    W_DG is split into frozen random rows (orthogonalizing) and trainable
    rows (adaptive). TopK activation produces a sparse code where only k
    entries are nonzero. Gradients flow through the top-k values via the
    identity (straight-through for the selection, exact for the values).
    """

    def __init__(
        self,
        d: int,
        D: int,
        k: int,
        random_fraction: float = 0.5,
    ):
        super().__init__()
        self.d = d
        self.D = D
        self.k = k

        n_random = int(D * random_fraction)
        n_learned = D - n_random

        self.register_buffer(
            "W_random", torch.randn(n_random, d) / math.sqrt(d)
        )
        self.W_learned = nn.Parameter(
            torch.randn(n_learned, d) / math.sqrt(d)
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        W = torch.cat([self.W_random, self.W_learned], dim=0)
        proj = F.linear(h, W)

        _, topk_idx = proj.topk(self.k, dim=1)
        mask = torch.zeros_like(proj)
        mask.scatter_(1, topk_idx, 1.0)
        return proj * mask


class LearnedDecoder(nn.Module):
    """Reconstructs penultimate representation h from sparse code z.

    Trained online with reconstruction loss. Checkpointed periodically
    so consolidation uses the decoder matching each pattern's encoding time.
    """

    def __init__(self, D: int, d: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or max(D // 4, d)
        self.net = nn.Sequential(
            nn.Linear(D, hidden),
            nn.ReLU(),
            nn.Linear(hidden, d),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class DecoderVersionManager:
    """Stores decoder checkpoints keyed by version ID."""

    def __init__(self):
        self.versions: dict[int, dict] = {}
        self.current_version: int = 0

    def checkpoint(self, decoder: LearnedDecoder) -> int:
        vid = self.current_version
        self.versions[vid] = copy.deepcopy(decoder.state_dict())
        self.current_version += 1
        return vid

    def load_into(self, decoder: LearnedDecoder, version: int):
        decoder.load_state_dict(self.versions[version])

    def prune_before(self, min_version: int):
        self.versions = {
            v: s for v, s in self.versions.items() if v >= min_version
        }
