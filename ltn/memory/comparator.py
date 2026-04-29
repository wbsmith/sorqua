from __future__ import annotations

import torch


class NoveltyComparator:
    """Computes novelty δ via Jaccard distance over support sets.

    δ = 1 - |supp(z) ∩ supp(z*)| / |supp(z) ∪ supp(z*)|

    Stable for sparse TopK codes because it depends only on which
    indices are nonzero, not on their magnitudes.
    """

    @staticmethod
    @torch.no_grad()
    def compute_delta(z: torch.Tensor, z_star: torch.Tensor) -> float:
        supp_z = z != 0
        supp_zs = z_star != 0

        intersection = (supp_z & supp_zs).float().sum(dim=-1)
        union = (supp_z | supp_zs).float().sum(dim=-1).clamp(min=1)

        jaccard = intersection / union
        delta = (1.0 - jaccard).mean().item()
        return min(max(delta, 0.0), 1.0)
