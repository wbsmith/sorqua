from __future__ import annotations

import torch


class CentroidTracker:
    """EMA centroid tracker for computing novelty δ without a memory module.

    Maintains per-class centroids in the penultimate representation space.
    Supports supervised δ (uses label) and unsupervised δ (nearest centroid).
    """

    def __init__(self, dim: int, num_classes: int, momentum: float = 0.99):
        self.dim = dim
        self.num_classes = num_classes
        self.momentum = momentum
        self.centroids = torch.zeros(num_classes, dim)
        self.counts = torch.zeros(num_classes)

    def to(self, device: torch.device) -> "CentroidTracker":
        self.centroids = self.centroids.to(device)
        self.counts = self.counts.to(device)
        return self

    @torch.no_grad()
    def update(self, h: torch.Tensor, y: torch.Tensor):
        h = h.detach()
        for c in y.unique():
            mask = y == c
            batch_mean = h[mask].mean(dim=0)
            if self.counts[c] == 0:
                self.centroids[c] = batch_mean
            else:
                self.centroids[c] = (
                    self.momentum * self.centroids[c]
                    + (1 - self.momentum) * batch_mean
                )
            self.counts[c] += mask.sum()

    def _max_inter_centroid_dist(self) -> float:
        active = self.counts > 0
        if active.sum() < 2:
            return 0.0
        ac = self.centroids[active]
        dists = torch.cdist(ac.unsqueeze(0), ac.unsqueeze(0)).squeeze(0)
        return dists.max().item()

    @torch.no_grad()
    def delta_supervised(self, h: torch.Tensor, y: torch.Tensor) -> float:
        """δ = mean over batch of ||h - μ_y|| / max inter-centroid distance."""
        max_d = self._max_inter_centroid_dist()
        if max_d == 0:
            return 1.0
        dists = (h.detach() - self.centroids[y]).norm(dim=1)
        return (dists / max_d).clamp(0, 1).mean().item()

    @torch.no_grad()
    def delta_unsupervised(self, h: torch.Tensor) -> float:
        """δ = mean over batch of min_c ||h - μ_c|| / max inter-centroid distance."""
        active = self.counts > 0
        if active.sum() == 0:
            return 1.0
        max_d = self._max_inter_centroid_dist()
        if max_d == 0:
            return 1.0
        ac = self.centroids[active]
        dists = torch.cdist(h.detach(), ac)
        min_dists = dists.min(dim=1).values
        return (min_dists / max_d).clamp(0, 1).mean().item()
