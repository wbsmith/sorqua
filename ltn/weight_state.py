import torch
import torch.nn as nn


class WeightStateManager(nn.Module):
    """Binary recruitment state for a weight matrix.

    s_ij ∈ {0, 1}. Once recruited (1), permanently sealed.
    """

    def __init__(self, shape: tuple[int, int]):
        super().__init__()
        self.register_buffer("state", torch.zeros(shape, dtype=torch.bool))

    def get_active_mask(self) -> torch.Tensor:
        return self.state.float().detach()

    def get_silent_mask(self) -> torch.Tensor:
        return ~self.state

    def recruit(self, mask: torch.Tensor):
        self.state |= mask.bool()

    def seed(self, fraction: float, generator: torch.Generator | None = None):
        """Randomly recruit an initial fraction of weights."""
        mask = torch.rand(self.state.shape, generator=generator) < fraction
        self.state |= mask.to(self.state.device)

    @property
    def num_recruited(self) -> int:
        return int(self.state.sum().item())

    @property
    def num_silent(self) -> int:
        return int((~self.state).sum().item())

    @property
    def total(self) -> int:
        return self.state.numel()

    @property
    def recruited_fraction(self) -> float:
        return self.num_recruited / self.total if self.total > 0 else 0.0
