import torch


class ActiveFrontierTracker:
    """Identifies silent weights eligible for accumulator update.

    A weight enters the frontier when at least one endpoint unit had
    activation magnitude above τ_act in the current forward pass.
    """

    def __init__(self, tau_act: float = 0.1):
        self.tau_act = tau_act

    def compute(
        self,
        pre_act: torch.Tensor,
        post_act: torch.Tensor,
        silent_mask: torch.Tensor,
    ) -> torch.Tensor:
        pre_active = pre_act.abs().mean(dim=0) > self.tau_act
        post_active = post_act.abs().mean(dim=0) > self.tau_act
        endpoint_active = post_active.unsqueeze(1) | pre_active.unsqueeze(0)
        return silent_mask & endpoint_active
