import torch
import torch.nn as nn


class CoincidenceAccumulator(nn.Module):
    """Two-key coincidence evidence accumulator.

    Accumulates a_i * a_j * δ for frontier weights only (signed).
    Decays all accumulators each step. Fires recruitment when |c_ij| > θ.
    Sign of c determines commitment direction (excitatory vs inhibitory).
    All inputs are detached from the main computation graph —
    structural dynamics are decoupled from task-loss gradients.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        lambda_decay: float = 0.9,
        threshold: float = 0.5,
    ):
        super().__init__()
        self.lambda_decay = lambda_decay
        self.threshold = threshold
        self.register_buffer("c", torch.zeros(shape))

    def update(
        self,
        pre_act: torch.Tensor,
        post_act: torch.Tensor,
        delta: float,
        frontier_mask: torch.Tensor,
    ) -> torch.Tensor:
        pre_act = pre_act.detach()
        post_act = post_act.detach()

        self.c *= self.lambda_decay

        a_pre = pre_act.mean(dim=0)
        a_post = post_act.mean(dim=0)
        co_act = a_post.unsqueeze(1) * a_pre.unsqueeze(0)

        evidence = (1 - self.lambda_decay) * co_act * delta
        self.c += frontier_mask.float() * evidence

        recruit_mask = self.c.abs() > self.threshold
        self.c[recruit_mask] = 0.0

        return recruit_mask
