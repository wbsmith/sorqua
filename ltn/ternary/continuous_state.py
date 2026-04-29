from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TernaryLTNLayer(nn.Module):
    """LTN layer with continuous commitment state s_ij ∈ [-1, +1].

    Three structural states:
      silent      (s = 0):           absent, no contribution
      provisional (0 < |s| < 1-ε):   contributing scaled by evidence
      committed   (|s| >= 1-ε):      sealed, full contribution

    Accumulation is asymmetric: η_s+ for excitatory (positive product),
    η_s- for inhibitory (negative product), with η_s- < η_s+.
    Non-committed weights decay toward zero each step.
    Frontier eligibility requires adjacency to a committed weight.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        activation: nn.Module | None = None,
        tau_act: float = 0.1,
        eta_s_plus: float = 0.001,
        eta_s_minus: float = 0.0001,
        epsilon: float = 0.01,
        lambda_decay: float = 0.9,
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.activation = activation
        self.tau_act = tau_act
        self.eta_s_plus = eta_s_plus
        self.eta_s_minus = eta_s_minus
        self.epsilon = epsilon
        self.lambda_decay = lambda_decay
        self.target_rho: float | None = None

        shape = (out_features, in_features)
        self.register_buffer("state", torch.zeros(shape))
        self.register_buffer("sealed", torch.zeros(shape, dtype=torch.bool))

        self._pre_act: torch.Tensor | None = None
        self._post_act: torch.Tensor | None = None

        self._task_start_provisional: torch.Tensor | None = None
        self._commits = 0
        self._returns = 0

    @property
    def committed_mask(self) -> torch.Tensor:
        return self.sealed

    @property
    def provisional_mask(self) -> torch.Tensor:
        return (self.state.abs() > 1e-7) & ~self.sealed

    @property
    def silent_mask(self) -> torch.Tensor:
        return (self.state.abs() <= 1e-7) & ~self.sealed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._pre_act = x.detach()
        # clone() required: update_recruitment modifies state in-place
        # between forward and backward; detach alone shares memory
        effective_weight = self.state.detach().clone() * self.linear.weight
        output = F.linear(x, effective_weight, self.linear.bias)
        if self.activation is not None:
            output = self.activation(output)
        self._post_act = output.detach()
        return output

    @torch.no_grad()
    def update_recruitment(self, delta: float):
        if self._pre_act is None:
            return

        committed = self.committed_mask

        # Decay non-committed weights toward zero
        uncommitted = ~committed
        self.state[uncommitted] *= self.lambda_decay

        # Frontier: both endpoints must be active (AND, not OR).
        # Adjacency constraint deferred to conv layers — vacuous for FC
        # because random seeding makes every row/column adjacent.
        pre_active = self._pre_act.abs().mean(dim=0) > self.tau_act
        post_active = self._post_act.abs().mean(dim=0) > self.tau_act
        active_endpoints = post_active.unsqueeze(1) & pre_active.unsqueeze(0)

        frontier = uncommitted & active_endpoints

        # Co-activation product
        a_pre = self._pre_act.abs().mean(dim=0)
        a_post = self._post_act.abs().mean(dim=0)
        product = a_post.unsqueeze(1) * a_pre.unsqueeze(0) * delta

        # Asymmetric rates
        update = torch.where(
            product >= 0,
            self.eta_s_plus * product,
            self.eta_s_minus * product,
        )
        self.state += frontier.float() * update
        self.state.clamp_(-1.0, 1.0)

        # Seal weights that crossed the commitment threshold
        newly_sealed = (self.state.abs() >= 1 - self.epsilon) & ~self.sealed
        self.sealed |= newly_sealed

        self._pre_act = None
        self._post_act = None

    def adapt_epsilon(self) -> float:
        """Adjust ε to hit target committed fraction.

        Called after each epoch. If too many weights committed, raise the
        bar (shrink ε). If too few, lower it (grow ε). Returns current ε.
        """
        if self.target_rho is None:
            return self.epsilon
        committed_frac = self.committed_mask.float().mean().item()
        if committed_frac > self.target_rho * 1.1:
            self.epsilon *= 0.95
        elif committed_frac < self.target_rho * 0.9:
            self.epsilon *= 1.05
        self.epsilon = max(0.001, min(0.999, self.epsilon))
        return self.epsilon

    def seed(self, fraction: float, generator: torch.Generator | None = None):
        mask = torch.rand(self.state.shape, generator=generator) < fraction
        device_mask = mask.to(self.state.device)
        self.state[device_mask] = 1.0
        self.sealed[device_mask] = True

    def get_active_mask(self) -> torch.Tensor:
        return self.state.detach()

    def start_task_tracking(self):
        self._task_start_provisional = self.provisional_mask.clone()
        self._commits = 0
        self._returns = 0

    def end_task_tracking(self):
        if self._task_start_provisional is None:
            return
        was_prov = self._task_start_provisional
        self._commits = int((was_prov & self.committed_mask).sum().item())
        self._returns = int((was_prov & self.silent_mask).sum().item())

    def get_stats(self) -> dict:
        total = self.state.numel()
        committed = int(self.committed_mask.sum().item())
        provisional = int(self.provisional_mask.sum().item())
        silent = total - committed - provisional
        excitatory = int((self.state >= 1 - self.epsilon).sum().item())
        inhibitory = int((self.state <= -(1 - self.epsilon)).sum().item())
        return {
            "total": total,
            "committed": committed,
            "provisional": provisional,
            "silent": silent,
            "excitatory": excitatory,
            "inhibitory": inhibitory,
            "committed_frac": committed / total,
            "provisional_frac": provisional / total,
            "commits_this_task": self._commits,
            "returns_this_task": self._returns,
        }


class TernaryLTNNetwork(nn.Module):
    """Multi-layer ternary LTN. Same interface as LTNNetwork."""

    def __init__(
        self,
        layer_sizes: list[int],
        activation: str = "relu",
        tau_act: float = 0.1,
        eta_s_plus: float = 0.001,
        eta_s_minus: float = 0.0001,
        epsilon: float = 0.01,
        lambda_decay: float = 0.9,
        initial_sparsity: float = 0.0,
        seed: int = 0,
        threshold: float | list[float] = 0.5,
    ):
        super().__init__()
        act_cls = {"relu": nn.ReLU, "gelu": nn.GELU}[activation]
        n_layers = len(layer_sizes) - 1

        self.ltn_layers = nn.ModuleList()
        for i in range(n_layers):
            is_last = i == n_layers - 1
            self.ltn_layers.append(
                TernaryLTNLayer(
                    layer_sizes[i],
                    layer_sizes[i + 1],
                    activation=None if is_last else act_cls(),
                    tau_act=tau_act,
                    eta_s_plus=eta_s_plus,
                    eta_s_minus=eta_s_minus,
                    epsilon=epsilon,
                    lambda_decay=lambda_decay,
                )
            )

        if initial_sparsity > 0:
            rng = torch.Generator().manual_seed(seed)
            for layer in self.ltn_layers:
                layer.seed(initial_sparsity, generator=rng)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.ltn_layers:
            x = layer(x)
        return x

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.ltn_layers[:-1]:
            x = layer(x)
        return x

    def forward_head(self, h: torch.Tensor) -> torch.Tensor:
        return self.ltn_layers[-1](h)

    def update_recruitment(self, delta: float):
        for layer in self.ltn_layers:
            layer.update_recruitment(delta)

    def start_task_tracking(self):
        for layer in self.ltn_layers:
            layer.start_task_tracking()

    def end_task_tracking(self):
        for layer in self.ltn_layers:
            layer.end_task_tracking()

    def get_layer_stats(self) -> list[dict]:
        stats = []
        for i, layer in enumerate(self.ltn_layers):
            s = layer.get_stats()
            s["layer"] = i
            s["recruited"] = s["committed"] + s["provisional"]
            s["recruited_frac"] = s["committed_frac"] + s["provisional_frac"]
            stats.append(s)
        return stats
