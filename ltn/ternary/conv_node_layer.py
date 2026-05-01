"""Ternary conv layer with per-channel node states.

Combines edge-state recruitment (per-weight ternary s_ij) with
node-state recruitment (per-channel ternary n_i). Edge states
determine which weights participate; node states determine
the channel's role (excitatory/inhibitory) via gradient sign.

For ReLU networks: edge-level inhibitory commitment cannot occur
(all co-activations non-negative). Inhibitory structure comes
from node states via gradient sign: a channel that is active
but consistently pushes the loss in the wrong direction commits
as inhibitory.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..node_state import NodeStateManager
from .conv_layer import TernaryConvLayer


class TernaryConvNodeLayer(TernaryConvLayer):
    """TernaryConvLayer + per-output-channel node states.

    Node states gate the output: output_c = n_c * conv_output_c.
    Nodes activate data-drivenly when their first edge commits
    (on_edge_committed callback).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = False,
        # Edge params
        eta_s_plus: float = 0.05,
        eta_s_minus: float = 0.0,
        epsilon: float = 0.5,
        lambda_decay: float = 0.9,
        tau_act: float = 0.1,
        # Node params
        eta_n: float = 0.005,
        lambda_n: float = 0.9,
        theta_n: float = 0.01,
        seal_eps_n: float = 0.7,
    ):
        super().__init__(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, bias=bias,
            eta_s_plus=eta_s_plus, eta_s_minus=eta_s_minus,
            epsilon=epsilon, lambda_decay=lambda_decay,
            tau_act=tau_act,
        )

        self.node_state = NodeStateManager(
            out_channels,
            eta_n=eta_n, lambda_n=lambda_n,
            theta_n=theta_n, seal_eps=seal_eps_n,
        )

        # Track previous sealed state to detect newly committed edges.
        # Initialized to all-False so the first call correctly identifies
        # initially seeded edges as newly committed.
        self.register_buffer(
            '_prev_sealed',
            torch.zeros_like(self.sealed, dtype=torch.bool),
        )

        self._raw_output: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._pre_act = x.detach()

        effective_weight = self.state.detach().clone() * self.conv.weight
        output = F.conv2d(
            x, effective_weight, self.conv.bias,
            self.conv.stride, self.conv.padding,
        )

        self._raw_output = output.detach()
        output = self.node_state.apply(output)
        self._post_act = output.detach()

        return output

    def update_recruitment(self, delta: float):
        """Update edge accumulators and recruit. Then activate nodes."""
        super().update_recruitment(delta)

        # Activate nodes whose edges just committed.
        # newly_sealed: edges that are sealed now but weren't last step.
        # For each such edge, its output channel's node enters provisional.
        newly_sealed = self.sealed & ~self._prev_sealed
        if newly_sealed.any():
            # dim=(1,2,3) collapses in_c, kH, kW → per output channel
            new_channels = newly_sealed.any(dim=(1, 2, 3)).nonzero(as_tuple=True)[0]
            self.node_state.activate_from_edges(new_channels)

        self._prev_sealed = self.sealed.clone()

    def collect_node_gradient_sign(self):
        """Collect gradient sign for provisional nodes."""
        if self._raw_output is None:
            return
        if self.conv.weight.grad is not None:
            # Per-channel gradient: mean gradient magnitude across spatial dims
            # Use the output gradient as proxy via the bias gradient
            # For conv without bias, compute from weight grad
            raw_mean = self._raw_output.mean(dim=(0, 2, 3))  # [out_c]

            # Gradient of loss w.r.t. pre-node-gating output
            # Approximate from weight gradient: sum over in_c and spatial
            weight_grad = self.conv.weight.grad.detach()
            # grad per output channel = sum of |grad| over (in_c, kH, kW)
            act_grad = weight_grad.mean(dim=(1, 2, 3))  # [out_c]

            self.node_state.collect_gradient_sign(raw_mean, act_grad)

    def evolve_and_seal_nodes(self, seal: bool = True):
        self.node_state.evolve_and_seal(seal=seal)

    def get_node_stats(self) -> dict:
        return self.node_state.get_stats()
