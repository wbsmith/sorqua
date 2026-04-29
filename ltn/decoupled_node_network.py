"""Decoupled node-state LTN: edge-first topology, node-consequent.

Edge recruitment discovers topology (unchanged from edge-ternary).
Node states are acquired as a CONSEQUENCE of edge commitment, not a
prerequisite. When a node's first edge commits, that node activates
and begins accumulating gradient sign evidence.

No random node seeding. No node gate on edge eligibility.
Node states characterise the committed topology; they don't gate it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .node_state import NodeStateManager
from .weight_state import WeightStateManager
from .frontier import ActiveFrontierTracker
from .accumulator import CoincidenceAccumulator


class DecoupledNodeLTNLayer(nn.Module):
    """Linear layer with edge-first recruitment + consequent node states.

    Edge recruitment is identical to the existing edge-ternary model.
    Node states activate when edges commit, then evolve via gradient sign.
    Node states gate activations (excitatory/inhibitory) but do NOT gate
    edge eligibility.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        activation: nn.Module | None = None,
        # Edge params (same as edge-ternary)
        tau_act: float = 0.1,
        lambda_decay: float = 0.9,
        threshold: float = 0.5,
        # Node params
        eta_n: float = 0.01,
        lambda_n: float = 0.9,
        theta_n: float = 0.01,
        seal_eps_n: float = 0.1,
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.activation = activation

        shape = (out_features, in_features)
        self.weight_state = WeightStateManager(shape)
        self.frontier_tracker = ActiveFrontierTracker(tau_act=tau_act)
        self.accumulator = CoincidenceAccumulator(
            shape, lambda_decay=lambda_decay, threshold=threshold
        )

        # Node states — all start silent, activated by edge commitment
        self.node_state = NodeStateManager(
            out_features,
            eta_n=eta_n, lambda_n=lambda_n,
            theta_n=theta_n, seal_eps=seal_eps_n,
        )

        self._pre_act: torch.Tensor | None = None
        self._post_act: torch.Tensor | None = None
        self._raw_act: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._pre_act = x.detach()

        # Edge-gated weight (identical to edge-ternary)
        mask = self.weight_state.get_active_mask()
        effective_weight = mask * self.linear.weight
        output = F.linear(x, effective_weight, self.linear.bias)

        if self.activation is not None:
            output = self.activation(output)

        self._raw_act = output.detach()

        # Node-gated activation (excitatory/inhibitory scaling)
        output = self.node_state.apply(output)

        self._post_act = output.detach()
        return output

    def update_edge_recruitment(self, delta: float, node_state_pre: NodeStateManager | None = None):
        """Update edge accumulators. No node eligibility gate."""
        if self._pre_act is None:
            return

        silent_mask = self.weight_state.get_silent_mask()
        frontier = self.frontier_tracker.compute(
            self._pre_act, self._post_act, silent_mask
        )
        # No node eligibility AND — edges recruit purely on co-activation

        recruit_mask = self.accumulator.update(
            self._pre_act, self._post_act, delta, frontier
        )

        if recruit_mask.any():
            self.weight_state.recruit(recruit_mask)

            # Data-driven node activation: when edges commit,
            # their endpoint nodes activate if still silent.
            # Post nodes (rows of this layer's weight matrix)
            post_nodes = recruit_mask.any(dim=1).nonzero(as_tuple=True)[0]
            self.node_state.activate_from_edges(post_nodes)

            # Pre nodes (columns — nodes in the previous layer)
            if node_state_pre is not None:
                pre_nodes = recruit_mask.any(dim=0).nonzero(as_tuple=True)[0]
                node_state_pre.activate_from_edges(pre_nodes)

    def collect_node_gradient_sign(self):
        """Collect gradient sign for provisional nodes."""
        if self._raw_act is None:
            return
        if self.linear.bias is not None and self.linear.bias.grad is not None:
            act_grad = self.linear.bias.grad.detach()
            raw_act_mean = self._raw_act.mean(dim=0)
            self.node_state.collect_gradient_sign(raw_act_mean, act_grad)

    def evolve_and_seal_nodes(self):
        self.node_state.evolve_and_seal()

    def clear_stored(self):
        self._pre_act = None
        self._post_act = None
        self._raw_act = None


class DecoupledNodeLTNNetwork(nn.Module):
    """Edge-first, node-consequent LTN network."""

    def __init__(
        self,
        layer_sizes: list[int],
        activation: str = "relu",
        # Edge params
        tau_act: float = 0.1,
        lambda_decay: float = 0.9,
        threshold: float | list[float] = 0.5,
        initial_sparsity: float = 0.0,
        seed: int = 0,
        # Node params
        eta_n: float = 0.01,
        lambda_n: float = 0.9,
        theta_n: float = 0.01,
        seal_eps_n: float = 0.1,
    ):
        super().__init__()
        act_cls = {"relu": nn.ReLU, "gelu": nn.GELU}[activation]
        n_layers = len(layer_sizes) - 1

        if isinstance(threshold, (int, float)):
            thresholds = [float(threshold)] * n_layers
        else:
            thresholds = list(threshold)

        self.ltn_layers = nn.ModuleList()
        for i in range(n_layers):
            is_last = i == n_layers - 1
            self.ltn_layers.append(
                DecoupledNodeLTNLayer(
                    layer_sizes[i], layer_sizes[i + 1],
                    activation=None if is_last else act_cls(),
                    tau_act=tau_act, lambda_decay=lambda_decay,
                    threshold=thresholds[i],
                    eta_n=eta_n, lambda_n=lambda_n,
                    theta_n=theta_n, seal_eps_n=seal_eps_n,
                )
            )

        # Seed edges only (no node seeding — nodes activate from edges)
        if initial_sparsity > 0:
            rng = torch.Generator().manual_seed(seed)
            for layer in self.ltn_layers:
                layer.weight_state.seed(initial_sparsity, generator=rng)

        # Output layer nodes always committed excitatory
        last = self.ltn_layers[-1]
        last.node_state.n[:] = 1.0
        last.node_state.sealed[:] = True

        # Activate nodes at seeded edge endpoints
        for i, layer in enumerate(self.ltn_layers):
            seeded = layer.weight_state.state
            if seeded.any():
                post_nodes = seeded.any(dim=1).nonzero(as_tuple=True)[0]
                layer.node_state.activate_from_edges(post_nodes)
                if i > 0:
                    pre_nodes = seeded.any(dim=0).nonzero(as_tuple=True)[0]
                    self.ltn_layers[i - 1].node_state.activate_from_edges(pre_nodes)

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
        for i, layer in enumerate(self.ltn_layers):
            node_pre = self.ltn_layers[i - 1].node_state if i > 0 else None
            layer.update_edge_recruitment(delta, node_state_pre=node_pre)

    def collect_gradient_signs(self):
        for layer in self.ltn_layers:
            layer.collect_node_gradient_sign()
            layer.evolve_and_seal_nodes()
            layer.clear_stored()

    def start_task_tracking(self):
        for layer in self.ltn_layers:
            layer.node_state.start_task_tracking()

    def end_task_tracking(self):
        for layer in self.ltn_layers:
            layer.node_state.end_task_tracking()

    def get_layer_stats(self) -> list[dict]:
        stats = []
        for i, layer in enumerate(self.ltn_layers):
            ws = layer.weight_state
            ns = layer.node_state.get_stats()
            s = {
                "layer": i,
                "recruited": ws.num_recruited,
                "silent": ws.num_silent,
                "total": ws.total,
                "recruited_frac": ws.recruited_fraction,
                **{f"node_{k}": v for k, v in ns.items()},
            }
            stats.append(s)
        return stats
