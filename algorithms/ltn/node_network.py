"""LTN network with two-level topology: node states + edge states.

Node states gate activations at the unit level (coarse topology).
Edge states gate weights at the connection level (fine topology).
The two levels use different information sources — see node_state.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .accumulator import CoincidenceAccumulator
from .frontier import ActiveFrontierTracker
from .node_state import NodeStateManager
from .weight_state import WeightStateManager


class NodeLTNLayer(nn.Module):
    """Linear layer with node-state AND edge-state recruitment.

    Forward pass: output = activation(node_state * (edge_state * w) @ x)
    Both node_state and edge_state are detached — gradients flow to w only.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        activation: nn.Module | None = None,
        tau_act: float = 0.1,
        lambda_decay: float = 0.9,
        threshold: float = 0.5,
        # Node state params
        eta_n: float = 0.01,
        lambda_n: float = 0.9,
        theta_n: float = 0.3,
        seal_eps_n: float = 0.1,
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.activation = activation

        # Edge-level state (existing machinery, unchanged)
        shape = (out_features, in_features)
        self.weight_state = WeightStateManager(shape)
        self.frontier_tracker = ActiveFrontierTracker(tau_act=tau_act)
        self.accumulator = CoincidenceAccumulator(
            shape, lambda_decay=lambda_decay, threshold=threshold
        )

        # Node-level state (new)
        self.node_state = NodeStateManager(
            out_features,
            eta_n=eta_n, lambda_n=lambda_n,
            theta_n=theta_n, seal_eps=seal_eps_n,
        )

        self._pre_act: torch.Tensor | None = None
        self._post_act: torch.Tensor | None = None
        # Store raw activation before node gating for gradient sign collection
        self._raw_act: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._pre_act = x.detach()

        # Edge-gated forward
        mask = self.weight_state.get_active_mask()
        effective_weight = mask * self.linear.weight
        output = F.linear(x, effective_weight, self.linear.bias)

        if self.activation is not None:
            output = self.activation(output)

        # Store raw activation before node gating (for gradient sign)
        self._raw_act = output.detach()

        # Node-gated output: scale by n_i (detached)
        output = self.node_state.apply(output)

        self._post_act = output.detach()
        return output

    def update_edge_recruitment(
        self, delta: float,
        node_state_pre: NodeStateManager | None = None,
    ):
        """Update edge-state accumulators with optional node eligibility gate."""
        if self._pre_act is None:
            return

        silent_mask = self.weight_state.get_silent_mask()
        frontier = self.frontier_tracker.compute(
            self._pre_act, self._post_act, silent_mask
        )

        # Two-level gate: restrict edge frontier to node-eligible connections
        if node_state_pre is not None:
            eligible = NodeStateManager.get_eligible_edge_mask(
                node_state_pre, self.node_state
            )
            frontier = frontier & eligible

        recruit_mask = self.accumulator.update(
            self._pre_act, self._post_act, delta, frontier
        )

        if recruit_mask.any():
            self.weight_state.recruit(recruit_mask)

    def update_node_recruitment(self, delta: float):
        """Update node-state accumulators. Call after forward, before backward."""
        if self._pre_act is None:
            return

        # Compute net input: weighted sum of committed upstream inputs
        net_input = NodeStateManager.compute_net_input(
            self._pre_act,
            self.linear.weight,
            self.weight_state.state,  # edge sealed mask (bool)
        )
        self.node_state.update_accumulators(net_input, delta)

    def collect_node_gradient_sign(self):
        """Collect gradient sign for provisional nodes. Call after backward."""
        if self._raw_act is None:
            return

        # Raw activation was stored with requires_grad=False (detached)
        # We need the gradient w.r.t. the raw activation.
        # Since raw_act is detached, we don't have its gradient directly.
        # Instead, we use the node-gated output's gradient relationship:
        # The gradient of the loss w.r.t. raw_act[i] is approximately
        # the gradient of loss w.r.t. the node-gated output divided by n_i.
        # For simplicity and robustness, we'll use the bias gradient as a proxy
        # for the gradient at each output node, since ∂L/∂b_i = ∂L/∂(pre_activation_i).
        # Actually — the clean approach: make raw_act require grad.
        # But that would mean we need to recompute. Let's use the bias gradient.
        if self.linear.bias is not None and self.linear.bias.grad is not None:
            # ∂L/∂bias_i ≈ mean over batch of ∂L/∂output_i (before node scaling)
            # This is the activation gradient we need.
            act_grad = self.linear.bias.grad.detach()
            raw_act_mean = self._raw_act.mean(dim=0)
            self.node_state.collect_gradient_sign(raw_act_mean, act_grad)

    def evolve_and_seal_nodes(self):
        """Evolve provisional node states and seal. Call after gradient collection."""
        self.node_state.evolve_and_seal()

    def clear_stored(self):
        self._pre_act = None
        self._post_act = None
        self._raw_act = None


class NodeLTNNetwork(nn.Module):
    """Multi-layer LTN with two-level (node + edge) topology."""

    def __init__(
        self,
        layer_sizes: list[int],
        activation: str = "relu",
        tau_act: float = 0.1,
        lambda_decay: float = 0.9,
        threshold: float | list[float] = 0.5,
        initial_sparsity: float = 0.0,
        seed: int = 0,
        # Node params
        eta_n: float = 0.01,
        lambda_n: float = 0.9,
        theta_n: float = 0.3,
        seal_eps_n: float = 0.1,
        node_initial_sparsity: float = 0.0,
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
                NodeLTNLayer(
                    layer_sizes[i], layer_sizes[i + 1],
                    activation=None if is_last else act_cls(),
                    tau_act=tau_act, lambda_decay=lambda_decay,
                    threshold=thresholds[i],
                    eta_n=eta_n, lambda_n=lambda_n,
                    theta_n=theta_n, seal_eps_n=seal_eps_n,
                )
            )

        # Seed edges
        if initial_sparsity > 0:
            rng = torch.Generator().manual_seed(seed)
            for layer in self.ltn_layers:
                layer.weight_state.seed(initial_sparsity, generator=rng)

        # Seed nodes (hidden layers only — output layer always fully active)
        if node_initial_sparsity > 0:
            rng = torch.Generator().manual_seed(seed + 1000)
            for layer in self.ltn_layers[:-1]:
                layer.node_state.seed(node_initial_sparsity, generator=rng)

        # Output layer: all nodes committed excitatory (must produce class logits)
        last = self.ltn_layers[-1]
        last.node_state.n[:] = 1.0
        last.node_state.sealed[:] = True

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
        """Full two-level recruitment update. Call after forward, before backward."""
        for i, layer in enumerate(self.ltn_layers):
            # Node recruitment first (coarse level)
            layer.update_node_recruitment(delta)
            # Edge recruitment with node eligibility gate
            node_pre = self.ltn_layers[i - 1].node_state if i > 0 else None
            layer.update_edge_recruitment(delta, node_state_pre=node_pre)

    def collect_gradient_signs(self):
        """Collect gradient signs for all layers. Call after backward."""
        for layer in self.ltn_layers:
            layer.collect_node_gradient_sign()
            layer.evolve_and_seal_nodes()
            layer.clear_stored()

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

    def start_task_tracking(self):
        for layer in self.ltn_layers:
            layer.node_state.start_task_tracking()

    def end_task_tracking(self):
        for layer in self.ltn_layers:
            layer.node_state.end_task_tracking()
