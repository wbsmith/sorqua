import torch
import torch.nn as nn
import torch.nn.functional as F

from .accumulator import CoincidenceAccumulator
from .frontier import ActiveFrontierTracker
from .weight_state import WeightStateManager


class LTNLayer(nn.Module):
    """Linear layer with two-key recruitment dynamics.

    Forward pass uses effective weight s.detach() * w so gradients
    flow to w (for recruited weights only) but never to s.
    Activation function is applied inside the layer so that
    post-synaptic activations used by the accumulator reflect
    true unit activity, not raw linear output.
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

        self._pre_act: torch.Tensor | None = None
        self._post_act: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._pre_act = x.detach()

        mask = self.weight_state.get_active_mask()
        effective_weight = mask * self.linear.weight
        output = F.linear(x, effective_weight, self.linear.bias)

        if self.activation is not None:
            output = self.activation(output)

        self._post_act = output.detach()
        return output

    def update_recruitment(self, delta: float):
        if self._pre_act is None:
            return

        silent_mask = self.weight_state.get_silent_mask()
        frontier = self.frontier_tracker.compute(
            self._pre_act, self._post_act, silent_mask
        )

        recruit_mask = self.accumulator.update(
            self._pre_act, self._post_act, delta, frontier
        )

        if recruit_mask.any():
            self.weight_state.recruit(recruit_mask)

        self._pre_act = None
        self._post_act = None

    @property
    def recruited_fraction(self) -> float:
        return self.weight_state.recruited_fraction


class LTNNetwork(nn.Module):
    """Multi-layer LTN."""

    def __init__(
        self,
        layer_sizes: list[int],
        activation: str = "relu",
        tau_act: float = 0.1,
        lambda_decay: float = 0.9,
        threshold: float | list[float] = 0.5,
        initial_sparsity: float = 0.0,
        seed: int = 0,
    ):
        super().__init__()
        act_cls = {"relu": nn.ReLU, "gelu": nn.GELU}[activation]
        n_layers = len(layer_sizes) - 1

        if isinstance(threshold, (int, float)):
            thresholds = [float(threshold)] * n_layers
        else:
            thresholds = list(threshold)
            assert len(thresholds) == n_layers

        self.ltn_layers = nn.ModuleList()
        for i in range(n_layers):
            is_last = i == n_layers - 1
            self.ltn_layers.append(
                LTNLayer(
                    layer_sizes[i],
                    layer_sizes[i + 1],
                    activation=None if is_last else act_cls(),
                    tau_act=tau_act,
                    lambda_decay=lambda_decay,
                    threshold=thresholds[i],
                )
            )

        if initial_sparsity > 0:
            rng = torch.Generator().manual_seed(seed)
            for layer in self.ltn_layers:
                layer.weight_state.seed(initial_sparsity, generator=rng)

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

    def get_layer_stats(self) -> list[dict]:
        return [
            {
                "layer": i,
                "recruited": layer.weight_state.num_recruited,
                "silent": layer.weight_state.num_silent,
                "total": layer.weight_state.total,
                "recruited_frac": layer.weight_state.recruited_fraction,
            }
            for i, layer in enumerate(self.ltn_layers)
        ]
