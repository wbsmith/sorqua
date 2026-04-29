import torch


class MaskedOptimizer:
    """Zeros gradients for silent weights before stepping.

    Defense in depth: the masked forward pass already produces zero
    gradients for silent weights via s.detach() * w, but this wrapper
    enforces it explicitly.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, network):
        self.optimizer = optimizer
        self.network = network

    def step(self):
        for layer in self.network.ltn_layers:
            # Conv layers use .conv.weight, FC layers use .linear.weight
            if hasattr(layer, "conv"):
                weight = layer.conv.weight
            elif hasattr(layer, "linear"):
                weight = layer.linear.weight
            else:
                continue

            if weight.grad is not None:
                if hasattr(layer, "weight_state"):
                    silent = layer.weight_state.get_silent_mask()
                else:
                    silent = layer.silent_mask
                weight.grad[silent] = 0.0
        self.optimizer.step()

    def zero_grad(self):
        self.optimizer.zero_grad()

    @property
    def param_groups(self):
        return self.optimizer.param_groups
