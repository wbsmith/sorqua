import torch
import torch.nn as nn


class MaskedOptimizer:
    """Zeros gradients and weight decay for silent weights before stepping.

    Defense in depth: the masked forward pass already produces zero
    gradients for silent weights via s.detach() * w, but this wrapper
    enforces it explicitly. Also prevents AdamW weight decay from
    eroding silent weight values before they commit.

    Supports MLP layers (.linear.weight), conv layers (.conv.weight),
    and transformer attention layers (via attn_weight_states property).
    """

    def __init__(self, optimizer: torch.optim.Optimizer, network):
        self.optimizer = optimizer
        self.network = network

    def step(self):
        silent_params = set()

        # MLP and conv layers
        if hasattr(self.network, 'ltn_layers'):
            for layer in self.network.ltn_layers:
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
                    silent_params.add(id(weight))

        # Transformer attention layers
        if hasattr(self.network, 'attn_weight_states'):
            for linear, ws in self.network.attn_weight_states:
                if linear.weight.grad is not None:
                    silent = ws.get_silent_mask()
                    linear.weight.grad[silent] = 0.0
                    silent_params.add(id(linear.weight))

        # Zero weight decay for silent weights: save values before step,
        # restore after step. This prevents AdamW from decaying silent
        # weights toward zero before they commit.
        saved = {}
        for group in self.optimizer.param_groups:
            if group.get('weight_decay', 0) > 0:
                for p in group['params']:
                    if id(p) in silent_params:
                        saved[id(p)] = p.data.clone()

        self.optimizer.step()

        # Restore silent weight values (undo weight decay)
        for group in self.optimizer.param_groups:
            if group.get('weight_decay', 0) > 0:
                for p in group['params']:
                    if id(p) in saved:
                        # Find the silent mask for this param
                        mask = self._get_silent_mask(p)
                        if mask is not None:
                            p.data[mask] = saved[id(p)][mask]

    def _get_silent_mask(self, param):
        if hasattr(self.network, 'ltn_layers'):
            for layer in self.network.ltn_layers:
                w = None
                if hasattr(layer, "conv"):
                    w = layer.conv.weight
                elif hasattr(layer, "linear"):
                    w = layer.linear.weight
                if w is not None and id(w) == id(param):
                    if hasattr(layer, "weight_state"):
                        return layer.weight_state.get_silent_mask()
                    return layer.silent_mask
        if hasattr(self.network, 'attn_weight_states'):
            for linear, ws in self.network.attn_weight_states:
                if id(linear.weight) == id(param):
                    return ws.get_silent_mask()
        return None

    def zero_grad(self):
        self.optimizer.zero_grad()

    @property
    def param_groups(self):
        return self.optimizer.param_groups
