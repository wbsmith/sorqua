"""Ternary ResNet-18 with per-channel node states.

Every conv layer has both edge states (per-weight ternary) and
node states (per-output-channel ternary with gradient sign).
Node states are the mechanism for inhibitory structure in ReLU
networks — edge-level inhibition cannot occur because post-ReLU
activations are always non-negative.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv_node_layer import TernaryConvNodeLayer
from .continuous_state import TernaryLTNLayer


class TernaryNodeBasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1, **tkw):
        super().__init__()
        self.conv1 = TernaryConvNodeLayer(
            in_planes, planes, kernel_size=3,
            stride=stride, padding=1, bias=False, **tkw,
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = TernaryConvNodeLayer(
            planes, planes, kernel_size=3,
            stride=1, padding=1, bias=False, **tkw,
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                TernaryConvNodeLayer(
                    in_planes, planes, kernel_size=1,
                    stride=stride, bias=False, **tkw,
                ),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

    def get_conv_layers(self) -> list[TernaryConvNodeLayer]:
        layers = [self.conv1, self.conv2]
        for m in self.shortcut.modules():
            if isinstance(m, TernaryConvNodeLayer):
                layers.append(m)
        return layers


class TernaryNodeResNet18(nn.Module):
    """ResNet-18 with ternary edge + node states on all conv layers.

    CIFAR-adapted: 3x3 initial conv, no maxpool.
    Node states provide inhibitory channel commitment via gradient sign.
    """

    def __init__(
        self,
        num_classes: int = 100,
        # Edge params
        eta_s_plus: float = 0.05,
        eta_s_minus: float = 0.0,
        epsilon: float = 0.5,
        lambda_decay: float = 0.9,
        tau_act: float = 0.1,
        initial_sparsity: float = 0.05,
        seed: int = 42,
        # Node params
        eta_n: float = 0.005,
        lambda_n: float = 0.9,
        theta_n: float = 0.01,
        seal_eps_n: float = 0.7,
    ):
        super().__init__()
        self.in_planes = 64

        self._tkw = dict(
            eta_s_plus=eta_s_plus, eta_s_minus=eta_s_minus,
            epsilon=epsilon, lambda_decay=lambda_decay, tau_act=tau_act,
            eta_n=eta_n, lambda_n=lambda_n,
            theta_n=theta_n, seal_eps_n=seal_eps_n,
        )

        self.conv1 = TernaryConvNodeLayer(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False,
            **self._tkw,
        )
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

        # Seed initial edge recruitment and activate corresponding nodes
        if initial_sparsity > 0:
            rng = torch.Generator().manual_seed(seed)
            for layer in self._all_conv_layers():
                layer.seed(initial_sparsity, generator=rng)
                # Activate nodes for channels that have seeded edges
                seeded_channels = layer.sealed.any(dim=(1, 2, 3)).nonzero(as_tuple=True)[0]
                layer.node_state.activate_from_edges(seeded_channels)
                layer._prev_sealed = layer.sealed.clone()

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(TernaryNodeBasicBlock(
                self.in_planes, planes, stride=s, **self._tkw,
            ))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def _all_conv_layers(self) -> list[TernaryConvNodeLayer]:
        layers = [self.conv1]
        for stage in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in stage:
                layers.extend(block.get_conv_layers())
        return layers

    @property
    def ltn_layers(self):
        return self._all_conv_layers()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out

    def update_recruitment(self, delta: float):
        for layer in self._all_conv_layers():
            layer.update_recruitment(delta)

    def collect_gradient_signs(self, seal=True):
        """Collect gradient sign evidence and evolve node states.

        If seal=False, nodes evolve (n moves toward ±1 based on
        gradient sign) but don't permanently seal. This lets nodes
        find their polarity during warmup before locking in.
        """
        for layer in self._all_conv_layers():
            layer.collect_node_gradient_sign()
            layer.evolve_and_seal_nodes(seal=seal)

    def reset_bn_stats(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.reset_running_stats()

    def get_diagnostics(self) -> dict:
        """Per-layer edge and node diagnostics."""
        results = {}
        for i, layer in enumerate(self._all_conv_layers()):
            s = layer.state.detach()
            sealed = layer.sealed
            total = s.numel()
            committed = sealed.sum().item()
            provisional = layer.provisional_mask.sum().item()
            silent = layer.silent_mask.sum().item()

            # Edge sign (for ReLU, expect 100% excitatory)
            if committed > 0:
                edge_exc = (s[sealed] > 0).sum().item()
                edge_inh = (s[sealed] < 0).sum().item()
            else:
                edge_exc = edge_inh = 0

            # Node stats
            ns = layer.node_state.get_stats()

            results[f'conv_{i}'] = {
                'edge_committed': committed,
                'edge_total': total,
                'edge_committed_frac': committed / total,
                'edge_exc': edge_exc,
                'edge_inh': edge_inh,
                'provisional': provisional,
                'silent': silent,
                **{f'node_{k}': v for k, v in ns.items()},
            }
        return results

    def print_diagnostics(self, prefix=''):
        diag = self.get_diagnostics()
        total_edge_c = sum(d['edge_committed'] for d in diag.values())
        total_edge = sum(d['edge_total'] for d in diag.values())
        total_node_c = sum(d['node_committed_nodes'] for d in diag.values())
        total_node = sum(d['node_total_nodes'] for d in diag.values())
        total_node_inh = sum(d['node_inhibitory'] for d in diag.values())

        print(f'{prefix}Edges: {total_edge_c}/{total_edge} '
              f'({100*total_edge_c/total_edge:.1f}%) committed', flush=True)
        print(f'{prefix}Nodes: {total_node_c}/{total_node} committed '
              f'({total_node_inh} inhibitory, '
              f'{100*total_node_inh/max(total_node_c,1):.0f}%)', flush=True)

        for name, d in diag.items():
            if d['node_committed_nodes'] > 0:
                print(f'{prefix}  {name}: edges={d["edge_committed_frac"]:.1%} '
                      f'nodes={d["node_committed_nodes"]}/{d["node_total_nodes"]} '
                      f'(inh={d["node_inhibitory"]})', flush=True)
