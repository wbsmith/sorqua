"""Ternary LTN ResNet-18 for CIFAR-sized inputs (32×32).

This wraps every conv layer in the ResNet with a TernaryConvLayer,
giving each individual weight its own recruitment state. The final
FC head uses TernaryLTNLayer from the MLP implementation.

Architecture notes:
  - CIFAR-adapted: initial conv is 3×3/stride 1 (not 7×7/stride 2),
    no max pooling. Standard for 32×32 inputs.
  - Residual connections: standard addition, no recruitment state.
    Each conv in the block has independent recruitment — the residual
    just adds the (potentially sparse) block output to the shortcut.
  - BatchNorm: standard, placed after each conv. BN adapts to the
    changing output distribution as recruitment grows.
  - Downsample shortcuts: 1×1 conv wrapped with TernaryConvLayer.
    These handle dimension changes between stages and participate
    in recruitment like any other conv.

The forward pass is standard ResNet — the LTN dynamics are entirely
in how the weights are masked (s * w) and how s evolves over time
via update_recruitment().
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .continuous_state import TernaryLTNLayer
from .conv_layer import TernaryConvLayer


class TernaryBasicBlock(nn.Module):
    """ResNet BasicBlock with ternary conv layers.

    Structure:
      x → conv1 → bn1 → relu → conv2 → bn2 → (+shortcut) → relu → out

    Both conv1 and conv2 have independent per-weight recruitment states.
    The shortcut is either identity (when dimensions match) or a 1×1
    ternary conv (when dimensions change between stages).
    """

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        eta_s_plus: float = 0.05,
        eta_s_minus: float = 0.0,
        epsilon: float = 0.5,
        lambda_decay: float = 0.9,
        tau_act: float = 0.1,
    ):
        super().__init__()
        # Common kwargs for all ternary conv layers in this block
        tkw = dict(
            eta_s_plus=eta_s_plus, eta_s_minus=eta_s_minus,
            epsilon=epsilon, lambda_decay=lambda_decay, tau_act=tau_act,
        )

        # Main path: two 3×3 convs
        self.conv1 = TernaryConvLayer(
            in_planes, planes, kernel_size=3,
            stride=stride, padding=1, bias=False, **tkw,
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = TernaryConvLayer(
            planes, planes, kernel_size=3,
            stride=1, padding=1, bias=False, **tkw,
        )
        self.bn2 = nn.BatchNorm2d(planes)

        # Shortcut: identity if dimensions match, 1×1 conv if not.
        # The 1×1 conv is also a TernaryConvLayer — it participates
        # in recruitment because it carries learned information about
        # how to project between feature dimensions.
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                TernaryConvLayer(
                    in_planes, planes, kernel_size=1,
                    stride=stride, bias=False, **tkw,
                ),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Main path
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        # Residual addition: no recruitment state here, just addition.
        # The shortcut output may be sparse (if using a 1×1 ternary conv)
        # but the addition itself is dense.
        out += self.shortcut(x)
        out = F.relu(out)
        return out

    def update_recruitment(self, delta: float):
        """Propagate recruitment update to all conv layers in this block."""
        self.conv1.update_recruitment(delta)
        self.conv2.update_recruitment(delta)
        for module in self.shortcut.modules():
            if isinstance(module, TernaryConvLayer):
                module.update_recruitment(delta)

    def get_conv_layers(self) -> list[TernaryConvLayer]:
        """Return all ternary conv layers for stat collection."""
        layers = [self.conv1, self.conv2]
        for module in self.shortcut.modules():
            if isinstance(module, TernaryConvLayer):
                layers.append(module)
        return layers


class TernaryResNet18(nn.Module):
    """CIFAR-adapted ResNet-18 with ternary recruitment on all conv layers.

    Every Conv2d in the network (including downsample 1×1 convs) has
    per-weight recruitment state. The final FC layer uses TernaryLTNLayer
    from the MLP implementation.

    The network provides the same interface as TernaryLTNNetwork:
      forward(), forward_features(), forward_head(),
      update_recruitment(), get_layer_stats(),
      start_task_tracking(), end_task_tracking()

    This allows it to be used as a drop-in replacement in LTNEWCTrainer.
    """

    def __init__(
        self,
        num_classes: int = 100,
        eta_s_plus: float = 0.05,
        eta_s_minus: float = 0.0,
        epsilon: float = 0.5,
        lambda_decay: float = 0.9,
        tau_act: float = 0.1,
        initial_sparsity: float = 0.05,
        seed: int = 42,
        target_rho: float | None = None,
    ):
        super().__init__()
        self.in_planes = 64

        # Store ternary kwargs for block construction
        self._tkw = dict(
            eta_s_plus=eta_s_plus, eta_s_minus=eta_s_minus,
            epsilon=epsilon, lambda_decay=lambda_decay, tau_act=tau_act,
        )

        # Initial conv: 3×3 for CIFAR (not 7×7 for ImageNet)
        # No max pooling — CIFAR images are already small (32×32)
        self.conv1 = TernaryConvLayer(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False,
            **self._tkw,
        )
        self.bn1 = nn.BatchNorm2d(64)

        # Four stages of residual blocks
        # Feature map sizes (CIFAR 32×32):
        #   stage 1: 32×32 × 64 channels
        #   stage 2: 16×16 × 128 channels (stride 2)
        #   stage 3: 8×8 × 256 channels (stride 2)
        #   stage 4: 4×4 × 512 channels (stride 2)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        # Global average pooling → 512-dim feature vector
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Final FC head: ternary linear layer (same as MLP LTN)
        self.fc = TernaryLTNLayer(
            512, num_classes, bias=True, activation=None,
            tau_act=tau_act, eta_s_plus=eta_s_plus,
            eta_s_minus=eta_s_minus, epsilon=epsilon,
            lambda_decay=lambda_decay,
        )

        # Seed initial recruitment
        if initial_sparsity > 0:
            rng = torch.Generator().manual_seed(seed)
            for layer in self._all_ternary_conv_layers():
                layer.seed(initial_sparsity, generator=rng)
            self.fc.seed(initial_sparsity, generator=rng)

        # Adaptive ε: set target_rho on all layers
        if target_rho is not None:
            for layer in self._all_ternary_conv_layers():
                layer.target_rho = target_rho
            self.fc.target_rho = target_rho

    def _make_layer(
        self, planes: int, num_blocks: int, stride: int,
    ) -> nn.Sequential:
        # First block may downsample (stride > 1 or channel change)
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(
                TernaryBasicBlock(
                    self.in_planes, planes, stride=s, **self._tkw,
                )
            )
            self.in_planes = planes
        return nn.Sequential(*layers)

    def _all_ternary_conv_layers(self) -> list[TernaryConvLayer]:
        """Collect all TernaryConvLayer instances in the network."""
        layers = [self.conv1]
        for stage in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in stage:
                layers.extend(block.get_conv_layers())
        return layers

    def adapt_epsilon(self) -> dict[str, float]:
        """Adjust ε on all layers to hit target committed fraction.

        Call after each epoch. Returns per-layer ε values for logging.
        """
        epsilons = {}
        for i, layer in enumerate(self._all_ternary_conv_layers()):
            eps = layer.adapt_epsilon()
            epsilons[f"conv_{i}"] = eps
        epsilons["fc"] = self.fc.adapt_epsilon()
        return epsilons

    def set_all_epsilon(self, epsilon: float):
        for layer in self._all_ternary_conv_layers():
            layer.epsilon = epsilon
        self.fc.epsilon = epsilon

    def set_per_layer_epsilon(self, epsilons: dict[str, float]):
        for i, layer in enumerate(self._all_ternary_conv_layers()):
            key = f"conv_{i}"
            if key in epsilons:
                layer.epsilon = epsilons[key]
        if "fc" in epsilons:
            self.fc.epsilon = epsilons["fc"]

    def reset_sealed(self):
        """Clear all seals. Used after warmup — s values are kept,
        only the sealed flags are reset so calibrated ε can take effect
        from a clean commitment state."""
        for layer in self._all_ternary_conv_layers():
            layer.sealed.zero_()
        self.fc.sealed.zero_()

    def reset_bn_stats(self):
        """Reset BatchNorm running statistics. Call at task boundaries
        to prevent BN from blending statistics across different
        recruitment regimes."""
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.reset_running_stats()

    def warmup_calibrate(
        self, task_loader, target_rho: float = 0.10,
        warmup_epochs: int = 2, device: torch.device = torch.device("cpu"),
    ) -> dict[str, float]:
        """Run warmup epochs with no commitment, then set per-layer ε
        from the observed s distribution.

        1. Set ε=1.0 so nothing seals (threshold |s|>=0 never fires
           because sealed buffer is checked, and we reset it).
        2. Run warmup_epochs of training — s values accumulate normally.
        3. Per layer, find the percentile that gives target_rho committed.
        4. Set per-layer ε and reset sealed buffer.
        """
        import torch.nn.functional as F

        # Phase 1: warmup — accumulate s, nothing seals
        self.set_all_epsilon(0.001)  # threshold = 0.999, almost nothing seals
        self.reset_sealed()          # clear any seals from initial seeding
        # Re-seed: seeded weights should have s=1.0 but NOT be sealed
        # during warmup — they participate in training but don't lock

        self.train()
        for epoch in range(warmup_epochs):
            for x, y in task_loader:
                x, y = x.to(device), y.to(device)
                out = self(x)
                loss = F.cross_entropy(out, y)
                delta = min(loss.item() / 4.6, 1.0)
                self.update_recruitment(delta)
                loss.backward()
                self.zero_grad()
            if device.type == "mps":
                torch.mps.synchronize()

        # Phase 2: measure s distribution, set per-layer ε
        epsilons = {}
        all_layers = self._all_ternary_conv_layers() + [self.fc]
        layer_names = [f"conv_{i}" for i in range(len(self._all_ternary_conv_layers()))] + ["fc"]

        for name, layer in zip(layer_names, all_layers):
            s_abs = layer.state.detach().abs().cpu().flatten()
            if len(s_abs) == 0:
                continue
            threshold = torch.quantile(s_abs, 1.0 - target_rho).item()
            eps = max(0.001, 1.0 - threshold)
            epsilons[name] = eps
            committed_would_be = (s_abs >= threshold).float().mean().item()
            print(f"  {name}: p{int((1-target_rho)*100)}={threshold:.6f}  "
                  f"ε={eps:.4f}  would_commit={100*committed_would_be:.1f}%",
                  flush=True)

        # Phase 3: apply calibrated ε, reset sealed, resume
        self.set_per_layer_epsilon(epsilons)
        self.reset_sealed()

        # Re-seal the initial seed weights (they have s=1.0 which is
        # above any reasonable threshold)
        for layer in all_layers:
            newly_sealed = layer.state.abs() >= 1 - layer.epsilon
            layer.sealed |= newly_sealed.to(layer.sealed.device)

        return epsilons

    # -----------------------------------------------------------------
    # Forward pass (standard ResNet, but with masked weights)
    # -----------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_features(x)
        return self.forward_head(h)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features: everything before the FC head.

        Returns a [batch, 512] tensor after global average pooling.
        """
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)  # [batch, 512]
        return out

    def forward_head(self, h: torch.Tensor) -> torch.Tensor:
        """Classification head: 512 → num_classes."""
        return self.fc(h)

    # -----------------------------------------------------------------
    # Structural dynamics
    # -----------------------------------------------------------------

    def update_recruitment(self, delta: float):
        """Propagate recruitment update to ALL ternary layers.

        Called once per training step, after the forward pass but before
        backward. Each conv layer and the FC head independently update
        their own recruitment states using the shared global δ signal.
        """
        self.conv1.update_recruitment(delta)
        for stage in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in stage:
                block.update_recruitment(delta)
        self.fc.update_recruitment(delta)

    # -----------------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------------

    def start_task_tracking(self):
        for layer in self._all_ternary_conv_layers():
            layer.start_task_tracking()
        self.fc.start_task_tracking()

    def end_task_tracking(self):
        for layer in self._all_ternary_conv_layers():
            layer.end_task_tracking()
        self.fc.end_task_tracking()

    def get_layer_stats(self) -> list[dict]:
        """Per-layer recruitment statistics.

        Returns one dict per conv layer (including shortcut 1×1 convs)
        plus one for the FC head. Each dict contains committed/provisional/
        silent counts and fractions, plus per-task commit/return counts.
        """
        stats = []
        all_convs = self._all_ternary_conv_layers()
        for i, layer in enumerate(all_convs):
            s = layer.get_stats()
            s["layer"] = i
            s["name"] = f"conv_{i}"
            s["recruited"] = s["committed"] + s["provisional"]
            s["recruited_frac"] = s["committed_frac"] + s["provisional_frac"]
            stats.append(s)

        # FC head
        fc_s = self.fc.get_stats()
        fc_s["layer"] = len(all_convs)
        fc_s["name"] = "fc"
        fc_s["recruited"] = fc_s["committed"] + fc_s["provisional"]
        fc_s["recruited_frac"] = fc_s["committed_frac"] + fc_s["provisional_frac"]
        stats.append(fc_s)

        return stats

    # -----------------------------------------------------------------
    # LTN interface compatibility
    # -----------------------------------------------------------------

    @property
    def ltn_layers(self):
        """Compatibility shim: MaskedOptimizer iterates over ltn_layers
        to zero silent weight gradients. We return all layers that have
        a silent_mask property.

        For conv layers, silent_mask is on the conv weight.
        For the FC layer, silent_mask is on the linear weight.
        """
        return self._all_ternary_conv_layers() + [self.fc]
