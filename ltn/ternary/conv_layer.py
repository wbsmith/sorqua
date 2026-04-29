"""Ternary convolutional layer with per-weight recruitment state.

This is the core building block for native LTN on convolutional networks.
Each individual weight in the conv kernel has its own commitment state
s ∈ [-1, +1], so for a Conv2d(64, 128, 3) the state tensor has shape
[128, 64, 3, 3] — one scalar per weight, not per filter or per channel.

The forward pass computes: output = conv2d(input, s * w, ...)
where s is detached from the gradient graph. This means:
  - Gradients flow to w but never to s (structural/parametric decoupling)
  - Silent weights (s ≈ 0) contribute nothing and receive zero gradient
  - Provisional weights (0 < |s| < 1-ε) contribute proportionally
  - Committed weights (|s| >= 1-ε) contribute fully and are permanently sealed

The structural learning dynamics (updating s) are driven by a Hebbian-like
co-activation signal: how strongly are the input and output channels of
this weight simultaneously active? This is multiplied by the global
novelty signal δ to implement the two-key gate.

IMPORTANT LIMITATION (current implementation):
  Co-activation is computed at the CHANNEL level — all spatial positions
  within a single (out_channel, in_channel) pair receive the SAME update.
  This means a 3×3 kernel's 9 positions are not individually differentiated
  by the recruitment signal. Differentiation comes only from initial seeding
  randomness and noise.

  A position-aware version would use F.unfold to compute per-position
  co-activation (how active is this specific spatial offset?), but at
  O(batch × out_c × in_c × kH × kW × spatial) cost per step. This is
  noted in comments where it would be inserted.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TernaryConvLayer(nn.Module):
    """Conv2d with per-weight ternary recruitment state s ∈ [-1, +1].

    The state tensor has the same shape as the conv weight:
    [out_channels, in_channels, kernel_h, kernel_w].

    Each weight transitions through three phases:
      silent      → s = 0, contributes nothing
      provisional → 0 < |s| < 1-ε, contributes proportionally to evidence
      committed   → |s| >= 1-ε, sealed permanently at full contribution

    Args:
        in_channels: number of input feature map channels
        out_channels: number of output feature map channels
        kernel_size: size of the conv kernel (int or tuple)
        stride: conv stride
        padding: conv padding
        bias: whether to include a bias term (usually False when using batchnorm)
        eta_s_plus: structural learning rate for excitatory accumulation
                    (when co-activation product is positive → weight should activate)
        eta_s_minus: structural learning rate for inhibitory accumulation
                     (when product is negative → weight should suppress).
                     Must be <= eta_s_plus. Set to 0 for excitatory-only.
        epsilon: seal threshold. Weight commits when |s| >= 1 - epsilon.
                 Lower epsilon = harder to commit. epsilon=0.5 means commit at |s|>=0.5.
        lambda_decay: per-step multiplicative decay for non-committed weights.
                      Provisional weights that stop receiving evidence decay toward zero
                      (return to silence). Higher = slower decay = longer provisional window.
        tau_act: activation threshold for frontier eligibility. Both input and output
                 channel must exceed this (AND condition) for a weight to be updated.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = False,
        eta_s_plus: float = 0.05,
        eta_s_minus: float = 0.0,
        epsilon: float = 0.5,
        lambda_decay: float = 0.9,
        tau_act: float = 0.1,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, bias=bias,
        )
        self.eta_s_plus = eta_s_plus
        self.eta_s_minus = eta_s_minus
        self.epsilon = epsilon
        self.lambda_decay = lambda_decay
        self.target_rho: float | None = None
        self.tau_act = tau_act

        # Recruitment state: same shape as weight [out_c, in_c, kH, kW].
        # Initialized to zero (all silent). Initial seeding sets some to 1.0.
        self.register_buffer("state", torch.zeros_like(self.conv.weight))
        # Permanent seal flag: once True, never reverts. Separate from
        # state so that adaptive ε changes don't "uncommit" weights.
        self.register_buffer("sealed", torch.zeros_like(self.conv.weight, dtype=torch.bool))

        # Stored activations for the co-activation computation.
        # These are detached — never part of the gradient graph.
        self._pre_act: torch.Tensor | None = None   # [batch, in_c, H, W]
        self._post_act: torch.Tensor | None = None   # [batch, out_c, H', W']

        # Per-task tracking for commit/return diagnostics
        self._task_start_provisional: torch.Tensor | None = None
        self._commits = 0
        self._returns = 0

    # -----------------------------------------------------------------
    # Properties: masks for the three structural states
    # -----------------------------------------------------------------

    @property
    def committed_mask(self) -> torch.Tensor:
        """Boolean mask: True where permanently sealed."""
        return self.sealed

    @property
    def provisional_mask(self) -> torch.Tensor:
        """Boolean mask: True where 0 < |s| and not sealed."""
        return (self.state.abs() > 1e-7) & ~self.sealed

    @property
    def silent_mask(self) -> torch.Tensor:
        """Boolean mask: True where |s| ≈ 0 and not sealed."""
        return (self.state.abs() <= 1e-7) & ~self.sealed

    # -----------------------------------------------------------------
    # Forward pass
    # -----------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Masked conv forward: output = conv2d(input, s * w, ...).

        The .clone() is required because update_recruitment() modifies
        self.state in-place between forward and backward. Without clone,
        the detached tensor shares memory with state, and in-place ops
        would corrupt the computation graph's saved tensors.
        """
        self._pre_act = x.detach()

        # s is detached → gradients flow to w only, never to s.
        # The multiplication s * w means:
        #   - silent weights (s=0): effective weight = 0, gradient = 0
        #   - provisional weights (s=0.3): effective weight = 0.3*w, gradient scaled by 0.3
        #   - committed weights (s=1): effective weight = w, full gradient
        effective_weight = self.state.detach().clone() * self.conv.weight

        output = F.conv2d(
            x, effective_weight, self.conv.bias,
            self.conv.stride, self.conv.padding,
        )

        self._post_act = output.detach()
        return output

    # -----------------------------------------------------------------
    # Structural dynamics (recruitment)
    # -----------------------------------------------------------------

    @torch.no_grad()
    def update_recruitment(self, delta: float):
        """Update commitment states based on co-activation × novelty.

        This is the core structural learning rule. For each non-committed
        weight, it:
          1. Decays s toward zero (evidence fades without reinforcement)
          2. Checks if both endpoint channels are active (frontier condition)
          3. Accumulates evidence: s += η * co_activation * δ
          4. Clamps s to [-1, +1]

        The two-key gate: co_activation alone (local signal) doesn't
        trigger recruitment. δ alone (global signal) doesn't trigger
        recruitment. Only their product, sustained over time against
        decay, eventually commits a weight.
        """
        if self._pre_act is None:
            return

        committed = self.committed_mask
        uncommitted = ~committed

        # ---- Step 1: Decay ----
        # Non-committed weights drift toward zero each step.
        # This is what makes provisional states temporary: without
        # sustained evidence, a provisional weight returns to silence.
        # Decay rate 0.99 means ~1% loss per step, half-life ~69 steps.
        self.state[uncommitted] *= self.lambda_decay

        # ---- Step 2: Compute channel-level co-activation ----
        # Average activation magnitude per channel across batch and spatial dims.
        # This collapses the spatial dimensions — all positions within a kernel
        # for the same (out_channel, in_channel) pair get the same signal.
        #
        # a_pre[i] = "how active is input channel i on average?"
        # a_post[o] = "how active is output channel o on average?"
        a_pre = self._pre_act.abs().mean(dim=(0, 2, 3))    # [in_c]
        a_post = self._post_act.abs().mean(dim=(0, 2, 3))  # [out_c]

        # ---- Step 3: Frontier condition ----
        # Both the input channel AND the output channel must be "active"
        # (above tau_act threshold) for the weight to be eligible for update.
        # This is the AND condition — stricter than OR, prevents updating
        # weights where only one endpoint is active.
        pre_active = a_pre > self.tau_act       # [in_c]
        post_active = a_post > self.tau_act     # [out_c]

        # Broadcast to 4D weight shape: [out_c, in_c, kH, kW]
        # A weight (o, i, h, w) is in the frontier if:
        #   - it's not yet committed
        #   - output channel o is active AND input channel i is active
        channel_active = (
            post_active[:, None, None, None] & pre_active[None, :, None, None]
        )
        frontier = uncommitted & channel_active

        # ---- Step 4: Compute evidence and accumulate ----
        # The co-activation product: how strongly are the two endpoints
        # simultaneously active? This is the Hebbian "fire together" signal.
        #
        # LIMITATION: co_act is the same for all spatial positions (h, w)
        # within a kernel for the same (o, i) pair. A position-aware version
        # would use F.unfold on the input and correlate with the output to
        # get per-position signal, but that's O(out_c × in_c × kH × kW × spatial).
        #
        # TODO: position-aware co-activation for spatial differentiation
        #   input_unfold = F.unfold(pre.abs(), kernel_size=self.conv.kernel_size,
        #                           stride=self.conv.stride, padding=self.conv.padding)
        #   co_act = einsum('bol,bikl->oik', post_flat.abs(), input_unfold) / N
        #   co_act = co_act.view(out_c, in_c, kH, kW)
        co_act = a_post[:, None, None, None] * a_pre[None, :, None, None]
        co_act = co_act.expand_as(self.state)

        product = co_act * delta

        # Asymmetric rates: excitatory accumulation (positive product) is
        # faster than inhibitory (negative product). This means weights
        # are recruited into active participation faster than they're
        # pushed into active suppression — the excitatory surround fills
        # in before the inhibitory surround sharpens it.
        update = torch.where(
            product >= 0,
            self.eta_s_plus * product,
            self.eta_s_minus * product,
        )

        # Apply update only to frontier weights, clamp to valid range
        self.state += frontier.float() * update
        self.state.clamp_(-1.0, 1.0)

        # Seal weights that crossed the commitment threshold.
        # Once sealed, a weight stays sealed permanently — the sealed
        # buffer is never cleared, even if ε changes later.
        newly_sealed = (self.state.abs() >= 1 - self.epsilon) & ~self.sealed
        self.sealed |= newly_sealed

        self._pre_act = None
        self._post_act = None

    # -----------------------------------------------------------------
    # Initialization
    # -----------------------------------------------------------------

    def adapt_epsilon(self) -> float:
        """Adjust ε to hit target committed fraction.

        Called after each epoch. Nudges ε toward the value that produces
        target_rho committed fraction. Self-calibrating across architectural
        regimes — MLP vs conv, different layer widths, different co-activation
        dynamics all converge to the same target density.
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
        """Randomly commit an initial fraction of weights.

        Seeded weights are set to s=1.0 (fully committed, excitatory).
        This provides the initial topology from which new recruitment
        grows — analogous to the brain's initial wiring before experience.
        Without seeding, all weights are silent and nothing can learn.
        """
        mask = torch.rand(self.state.shape, generator=generator) < fraction
        device_mask = mask.to(self.state.device)
        self.state[device_mask] = 1.0
        self.sealed[device_mask] = True

    # -----------------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------------

    def start_task_tracking(self):
        """Snapshot provisional weights at the start of a task."""
        self._task_start_provisional = self.provisional_mask.clone()
        self._commits = 0
        self._returns = 0

    def end_task_tracking(self):
        """Compare current state to task-start snapshot.

        Counts how many weights that were provisional at task start have:
          - committed: crossed the seal threshold (genuine recruitment)
          - returned to silence: decayed back to ~zero (refinement, not needed)
          - still provisional: still accumulating, haven't decided yet

        A high return rate (>20%) indicates genuine refinement — the
        mechanism is exploring the topology space. A low return rate
        means most provisionals just commit (smooth ramp, not exploration).
        """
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
        return {
            "total": total,
            "committed": committed,
            "provisional": provisional,
            "silent": silent,
            "excitatory": int((self.state >= 1 - self.epsilon).sum().item()),
            "inhibitory": int((self.state <= -(1 - self.epsilon)).sum().item()),
            "committed_frac": committed / total,
            "provisional_frac": provisional / total,
            "commits_this_task": self._commits,
            "returns_this_task": self._returns,
        }
