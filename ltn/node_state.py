"""Node-state recruitment for LTN.

Adds a coarse-grained structural state per node (unit) above the existing
edge-state recruitment. The two levels use different information sources:

  Edge level:  Hebbian co-activation × δ  → "do these units co-activate?"
  Node level:  Hebbian net-input × δ (magnitude/timing)
               + accumulated gradient sign (excitatory vs inhibitory)

The gradient sign is a binary classifier, not an optimizer — it determines
commitment direction (±1) while the Hebbian accumulator determines timing.
The key invariant is preserved: ∂L/∂w never moves a structural state variable.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class NodeStateManager(nn.Module):
    """Per-node ternary state for a single layer.

    States:  0 = silent (contributes nothing downstream)
            (0,1) = provisional excitatory (scaled contribution)
            (-1,0) = provisional inhibitory (sign-flipped, scaled)
            +1 = committed excitatory (sealed, full contribution)
            -1 = committed inhibitory (sealed, sign-flipped)

    The sealed buffer is permanent and monotonic — once True, never reset.
    Always report committed fraction from sealed.float().mean(), never from
    a dynamic threshold check on n values.
    """

    def __init__(
        self,
        num_nodes: int,
        eta_n: float = 0.01,
        lambda_n: float = 0.9,
        theta_n: float = 0.3,
        seal_eps: float = 0.1,
    ):
        super().__init__()
        self.eta_n = eta_n
        self.lambda_n = lambda_n
        self.theta_n = theta_n
        self.seal_eps = seal_eps

        # Node state: continuous in [-1, +1]
        self.register_buffer("n", torch.zeros(num_nodes))
        # Hebbian accumulator for magnitude/timing
        self.register_buffer("c", torch.zeros(num_nodes))
        # Gradient sign accumulator over provisional window
        self.register_buffer("sign_accumulator", torch.zeros(num_nodes))
        self.register_buffer("sign_steps", torch.zeros(num_nodes, dtype=torch.long))
        # Permanent seal — monotonically True
        self.register_buffer("sealed", torch.zeros(num_nodes, dtype=torch.bool))

        # Per-task diagnostics
        self._task_start_provisional: torch.Tensor | None = None
        self._commits = 0
        self._returns = 0
        self._excitatory_commits = 0
        self._inhibitory_commits = 0

    # -----------------------------------------------------------------
    # Properties
    # -----------------------------------------------------------------

    @property
    def committed_mask(self) -> torch.Tensor:
        return self.sealed

    @property
    def provisional_mask(self) -> torch.Tensor:
        return (self.n != 0) & ~self.sealed

    @property
    def silent_mask(self) -> torch.Tensor:
        return (self.n == 0) & ~self.sealed

    @property
    def num_nodes(self) -> int:
        return self.n.shape[0]

    # -----------------------------------------------------------------
    # Step 1: Update accumulators (after forward, before backward)
    # -----------------------------------------------------------------

    @torch.no_grad()
    def update_accumulators(self, net_input: torch.Tensor, delta: float):
        """Update Hebbian accumulators for non-sealed nodes.

        net_input: [num_nodes] — weighted sum of committed upstream inputs
                   per node, averaged over batch. Detached.
        delta:     scalar novelty signal ∈ [0,1]
        """
        active = ~self.sealed

        # Decay + accumulate (Hebbian, no gradient)
        self.c[active] = (
            self.lambda_n * self.c[active]
            + (1 - self.lambda_n) * net_input[active].abs() * delta
        )

        # Silent nodes that cross threshold enter provisional state.
        # Enter with tiny positive value (1e-6) — negligible contribution.
        # True polarity (excitatory/inhibitory) is determined by gradient
        # sign accumulation over subsequent steps. The initial positive
        # bias is intentional: it ensures n != 0 so the node is classified
        # as provisional, not silent, while the sign accumulator gathers
        # evidence. Nodes heading inhibitory will cross zero during
        # evolution — this is intended behavior (see evolve_and_seal).
        newly_provisional = active & (self.n == 0) & (self.c > self.theta_n)
        self.n[newly_provisional] = 1e-6

    # -----------------------------------------------------------------
    # Step 2: Collect gradient sign (after backward)
    # -----------------------------------------------------------------

    @torch.no_grad()
    def collect_gradient_sign(
        self, activation: torch.Tensor, activation_grad: torch.Tensor
    ):
        """Accumulate sign(∂L/∂a_i · a_i) for provisional nodes.

        activation:      [num_nodes] detached forward activation
        activation_grad: [num_nodes] detached loss gradient w.r.t. activation

        The accumulated sign over the provisional window determines whether
        the node commits as excitatory (+1) or inhibitory (-1). More robust
        than the instantaneous sign at any single batch.
        """
        # Provisional = non-zero and not sealed. Uses != 0 (not > 0)
        # because a node heading toward inhibitory passes through zero
        # and enters negative territory while still provisional.
        provisional = (self.n != 0) & ~self.sealed

        if not provisional.any():
            return

        instant_sign = torch.sign(
            activation_grad[provisional] * activation[provisional]
        )
        self.sign_accumulator[provisional] += instant_sign
        self.sign_steps[provisional] += 1

    # -----------------------------------------------------------------
    # Step 3: Evolve and seal (after gradient sign collection)
    # -----------------------------------------------------------------

    @torch.no_grad()
    def evolve_and_seal(self):
        """Evolve provisional node states toward ±1 and seal at threshold."""
        # Uses != 0 for the same reason as collect_gradient_sign:
        # nodes heading inhibitory have n < 0 during their provisional journey.
        provisional = (self.n != 0) & ~self.sealed

        if not provisional.any():
            return

        # Determine direction from accumulated gradient sign
        steps = self.sign_steps[provisional].clamp(min=1).float()
        mean_sign = self.sign_accumulator[provisional] / steps
        direction = torch.sign(mean_sign)
        direction[direction == 0] = 1.0  # break ties excitatory

        # Evolve toward committed sign.
        # A node heading toward -1 passes through zero — this is INTENDED.
        # At n≈0 the node contributes nothing; it hasn't earned its
        # inhibitory role yet. The smooth zero-crossing is the ternary
        # state working as designed. Do not add a sign-snap here.
        self.n[provisional] += self.eta_n * direction
        self.n.clamp_(-1.0, 1.0)

        # Seal nodes that reached threshold
        newly_sealed = provisional & (self.n.abs() >= 1.0 - self.seal_eps)

        if newly_sealed.any():
            # Snap to ±1 based on accumulated sign
            ns_steps = self.sign_steps[newly_sealed].clamp(min=1).float()
            final_sign = torch.sign(self.sign_accumulator[newly_sealed] / ns_steps)
            final_sign[final_sign == 0] = 1.0
            self.n[newly_sealed] = final_sign

            self.sealed[newly_sealed] = True
            self.c[newly_sealed] = 0.0
            self.sign_accumulator[newly_sealed] = 0.0
            self.sign_steps[newly_sealed] = 0

    # -----------------------------------------------------------------
    # Forward pass: gate activations by node state
    # -----------------------------------------------------------------

    def apply(self, activation: torch.Tensor) -> torch.Tensor:
        """Scale activation by node state. Detached — no gradient to n.

        Silent (n=0): zero output.
        Provisional: scaled proportionally.
        Committed excitatory (+1): full output.
        Committed inhibitory (-1): sign-flipped output.
        """
        # clone required: evolve_and_seal modifies n in-place between
        # forward and backward. Without clone, the detached tensor shares
        # memory with n and in-place ops corrupt the computation graph.
        ns = self.n.detach().clone()
        if activation.dim() == 2:
            return activation * ns.unsqueeze(0)
        elif activation.dim() == 4:
            return activation * ns.view(1, -1, 1, 1)
        else:
            raise ValueError(f"Unexpected activation shape: {activation.shape}")

    # -----------------------------------------------------------------
    # Data-driven node activation (decoupled architecture)
    # -----------------------------------------------------------------

    @torch.no_grad()
    def activate_from_edges(self, node_indices: torch.Tensor):
        """Activate silent nodes whose edges just committed.

        Called when edges seal — their endpoint nodes enter provisional
        state if currently silent. This is the data-driven activation:
        no random seeding, nodes activate because the data recruited
        their edges.
        """
        for idx in node_indices:
            i = idx.item()
            if self.n[i] == 0 and not self.sealed[i]:
                self.n[i] = 1e-6  # enter provisional, sign determined later

    # -----------------------------------------------------------------
    # Two-level interaction: eligible edge mask
    # -----------------------------------------------------------------

    @staticmethod
    def get_eligible_edge_mask(
        node_state_pre: "NodeStateManager",
        node_state_post: "NodeStateManager",
    ) -> torch.Tensor:
        """Edge (i→j) eligible only if both endpoint nodes are recruited.

        Returns [num_post, num_pre] boolean mask. AND this into the
        existing edge frontier — it's a strictly tighter constraint.
        """
        pre_active = node_state_pre.n != 0
        post_active = node_state_post.n != 0
        return post_active.unsqueeze(1) & pre_active.unsqueeze(0)

    # -----------------------------------------------------------------
    # Net input computation for accumulator
    # -----------------------------------------------------------------

    @staticmethod
    def compute_net_input(
        prev_activation: torch.Tensor,
        weight_matrix: torch.Tensor,
        edge_sealed: torch.Tensor,
    ) -> torch.Tensor:
        """Weighted sum of committed upstream inputs per node.

        prev_activation: [batch, num_prev] detached
        weight_matrix:   [num_nodes, num_prev]
        edge_sealed:     [num_nodes, num_prev] boolean

        Returns [num_nodes] averaged over batch.
        """
        masked_w = weight_matrix.detach() * edge_sealed.float()
        # [num_nodes, num_prev] @ [num_prev, batch] = [num_nodes, batch]
        return (masked_w @ prev_activation.detach().T).mean(dim=1)

    # -----------------------------------------------------------------
    # Seeding
    # -----------------------------------------------------------------

    def seed(self, fraction: float, generator: torch.Generator | None = None):
        """Seed initial committed excitatory nodes."""
        mask = torch.rand(self.num_nodes, generator=generator) < fraction
        device_mask = mask.to(self.n.device)
        self.n[device_mask] = 1.0
        self.sealed[device_mask] = True

    # -----------------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------------

    def start_task_tracking(self):
        self._task_start_provisional = self.provisional_mask.clone()
        self._commits = 0
        self._returns = 0
        self._excitatory_commits = 0
        self._inhibitory_commits = 0

    def end_task_tracking(self):
        if self._task_start_provisional is None:
            return
        was_prov = self._task_start_provisional
        now_sealed = self.sealed
        now_silent = self.silent_mask
        self._commits = int((was_prov & now_sealed).sum().item())
        self._returns = int((was_prov & now_silent).sum().item())
        sealed_n = self.n[was_prov & now_sealed]
        self._excitatory_commits = int((sealed_n > 0).sum().item())
        self._inhibitory_commits = int((sealed_n < 0).sum().item())

    def get_stats(self) -> dict:
        total = self.num_nodes
        committed = int(self.sealed.sum().item())
        provisional = int(self.provisional_mask.sum().item())
        silent = total - committed - provisional
        excitatory = int((self.sealed & (self.n > 0)).sum().item())
        inhibitory = int((self.sealed & (self.n < 0)).sum().item())
        return {
            "total_nodes": total,
            "committed_nodes": committed,
            "provisional_nodes": provisional,
            "silent_nodes": silent,
            "excitatory": excitatory,
            "inhibitory": inhibitory,
            "committed_node_frac": committed / total if total > 0 else 0,
            "excitatory_frac": excitatory / max(committed, 1),
            "inhibitory_frac": inhibitory / max(committed, 1),
            "node_commits_this_task": self._commits,
            "node_returns_this_task": self._returns,
            "excitatory_commits_this_task": self._excitatory_commits,
            "inhibitory_commits_this_task": self._inhibitory_commits,
        }
