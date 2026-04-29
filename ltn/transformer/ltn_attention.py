"""LTN-wrapped multi-head attention with two-level recruitment.

Weight-level (edge states): cross-attention co-activation.
  For weight w_ij in W_Q/W_K/W_V of head h, co-activation is
  input_dim_i × attn_output_dim_j — causal separation via softmax.

Head-level (node states): attention concentration (L2 norm of scores).
  Bounded in [1/n_tokens, 1]. High = sharp attention = active head.

No spatial frontier — recruitment is purely accumulator-threshold.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..weight_state import WeightStateManager
from ..node_state import NodeStateManager


class AttentionAccumulator(nn.Module):
    """Two-key accumulator for attention weights.

    Uses cross-attention co-activation: input × attn_output.
    No frontier mask — all silent weights are eligible.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        lambda_decay: float = 0.9,
        threshold: float = 0.5,
    ):
        super().__init__()
        self.lambda_decay = lambda_decay
        self.threshold = threshold
        self.register_buffer("c", torch.zeros(shape))

    @torch.no_grad()
    def update(
        self,
        pre_act: torch.Tensor,
        post_act: torch.Tensor,
        delta: float,
        silent_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Update accumulator and return recruitment mask.

        pre_act:  [batch, seq_len, d_model] — input embeddings
        post_act: [batch, seq_len, d_head] — attention output for this head
        delta:    scalar novelty signal
        silent_mask: [d_model, d_head] — which weights are still silent
        """
        self.c *= self.lambda_decay

        # Co-activation: L2-normalized to remove magnitude dependence.
        # Each element measures relative prominence of this (input, output)
        # dimension pair, not raw magnitude.
        a_pre = pre_act.abs().mean(dim=(0, 1))    # [d_model]
        a_post = post_act.abs().mean(dim=(0, 1))  # [d_head]
        a_pre = a_pre / (a_pre.norm() + 1e-8)
        a_post = a_post / (a_post.norm() + 1e-8)
        co_act = a_post.unsqueeze(1) * a_pre.unsqueeze(0)  # [d_head, d_model]

        evidence = (1 - self.lambda_decay) * co_act * delta
        self.c += silent_mask.float() * evidence

        recruit_mask = self.c > self.threshold
        self.c[recruit_mask] = 0.0
        return recruit_mask


class HeadAccumulator(nn.Module):
    """Head-level accumulator using attention concentration."""

    def __init__(
        self,
        n_heads: int,
        lambda_decay: float = 0.9,
        threshold: float = 0.3,
    ):
        super().__init__()
        self.lambda_decay = lambda_decay
        self.threshold = threshold
        self.register_buffer("c", torch.zeros(n_heads))

    @torch.no_grad()
    def update(
        self,
        attn_scores: torch.Tensor,
        delta: float,
        silent_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Update head accumulator. Returns newly-provisional mask.

        attn_scores: [batch, n_heads, seq_len, seq_len] — post-softmax
        delta: scalar novelty signal
        silent_mask: [n_heads] — which heads are still silent
        """
        self.c *= self.lambda_decay

        # L2 concentration: E_i[sum_j alpha_ij^2] per head
        # attn_scores: [B, H, N, N]
        concentration = (attn_scores ** 2).sum(dim=-1).mean(dim=(0, 2))  # [H]

        evidence = (1 - self.lambda_decay) * concentration * delta
        self.c += silent_mask.float() * evidence

        activate_mask = self.c > self.threshold
        self.c[activate_mask] = 0.0
        return activate_mask


class LTNMultiHeadAttention(nn.Module):
    """Multi-head attention with per-head LTN edge recruitment + head-level node states.

    Each head has independent WeightStateManagers for W_Q, W_K, W_V.
    Co-activation uses cross-attention signal (input × attn_output).
    Head node states evolve via gradient sign accumulation.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        # Edge recruitment params
        lambda_decay: float = 0.9,
        threshold: float = 0.5,
        initial_sparsity: float = 0.05,
        # Head node params
        eta_n: float = 0.005,
        lambda_n: float = 0.9,
        theta_n: float = 0.3,
        seal_eps_n: float = 0.1,
        seed: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        assert d_model % n_heads == 0

        # Learnable projections — separate per head for clean LTN integration
        self.W_q = nn.ModuleList([
            nn.Linear(d_model, self.d_head, bias=False)
            for _ in range(n_heads)
        ])
        self.W_k = nn.ModuleList([
            nn.Linear(d_model, self.d_head, bias=False)
            for _ in range(n_heads)
        ])
        self.W_v = nn.ModuleList([
            nn.Linear(d_model, self.d_head, bias=False)
            for _ in range(n_heads)
        ])
        self.W_out = nn.Linear(d_model, d_model, bias=True)

        self.scale = self.d_head ** -0.5

        # Per-head edge state + accumulator for Q, K, V
        # nn.Linear(d_model, d_head) stores weight as [d_head, d_model]
        weight_shape = (self.d_head, d_model)
        self.edge_state_q = nn.ModuleList([WeightStateManager(weight_shape) for _ in range(n_heads)])
        self.edge_state_k = nn.ModuleList([WeightStateManager(weight_shape) for _ in range(n_heads)])
        self.edge_state_v = nn.ModuleList([WeightStateManager(weight_shape) for _ in range(n_heads)])

        self.accum_q = nn.ModuleList([
            AttentionAccumulator(weight_shape, lambda_decay, threshold)
            for _ in range(n_heads)
        ])
        self.accum_k = nn.ModuleList([
            AttentionAccumulator(weight_shape, lambda_decay, threshold)
            for _ in range(n_heads)
        ])
        self.accum_v = nn.ModuleList([
            AttentionAccumulator(weight_shape, lambda_decay, threshold)
            for _ in range(n_heads)
        ])

        # Head-level node states
        self.head_node_state = NodeStateManager(
            n_heads, eta_n=eta_n, lambda_n=lambda_n,
            theta_n=theta_n, seal_eps=seal_eps_n,
        )
        self.head_accum = HeadAccumulator(n_heads, lambda_decay, theta_n)

        # Seed initial weights — heads activate data-drivenly via
        # on_edge_committed, not at init
        if initial_sparsity > 0:
            rng = torch.Generator().manual_seed(seed)
            for h in range(n_heads):
                self.edge_state_q[h].seed(initial_sparsity, generator=rng)
                self.edge_state_k[h].seed(initial_sparsity, generator=rng)
                self.edge_state_v[h].seed(initial_sparsity, generator=rng)

        # Cache for recruitment update
        self._input: torch.Tensor | None = None
        self._attn_scores: torch.Tensor | None = None
        self._head_outputs: list[torch.Tensor] | None = None
        self._raw_concat: torch.Tensor | None = None

        self._init_weights()

    def _init_weights(self):
        for mod_list in [self.W_q, self.W_k, self.W_v]:
            for m in mod_list:
                nn.init.trunc_normal_(m.weight, std=0.02)
        nn.init.trunc_normal_(self.W_out.weight, std=0.02)
        nn.init.zeros_(self.W_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        self._input = x.detach()

        head_outputs = []
        all_attn = []

        for h in range(self.n_heads):
            # Masked projections
            mask_q = self.edge_state_q[h].get_active_mask()  # [d_head, d_model]
            mask_k = self.edge_state_k[h].get_active_mask()
            mask_v = self.edge_state_v[h].get_active_mask()

            q = F.linear(x, mask_q * self.W_q[h].weight)  # [B, N, d_head]
            k = F.linear(x, mask_k * self.W_k[h].weight)
            v = F.linear(x, mask_v * self.W_v[h].weight)

            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)  # [B, N, N]
            all_attn.append(attn)

            out_h = attn @ v  # [B, N, d_head]
            head_outputs.append(out_h)

        self._attn_scores = torch.stack(all_attn, dim=1).detach()  # [B, H, N, N]
        self._head_outputs = [o.detach() for o in head_outputs]

        # Apply head node states (scale/flip per head)
        node_state = self.head_node_state.n.detach().clone()  # [H]
        for h in range(self.n_heads):
            head_outputs[h] = head_outputs[h] * node_state[h]

        concat = torch.cat(head_outputs, dim=-1)  # [B, N, d_model]
        self._raw_concat = concat.detach()

        return self.W_out(concat)

    @torch.no_grad()
    def update_recruitment(self, delta: float):
        """Update edge accumulators and recruit. Call after forward."""
        if self._input is None:
            return

        for h in range(self.n_heads):
            attn_out = self._head_outputs[h]  # [B, N, d_head]
            inp = self._input                  # [B, N, d_model]

            # Q accumulator
            recruit_q = self.accum_q[h].update(
                inp, attn_out, delta, self.edge_state_q[h].get_silent_mask()
            )
            if recruit_q.any():
                self.edge_state_q[h].recruit(recruit_q)
                self._maybe_activate_head(h)

            # K accumulator
            recruit_k = self.accum_k[h].update(
                inp, attn_out, delta, self.edge_state_k[h].get_silent_mask()
            )
            if recruit_k.any():
                self.edge_state_k[h].recruit(recruit_k)
                self._maybe_activate_head(h)

            # V accumulator
            recruit_v = self.accum_v[h].update(
                inp, attn_out, delta, self.edge_state_v[h].get_silent_mask()
            )
            if recruit_v.any():
                self.edge_state_v[h].recruit(recruit_v)
                self._maybe_activate_head(h)

        # Head-level accumulator
        silent_heads = self.head_node_state.silent_mask
        if silent_heads.any():
            activate = self.head_accum.update(
                self._attn_scores, delta, silent_heads
            )
            if activate.any():
                indices = activate.nonzero(as_tuple=True)[0]
                self.head_node_state.activate_from_edges(indices)

    def _maybe_activate_head(self, h: int):
        """Activate head node when its first edge commits."""
        if self.head_node_state.n[h] == 0 and not self.head_node_state.sealed[h]:
            self.head_node_state.activate_from_edges(torch.tensor([h]))

    def collect_head_gradient_sign(self):
        """Collect gradient sign for provisional heads after backward."""
        if self._raw_concat is None:
            return

        # Use W_out bias grad as proxy for head output gradient
        if self.W_out.bias is not None and self.W_out.bias.grad is not None:
            bias_grad = self.W_out.bias.grad.detach()
            # Reshape to per-head: [d_model] -> [n_heads, d_head]
            grad_per_head = bias_grad.view(self.n_heads, self.d_head).mean(dim=1)
            # Raw activation per head (before node gating)
            act_per_head = torch.stack([
                self._head_outputs[h].mean(dim=(0, 1)).mean()
                for h in range(self.n_heads)
            ])
            self.head_node_state.collect_gradient_sign(act_per_head, grad_per_head)

    def evolve_and_seal_heads(self):
        self.head_node_state.evolve_and_seal()

    def clear_cache(self):
        self._input = None
        self._attn_scores = None
        self._head_outputs = None
        self._raw_concat = None

    def get_edge_stats(self) -> dict:
        """Per-head recruitment statistics."""
        stats = {}
        for h in range(self.n_heads):
            total = self.edge_state_q[h].total * 3
            recruited = (self.edge_state_q[h].num_recruited +
                         self.edge_state_k[h].num_recruited +
                         self.edge_state_v[h].num_recruited)
            stats[f"head_{h}"] = {
                "recruited": recruited,
                "total": total,
                "recruited_frac": recruited / total if total > 0 else 0,
                "q_frac": self.edge_state_q[h].recruited_fraction,
                "k_frac": self.edge_state_k[h].recruited_fraction,
                "v_frac": self.edge_state_v[h].recruited_fraction,
            }
        return stats

    def get_head_stats(self) -> dict:
        return self.head_node_state.get_stats()

    @property
    def all_weight_states(self) -> list[tuple[nn.Linear, WeightStateManager]]:
        """All (linear, weight_state) pairs for masked optimizer."""
        pairs = []
        for h in range(self.n_heads):
            pairs.append((self.W_q[h], self.edge_state_q[h]))
            pairs.append((self.W_k[h], self.edge_state_k[h]))
            pairs.append((self.W_v[h], self.edge_state_v[h]))
        return pairs
