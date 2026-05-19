"""Dynamic graph transformer with Hebbian structural commitment.

The core architecture: a pool of attention heads and MLP neurons,
mostly silent, growing topology via the three-factor rule:
  local co-activation × global RPE → structural commitment.

Silent heads compute but write nothing. Committed heads write to
the residual stream with learned valence (+1/-1) and gain (≥1).
Committed edges define read masks on queries — committed heads
read specifically from predecessor subspaces.

No fixed layers. Depth emerges from the commitment DAG.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionHead(nn.Module):
    """Single attention head with structural state."""

    def __init__(self, d_model: int, d_head: int):
        super().__init__()
        self.d_model = d_model
        self.d_head = d_head

        self.W_Q = nn.Linear(d_model, d_head, bias=False)
        self.W_K = nn.Linear(d_model, d_head, bias=False)
        self.W_V = nn.Linear(d_model, d_head, bias=False)
        self.W_O = nn.Linear(d_head, d_model, bias=False)

        self.scale = d_head ** -0.5

        # Structural state (not parameters — managed externally)
        self.state = "silent"       # silent | provisional | committed
        self.valence = 1.0          # +1 or -1
        self.depth_offset = nn.Parameter(torch.tensor(0.0))
        self.gain_param = nn.Parameter(torch.tensor(0.0))

        # Accumulators (not parameters, not part of optimizer)
        self.register_buffer("A_self", torch.tensor(0.0))
        self.register_buffer("rpe_sum", torch.tensor(0.0))
        self.register_buffer("rpe_count", torch.tensor(0.0))

        self._raw_output: torch.Tensor | None = None
        self._activity: float = 0.0
        self._mean_attn: torch.Tensor | None = None  # [T, T] mean attention pattern
        self._A_self_prev: float = 0.0  # for computing delta

        self._init_weights()

    def _init_weights(self):
        for m in [self.W_Q, self.W_K, self.W_V, self.W_O]:
            nn.init.normal_(m.weight, std=0.02)

    @property
    def gain(self) -> float:
        return 1.0 + F.softplus(self.gain_param).item()

    @property
    def depth(self) -> float:
        return F.softplus(self.depth_offset).item()

    def forward(
        self,
        r: torch.Tensor,
        r_read: torch.Tensor | None = None,
        theta_commit: float = 0.5,
        epsilon_silent: float = 0.01,
    ) -> torch.Tensor:
        """Compute attention and return write contribution.

        r: residual stream [B, T, d]
        r_read: masked input for queries (if committed with predecessors)
        epsilon_silent: small write for silent heads (bootstrapping signal)
        """
        if r_read is None:
            r_read = r

        Q = self.W_Q(r_read)         # [B, T, d_h]
        K = self.W_K(r)              # [B, T, d_h]
        V = self.W_V(r)              # [B, T, d_h]

        attn = (Q @ K.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)  # [B, T, T]

        raw = attn @ V               # [B, T, d_h]
        raw = self.W_O(raw)          # [B, T, d]

        self._raw_output = raw.detach()
        self._activity = raw.detach().norm(dim=-1).mean().item()
        self._mean_attn = attn.detach().mean(dim=0)  # [T, T] averaged over batch

        if self.state == "silent":
            return epsilon_silent * raw

        elif self.state == "provisional":
            # Scale from epsilon_silent up to 1.0 as evidence accumulates
            progress = min(self.A_self.item() / theta_commit, 1.0)
            alpha = epsilon_silent + progress * (1.0 - epsilon_silent)
            return alpha * raw

        else:  # committed
            return self.valence * self.gain * raw


class MLPNeuron(nn.Module):
    """Single MLP neuron with structural state."""

    def __init__(self, d_model: int):
        super().__init__()
        self.w_in = nn.Linear(d_model, 1, bias=True)
        self.w_out = nn.Linear(1, d_model, bias=False)

        self.state = "silent"
        self.valence = 1.0
        self.gain_param = nn.Parameter(torch.tensor(0.0))

        self.register_buffer("A_self", torch.tensor(0.0))
        self.register_buffer("rpe_sum", torch.tensor(0.0))
        self.register_buffer("rpe_count", torch.tensor(0.0))

        self._activity: float = 0.0

        nn.init.normal_(self.w_in.weight, std=0.02)
        nn.init.normal_(self.w_out.weight, std=0.02)

    @property
    def gain(self) -> float:
        return 1.0 + F.softplus(self.gain_param).item()

    def forward(self, r: torch.Tensor, theta_commit: float = 0.5,
                epsilon_silent: float = 0.01) -> torch.Tensor:
        pre = self.w_in(r)            # [B, T, 1]
        act = F.gelu(pre)             # [B, T, 1]
        out = self.w_out(act)         # [B, T, d]

        self._activity = act.detach().abs().mean().item()

        if self.state == "silent":
            return epsilon_silent * out
        elif self.state == "provisional":
            progress = min(self.A_self.item() / theta_commit, 1.0)
            alpha = epsilon_silent + progress * (1.0 - epsilon_silent)
            return alpha * out
        else:
            return self.valence * self.gain * out


class DynamicGraphTransformer(nn.Module):
    """Dynamic graph transformer with Hebbian structural commitment.

    Pool of N_h attention heads + N_m MLP neurons. Most start silent.
    Topology grows via three-factor rule: activity × RPE → commitment.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        d_head: int = 16,
        n_heads: int = 16,
        n_mlp: int = 64,
        max_seq_len: int = 32,
        epsilon_silent: float = 0.01,
        # Structural hyperparameters
        lambda_decay: float = 0.955,
        theta_head: float = 0.1,
        theta_edge: float = 0.3,
        theta_commit: float = 0.5,
        k_svd: int = 4,
        lambda_depth: float = 0.01,
        # Inhibition
        beta_lateral: float = 0.5,
        gamma_global: float = 2.0,
        gamma_noise_std: float = 0.3,
        # Edge alignment method: "svd" (accurate, CPU fallback on MPS)
        # or "frobenius" (fast, runs on MPS, no top-k selection)
        edge_align_method: str = "svd",
    ):
        super().__init__()
        self.d_model = d_model
        self.d_head = d_head
        self.n_heads = n_heads
        self.n_mlp = n_mlp
        self.epsilon_silent = epsilon_silent
        self.lambda_decay = lambda_decay
        self.theta_head = theta_head
        self.theta_edge = theta_edge
        self.theta_commit = theta_commit
        self.k_svd = k_svd
        self.lambda_depth = lambda_depth
        self.edge_align_method = edge_align_method
        self.beta_lateral = beta_lateral
        self.gamma_global = gamma_global
        self.gamma_noise_std = gamma_noise_std

        # Embeddings
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)

        # Head pool — all start provisional with small random evidence
        # (structural equality: no head has a commitment advantage)
        self.heads = nn.ModuleList([
            AttentionHead(d_model, d_head) for _ in range(n_heads)
        ])
        for head in self.heads:
            head.state = "provisional"
            head.A_self.fill_(
                torch.empty(1).uniform_(0, theta_head * 0.1).item()
            )

        # MLP neuron pool — same: all provisional, small random evidence
        self.mlp_neurons = nn.ModuleList([
            MLPNeuron(d_model) for _ in range(n_mlp)
        ])
        for neuron in self.mlp_neurons:
            neuron.state = "provisional"
            neuron.A_self.fill_(
                torch.empty(1).uniform_(0, theta_head * 0.1).item()
            )

        # Output
        self.ln_out = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, vocab_size, bias=False)

        # Edge state: committed_edges[i] = set of predecessor indices
        self.committed_edges_in: dict[int, set[int]] = {
            i: set() for i in range(n_heads)
        }

        # Edge accumulators: A_edge[i][j] = accumulator for edge j→i
        self.edge_accumulators: dict[int, dict[int, float]] = {
            i: {j: 0.0 for j in range(n_heads)} for i in range(n_heads)
        }

        # RPE baseline
        self.register_buffer("loss_baseline", torch.tensor(0.0))
        self.baseline_initialized = False

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_embed.weight, std=0.02)
        nn.init.normal_(self.pos_embed.weight, std=0.02)
        nn.init.normal_(self.unembed.weight, std=0.02)

    def _get_depth_order(self) -> list[int]:
        """Sort heads by depth for forward pass ordering."""
        depths = [(i, self.heads[i].depth) for i in range(self.n_heads)]
        depths.sort(key=lambda x: x[1])
        return [i for i, _ in depths]

    def _build_read_input(self, head_idx: int, r: torch.Tensor) -> torch.Tensor:
        """Build read mask from committed predecessors' output subspaces."""
        preds = self.committed_edges_in[head_idx]
        if not preds or self.heads[head_idx].state != "committed":
            return r

        # Accumulate projection matrices from predecessor W_O subspaces
        proj = torch.zeros(self.d_model, self.d_model, device=r.device)
        for pred_idx in preds:
            W_O = self.heads[pred_idx].W_O.weight.detach()  # [d_model, d_head]
            U, _, _ = torch.linalg.svd(W_O, full_matrices=False)
            U_k = U[:, :self.k_svd]                          # [d_model, k]
            proj += U_k @ U_k.T                               # projection onto output subspace

        # Normalize
        n_preds = len(preds)
        proj = proj / max(n_preds, 1)

        # Apply read mask: r_read = proj @ r
        return torch.einsum("ij,btj->bti", proj, r)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass through the dynamic graph.

        Returns logits [B, T, vocab_size].
        """
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)

        r = self.token_embed(input_ids) + self.pos_embed(positions)

        # Process heads in depth order
        depth_order = self._get_depth_order()
        for idx in depth_order:
            head = self.heads[idx]
            r_read = self._build_read_input(idx, r)
            write = head(r, r_read, self.theta_commit, self.epsilon_silent)
            r = r + write

        # Process MLP neurons
        for neuron in self.mlp_neurons:
            r = r + neuron(r, self.theta_commit, self.epsilon_silent)

        logits = self.unembed(self.ln_out(r))
        return logits

    # -----------------------------------------------------------------
    # Structural updates (call after each training step)
    # -----------------------------------------------------------------

    @torch.no_grad()
    def compute_rpe(self, loss: float) -> float:
        """Compute reward prediction error from current loss."""
        if not self.baseline_initialized:
            self.loss_baseline.fill_(loss)
            self.baseline_initialized = True
            return 0.0

        delta = (self.loss_baseline.item() - loss) / (self.loss_baseline.item() + 1e-8)
        delta = max(min(delta, 1.0), -1.0)

        self.loss_baseline = 0.95 * self.loss_baseline + 0.05 * loss
        return delta

    @torch.no_grad()
    def update_accumulators(self, delta: float):
        """Update node and edge accumulators with lateral + global inhibition."""

        # --- Step 1: Standard three-factor update for heads ---
        for head in self.heads:
            head._A_self_prev = head.A_self.item()
            activity = head._activity
            head.A_self = (self.lambda_decay * head.A_self
                           + (1 - self.lambda_decay) * activity * max(delta, 0))

        # --- Step 2: Lateral inhibition between heads ---
        # Heads with similar attention patterns suppress each other.
        # The faster-growing head suppresses the slower one.
        if self.beta_lateral > 0:
            # Compute pairwise attention similarity
            attn_vecs = []
            for head in self.heads:
                if head._mean_attn is not None:
                    attn_vecs.append(head._mean_attn.flatten())
                else:
                    attn_vecs.append(torch.zeros(1))

            for i in range(self.n_heads):
                if self.heads[i].state == "committed":
                    continue  # committed heads are immune to suppression
                a_delta_i = self.heads[i].A_self.item() - self.heads[i]._A_self_prev

                suppression = 0.0
                for j in range(self.n_heads):
                    if i == j:
                        continue
                    a_delta_j = self.heads[j].A_self.item() - self.heads[j]._A_self_prev
                    if a_delta_j <= 0:
                        continue  # only growing heads suppress others

                    # Cosine similarity of attention patterns
                    vi = attn_vecs[i]
                    vj = attn_vecs[j]
                    if vi.numel() > 1 and vj.numel() > 1:
                        sim = F.cosine_similarity(vi.unsqueeze(0),
                                                   vj.unsqueeze(0)).item()
                        sim = max(sim, 0.0)  # only positive similarity suppresses
                        suppression += sim * a_delta_j

                new_val = max(0, self.heads[i].A_self.item() - self.beta_lateral * suppression)
                self.heads[i].A_self.fill_(new_val)

        # --- Step 3: Global inhibition from committed pool ---
        # As more heads commit, the bar rises for remaining heads.
        # Noisy per-head: constant global mean, random per-head variance.
        if self.gamma_global > 0:
            n_committed = sum(1 for h in self.heads if h.state == "committed")
            committed_frac = n_committed / self.n_heads

            for head in self.heads:
                if head.state == "committed":
                    continue
                # Per-head noise: mean=gamma_global, std=gamma_noise_std
                noisy_gamma = max(0, self.gamma_global
                                  + torch.randn(1).item() * self.gamma_noise_std)
                suppression = noisy_gamma * committed_frac * head.A_self.item()
                head.A_self.fill_(max(0, head.A_self.item() - suppression))

        # --- Step 4: State transitions ---
        for head in self.heads:
            if head.A_self > self.theta_head and head.state == "silent":
                head.state = "provisional"
                head.rpe_sum.zero_()
                head.rpe_count.zero_()

            if head.state == "provisional":
                head.rpe_sum += delta
                head.rpe_count += 1

                if head.A_self > self.theta_commit:
                    head.state = "committed"
                    mean_rpe = head.rpe_sum / max(head.rpe_count, 1)
                    head.valence = 1.0 if mean_rpe > 0 else -1.0

        # --- MLP neuron accumulators (same structure, no lateral inhibition) ---
        n_committed_mlp = sum(1 for n in self.mlp_neurons if n.state == "committed")
        mlp_committed_frac = n_committed_mlp / self.n_mlp

        for neuron in self.mlp_neurons:
            activity = neuron._activity
            neuron.A_self = (self.lambda_decay * neuron.A_self
                             + (1 - self.lambda_decay) * activity * max(delta, 0))

            # Global inhibition for MLP neurons too
            if self.gamma_global > 0 and neuron.state != "committed":
                noisy_gamma = max(0, self.gamma_global
                                  + torch.randn(1).item() * self.gamma_noise_std)
                suppression = noisy_gamma * mlp_committed_frac * neuron.A_self.item()
                neuron.A_self.fill_(max(0, neuron.A_self.item() - suppression))

            if neuron.A_self > self.theta_head and neuron.state == "silent":
                neuron.state = "provisional"
                neuron.rpe_sum.zero_()
                neuron.rpe_count.zero_()

            if neuron.state == "provisional":
                neuron.rpe_sum += delta
                neuron.rpe_count += 1

                if neuron.A_self > self.theta_commit:
                    neuron.state = "committed"
                    mean_rpe = neuron.rpe_sum / max(neuron.rpe_count, 1)
                    neuron.valence = 1.0 if mean_rpe > 0 else -1.0

        # --- Edge accumulators ---
        active_heads = [i for i, h in enumerate(self.heads)
                        if h.state in ("provisional", "committed")]

        for i in active_heads:
            for j in active_heads:
                if i == j:
                    continue

                W_O_i = self.heads[i].W_O.weight  # [d_model, d_head]
                W_Q_j = self.heads[j].W_Q.weight  # [d_head, d_model]

                if self.edge_align_method == "frobenius":
                    # Fast: Frobenius norm of W_O^T @ W_Q^T, no SVD needed
                    # Measures raw subspace overlap, runs on MPS
                    alignment = W_O_i.T @ W_Q_j.T  # [d_head, d_head]
                    coact = alignment.norm().item() / self.d_head
                else:
                    # Accurate: top-k SVD subspace alignment (CPU fallback on MPS)
                    U_O, _, _ = torch.linalg.svd(W_O_i, full_matrices=False)
                    U_Q, _, _ = torch.linalg.svd(W_Q_j.T, full_matrices=False)
                    k = min(self.k_svd, U_O.shape[1], U_Q.shape[1])
                    coact = torch.norm(U_O[:, :k].T @ U_Q[:, :k]).item() / k

                self.edge_accumulators[j][i] = (
                    self.lambda_decay * self.edge_accumulators[j][i]
                    + (1 - self.lambda_decay) * coact * delta
                )

                if abs(self.edge_accumulators[j][i]) > self.theta_edge:
                    if i not in self.committed_edges_in[j]:
                        self.committed_edges_in[j].add(i)

    @torch.no_grad()
    def zero_silent_gradients(self):
        """Zero gradients for silent heads (defense in depth)."""
        for head in self.heads:
            if head.state == "silent":
                for p in head.parameters():
                    if p.grad is not None:
                        p.grad.zero_()

        for neuron in self.mlp_neurons:
            if neuron.state == "silent":
                for p in neuron.parameters():
                    if p.grad is not None:
                        p.grad.zero_()

    def depth_consistency_loss(self, margin: float = 0.1) -> torch.Tensor:
        """Penalize depth ordering violations in committed edges."""
        loss = torch.tensor(0.0, device=self.token_embed.weight.device)
        for succ_idx, pred_indices in self.committed_edges_in.items():
            for pred_idx in pred_indices:
                pred_depth = F.softplus(self.heads[pred_idx].depth_offset)
                succ_depth = F.softplus(self.heads[succ_idx].depth_offset)
                loss = loss + F.relu(pred_depth - succ_depth + margin)
        return loss

    # -----------------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------------

    def get_stats(self) -> dict:
        head_states = {"silent": 0, "provisional": 0, "committed": 0}
        head_valences = {"excitatory": 0, "inhibitory": 0}
        for h in self.heads:
            head_states[h.state] += 1
            if h.state == "committed":
                if h.valence > 0:
                    head_valences["excitatory"] += 1
                else:
                    head_valences["inhibitory"] += 1

        mlp_states = {"silent": 0, "provisional": 0, "committed": 0}
        for n in self.mlp_neurons:
            mlp_states[n.state] += 1

        n_edges = sum(len(preds) for preds in self.committed_edges_in.values())
        n_possible = self.n_heads * (self.n_heads - 1)

        return {
            "head_states": head_states,
            "head_valences": head_valences,
            "mlp_states": mlp_states,
            "committed_edges": n_edges,
            "possible_edges": n_possible,
            "edge_density": n_edges / max(n_possible, 1),
        }

    def print_committed_graph(self):
        """Print the committed subgraph structure."""
        committed = [(i, h) for i, h in enumerate(self.heads)
                      if h.state == "committed"]
        if not committed:
            print("  No committed heads yet")
            return

        committed.sort(key=lambda x: x[1].depth)
        for i, h in committed:
            v = "+" if h.valence > 0 else "-"
            preds = self.committed_edges_in[i]
            pred_str = f" ← [{', '.join(f'H{p}' for p in sorted(preds))}]" if preds else ""
            print(f"  H{i:2d} [{v}] depth={h.depth:.2f} gain={h.gain:.2f}{pred_str}")
