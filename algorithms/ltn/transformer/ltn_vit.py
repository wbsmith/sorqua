"""LTN Vision Transformer.

Combines LTN attention (topology commitment) with standard MLP blocks
(value computation). EWC protects MLP weights; LTN commits attention
topology.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .vit import PatchEmbedding
from .ltn_attention import LTNMultiHeadAttention


class LTNTransformerBlock(nn.Module):
    """Transformer block with LTN attention + standard MLP."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: int = 4,
        # LTN params
        lambda_decay: float = 0.9,
        threshold: float = 0.5,
        initial_sparsity: float = 0.05,
        eta_n: float = 0.005,
        lambda_n: float = 0.9,
        theta_n: float = 0.3,
        seal_eps_n: float = 0.1,
        seed: int = 0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = LTNMultiHeadAttention(
            d_model, n_heads,
            lambda_decay=lambda_decay,
            threshold=threshold,
            initial_sparsity=initial_sparsity,
            eta_n=eta_n, lambda_n=lambda_n,
            theta_n=theta_n, seal_eps_n=seal_eps_n,
            seed=seed,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Linear(d_model * mlp_ratio, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class LTNViT(nn.Module):
    """Vision Transformer with LTN attention recruitment.

    LTN operates on attention weight matrices (topology).
    MLP blocks are standard (protected by EWC externally).
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 100,
        d_model: int = 192,
        n_heads: int = 3,
        depth: int = 12,
        mlp_ratio: int = 4,
        # LTN params
        lambda_decay: float = 0.9,
        threshold: float = 0.5,
        initial_sparsity: float = 0.05,
        eta_n: float = 0.005,
        lambda_n: float = 0.9,
        theta_n: float = 0.3,
        seal_eps_n: float = 0.1,
        seed: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.depth = depth

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, d_model)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, d_model))

        self.blocks = nn.ModuleList([
            LTNTransformerBlock(
                d_model, n_heads, mlp_ratio,
                lambda_decay=lambda_decay,
                threshold=threshold,
                initial_sparsity=initial_sparsity,
                eta_n=eta_n, lambda_n=lambda_n,
                theta_n=theta_n, seal_eps_n=seal_eps_n,
                seed=seed + i,
            )
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        for block in self.blocks:
            for m in block.mlp.modules():
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed

        for block in self.blocks:
            x = block(x)

        return self.head(self.norm(x[:, 0]))

    def forward_with_intermediates(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass returning logits and per-layer hidden states."""
        B = x.shape[0]
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed

        hiddens = []
        for block in self.blocks:
            x = block(x)
            hiddens.append(x)

        return self.head(self.norm(x[:, 0])), hiddens

    def warmup_calibrate(self, percentile: float = 0.90):
        """Set edge thresholds from accumulated co-activation statistics.

        Call after a warmup period (2+ epochs) with no recruitment.
        Reads the current accumulator values (which reflect steady-state
        co-activation under the normalized signal) and sets threshold
        at the given percentile. This means only the top (1-percentile)
        fraction of weights will recruit per step.
        """
        for block in self.blocks:
            attn = block.attn
            for h in range(self.n_heads):
                for accum in [attn.accum_q[h], attn.accum_k[h], attn.accum_v[h]]:
                    vals = accum.c[accum.c > 0]
                    if vals.numel() > 0:
                        threshold = torch.quantile(vals, percentile).item()
                        accum.threshold = max(threshold, 1e-6)

    def update_recruitment(self, delta: float):
        for block in self.blocks:
            block.attn.update_recruitment(delta)

    def collect_gradient_signs(self):
        for block in self.blocks:
            block.attn.collect_head_gradient_sign()
            block.attn.evolve_and_seal_heads()
            block.attn.clear_cache()

    def get_layer_stats(self) -> list[dict]:
        stats = []
        for i, block in enumerate(self.blocks):
            edge = block.attn.get_edge_stats()
            head = block.attn.get_head_stats()
            stats.append({
                "layer": i,
                "edge_stats": edge,
                "head_stats": head,
            })
        return stats

    def get_summary_stats(self) -> dict:
        """Aggregate stats across all layers."""
        total_edges = 0
        recruited_edges = 0
        total_heads = 0
        committed_heads = 0
        excitatory_heads = 0
        inhibitory_heads = 0

        for block in self.blocks:
            for h in range(self.n_heads):
                total_edges += block.attn.edge_state_q[h].total * 3
                recruited_edges += (
                    block.attn.edge_state_q[h].num_recruited +
                    block.attn.edge_state_k[h].num_recruited +
                    block.attn.edge_state_v[h].num_recruited
                )
            ns = block.attn.head_node_state
            total_heads += ns.num_nodes
            committed_heads += int(ns.sealed.sum().item())
            excitatory_heads += int((ns.sealed & (ns.n > 0)).sum().item())
            inhibitory_heads += int((ns.sealed & (ns.n < 0)).sum().item())

        return {
            "total_edges": total_edges,
            "recruited_edges": recruited_edges,
            "recruited_frac": recruited_edges / max(total_edges, 1),
            "total_heads": total_heads,
            "committed_heads": committed_heads,
            "excitatory_heads": excitatory_heads,
            "inhibitory_heads": inhibitory_heads,
            "committed_head_frac": committed_heads / max(total_heads, 1),
        }

    @property
    def attn_weight_states(self) -> list[tuple[nn.Linear, "WeightStateManager"]]:
        """All attention (linear, weight_state) pairs for masked optimizer."""
        pairs = []
        for block in self.blocks:
            pairs.extend(block.attn.all_weight_states)
        return pairs

    @property
    def mlp_parameters(self) -> list[nn.Parameter]:
        """All MLP block parameters (for EWC)."""
        params = []
        for block in self.blocks:
            params.extend(block.mlp.parameters())
        return params
