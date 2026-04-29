"""Load pretrained ViT from timm and wrap with LTN attention.

Splits the fused QKV projection into per-head separate linears,
transfers all pretrained weights, and initializes LTN state as
all-silent (no seeded edges by default — use task-informed seeding).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from .ltn_attention import LTNMultiHeadAttention
from .distillation import ExemplarBuffer


class PretrainedLTNViT(nn.Module):
    """Pretrained ViT with LTN attention recruitment.

    Loads a timm ViT, replaces attention with LTN attention,
    and transfers pretrained weights. MLP blocks are kept as-is.
    """

    def __init__(
        self,
        model_name: str = "vit_small_patch16_224",
        num_classes: int = 100,
        # LTN params
        lambda_decay: float = 0.9,
        threshold: float = 99.0,
        initial_sparsity: float = 0.0,
        eta_n: float = 0.005,
        lambda_n: float = 0.9,
        theta_n: float = 0.3,
        seal_eps_n: float = 0.1,
    ):
        super().__init__()

        base = timm.create_model(model_name, pretrained=True)
        self.d_model = base.embed_dim
        self.n_heads = base.blocks[0].attn.num_heads
        self.d_head = self.d_model // self.n_heads
        self.depth = len(base.blocks)

        # Transfer patch embed, pos embed, cls token
        self.patch_embed = base.patch_embed
        self.cls_token = base.cls_token
        self.pos_embed = base.pos_embed
        self.norm = base.norm_pre if hasattr(base, 'norm_pre') else nn.Identity()
        self.final_norm = base.norm

        # Build LTN blocks from pretrained blocks
        self.blocks = nn.ModuleList()
        for i, block in enumerate(base.blocks):
            ltn_block = _PretrainedLTNBlock(
                block, self.d_model, self.n_heads,
                lambda_decay=lambda_decay,
                threshold=threshold,
                initial_sparsity=initial_sparsity,
                eta_n=eta_n, lambda_n=lambda_n,
                theta_n=theta_n, seal_eps_n=seal_eps_n,
                seed=i,
            )
            self.blocks.append(ltn_block)

        # New classification head for target task count
        self.head = nn.Linear(self.d_model, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

        del base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        x = self.norm(x)

        for block in self.blocks:
            x = block(x)

        return self.head(self.final_norm(x[:, 0]))

    def forward_with_intermediates(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.patch_embed(x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        x = self.norm(x)

        hiddens = []
        for block in self.blocks:
            x = block(x)
            hiddens.append(x)

        return self.head(self.final_norm(x[:, 0])), hiddens

    def update_recruitment(self, delta: float):
        for block in self.blocks:
            block.attn.update_recruitment(delta)

    def collect_gradient_signs(self):
        for block in self.blocks:
            block.attn.collect_head_gradient_sign()
            block.attn.evolve_and_seal_heads()
            block.attn.clear_cache()

    def warmup_calibrate(self, percentile: float = 0.90):
        for block in self.blocks:
            attn = block.attn
            for h in range(self.n_heads):
                for accum in [attn.accum_q[h], attn.accum_k[h], attn.accum_v[h]]:
                    vals = accum.c[accum.c > 0]
                    if vals.numel() > 0:
                        threshold = torch.quantile(vals, percentile).item()
                        accum.threshold = max(threshold, 1e-6)

    @torch.no_grad()
    def task_informed_seed(self, loader, device: torch.device,
                           n_samples: int = 500, warmup_scale: float = 0.8):
        """Pre-warm accumulators from task data co-activations.

        Runs frozen forward pass, computes L2-normalized cross-attention
        co-activation, and sets accumulators to warmup_scale × threshold.
        High-co-activation weights will commit first during training.
        """
        self.eval()
        count = 0

        for x, _ in loader:
            x = x.to(device)
            # Forward through the model to populate attention caches
            self(x)

            for block in self.blocks:
                attn = block.attn
                if attn._input is None:
                    continue

                inp = attn._input  # [B, N, d_model]
                for h in range(self.n_heads):
                    head_out = attn._head_outputs[h]  # [B, N, d_head]

                    # L2-normalized co-activation (same as training signal)
                    a_pre = inp.abs().mean(dim=(0, 1))
                    a_post = head_out.abs().mean(dim=(0, 1))
                    a_pre = a_pre / (a_pre.norm() + 1e-8)
                    a_post = a_post / (a_post.norm() + 1e-8)
                    co_act = a_post.unsqueeze(1) * a_pre.unsqueeze(0)

                    for accum in [attn.accum_q[h], attn.accum_k[h], attn.accum_v[h]]:
                        accum.c += co_act * warmup_scale * accum.threshold

                attn.clear_cache()

            count += x.size(0)
            if count >= n_samples:
                break

        self.train()

    def get_summary_stats(self) -> dict:
        total_edges = 0
        recruited_edges = 0
        total_heads = 0
        committed_heads = 0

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

        return {
            "total_edges": total_edges,
            "recruited_edges": recruited_edges,
            "recruited_frac": recruited_edges / max(total_edges, 1),
            "total_heads": total_heads,
            "committed_heads": committed_heads,
            "committed_head_frac": committed_heads / max(total_heads, 1),
        }

    @property
    def attn_weight_states(self):
        pairs = []
        for block in self.blocks:
            pairs.extend(block.attn.all_weight_states)
        return pairs


class _PretrainedLTNBlock(nn.Module):
    """Transformer block with LTN attention initialized from pretrained weights."""

    def __init__(
        self,
        pretrained_block,
        d_model: int,
        n_heads: int,
        **ltn_kwargs,
    ):
        super().__init__()
        self.norm1 = pretrained_block.norm1
        self.norm2 = pretrained_block.norm2
        self.mlp = pretrained_block.mlp

        # Create LTN attention and transfer weights
        self.attn = LTNMultiHeadAttention(
            d_model, n_heads, **ltn_kwargs,
        )
        self._transfer_attention_weights(pretrained_block.attn, n_heads, d_model)

    def _transfer_attention_weights(self, pretrained_attn, n_heads, d_model):
        d_head = d_model // n_heads
        # Split fused QKV [3*d_model, d_model] into per-head Q, K, V
        qkv_weight = pretrained_attn.qkv.weight.data  # [3*d_model, d_model]
        qkv_bias = pretrained_attn.qkv.bias.data if pretrained_attn.qkv.bias is not None else None

        # Split into Q, K, V blocks: each [d_model, d_model]
        w_q, w_k, w_v = qkv_weight.chunk(3, dim=0)

        for h in range(n_heads):
            start = h * d_head
            end = start + d_head
            self.attn.W_q[h].weight.data.copy_(w_q[start:end])
            self.attn.W_k[h].weight.data.copy_(w_k[start:end])
            self.attn.W_v[h].weight.data.copy_(w_v[start:end])

        # Transfer output projection
        self.attn.W_out.weight.data.copy_(pretrained_attn.proj.weight.data)
        self.attn.W_out.bias.data.copy_(pretrained_attn.proj.bias.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
