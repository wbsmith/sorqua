"""Invariant tests for LTN transformer attention mechanism."""

import torch
import pytest

from ltn.transformer.ltn_attention import (
    LTNMultiHeadAttention,
    AttentionAccumulator,
    HeadAccumulator,
)
from ltn.transformer.ltn_vit import LTNViT


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(42)


class TestSealedMonotonicity:
    """Once a weight is recruited, it stays recruited forever."""

    def test_edge_seal_is_permanent(self):
        attn = LTNMultiHeadAttention(d_model=16, n_heads=2, threshold=0.01,
                                      initial_sparsity=0.3)
        x = torch.randn(2, 5, 16)

        # Record initial recruited count
        initial = attn.edge_state_q[0].num_recruited

        # Run many forward+recruitment cycles
        for _ in range(20):
            attn(x)
            attn.update_recruitment(delta=1.0)
            attn.clear_cache()

        final = attn.edge_state_q[0].num_recruited
        assert final >= initial, "recruited count must never decrease"

    def test_head_seal_is_permanent(self):
        attn = LTNMultiHeadAttention(d_model=16, n_heads=2, threshold=0.01,
                                      initial_sparsity=0.5, eta_n=0.5,
                                      seal_eps_n=0.9)
        x = torch.randn(2, 5, 16)

        # Force some heads to commit
        for _ in range(50):
            out = attn(x)
            attn.update_recruitment(delta=1.0)
            loss = out.sum()
            loss.backward()
            attn.collect_head_gradient_sign()
            attn.evolve_and_seal_heads()
            attn.clear_cache()

        sealed_before = attn.head_node_state.sealed.clone()

        # More cycles — sealed must not un-seal
        for _ in range(20):
            out = attn(x)
            attn.update_recruitment(delta=1.0)
            loss = out.sum()
            loss.backward()
            attn.collect_head_gradient_sign()
            attn.evolve_and_seal_heads()
            attn.clear_cache()

        sealed_after = attn.head_node_state.sealed
        assert (sealed_after | ~sealed_before).all(), \
            "sealed heads must remain sealed"


class TestCoActivationShape:
    """Cross-attention co-activation must match weight shape."""

    def test_accumulator_shape_matches_weight(self):
        d_model, d_head = 32, 8
        accum = AttentionAccumulator((d_head, d_model), threshold=100.0)

        pre = torch.randn(4, 10, d_model)   # [B, N, d_model]
        post = torch.randn(4, 10, d_head)   # [B, N, d_head]
        silent = torch.ones(d_head, d_model, dtype=torch.bool)

        recruit = accum.update(pre, post, delta=1.0, silent_mask=silent)
        assert recruit.shape == (d_head, d_model)
        assert accum.c.shape == (d_head, d_model)


class TestHeadConcentration:
    """L2 attention concentration must be bounded correctly."""

    def test_uniform_attention_gives_minimum(self):
        n_tokens = 10
        # Uniform attention: each score = 1/n
        attn = torch.ones(2, 3, n_tokens, n_tokens) / n_tokens

        concentration = (attn ** 2).sum(dim=-1).mean(dim=(0, 2))  # [H]
        expected = 1.0 / n_tokens
        assert torch.allclose(concentration, torch.tensor(expected),
                              atol=1e-6)

    def test_peaked_attention_gives_maximum(self):
        n_tokens = 10
        # One-hot attention: all mass on one key
        attn = torch.zeros(2, 3, n_tokens, n_tokens)
        attn[:, :, :, 0] = 1.0

        concentration = (attn ** 2).sum(dim=-1).mean(dim=(0, 2))  # [H]
        assert torch.allclose(concentration, torch.tensor(1.0), atol=1e-6)

    def test_head_accumulator_uses_concentration(self):
        accum = HeadAccumulator(n_heads=4, threshold=100.0)

        # Peaked attention → high concentration → high accumulator value
        attn_peaked = torch.zeros(2, 4, 5, 5)
        attn_peaked[:, :, :, 0] = 1.0
        accum.update(attn_peaked, delta=1.0, silent_mask=torch.ones(4, dtype=torch.bool))
        c_peaked = accum.c.clone()

        # Reset and try uniform
        accum.c.zero_()
        attn_uniform = torch.ones(2, 4, 5, 5) / 5
        accum.update(attn_uniform, delta=1.0, silent_mask=torch.ones(4, dtype=torch.bool))
        c_uniform = accum.c.clone()

        assert (c_peaked > c_uniform).all(), \
            "peaked attention must produce higher accumulator than uniform"


class TestHeadActivationFromEdges:
    """Head node activates when first edge in that head commits."""

    def test_head_activates_on_edge_commit(self):
        attn = LTNMultiHeadAttention(d_model=16, n_heads=2,
                                      threshold=0.01, initial_sparsity=0.0)
        # All heads start silent (no seeded edges)
        assert attn.head_node_state.n[0] == 0
        assert attn.head_node_state.n[1] == 0

        # Manually commit an edge in head 0
        attn.edge_state_q[0].recruit(torch.ones(8, 16, dtype=torch.bool))
        attn._maybe_activate_head(0)

        assert attn.head_node_state.n[0] != 0, "head 0 should activate"
        assert attn.head_node_state.n[1] == 0, "head 1 should stay silent"


class TestMaskedForward:
    """Silent weights must not contribute to output."""

    def test_silent_weights_produce_zero_output(self):
        attn = LTNMultiHeadAttention(d_model=16, n_heads=2,
                                      initial_sparsity=0.0)
        x = torch.randn(2, 5, 16)

        # No edges recruited → all projections are zero → output is zero
        # (except W_out bias)
        out = attn(x)
        # With zero Q, K, V: attn scores are 0 → softmax gives uniform
        # → output is mean of zero V → zero. W_out maps zero → bias only.
        expected_bias = attn.W_out.bias.unsqueeze(0).unsqueeze(0).expand_as(out)
        assert torch.allclose(out, expected_bias, atol=1e-5)


class TestNoFrontier:
    """All silent weights accumulate evidence (no frontier gating)."""

    def test_all_silent_weights_can_accumulate(self):
        d_model, d_head = 16, 8
        accum = AttentionAccumulator((d_head, d_model), threshold=100.0)

        pre = torch.randn(4, 10, d_model) * 5
        post = torch.randn(4, 10, d_head) * 5
        all_silent = torch.ones(d_head, d_model, dtype=torch.bool)

        accum.update(pre, post, delta=1.0, silent_mask=all_silent)

        # Every position should have accumulated some evidence (signed)
        assert (accum.c != 0).all(), \
            "all silent weights should accumulate (no frontier gating)"


class TestFullNetworkCycle:
    """End-to-end forward/backward/recruitment on LTN ViT."""

    def test_ltn_vit_training_step(self):
        model = LTNViT(
            num_classes=10, d_model=32, n_heads=2, depth=2,
            initial_sparsity=0.05, threshold=0.3,
        )
        x = torch.randn(4, 3, 32, 32)
        y = torch.randint(0, 10, (4,))

        out = model(x)
        loss = torch.nn.functional.cross_entropy(out, y)
        loss.backward()

        model.update_recruitment(delta=0.5)
        model.collect_gradient_signs()

        stats = model.get_summary_stats()
        assert stats["total_edges"] > 0
        assert stats["recruited_frac"] > 0
