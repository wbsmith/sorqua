"""Node-state invariant tests."""

import torch
import pytest

from ltn.node_state import NodeStateManager
from ltn.node_network import NodeLTNLayer, NodeLTNNetwork


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(42)


class TestSilentNodeZeroContribution:
    def test_all_silent_nodes_produce_zero(self):
        layer = NodeLTNLayer(4, 3, activation=None, eta_n=0.01)
        # All nodes silent (default)
        x = torch.randn(2, 4)
        out = layer(x)
        assert torch.allclose(out, torch.zeros_like(out))

    def test_node_gating_scales_output(self):
        layer = NodeLTNLayer(4, 3, activation=None, eta_n=0.01)
        layer.node_state.n[0] = 1.0
        layer.node_state.sealed[0] = True
        layer.weight_state.state[:] = True  # all edges recruited

        x = torch.randn(2, 4)
        out = layer(x)
        # Only node 0 should be nonzero
        assert (out[:, 1] == 0).all()
        assert (out[:, 2] == 0).all()
        assert not torch.allclose(out[:, 0], torch.zeros(2))


class TestInhibitoryNodeSignFlip:
    def test_inhibitory_node_flips_sign(self):
        ns = NodeStateManager(5)
        ns.n[0] = -1.0  # inhibitory
        ns.sealed[0] = True
        ns.n[1] = 1.0   # excitatory
        ns.sealed[1] = True

        act = torch.ones(1, 5) * 2.0  # all positive activations
        result = ns.apply(act)

        assert result[0, 0].item() == -2.0  # flipped
        assert result[0, 1].item() == 2.0   # not flipped


class TestNodeStateDetached:
    def test_node_state_receives_no_gradient(self):
        layer = NodeLTNLayer(4, 3, activation=None)
        layer.node_state.n[:] = 1.0
        layer.node_state.sealed[:] = True
        layer.weight_state.state[:] = True

        out = layer(torch.randn(2, 4))
        out.sum().backward()

        assert layer.node_state.n.grad is None
        assert layer.node_state.c.grad is None


class TestSealedBufferMonotonicity:
    def test_sealed_never_decreases(self):
        ns = NodeStateManager(10, eta_n=0.1, theta_n=0.001, seal_eps=0.1)
        ns.n[0] = 1e-6  # provisional
        ns.sign_accumulator[0] = 5.0
        ns.sign_steps[0] = 5

        sealed_before = ns.sealed.clone()

        for _ in range(50):
            ns.evolve_and_seal()

        # sealed can only grow
        assert (ns.sealed | ~sealed_before).all()


class TestEligibleEdgeMask:
    def test_silent_nodes_block_edges(self):
        pre = NodeStateManager(4)
        post = NodeStateManager(3)
        # All silent: no edges eligible
        mask = NodeStateManager.get_eligible_edge_mask(pre, post)
        assert not mask.any()

    def test_active_nodes_enable_edges(self):
        pre = NodeStateManager(4)
        post = NodeStateManager(3)
        pre.n[0] = 1.0
        post.n[1] = 0.5
        mask = NodeStateManager.get_eligible_edge_mask(pre, post)
        # Only edge (1, 0) should be eligible
        assert mask[1, 0].item()
        assert not mask[0, 0].item()  # post node 0 is silent
        assert not mask[1, 1].item()  # pre node 1 is silent


class TestCommittedFractionFromSealed:
    def test_uses_sealed_buffer(self):
        ns = NodeStateManager(10)
        ns.n[0] = 0.9  # high but not sealed
        ns.sealed[1] = True
        ns.n[1] = 1.0

        stats = ns.get_stats()
        # Should report 1/10 = 10%, not 2/10
        assert stats["committed_nodes"] == 1
        assert stats["committed_node_frac"] == 0.1
