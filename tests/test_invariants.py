"""Five core invariants that must hold before any experiment runs."""

import torch
import pytest

from ltn import LTNLayer, LTNNetwork, MaskedOptimizer


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(42)


class TestFrontierConstraint:
    """Silent weight outside frontier must not accumulate."""

    def test_no_accumulation_outside_frontier(self):
        layer = LTNLayer(4, 3, tau_act=1e6, threshold=0.1, lambda_decay=0.5)
        x = torch.randn(2, 4)

        c_before = layer.accumulator.c.clone()
        layer(x)
        layer.update_recruitment(delta=1.0)

        expected = c_before * layer.accumulator.lambda_decay
        assert torch.allclose(layer.accumulator.c, expected)

    def test_frontier_weights_do_accumulate(self):
        layer = LTNLayer(4, 3, tau_act=0.001, threshold=100.0, lambda_decay=0.5)
        x = torch.randn(2, 4) * 5

        layer(x)
        layer.update_recruitment(delta=1.0)

        assert (layer.accumulator.c > 0).any(), \
            "Frontier weights should have accumulated evidence"


class TestGradientIsolation:
    """Structural state never receives task gradient."""

    def test_state_receives_no_gradient(self):
        layer = LTNLayer(4, 3)
        layer.weight_state.state[0, 0] = True
        layer.weight_state.state[1, 1] = True

        out = layer(torch.randn(2, 4))
        out.sum().backward()

        assert layer.weight_state.state.grad is None
        assert layer.accumulator.c.grad is None

    def test_silent_weight_gradient_is_zero(self):
        layer = LTNLayer(4, 3)
        layer.weight_state.state[0, 0] = True

        out = layer(torch.randn(2, 4))
        out.sum().backward()

        grad = layer.linear.weight.grad
        silent = layer.weight_state.get_silent_mask()
        assert (grad[silent] == 0).all(), \
            "Silent weights received nonzero gradient"

    def test_recruited_weight_gradient_flows(self):
        layer = LTNLayer(4, 3, activation=None)
        layer.weight_state.state[0, :] = True

        x = torch.randn(2, 4)
        out = layer(x)
        out.sum().backward()

        grad = layer.linear.weight.grad
        assert (grad[0] != 0).any(), \
            "Recruited weights should receive gradient"


class TestSealingPermanence:
    """Once recruited, always recruited."""

    def test_recruitment_is_permanent(self):
        layer = LTNLayer(4, 3, tau_act=0.01, threshold=0.1, lambda_decay=0.5)
        layer.weight_state.state[0, 0] = True
        layer.weight_state.state[1, 2] = True
        layer.weight_state.state[2, 3] = True

        recruited_before = layer.weight_state.state.clone()

        for _ in range(20):
            layer(torch.randn(4, 4))
            layer.update_recruitment(delta=0.5)

        still_recruited = layer.weight_state.state[recruited_before]
        assert still_recruited.all()

    def test_accumulator_frozen_for_recruited(self):
        layer = LTNLayer(4, 3, tau_act=0.01, threshold=0.1, lambda_decay=0.5)
        layer.weight_state.state[0, 0] = True

        for _ in range(10):
            layer(torch.randn(4, 4))
            layer.update_recruitment(delta=1.0)

        # Recruited weight's accumulator was reset on recruitment
        # and should never increase again (it's not in the frontier)
        assert layer.accumulator.c[0, 0] == 0.0


class TestSilentZeroContribution:
    """Output is identical regardless of silent weight values."""

    def test_silent_weights_do_not_affect_output(self):
        layer = LTNLayer(4, 3)
        layer.weight_state.state[0, 0] = True
        layer.weight_state.state[1, 1] = True

        x = torch.randn(2, 4)
        out1 = layer(x).detach().clone()

        with torch.no_grad():
            silent = layer.weight_state.get_silent_mask()
            layer.linear.weight[silent] = torch.randn(silent.sum().item()) * 100

        out2 = layer(x).detach()
        assert torch.allclose(out1, out2)

    def test_fully_silent_network_outputs_bias_only(self):
        layer = LTNLayer(4, 3, activation=None)
        x1 = torch.randn(2, 4)
        x2 = torch.randn(2, 4) * 10

        out1 = layer(x1).detach()
        out2 = layer(x2).detach()

        assert torch.allclose(out1, out2), \
            "Fully silent network should produce identical output for all inputs"

        expected = layer.linear.bias.detach().unsqueeze(0).expand(2, -1)
        assert torch.allclose(out1, expected)


class TestRecruitmentMonotonicity:
    """Recruited set can only grow in the binary model."""

    def test_recruited_count_never_decreases(self):
        layer = LTNLayer(
            8, 6, tau_act=0.01, threshold=0.01, lambda_decay=0.3,
            activation=torch.nn.ReLU(),
        )
        # Seed with a few recruited weights so forward pass is nontrivial
        layer.weight_state.state[0, 0] = True
        layer.weight_state.state[1, 1] = True

        prev_count = layer.weight_state.num_recruited

        for step in range(30):
            x = torch.randn(8, 8) * 2
            layer(x)
            layer.update_recruitment(delta=1.0)

            curr_count = layer.weight_state.num_recruited
            assert curr_count >= prev_count, \
                f"Recruited count decreased at step {step}: {prev_count} -> {curr_count}"
            prev_count = curr_count

        assert prev_count > 2, "Expected some recruitment to occur"

    def test_monotonicity_across_network(self):
        net = LTNNetwork([8, 6, 4], tau_act=0.01, threshold=0.01, lambda_decay=0.3)
        # Seed each layer
        for layer in net.ltn_layers:
            layer.weight_state.state[0, 0] = True

        prev_counts = [l.weight_state.num_recruited for l in net.ltn_layers]

        for _ in range(30):
            net(torch.randn(8, 8) * 2)
            net.update_recruitment(delta=1.0)

            for i, layer in enumerate(net.ltn_layers):
                curr = layer.weight_state.num_recruited
                assert curr >= prev_counts[i]
                prev_counts[i] = curr


class TestMaskedOptimizer:
    """MaskedOptimizer enforces zero gradient for silent weights."""

    def test_silent_weights_unchanged_after_step(self):
        net = LTNNetwork([4, 3, 2])
        net.ltn_layers[0].weight_state.state[0, 0] = True
        net.ltn_layers[1].weight_state.state[0, 0] = True

        opt = MaskedOptimizer(torch.optim.SGD(net.parameters(), lr=0.1), net)

        w0_before = net.ltn_layers[0].linear.weight.detach().clone()

        x = torch.randn(2, 4)
        loss = net(x).sum()
        loss.backward()
        opt.step()

        w0_after = net.ltn_layers[0].linear.weight.detach()
        silent = net.ltn_layers[0].weight_state.get_silent_mask()

        assert torch.allclose(w0_before[silent], w0_after[silent]), \
            "Silent weights were modified by optimizer step"
