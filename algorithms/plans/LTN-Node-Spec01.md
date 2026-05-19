# Node-State LTN — Implementation Spec
# For Claude Code

---

## Context

The current LTN implementation uses **edge-state recruitment**: every
connection `w_ij` has a ternary commitment state `s_ij ∈ [-1, +1]` that
evolves via Hebbian co-activation. A node's participation is implicit —
it contributes if and only if it has at least one committed incoming edge.

This spec adds **node-state recruitment** as a second, coarser level of
topology discovery above the edge level. Nodes get explicit state variables.
The two levels answer different questions using different information sources:

- **Edge level** (existing): "do these two units co-activate under novelty?"
  → Hebbian, fully decoupled from task loss
- **Node level** (new): "does this unit help or hurt the objective?"
  → gradient-informed sign, Hebbian magnitude/timing

This asymmetry is intentional and principled. See design notes below.

---

## What To Build

### 1. NodeStateManager (`ltn/node_state.py`)

Manages per-node state variables for a single layer.

```python
class NodeStateManager:
    def __init__(self, num_nodes: int, eta_n: float = 0.01,
                 lambda_n: float = 0.9, theta_n: float = 0.3,
                 seal_eps: float = 0.1):
        """
        num_nodes:  number of nodes in this layer
        eta_n:      structural learning rate for node state
        lambda_n:   accumulator decay (0.9 recommended — reaches
                    steady state, unlike 0.99 which grows indefinitely)
        theta_n:    accumulator threshold to enter provisional state
        seal_eps:   seal when |n_i| >= 1 - seal_eps
        """
        # Node states: 0=silent, (0,1)=provisional, +1=committed excitatory,
        #              -1=committed inhibitory
        self.n = torch.zeros(num_nodes)

        # Hebbian accumulator — magnitude/timing of commitment
        # Decoupled from loss gradient
        self.c = torch.zeros(num_nodes)

        # Accumulated gradient sign over provisional window
        # Used to determine excitatory (+1) vs inhibitory (-1) at seal time
        self.sign_accumulator = torch.zeros(num_nodes)
        self.sign_steps = torch.zeros(num_nodes, dtype=torch.long)

        # Permanent sealed buffer — monotonically True, never reset
        # CRITICAL: always report committed fraction from this buffer,
        # never from a dynamic threshold check against n values.
        # Dynamic threshold checks caused the committed-fraction-goes-down
        # bug in the conv experiments.
        self.sealed = torch.zeros(num_nodes, dtype=torch.bool)

        self.eta_n = eta_n
        self.lambda_n = lambda_n
        self.theta_n = theta_n
        self.seal_eps = seal_eps
```

**Key invariant**: `self.sealed` is only ever set to True, never reset.
`committed_fraction` must always be computed as `self.sealed.float().mean()`.

---

### 2. Node Accumulator Update

Called after the forward pass, **before** the backward pass (so activations
are available but gradients have not yet been computed for this step).

```python
def update_accumulators(self, net_input: torch.Tensor, delta: float):
    """
    net_input: weighted sum of committed upstream inputs for each node
               shape [num_nodes]
               = sum_{j: s_ji sealed} w̃_ji * a_j  for each node i
    delta:     global novelty signal ∈ [0, 1], detached from graph
    """
    # Only update silent and provisional nodes (not sealed)
    active_mask = ~self.sealed

    # Hebbian accumulator update — detached, no gradient flow
    with torch.no_grad():
        self.c[active_mask] = (
            self.lambda_n * self.c[active_mask]
            + (1 - self.lambda_n) * net_input[active_mask].abs() * delta
        )

    # Check for new provisional entries
    newly_provisional = (
        active_mask &
        (self.n == 0) &
        (self.c > self.theta_n)
    )
    self.n[newly_provisional] = 1e-6  # enter provisional with tiny positive value
    # sign_accumulator stays at 0 until gradient sign is collected
```

---

### 3. Gradient Sign Collection

Called **after** `loss.backward()`, while `activation.grad` is available.

```python
def collect_gradient_sign(self, activation: torch.Tensor,
                           activation_grad: torch.Tensor):
    """
    activation:      forward pass activation for this layer [num_nodes]
    activation_grad: ∂L/∂a_i for this layer [num_nodes]

    Both must be detached before calling.

    Accumulates sign(∂L/∂a_i * a_i) over the provisional window.
    The sign is frozen at seal time as the mean accumulated sign —
    more robust than the instantaneous sign at one batch.
    """
    # Provisional = non-zero AND not sealed.
    # IMPORTANT: use != 0, not > 0.
    # A node heading toward -1 (inhibitory) has n < 0 during its
    # negative provisional phase. Using > 0 would stop collecting
    # gradient sign data at the zero-crossing, biasing the sign
    # accumulator toward early-window gradients and underweighting
    # the late-window gradients that are most informative about
    # the node's actual inhibitory role.
    provisional_mask = (self.n != 0) & (~self.sealed)

    if provisional_mask.any():
        # Instantaneous sign for this batch
        instant_sign = torch.sign(
            activation_grad[provisional_mask] *
            activation[provisional_mask]
        )

        # Accumulate — running sum, not mean (divide at seal time)
        self.sign_accumulator[provisional_mask] += instant_sign
        self.sign_steps[provisional_mask] += 1
```

---

### 4. Node State Evolution and Sealing

Called after gradient sign collection, once per step.

```python
def evolve_and_seal(self):
    """
    Evolve provisional node states and seal those with sufficient evidence.
    """
    # Same provisional definition as collect_gradient_sign:
    # non-zero AND not sealed. Must use != 0, not > 0,
    # to include nodes in negative provisional phase (heading to -1).
    provisional_mask = (self.n != 0) & (~self.sealed)

    if not provisional_mask.any():
        return

    with torch.no_grad():
        # Determine sign from accumulated gradient history
        # Default to +1 (excitatory) if no gradient signal yet
        steps = self.sign_steps[provisional_mask].clamp(min=1).float()
        mean_sign = self.sign_accumulator[provisional_mask] / steps
        committed_sign = torch.sign(mean_sign)
        committed_sign[committed_sign == 0] = 1.0  # break ties excitatory

        # Evolve toward committed sign.
        # Note: a node heading toward -1 (inhibitory) passes through zero
        # during its provisional journey. This is INTENDED behavior, not a bug.
        # At n≈0 the node contributes nothing — it hasn't yet earned its
        # inhibitory committed role. The smooth zero-crossing is the ternary
        # state doing its job. Do not add a sign-snap here.
        self.n[provisional_mask] += (
            self.eta_n * committed_sign * 1.0  # δ already factored in accumulator
        )
        self.n.clamp_(-1.0, 1.0)

        # Seal nodes that have reached threshold
        newly_sealed = (
            provisional_mask &
            (self.n.abs() >= 1.0 - self.seal_eps)
        )

        if newly_sealed.any():
            # Snap to ±1 based on accumulated sign
            steps_ns = self.sign_steps[newly_sealed].clamp(min=1).float()
            final_sign = torch.sign(
                self.sign_accumulator[newly_sealed] / steps_ns
            )
            final_sign[final_sign == 0] = 1.0
            self.n[newly_sealed] = final_sign

            # Update permanent sealed buffer — ONE WAY, never reset
            self.sealed[newly_sealed] = True

            # Stop accumulation for sealed nodes
            self.c[newly_sealed] = 0.0
            self.sign_accumulator[newly_sealed] = 0.0
            self.sign_steps[newly_sealed] = 0
```

---

### 5. Modified Forward Pass

Node states gate activations. A silent node contributes nothing downstream.

```python
def apply_node_states(self, activation: torch.Tensor) -> torch.Tensor:
    """
    activation: raw activation for this layer [batch, num_nodes] or
                [batch, num_nodes, ...] for conv feature maps

    Returns activation scaled by node state.
    Silent nodes (n=0): zero output
    Provisional nodes (0 < |n| < 1): scaled output
    Committed excitatory (n=+1): full output
    Committed inhibitory (n=-1): sign-flipped output
    """
    # n has shape [num_nodes]; broadcast over batch and spatial dims
    node_state = self.n.detach()  # structural state never receives gradient

    if activation.dim() == 2:
        # MLP: [batch, num_nodes]
        return activation * node_state.unsqueeze(0)
    elif activation.dim() == 4:
        # Conv: [batch, channels, H, W] — node = channel
        return activation * node_state.view(1, -1, 1, 1)
    else:
        raise ValueError(f"Unexpected activation shape: {activation.shape}")
```

---

### 6. Net Input Computation for Accumulator

The accumulator needs the weighted sum of committed upstream inputs per node.

```python
def compute_net_input(self, prev_activation: torch.Tensor,
                       weight_matrix: torch.Tensor,
                       edge_state_manager) -> torch.Tensor:
    """
    Computes sum_{j: s_ji sealed} w̃_ji * a_j for each node i.

    prev_activation: [batch, num_prev_nodes]
    weight_matrix:   [num_nodes, num_prev_nodes]
    edge_state_manager: EdgeStateManager for this layer

    Returns: [num_nodes] mean over batch
    """
    # Only use committed upstream edges
    committed_mask = edge_state_manager.sealed  # [num_nodes, num_prev_nodes]
    masked_weights = weight_matrix * committed_mask.float()

    # Dimension arithmetic:
    # masked_weights: [num_nodes, num_prev_nodes]
    # prev_activation.T: [num_prev_nodes, batch]
    # matmul result: [num_nodes, batch]
    # .mean(dim=1): [num_nodes]  ← average over batch, correct
    net_input = (masked_weights @ prev_activation.T).mean(dim=1)
    return net_input.detach()
```

---

### 7. Two-Level Interaction Rule

Edges between unrecruited nodes are ineligible for edge-state accumulation.
This is the coarse gate — node must be recruited before its edges participate.

```python
def get_eligible_edge_mask(self, node_state_pre, node_state_post):
    """
    An edge (i→j) is eligible for edge-state accumulation only if
    both endpoint nodes are recruited (sealed or provisional, not silent).

    node_state_pre:  NodeStateManager for the source layer
    node_state_post: NodeStateManager for the destination layer

    Returns: [num_post, num_pre] boolean mask
    """
    pre_active = (node_state_pre.n != 0)    # provisional or committed
    post_active = (node_state_post.n != 0)

    # Outer product: edge eligible if both endpoints are active
    return post_active.unsqueeze(1) & pre_active.unsqueeze(0)
```

Pass this mask to the EdgeStateManager's frontier computation to restrict
edge accumulation to eligible connections only.

**Implementation note**: AND this mask into the existing frontier
computation in `update_recruitment`, do not replace it:

```python
# In EdgeStateManager.update_recruitment():
activation_frontier = (s.abs() < 1-eps) & (max(a_i, a_j) > tau_act)
node_eligibility = get_eligible_edge_mask(node_state_pre, node_state_post)
frontier = activation_frontier & node_eligibility  # stricter than either alone
```

This is a strictly tighter constraint than the activation threshold alone.
The node-level gate is the key interaction between the two levels.

---

### 8. Adjacency for Provisional Node Recruitment

A silent node is eligible for provisional recruitment only if at least one
committed neighbor exists (same layer-local adjacency as edge-state frontier).

```python
def get_node_frontier(self) -> torch.BoolTensor:
    """
    Returns mask of silent nodes eligible for provisional recruitment:
    - Not yet sealed
    - n == 0 (silent)
    - At least one sealed neighbor exists

    For MLP: adjacency is defined by the weight graph —
    a node is adjacent to nodes in adjacent layers.
    For conv: adjacency is spatial + channel (same as edge frontier).

    Simple MLP version: any silent node is eligible if the previous
    layer has at least one sealed node. Override for conv.

    Note: for fully-connected layers this adjacency check is vacuous —
    every node is connected to every other node, so "adjacent to a
    committed neighbor" is satisfied as soon as any node in the prior
    layer commits. This is the correct simplification for MLP.
    The conv override is where spatial + channel adjacency matters.
    """
    return (self.n == 0) & (~self.sealed)
    # Override in conv subclass with spatial/channel adjacency check
```

---

## Edge Accumulators When Source Node Seals Inhibitory

When a provisional node seals as inhibitory ($n_i = -1$), its outgoing
edges may have been accumulating co-activation evidence under the
assumption that $a_i > 0$. The sign flip changes the meaning of
the effective activation `ã_i = n_i · a_i` going forward but does
not invalidate prior evidence.

**Policy: do not reset provisional edge accumulators.**

Rationale: the co-activation evidence was real — the upstream node was
genuinely active when relevant inputs arrived. The sign flip changes
what that activity means (suppressive rather than excitatory) but not
the fact that it was occurring.

Forward correction happens automatically via the λ=0.9 decay:
- Provisional edges from the inhibitory node now see sign-flipped
  activations in future steps
- If co-activation continues despite the sign flip: accumulators
  continue building toward commitment (the edge is genuinely
  load-bearing in the inhibitory context)
- If the sign flip kills the co-activation product: accumulators
  decay to zero in ~10 steps (λ=0.9) and edges return to silence

The mechanism self-corrects in approximately one epoch without
explicit intervention. Do not add special-case logic for this.

---

## Design Notes

### Information Source Asymmetry (intentional)

| Level | Information source | What it answers |
|---|---|---|
| Edge state | Hebbian co-activation × δ | Does this connection belong in the topology? |
| Node state magnitude/timing | Hebbian net-input × δ | Is this node load-bearing? |
| Node state sign | Accumulated gradient sign | Is this node excitatory or inhibitory? |

The gradient sign is used **as a binary classifier only**, not as an
optimizer. It determines the direction of commitment (excitatory vs.
inhibitory); the Hebbian accumulator determines timing and magnitude.
The key invariant — structural commitment is not gradient descent —
is preserved because `∂L/∂w` never moves a structural state variable.

### Why Option B (accumulated sign, not instantaneous)

Gradient sign at a single batch is noisy — a node's loss gradient
correlation varies across examples. The accumulated sign over the
provisional window reflects the node's *typical* functional role, not
its instantaneous role at one moment. This makes the excitatory/inhibitory
assignment more stable and more meaningful.

### The λ=0.9 requirement

With λ=0.99, s values grow indefinitely under sustained training, causing
runaway commitment regardless of ε calibration. With λ=0.9, the steady
state is:

```
s_ss = η_s × c_avg / (1 - λ) = η_s × c_avg / 0.1
```

At η_s=0.01, c_avg=0.05: s_ss = 0.005. Only the top ~10% of weights
by co-activation strength will cross a threshold of 0.002 (ε=0.998).
λ=0.9 is required for the warmup calibration approach to work correctly.

### Sealed buffer invariant

**Always** report committed/sealed fraction as `sealed.float().mean()`.
**Never** compute `(n.abs() >= 1 - epsilon).mean()` for reporting.
The latter varies with ε and caused the committed-fraction-goes-down
diagnostic bug in the conv experiments.

---

## Implementation Sequence

### Step 1 — MLP on Permuted-MNIST (validate first)

Implement NodeStateManager and wire it into the existing LTN MLP.
The edge-state machinery stays unchanged; node states are added on top.

Run the following comparison:
```
Binary LTN+EWC (existing baseline)     → reference
Edge-state ternary (existing)           → reference
+ Node states, excitatory only (η_s⁻=0) → new
+ Node states, full (η_s⁻ < η_s⁺)      → new
```

**Diagnostics to log per task per layer:**
- Committed node fraction (from `sealed.float().mean()`)
- Excitatory vs inhibitory split (fraction of sealed nodes with n=+1 vs n=-1)
- Inhibitory nodes actually reaching n=-1 (histogram of sealed n values)
- Return-to-silence rate at node level (nodes that entered provisional and returned)
- Edge-level return-to-silence rate with vs without node-state gating

**Success criteria:**
1. Inhibitory nodes reach n=-1 — confirm histogram has mass below zero
2. Excitatory/inhibitory split is meaningful — not 100% excitatory
3. Node-state gating changes edge-level return-to-silence rate
4. Accuracy matches or exceeds edge-state-only baseline

**If inhibitory nodes don't reach n=-1:** the sign mechanism isn't working.
Debug by logging `sign(∂L/∂a_i · a_i)` directly — are the values predominantly
positive (everything excitatory) or genuinely mixed?

### Step 2 — Conv on Split-CIFAR-100 (after MLP validation)

Extend NodeStateManager to conv layers where node = feature map position
(c, x, y). Adjacency for provisional node recruitment follows spatial +
channel neighbors (same as edge-level conv frontier).

Inhibitory committed nodes at feature map positions implement spatial
suppression — sign-flipped activations at specific (c, x, y) positions.
This is center-surround receptive field structure; test whether it improves
fine-grained discrimination on later tasks.

### Step 3 — Do NOT implement on conv before MLP is validated

The sign mechanism is the critical unknown. Validate it on MLP where
debugging is fast before adding it to an 11M parameter conv network.

---

## New Core Invariants (add to test suite)

```python
# 6. Silent node zero contribution
output_with = model.forward(x)
model.node_states[layer].n[:] = 0  # silence all nodes
output_without = model.forward(x)
assert torch.allclose(output_with_silent_nodes, torch.zeros_like(output_without))

# 7. Inhibitory node sign flip
# A node with n=-1 should produce negative output even for positive activation
assert all(
    (model.node_states[layer].n[i] == -1) implies
    (scaled_activation[i] <= 0)
    for i in range(num_nodes)
)

# 8. Gradient-based sign, not activation product
# Verify sign_accumulator is computed from loss_grad * activation,
# not from activation * activation (which is always positive post-ReLU)
assert sign_accumulator_source == 'gradient_correlation'  # checked by inspection

# 9. Node state detached from main gradient
loss.backward()
assert all(n_i.grad is None for n_i in model.node_states_params())

# 10. Sealed buffer monotonicity
sealed_before = model.node_states[layer].sealed.clone()
train_step(model, batch)
sealed_after = model.node_states[layer].sealed
assert (sealed_after | ~sealed_before).all()  # sealed_after >= sealed_before

# 11. Committed fraction from sealed buffer only
committed_frac = model.node_states[layer].sealed.float().mean()
# NOT: (model.node_states[layer].n.abs() >= 1 - epsilon).float().mean()

# 12. Provisional mask includes negative-phase nodes
# A node with n < 0 and not sealed is provisional and must collect
# gradient sign data — it is heading toward -1 (inhibitory)
for node_i in range(num_nodes):
    n_i = model.node_states[layer].n[node_i]
    sealed_i = model.node_states[layer].sealed[node_i]
    is_provisional = (n_i != 0) and not sealed_i
    # If n_i < 0 and not sealed: provisional=True (must collect gradient sign)
    # If n_i > 0 and not sealed: provisional=True
    # If n_i == 0: silent, not provisional
    # If sealed: not provisional regardless of n value
```

---

## Files to Create/Modify

**New files:**
- `ltn/node_state.py` — NodeStateManager class (this spec)
- `ltn/node_accumulator.py` — can be folded into node_state.py

**Modify:**
- `ltn/network.py` — add node state managers per layer, modify forward pass
  to apply node states, pass eligible edge mask to edge state managers
- `ltn/accumulator.py` — accept eligible_edge_mask from node state
- `experiments/exp_node_state.py` — new experiment script
- `configs/exp_node.yaml` — new config

**Do not modify:**
- `ltn/weight_state.py` — edge state machinery unchanged
- `ltn/frontier.py` — edge frontier unchanged (node frontier is separate)
- Existing experiment scripts — node state is additive, not a replacement
