# LTN Dynamic Graph Architecture
# Reconciled Specification — Version 3
# For implementation by Claude Code

---

## The Core Idea

Every architecture explored so far applies LTN to a fixed skeleton:
a predefined set of layers with predefined connectivity. LTN discovers
which subset of that skeleton to use. The topology is a subgraph of a
predetermined dense graph.

This is the wrong relationship between topology and architecture.

The theory describes a network that *grows* from a minimal seed.
The topology is not discovered within a fixed structure — it IS the
structure. New connections and new units are recruited from a silent
pool as the network encounters patterns that require them. The compute
graph expands over the training lifetime of the network.

**The knowledge of a trained network is its topology, not its weights.
Weights are tuning. Topology is memory.**

---

## What Has Changed Since V1

V1 described the vision at the unit/weight level (nodes = individual
neurons or channels). Since then we have established:

1. **Nodes should be attention heads, not individual units.** The
   mechanistic interpretability literature has converged on attention
   heads as the atomic units of computation in transformers. Heads
   compose into circuits; circuits implement algorithms. Individual
   neurons are too fine-grained for semantic identity.

2. **MLP neurons follow the original node-state LTN model.** MLP
   neurons are more monosemantic than attention heads and map
   naturally onto the original node-state concept — each neuron is
   a feature detector that fires on specific patterns and writes a
   specific directional contribution to the residual stream.

3. **Silent heads compute but do not write.** A silent head is not
   absent. It computes attention, its weights evolve via gradients,
   but its output is gated to zero. This implements the biological
   concept of uncoordinated conduction: present but not shaping
   information flow.

4. **Valence is determined by RPE, not gradient sign.** Dopamine
   functions as a reward prediction error (RPE) signal, not a
   novelty signal per se. The three-factor rule: local co-activation
   × global RPE → structural commitment. Excitatory/inhibitory
   valence is assigned by the sign of RPE history during provisional
   state, not by raw gradient sign.

5. **The residual stream is preserved.** Removing it loses the
   compositional power of transformers. Instead, committed edges
   are expressed as learned read masks on the query computation —
   committed heads read specifically from subspaces written by
   their committed predecessors.

6. **No skip connections in the dynamic graph.** Skip connections
   (as in ResNet) contaminate the co-activation signal by mixing
   learned transformation F(x) with identity-mapped input x. The
   dynamic graph enforces that every information pathway is earned
   through the gate. No free rides.

7. **Bio-plausible learning is a future direction.** Backprop is
   used for weight value learning in the current implementation.
   Predictive coding and contrastive Hebbian learning are viable
   alternatives for the shallow committed graphs the dynamic graph
   produces, but are not implemented in this version. Structural
   commitment (which heads and edges grow) uses the three-factor
   rule throughout — no backprop involved in structural decisions.

---

## Architecture Overview

```
Input tokens
    ↓
Token + Position Embeddings
    ↓
[Pool of N attention heads — mostly silent]
    ↓   Each head computes always; silent heads write zero.
    ↓   Committed heads write v_i * g_i * raw_i to residual stream.
    ↓   Committed edges implement read masks on queries.
    ↓
[Pool of M MLP neurons — mostly silent]
    ↓   Per-neuron LTN gate. Committed neurons fire; silent neurons
    ↓   compute but contribute zero.
    ↓
Output projection + loss
```

The committed subgraph at convergence is a sparse DAG over heads
and neurons, with depth emerging from the commitment pattern rather
than being pre-specified.

---

## Notation

- N_h: total attention head pool size (mostly silent)
- N_m: total MLP neuron pool size (mostly silent)
- d: residual stream dimension
- d_h: head dimension (fixed)
- r: residual stream state [T × d], T = sequence length
- s_i ∈ {silent, provisional, committed}: structural state of head i
- v_i ∈ {+1, -1}: valence of head i (excitatory / inhibitory)
- g_i ≥ 1: gain of committed head i
- E_ij ∈ {0, 1}: committed edge from head i to head j
- δ: RPE signal (scalar per sequence, clipped to [-1, +1])
- A_ij: edge accumulator for pair (i, j)
- A_i: node accumulator for head i
- λ = 0.955: decay rate (primary sparsity control)
- θ_head: threshold for silent → provisional
- θ_edge: threshold for edge commitment
- θ_commit: threshold for provisional → committed

---

## Initialization

All heads and neurons start silent:

```python
for head in all_heads:
    head.state      = 'silent'
    head.valence    = None
    head.gain       = 1.0
    head.A_self     = 0.0
    head.A_edges    = {j: 0.0 for j in all_heads}
    head.edges_in   = set()   # committed predecessors
    head.edges_out  = set()   # committed successors
    head.RPE_history = []

# ALL weight matrices initialized and receiving gradients always.
# Structural state and weight learning are fully decoupled.
```

Residual stream initialized from standard learned embeddings:

```python
r = token_embed(x) + position_embed(x)    # [T × d]
```

---

## Forward Pass (Attention Heads)

For each head h_i, processed in soft depth order
(sorted by learned scalar depth_i):

### Step 1: Construct read input

```python
if head.state == 'committed' and len(head.edges_in) > 0:
    # Build read mask from committed predecessors
    # proj(W_O^j) = projection onto column space of W_O^j
    M_i = sum(proj(pred.W_O) for pred in head.edges_in)
    r_read = M_i @ r          # read specifically from predecessor subspaces
else:
    r_read = r                # read full residual stream
```

### Step 2: Compute attention

```python
Q = r_read @ head.W_Q         # [T × d_h]  — masked queries
K = r      @ head.W_K         # [T × d_h]  — keys from full stream
V = r      @ head.W_V         # [T × d_h]  — values from full stream

attn   = softmax(Q @ K.T / sqrt(d_h))    # [T × T]
raw    = attn @ V @ head.W_O             # [T × d]
```

### Step 3: Compute write contribution

```python
if head.state == 'silent':
    write = 0
    # Computes raw but writes nothing.
    # W_Q, W_K, W_V, W_O all receive gradients.

elif head.state == 'provisional':
    alpha = sigmoid(head.A_self / theta_commit)
    write = alpha * raw
    # Partial write proportional to accumulated evidence.

elif head.state == 'committed':
    write = head.valence * head.gain * raw
    # valence ∈ {+1, -1}: excitatory or inhibitory
    # gain ≥ 1: superlinear influence of committed heads
```

### Step 4: Update residual stream

```python
r = r + write
```

---

## Forward Pass (MLP Neurons)

After all attention heads have processed, apply MLP neurons.
Each MLP neuron n_k has input weights w_in^k and output weights w_out^k.

```python
for neuron in mlp_neurons (sorted by depth):

    # Pre-activation
    pre_k = r @ neuron.w_in    # scalar per token position

    # Activation
    act_k = gelu(pre_k)        # or relu — task dependent

    if neuron.state == 'silent':
        contribution = 0

    elif neuron.state == 'provisional':
        alpha = sigmoid(neuron.A_self / theta_commit)
        contribution = alpha * act_k.unsqueeze(-1) * neuron.w_out

    elif neuron.state == 'committed':
        contribution = (neuron.valence * neuron.gain
                        * act_k.unsqueeze(-1) * neuron.w_out)

    r = r + contribution
```

---

## Output

```python
logits = LayerNorm(r) @ W_unembed    # [T × vocab_size]
loss   = CrossEntropy(logits, targets)
```

---

## Accumulator Updates (after each forward pass)

### RPE signal computation

```python
# EMA of recent losses as baseline
loss_baseline = 0.95 * loss_baseline + 0.05 * loss.item()

# RPE: positive = better than expected, negative = worse
delta = (loss_baseline - loss.item()) / (loss_baseline + 1e-8)
delta = clip(delta, -1.0, 1.0)
```

### Node accumulator (silent → provisional)

```python
for head in all_heads:
    activity = mean(norm(raw_head))    # mean output magnitude over batch

    head.A_self = lambda_ * head.A_self + (1 - lambda_) * activity * max(delta, 0)
    # Only positive RPE contributes to node recruitment.

    if head.A_self > theta_head and head.state == 'silent':
        head.state = 'provisional'
        head.RPE_history = []
```

### Edge accumulator (edge commitment)

```python
for head_i in provisional_or_committed_heads:
    for head_j in provisional_or_committed_heads:

        # Subspace alignment: does j query what i writes?
        # Uses top-k SVD of W_O^i and W_Q^j for efficiency
        OV_basis_i = top_k_left_svd(head_i.W_O, k=4)    # [d × k]
        QK_basis_j = top_k_left_svd(head_j.W_Q, k=4)    # [d × k]

        # How much does j's query subspace overlap with i's output subspace?
        coact_ij = frobenius_norm(OV_basis_i.T @ QK_basis_j) / k

        head_i.A_edges[j] = (lambda_ * head_i.A_edges[j]
                             + (1 - lambda_) * coact_ij * delta)

        if abs(head_i.A_edges[j]) > theta_edge:
            head_i.edges_out.add(head_j)
            head_j.edges_in.add(head_i)
            # E_ij = 1: head_i is now a committed predecessor of head_j
```

### Valence assignment and full commitment

```python
for head in provisional_heads:
    head.RPE_history.append(delta)

    if head.A_self > theta_commit:
        head.state     = 'committed'
        head.valence   = +1 if mean(head.RPE_history) > 0 else -1
        head.gain      = 1.0    # starts at 1, learned by gradient descent
        # gain parameterized as: 1.0 + softplus(gamma)
        # ensures gain ≥ 1 with smooth gradients
```

---

## Depth Ordering

Each head maintains a soft depth scalar, updated after each
commitment event:

```python
def update_depth(head):
    if len(head.edges_in) > 0:
        # Head should be deeper than its deepest predecessor
        max_pred_depth = max(pred.depth for pred in head.edges_in)
        head.depth = max_pred_depth + softplus(head.depth_offset)
    else:
        head.depth = softplus(head.depth_offset)
        # Roots: depth determined by learned offset from zero
```

Forward pass processes heads in ascending depth order.
A soft depth consistency loss penalizes violations:

```python
depth_loss = sum(
    relu(pred.depth - succ.depth + margin)
    for (pred, succ) in committed_edges
)
total_loss = task_loss + lambda_depth * depth_loss
```

---

## MLP Neuron Accumulator

MLP neurons follow the same pattern as attention heads but simpler —
no edge-level accumulator needed since neuron-to-neuron routing is
implicit through the residual stream:

```python
for neuron in all_mlp_neurons:
    # Activity = mean pre-activation magnitude
    pre_act = r @ neuron.w_in
    activity = mean(abs(gelu(pre_act)))

    neuron.A_self = lambda_ * neuron.A_self + (1 - lambda_) * activity * max(delta, 0)

    if neuron.A_self > theta_head and neuron.state == 'silent':
        neuron.state = 'provisional'
        neuron.RPE_history = []

    if neuron.A_self > theta_commit and neuron.state == 'provisional':
        neuron.state   = 'committed'
        neuron.valence = +1 if mean(neuron.RPE_history) > 0 else -1
        neuron.gain    = 1.0
```

---

## Engineering Requirements

### Dynamic autograd

PyTorch's autograd handles dynamic graphs natively (define-by-run).
The challenge is optimizer state management when new parameters
become active mid-training.

**Recommended approach**: maintain a single global parameter pool
for all head and neuron weights, initialized at the start. Use
gradient masking to zero gradients for silent units rather than
adding/removing parameters. This avoids optimizer state resets.

```python
# Gradient masking in the backward hook
def mask_silent_gradients(module, grad_input, grad_output):
    for head in module.silent_heads:
        for param in head.parameters():
            if param.grad is not None:
                param.grad.zero_()
```

### Graph Neural Network substrate

For the full dynamic graph with committed edge routing,
PyTorch Geometric (PyG) or DGL provides efficient sparse graph
computation primitives. Recommended for Stage 2 and beyond.
For Stage 1 (proof of concept), dense masking is sufficient.

### Commitment mask efficiency

Computing proj(W_O^j) per predecessor exactly is O(d^2 * N_committed).
Use top-k SVD approximation:

```python
def get_output_subspace(head, k=4):
    U, S, Vt = torch.linalg.svd(head.W_O, full_matrices=False)
    return U[:, :k]    # [d × k] — dominant output directions
```

---

## Hyperparameter Defaults

These are starting points. λ is the primary dial — adjust first.

| Parameter | Default | Role |
|-----------|---------|------|
| λ (lambda_) | 0.955 | Primary sparsity control |
| θ_head | 0.1 | Silent → provisional threshold |
| θ_edge | 0.3 | Edge commitment threshold |
| θ_commit | 0.5 | Provisional → committed threshold |
| g_max | 3.0 | Maximum gain (soft cap) |
| lambda_depth | 0.01 | Depth consistency loss weight |
| margin | 0.1 | Depth ordering margin |
| k_svd | 4 | SVD rank for subspace alignment |

---

## What to Measure

### Structural metrics (primary)
- Committed fraction of heads and MLP neurons per task
- Per-task growth: how many new heads/neurons recruited per task
- Edge density: committed edges / possible edges
- Depth distribution of committed graph at convergence
- Excitatory/inhibitory ratio (prediction: ~60/40)

### Efficiency metrics
- FLOPs per forward pass (committed subgraph only)
- Memory footprint vs dense equivalent
- Accuracy per committed parameter

### Topology metrics
- Topological isolation: do different tasks activate disjoint subgraphs?
- Transfer: do later tasks reuse prior committed heads?
- Circuit structure: does the committed graph resemble minimal
  circuits (excitatory + inhibitory head pairs) from mechanistic
  interpretability literature?

---

## Implementation Sequence

### Stage 1 — Proof of concept (M5 Max, no cloud required)

Target: verify the mechanism works on a small synthetic task.

- Implement on IOI (Indirect Object Identification) synthetic task
  — this is exactly the task from the minimal circuits paper, giving
  a known ground truth circuit to compare against
- Pool size: 16-32 attention heads, 64-128 MLP neurons
- Verify: two committed heads emerge (one excitatory, one inhibitory)
  matching the ground truth circuit
- Verify: bimodal committed/silent distribution
- Verify: valence ratio ~60/40 excitatory/inhibitory
- Runtime: hours

### Stage 2 — Language modeling benchmark (A100 required)

Target: compare dynamic graph to fixed-architecture transformer
on a sequential task benchmark.

- Task: sequential fine-tuning on domain-specific text
  (e.g., 5-10 distinct domains: code, medical, legal, news, math)
- Metric: accuracy per committed parameter vs dense baseline
- Prediction: dynamic graph grows domain-specific subgraphs
  reachable from a shared general-language foundation
- Runtime: days

### Stage 3 — The real test (significant compute)

Target: apply to a real language model deployment scenario.

- Start from a pretrained small LM (1-3B parameters)
- Apply dynamic graph mechanism on top: all heads start with
  committed edges unlocked, grow task-specific routing from there
- This is LTN fine-tuning with the correct architecture, not the
  frozen backbone experiments we ran before
- Runtime: weeks

---

## Critical Differences from Previous LTN Experiments

| Previous LTN | Dynamic Graph |
|---|---|
| Fixed architecture | Topology grown from silence |
| Nodes = individual weights | Nodes = attention heads + MLP neurons |
| Gradient sign → valence | RPE history → valence |
| δ = centroid distance | δ = reward prediction error |
| Backprop gates structure | Three-factor rule gates structure |
| ResNet skip connections | No skip connections (no free rides) |
| Layer depth pre-specified | Depth emerges from commitment pattern |
| Silent = zero output | Silent = compute but don't write |

---

## What This Is Not

**Not MoE**: MoE routes dynamically at inference time. The dynamic
graph commits routing statically during training. Same subgraph
active for all inputs at inference.

**Not a pruned transformer**: pruning removes weights from a trained
dense model. This grows weights from silence. The committed subgraph
is not an approximation of a dense model — it is the model.

**Not sparse attention**: sparse attention restricts which tokens
each head attends to. The dynamic graph restricts which heads are
active and which subspaces they read from.

**Not NEAT**: NEAT uses evolutionary search across a population.
This grows topology in a single training run using the three-factor
rule. Differentiable throughout.

---

## Open Questions (Honest)

1. **Provisional head partial writes**: the sigmoid-gated partial
   write for provisional heads is a design choice without strong
   empirical backing. Alternative: provisional heads write nothing
   (like silent heads) until fully committed. Simpler, potentially
   faster convergence, but may slow graph growth.

2. **Negative RPE and recruitment**: the node accumulator only
   uses max(δ, 0). Should negative RPE be able to recruit heads
   (as candidates for inhibitory commitment)? Biologically, this
   is plausible — a synapse active during failure should be a
   candidate for inhibitory structural change.

3. **MLP neuron vs head ordering**: should MLP neurons and
   attention heads be interleaved in depth order, or should all
   attention happen before all MLP computation? Standard transformers
   alternate (attention then MLP per layer). The dynamic graph has
   no layers, so interleaving is natural but more complex.

4. **Edge directionality for MLP**: MLP neurons don't have a
   natural predecessor/successor relationship in the attention sense.
   Consider whether MLP neurons need explicit committed edges or
   whether their routing through the residual stream is sufficient.

5. **Backprop replacement timeline**: contrastive Hebbian learning
   is theoretically viable for the shallow committed graphs this
   architecture produces. Prioritize getting the structure right
   first, then experiment with replacing backprop for weight learning.

