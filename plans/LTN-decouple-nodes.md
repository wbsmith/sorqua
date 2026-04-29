# LTN Decoupled Node-State Architecture
# Plan: Hybrid Edge-First Topology with Data-Driven Node Activation

---

## The Core Insight

The node-state experiments revealed two distinct things:

1. **Node-level inhibition is essential** — 30 point gap between full
   ternary (80.7%) and excitatory-only (51.0%). The 35-41% stable
   inhibitory fraction in L0 is structurally load-bearing, not decorative.

2. **Node states as prerequisite gates are the wrong design** — using
   node recruitment to restrict edge eligibility creates a capacity
   bottleneck. The monotonic improvement with higher seeding (0.2 →
   0.3 → 0.5) shows the node gate was the limiting factor, not the
   node state mechanism itself.

The resolution: **decouple node state acquisition from edge eligibility**.
Node states characterise the committed topology; they do not gate access
to it.

---

## Architecture: Edge-First, Node-Consequent

### Principle

- **Edge-level recruitment** discovers which connections belong in the
  topology. This is the primary topology discovery mechanism. It proceeds
  exactly as in the current edge-ternary model — the two-key gate, the
  active frontier, the sealed buffer. No change.

- **Node states are acquired as a consequence of edge commitment**, not
  as a prerequisite to it. When a node's first edge commits, that node
  enters provisional state and begins accumulating gradient sign evidence.
  The node state classifies the functional role of each recruited node
  within the committed topology.

- **No random seeding of nodes**. No `node_initial_sparsity` hyperparameter.
  No separate seeding phase. Node activation is entirely data-driven,
  determined by which edges commit first.

### What node states are for

Node states answer a different question than edge states:

| Level | Question | Information source |
|---|---|---|
| Edge state $s_{ij}$ | Does this connection belong in the topology? | Hebbian co-activation × δ |
| Node state $n_i$ | What functional role does this node play? | Accumulated gradient sign |

Edge states do topology discovery. Node states characterise the discovered
topology. The two levels are complementary, not hierarchical.

---

## Data-Driven Node Activation

### How it works

All nodes start silent ($n_i = 0$). No random initialisation.

When any edge $(i \to j)$ commits (its edge state seals), both endpoint
nodes $i$ and $j$ immediately enter provisional state if they are
currently silent:

```python
def on_edge_committed(self, node_i: int, node_j: int):
    """
    Called when edge (i→j) commits. Activates silent endpoint nodes.
    O(newly committed edges) per step — negligible cost.
    """
    for node in [node_i, node_j]:
        if self.n[node] == 0 and not self.sealed[node]:
            self.n[node] = 1e-6   # enter provisional, initially positive
            # sign determined by gradient accumulation from here forward
```

### The growth pattern

The topology grows as a connected subgraph rooted at the first committed
edges, expanding outward through subsequent commitments:

1. **First commitments**: edges with strongest sustained co-activation
   under δ commit first. Their endpoint nodes activate. The data chose
   these — no random selection.

2. **Frontier expansion**: the active edge frontier expands around
   committed nodes. New edges commit, activating more nodes.

3. **Node state evolution**: nodes accumulate gradient sign evidence as
   their edges participate in training. Nodes with many committed edges
   accumulate evidence faster and seal with more reliable sign.

4. **Inhibitory surround**: nodes sealing as inhibitory ($n_i = -1$)
   suppress their downstream neighbourhood, shaping the boundary of
   further expansion. This is lateral inhibition at the topology level —
   inhibitory committed nodes create exclusion zones that prevent
   redundant recruitment.

The growth is tree-like: connected, locally coherent, expanding from
evidence rather than from random initialisation.

### Computational cost

- No separate seeding pass — zero additional epochs
- `on_edge_committed` is O(newly committed edges) per step, called
  during the existing sealed buffer update
- Node state variables: one float per node per layer — negligible
- Gradient sign accumulator: one float per node per layer — negligible
- Total overhead over edge-ternary: ~1-2% per step

---

## Node State Evolution (unchanged from spec)

Node states evolve via the accumulated gradient sign mechanism from
LTN_node_state_spec.md, with two corrections applied:

- Provisional mask: `(self.n != 0) & (~self.sealed)` — includes nodes
  in negative provisional phase (heading toward -1)
- Sign collection continues through zero-crossing — a node heading
  toward -1 passes through zero, this is intended behavior

The key difference from the previous spec: node states are never used
to gate edge eligibility. The `get_eligible_edge_mask` function from
Section 7 of the spec is **removed**. The edge frontier is computed
purely from activation threshold and adjacency, as in the current
edge-ternary model.

---

## Implementation Delta from Current Codebase

### Remove

- `node_initial_sparsity` hyperparameter
- Random node seeding at initialisation
- `get_eligible_edge_mask` — node-level gate on edge eligibility
- AND composition of node eligibility into edge frontier

### Add

- `on_edge_committed(node_i, node_j)` callback in NodeStateManager
- Call this callback from WeightStateManager whenever a new edge seals
- Node state variables initialised to zero (all silent)
- Gradient sign accumulation starting from first committed edge

### Unchanged

- All edge-state machinery (WeightStateManager, frontier, accumulator)
- Node state evolution and sealing (Sections 3, 4 of spec)
- Provisional mask fix: `!= 0` not `> 0`
- Inhibitory edge accumulator policy: no reset on sign flip
- Sealed buffer invariant: `sealed.float().mean()` only
- λ=0.9 for both edge and node accumulators

---

## Predicted Results

### Primary prediction

Node+Edge decoupled should match or exceed edge-ternary (94.4% baseline)
because:
- Edge recruitment is identical to edge-ternary (no node gate overhead)
- Inhibitory nodes add topological sharpening that edge-ternary lacks
- The 35-41% stable inhibitory fraction from the constrained experiments
  should persist — it reflects the data's functional requirements, not
  the seeding distribution

### Secondary predictions

- **Inhibitory fraction**: L0 stabilises at 35-45%, L1 at 20-25%, L2
  at ~0%. Same layer gradient as observed, now without seeding bias.
- **Return-to-silence**: comparable to edge-ternary (64% average on
  frozen backbone, higher on native conv). Node gating no longer
  restricts which edges enter the provisional pool.
- **T0 retention**: better than edge-ternary due to inhibitory nodes
  sharpening early-layer representations and reducing inter-task
  interference.
- **Accuracy-efficiency tradeoff**: same smooth η_s knob as edge-ternary,
  because edge recruitment dynamics are unchanged.

### The critical test

If node+edge decoupled exceeds 94.4% (edge-ternary baseline) at
comparable FLOPs: the inhibitory node mechanism is adding real value
on top of the existing edge-ternary architecture.

If it matches but does not exceed: the inhibitory nodes and edge
topology are doing equivalent work and the architecture is a lateral
move rather than an improvement.

If it falls below: something unexpected about the node state dynamics
is interfering with edge recruitment even without the explicit gate.
Diagnose by checking whether gradient sign accumulation is disrupting
the parametric updates.

---

## Experiment Design

### Comparison set (Permuted-MNIST, 5 tasks)

```
Edge-ternary LTN+EWC (η_s=0.05, ε=0.5)     ← baseline: 94.4%
Node+Edge decoupled (same edge hyperparams)   ← primary new result
```

### Hyperparameters for node states

Start with the values from the validated spec:

| Parameter | Value | Notes |
|---|---|---|
| η_n (node structural lr) | 0.01 | Start conservative |
| λ_n (node accumulator decay) | 0.9 | Same as edge — steady state |
| θ_n (node provisional threshold) | 0.01 | Low — fast activation |
| ε_n (node seal epsilon) | 0.1 | Seal at \|n\|≥0.9 |

No node_initial_sparsity — removed entirely.

### Diagnostics to log

Per task, per layer:
- Committed node fraction (from `sealed.float().mean()`)
- Excitatory/inhibitory split
- Node activation timing (which task triggered each node's first edge commit)
- Edge-level return-to-silence rate (should match edge-ternary)
- T0 accuracy across tasks

### Success criteria

1. Accuracy ≥ 94.4% (matches edge-ternary baseline)
2. Inhibitory nodes reach n=-1 (histogram check)
3. L0 inhibitory fraction 35-45%, stable from task 2-3 onward
4. Edge return-to-silence rate ≥ edge-ternary rate

---

## Connection to Broader Architecture

### Why this matters for ViT

In a Vision Transformer, node states map naturally onto attention heads.
Under the decoupled architecture:
- Attention weight matrices are subject to edge-level LTN recruitment
  (which attention connections belong in the topology)
- Each attention head acquires a node state when its first weights commit
  (what functional role does this head play — excitatory or inhibitory)
- Inhibitory committed heads implement active suppression of competing
  attention patterns — the ViT analog of inhibitory nodes suppressing
  competing input features in the MLP

The decoupled architecture is the right design for ViT because attention
heads activate naturally as their weights are recruited, without any
arbitrary seeding of which heads are eligible to participate.

### Connection to curriculum hypothesis

Data-driven node activation means the growth pattern of the topology
reflects the statistical structure of the training data. With a
coarse-to-fine curriculum:
- Early general tasks establish the core committed structure
- That structure determines which nodes activate (via `on_edge_committed`)
- Later specific tasks grow the topology outward from the general core

The curriculum shapes the topology by shaping which edges commit first.
The node activation pattern is then a direct reflection of the curriculum's
structure — a diagnostic for whether the curriculum is producing the
intended topological hierarchy.

---

## Files to Create/Modify

**Modify** (from existing node-state implementation):
- `ltn/node_state.py`
  - Remove: `node_initial_sparsity`, random seeding logic
  - Add: `on_edge_committed(node_i, node_j)` method
  - Remove: `get_eligible_edge_mask` method
  - Keep: all evolution, sealing, sign accumulation logic

- `ltn/weight_state.py`
  - Add: callback to `node_state_manager.on_edge_committed(i, j)`
    when a new edge seals in `_commit_edges()`
  - Remove: call to `get_eligible_edge_mask` in frontier computation

- `ltn/frontier.py`
  - Remove: node eligibility AND from frontier computation
  - Keep: activation threshold frontier unchanged

**New**:
- `experiments/exp_decoupled_nodes.py`
- `configs/exp_decoupled.yaml`

**Unchanged**:
- `ltn/accumulator.py`
- `ltn/memory/` (all memory module components)
- All existing experiment scripts
