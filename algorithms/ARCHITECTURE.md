# Latent Topology Networks — Architecture Overview

## What LTN Does

LTN discovers and permanently commits sparse network topology during training. Instead of training a fully connected network and hoping important connections survive, LTN starts mostly silent and recruits connections one at a time based on evidence that they're useful. Once committed, a connection is permanent — it can never be un-recruited. This structural commitment is the network's memory: the topology *is* what the network learned.

The system separates structural learning (which connections exist) from parametric learning (what values those connections have). Structural state never receives gradients from the task loss. The two systems use different information sources and operate on different timescales.

---

## Core Primitives

### Edge States (`ltn/weight_state.py`, `ltn/accumulator.py`, `ltn/frontier.py`)

Every weight in the network has a binary state: silent (0) or recruited (1). Silent weights contribute nothing to the forward pass. Recruited weights participate permanently.

Recruitment is governed by a **two-key coincidence gate**:

1. **Local co-activation** — are both endpoints of this weight active together? Computed as `|a_pre| × |a_post|`, averaged over the batch. This is a detached Hebbian signal; no gradients flow through it.

2. **Global novelty signal (δ)** — is the current input novel relative to what the network has seen? High δ means the network is seeing something new and should be more willing to recruit.

Evidence accumulates in a per-weight buffer `c_ij` with exponential decay:

```
c_ij ← λ·c_ij + (1-λ)·co_activation_ij·δ
```

When `c_ij > θ`, the weight recruits and its accumulator resets. The **frontier** constraint adds a prerequisite: both endpoints must be active (above τ_act) for evidence to accumulate. This prevents recruiting isolated weights with no signal path.

`WeightStateManager` tracks the binary state. `CoincidenceAccumulator` tracks evidence. `ActiveFrontierTracker` computes the eligible set. These three components are independent modules composed by the layer implementations.

### Node States (`ltn/node_state.py`)

Nodes (units) have a separate ternary state `n_i ∈ [-1, +1]`:

- **Silent** (n=0): contributes nothing downstream
- **Provisional** (0 < |n| < 1-ε): scaled contribution, still accumulating evidence
- **Committed excitatory** (n=+1): full participation
- **Committed inhibitory** (n=-1): sign-flipped participation

Node state uses different information from edge state:

- **Magnitude/timing**: Hebbian accumulator on net input magnitude × δ determines *when* a node activates
- **Direction**: Accumulated gradient sign over the provisional window determines *whether* the node is excitatory or inhibitory

The gradient sign is a classifier, not an optimizer — it reads `sign(∂L/∂a_i × a_i)` to determine commitment direction. The `sealed` buffer is permanent and monotonic.

### Masked Forward Pass

Every LTN layer computes `output = activation(F.linear(x, mask * weight, bias))` where `mask = state.detach()`. The `.detach()` is critical: it means the task loss gradient flows through the weight values but never through the structural state. The optimizer can change *what* a committed weight does but cannot change *which* weights are committed.

`MaskedOptimizer` (`ltn/optimizer.py`) provides defense-in-depth by explicitly zeroing gradients on silent weights before each optimizer step.

---

## Network Architectures

### MLP (`ltn/network.py`)

The original testbed. `LTNLayer` wraps `nn.Linear` with edge-state recruitment. `LTNNetwork` stacks layers with configurable activation, per-layer thresholds, and initial sparsity seeding. Validated on Permuted-MNIST (5 tasks): LTN+EWC achieves 95.9% average accuracy at 29% of dense FLOPs.

### Ternary MLP (`ltn/ternary/continuous_state.py`)

Extends the binary recruitment state to continuous `s_ij ∈ [-1, +1]`. The commitment state of uncommitted weights decays back toward zero each step (λ_decay=0.9) — the structural participation fades if not reinforced by ongoing co-activation evidence. The underlying weight values are never touched by this decay. Allows inhibitory weights (negative s values) and asymmetric evolution rates (excitatory recruits faster than inhibitory). The `sealed` buffer tracks permanent commitments separately from the dynamic threshold, preventing the "committed fraction decreasing" bug when adaptive ε changes.

### Ternary Conv / ResNet-18 (`ltn/ternary/conv_layer.py`, `ltn/ternary/resnet.py`)

Per-weight recruitment on 4D conv kernels `[out_c, in_c, kH, kW]`. Co-activation is computed at the channel level (spatial positions collapsed). `TernaryResNet18` wraps a CIFAR-adapted ResNet-18 (3×3 initial conv, no maxpool) with ternary recruitment on every conv layer. Includes warmup calibration for per-layer ε from the s-value distribution.

### Node Networks (`ltn/node_network.py`, `ltn/decoupled_node_network.py`)

Two variants of combined edge+node LTN:

- **Gated** (`NodeLTNNetwork`): node state gates edge eligibility. Edges can only recruit if both endpoint nodes are active. This limits capacity — monotonic improvement with higher node seeding proved the gate was the bottleneck.

- **Decoupled** (`DecoupledNodeLTNNetwork`): edges recruit independently; nodes activate as a *consequence* of edge commitment. When a node's first edge commits, the node enters provisional state. No random seeding. This is the principled design: topology discovery drives node activation, not the reverse.

MLP experiments showed node states don't help on fully connected graphs — nodes have no semantic identity when every unit connects to every other unit.

### LTN Vision Transformer (`ltn/transformer/`)

The transformer architecture where node states become meaningful: attention heads have learned functional specialization.

**`ltn_attention.py`** — Per-head edge recruitment on W_Q, W_K, W_V weight matrices:

- **Co-activation signal**: L2-normalized cross-attention (input embedding × attention output). The normalization prevents magnitude-driven cascade recruitment — it measures relative dimensional prominence, not raw activation strength. No spatial frontier; recruitment is purely accumulator-threshold.

- **Head-level node states**: attention concentration (L2 norm of softmax scores) drives head activation. Bounded in [1/n_tokens, 1]. Heads enter provisional state when their first edge commits and accumulate gradient sign evidence for excitatory/inhibitory classification.

**`ltn_vit.py`** — Full LTN ViT combining LTN attention with standard MLP blocks. `forward_with_intermediates()` returns per-layer hidden states for representation distillation. `warmup_calibrate()` sets accumulator thresholds from the p90 of the warmup co-activation distribution.

**`distillation.py`** — Representation distillation replaces EWC for value protection on transformers. Diagonal Fisher fails on transformers because attention weight importance is collectively determined (the marginal per-weight gradient is near-zero). Instead:

- At each task boundary, store class-balanced exemplars (40 per class) with their logits AND per-layer hidden states
- During subsequent training, penalize:
  - KL divergence on softmax outputs (temperature-scaled)
  - L2 distance on per-layer hidden states
- Per-layer distillation resists the memorization failure mode where logit-only distillation satisfies the KL constraint on stored exemplars while the underlying representations drift

---

## Memory Module (`ltn/memory/`)

An optional associative memory system for novelty computation and offline consolidation.

**`centroid.py`** — EMA class centroids in representation space. Provides δ as normalized distance from nearest centroid (supervised or unsupervised mode).

**`pattern_sep.py`** — Sparse encoding via a split projection matrix: frozen random rows (orthogonalize) + trainable rows (adapt). TopK activation produces sparse codes. `LearnedDecoder` reconstructs from sparse codes; `DecoderVersionManager` checkpoints decoder states for versioned reconstruction during consolidation.

**`hopfield.py`** — Modern Hopfield network for pattern storage and retrieval. Fixed capacity with redundancy-based eviction. Retrieval via softmax attention over stored patterns.

**`consolidation.py`** — Offline replay of stored patterns via distillation (KL on outputs) or direct-write (cosine similarity gradient on original weights).

**`retrieval_monitor.py`** — Event-driven consolidation: periodically sample stored patterns, check if the network can still reconstruct them, fire selective consolidation if quality dropped. Selective at two levels: pattern-specific (only degraded patterns) and weight-specific (only committed weights with above-median gradient magnitude).

**`module.py`** — Integrates all memory components into a single interface: `compute_delta()`, `maybe_write()`, `reconstruction_loss()`, `consolidation_step()`.

---

## Baselines and Training (`baselines/`)

**`dense_sgd.py`** — Dense MLP with no continual learning protection. The forgetting baseline.

**`ewc.py`** — Online Elastic Weight Consolidation. Diagonal Fisher penalty `λ/2 · F · (θ-θ*)²` accumulated across tasks.

**`ltn_ewc.py`** — LTN + EWC hybrid. The strongest MLP result (95.9% on Permuted-MNIST). Supports binary and ternary LTN, multiple δ modes (loss proxy, supervised/unsupervised centroids), and sparse Fisher masking (Fisher computed only on committed weights).

---

## Data and Evaluation

**`data/loaders.py`** — Task generators:
- `PermutedMNIST`: N tasks with fixed pixel permutations, 10 classes each
- `SplitCIFAR100`: 20 tasks × 5 classes, flattened for MLP
- `SplitCIFAR100Conv`: same split, images kept as 3×32×32 for conv/ViT
- `SplitCIFAR100ResNet`: pre-extracts frozen ResNet-18 features

**`metrics/continual.py`** — Accuracy matrix tracking: records `acc[trained_up_to][eval_task]`, computes average accuracy, backward transfer (BWT), and forward transfer (FWT).

---

## Tests

**`tests/test_invariants.py`** — 12 edge-level invariants: frontier constraint, gradient isolation, sealing permanence, silent-weight zero contribution, recruitment monotonicity, masked optimizer correctness.

**`tests/test_node_invariants.py`** — 8 node-level invariants: silent nodes produce zero, inhibitory sign flip, node state detached, sealed buffer monotonic, eligible edge mask, committed fraction from sealed.

**`tests/test_transformer_invariants.py`** — 10 transformer invariants: sealed monotonicity (edge and head), co-activation shape, attention concentration bounds, head activation from edge commit, masked forward, no-frontier accumulation, full network cycle.

---

## Design Principles

**Structural-parametric separation**: structural state (masks, node states) never receives task-loss gradients. Recruitment is driven by co-activation × novelty, not by the optimizer.

**Two-key gate**: recruitment requires both local evidence (co-activation) and global evidence (novelty). Neither alone is sufficient. This prevents both spurious recruitment from noise and premature recruitment from familiar inputs.

**Permanent commitment**: once a weight or node is recruited, it stays. The `sealed` buffer is monotonically True. This is the network's structural memory — it cannot unlearn topology.

**Subtraction over addition**: bugs are fixed by removing the cause, not adding workarounds. When adaptive ε caused committed weights to "uncommit," the fix was a permanent sealed buffer, not a clamp on ε.

**Architecture-appropriate signals**: MLP co-activation uses pre/post nonlinearity. Conv co-activation uses channel-level signals. Transformer co-activation uses cross-attention (input × attention output) with L2 normalization. Each architecture gets a co-activation signal with genuine causal separation through its specific nonlinearity.
