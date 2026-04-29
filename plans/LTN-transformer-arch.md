# LTN Transformer Architecture
# Sparse Topology Discovery in Attention-Based Networks

---

## Motivation

The MLP experiments established that LTN requires architectures where
units have semantic identity — where "should this unit participate?" is
a meaningful question. Transformers satisfy this requirement naturally:
attention heads have learned functional specialisation (syntax, semantics,
position, coreference), and the question of whether a head should be
active for a given task is both answerable and consequential.

The frozen ResNet-18 result (75.8% vs EWC 70.0%) demonstrated that LTN
adds value when operating on structured representations. The transformer
direction extends this: rather than applying LTN to the classification
head on top of frozen features, apply it to the attention mechanism
itself — the part of the architecture that is already computing a dynamic
topology every forward pass.

---

## Core Architectural Insight

Attention is already topology discovery, just soft and transient.

Each attention head computes a connectivity pattern between token
positions: which positions attend to which. This pattern changes every
forward pass — it's a dynamic topology parameterised by learned weights.
LTN on attention weights would make some of those patterns permanent:
once an attention pattern commits, it stays. The head is the natural
node unit; the per-position attention weights are the edges.

The Hopfield-attention equivalence (Ramsauer et al. 2020) makes this
precise: attention is pattern retrieval. LTN on attention weights asks:
which pattern retrievals should be permanently committed to this task's
topology?

---

## Architecture Design

### Base: Vision Transformer (ViT-Tiny)

ViT-Tiny for architecture validation, scaling to ViT-S for paper
results. CIFAR-adapted: patch_size=4 (32/4 = 8 → 64 patches + 1
cls token = 65 tokens).

ViT-Tiny spec: d_model=192, n_heads=3, depth=12, mlp_ratio=4, ~5.7M params.

Key properties that make transformers compatible with LTN:

- **Layer normalisation** (not batch norm): compatible with co-activation
  dynamics. BatchNorm suppresses magnitude variation needed for
  differential recruitment.
- **Attention heads with semantic identity**: each head has a learned
  functional role that can be classified as excitatory or inhibitory.
- **Sparse attention patterns**: not all positions attend to all others
  at full strength — there is genuine topology structure to discover.
- **MLP blocks separate from attention**: value protection (EWC or
  consolidation) can be applied differently to attention weights
  (topology) and MLP weights (values).

### Co-Activation Signals for Attention Weights

The standard LTN co-activation signal (pre × post across a nonlinearity)
does not transfer directly to attention weight matrices. For a projection
$W_Q \in \mathbb{R}^{d_{\text{model}} \times d_{\text{head}}}$, the
pre-activation is input embedding $x$ and the post-activation is query
$q = W_Q x$ — a linear function of the input with no separating
nonlinearity. The naive co-activation $x_i \cdot q_j$ is dominated by
input magnitude, not by interesting co-activation structure.

Two-level co-activation signal, each with genuine causal separation:

**Head-level co-activation (for node state recruitment):**
Attention concentration via L2 norm of attention scores:

$$\text{conc}(h) = \mathbb{E}_i\left[\sum_j \alpha_{ij}^{(h)2}\right]$$

Bounded in $[1/n_{\text{tokens}}, 1]$. High when the head has sharp,
concentrated attention (actively computing something); equals $1/n$
when the head attends uniformly (not contributing). This is NOT the
mean attention score (which is always $1/n$ due to softmax
normalisation — a degenerate signal).

The head-level accumulator:
$$c_h \leftarrow \lambda \, c_h + (1-\lambda) \cdot \text{conc}(h) \cdot \delta$$

**Weight-level co-activation (for edge state recruitment):**
Cross-attention co-activation — input embedding dimension $i$
co-activating with attention output dimension $j$:

$$a_i^{\text{pre}} = x_i, \quad a_j^{\text{post}} = \text{AttnOutput}_j^{(h)}$$

where $\text{AttnOutput}^{(h)} = \sum_k \alpha_{ik}^{(h)} V_k^{(h)}$ is
the output of the full attention computation for head $h$.

This preserves causal separation: the path from $x_i$ to
$\text{AttnOutput}_j$ passes through the softmax nonlinearity (for
$W_Q$ and $W_K$) or the attention weighting (for $W_V$), providing
the same kind of genuine co-activation that the ReLU provides in MLP
layers.

**Note on $W_Q$/$W_K$ vs $W_V$ indirectness:** For $W_V$, the causal
chain is short ($x \to W_V \to v \to \text{weighted sum} \to
\text{output}$). For $W_Q$ and $W_K$, the chain passes through the
softmax, making the co-activation signal more context-dependent —
it depends on which keys/values are present. Track Q/K/V recruitment
rates separately in diagnostics to detect if this causes differential
recruitment dynamics.

### Frontier: Accumulator Threshold Only

No spatial adjacency for transformer weights. Embedding dimensions have
no guaranteed semantic relationship, unlike spatial positions in conv
kernels. A weight is eligible for recruitment when its accumulator
exceeds threshold — period. The ActiveFrontierTracker is not used;
recruitment is purely accumulator-driven.

### LTN Applied to Attention Weights

The attention weight tensor for each head $h$ in layer $\ell$:
$$W_Q^{(h,\ell)}, W_K^{(h,\ell)}, W_V^{(h,\ell)} \in
\mathbb{R}^{d_{\text{model}} \times d_{\text{head}}}$$

Each weight in these matrices gets a ternary commitment state
$s_{ij} \in [-1,+1]$, evolving via the two-key gate:
- **Local co-activation**: cross-attention co-activation (see above)
- **Global novelty signal**: $\delta$ from the memory module

### Node States on Attention Heads

Each attention head $h$ in layer $\ell$ gets an explicit node state
$n_{h,\ell} \in [-1,+1]$:

- **Excitatory committed head** ($n = +1$): head participates fully,
  attending to its specialised patterns
- **Inhibitory committed head** ($n = -1$): head actively suppresses
  competing attention patterns in its neighbourhood
- **Silent head** ($n = 0$): head does not participate

Node state acquired via `on_edge_committed` callback: when the first
weight in a head commits, the head enters provisional state and
accumulates gradient sign evidence.

**Small population concern:** ViT-Tiny has 3 heads × 12 layers = 36
heads. This is much smaller than MLP experiments (400+ nodes per layer).
The gradient sign accumulator needs longer provisional windows to reach
confident excitatory/inhibitory classification. Configurable provisional
duration with a higher default than MLP (eta_n smaller or theta_n
higher). Track sign accumulator statistics per head across tasks if
needed.

This is the right substrate for node-state inhibition. Unlike MLP
nodes (interchangeable in a fully connected graph), attention heads
have pre-existing functional identity. An inhibitory committed head
suppresses competing attention patterns — this is a semantically
meaningful operation, not just sign-flipping activations in a
homogeneous layer.

### Two-Phase Architecture

The transformer naturally separates into two phases per forward pass:

**Phase 1 — Topology** (attention mechanism):
- LTN recruitment operates on attention weight matrices
- Node states classify each head as excitatory or inhibitory
- Committed attention patterns are sealed — they cannot be overwritten
- This is the structural memory of the network

**Phase 2 — Values** (MLP blocks):
- Standard gradient descent on MLP weights
- EWC-style value protection on committed MLP weights
- Phase 1 focuses on attention for experimental isolation
- Phase 2 ablation: apply LTN to MLP blocks too (they are structurally
  similar to the MLP layers where LTN already works — up-project →
  nonlinearity → down-project)

This separation is natural but not necessarily permanent. Attention is
topology (which positions relate to which). MLP is computation (what to
do with those relationships). LTN commits the topology; EWC protects
the computation. Whether LTN on MLP blocks adds value beyond EWC is an
empirical question for Phase 2.

---

## Experiment Design

### Benchmark

**Sequential fine-tuning on structured tasks** — the setting where
continual learning and efficiency both matter:

- Split-CIFAR-100 (20 tasks) — existing benchmark, direct comparison
- Sequential NLP tasks (e.g., CORe50, or sequential sentiment/topic
  classification) — tests whether topology discovery works on language
- Long task sequences (50+ tasks) — tests whether the compounding
  advantage continues to scale

### Baselines

- Dense EWC on ViT
- LoRA fine-tuning (the current industry standard for efficient
  sequential fine-tuning)
- Standard ViT with replay
- LTN+EWC on MLP head only (frozen backbone — existing result)

### Key comparisons

1. **LTN on attention vs LTN on MLP head only**: does applying LTN
   to the attention mechanism add value beyond applying it only to
   the classification head?

2. **Node states on attention heads vs edge states only**: does
   head-level inhibition add value that edge-level commitment alone
   doesn't? This is the test the MLP experiments couldn't run.

3. **LTN vs LoRA for sequential fine-tuning**: LoRA adds new
   parameters for each task. LTN commits existing parameters. Which
   produces better retention-plasticity tradeoff at equivalent
   parameter budget?

### Key diagnostics

- **Per-head commitment trajectory**: which heads commit early (general
  features) vs late (task-specific)?
- **Inhibitory head fraction per layer**: does the 35-41% stable
  inhibitory fraction from MLP experiments appear at the head level?
- **Return-to-silence rate per head**: are provisional attention weight
  patterns being explored and rejected, or committing immediately?
- **Cross-task attention pattern overlap**: do early tasks establish
  general attention patterns that later tasks reuse? Measurable via
  Jaccard similarity between committed weight sets across tasks.

---

## Implementation Plan

### Phase 0 — Minimal ViT + architecture validation (MPS)

1. Custom ViT-Tiny (d_model=192, n_heads=3, depth=12, patch_size=4)
   for CIFAR. Minimal, no external dependencies. Hooks for attention
   weight access and activation caching.
2. Verify baseline ViT-Tiny trains on CIFAR-100 (single task) to
   reasonable accuracy on MPS. Establish training recipe.
3. Split-CIFAR-100 baseline: sequential fine-tuning without protection.

### Phase 1 — Edge-state LTN on attention weights

4. LTN attention layer: per-head WeightStateManager for W_Q, W_K, W_V.
   Cross-attention co-activation (input × attn_output) for accumulator.
   No frontier — accumulator threshold only.
5. Head-level NodeStateManager: L2 attention concentration as
   accumulator signal. on_edge_committed activates head. Gradient sign
   for excitatory/inhibitory. Longer provisional windows than MLP.
6. LTN ViT network: combines LTN attention + standard MLP blocks +
   EWC on MLP weights.
7. Smoke test on MPS: 2-3 tasks, verify recruitment fires, heads
   activate, sealed monotonicity holds.
8. Invariant tests: sealed monotonicity, co-activation bounds, head
   activation on edge commit, concentration computation.
9. Split-CIFAR-100 comparison: ViT baseline vs ViT+EWC vs ViT+LTN
   (edge-only) vs ViT+LTN (edge+node).
10. Diagnostics: per-head commitment trajectories, Q/K/V recruitment
    rates, inhibitory fraction, return-to-silence, cross-task overlap.

### Phase 2 — Ablations

11. LTN on MLP blocks: apply same edge-state recruitment to transformer
    MLP up/down projections. Compare LTN-attention-only vs LTN-everywhere.
12. LoRA comparison: equivalent parameter budget, same task sequence.

### Phase 3 — Scale and NLP (cloud compute)

13. ViT-S (22M params) on Split-CIFAR-100 for paper results.
14. BERT or GPT-2 backbone on sequential text classification.
15. Long task sequences (50+ tasks) to test compounding advantage.

---

## Expected Results

**Phase 1**: LTN+EWC on ViT attention should outperform LTN+EWC on
MLP head only (current 75.8%), because topology discovery in the
attention mechanism captures more task-specific structure than
topology discovery in a thin classification head. Prediction: 78-82%
on Split-CIFAR-100 with attention-level recruitment.

**Phase 2**: Node states on attention heads should add value that
node states on MLP nodes did not — because attention heads have
semantic identity. Prediction: head-level inhibition improves BWT
by 2-4 points relative to edge-only LTN on ViT.

**Phase 3**: LTN on transformer should be competitive with LoRA for
sequential fine-tuning at equivalent parameter budget, with the
advantage that committed attention patterns are structurally protected
rather than just regularised. Prediction: LTN matches LoRA accuracy
with better retention on oldest tasks.

---

## Compute Requirements

**Phase 0-1 (architecture validation): M5 Max with MPS**
- ViT-Tiny (5.7M params): feasible on MPS, estimated ~10-30 min per
  20-task run depending on epochs per task
- All architecture questions (co-activation signals, recruitment
  dynamics, head node states) can be answered at this scale

**Phase 2 (ablations): M5 Max with MPS**
- Still ViT-Tiny scale, multiple configurations
- Use parallel_sweep.py with 6+ workers for hyperparameter search

**Phase 3 (paper results): cloud GPU**
- ViT-S (22M params): A100 single GPU, ~2-4 hours per 20-task run
- BERT/GPT-2: A100 or H100
- Only move to cloud after architecture is validated on MPS

---

## What This Paper Contributes

1. First application of structural topology commitment to transformer
   attention mechanisms
2. Empirical validation that attention heads are the right granularity
   for node-state inhibition
3. Comparison of LTN vs LoRA for sequential fine-tuning — directly
   relevant to the industry problem of continuous model adaptation
4. Characterisation of which attention heads commit early (general)
   vs late (task-specific) — interpretability contribution independent
   of continual learning
