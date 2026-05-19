# Locked Topology Networks (LTN) — Implementation Plan
# v2 — Updated with reviewer feedback

## What We Are Building and Why

Standard deep networks are dense and uniformly plastic: every weight
participates in every forward pass, and every gradient step can modify
every parameter. This causes two well-known problems simultaneously —
wasteful computation over irrelevant connections, and catastrophic
forgetting when tasks arrive sequentially.

LTNs address both with a single architectural primitive drawn from
synaptic plasticity research: a **two-key conjunctive gate** on structural
change. A connection only becomes active when local co-activation and a
global novelty signal coincide. Once active, the connection is permanently
committed (sealed) to that encoding. New tasks recruit from remaining
silent capacity. The result is a sparse, growing topology that partitions
itself across tasks without explicit task labels, replay buffers, or
regularisation penalties.

---

## Architecture Overview

### Main Network

- Standard feedforward network (MLP first, then ResNet backbone)
- Every weight `w_ij` has two components:
  - **Numeric value** `w_ij` — updated by gradient descent
  - **Recruitment state** `s_ij ∈ {0, 1}` — binary in baseline model
- **Effective weight**: `w̃_ij = s_ij · w_ij`
- Silent weights contribute nothing to forward pass or gradients
- Once recruited, `s_ij` is permanently sealed

### Active Frontier — Implement First

**Critical efficiency constraint**: the accumulator update is O(|W|) per
step if applied naively. This must not happen.

Maintain an **active frontier** — the set of silent weights where at
least one endpoint unit exceeded activation threshold `τ_act` in the
current forward pass. Only frontier weights accumulate. This reduces
per-step cost from O(|W|) to O(|active units| × avg fan-out), a small
fraction of |W| at target sparsity.

`τ_act` is an explicit hyperparameter. Frontier update is the first
operation after every forward pass. Implemented in `frontier.py` before
anything else.

### Two-Key Recruitment Rule

For frontier silent weights only, per step:
```
c_ij ← λ · c_ij + (1 - λ) · a_i · a_j · δ
```
- `a_i`, `a_j` = pre/post activations
- `δ ∈ [0,1]` = global novelty signal
- `λ` = decay constant

Recruitment fires when `c_ij > θ`:
```
s_ij ← 1,  c_ij ← 0
```

Neither `a_i · a_j` alone nor `δ` alone is sufficient. Both must coincide.

### Dual Learning Dynamics — Explicit Decoupling

Two separate, deliberately decoupled dynamics run simultaneously:

- **Parametric**: gradient descent on `w_ij`, driven by task loss `L`
- **Structural**: Hebbian accumulation on `s_ij`, driven by `a_i · a_j · δ`

`s_ij` never receives `∂L/∂w`. Enforced by `.detach()` in the accumulator
update. This is intentional — coupling structural decisions to task loss
is what causes catastrophic forgetting. The decoupling is a design
requirement, not an approximation.

### Memory Module

Generates `δ` as a memory-relative novelty signal: *how different is
this input from anything already stored?*

**Pattern Separation Layer**
- Input: penultimate-layer representation `h ∈ R^d`
- Output: sparse code `z ∈ R^D`, D >> d
- `z = TopK(W_dg · h, k)`, k/D ≈ 0.02–0.05
- Use `entmax` (smooth TopK) during training; hard TopK at inference
- `W_dg` partially random, partially learned

**Sparse Associative Memory**
- Modern sparse Hopfield network
- Stores codes `Z = [z^(1), ..., z^(M)]`
- Retrieval: `z* = softmax(β · Z^T · z_q) · Z`
- Write only when `δ > δ_write`
- **Capacity management — eviction policy**: when the pattern buffer
  reaches capacity, evict based on **redundancy**, not recency.
  LRU is the wrong policy: a pattern written early and not retrieved
  recently may represent a rare class the network hasn't seen in a
  while — exactly the pattern most important to retain. Evict instead
  the pattern whose nearest neighbour in Z is closest:
  ```
  evict = argmax_m  max_{m'≠m} J(z^(m), z^(m'))
  ```
  This keeps the stored set maximally diverse and protects rare
  encodings. Retrieval frequency remains the **consolidation** trigger
  (frequent patterns get transferred to main network), but it is
  entirely independent of the eviction decision. A pattern can be
  evicted without being consolidated (redundant but infrequent); a
  pattern can be consolidated without being evicted (frequent but
  not redundant).

**Novelty Comparator**
- Default metric: **Jaccard similarity over support sets**
  ```
  J(z, z*) = |supp(z) ∩ supp(z*)| / |supp(z) ∪ supp(z*)|
  δ = 1 - J(z, z*)
  ```
  Rationale: cosine similarity is unstable for sparse TopK codes —
  small input perturbations can flip which k entries survive, making δ
  noisy. Jaccard operates on support set membership only, stable to
  magnitude variation.
- Smooth alternative: entmax + cosine during training, Jaccard at inference
- Detached from main gradient graph

**Learned Decoder φ⁻¹** (required for Strategy B)
- Small MLP trained alongside pattern separation layer
- Supervised by reconstruction loss: `||φ⁻¹(z) - h||²`
- Trained during online phase; used only during consolidation
- Rationale: pseudoinverse of `W_DG` is unsuitable — TopK zeroes most
  entries and the pseudoinverse cannot distinguish gate-zeroed from
  genuinely small entries. Learned decoder sees actual sparse codes.
- **Decoder versioning**: the DG layer's learned component drifts during
  training. Consolidation uses old sparse codes stored at encoding time,
  so the decoder must match the DG state at encoding, not at consolidation.
  Each pattern stored in Z is tagged with a decoder version ID. The decoder
  is checkpointed periodically (at least every T steps, aligned with
  consolidation). `ConsolidationScheduler` loads the matching decoder
  checkpoint when running Strategy B. Without versioning, DG drift makes
  the direct-write target meaningless.
- Must be specced now; implemented in Phase 2.

**Consolidation Scheduler**
- Runs offline every T gradient steps
- Identifies high-retrieval-frequency patterns
- Applies consolidation strategy (A or B)
- Prunes low-frequency patterns, freeing capacity

---

## Experiments

### Experiment 1 — Binary LTN, Loss Proxy δ

**Goal**: establish recruitment gate baseline using simplest δ signal.

**Setup**: normalised training loss as δ proxy. Benchmarks:
Split-CIFAR-100 (20 tasks × 5 classes), Permuted-MNIST (10 permutations).

**Known limitation**: raw loss conflates novelty with difficulty. High
loss on a familiar pattern triggers recruitment identically to high loss
on a novel pattern. This is the exact failure mode §4 identifies as
motivation for the memory module. Results should be interpreted with
this caveat. Experiment 1a provides the control.

---

### Experiment 1a — Binary LTN, Centroid Heuristic δ (NEW)

**Goal**: isolate the contribution of a better δ signal without the full
memory module. Provides the missing rung between raw loss and the full
Memory Module.

**Two variants** (run both):

**1a-supervised**: uses class label to select centroid.
```
δ = ||h - μ_y|| / max_{y'≠y} ||μ_y - μ_{y'}||
```
`μ_y` = exponential moving average centroid per class, updated each step.

**1a-unsupervised**: nearest centroid across all classes, no label needed.
```
δ = min_c ||h - μ_c|| / max_{c'≠c''} ||μ_{c'} - μ_{c''}||
```
This is the fairer comparison to the full memory module, which is also
label-free. The supervised variant is the upper bound on what a centroid
heuristic can do; the unsupervised variant tests what matters in practice.

**Ablation ladder**:
1. Exp 1: raw loss proxy (lower bound on δ quality)
2. Exp 1a-unsup: centroid heuristic, no labels (middle ground, fair control)
3. Exp 1a-sup: centroid heuristic, with labels (middle ground, upper bound)
4. Exp 2: full memory module (upper bound)

If Exp 1a >> Exp 1: δ signal quality matters, full memory module
is justified. If Exp 1a ≈ Exp 1: simpler proxy is sufficient, memory
module's value is primarily in consolidation.

---

### Experiment 2 — Full LTN with Memory Module

**Goal**: full system evaluation and consolidation strategy comparison.

**Benchmarks**: Split-CIFAR-10, Split-miniImageNet, 50-task permutation.

**Baselines** (updated for 2026):
- EWC (Kirkpatrick et al. 2017)
- SET (Mocanu et al. 2018)
- RigL (Evci et al. 2020)
- PackNet (Mallya & Lazebnik 2018)
- SupSup (Wortsman et al. 2020)
- **NISPA** (Gurbuz & Dovrolis 2022) — priority; closest architectural
  cousin, neuroscience-inspired sparse recruitment
- Active Dendrites (Iyer et al. 2022)
- SHARP (2023)
- HiCL (Kushalk et al. 2025)
- CH-HNN (Wang et al. 2025)

**Key comparison**: Strategy A vs B as function of consolidation period T.

**Ablations**:
- (a) Remove pattern separation — assess interference without it
- (b) Replace memory δ with centroid heuristic — isolate memory contribution
- (c) Disable sealing — allow re-recruitment after first commitment
- (d) Disable consolidation entirely

---

### Experiment 1b — Ternary State Extension (Appendix)

**Goal**: determine whether ternary state improves over binary on high
intra-class variance tasks.

**Setup**:
- `s_ij` continuous in [-1, +1]
- Update: `s_ij ← clip(s_ij + η_s · a_i · a_j · δ, -1, +1)`
- `s_ij` explicitly detached from main gradient
- Seal when `|s_ij| >= 1 - ε`
- Adjacency: layer-local first (simpler); graph-local (`BoundaryUnitTracker`)
  as Phase 3 upgrade

**Configurations**:

| Config | η_s | η_s⁻ | Behaviour |
|--------|-----|-------|-----------|
| Binary LTN | large (instant) | 0 | Baseline |
| Ternary, excitatory only | moderate | 0 | Soft commit, no inhibition |
| Full ternary | moderate | < η_s⁺ | Soft commit + inhibitory sealing |

**Benchmarks**: Split-CIFAR-100 + iNaturalist (high intra-class variance).

---

## Consolidation Strategies

### Strategy A — Distillation Consolidation
- Hopfield retrievals as soft targets; KL divergence loss
- `η_cons << η_train`; updates only recruited weights
- No new recruitment during consolidation

### Strategy B — Direct-Write Consolidation
- Bypass gradient descent; requires learned decoder φ⁻¹
- Per consolidation candidate:
  ```
  w_ij ← w_ij + α · ∂/∂w_ij cos(f_θ(x^m), φ⁻¹(z^m))
  ```
- Restricted to weights active during original encoding
- Stores original activations at write time

---

## Implementation Strategy

### Phase 1 — Core Primitives

1. **`frontier.py`** — implement first
   - `ActiveFrontierTracker`: maintains sparse index set of eligible weights
   - Updated first after every forward pass
   - Verify: accumulator update touches only frontier weights

2. **`weight_state.py`**
   - `WeightStateManager`: sparse `s_ij` representation
   - `recruit()`, `is_recruited()`, `get_active_weights()`, `get_frontier()`
   - Masked forward pass

3. **`accumulator.py`**
   - `CoincidenceAccumulator`: per-weight `c_ij`, frontier-only
   - All inputs `.detach()`-ed from main graph
   - Threshold → recruitment trigger

4. **Masked optimizer wrapper**
   - Zero gradients for silent weights before `.step()`

5. **Experiment harness**
   - Thin Avalanche wrapper (pinned version, swappable interface)
   - Metrics: per-task accuracy, backward/forward transfer, FLOPs,
     per-layer recruited fraction
   - Checkpoint includes recruitment state

### Phase 2 — Memory Module

6. **`pattern_sep.py`**
   - `PatternSeparationLayer`: entmax training / hard TopK inference
   - `LearnedDecoder`: companion MLP, reconstruction loss, train from start
   - Decoder checkpointed every T steps (aligned with consolidation period)
   - Each checkpoint assigned a monotonic version ID

7. **`hopfield.py`**
   - `SparseHopfieldMemory`: use `hflayers` or implement from Ramsauer et al.
   - Write gate on `δ_write`
   - **Eviction policy**: `RedundancyEvictionPolicy` — evict the pattern
     with highest Jaccard similarity to its nearest neighbour in Z.
     Do NOT use LRU: recency-based eviction would purge rare, long-unseen
     patterns that are the most important to retain.
   - Eviction is separate from consolidation: patterns can be evicted
     without being consolidated (they were redundant); patterns can be
     consolidated without being evicted (they were frequent but not redundant)
   - Each stored pattern tagged with decoder version ID at write time
   - API requires: `write(z, decoder_version)`, `retrieve(z_q)`, `evict_one()`,
     `get_consolidation_candidates(τ_freq)`, `pairwise_jaccard()`

8. **`comparator.py`**
   - `NoveltyComparator`: Jaccard default, entmax+cosine as alternative
   - Detached from main graph

9. **`centroid.py`**
   - `CentroidTracker`: EMA centroid per class, normalised distance output

10. **`consolidation.py`**
    - `ConsolidationScheduler`: synchronous every T steps
    - Strategy A and B as pluggable strategies
    - Strategy B: uses `LearnedDecoder`; retains activations per pattern
    - Strategy B loads the decoder checkpoint matching each pattern's
      stored `decoder_version` — not the current decoder

### Phase 3 — Ternary Extension

11. **`continuous_state.py`**: float `s_ij`, detached, asymmetric rates
12. **`adjacency.py`**: `LayerLocalAdjacency` first; `BoundaryUnitTracker` later

---

## File Structure

```
ltn/
├── README.md
├── requirements.txt           # pinned versions
├── paper/
│   ├── LTN_Whitepaper.tex
│   └── refs.bib
├── ltn/
│   ├── __init__.py
│   ├── frontier.py            # ActiveFrontierTracker — implement first
│   ├── weight_state.py        # WeightStateManager
│   ├── accumulator.py         # CoincidenceAccumulator (detached)
│   ├── network.py             # LTNLayer, LTNNetwork
│   ├── memory/
│   │   ├── __init__.py
│   │   ├── pattern_sep.py     # PatternSeparationLayer + LearnedDecoder
│   │   ├── hopfield.py        # SparseHopfieldMemory, RedundancyEvictionPolicy
│   │   ├── comparator.py      # NoveltyComparator (Jaccard default)
│   │   ├── centroid.py        # CentroidTracker (Exp 1a)
│   │   └── consolidation.py   # ConsolidationScheduler
│   └── ternary/
│       ├── __init__.py
│       ├── continuous_state.py
│       └── adjacency.py
├── experiments/
│   ├── exp1_loss_proxy.py
│   ├── exp1a_centroid.py      # NEW
│   ├── exp2_full_ltn.py
│   └── exp1b_ternary.py
├── baselines/
│   ├── ewc.py
│   ├── set_sparse.py
│   ├── rigl.py
│   ├── packnet.py             # NEW
│   ├── supsup.py              # NEW
│   ├── nispa.py               # NEW — priority
│   └── active_dendrites.py
├── data/
│   └── loaders.py             # Thin Avalanche wrapper
├── metrics/
│   └── continual.py           # Transfer metrics, FLOPs, per-layer capacity
└── configs/
    ├── exp1.yaml
    ├── exp1a.yaml
    ├── exp2.yaml
    └── exp1b.yaml
```

---

## Key Hyperparameters

| Parameter | Symbol | Role | Suggested start |
|-----------|--------|------|----------------|
| Activation threshold | τ_act | Frontier eligibility | 0.1 |
| Decay constant | λ | Accumulator decay | 0.9 |
| Recruitment threshold | θ | Main gate | 0.5 |
| Refinement threshold | θ_r | Ternary provisional | 0.25 |
| Target sparsity | ρ | Fraction to recruit | 0.02–0.05 |
| Novelty write threshold | δ_write | Hopfield write gate | 0.3 |
| Consolidation period | T | Steps between passes | 1000 |
| Consolidation lr | η_cons | Strategy A lr | 1e-5 |
| Direct-write rate | α | Strategy B rate | 0.01 |
| Structural lr (excit.) | η_s⁺ | Ternary positive | 0.01 |
| Structural lr (inhib.) | η_s⁻ | Ternary negative | 0.001 |
| Pattern sep. dim | D | Hopfield code dim | 4096 |
| TopK fraction | k/D | Sparsity of codes | 0.03 |
| Seal epsilon | ε | Ternary stability | 0.01 |

---

## Core Invariants — Write as Unit Tests First

```python
# 1. Frontier constraint
# Silent weight outside frontier must not accumulate
assert c_ij_outside_frontier == c_ij_outside_frontier_before_step

# 2. Gradient isolation
loss.backward()
assert s_ij.grad is None  # structural state never receives task gradient

# 3. Sealing permanence
# Once recruited, always recruited
assert all(s[previously_recruited] == 1)

# 4. Silent weight zero contribution
assert output_with_silent == output_without_silent

# 5. Recruitment monotonicity (binary model)
assert len(recruited_set_t1) >= len(recruited_set_t0)
```

These five tests against a toy two-layer network must all pass before
any experiment is run.

---

## Per-Layer Capacity Analysis

The global capacity bound assumes independent task supports and is loose.
A per-layer refinement:

For layer `l`, let `ρ_l` = fraction of layer-`l` recruited weights
active for more than one task (empirical sharing coefficient). Marginal
capacity cost per new task at layer `l` ≈ `ρ · (1 - ρ_l)`.

**Testable prediction**: early layers (general features, high sharing,
high `ρ_l`) show lower marginal recruitment per new task than late layers
(task-specific, low `ρ_l`). Log recruited fraction per layer throughout
all experiments. Report per-layer capacity curves in results.

