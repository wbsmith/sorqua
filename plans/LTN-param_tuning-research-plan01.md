# LTN Hyperparameter Optimization & Research Directions
# Generated: 2026-04-25

---

## Preamble: What the Current Results Tell Us

Before tuning anything, the Phase 1/2 results establish a clear picture:

- **The recruitment gate works**: sparse, monotonically growing topologies,
  correct per-layer hierarchy (Layer 1 recruits least, Layer 2 most).
  This is a validated positive result.

- **Structural sealing alone is insufficient**: parametric forgetting
  continues through recruited weights. Sealing protects topology; it does
  not protect values. This was predicted and is confirmed.

- **Memory module is over-writing and under-consolidating**: δ_write=0.3
  causes near-total write saturation; consolidation period=1000 fires too
  infrequently. Tuning failure, not architecture failure.

- **LTN+EWC is the most promising immediate direction**: applying Fisher
  penalty only to recruited weights combines structural commitment with
  value protection at a fraction of EWC's compute cost.

The hyperparameter sweeps below are sequenced to test the most
important levers first, with the cheapest experiments first.

---

## Priority 0: LTN+EWC Hybrid (run before any tuning)

**Why first**: this is a one-line code change that will tell you whether
topological commitment adds value on top of the best current value-protection
method. If LTN+EWC ≥ EWC at lower FLOPs, the architecture's core claim
is validated regardless of memory module tuning.

**Implementation**: apply Fisher penalty only to recruited weights:
```python
ewc_loss = sum(
    fisher[n] * (p - p_old[n]).pow(2)
    for n, p in model.named_parameters()
    if recruitment_state[n] == 1
)
```

**Status**: base case (λ=400, centroid-sup, ρ=0.02) done — 91.5% accuracy,
2.8% gap to EWC. Technically outside 2% success criterion. Full sweep still needed.
Higher λ is the most likely fix: at 29% density, Fisher has less surface area,
so a stronger penalty coefficient may compensate.

**Sweep** (config changes only, ~30 min compute):

| Parameter | Values | Notes |
|-----------|--------|-------|
| EWC λ | 100, 400, 1000, 4000 | Higher λ most likely to close gap |
| δ signal | loss-proxy, centroid-sup | Centroid-sup expected to win |
| Sparsity ρ | 0.02, 0.05, 0.10 | Does sparser topology need stronger Fisher? |

**24 configurations × ~82s ≈ 30 minutes.**

**Success criterion**: LTN+EWC accuracy within 2% of EWC at ≤0.35 FLOPs ratio.

**Do this before P1.** The P0 result is the baseline everything else compares against.
If higher λ closes the gap, the core claim strengthens. If it doesn't, understand why
before adding memory module complexity on top.

**If this fails** (LTN+EWC ≈ EWC or worse): topological commitment is not
adding value on top of value protection. Reassess architecture fundamentals.

**If this succeeds**: proceed with memory module tuning below.

---

## Priority 1: Memory Module Tuning

Tune one parameter at a time, in this order. Hold all others at their
Phase 2 values until that parameter is fixed.

### Pre-P1: Required Instrumentation

**Before running any P1 sweep**, add logging for:
- Write rate per step: `patterns_written / total_steps`
- Memory occupancy at each task boundary: `len(Z) / capacity`
- Eviction count per task
- δ distribution per step: mean, std, fraction above δ_write

Without these diagnostics, P1a results are uninterpretable. An afternoon of
instrumentation now prevents re-running sweeps blind. Add to `hopfield.py`
and `comparator.py` before starting P1.

---

### 1a. Write Threshold δ_write

**Problem**: at δ_write=0.3, nearly every batch triggers a write.
Memory saturates within Task 0, eviction runs constantly, the stored
pattern set never stabilizes.

**Fix**: raise δ_write substantially.

| δ_write | Expected behaviour |
|---------|-------------------|
| 0.3 | Current — saturation, constant eviction |
| 0.5 | Moderate write rate — aim here first |
| 0.6 | Selective writes — only genuinely novel patterns |
| 0.7 | Sparse writes — risk: too few patterns stored |
| 0.8 | Very sparse — likely under-populated memory |

**Success metric**: memory occupancy stays below 60% capacity at end of
Task 0. If still saturating at 0.5, jump to 0.65.

**Diagnostic to log**: write rate per step (patterns written / steps),
memory occupancy at each task boundary, eviction rate.

### 1b. Memory Capacity

**Problem**: 500 patterns is too small given current write rate. Even
after fixing δ_write, may need larger buffer for 5+ tasks.

| Capacity | Notes |
|----------|-------|
| 500 | Current — saturates immediately |
| 1000 | 2x baseline |
| 2000 | Recommended starting point after δ_write fix |
| 5000 | Upper bound for MLP experiments |

**Only sweep this after fixing δ_write**. Increasing capacity without
fixing write rate just delays saturation by a fixed number of steps.

**Success metric**: no eviction events before consolidation has run at
least once per task. Pairwise Jaccard distribution of stored patterns
should be roughly uniform — not clustered near 0 (all unique, memory
barely used) or near 1 (all redundant, eviction failing).

### 1c. Consolidation Period T

**Problem**: T=1000 with ~937 steps/epoch means consolidation fires
approximately once per epoch. Too few patterns pass frequency threshold.

| T | Consolidations per epoch | Notes |
|---|--------------------------|-------|
| 1000 | ~1 | Current — too infrequent |
| 500 | ~2 | Conservative improvement |
| 300 | ~3 | Recommended starting point |
| 100 | ~9 | Aggressive — monitor overhead |
| 50 | ~18 | May dominate training time |

**Sweep order**: fix δ_write and capacity first, then sweep T.
At smaller T, monitor wall-clock time — consolidation overhead scales
with T_inverse and could dominate training.

**Success metric**: BWT improves monotonically as T decreases, up to
a knee where overhead starts to hurt accuracy on current task.

### 1e.5 Layer-Specific θ (moved up from Priority 2)

**Why here**: Phase 1 data already shows badly calibrated per-layer
recruitment (Layer 2 at 42% vs target 10-20%). This affects every
downstream experiment's FLOPs ratio, recruitment dynamics, and
consolidation load. Fix it before declaring the memory module tuned.
Cost: config change only.

| Layer | Current % | Target % | Suggested θ |
|-------|-----------|----------|------------|
| Layer 0 (784→400) | 36.0% | 5-10% | 0.7 |
| Layer 1 (400→400) | 18.6% | 2-5% | 0.8 |
| Layer 2 (400→10) | 42.4% | 10-20% | 0.5 |

**Sweep**: θ_layer0 ∈ {0.6, 0.7, 0.8}, θ_layer2 ∈ {0.4, 0.5, 0.6},
θ_layer1 fixed at 0.8. Hold all memory module parameters at their
best values from P1a-P1e.

**Success metric**: per-layer recruitment fractions within target
ranges above at convergence.

### 1d. Jaccard δ EMA Smoothing

**Problem**: rapidly-changing representations during training cause
high Jaccard distance even for familiar inputs — over-estimating novelty.

**Fix**: apply exponential moving average to δ before using it as
the recruitment/write gate signal:
```python
δ_smooth = α_ema * δ_smooth_prev + (1 - α_ema) * δ_raw
```

| α_ema | Smoothing window (approx steps) | Notes |
|-------|--------------------------------|-------|
| 0.0 | 1 (no smoothing) | Current |
| 0.9 | ~10 | Light smoothing |
| 0.95 | ~20 | Moderate |
| 0.98 | ~50 | Recommended starting point |
| 0.99 | ~100 | Heavy — may lag true novelty |

**Important**: smooth δ for the write gate and recruitment accumulator.
Do NOT smooth δ for the novelty comparator output reported as a metric —
keep that raw for interpretability.

**Success metric**: δ distribution during training should show clear
bimodal separation between novel inputs (high δ) and familiar inputs
(low δ). If the distribution is unimodal after smoothing, α_ema is
too high and the signal is over-damped.

### 1e. Recruitment Threshold θ

**Problem**: centroid δ is causing ~35-40% recruitment — too dense for
the efficiency argument to hold. Target is 2-5%.

**Context**: recruitment fraction is a function of both θ and the δ
signal magnitude. After fixing the memory module (which changes the δ
distribution), θ will need re-tuning.

| θ | Expected recruitment fraction | Notes |
|---|------------------------------|-------|
| 0.3 | High (current range) | Too low given centroid δ levels |
| 0.5 | Moderate | Current default |
| 0.7 | Low | Aim for ~5-10% initially |
| 0.9 | Very low | May under-recruit, hurting accuracy |

**Only sweep θ after the δ signal is stable** (after 1a-1d). The right
θ depends entirely on the distribution of δ values.

---

## Priority 2: Structural Hyperparameters

These affect the fundamental capacity and topology of the LTN. Sweep
only after Priority 0 and 1 are resolved.

### 2a. λ and τ_act (only if still needed after P1)

Layer-specific θ has been moved to P1e.5 (see below) — it belongs
before the memory module is declared tuned, not after. Only reach
Priority 2 if Priority 1 tuning is complete and performance is still
not competitive.

### 2b. Accumulator Decay λ

Controls how quickly the coincidence accumulator forgets old evidence.

| λ | Effective memory (steps) | Behaviour |
|---|--------------------------|-----------|
| 0.5 | ~2 | Very short — recruitment only on strong coincidence |
| 0.8 | ~5 | Short |
| 0.9 | ~10 | Current default |
| 0.95 | ~20 | Moderate — accumulates over longer bursts |
| 0.99 | ~100 | Long — may cause spurious recruitment |

**Interaction with θ**: higher λ means more accumulated evidence per
recruitment event. If raising θ (Priority 1e) causes under-recruitment,
try raising λ simultaneously to compensate.

### 2c. Activation Frontier Threshold τ_act

Controls which weights are eligible for accumulation.

| τ_act | Frontier size | Effect |
|-------|--------------|--------|
| 0.05 | Large | More weights eligible — slower, more recruitment |
| 0.10 | Moderate | Current default |
| 0.20 | Small | Fewer eligible — faster, sparser recruitment |
| 0.30 | Very small | May miss genuine co-activations |

**Profile frontier size before sweeping** — log `|F^(t)|` per step to
understand current frontier dynamics before changing τ_act.

---

## Priority 3: Ternary State Model

Only attempt after the binary model is performing competitively.
The ternary model adds three new hyperparameters:

| Parameter | Symbol | Sweep values | Notes |
|-----------|--------|-------------|-------|
| Structural lr (excit.) | η_s⁺ | 0.001, 0.01, 0.05 | Controls commitment speed |
| Structural lr (inhib.) | η_s⁻ | 0.0001, 0.001, 0.005 | Must be < η_s⁺ |
| Seal epsilon | ε | 0.005, 0.01, 0.02 | Numerical stability |

**Run binary vs ternary (excitatory only) vs full ternary** as a
3-way comparison on Split-CIFAR-100 (not Permuted-MNIST — need
high intra-class variance to see ternary benefit).

---

## Sweep Execution Strategy

### Order of operations

```
P0 base case done (λ=400, 91.5% acc, 2.8% gap)
    ↓
P0 sweep: λ ∈ {100,400,1000,4000} × δ × ρ  [config only, ~30 min]
    ↓
Instrumentation: write rate, occupancy, eviction, δ dist  [before P1]
    ↓
P1a: δ_write
    ↓
P1b: capacity
    ↓
P1c: consolidation period T
    ↓
P1d: EMA smoothing
    ↓
P1e: recruitment threshold θ
    ↓
P1e.5: layer-specific θ  ← moved up, config only
    ↓
P1 complete: declare memory module tuned
    ↓
P2: λ and τ_act (only if still needed)
    ↓
P3: ternary model (Split-CIFAR-100 only)
    ↓
P4: cohort stability (Split-CIFAR-100 only)
```

### Grid search vs sequential

**Do NOT run a full grid search initially.** The parameters have strong
interactions (δ_write affects everything downstream) and a grid search
will waste compute on configurations that are broken for upstream reasons.

Sequential one-at-a-time tuning until each parameter is stable, then
a small focused grid search (2-3 parameters at a time) once the
architecture is competitive.

### Minimum result set per configuration

Each configuration should report:
- Accuracy matrix (full, not just avg)
- BWT and FWT
- FLOPs ratio
- Per-layer recruitment fraction at convergence
- Memory occupancy at each task boundary
- Write rate per step (Phase 2 only)
- Eviction count per task (Phase 2 only)
- δ distribution (mean, std, % above δ_write threshold)
- Wall-clock time

---

## Research Directions: Node Neighborhood Management

*Documenting this before it gets catastrophically forgotten.*

### The Insight

Phase 1 results reveal that early-layer weights are shared heavily
across tasks. This is expected and desirable — early layers learn
general features. But it creates a tension:

- Shared weights *should* be reused across tasks (transfer learning)
- Shared weights *should not* have their internal organisation
  disrupted by new tasks (stability of learned features)

Current LTN addresses neither side of this tension in early layers.
Sealing prevents topology change but not value drift. Consolidation
restores values but toward a single task's target, which may conflict
with what other tasks need from that weight.

### The Cohort Stability Hypothesis

When a cluster of weights is recruited together within a short time
window on the same task, they form a **recruitment cohort** — a set
of connections that collectively encode a feature or feature
combination. The internal *relationships* between cohort members
(their relative values) are what encode the feature. The absolute
values can drift; the relative structure should not.

**Proposed mechanism**:

Track recruitment cohorts as sets of weights in the **same layer**
activated within a window W of each other. For each cohort C recruited
during task T, record the *log-ratio signature* at recruitment time
(see Implementation Plan below for the full formulation).

The cohort stability penalty allows the whole cohort to shift in
magnitude (general plasticity, useful for transfer) while resisting
reorganisation of the internal structure (stability of the encoded
feature).

**Why this is different from EWC**:
- EWC penalises deviation from absolute values at task T
- Cohort stability penalises deviation from *relative* values at
  recruitment time
- EWC is weight-local; cohort stability is weight-group-local
- EWC resists all change; cohort stability allows magnitude drift
  while resisting structural reorganisation

**Why this is different from layer-normalisation**:
- LayerNorm normalises activations at inference time
- Cohort stability normalises weight relationships at training time
- LayerNorm is a forward-pass operation; cohort stability is a
  training-time constraint
- LayerNorm applies globally; cohort stability applies per-cohort

### Connection to the Ternary Model

The s_ij = -1 inhibitory committed state is doing a related job in
the local neighbourhood: once a cohort is established, neighbouring
weights that get pulled to s = -1 actively suppress competing
recruitments that would fragment the cohort's spatial territory.

Inhibitory committed states + cohort stability are therefore
complementary:
- Inhibitory states protect the cohort's *topological territory*
  (which connections exist nearby)
- Cohort stability protects the cohort's *functional identity*
  (what those connections collectively represent)

### Biological Grounding

Cortical columns — local clusters of neurons with shared tuning
properties — are remarkably stable once established in adult cortex.
New learning recruits new columns or adds long-range connections to
existing ones, but rarely reorganises the internal tuning of a mature
column. The column's *identity* (what it responds to) is preserved
even as its *connectivity* (what it connects to) evolves.

The cohort stability mechanism is a weight-level analog of this
column-level stability. It is not biologically motivated in detail
but the functional logic is the same: protect the internal organisation
of established feature detectors from fragmentation by subsequent
learning.

### Implementation Plan (deferred — post Priority 2)

1. **Cohort tracker**: record sets of weights recruited within window
   W steps of each other on the **same task and same layer** (per-layer
   cohorts only — cross-layer cohorts conflate vertical feature binding
   with horizontal feature stability, different phenomena, harder to
   reason about). Store log-ratio signatures at recruitment time.
   Memory overhead: O(|recruited|) scalars — negligible.

2. **Signatures — use log-ratio to avoid singularity**:
   The ratio formulation `w_ij / μ_C` blows up when the cohort contains
   mixed-sign weights (common after gradient descent, μ_C → 0). Use
   log-ratio instead:
   ```python
   ε = 1e-8
   signature[(i,j)] = log(abs(w_ij) + ε) - log(abs(μ_C) + ε)
   ```
   This is scale-invariant, handles mixed-sign weights, no singularity.

3. **Cohort stability loss term**:
   ```python
   def cohort_loss(model, cohorts, signatures, eps=1e-8):
       loss = 0
       for cohort, sig in zip(cohorts, signatures):
           values = [model.get_weight(i,j) for (i,j) in cohort]
           mu = mean(abs(v) for v in values)
           for (i,j), w in zip(cohort, values):
               current_sig = log(abs(w) + eps) - log(mu + eps)
               loss += (current_sig - sig[(i,j)]) ** 2
       return loss
   ```

4. **Interaction with EWC — explicit policy**:
   EWC and cohort stability can produce opposing gradients. Example:
   if a cohort scales uniformly (all weights double), EWC pushes back
   toward θ* while cohort stability is satisfied (ratios preserved).
   If some weights double and others don't, EWC penalises the movers
   and cohort stability penalises the non-movers — opposing signals.

   **Policy**: cohort stability supplements EWC, with cohort stability
   as the *weaker* signal. Start with λ_cohort scaled so cohort
   stability gradient magnitude ≈ 20% of EWC gradient magnitude. If
   cohort stability needs to be stronger to be effective, raise
   λ_cohort independently — but never let it dominate EWC on absolute
   values. Document final ratio in paper.

5. **Hyperparameters**:
   - W: cohort window (steps, same layer only). Sweep: 10, 50, 100, 500
   - λ_cohort: cohort loss weight. Sweep: 0.001, 0.01, 0.05
     (start weak — ~20% of EWC gradient magnitude)
   - Apply only to Layer 0 and Layer 1 — Layer 2 is task-specific
     and should not be cohort-stabilised

6. **Evaluation**: compare per-layer BWT with and without cohort
   stability. Expect largest improvement in Layer 0 BWT — if not
   seen, the hypothesis is wrong and the mechanism can be dropped.

7. **Benchmark**: Split-CIFAR-100 (not Permuted-MNIST — need genuine
   task diversity to see early-layer stability benefit).

### Open Questions

- Should cohort membership be hard (recruited within W steps) or
  soft (weighted by temporal proximity)?
- Should the stability penalty apply to all recruited cohorts equally,
  or should it be weighted by cohort age (older = more stable)?
- Is there an interaction between cohort stability and consolidation?
  Consolidation restores absolute values; cohort stability preserves
  relative values. They may conflict if the consolidated value target
  violates the relative signature.
- At what granularity should cohorts be defined — individual weight
  pairs, or unit-level (all weights incident to a given neuron)?

---

## Summary of Open Experiments (in priority order)

1. ~~**LTN+EWC hybrid base case**~~ — DONE (91.5% acc, 2.8% gap to EWC, 29% FLOPs)
2. **P0 sweep** — λ × δ × ρ grid (24 configs, ~30 min) — NEXT
3. **Pre-P1 instrumentation** — write rate, occupancy, eviction, δ dist logging
4. **Memory module tuning** — δ_write → capacity → T → EMA → θ → layer-specific θ
5. **LTN+EWC on Split-CIFAR-100** — proper benchmark, deeper network
6. **Ternary model** — after binary is competitive, Split-CIFAR-100
7. **Cohort stability** — after ternary, Split-CIFAR-100

---

## A Note on Benchmark Progression

Permuted-MNIST is a stress test — tasks are maximally overlapping.
It is the right benchmark for shaking out bugs and understanding
failure modes (as it has done). But it is the wrong benchmark for
demonstrating the LTN's specific advantage (topological isolation),
because there is no genuine topological isolation to be had when every
task uses every digit.

**Move to Split-CIFAR-100 as the primary benchmark as soon as the
binary LTN+EWC configuration is competitive on Permuted-MNIST.**

Split-CIFAR-100 gives you:
- Genuinely distinct task topologies
- A deep enough backbone (ResNet-18) for the layer hierarchy to develop
- A standard 2026 benchmark that reviewers will expect
- 20 tasks — enough to see capacity dynamics play out

The Permuted-MNIST results are valuable as a baseline and for ablation
clarity. The Split-CIFAR-100 results are what the paper needs.

