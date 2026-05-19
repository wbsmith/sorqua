# LTN Delta Optimization Experiment Plan
# Novelty Signal Design for Semantically Organized Topology

---

## The Core Question

The two-key gate requires both local co-activation AND global novelty
(δ) to commit a connection. The novelty signal determines not just
WHETHER to commit but WHEN — and therefore which inputs' co-activation
patterns get structurally committed.

The current δ (centroid distance) treats all inputs from the same
class as equally novel or familiar. But within a 100-class classifier,
the semantically interesting distinctions are at class boundaries —
inputs that are similar-but-distinct from prior experiences. A
confusion-aware δ that fires most at class boundaries should produce
topology that is more semantically organized than one that fires
uniformly.

The hypothesis: the δ signal shapes not just the committed fraction
but the SEMANTIC STRUCTURE of the committed topology. Different δ
designs should produce different topology-semantic similarity matrices,
directly measurable by comparing against CIFAR-100's known superclass
structure.

---

## Biological Motivation

A paper published in Nature Neuroscience this week (de Sousa et al.,
2026) directly supports this hypothesis. The ventromedial prefrontal
cortex controls whether hippocampal memories are integrated (stored in
overlapping neural ensembles) or separated (stored in distinct
ensembles), based on contextual similarity between experiences.

This vmPFC-hippocampus control loop is the biological analog of the
LTN two-key gate:
- vmPFC = δ signal (global novelty/context detector)
- Entorhinal cortex = accumulator (routes novelty signal to recruitment)
- Hippocampal ensemble selection = two-key gate (commits topology)
- Neurogliaform inhibitory neurons in CA1 = inhibitory committed nodes

Crucially, the vmPFC integrates memories that share the same spatial
context and separates those that don't. For CIFAR-100, the superclass
structure IS the context — aquatic mammals share a context, vehicles
share a context. A context-aware δ should produce topology that
mirrors this structure.

---

## Baseline

**Already running / completed**: LTN pretraining with standard
centroid-based δ, λ=0.955, cutout + label smoothing, 100 epochs.

This is the baseline backbone. All δ optimization runs use identical
architecture, λ, regularization, and training protocol. The ONLY
change between conditions is the δ computation.

---

## The Four δ Conditions

### Condition 0 — Baseline (already completed)

Centroid-based EMA distance in supervised mode:
$$\delta_0 = 1 - \text{cosine\_similarity}(z, \text{centroid}_{\text{true\_class}})$$

High δ early in training (centroids diffuse), decreasing as centroids
stabilize. Uniform across classes at any given epoch. This is the
current implementation.

**What it encodes**: "how far is this input from what I've seen of
its own class?" Generic familiarity within class.

### Condition 1 — Per-class learning progress

Scale δ by how poorly the current class is being learned:

```python
# Running per-class accuracy (EMA over recent batches)
class_acc_ema = update_class_accuracy_ema(predicted_class, correct)
delta_1 = delta_0 * (1.0 - class_acc_ema[true_class])
```

Well-learned classes → low δ → gate consolidates, stops committing.
Poorly learned classes → high δ → gate fires, commits more topology.

**What it encodes**: "how much does this class still need structural
representation?" Allocates committed topology proportional to learning
difficulty.

**Prediction**: classes that are harder to learn (fine-grained
categories within superclasses) get more committed topology. The
topology-semantic similarity matrix should show stronger
within-superclass structure because hard classes cluster within
superclasses.

### Condition 2 — Inter-class confusion (boundary novelty)

Replace distance-from-own-centroid with confusion at class boundaries:

```python
d_own   = 1 - cosine_similarity(z, centroid[true_class])
d_other = 1 - max(cosine_similarity(z, centroid[c])
                  for c in all_classes if c != true_class)

# High when confused: own centroid far AND other centroid close
delta_2 = d_own / (d_own + d_other + eps)
```

**What it encodes**: "how ambiguous is this input between its true
class and its nearest competitor?" Fires most at decision boundaries
between similar classes.

**Prediction**: gate fires most aggressively on inputs that lie near
class boundaries — predominantly within-superclass boundaries (fish
vs fish, vehicles vs vehicles). Committed topology encodes the
fine-grained distinctions between similar classes. The topology-semantic
similarity matrix should show the strongest block-diagonal structure
matching CIFAR-100 superclasses.

### Condition 3 — Superclass-aware context integration

Directly implements the vmPFC finding: integrate memories that share
context (superclass), separate those that don't.

```python
# Superclass mapping: 100 classes → 20 superclasses (5 classes each)
superclass_of = {c: c // 5 for c in range(100)}  # standard CIFAR-100 ordering

# High δ when current input is from SAME superclass as recently seen inputs
# (novel instance of familiar context → integrate)
# Low δ when from DIFFERENT superclass
# (different context → separate, don't integrate)

recent_superclass = get_recent_superclass_ema()  # EMA of recent superclass
same_context = (superclass_of[true_class] == recent_superclass)

delta_3 = delta_0 * (integration_weight if same_context
                     else separation_weight)
# integration_weight > 1.0: boost δ for within-superclass inputs
# separation_weight < 1.0: suppress δ for cross-superclass inputs
```

**What it encodes**: "should this experience be integrated with prior
topology (same superclass context) or kept separate (different
superclass)?" Direct implementation of the vmPFC contextual
integration/separation control.

**Prediction**: within-superclass inputs get boosted δ → more
co-activation accumulates for within-superclass distinctions →
committed topology heavily encodes within-superclass structure.
Cross-superclass inputs get suppressed δ → separate topologies per
superclass. The topology-semantic similarity matrix should show
the clearest block-diagonal structure of all four conditions.

**Hyperparameters to tune**:
- `integration_weight` ∈ {1.5, 2.0} — how much to boost within-superclass δ
- `separation_weight` ∈ {0.3, 0.5} — how much to suppress cross-superclass δ

---

## Evaluation: Topology-Semantic Similarity Analysis

After each pretraining run, compute the topology-based semantic
similarity matrix and compare against CIFAR-100's known superclass
structure.

### Measurement

For each class $c$, measure the channel activation vector over
committed channels only:

```python
def get_class_topology_activation(model, class_loader):
    model.eval()
    # Collect committed channel activations per layer
    activations = {}
    for layer_idx, layer in enumerate(model.ltn_layers):
        sealed = layer.node_state.sealed
        acts = []
        with torch.no_grad():
            for x, y in class_loader:
                h = model.get_layer_output(x, layer_idx)
                # Mean over spatial positions, only committed channels
                acts.append(h.mean(dim=[0,2,3])[sealed])
        activations[layer_idx] = torch.stack(acts).mean(dim=0)
    return activations
```

Then compute cosine similarity between all class pairs:
$$S^{\text{topo}}_{ij} = \cos(\mathbf{a}_i, \mathbf{a}_j)$$

### Comparison matrices

1. **$S^{\text{human}}$**: block-diagonal by superclass (1 within
   superclass, 0 between) — ground truth semantic similarity
2. **$S^{\text{standard}}$**: from a standard ResNet-18 trained on
   same data without LTN — baseline visual similarity
3. **$S^{\text{topo}}_0$** through **$S^{\text{topo}}_3$**: one per
   δ condition

### Key metric

Pearson correlation between topology similarity and human semantic
similarity across all 4950 class pairs:

```python
from scipy.stats import pearsonr
pairs = [(i,j) for i in range(100) for j in range(i+1, 100)]
r, _ = pearsonr(
    [S_topo[i,j] for i,j in pairs],
    [S_human[i,j] for i,j in pairs]
)
```

**The headline result**: which δ condition produces topology whose
similarity matrix most closely matches human semantic similarity?

### Inhibitory pattern analysis

For each class, which committed channels are excitatory vs inhibitory?
Two classes with OPPOSITE inhibitory patterns for the same channel
are being semantically distinguished through sign structure — lateral
inhibition doing semantic discrimination.

```python
for layer_idx in range(n_layers):
    n_states = model.ltn_layers[layer_idx].node_state.n.detach()
    sealed = model.ltn_layers[layer_idx].node_state.sealed
    
    for class_i, class_j in semantically_similar_pairs:
        act_i = class_activations[class_i][layer_idx]
        act_j = class_activations[class_j][layer_idx]
        
        # Effective signed contribution
        eff_i = act_i * n_states[sealed]
        eff_j = act_j * n_states[sealed]
        
        # Channels with opposite signs between classes
        opposition = (eff_i * eff_j < 0).float().mean()
        print(f"Classes {class_i}-{class_j}: {opposition:.1%} "
              f"channels in semantic opposition")
```

---

## Expected Results

| Condition | Topology-semantic r | Accuracy | Mechanism |
|---|---|---|---|
| Baseline δ | ~0.15-0.25 | ~68% | Generic familiarity |
| Condition 1 | ~0.20-0.30 | ~69% | Difficulty-weighted |
| Condition 2 | ~0.30-0.40 | ~69-70% | Boundary-aware |
| Condition 3 | ~0.35-0.45 | ~68-70% | Context-integration |

These are predictions, not guarantees. The correlation values are
speculative — the important result is the ordering across conditions
and whether any δ design produces meaningfully higher semantic
alignment than the baseline.

---

## Running Order

```
Step 1: Finish current baseline run (tonight, ~epoch 100)
        → Save backbone checkpoint
        → Run topology-semantic similarity analysis on baseline

Step 2: Run Condition 2 (inter-class confusion)
        → Most theoretically motivated, most likely to show
          clear semantic structure
        → 100 epochs, ~8 hours

Step 3: Run Condition 3 (superclass-aware)
        → Direct implementation of vmPFC finding
        → 100 epochs, ~8 hours

Step 4: Run Condition 1 (per-class learning progress)
        → Cheapest to implement, useful as intermediate comparison
        → 100 epochs, ~8 hours

Step 5: Run standard ResNet-18 baseline (no LTN)
        → Same data, same regularization, no gate
        → Necessary to show LTN topology is more semantically
          organized than standard training, not just different
        → 100 epochs, ~4 hours (no LTN overhead)

Step 6: Compare all four topology-semantic similarity matrices
        → The headline figure
```

---

## Connection to the Paper

The current paper claims LTN "discovers" sparse topology. The
topology-semantic similarity analysis tests whether "discovery"
is the right word — whether the committed topology reflects
genuine semantic structure or just statistical regularities.

If Condition 2 or 3 produces topology whose similarity matrix
closely matches CIFAR-100 superclass structure, the claim is
justified: the gate is discovering semantically meaningful
structure, shaped by a biologically-motivated novelty signal.

The Nature Neuroscience paper (de Sousa et al., 2026) provides
direct biological support for Condition 3 — the vmPFC does exactly
what Condition 3 implements: control memory integration based on
contextual similarity between experiences. That's a strong
motivation for citing both papers together and framing LTN's
δ mechanism as a computational implementation of vmPFC function.

---

## Citation

de Sousa, A.F., Zeidler, Z.E., Almeida-Filho, D.G., et al.
"The prefrontal cortex controls memory organization in the
hippocampus." Nature Neuroscience (2026).
https://doi.org/10.1038/s41593-026-02231-1
