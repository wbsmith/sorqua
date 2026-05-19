# LTN Pretraining Protocol
# Training a ResNet-18 Backbone with Signed Ternary LTN from Scratch

---

## Purpose

Train a ResNet-18 on full CIFAR-100 (single task, all 100 classes) using
the correct signed LTN architecture. The resulting backbone will be frozen
and used for sequential fine-tuning, to test whether LTN training produces
qualitatively better and more structured representations than standard
training.

This is NOT a continual learning experiment. It is a pretraining experiment.
The LTN gate is active during training to discover the minimal sufficient
topology for CIFAR-100 classification. The resulting committed topology
is then frozen as a backbone for downstream sequential fine-tuning.

---

## Critical Implementation Requirements

Read every item below before writing any code. These are not suggestions.

### 1. Co-activation sign — ReLU networks vs transformer networks

**For ResNet-18 (this experiment)**: the signed and unsigned accumulators
are mathematically equivalent. Post-ReLU activations are always
non-negative, so $a_i^{\text{pre}} \cdot a_j^{\text{post}} \geq 0$
always. The signed accumulator never sees negative co-activation in a
ReLU network. Use unsigned co-activation for the edge accumulator:

```python
# CORRECT for ReLU networks
c_ij += (1 - lambda_acc) * abs(pre_activation_i) * abs(post_activation_j) * delta
```

**For transformer networks (LayerNorm, no ReLU between layers)**: use
signed co-activation. LayerNorm produces signed activations and the
cross-covariance contains genuine negative values that encode inhibitory
co-activation structure:

```python
# CORRECT for transformer networks
c_ij += (1 - lambda_acc) * pre_activation_i * post_activation_j * delta
```

**The inhibitory structure in this ResNet pretraining experiment comes
entirely from node states, not edge states.** The node-state gradient
sign mechanism correctly identifies inhibitory channels via:

```python
sign_evidence = sign(dL/da_i * a_i)
```

This signal is meaningful even post-ReLU because the gradient
$\partial \mathcal{L}/\partial a_i$ can be negative even when $a_i > 0$.
A channel that is active but consistently pushing the loss in the wrong
direction commits as inhibitory. This is the mechanism that produced
35-41% stable inhibitory fraction in the MLP experiments and is the
novel contribution of node-state LTN pretraining.

### 2. Weight decay — DO NOT use AdamW

Silent weights must not be decayed toward zero. Their initialized values
are meaningful starting points for when they eventually commit.

```python
# CORRECT
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Apply weight decay ONLY to committed weights, manually, after each step:
with torch.no_grad():
    for name, param in model.named_parameters():
        mask = get_committed_mask(name)  # True where s_ij is sealed
        if mask.any():
            param.data[mask] *= (1 - lr * weight_decay)

# WRONG — do not do this
optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.01)
```

Add this assertion at the top of the training script:
```python
assert not isinstance(optimizer, torch.optim.AdamW), \
    "DO NOT use AdamW. Use Adam + manual weight decay on committed weights only."
```

### 3. Ternary node states — DO NOT reduce to edge-only

This experiment must use BOTH edge states AND node states. The node-state
mechanism is part of the ternary architecture and must be active.

Node states $n_i \in [-1, +1]$:
- Silent ($n_i = 0$): node does not participate
- Provisional ($0 < |n_i| < 1-\varepsilon_n$): contributing, accumulating sign
- Committed excitatory ($n_i = +1$): full participation
- Committed inhibitory ($n_i = -1$): sign-flipped participation

Node state sign determined by gradient sign accumulator:
```python
# CORRECT — gradient sign determines excitatory vs inhibitory
sign_evidence = sign(dL/da_i * a_i)  # accumulated over provisional window
n_i evolves toward +1 if sign_evidence > 0 (excitatory)
n_i evolves toward -1 if sign_evidence < 0 (inhibitory)

# WRONG — do not initialize all nodes as excitatory
n_i = 1e-6  # always positive — this discards inhibitory node information
```

Node activation: a node enters provisional state when its first edge commits
(on_edge_committed callback), NOT from random seeding.

Effective activation: a_tilde_i = n_i * a_i

Provisional mask: (n != 0) & (~sealed) — MUST include negative-phase nodes
Do NOT use (n > 0) & (~sealed) — this stops collecting gradient sign data
when a node is heading toward inhibitory commitment.

### 4. Gradient isolation — structural state never receives task gradients

```python
# CORRECT — detach before using state in forward pass
effective_weight = state.detach() * weight

# WRONG — gradient flows through state
effective_weight = state * weight
```

The sealed buffer is monotonically True — once committed, always committed.
Never use a dynamic threshold check to determine if something is committed.
Always use the sealed buffer.

### 5. MaskedOptimizer — zero gradients on silent weights

After loss.backward() and before optimizer.step():
```python
for name, param in model.named_parameters():
    if param.grad is not None:
        silent_mask = get_silent_mask(name)  # True where s_ij == 0
        param.grad[silent_mask] = 0.0
```

This is defense-in-depth. The forward pass masking already prevents
silent weights from contributing, but explicit gradient zeroing ensures
the optimizer state doesn't accumulate for silent weights.

---

## Architecture

### Base: ResNet-18 adapted for CIFAR-100

Standard CIFAR-adapted ResNet-18:
- Initial conv: 3×3, stride 1, no maxpool (standard for 32×32 images)
- 4 residual stages with [64, 128, 256, 512] channels
- Global average pooling → 100-class output head
- No batch normalization statistics sharing between committed and
  silent weight regimes (see note below)

### LTN components active during pretraining

**Edge states** on all conv weight matrices:
- TernaryWeightState per conv layer
- Signed co-activation accumulator (no abs())
- Warmup calibration: 5 epochs no-commit, set ε from p90 of s-distribution
- λ_acc = 0.9 (steady state, not runaway)
- Target committed fraction ρ: let it emerge naturally, do not cap

**Node states** on all conv feature map channels:
- NodeStateManager per conv layer
- Activation via on_edge_committed callback (data-driven, not random seed)
- Gradient sign accumulation for excitatory/inhibitory classification
- η_n = 0.005 (slow evolution, reliable sign before sealing)
- ε_n = 0.7 (seal at |n| ≥ 0.3 — conservative, needs substantial evidence)
- Provisional mask: (n != 0) & (~sealed) — includes negative-phase nodes

**Novelty signal δ**: centroid-based EMA tracker
- Supervised mode (class labels available during pretraining)
- δ = normalized distance from nearest class centroid
- This provides a meaningful novelty signal even in single-task training:
  high δ for inputs far from the current class centroid mean,
  low δ for inputs near well-learned centroids

**Note on BatchNorm**: BatchNorm running statistics will blend
sparse-phase and dense-phase activations. This is a known issue.
Reset BN running statistics after the warmup calibration period
(after epoch 5 when commits start). Log a warning if BN statistics
appear unstable during training.

---

## Training Protocol

### Phase 1 — Warmup (epochs 1-5, no commitment)

- Train normally with Adam, lr=1e-3, cosine schedule
- Accumulator updates active but no commitments fired (threshold disabled)
- At end of epoch 5: compute p90 of s-distribution per layer, set ε
- Reset BatchNorm running statistics
- Log: per-layer s-distribution histogram, p90 values used for ε

### Phase 2 — Active recruitment (epochs 6-100)

- Commitment gate active
- Adam with manual weight decay on committed weights (weight_decay=0.01)
- MaskedOptimizer zeroing gradients on silent weights
- Standard CIFAR-100 augmentation: RandomCrop(32, padding=4),
  RandomHorizontalFlip, Normalize
- Cosine LR schedule from 1e-3 to 1e-5 over 100 epochs
- Log per epoch:
  - Train/val accuracy
  - Committed fraction (from sealed buffer, not dynamic threshold)
  - Excitatory/inhibitory split per layer (edge and node level)
  - Return-to-silence rate (provisional weights that decayed back)
  - δ distribution (mean and std across batch)

### Phase 3 — Extended training (epochs 101-200, optional)

Run if accuracy has not plateaued by epoch 100. The topology should
stabilize before accuracy does — watch for committed fraction growth
rate dropping below 0.1% per epoch as the convergence signal.

---

## Diagnostic Checklist — Run Before Launching Full Training

Ask Claude Code to run this diagnostic on a 2-epoch smoke test before
the full training run. Verify every item passes before proceeding.

### Diagnostic 1 — Node states producing inhibitory channels

For ReLU networks, edge-level inhibitory commitment cannot occur via
co-activation sign (all activations are non-negative). Inhibitory
structure comes from node states via gradient sign. Verify:

```python
# After 5 epochs of training, check node state sign distribution
for layer_idx, layer in enumerate(model.ltn_layers):
    n = layer.node_state.n.detach()
    provisional = (n != 0) & (~layer.node_state.sealed)
    if provisional.any():
        neg_fraction = (n[provisional] < 0).float().mean()
        print(f"Layer {layer_idx}: {neg_fraction:.1%} of provisional "
              f"nodes heading inhibitory")

# PASS: some layers show >5% provisional nodes heading inhibitory
# FAIL: all provisional nodes are positive (gradient sign mechanism broken)

# Also check sealed nodes
for layer_idx, layer in enumerate(model.ltn_layers):
    sealed = layer.node_state.sealed
    if sealed.any():
        n_sealed = layer.node_state.n[sealed]
        inhib = (n_sealed < -0.9).float().mean()
        print(f"Layer {layer_idx}: {inhib:.1%} committed inhibitory nodes")

# PASS: early layers show 20-40% inhibitory committed nodes (from MLP experiments)
# FAIL: 0% inhibitory (gradient sign mechanism not working)
```

### Diagnostic 2 — Silent weights not being decayed

```python
# Record a silent weight value before and after one optimizer step
w_before = get_silent_weight(layer=2, i=5, j=7).item()
run_one_optimizer_step()
w_after = get_silent_weight(layer=2, i=5, j=7).item()

print(f"Silent weight before: {w_before:.6f}, after: {w_after:.6f}")
# PASS: values identical (no gradient, no decay)
# FAIL: value changed (AdamW decay or gradient leaking through)
assert abs(w_before - w_after) < 1e-8, "FAIL: Silent weights are changing"
```

### Diagnostic 3 — Node states activating data-driven, not from seed

```python
# At initialization, all nodes should be silent
node_states = get_all_node_states()
assert (node_states == 0).all(), "FAIL: Nodes initialized non-zero (random seeding)"

# After first edge commits, corresponding node should activate
run_until_first_commitment()
node_states = get_all_node_states()
assert (node_states != 0).any(), "FAIL: No nodes activated after edge commitment"
print(f"Nodes activated after first commitment: {(node_states != 0).sum()}")
```

### Diagnostic 4 — Provisional mask includes negative-phase nodes

```python
# Manually set a node to negative provisional state
model.node_states[0].n[5] = -0.3  # negative but not sealed

# Check it appears in provisional mask
provisional = get_provisional_mask(layer=0)
assert provisional[5], "FAIL: Negative provisional node excluded from mask"
print("PASS: Negative provisional nodes included in mask")
```

### Diagnostic 5 — Gradient isolation confirmed

```python
# Check that sealed buffer does not receive gradients
loss = compute_loss()
loss.backward()

for name, param in model.named_parameters():
    sealed = get_sealed_mask(name)
    if sealed.any():
        # The state tensor itself should have no gradient
        state = get_state_tensor(name)
        assert state.grad is None, f"FAIL: State gradient present in {name}"

print("PASS: Structural state receives no gradients")
```

### Diagnostic 6 — Committed fraction from sealed buffer only

```python
# Two ways to compute committed fraction — only one is correct
sealed_fraction = get_sealed_mask().float().mean().item()
threshold_fraction = (get_s_values().abs() > 0.9).float().mean().item()

print(f"Sealed buffer fraction: {sealed_fraction:.4f}")
print(f"Dynamic threshold fraction: {threshold_fraction:.4f}")

# These may differ — sealed_fraction is the ground truth
# FAIL condition: using threshold_fraction anywhere in logging or decisions
```

### Diagnostic 7 — Optimizer is Adam not AdamW

```python
assert type(optimizer).__name__ == 'Adam', \
    f"FAIL: Wrong optimizer {type(optimizer).__name__}. Must be Adam."
print("PASS: Optimizer is Adam")
```

**All 7 diagnostics must pass before launching full training.**
If any fail, fix and re-run the diagnostic, do not proceed.

---

## Metrics to Collect

### During pretraining

Per epoch:
- Train accuracy, val accuracy
- Committed fraction (sealed buffer)
- Per-layer committed fraction
- Edge excitatory/inhibitory split per layer — NOTE: for ReLU ResNet,
  expect 100% excitatory edges. This is correct behavior, not a bug.
  Edge-level inhibitory commitment requires signed activations (transformers).
- Node excitatory/inhibitory split per layer — this IS expected to show
  genuine inhibitory structure (20-40% inhibitory in early layers)
  via the gradient sign mechanism. This is the novel contribution.
- Return-to-silence rate
- δ mean and std

At convergence:
- SVD diagnostic: save U, S, Vt per layer per head to disk
  (same format as pretrained ViT cache for direct comparison)
- Final committed topology visualization

### After freezing backbone — sequential fine-tuning

Same 20-task Split-CIFAR-100 protocol as original frozen ResNet experiments:
- Average accuracy across tasks
- BWT
- T0 retention after all tasks

---

## Comparisons

| Backbone | Training | Sequential FT result |
|---|---|---|
| Standard ResNet-18 | Vanilla SGD/Adam | 75.8% (existing result) |
| LTN ResNet-18 | Signed LTN + Adam | TBD (this experiment) |

Also compare SVD spectra between the two backbones — do the LTN-trained
features show more structured co-activation geometry (lower effective rank
at early layers, higher at late, more task-specific variation)?

---

## Expected Timeline

- Diagnostic smoke test (2 epochs): ~10 minutes
- Full pretraining (200 epochs): ~8-12 hours on M5 Max MPS
- Sequential fine-tuning (20 tasks): ~4 hours on M5 Max MPS
- Total: ~overnight + afternoon run
