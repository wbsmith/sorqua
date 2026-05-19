# LTN Pretrained Fine-Tuning — Experiment Plan
# Version 3: With Established Baseline

---

## Context and Baseline

The CLS distillation experiment is complete. Results on standard
10-task Split-CIFAR-100 with ViT-B/16 IN21k:

| Method | Avg@T9 | T0 retention | Params added |
|---|---|---|---|
| CLS-Distill (ours) | 70.7% | 66.4% | 0 |
| LoRA-r8 | 48.7% | 4.8% | 0.34% per task |
| Full fine-tuning | 10.0% | 0.0% | 0 |
| L2P (published) | ~83-86% | — | prompt pool |
| DualPrompt (published) | ~86-88% | — | prompt pool |

CLS distillation at zero parameters beats LoRA by 22 points and
retains 66.4% of T0 after 9 tasks. It falls short of prompt-based
SOTA (L2P/DualPrompt) but those methods add parameters and are
designed specifically for this benchmark. The comparison involves
different resource tradeoffs and is not direct.

**This result is the baseline. The experiment below tests whether
LTN structural commitment adds value on top of it.**

---

## Critical Architectural Distinction — Read First

**The LTN recruitment gate operates on pretrained weights, not from
silence.** Do not silence pretrained weights and re-recruit them —
that throws away pretraining. All pretrained weights start active.
The two-key gate selectively commits the task-relevant subset based
on co-activation evidence from the task's data. Uncommitted weights
remain active and plastic.

The correct architecture:
- All pretrained weights active from initialization
- Task-informed seeding pre-warms accumulators before fine-tuning
- Two-key gate commits task-relevant weights during fine-tuning
- CLS distillation protects committed representations across tasks

---

## The Hypothesis

Selective structural commitment of task-relevant pretrained weights
adds value over CLS distillation alone. Specifically:

1. Task-informed seeding directs the gate toward already-relevant
   pretrained weights, so committed topology is more task-specific
   than random recruitment would produce

2. Structural commitment provides stronger protection than distillation
   alone — committed weights are permanently associated with this
   task's topology and cannot be structurally overwritten

3. The return-to-silence rate should be meaningful — provisional
   weights that aren't genuinely task-relevant return to silence,
   leaving capacity for future tasks

If the hypothesis holds, LTN+distillation should exceed the 70.7%
CLS-distillation-only baseline on average accuracy and/or BWT.

---

## Phase 1 — SVD Diagnostic (Before Building Anything)

Run this before implementing task-informed seeding. It determines
the minimum useful seed fidelity and whether node-state compression
is viable.

```python
def svd_diagnostic(model, task_loader, n_samples=500):
    for ell in range(model.num_layers):
        for h in range(model.num_heads):
            C = measure_coactivation_matrix(
                model, task_loader, layer=ell, head=h,
                n_samples=n_samples
            )
            U, S, Vt = torch.linalg.svd(C, full_matrices=False)
            cumvar = torch.cumsum(S**2, dim=0) / (S**2).sum()

            print(f"Layer {ell} head {h}:")
            print(f"  Singular value spectrum (top 10): {S[:10].tolist()}")
            print(f"  k for 50/80/90/95/99% variance: "
                  f"{[(cumvar < t).sum().item()+1 for t in [.5,.8,.9,.95,.99]]}")
```

**What to look for:**

Plot the singular value spectrum per layer. The shape matters more
than the cumulative variance number:

- **Sharp drop after first few values**: dominant structure is
  low-rank, remaining variance is likely noise. Aggressive truncation
  ($\tau=0.80$) may capture all the useful signal.
- **Slowly decaying spectrum**: every dimension carries real
  information. High $\tau$ needed or per-weight seeding preferred.
- **Layer variation**: early layers may have different spectrum
  shapes than late layers — check both.

**The seed fidelity question is empirical, not mathematical.**
The seed doesn't need to faithfully represent the full co-activation
structure — it just needs to give the two-key gate a head start
toward the right weights. The gate accumulates real evidence during
training and corrects for seed noise. How much fidelity is enough
is answered by the ablation in Phase 2, not by the SVD alone.

---

## Phase 2 — Seed Fidelity Ablation

Before running the full experiment, establish the minimum useful
seed fidelity. This is fast — 5 configs, tasks 0-2 only, check
whether committed topology differs meaningfully.

```
Config 0: Random seeding (k=0)     ← gate does all the work
Config 1: k = 1 (rank-1 seed)      ← scalar node states
Config 2: k from τ=0.80            ← low fidelity
Config 3: k from τ=0.95            ← moderate fidelity
Config 4: Per-weight seeding        ← upper bound
```

Measure per config after tasks 0-2:
- Which weights committed (overlap with per-weight config)
- Return-to-silence rate
- Task 0 accuracy after task 2

The gap between Config 0 (random) and Config 4 (per-weight) is the
total contribution of task-informed seeding. Where that gap closes
tells you the minimum useful $k$.

**$k$ as a deployment lever:** once characterized, $k$ becomes a
runtime parameter — lower $k$ is faster and cheaper, higher $k$ is
more accurate. The tradeoff curve from this ablation defines the
operating space.

---

## Phase 3 — Full Experiment

Run the full 10-task experiment with the $k$ value established in
Phase 2. Compare against the CLS-distillation-only baseline.

### Setup

**Model**: ViT-B/16 IN21k (`vit_base_patch16_224.augreg_in21k`)
All weights active from initialization.

**Task sequence**: 10-task Split-CIFAR-100, same protocol as baseline.
10 classes per task, 500 train / 100 test per class, 224×224 images.

**Per-task training loop:**

```
Before task k:
  1. Run task k data through frozen model (n=500 samples)
  2. Compute co-activation matrix C per attention layer/head
  3. SVD → node embeddings at chosen k
  4. Initialize accumulators: c_ij = α · |n_i · n_j|
  5. Store task k exemplars (200, class-balanced) with CLS reps

During task k training (5 epochs):
  - Two-key gate active: accumulate co-activation × δ
  - Weights crossing threshold θ commit (sealed permanently)
  - CLS distillation loss on all prior task exemplars
  - Standard cross-entropy on current task

After task k:
  - Evaluate on all seen tasks
  - Log committed fraction, return-to-silence rate, head states
```

### Hyperparameters

| Parameter | Value | Source |
|---|---|---|
| Accumulator decay λ | 0.9 | Validated in MLP/conv experiments |
| Novelty signal δ | Centroid-based | Stable, no Hopfield needed |
| Warmup calibration | 2 epochs no-commit | Set ε from p90 of s-distribution |
| Target committed fraction ρ | 10-20% | Genuine sparsity, enough capacity |
| CLS distillation λ | 10 | Matches baseline |
| Exemplars per task | 200 | Class-balanced, 20 per class |
| Distillation batch | 64 samples | Fixed cost O(1) |
| Learning rate | 1e-4 cosine | Standard ViT fine-tuning |
| Epochs per task | 5 | Matches baseline protocol |

### Value protection

CLS distillation identical to baseline — same λ, same exemplar
buffer, same sampling. This isolates the effect of structural
commitment: the only difference from the baseline is the two-key
gate and task-informed seeding.

---

## What Success Looks Like

**Strong**: LTN+distillation exceeds 70.7% average accuracy or
improves BWT meaningfully vs CLS-distillation-only. Structural
commitment is adding value on top of good value protection.

**Moderate**: LTN+distillation matches 70.7% with lower committed
parameter count — equivalent performance, sparser topology. The
gate is selecting an efficient subnetwork without hurting accuracy.

**Weak but informative**: LTN+distillation underperforms the
baseline. Structural commitment adds overhead without benefit.
The two-key gate's selectivity is not improving over the distillation
constraint alone on a pretrained foundation. This is an honest and
important negative result that constrains the theory.

---

## Key Diagnostics

Beyond accuracy, these are the theoretically motivated measurements:

**Committed weight distribution across layers**: prediction is
later layers commit more (task-specific features) and early layers
commit less (general pretrained features already sufficient).
If commitment is uniform across layers, task-informed seeding
isn't differentiating general from task-specific structure.

**Return-to-silence rate**: with pretrained representations as
stable anchors, the two-key gate should be more selective than
in from-scratch training. Prediction: higher return-to-silence
rate than the 60-80% seen in MLP experiments. Provisional weights
that aren't genuinely task-relevant should return to silence faster
on a pretrained foundation.

**Head-level excitatory/inhibitory split**: does the 35-41% stable
inhibitory fraction from MLP experiments appear at the head level
on a pretrained model? On semantically structured representations
this should be more meaningful than on random initializations.

**Seed fidelity effect**: do weights that committed early (pre-warmed
by task-informed seeding) show better retention than weights that
committed late (discovered by the gate without seed advantage)?
This directly measures the contribution of seeding vs gate.

---

## Comparison Table (Target)

| Method | Avg@T9 | T0 retention | Params added | Notes |
|---|---|---|---|---|
| Full fine-tuning | 10.0% | 0.0% | 0 | Baseline forgetting |
| LoRA-r8 | 48.7% | 4.8% | 0.34%/task | Industry standard |
| CLS-Distill | 70.7% | 66.4% | 0 | Our baseline |
| LTN+CLS-Distill | TBD | TBD | 0 | This experiment |
| L2P (published) | ~83-86% | — | prompt pool | Exemplar-free SOTA |
| DualPrompt (published) | ~86-88% | — | prompt pool | Exemplar-free SOTA |

Note: L2P/DualPrompt comparison is not direct — they are exemplar-free
while CLS-Distill and LTN+CLS-Distill use a 2000-exemplar replay
buffer. Different resource tradeoffs.

---

## Connection to Broader Architecture

This experiment tests piece 3 of the full LTN vision:

1. **LTN recruitment** — topology discovery via two-key gate
   (validated in MLP/conv experiments) ✓
2. **CLS distillation** — value protection for distributed
   computations (validated as baseline above) ✓
3. **Task-informed seeding + recruitment on pretrained model** —
   does structural commitment add value on a stable foundation?
   (this experiment) ←

If this experiment succeeds, the full system is validated:
task-informed seeding selects task-relevant pretrained weights,
the gate commits them structurally, distillation protects their
values. That is the complete LTN fine-tuning architecture.

The dynamic graph (growing topology from silence without pretraining)
remains the long-term direction. This experiment is the intermediate
step that tests whether structural commitment adds value when the
general topology is already established — which is precisely what
the dynamic graph provides architecturally from scratch.

---

## Compute Requirements

- Development: ViT-S/16 on MPS, ~20 min per 10-task run
- Production: ViT-B/16 on MPS viable (~12 hours), A100 preferred (~2 hours)
- Phase 2 ablation: 5 configs × tasks 0-2 only, ~2 hours on MPS
- Run Phase 2 before committing to Phase 3 compute
