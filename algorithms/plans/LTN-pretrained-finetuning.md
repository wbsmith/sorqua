# LTN Pretrained ViT Fine-Tuning Experiment
# Comparing against LoRA and standard fine-tuning methods

---

## The Hypothesis

LTN applied to a pretrained model should substantially outperform
the from-scratch training results because the retention-plasticity
tradeoff improves when the general topology is already established.
In fine-tuning:

- The pretrained weights are initialized to meaningful values, not
  random — committed weights start from a good representation, not
  from noise
- The general topology is already in place — LTN only needs to commit
  the task-specific subset, not discover general features from scratch
- Distillation protects a small task-specific committed subgraph,
  not an evolving general representation — the constraint is lighter
  and more targeted
- Each task requires fewer epochs (1-5, not 15-30) — less opportunity
  for memorization of distillation targets

The from-scratch experiments validated the mechanism. This experiment
tests the practical value proposition.

---

## Why This Matters Practically

The industry problem: sequential fine-tuning of large pretrained models
degrades prior task performance. GPT-4 fine-tuned for medicine, then
for law, then for finance — each fine-tuning step partially overwrites
the previous one. Current solutions:

- **Full fine-tuning**: adjusts all parameters, maximum forgetting
- **LoRA**: adds low-rank matrices alongside frozen weights, selected
  by architectural convention (attention matrices), trains new params
- **Adapter methods**: inserts small trainable modules, adds parameters
- **EWC on pretrained**: Fisher penalty on all parameters, expensive
  at scale, doesn't scale well to billions of parameters

LTN's approach is different from all of these: selectively commit the
task-relevant subset of *existing* pretrained parameters, protect them
structurally, and recruit from remaining capacity for new tasks. No
new parameters added. Selection by data evidence, not architectural
convention.

---

## Experimental Setup

### Model

**ViT-B/16 pretrained on ImageNet-21k** (available via timm library).
- 86M parameters
- 12 layers, 12 heads, d_model=768
- Strong pretrained representations — meaningful baseline for
  fine-tuning comparison
- Large enough that parameter efficiency matters

ViT-S/16 (22M params) as a faster development target before scaling
to ViT-B.

### Task Sequence

**20-task Split-CIFAR-100** — same benchmark as prior experiments,
enabling direct comparison with from-scratch results.

Additionally: **5-task sequential domain adaptation** (more realistic
fine-tuning scenario):
- Task 0: CIFAR-100 (general visual)
- Task 1: Oxford Pets (fine-grained animals)
- Task 2: Stanford Cars (fine-grained vehicles)
- Task 3: Food-101 (fine-grained food)
- Task 4: DTD (texture classification)

This sequence tests whether LTN produces genuinely task-specific
topology across semantically distinct domains — the setting where
topological isolation should be most visible.

### Training Protocol

**Epochs per task**: 3-5 (standard fine-tuning regime, not 15-30)
**Learning rate**: 1e-4 with cosine decay (standard ViT fine-tuning)
**Batch size**: 64
**Initial sparsity**: 10% (warmup calibrated from pretrained activations)

### Seeding

Use task-informed seeding rather than random seeding:

```python
# Before fine-tuning on task k:
# 1. Run task k data through frozen pretrained model
# 2. Measure co-activation per weight
# 3. Pre-warm accumulators proportional to measured co-activation
task_informed_seed(model, task_k_loader,
                   n_samples=500,
                   warmup_scale=0.8)  # 80% of threshold
```

This ensures task-relevant pretrained weights commit first, rather
than random weights committing based on arbitrary initialization order.

### Value Protection

CLS-only representation distillation (best from prior experiments):
- Store 200 exemplars per task (class-balanced, 40 per class)
- Distill on CLS token representation at each layer
- λ=10, temperature T=2
- Apply during all subsequent task training

---

## Baselines

All baselines use the same pretrained ViT-B/16 starting point.

| Method | Description | Params added |
|---|---|---|
| Full fine-tuning | All parameters updated | 0 |
| EWC | Fisher penalty on all params | 0 |
| LoRA (r=8) | Low-rank matrices on Q,V | ~0.3% |
| LoRA (r=32) | Higher rank, more capacity | ~1.2% |
| Adapter | Bottleneck adapters per layer | ~0.5% |
| **LTN+distillation** | Commit task-relevant subset | 0 |

LoRA is the primary comparison — it's the current industry standard
for parameter-efficient fine-tuning. The key question: does LTN's
data-driven structural commitment outperform LoRA's architectural-
convention parameter selection at equivalent or lower parameter budget?

---

## Metrics

**Primary**:
- Average accuracy across all seen tasks after each new task
- Backward transfer (BWT) — how much does learning new tasks hurt old ones
- T0 retention after all tasks — how well does the oldest task survive

**Secondary**:
- Active parameter count at convergence (committed fraction × total params)
- FLOPs ratio (committed topology forward pass vs dense)
- Per-task committed weight count — does topology grow at the right rate?

**Diagnostic**:
- Return-to-silence rate per task — is provisional refinement active?
- Q/K vs V recruitment rates — is the co-activation signal working?
- Head-level excitatory/inhibitory split — do attention heads specialize?
- Task-informed seeding effect — do pre-warmed weights commit earlier?

---

## Success Criteria

**Strong success**: LTN+distillation matches or exceeds LoRA on average
accuracy while committing fewer parameters. This would demonstrate
that data-driven structural commitment is more parameter-efficient than
architectural-convention LoRA.

**Moderate success**: LTN+distillation matches LoRA on accuracy with
better BWT (less forgetting). This demonstrates the structural protection
benefit even if parameter efficiency is comparable.

**Minimum success**: LTN+distillation significantly improves over
full fine-tuning and EWC on BWT, demonstrating that structural
commitment provides forgetting resistance that penalty-based methods
cannot match at pretrained model scale.

**Failure mode to watch for**: if LTN+distillation underperforms LoRA
on current-task accuracy without better BWT, the mechanism is not
adding value in the fine-tuning regime. This would suggest the pretrained
topology does not have enough uncommitted capacity for task-specific
recruitment, or the task-informed seeding is not working correctly.

---

## Implementation Steps

### Step 1 — Pretrained model integration

Load ViT-B/16 from timm with pretrained weights. Wrap attention layers
with LTN ternary state — same code as from-scratch ViT but initialized
from pretrained weights rather than random. Verify forward pass produces
same outputs as unmodified ViT at initialization (all weights silent
except seeded fraction).

### Step 2 — Task-informed seeding

Implement `task_informed_seed()`:
1. Run n_samples from task loader through frozen model
2. Capture pre/post activations at each attention layer via hooks
3. Compute L2-normalized cross-attention co-activation per weight
4. Initialize accumulators proportional to measured co-activation
5. Verify: high-co-activation weights should commit earlier than
   low-co-activation weights during subsequent training

### Step 3 — Fine-tuning loop

Standard fine-tuning loop with:
- LTN recruitment active on attention weights
- CLS-only distillation active on task k+1 training using task k exemplars
- EWC on MLP blocks (standard, works well for weight-local computation)
- Fisher computed on committed attention weights at task boundary

### Step 4 — LoRA baseline

Implement LoRA comparison with same training protocol. The key
fairness constraint: LoRA rank should be chosen so LoRA parameter
count ≈ LTN committed parameter count at convergence. This ensures
a fair parameter-budget comparison.

### Step 5 — Evaluation

After each task, evaluate on all seen tasks. Record full accuracy
matrix, BWT, active parameter counts, and the diagnostic metrics.

---

## Predicted Results

**On Split-CIFAR-100 (20 tasks)**:

The from-scratch experiments showed LTN+EWC beating dense EWC by 5.8
points on the frozen backbone version (75.8% vs 70.0%). With pretrained
weights and task-informed seeding, the prediction is:

- LTN+distillation: 78-82% avg, BWT < -0.08
- LoRA (r=8): 75-78% avg, BWT < -0.12
- Full fine-tuning: 70-75% avg, BWT < -0.20
- EWC on pretrained: 72-76% avg, BWT < -0.15

The LTN advantage should be larger than in from-scratch experiments
because the pretrained topology provides stable general scaffolding
that task-specific topology builds on rather than competes with.

**On sequential domain adaptation (5 tasks)**:

This is the more interesting test. Tasks are semantically distinct
enough that topological isolation should be clear — the topology for
"texture classification" should share little with the topology for
"fine-grained animal recognition." The prediction:

- Return-to-silence rate should be high on later tasks (topology
  for each domain is distinct, provisional weights exploring cross-
  domain patterns return to silence)
- Head-level excitatory/inhibitory split should vary by domain
  (different tasks recruit different functional head specializations)
- Task-informed seeding should show the strongest effect here —
  the pretrained model already has domain-relevant representations,
  and seeding from those representations should accelerate convergence
  to the right task-specific topology

---

## Connection to Dynamic Graph

This experiment is the intermediate step between current LTN (fixed
architecture) and the dynamic graph (grown from silence). In
pretrained fine-tuning:

- The general topology is already established (pretrained model)
- LTN commits task-specific subsets on top of that foundation
- The retention-plasticity tradeoff is expected to improve because
  distillation protects a smaller subgraph

If this experiment works well, it validates the core claim of the
dynamic graph: once general topology is established, task-specific
topology can be committed and protected without the steep
retention-plasticity tradeoff seen in from-scratch training.

The dynamic graph then becomes the architecture that establishes
general topology from scratch without pretraining — the harder
problem that this experiment doesn't solve but points toward.

---

## Compute Requirements

- ViT-S/16 development: M5 Max MPS, ~30 min per 20-task run
- ViT-B/16 production: A100 recommended, ~2-4 hours per 20-task run
- LoRA baselines: same hardware, similar runtime

Start with ViT-S/16 on MPS to validate the approach before scaling
to ViT-B/16 on AWS.
