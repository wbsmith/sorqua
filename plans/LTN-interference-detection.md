# Interference Detection: Three Approximations
# Experiment Plan for Claude Code

---

## The Problem

The memory module consolidation is too weak to replace EWC because it
fires on a fixed schedule (T=1000) that is too slow relative to the
per-step gradient pressure from new tasks. The root fix is not to tune
T but to change the trigger: consolidation should fire when interference
is detected, not on a clock.

Interference means: the current gradient update is about to reduce the
mutual information between committed weights and the patterns they encode
for prior tasks. We want to detect this and counteract it.

Three approximations, in order of computational cost and theoretical
quality. Test them sequentially — start with the cheapest and only
move to the next if the cheaper one is insufficient.

---

## Setup: Common to All Three

**Benchmark**: Permuted-MNIST, 5 tasks, MLP [784, 400, 400, 10]
**Baseline 1**: LTN+EWC (λ=1000, ρ=0.05, η_s=0.05) → 95.9% avg
**Baseline 2**: LTN + memory module (T=1000, untuned) → ~64% avg
**Target**: LTN + interference-triggered consolidation ≥ 90% avg
           without EWC dependency

Log per experiment:
- Average accuracy across all tasks
- BWT
- Consolidation events per task (how often did interference fire?)
- False positive rate (fired but accuracy didn't degrade)
- Wall-clock time overhead vs baseline

---

## Approximation 1: Gradient Sign Disagreement

**Theory**: the cheapest useful interference signal. At the end of each
task, store the sign of the gradient for each committed weight. During
the next task, if the current gradient sign disagrees with the stored
sign, the update is pulling the weight in the wrong direction for the
old task. Apply a corrective nudge.

**Implementation**:

```python
class GradientSignProtection:
    def __init__(self, model, eta_correct=0.001):
        self.stored_signs = {}   # {param_name: sign tensor}
        self.eta_correct = eta_correct

    def store_signs_at_task_boundary(self, model, task_loader):
        """
        Run one pass over a small subset of task data (e.g. 100 samples)
        to compute gradient signs at task boundary.
        Store only for committed weights.
        """
        model.zero_grad()
        # One mini-batch forward/backward
        x, y = next(iter(task_loader))
        loss = model(x, y)
        loss.backward()

        for name, param in model.named_parameters():
            if param.grad is not None:
                mask = model.get_sealed_mask(name)
                self.stored_signs[name] = torch.sign(
                    param.grad * mask
                ).detach().clone()

        model.zero_grad()

    def apply_correction(self, model):
        """
        Called after loss.backward() on the new task.
        For committed weights where gradient sign disagrees with stored
        sign, apply a small corrective nudge in the stored direction.
        """
        corrections = 0
        for name, param in model.named_parameters():
            if name not in self.stored_signs:
                continue
            if param.grad is None:
                continue

            mask = model.get_sealed_mask(name)
            stored = self.stored_signs[name]
            current = torch.sign(param.grad)

            # Disagreement: current and stored signs are opposite
            disagree = (stored * current < 0) & mask

            if disagree.any():
                # Nudge back toward stored sign, proportional to
                # magnitude of current gradient (stronger interference
                # gets stronger correction)
                correction = (
                    self.eta_correct
                    * stored[disagree]
                    * param.grad[disagree].abs()
                )
                param.grad[disagree] += correction
                corrections += disagree.sum().item()

        return corrections
```

**What to vary**:
- `eta_correct` ∈ {0.0001, 0.001, 0.01} — correction strength
- Frequency of sign storage: every task vs every epoch vs every N steps
- Whether to use the full task data or a small replay buffer (100-500
  samples) for computing stored signs

**Success criterion**: avg accuracy ≥ 90% without EWC, BWT < -0.05

**Expected failure mode**: gradient sign at task boundary is noisy —
a single mini-batch may not represent the task's typical gradient
direction. Fix by averaging signs over multiple batches.

---

## Approximation 2: Retrieval Degradation (Event-Driven Consolidation)

**Theory**: after each backward pass, sample a stored pattern from the
memory module and check whether the current network can still retrieve
it well. If retrieval quality has degraded since the last check, fire
a consolidation pass immediately. This is interference detection at the
memory level — the signal is actual damage to stored encodings, not a
proxy for potential damage.

**Implementation**:

```python
class RetrievalDegradationMonitor:
    def __init__(self, memory_module, model,
                 check_interval=10,      # steps between checks
                 degradation_threshold=0.1,  # Jaccard drop to trigger
                 consolidation_lr=1e-4):
        self.memory = memory_module
        self.model = model
        self.check_interval = check_interval
        self.degradation_threshold = degradation_threshold
        self.consolidation_lr = consolidation_lr

        # Baseline retrieval quality per stored pattern
        # Updated after each successful consolidation
        self.baseline_quality = {}   # {pattern_id: jaccard_score}
        self.step_count = 0

    def step(self, x_batch):
        """Call after each forward/backward pass."""
        self.step_count += 1
        if self.step_count % self.check_interval != 0:
            return 0  # no consolidation this step

        # Sample one stored pattern at random
        if len(self.memory.patterns) == 0:
            return 0

        pattern_id = random.choice(list(self.memory.patterns.keys()))
        z_stored, x_stored = self.memory.patterns[pattern_id]

        # Re-encode the stored input through current network
        with torch.no_grad():
            h_current = self.model.encode(x_stored)
            z_current = self.memory.pattern_sep(h_current)

        # Current retrieval quality
        current_quality = jaccard_similarity(z_stored, z_current)

        # Check against baseline
        baseline = self.baseline_quality.get(pattern_id, current_quality)
        degradation = baseline - current_quality

        if degradation > self.degradation_threshold:
            # Interference detected — fire consolidation immediately
            n_consolidated = self._consolidate(pattern_id, x_stored)
            # Update baseline after consolidation
            with torch.no_grad():
                h_new = self.model.encode(x_stored)
                z_new = self.memory.pattern_sep(h_new)
                self.baseline_quality[pattern_id] = jaccard_similarity(
                    z_stored, z_new
                )
            return n_consolidated

        return 0

    def _consolidate(self, pattern_id, x_stored):
        """
        Distillation consolidation on the degraded pattern.
        Only updates committed weights.
        """
        # Forward pass on stored input
        with torch.no_grad():
            target = self.memory.retrieve(x_stored)  # stored output

        # Consolidation loss: match stored output on committed weights only
        current_output = self.model(x_stored)
        loss = F.kl_div(
            F.log_softmax(current_output, dim=-1),
            F.softmax(target, dim=-1),
            reduction='batchmean'
        )

        # Gradient only through committed weights
        loss.backward()
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    mask = self.model.get_sealed_mask(name)
                    param.data -= self.consolidation_lr * param.grad * mask
                    param.grad.zero_()

        return 1
```

**What to vary**:
- `check_interval` ∈ {1, 5, 10, 50} — how often to sample a pattern
- `degradation_threshold` ∈ {0.05, 0.1, 0.2} — sensitivity
- `consolidation_lr` ∈ {1e-5, 1e-4, 1e-3}
- Number of patterns sampled per check (1 vs 5 vs all)

**Key diagnostic**: plot degradation events per step across the task
sequence. Should cluster at task boundaries and early in each new task,
then thin out as the network stabilises. If events are uniformly
distributed, the threshold is too sensitive. If events are rare even
at task boundaries, threshold is too high.

**Success criterion**: same as Approximation 1, plus:
- Degradation events cluster at task transitions (validates the signal)
- False positive rate < 20% (most events correspond to real accuracy
  drops on old tasks)

---

## Approximation 3: Fisher Information (EWC variant, for reference)

This is the current EWC approach. Include it as the upper bound on
what interference detection can achieve with a static signal.

The key difference from the standard EWC baseline: apply Fisher penalty
only to committed weights (already done in LTN+EWC). This is already
implemented and producing 95.9%.

**The question this answers**: how much of EWC's benefit comes from
the per-step penalty vs the information in the Fisher diagonal itself?
Test by:

```python
# EWC with uniform Fisher (all committed weights equally protected)
# vs EWC with computed Fisher (weights protected proportional to importance)
ewc_loss_uniform = sum(
    (p - star[n]).pow(2).sum()
    for n, p in model.named_parameters()
    if sealed[n].any()
)
# If uniform ≈ computed Fisher, the Fisher information isn't adding much —
# just the per-step penalty matters.
```

This tells you whether Approximations 1 and 2 need to match Fisher's
information quality or just its timescale.

---

## Experiment Sequence

```
Step 1: Run Approximation 1 (gradient sign)
    → If avg ≥ 90%: report as EWC replacement, skip step 2
    → If avg < 90%: note gap, proceed to step 2

Step 2: Run Approximation 2 (retrieval degradation)
    → If avg ≥ 90%: report as EWC replacement
    → If avg < 90%: diagnose whether signal quality or
      consolidation strength is the bottleneck

Step 3: Run Approximation 3 variant (uniform Fisher)
    → Tells you whether Fisher information content or
      Fisher timescale is the key contribution of EWC

Step 4: Combine best of 1 and 2 if neither alone is sufficient
    → Gradient sign for fast cheap detection
    → Retrieval degradation for slow accurate detection
    → Two-tier interference response
```

---

## What Success Looks Like

If Approximation 2 works at check_interval=10 and threshold=0.1:

- Consolidation fires ~5-20 times per task (event-driven, not scheduled)
- Events cluster at task transitions
- Avg accuracy ≥ 90% without EWC
- BWT < -0.05 (better than current memory module at -0.45)
- Wall-clock overhead < 20% vs LTN without consolidation

This would mean: the memory module can replace EWC as the value
protection mechanism, making LTN self-contained. That changes the
paper's framing significantly — from "LTN+EWC" to "LTN with
interference-aware consolidation."

---

## Files to Create

- `ltn/memory/interference.py` — GradientSignProtection class
- `ltn/memory/retrieval_monitor.py` — RetrievalDegradationMonitor class
- `experiments/exp_interference.py` — comparison sweep
- `configs/exp_interference.yaml`

Modify:
- `ltn/memory/consolidation.py` — add event-driven trigger alongside
  existing schedule-based trigger
- `experiments/run_experiment.py` — add interference monitor hook
