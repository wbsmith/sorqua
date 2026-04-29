# Audit: abs() Usage in Co-Activation Signals
# Date: 2026-04-28

## Finding

All co-activation computations in the codebase use `.abs()` on activations
before computing the Hebbian product. This discards sign information that
the ternary state architecture is designed to represent.

## Affected Files

| File | Line | Signal | Issue |
|---|---|---|---|
| accumulator.py | 37-38 | Core two-key co-activation | Sign-blind: excitatory and inhibitory co-activation produce identical evidence |
| continuous_state.py | 99-100 | Ternary layer co-activation | Same |
| conv_layer.py | 203-204 | Conv channel co-activation | Same |
| ltn_attention.py | 61-62 | Transformer attention co-activation | Same (also L2-normalized) |
| pretrained.py | 148-149 | Task-informed seeding | Same |

## Correctly Using abs()

- State threshold checks (n.abs() >= 1-ε): magnitude determines commitment, both ±1 are committed. Correct.
- Frontier gate (act.abs() > τ): magnitude determines activity, negative activation IS active. Correct.
- Gradient magnitude in consolidation: involvement is direction-independent. Correct.

## Impact

The ternary edge state s ∈ [-1,+1] can represent inhibitory edges, but the
recruitment gate never uses sign to determine commitment DIRECTION. The
accumulator cannot distinguish "these units co-activate in the same direction"
(excitatory) from "these units co-activate in opposite directions" (inhibitory).

The gradient sign accumulator in NodeStateManager is the only place where
sign enters the system — and it operates at the node level only.

## Recommended Fix

Use signed co-activation: `c_ij += (1-λ) × pre_i × post_j × δ` (no abs).
Positive evidence → excitatory commitment. Negative evidence → inhibitory.
Threshold on |c_ij| > θ, direction from sign(c_ij).

This connects the ternary edge state to data-driven directional information
rather than relying on arbitrary initialization for commitment direction.

## Broader Lesson

When implementing a novel architecture (ternary signed states), conventional
ML defaults (abs on activations) silently override design-specific choices.
Unspecified details get filled with standard practice, which may conflict
with the architecture's distinctive properties.
