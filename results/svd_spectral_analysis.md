# SVD Spectral Analysis of Co-Activation Structure
# ViT-B/16 IN21k, Split-CIFAR-100

## Method
Cross-covariance of signed CLS token activations (input × attention output per head).
500 samples from task 0, verified consistent with task 5.

## Key Finding: Layer-Dependent Rank Structure

| Layer | Effective Rank | k@90% | k@99% | Interpretation |
|---|---|---|---|---|
| 0 | 1.0 | 1 | 1 | Single dominant direction |
| 1-4 | 1.1-2.1 | 1-3 | 4-6 | Low-rank, 1-2 meaningful components |
| 5-8 | 1.1-1.5 | 2-4 | 10-26 | Moderate structure in tail |
| 9-11 | 1.2-3.0 | 3-12 | 17-43 | Rich multi-dimensional structure |

## Implication for Seeding

- Early layers (0-4): k=1 (scalar seed) sufficient
- Middle layers (5-8): k=3-5 captures dominant structure
- Late layers (9-11): k=10-12 needed for k@90% coverage
- Global k=5-10 is a reasonable starting sweep range
- Per-layer k could save dimensions early but adds complexity

## Cross-Task Consistency
Task 0 and task 5 show similar spectral profiles at each depth,
confirming this is architectural structure, not task-specific.

## Date: 2026-04-28
