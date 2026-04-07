# BS-01: Multi-Seed Statistical Validation

**Status:** IN PROGRESS
**Created:** 2026-04-05
**Goal:** Add error bars to Paper 1 results. #1 reviewer objection = single seed.

---

## Hypothesis

H: Cross-optimizer invariance and physics β-scheduling convergence speedup hold across multiple random seeds (not artifact of seed=42).

## Design

**Model:** ResNet-18 (CIFAR-10 adapted: 3x3 conv1, no maxpool)
**Dataset:** CIFAR-10
**Epochs:** 200
**5 Methods compared:**

| # | Method | LR schedule | Momentum |
|---|--------|-------------|----------|
| 1 | Baseline | Cosine (0.1→1e-4) | μ=0.9 fixed |
| 2 | Physics | Cosine (0.1→1e-4) | μ=1-2√α (critical damping) |
| 3 | 1cycle (Smith) | 1cycle (0.01→0.1→1e-4) | 1cycle (0.85→0.95→0.85) |
| 4 | Nesterov | Cosine (0.1→1e-4) | μ=0.9 fixed, Nesterov=True |
| 5 | Heavy Ball 0.95 | Cosine (0.1→1e-4) | μ=0.95 fixed |

**5 Seeds:** [42, 123, 456, 789, 1337]

**Total: 25 runs × ~85 min = ~35 GPU-hours**

## Execution Plan (Kaggle Split)

Kaggle GPU limit: 30 hrs/week. Each seed = 5 methods × ~85 min ≈ 7 hrs.

| Kernel | Seed | Est. Runtime | Status |
|--------|------|-------------|--------|
| bs01-seed-42 | 42 | ~7 hr | PENDING |
| bs01-seed-123 | 123 | ~7 hr | PENDING |
| bs01-seed-456 | 456 | ~7 hr | PENDING |
| bs01-seed-789 | 789 | ~7 hr | PENDING |
| bs01-seed-1337 | 1337 | ~7 hr | PENDING |

**Schedule:** 1-2 kernels per day (within weekly GPU quota).
**Platform:** Kaggle P100 with torch 2.4.1 downgrade (os.execv trick from H4).

## Output Per Kernel

Each kernel saves:
- `bs01_seed_{N}_results.json` — per-method best_acc, final_acc, history
- `bs01_seed_{N}_plot.png` — accuracy curves for 5 methods

## Aggregation (after all 5 complete)

Combine all 5 JSONs into:
- Mean ± std for each method
- Kruskal-Wallis test (non-parametric, n=5)
- Pairwise comparisons (Physics vs each other)
- Table with error bars for paper

## Success Criteria

- Physics method convergence speedup >1.5x holds in ≥4/5 seeds
- Cross-optimizer invariance (final accuracy within 1%) in ≥4/5 seeds
- p < 0.05 for Physics vs Baseline convergence speed

## Dependencies

- Torch 2.4.1 downgrade for P100 compatibility (validated in H4)
- Same ResNet-18 architecture as Paper 1 and H4

## Previous Results (seed=42 only)

From various experiments:
- E01 (CPU, CIFAR-10 simple): Physics 85.54%, Baseline 85.43%
- R2 (Kaggle P100, 200ep): Physics 95.10%
- H4 global (Kaggle P100, 200ep): Physics 94.73%
- Original beta_scheduling (Kaggle P100): Physics 95.02%, Baseline 95.54%, 1cycle 95.29%

Note: slight accuracy variations due to different model adaptations (conv1 size, maxpool).
