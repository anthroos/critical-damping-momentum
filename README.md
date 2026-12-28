# Critical damping as a momentum schedule: code and data

Code, raw per-epoch results and analysis scripts for

> Ivan Pasichnyk. *Critical Damping as a Momentum Schedule: Negative Results on Training Speed,
> Hybrid Switching, and Surgical Layer Selection.* [arXiv:2603.28921](https://arxiv.org/abs/2603.28921)

The paper tests the schedule `mu(t) = 1 - 2*sqrt(alpha(t))`, which follows from the damped-oscillator
model of SGD with momentum. Versions 1-3 on arXiv recommended it. The corrected version, in
`paper-arxiv-v4`, withdraws that recommendation: the schedule also makes the effective step smaller, and constant momentum with a
smaller learning rate reaches the same accuracy sooner.

## What is where

| Paper | Directory |
|---|---|
| Exp. 1, five seeds | `experiments/bs01-multiseed` |
| Short-schedule control | `experiments/bs07-short-schedule` |
| Effective-learning-rate control (pre-registered) | `experiments/bs14-effective-lr` |
| VGG-16 and CIFAR-100 | `experiments/bs03-vgg-schedule`, `experiments/bs04-cifar100` |
| Hybrid schedule | `experiments/hybrid`, `experiments/bs06-hybrid-multiseed` |
| Hybrid on VGG-16 and CIFAR-100 (pre-registered) | `experiments/bs08-hybrid-generalization` |
| Later switch at epoch 85 (pre-registered) | `experiments/bs09-clamp-ablation` |
| Random and exhaustive layer selection | `experiments/bs02-random-baseline`, `experiments/bs02b-exhaustive` |
| Exp. 3 script (outputs were not kept) | `experiments/exp3-ikfad` |
| Damping regimes, single seed | `experiments/e02-3way-200ep`, `results` |
| Paper source | `paper-arxiv-v4` |

The original outputs of Experiments 2 and 3 were not kept. Their numbers in the paper are reported as
tabulated and cannot be recomputed from this repository.

## Recompute the numbers

```bash
python3 paper-arxiv-v4/recompute_milestones.py              # milestone tables
python3 experiments/figures/make_figures.py paper-arxiv-v4  # Figures 1, 3 and 4
cd experiments/bs14-effective-lr
python3 aggregate_bs14.py && python3 make_paper_numbers.py  # effective-learning-rate control
```

Aggregation needs Python 3 with numpy, scipy and matplotlib. Training scripts were written for Kaggle
notebooks (PyTorch, one P100 or two T4).

## History

This repository was extracted from a private one that also holds unrelated work. Commit dates were kept,
commit hashes changed. `PREREGISTRATION_MAP.md` lists the pre-registration commits. One section of the
Exp. 1 plan, about correspondence with other researchers, was removed. Older files describe conclusions
that the corrected paper withdraws; the paper in `paper-arxiv-v4` is authoritative.

## Licence

Code and data: MIT (see `LICENSE`). Paper text and figures: CC BY 4.0.
