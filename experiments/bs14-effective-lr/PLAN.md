# BS-14: Is the critical-damping speedup just a smaller effective learning rate?

**Status:** PRE-REGISTERED 2026-12-27, before any BS-14 run. Script, aggregator and this plan are committed together.

## Why

An audit of the committed BS-01/03/06/08 curves (2026-12-27) raised two problems.

1. **The milestone metric.** "Epochs to 90%" was the first epoch at which test accuracy touched 90%. Test
   accuracy at high learning rate jumps by several points between epochs, so a first touch can be a spike.
   Recomputed on the same curves, physics vs baseline is 2.34x (first touch), 1.80x (centred 5-epoch mean),
   1.21x (never below 90% again). For Hybrid-90 it is 2.43x, 0.99x and 0.96x.
2. **No effective-learning-rate control.** While the clamp binds (epochs 1-84), physics runs at mu = 0.5, i.e.
   lr/(1-mu) = 2*lr, against 10*lr for the baseline: a five times smaller effective step. No arm so far
   separates "critical damping" from "smaller step".

## Design

ResNet-18/CIFAR-10, 200 epochs, batch 128, weight decay 5e-4, BS-01 normalization and augmentation.
Seeds 42/123/456/789/1337. Four arms per seed, all in one kernel session:

| Arm | Momentum | Learning rate |
|---|---|---|
| baseline | 0.9 | cosine 0.1 to 1e-4 |
| physics | clamp(1-2*sqrt(lr), 0.5, 0.99) | cosine 0.1 to 1e-4 |
| elrmatch | 0.9 | 0.1*lr/(1-mu_physics): same lr/(1-mu) as physics at every epoch |
| lowlr | 0.9 | 0.2 x (cosine 0.1 to 1e-4) |

elrmatch and lowlr are identical through epoch 84 by construction, so their early curves are **not**
independent evidence; they differ only in the tail.

**Change from BS-01:** 5,000 training images are held out (one fixed split, seed 20261227), so models train on
45,000. All speed endpoints use this validation set. The test set is only read out. Absolute numbers are
therefore not directly comparable with BS-01; all comparisons are within BS-14.

## Endpoints

- **E90 (primary speed):** first epoch whose trailing 5-epoch mean validation accuracy is >= 90%.
- **Final accuracy:** mean test accuracy over the last 5 epochs. No best-epoch selection.
- Reported, no verdict: first touch, sustained 90%, mean validation accuracy over epochs 1-100, best test accuracy.

Ratios are geometric means of per-seed paired ratios with a 90% t interval on the log scale (n=5, df=4).

## Verdicts (mechanical, `aggregate_bs14.py`)

**Q1. Is physics faster than baseline on E90?** CONFIRMED if the interval of E90(baseline)/E90(physics) lies above 1.

**Q2. Is physics faster than its effective-LR control?** On E90(elrmatch)/E90(physics):
- interval inside [0.80, 1.25]: **EXPLAINED BY EFFECTIVE LR**. The paper must then say that the speedup is what a
  smaller step gives, and drop critical damping as its explanation.
- interval above 1 and mean >= 1.25: **MOMENTUM-SPECIFIC SPEEDUP**. Something beyond the step size is at work.
- interval below 1 and mean <= 0.80: **CONTROL FASTER THAN PHYSICS**.
- otherwise INCONCLUSIVE.

**Q2b. Final accuracy, physics minus elrmatch:** EQUIVALENT if the interval is inside +-0.20 pp, HIGHER or LOWER if it
excludes 0, otherwise INCONCLUSIVE.

Power: on the BS-01 curves the per-seed SD of log E90 for physics is 0.10, which gives an interval of about x/1.14
for physics vs a control with the same spread. The 1.25 band is reachable, and the effect in question is about 1.8.

Verdicts are withheld unless all five seeds are complete. A crashed kernel is relaunched once with the same seed. A
run that diverges is reported as such, not replaced. No seeds are added after looking at the data.

## What this does not test

Hybrid-90 is not rerun: its problem is already visible in the committed curves. A match in Q2 would not show that
momentum and learning rate are interchangeable elsewhere, only for this model, dataset and schedule.

## Budget

20 runs at about 1.2 h (BS-09 runtime on P100) = about 24 h of a 30 h weekly quota. One kernel per seed, two at a time.

## Amendment 1 (2026-12-27, before any run had started)

Kaggle retired the P100 on 2026-09-15, so BS-14 runs on Tesla T4 x2 and the runtime estimate above, taken from P100 logs,
does not apply. GPU queues are long, so seeds 456 and 789 share one session, one process per GPU (`two_gpu_launcher.py`,
which embeds `bs14_effective_lr.py` unchanged). The four arms of a seed still run in one session on one GPU. Arms, seeds,
endpoints and verdict rules are unchanged.
