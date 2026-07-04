# BS-02b: Exhaustive Random-Layer Baseline (all 35 combos)

**Status:** DONE 2026-07-04 — **CENTRAL PIPELINE CLAIM REFUTED**: diag rank 11/35, exact p = 0.31.
**Created:** 2026-07-03
**Goal:** exact null distribution for BS-02 (5 random arms gave only rank p≈1/6).

## Design

- Same protocol as BS-02 / the paper: exact paper checkpoint (`model_baseline.pt`
  from `beta-scheduling-v2`), surgery = 30 ep, lr 0.1·lr_max cosine, physics μ,
  substring unfreeze.
- ALL 35 combos of 3-of-7 layer groups, incl. the diagnostic pick itself
  (free replicate). Split 18+17 across two parallel kernels
  (`bs-02b-exhaustive-part1/2`), ~5 h each on P100.

## Result (2026-07-04)

- **diag (conv1+layer2+layer3): net +7 — rank 11 of 35, exact p = 11/35 ≈ 0.31.**
  NOT better than random 3-of-7 selection. Replicate consistent with BS-02 (+8).
- Top combos: conv1+bn1+layer3 (+18), bn1+layer3+layer4 (+15), conv1+bn1+layer2 (+14).
- **layer3 signal is real but soft:** mean net +6.2 with layer3 vs −1.4 without.
- **The strong signal is negative:** layer4+fc-heavy combos are toxic
  (layer1+layer4+fc −20, bn1+layer4+fc −14, bn1+layer1+layer4 −13). The grad-norm
  ranking correctly identifies what NOT to touch (anti-pick in BS-02: −13),
  but does not select the best triple.

## Verdict for Paper v3

1. The claim "gradient attribution on errors selects the layers to repair" is
   refuted as stated: the pick is top-31%, not top.
2. Honest reframe: (a) β-schedule + Hybrid (BS-01, n=5, solid) is the headline;
   (b) the 35-combo landscape itself is a publishable negative/neutral result:
   error-grad-norm ranking predicts *harm avoidance* (bottom of ranking =
   worst combos) rather than *optimal selection*.
3. BS-03/04/05 as originally scoped (scale the pipeline) lose their premise;
   revisit scope at the Paper v2 Gate.

## Raw

`bs02b_part0.json` (part1 kernel, combos 1–18), `bs02b_part1.json` (part2 kernel,
combos 19–35), `analyze_bs02b.py` → `bs02b_ranking.md`.
