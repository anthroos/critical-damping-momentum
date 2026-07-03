# BS-02: Random-Layer Baseline (kill-test for the diagnostic pipeline)

**Status:** DONE 2026-07-03 — **SUPPORTED (weak)**: diag +8 net, 1st of 6 arms
(all 5 random ≤ +5, anti −13), but margin over best random is +3 → rank p ≈ 1/6.
Result: `bs02_results.json`. Follow-up: BS-02b exhaustive (all 34 combos) for exact p.
(Kernel v1 crashed on data-source mount path; v2 with glob+fallback succeeded, 2h.)
**Created:** 2026-07-03
**Goal:** Answer the #1 reviewer objection to Paper 2's central experiment:
"is gradient-attribution layer selection better than picking 3 random layers?"

## Hypothesis

H (paper's implicit claim): surgical correction of the *diagnostically selected*
3 layer groups yields higher net error improvement than correcting 3 random
layer groups under the identical protocol.

If refuted → the pipeline part of Paper 2 is noise; v3 gets reframed around
the β-schedule + Hybrid results (which BS-01 confirmed at n=5).

## Design

- **Model:** the EXACT paper baseline checkpoint (`model_baseline.pt` from
  kernel `beta-scheduling-v2`, attached as kernel data source). No retraining →
  numbers directly comparable to paper Method A (+7 net).
- **7 arms**, identical correction protocol (30 ep, lr = 0.1·lr_max cosine,
  physics μ = 1−2√α, full train set):
  | arm | selection |
  |---|---|
  | diag | top-3 layer groups by grad-norm-on-errors (expect layer3/conv1/layer2) |
  | anti | bottom-3 layer groups (control: "healthy" layers) |
  | rand1–5 | random 3-of-7 combos, RNG seed 2026, ≠ diag, ≠ anti |
- **Metric:** errors fixed / new errors / **net**, acc before/after.

## Decision rule

- diag > all 5 random AND > anti → pipeline claim SUPPORTED (proceed BS-03/04/05)
- diag ≤ mean(random) → REFUTED (reframe v3 around schedule; pipeline = exploratory)
- in between → weak support; needs multi-seed BS-02b before any strong claim

## Known caveats (replicated deliberately for comparability)

1. **Substring unfreeze:** the paper's `surgical_retrain` matches layer names by
   substring, so `conv1` also unfreezes `layerN.*.conv1` (hence "35 tensors").
   All arms use the same semantics → fair comparison, but the paper's
   "3 of 7 layer groups" description is imprecise. Document in v3.
2. Single model (seed 42), single dataset. This is a kill-test, not a proof:
   a negative here kills the claim; a positive still needs BS-02b multi-seed.
3. Correction itself is stochastic (data order); arm-to-arm noise unquantified
   at n=1 per arm. The 5 random arms give the null distribution.

## Compute

7 arms × 30 ep ≈ 2–2.5 h on P100. No training-from-scratch needed.

## Outputs

`bs02_results/bs02_results.json` — ranking, per-arm fixed/new/net, verdict.
