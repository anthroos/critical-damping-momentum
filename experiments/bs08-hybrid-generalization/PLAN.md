# BS-08 — Hybrid Generalization: does the Hybrid recipe close the deficit on VGG and CIFAR-100?

**Status:** PRE-REGISTERED 2026-07-13 (design reviewed by 3 independent agents — methodology,
code-correctness, hostile-reviewer — all FIX_FIRST issues addressed below; committed to the
public repo BEFORE kernel launch; the pre-registration commit hash is recorded in the header
line added by the follow-up commit, and Kaggle kernel version timestamps independently
establish launch-after-commit ordering).
**Pre-registration commit:** anthroos/research@5c37057797f29d62ee8e60d2096a3075d0db1fa3 (merged BEFORE kernel launch; Kaggle version timestamps corroborate ordering)

**Motivation:** Paper v3 (arXiv submit/7817439) makes two explicit, untested claims:
1. VGG section: "we expect the Hybrid-90 recipe to transfer, but this remains to be validated directly."
2. CIFAR-100 section: "this boundary strengthens the case for the hybrid recipe" + Planned extensions (2).
BS-08 tests OUR OWN predictions. Either outcome is publishable (TMLR revision).

## What these hypotheses really test (honest framing)

Both hypotheses are **primarily accuracy-recovery tests**. The speedup halves of the compound
rules are inherited from the pre-switch physics phase (the hybrid is identical to physics until
the switch, and the 65%/90% crossings happen at or before the switch), so they act as
**guard rails against switch-transient regressions** (BS-06 observed ~8 pp transient dips at
switching), NOT as independent evidence of speedup. Any write-up must not sell "keeps the
speedup" as a new finding.

## Hypotheses (pre-registered)

- **H-V (VGG-16/CIFAR-10, Hybrid-90):** final best accuracy gap to baseline ≤ 1 baseline std on
  all 3 seeds (best ≥ 93.7%), consistent with transfer of the recipe; guard rail: mean ep→90 ≤ 95.
  Secondary indicator (pre-registered): hybrid mean best > physics mean best (93.64%), with
  paired per-seed deltas (hybrid − physics) reported.
- **H-C (ResNet-18/CIFAR-100, Hybrid-74):** Hybrid-74 recovers ≥ half of the physics deficit:
  mean best ≥ 77.92% (baseline 78.77 − 0.85; pure physics was 77.07, deficit −1.70 pp);
  guard rail: early speedup to 65% ≥ 1.5× vs baseline (near-automatic pre-switch).

**Partial outcomes (pre-registered, thresholds immutable):** H-V with 2/3 seeds passing →
**PARTIAL**, not CONFIRMED; report per-seed values; thresholds do not move. Same for H-C
(mean-based: either passes or not; per-seed reported regardless).

**Note on n=3 and false negatives:** with baseline σ≈0.28 pp, the all-3-seeds rule has a
substantial false-negative rate even under perfect transfer; verdicts are evidence statements
at n=3, not significance claims.

## Design

**Arms** (200 ep, cosine 0.1→1e-4, wd 5e-4, bs 128, seeds 42/123/456; models/protocol identical
to the committed BS-03′/BS-04′ scripts — only the momentum rule differs). **One arm per kernel**
(measured BS-04′ run = ~5067 s ⇒ 6 runs = 8.4 h compute would breach the 9 h session cap with
zero output on timeout):

| Kernel | Arm | Switch rule | Est. |
|---|---|---|---|
| bs08-vgg-hybrid90 | Hybrid-90 | physics μ until test acc ≥ 90.0, then μ=0.9 (BS-06 recipe) | ~2.6 h |
| bs08-c100-hybrid74 | **Hybrid-74 (primary)** | physics μ until top-1 ≥ 74.0, then μ=0.9 | ~4.3 h |
| bs08-c100-hybrid70 | Hybrid-70 (secondary) | threshold 70.0 | ~4.3 h |
| bs08-c100-hybrid75 | Hybrid-75 (secondary) | threshold 75.0 | ~4.3 h |

Slots allow 2 concurrent: launch vgg-hybrid90 + c100-hybrid74 first (primary results);
hybrid70/75 follow as slots free. Secondary arms bracket 74 from both sides.

**Threshold rule (exact):** θ = (90 / 95.49) × 78.77 = 0.94251 × 78.77 = **74.24**, floored to
the integer **74.0** (rounding direction = earlier switch, the conservative side for the
accuracy-recovery claim). Both inputs are published BS-01/BS-04′ numbers; nothing about hybrid
behavior was consulted. Alternative convention considered: the paper's 95%-of-baseline milestone
(0.95 × 78.77 = 74.8) — we chose the C10-relative mapping because the recipe being transferred
is defined by its C10 switch point, not by the milestone metric; the Hybrid-75 secondary arm
covers the milestone-convention value anyway. Similarly disclosed: H-V bound 93.733 → 93.7
(0.03 pp looser).

**Expected switch timing (fixed BEFORE launch, from committed physics curves):** physics crosses
74.0% at epochs 127/136/129 (seeds 42/123/456) and 70.0% at ~104–119. So Hybrid-74 switches at
~2/3 of training (LR ≈ 0.027), leaving only 64–73 epochs of μ=0.9 refinement — a much narrower
window than BS-06's C10 switches (epochs 35–60). A plausible failure mode is therefore "switch
too late to recover accuracy"; that outcome would be reported as H-C FAILED with the switch-window
analysis, not reframed. GPU nondeterminism note: new kernels will not bit-reproduce the committed
physics curves, so realized switch epochs may shift by a few epochs vs the numbers above.

**Comparators:** committed BS-03′/BS-04′ baseline and physics arms (same seeds). **Internal
validity check (pre-registered):** each hybrid arm's PRE-switch curve must track the committed
same-seed physics curve within run-to-run noise (report mean |Δacc| over pre-switch epochs);
this evidences the shared protocol base. Environment (torch/cuda/GPU) is saved into each
result JSON for drift comparison.

**Test-trigger leakage (quantified defense):** the switch trigger reads one scalar (test top-1)
per epoch and makes a single monotone first-crossing decision (≤ log2(200) ≈ 7.6 bits); it
selects no model and alters no reported metric; the best-acc convention is identical across all
arms including the committed comparators (inherited from the published BS-06 recipe).
**Pre-registered robustness check:** at analysis time, recompute the switch epoch under
threshold ±0.5 pp from stored curves and report the per-seed shift. Paper wording committed to:
"accuracy-triggered switch evaluated on the test set, inherited from the published recipe; a
held-out-split trigger is a designated follow-up if required."

**Multiple comparisons (pre-registered reporting rule):** all C100 arms are reported regardless
of outcome; the primary (Hybrid-74) cannot be swapped post-hoc; if only a secondary arm passes,
H-C is reported FAILED and that arm is labeled exploratory/hypothesis-generating, requiring a
future confirmatory run — never promoted to a headline claim.

**Metrics:** best/final acc, full test-acc curve, per-epoch μ log, milestones (VGG {80,85,90,92,93};
C100 {40,50,55,60,65,70,72,74}), switch epoch (1-indexed crossing epoch; μ=0.9 applies from the
next epoch), ep→milestone (95% of per-seed committed baseline best, computed at analysis).

**Analysis:** `aggregate_bs08.py` (committed WITH this plan, verdict logic mechanical) — per-seed
tables, means±std (ddof=1), H-V/H-C verdicts per the rules above, internal-validity and
robustness checks. 1-indexed epochs throughout.

**Budget:** 2.6 + 3×4.3 ≈ 15.5 h across 4 kernels; weekly quota headroom ≈ 16 h. If quota runs
short, hybrid75 is the designated drop (secondary, farthest from the recipe definition).
