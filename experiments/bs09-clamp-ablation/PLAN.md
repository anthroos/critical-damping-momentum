# BS-09 — Clamp Ablation: is the speedup the formula or just "constant low momentum + a switch"?

**Status:** PRE-REGISTERED 2026-07-13 (commit hash added pre-launch by follow-up commit)
**Pre-registration commit:** anthroos/research@71001749e7e48e38cf8538812651aea49535fdf5 (merged BEFORE kernel launch)

**Motivation:** independent review of arXiv v3 identified the sharpest remaining attack:
during epochs 1–84 the physics schedule is clamped at μ=0.5, and the headline 90% crossing
happens INSIDE that window (ep ~41–56 across seeds). So the ep→90 speedup is produced by the
clamped phase, and the formula's distinctive content beyond "μ=0.5 early" is (a) the principled
value of the constant (exact discrete optimum ≈0.4675), (b) the release epoch, and (c) the
post-release rising trajectory μc(t): 0.5→0.98. BS-09 isolates (c) — the only part not already
determined by the clamp.

## Structure of the argument (fixed before data)

By construction, an arm that is constant μ=0.5 during the clamp window has a trajectory
distributionally identical to physics until epoch 84; its ep→90 therefore matches physics up to
run noise. **This is an expected-by-construction check, NOT a finding** — we pre-commit to
reporting it as such. The informative endpoint is the TAIL: final best accuracy under
post-release μ=0.9 (step) vs the rising μc(t) curve (physics).

## Arm

**step-0.5→0.9** (single new arm, seeds 42/123/456, ResNet-18/CIFAR-10, protocol byte-matched to
BS-01 gen-B: cosine denominator EPOCHS−1, BS-01 normalization stats (0.2470, 0.2435, 0.2616),
test batch 100, cudnn.benchmark):
μ = 0.5 while 1−2√α(t) ≤ 0.5 (i.e., while the physics clamp would bind; releases after epoch 84
under this schedule — computed from the formula at runtime, no hardcoded epoch), then μ = 0.9
for the remainder. The switch epoch is logged.

**Comparators (committed BS-01 gen-A/B, matched seeds 42/123/456):**
- physics best acc: 95.04 / 94.78 / 94.90 → matched mean **94.907**
- baseline best acc: 95.45 / 95.51 / 95.56 → matched mean **95.507**
- ep→90 physics: 51 / 42 / 45

## Primary endpoint and interpretation (pre-registered; revised per design review)

**Primary endpoint: mean of PAIRED per-seed deltas** Δ_s = step_best(s) − physics_best_committed(s),
s ∈ {42:95.04, 123:94.78, 456:94.90}; sign consistency across seeds reported. The 90% CI for the
mean paired delta (t, df=2) is reported alongside every verdict.

Equivalence band ±0.20 pp. Scale disclosure: this is ~1.5× the matched-3-seed physics σ (0.130)
and ~2× the SE of a 3-seed mean (~0.075–0.11); chosen a priori as the smallest tail effect we
would act on editorially. **At n=3 the A/B boundary has ~50% misclassification at a true
|Δ|=0.20 — verdicts are evidence statements, not significance claims, and formal equivalence
(TOST) is unattainable at this n by design.**

- **Outcome A (mean Δ ≥ +0.20, all seeds same sign or within band):** the jump-to-0.9 tail beats
  curve-following-to-0.98. Committed wording: "jump-to-0.9 outperforms the μc(t) curve ending at
  0.98; this experiment CANNOT separate trajectory shape from terminal momentum (0.9 vs 0.98) —
  the designated step-0.5→0.98 follow-up arm isolates that." Even under A, the step arm is NOT a
  zero-tuned alternative: it carries two constants (0.5 floor, 0.9 target) and its release epoch
  is itself formula-derived — this goes into the paper verbatim to prevent post-hoc spin in
  either direction.
- **Outcome B (|mean Δ| < 0.20):** indistinguishable at this n (NOT "tail insensitive" — the
  design is underpowered for that claim); CI reported.
- **Outcome C (mean Δ ≤ −0.20):** the rising μc(t) trajectory helps the tail; formula content
  defended beyond the clamp.
- **INCONCLUSIVE (pre-registered dispersion guard):** per-seed deltas fall on both sides OUTSIDE
  the band, or max−min spread > 0.40 (2× band) → declared underpowered/inconclusive, no letter
  verdict.

**Contemporaneous physics anchor (pre-registered drift gate):** the kernel also re-runs the
committed physics schedule on seed 42 in the same session/environment.
Gate: |anchor best − 95.04| > 0.15 pp → the A/B/C verdict is WITHHELD pending a full 3-seed
re-anchor (environment drift would otherwise be able to manufacture Outcome C, the one that
defends the paper). If the gate passes, the frozen per-seed comparators are used as planned.

Guard (expected-by-construction, reported not headlined): step ep→90 within 26–71
(plan range 41–56 ±15; the aggregator uses exactly 26–71); release epoch logged (expected 85,
first 1-indexed epoch with 1−2√α > 0.5 under the BS-01 cosine).

Secondary (exploratory, no verdict): step best vs baseline matched mean 95.507.

**Designated follow-ups (committed, post-quota-reset):** (1) step-0.5→0.98 arm — isolates
trajectory shape from terminal momentum (the confound in Outcome A); (2) const-0.5-for-200 arm —
does the late rise matter at all; (3) wrong-release-epoch arm (switch at ~42 or ~126) — tests the
formula-derived release point, which no current arm probes. Dropped this week for quota
(headroom ~5.5 h; BS-09 with anchor = 3.45 h).

**Test-trigger note:** the step arm's switch is triggered by the LR schedule (a-priori function),
NOT by test accuracy — strictly less leakage surface than the published Hybrid-90 recipe.

**Multiple comparisons:** single new arm, single primary endpoint (S vs P), thresholds immutable;
partial/per-seed values reported regardless.

**Analysis:** `aggregate_bs09.py` (committed WITH this plan; verdict logic mechanical).
Internal-validity check: step pre-release curve vs committed physics curve (mean |Δacc|,
epochs 1–84) — evidences the shared protocol base under GPU nondeterminism.

**Budget:** 4 runs (3 step + 1 physics anchor) × ~0.85 h ≈ 3.45 h, one kernel (fits 9 h cap). Launch into the first slot
freed by the BS-08 secondary arms.
