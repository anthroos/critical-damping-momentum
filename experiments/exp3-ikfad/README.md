# Experiment 3 — Cross-optimizer invariance and diagnostic comparison (iKFAD / CD)

Backs Section 7 (`\label{sec:exp3}`) of `paper/paper.tex`: Tables `tab:phase1_v6`,
`tab:problem_layers_comparison` and `tab:diagnostic_comparison`.

## Provenance

`beta_experiment_v9_real.py` was **recovered from the original Kaggle kernel** on 2026-09-19.
It was never committed to this repository before that date; it survived only as a local copy of
the pushed kernel source. It is committed here **byte-identical to the file that was run** —
nothing was corrected, reformatted or re-attributed, so that it remains usable as evidence of
what was executed. See "Known defects in this file" below for what is wrong with it.

| | |
|---|---|
| Kaggle kernel | `johnpasichnyk/beta-scheduling-cifar10` (private), `gpu_t4x2` |
| Launched | 2026-03-27 |
| File mtime | 2026-03-28 |
| SHA-256 | `339d218a3d2afde654da8829e19e0b05ac15be03a244357a68f493fbf44f095f` |
| Size | 46,970 bytes |
| Self-declared runtime | ~7–8 h on a P100 |

Three local copies existed (`kaggle_beta_kernel/beta_experiment_v9_real.py`,
`kaggle_beta_kernel/beta_experiment.py`, `kaggle_beta_v2/beta_experiment.py`); all three are
byte-identical, and this is that file. `kernel-metadata.json` is the Kaggle push manifest
that accompanied it.

## Run artifacts were not retained

**No per-run outputs from this experiment survive.** The results archive
(`beta_results_gpu.zip`) is a 22-byte empty zip; there are no checkpoints
(`model_baseline.pt`, `model_ikfad.pt`, `model_cd.pt`), no per-epoch histories, and no ξ dumps.
The numbers in Section 7 are reported as tabulated from the kernel's stdout and cannot be
recomputed from committed data. Re-running this script regenerates them from scratch (~8 GPU-h)
but would not reproduce the published figures bit-for-bit, and would surface the defects below.

This experiment therefore **does not** fall under the repository's raw-data policy, and the
paper's reproducibility statement says so explicitly.

## What the script contains

- `iKFAD` (L123–186) and `CubicDampingSGD` (L191–240) — the two Karoni et al. arms, reimplemented.
- `train_standard` / `train_ikfad` / `train_cd` / `train_adam` — the five Phase-1 training arms.
- `gradient_attribution_per_layer` (L531) — the Method A diagnostic.
- `surgical_retrain` (L552) and `surgical_retrain_per_param` (L606) — Methods A/B and C/D.
- Phases 1–5 driver (L672 onward): train 5 models → error analysis → diagnostic comparison →
  surgical correction → final table.

Shared config (L674–677): `epochs=200, batch_size=128, lr_max=0.1, lr_min=1e-4,
weight_decay=5e-4, seed=42`, cosine LR.

## Known defects in this file

Recorded here rather than fixed in the source, because the source is an artifact of a run
that produced published numbers.

1. **Author misattribution.** The file attributes arXiv 2602.00334 to "Yang et al." throughout
   (header, comments, plot labels). The correct author list is Karoni, Rajpal, Leimkuhler,
   Stoltz. The paper uses the correct attribution; the kernel does not. This also indicates the
   optimizers were implemented from a summary rather than from the paper.

2. **The CD arm is not cubic damping.** It runs at `cubic_c = 0.1` on a velocity buffer that
   already has the learning rate applied. Mapped into the Karoni et al. parameterization
   (`v = δt·p`, `η = δt²`, so `c = c_impl·η·δt`) this is `c ≈ 3×10⁻³`, against their tuned
   `c = 5.68×10⁴` for ResNet-18/CIFAR-10 — roughly seven orders of magnitude apart. At that
   setting the cubic term is below `float32` resolution and the update is numerically identical
   to momentum SGD. The CD row of `tab:phase1_v6` is a second momentum-SGD baseline, not an
   evaluation of cubic damping, and the paper now states this.

3. **Mixed momentum conventions.** Baseline and Physics use `torch.optim.SGD`
   (`x ← x − η(μb + ∇f)`); iKFAD and CD use the classical form (`v ← μv − η∇f`, `x ← x + v`).
   These are equivalent at a constant learning rate but not under a cosine schedule. This, not
   cubic damping, accounts for the CD arm's 0.11 pp margin over the baseline.

4. **iKFAD is untuned but in regime.** `ρ = 1.0`, `α = 0.1` here map to `ρ ≈ 31.6`,
   `α ≈ 0.032`, whose product fixes the stationary friction `ξ* = [p]²/(ρα)` at about 1.00
   against their tuned 0.75. The arm holds `μ = 0.9` fixed while the learning rate decays, so
   the implied `γ` drifts rather than obeying their `μ = 1 − γ√δt` coupling.

Full derivations: `spike_B2_karoni_hyperparams.md` in the proj-036 project notes.
