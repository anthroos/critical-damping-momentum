# BS-01 seed 42 — recovered raw per-epoch histories

Recovered on 2026-09-19 from the local Kaggle download directory and committed here. These
files were produced by the original BS-01 seed-42 run (2026-04-07) but were never committed;
only `output_seed123/` was. Their absence meant that `experiments/figures/make_figures.py`,
which the paper cites as regenerating all three figures, could not run at all.

## Contents

| File | Bytes | SHA-256 (first 16) |
|---|---|---|
| `bs01_results/bs01_seed_42_baseline_history.json` | 19,819 | `f4d65afd0dd55428` |
| `bs01_results/bs01_seed_42_physics_history.json` | 19,814 | `d8396fd9f6f2262c` |
| `bs01_results/bs01_seed_42_1cycle_history.json` | 19,808 | `fd79427c0bdc5781` |
| `bs01_results/bs01_seed_42_nesterov_history.json` | 19,802 | `2485da08bdf089ee` |
| `bs01_results/bs01_seed_42_heavyball095_history.json` | 19,800 | `b7707d3388385229` |
| `bs01_results/bs01_seed_42_results.json` | 932 | `821694a9f01ab5b2` |
| `bs01_results/bs01_seed_42_plot.png` | 212,622 | — |

Each `*_history.json` is a 200-element list of
`{epoch, train_loss, train_acc, test_loss, test_acc}` — genuine per-epoch data, not an
aggregate summary.

## Verification of provenance

These are the files the paper was built from, confirmed two independent ways.

1. **Against the committed aggregate.** `bs01_seed_42_results.json` gives baseline
   `best_acc = 95.45`, `epoch_90 = 106`; `bs01_aggregated.json` records
   `raw["42"]["baseline"] = {best_acc: 95.45, milestones: {"90": 106}}`. All five arms match.

2. **Against the paper's Table `tab:regimes`.** With these files in place,
   `python3 experiments/figures/make_figures.py` runs to completion and prints

   ```
   Counts for tab:regimes (under / critical / over):
     baseline: 169 / 21 / 10
     1cycle:   175 / 25 / 0
     physics:   66 / 134 / 0
   ```

   which reproduces the published table exactly (169/21/10, 175/25/0, 66/134/0), and writes
   `fig_convergence.pdf`, `fig_momentum.pdf`, `fig_regimes.pdf` into `paper/`.

## Still missing

Per-epoch histories for seeds **456, 789 and 1337** were not retained anywhere on disk and
could not be recovered. For those three seeds the repository holds only the per-seed summary
values (best accuracy and milestone epochs) inside `bs01_aggregated.json`. Seed 123 has full
per-epoch data in `output_seed123/`. So BS-01 is: 2 of 5 seeds raw, 5 of 5 seeds summarised.
The paper's reproducibility statement is worded to say exactly this.
