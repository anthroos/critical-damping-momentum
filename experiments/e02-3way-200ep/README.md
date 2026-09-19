# E02 — three-way schedule comparison, 200 epochs, Kaggle

Recovered on 2026-09-19. This is the script that produced `results/results.json` at the
repository's paper-2 root — the 200-epoch, seed-42, three-arm run
(`baseline_cosine_const_mu`, `onecycle`, `physics_beta`) whose per-epoch curves back the
damping-regime discussion of Section 5. It had no committed source until now; only its output
JSON was in the repository.

| | |
|---|---|
| Source | local Kaggle kernel copy, `beta_experiment_kaggle.py` |
| File mtime | 2026-03-27 |
| SHA-256 | `d17ae7be39015a852e06038539f2ea6823fdcfa4ed7ddca72e71639feda897f8` |
| Config (L226) | `epochs=200, batch_size=128, lr_max=0.1, lr_min=1e-4, wd=5e-4, seed=42` |
| Self-declared runtime | ~3.5 h on a T4 |

Its output is `results/results.json` (three runs × 200 epochs of
`train_loss / train_acc / test_loss / test_acc`), which is committed and unchanged.
`results/results_30ep.json` is a different, shorter run and comes from
`experiments/e01-cpu/beta_scheduling_experiment.py`.

This script does **not** contain the Experiment-2 diagnostic pipeline (gradient attribution,
error taxonomy, surgical correction). That code — the source of Section 6's
"55 fixed / 49 new / net +6" and the `layer3, conv1, layer2` attribution — was not recovered
and is not in this repository. The closest surviving implementation of that pipeline is in
`experiments/exp3-ikfad/beta_experiment_v9_real.py`, which is a later kernel of the same
lineage but not the code that produced Section 6's numbers.
