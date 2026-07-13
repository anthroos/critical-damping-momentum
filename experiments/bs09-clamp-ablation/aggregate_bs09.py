#!/usr/bin/env python3
"""BS-09 aggregation + MECHANICAL pre-registered verdict (v2, per design review; pre-launch).

Primary endpoint: mean of PAIRED per-seed deltas D_s = step_best(s) - physics_committed(s),
with 90% CI (t, df=2) and sign consistency. Band +/-0.20 pp.
Drift gate FIRST: |physics_anchor(seed42) best - 95.04| > 0.15 -> verdict WITHHELD.
Dispersion guard: per-seed deltas on both sides OUTSIDE the band, or spread > 0.40
-> INCONCLUSIVE (no letter verdict).
Note: committed gen-B raw milestone fields are 0-indexed; the constants below and this
script use the 1-indexed convention (recomputed from curves), matching the paper.
"""
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).parent
SEEDS = (42, 123, 456)

PHYSICS_COMMITTED = {42: 95.04, 123: 94.78, 456: 94.90}   # best acc, BS-01 matched seeds
BASELINE_MATCHED_MEAN = 95.507
BAND = 0.20
DRIFT_GATE = 0.15
ANCHOR_REF = 95.04
T90_DF2 = 2.92  # t(0.95, df=2) for 90% CI


def load(arm, seed):
    p = HERE / 'output' / f'bs09_{arm}_seed{seed}.json'
    return json.loads(p.read_text())['runs'][0]


if __name__ == '__main__':
    out = {}
    # 1) Drift gate
    try:
        anchor = load('physics_anchor', 42)
        drift = anchor['best_acc'] - ANCHOR_REF
        out['anchor'] = {'best': anchor['best_acc'], 'drift_vs_committed': round(drift, 3),
                         'gate_passed': abs(drift) <= DRIFT_GATE}
    except FileNotFoundError:
        out['anchor'] = {'gate_passed': None, 'note': 'anchor run missing'}

    # 2) Paired deltas
    rows, deltas = [], []
    for s in SEEDS:
        r = load('step05to09', s)
        d = r['best_acc'] - PHYSICS_COMMITTED[s]
        deltas.append(d)
        ep90 = r['milestones'].get('90')
        rows.append({'seed': s, 'best': r['best_acc'], 'delta_vs_physics': round(d, 3),
                     'ep90': ep90, 'release_epoch': r['release_epoch']})
    mean_d = st.mean(deltas)
    sd = st.stdev(deltas)
    ci_half = T90_DF2 * sd / (3 ** 0.5)
    spread = max(deltas) - min(deltas)
    signs_outside = {('pos' if d > BAND else 'neg') for d in deltas if abs(d) > BAND}

    # 3) Mechanical verdict
    if out['anchor'].get('gate_passed') is False:
        verdict = 'WITHHELD (drift gate failed — full 3-seed re-anchor required before any letter verdict)'
    elif out['anchor'].get('gate_passed') is None:
        verdict = 'PENDING (anchor missing)'
    elif len(signs_outside) == 2 or spread > 2 * BAND:
        verdict = 'INCONCLUSIVE (dispersion guard: seeds straddle the band or spread > 0.40)'
    elif mean_d >= BAND:
        verdict = ('A: jump-to-0.9 outperforms the mu_c(t) curve ending at 0.98 — CANNOT separate '
                   'trajectory shape from terminal momentum (0.9 vs 0.98); step arm is NOT zero-tuned '
                   '(0.5 floor + 0.9 target constants; release epoch is formula-derived)')
    elif mean_d <= -BAND:
        verdict = 'C: rising mu_c(t) trajectory helps the tail — formula content defended beyond the clamp'
    else:
        verdict = 'B: indistinguishable at n=3 (underpowered for a tail-insensitivity claim); see CI'

    out.update({
        'rows': rows,
        'mean_paired_delta': round(mean_d, 3),
        'ci90_half_width': round(ci_half, 3),
        'ci90': [round(mean_d - ci_half, 3), round(mean_d + ci_half, 3)],
        'sign_consistency': [('+' if d > 0 else '-') for d in deltas],
        'spread': round(spread, 3),
        'ep90_guard_ok': all(r['ep90'] is not None and 26 <= r['ep90'] <= 71 for r in rows),
        'delta_vs_baseline_matched_mean': round(st.mean(r['best'] for r in rows) - BASELINE_MATCHED_MEAN, 3),
        'verdict': verdict,
    })
    print(json.dumps(out, indent=1))
    (HERE / 'bs09_aggregated.json').write_text(json.dumps(out, indent=1))
