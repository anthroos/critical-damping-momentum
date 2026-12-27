#!/usr/bin/env python3
"""BS-14 mechanical verdicts (committed with PLAN.md, before launch).
Usage: python3 aggregate_bs14.py [results_dir]   (default: ./output)"""
import json, math, sys, statistics as st
from pathlib import Path

HERE = Path(__file__).parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'output'
SEEDS, ARMS = (42, 123, 456, 789, 1337), ('baseline', 'physics', 'elrmatch', 'lowlr')
T90 = {2: 6.314, 3: 2.920, 4: 2.353, 5: 2.132}   # two-sided 90% t quantile by n
TH, W, RATIO_BAND, ACC_BAND = 90.0, 5, 1.25, 0.20


def e_primary(a):
    """First epoch (1-indexed) whose trailing 5-epoch mean is >= 90%."""
    return next((i + 1 for i in range(W - 1, len(a)) if st.mean(a[i - W + 1:i + 1]) >= TH), None)
def e_first(a): return next((i + 1 for i, v in enumerate(a) if v >= TH), None)
def e_sustained(a):
    below = [i for i, v in enumerate(a) if v < TH]
    e = (below[-1] + 2) if below else 1
    return e if e <= len(a) else None


def ci(x):
    m = st.mean(x)
    h = T90[len(x)] * st.stdev(x) / math.sqrt(len(x)) if len(x) > 1 else float('nan')
    return m, m - h, m + h


def ratio(runs, slow, fast, metric):
    """Geometric-mean paired ratio epochs(slow)/epochs(fast): >1 means `fast` is faster."""
    pairs = [(metric(runs[slow, s]['val_acc']), metric(runs[fast, s]['val_acc'])) for s in SEEDS
             if (slow, s) in runs and (fast, s) in runs]
    if len(pairs) < 2 or any(None in p for p in pairs):
        return None
    m, lo, hi = ci([math.log(a / b) for a, b in pairs])
    return {'n': len(pairs), 'per_seed': [round(a / b, 3) for a, b in pairs],
            'gm': round(math.exp(m), 3), 'ci90': [round(math.exp(lo), 3), round(math.exp(hi), 3)]}


def acc_delta(runs, a, b):
    d = [st.mean(runs[a, s]['test_acc'][-5:]) - st.mean(runs[b, s]['test_acc'][-5:]) for s in SEEDS
         if (a, s) in runs and (b, s) in runs]
    if len(d) < 2:
        return None
    m, lo, hi = ci(d)
    return {'n': len(d), 'per_seed': [round(x, 3) for x in d], 'mean': round(m, 3), 'ci90': [round(lo, 3), round(hi, 3)]}


def verdict_ratio(r):
    """Is `fast` (physics) distinguishable from its effective-LR control?"""
    if r is None or r['n'] < 5: return 'WITHHELD (incomplete)'
    lo, hi = r['ci90']
    if lo >= 1 / RATIO_BAND and hi <= RATIO_BAND: return 'EXPLAINED BY EFFECTIVE LR'
    if lo > 1 and r['gm'] >= RATIO_BAND: return 'MOMENTUM-SPECIFIC SPEEDUP'
    if hi < 1 and r['gm'] <= 1 / RATIO_BAND: return 'CONTROL FASTER THAN PHYSICS'
    return 'INCONCLUSIVE'


def verdict_acc(d):
    if d is None or d['n'] < 5: return 'WITHHELD (incomplete)'
    lo, hi = d['ci90']
    if lo >= -ACC_BAND and hi <= ACC_BAND: return 'EQUIVALENT WITHIN 0.20pp'
    if lo > 0: return 'HIGHER'
    if hi < 0: return 'LOWER'
    return 'INCONCLUSIVE'


def main():
    runs = {}
    for f in sorted(SRC.rglob('bs14_*_seed*.json')):
        d = json.loads(f.read_text())
        if d.get('smoke') or d['status'] != 'complete' or len(d['val_acc']) != 200:
            print('SKIPPED', f.name, d['status']); continue
        runs[d['arm'], d['seed']] = d
    print(f"{len(runs)}/20 runs")
    out = {'n_runs': len(runs), 'arms': {}}
    for a in ARMS:
        R = [runs[a, s] for s in SEEDS if (a, s) in runs]
        if not R: continue
        mean = lambda xs: round(st.mean(xs), 2) if None not in xs else None
        out['arms'][a] = {'n': len(R),
            'epochs_to_90_primary': mean([e_primary(r['val_acc']) for r in R]),
            'epochs_to_90_first_touch': mean([e_first(r['val_acc']) for r in R]),
            'epochs_to_90_sustained': mean([e_sustained(r['val_acc']) for r in R]),
            'mean_val_acc_ep1_100': mean([st.mean(r['val_acc'][:100]) for r in R]),
            'final_test_last5': mean([st.mean(r['test_acc'][-5:]) for r in R]),
            'best_test_for_reference_only': mean([max(r['test_acc']) for r in R])}
    q1 = ratio(runs, 'baseline', 'physics', e_primary)
    q2 = ratio(runs, 'elrmatch', 'physics', e_primary)
    q1v = ('WITHHELD (incomplete)' if q1 is None or q1['n'] < 5 else 'CONFIRMED' if q1['ci90'][0] > 1 else 'NOT CONFIRMED')
    out['Q1_physics_vs_baseline_speed'] = {**(q1 or {}), 'verdict': q1v}
    out['Q2_physics_vs_elrmatch_speed'] = {**(q2 or {}), 'verdict': verdict_ratio(q2)}
    d = acc_delta(runs, 'physics', 'elrmatch')
    out['Q2b_physics_minus_elrmatch_final_acc'] = {**(d or {}), 'verdict': verdict_acc(d)}
    if q1 and q2 and q1['gm'] > 1:
        out['share_of_log_speedup_explained'] = round(1 - math.log(q2['gm']) / math.log(q1['gm']), 3)
    out['exploratory'] = {
        'lowlr_vs_baseline_speed': ratio(runs, 'baseline', 'lowlr', e_primary),
        'elrmatch_vs_baseline_speed': ratio(runs, 'baseline', 'elrmatch', e_primary),
        'first_touch_physics_vs_baseline': ratio(runs, 'baseline', 'physics', e_first),
        'sustained_physics_vs_baseline': ratio(runs, 'baseline', 'physics', e_sustained),
        'sustained_physics_vs_elrmatch': ratio(runs, 'elrmatch', 'physics', e_sustained),
        'physics_minus_baseline_final_acc': acc_delta(runs, 'physics', 'baseline'),
        'lowlr_minus_baseline_final_acc': acc_delta(runs, 'lowlr', 'baseline'),
        'elrmatch_minus_baseline_final_acc': acc_delta(runs, 'elrmatch', 'baseline')}
    print(json.dumps(out, indent=1))
    if len(sys.argv) == 1:
        (HERE / 'bs14_aggregated.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
