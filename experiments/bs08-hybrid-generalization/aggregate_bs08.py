#!/usr/bin/env python3
"""BS-08 aggregation + MECHANICAL pre-registered verdicts (committed BEFORE launch).

Decision rules are code, not prose, so they cannot drift after the data arrives:
  H-V  CONFIRMED: all 3 VGG hybrid90 seeds best >= 93.7  AND mean ep->90 <= 95
       PARTIAL:   exactly 2 seeds pass the accuracy bound (thresholds immutable)
       FAILED:    otherwise
  H-C  CONFIRMED: C100 hybrid74 mean best >= 77.92 AND mean speedup to 65% vs
       committed baseline >= 1.5x;  FAILED otherwise (per-seed always reported)

Also: secondary indicator (VGG hybrid mean > physics mean 93.64), internal-validity
check (pre-switch curve vs committed physics curve), threshold +/-0.5pp robustness.
switch_epoch semantics: 1-indexed epoch that CROSSED the threshold; mu=0.9 applies
from switch_epoch+1 (matches BS-06).
"""
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).parent
EXP = HERE.parent
SEEDS = (42, 123, 456)

# Pre-registered constants (do not edit after launch)
HV_ACC_BOUND = 93.7
HV_EP90_MEAN_BOUND = 95.0
HV_SECONDARY_PHYSICS_MEAN = 93.64
HC_ACC_BOUND = 77.92
HC_EARLY_SPEEDUP_BOUND = 1.5
C100_BASELINE_BEST = {42: 78.89, 123: 79.03, 456: 78.40}


def load(pattern, seed, arm=None):
    # multi-kernel layout: same filename per seed in different output_* dirs (one arm each)
    for p in HERE.glob(f'output_*/{pattern}_seed{seed}.json'):
        d = json.loads(p.read_text())
        if arm is None or any(r['method'] == arm for r in d['runs']):
            if arm is None:
                return d
            return d
    raise FileNotFoundError(f'{pattern}_seed{seed}.json (arm={arm})')


def ep_to(curve, thr):
    return next((i + 1 for i, a in enumerate(curve) if a >= thr), None)


def committed(exp_dir, prefix, seed):
    d = json.loads((EXP / exp_dir / f'output_seed{seed}' / f'{prefix}_seed{seed}.json').read_text())
    return {r['method']: r for r in d['runs']}


def pre_switch_delta(hyb_curve, phys_curve, switch_epoch):
    n = min(switch_epoch or len(hyb_curve), len(phys_curve))
    return st.mean(abs(hyb_curve[i] - phys_curve[i]) for i in range(n))


def robustness(curve, thr):
    lo, hi = ep_to(curve, thr - 0.5), ep_to(curve, thr + 0.5)
    return (lo, hi)


def analyze_vgg():
    rows, bests, ep90s, deltas = [], [], [], []
    for s in SEEDS:
        d = load('bs08vgg', s)
        run = next(r for r in d['runs'] if r['method'] == 'hybrid90')
        comm = committed('bs03-vgg-schedule', 'bs03', s)
        bests.append(run['best_acc'])
        e90 = run['milestones'].get('90') or ep_to(run['test_acc'], 90)
        ep90s.append(e90)
        deltas.append(run['best_acc'] - comm['physics']['best_acc'])
        iv = pre_switch_delta(run['test_acc'], comm['physics']['test_acc'], run['switch_epoch'])
        rows.append((s, run['best_acc'], e90, run['switch_epoch'], iv,
                     robustness(run['test_acc'], run['switch_threshold'])))
    acc_pass = sum(1 for b in bests if b >= HV_ACC_BOUND)
    guard = st.mean(ep90s) <= HV_EP90_MEAN_BOUND
    verdict = ('CONFIRMED' if acc_pass == 3 and guard else
               'PARTIAL' if acc_pass == 2 else 'FAILED')
    return {
        'rows': rows, 'best_mean': st.mean(bests), 'best_std': st.stdev(bests),
        'ep90_mean': st.mean(ep90s), 'acc_seeds_passing': f'{acc_pass}/3',
        'guard_ep90_ok': guard, 'verdict': verdict,
        'secondary_beats_physics_mean': st.mean(bests) > HV_SECONDARY_PHYSICS_MEAN,
        'paired_delta_vs_physics': deltas,
    }


def analyze_c100(arm='hybrid74'):
    rows, bests, sp65 = [], [], []
    for s in SEEDS:
        try:
            d = load('bs08c100', s, arm=arm)
        except FileNotFoundError:
            return {'verdict': f'PENDING ({arm} not yet run)'}
        run = next((r for r in d['runs'] if r['method'] == arm), None)
        if run is None:
            return {'verdict': f'PENDING ({arm} not yet run)'}
        comm = committed('bs04-cifar100', 'bs04', s)
        bests.append(run['best_acc'])
        e65_h = run['milestones'].get('65') or ep_to(run['test_acc'], 65)
        e65_b = comm['baseline']['milestones']['65']
        sp65.append(e65_b / e65_h)
        thr_m = 0.95 * C100_BASELINE_BEST[s]
        iv = pre_switch_delta(run['test_acc'], comm['physics']['test_acc'], run['switch_epoch'])
        rows.append((s, run['best_acc'], run['switch_epoch'], e65_h, sp65[-1],
                     ep_to(run['test_acc'], thr_m), iv,
                     robustness(run['test_acc'], run['switch_threshold'])))
    ok_acc = st.mean(bests) >= HC_ACC_BOUND
    ok_guard = st.mean(sp65) >= HC_EARLY_SPEEDUP_BOUND
    verdict = 'CONFIRMED' if (ok_acc and ok_guard and arm == 'hybrid74') else \
              ('FAILED' if arm == 'hybrid74' else f'exploratory ({arm})')
    return {'arm': arm, 'rows': rows, 'best_mean': st.mean(bests),
            'best_std': st.stdev(bests), 'deficit_vs_baseline_mean': st.mean(bests) - 78.77,
            'speedup65_mean': st.mean(sp65), 'acc_ok': ok_acc, 'guard_ok': ok_guard,
            'verdict': verdict}


if __name__ == '__main__':
    out = {}
    try:
        out['H-V (VGG hybrid90)'] = analyze_vgg()
    except FileNotFoundError as e:
        out['H-V (VGG hybrid90)'] = {'verdict': f'PENDING ({e})'}
    for arm in ('hybrid74', 'hybrid70', 'hybrid75'):
        try:
            out[f'C100 {arm}'] = analyze_c100(arm)
        except FileNotFoundError as e:
            out[f'C100 {arm}'] = {'verdict': f'PENDING ({e})'}
    print(json.dumps(out, indent=1, default=str))
    (HERE / 'bs08_aggregated.json').write_text(json.dumps(out, indent=1, default=str))
