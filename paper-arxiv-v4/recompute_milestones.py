#!/usr/bin/env python3
"""Recompute every milestone in the paper from the committed per-epoch curves.

Run from anywhere: python3 recompute_milestones.py
Three definitions of "epochs to x%", all counted from 1:
  first  first epoch at or above x           (the only one used in versions 1-3)
  mean5  first epoch whose trailing 5-epoch mean is at or above x
  last   first epoch after which accuracy never falls below x again
Speedups are means of per-seed ratios to the baseline of the same experiment."""
import json, statistics as st
from pathlib import Path

X = Path(__file__).resolve().parent.parent / 'experiments'


def first(a, t): return next((i + 1 for i, v in enumerate(a) if v >= t), None)
def mean5(a, t): return next((i + 1 for i in range(4, len(a)) if st.mean(a[i - 4:i + 1]) >= t), None)
def last(a, t):
    below = [i for i, v in enumerate(a) if v < t]
    e = below[-1] + 2 if below else 1
    return e if e <= len(a) else None


METRICS = (('first', first), ('mean5', mean5), ('last', last))


def load():
    c10, hyb = {}, {}
    for s in (42, 789, 1337):
        for f in (X / f'bs01-multiseed/output_seed{s}/bs01_results').glob(f'bs01_seed_{s}_*_history.json'):
            arm = f.name.split(f'seed_{s}_')[1].replace('_history.json', '')
            c10.setdefault(arm, {})[s] = [e['test_acc'] for e in json.loads(f.read_text())]
    for s, p in ((123, 'output_seed123/bs01_seed_123.json'), (456, 'output_seed456/bs01_results/bs01_seed_456.json')):
        for arm, r in json.loads((X / 'bs01-multiseed' / p).read_text()).items():
            a = [e['test_acc'] for e in r['log']]
            if arm == 'Hybrid-90':
                hyb[s] = a
            else:
                key = arm.lower()
                c10.setdefault('1cycle' if '1cycle' in key else key, {})[s] = a
    for r in json.loads((X / 'bs06-hybrid-multiseed/bs06_results.json').read_text())['runs']:
        hyb[r['seed']] = r['test_acc']
    c10['hybrid90'] = hyb
    late = [json.loads(f.read_text())['runs'][0] for f in X.glob('bs09-clamp-ablation/output/bs09_step*.json')]
    c10['switch at 85'] = {r['seed']: r['test_acc'] for r in late}
    short = {'baseline': c10['baseline'], 'physics': c10['physics']}
    for r in json.loads((X / 'bs07-short-schedule/bs07_results.json').read_text())['runs']:
        short.setdefault(f"baseline T={r['schedule_T']}", {})[r['seed']] = r['test_acc']
    vgg, c100 = {}, {}
    for f in [*X.glob('bs03*/output_*/*.json'), *X.glob('bs08*/output_vgg/*.json')]:
        for r in json.loads(f.read_text())['runs']:
            vgg.setdefault(r['method'], {})[r['seed']] = r['test_acc']
    for f in [*X.glob('bs04*/output_*/*.json'), *X.glob('bs08*/output_c100*/*.json')]:
        for r in json.loads(f.read_text())['runs']:
            c100.setdefault(r['method'], {})[r['seed']] = r['test_acc']
    return c10, short, vgg, c100


def table(title, arms, target):
    print(f'\n{title}')
    for arm, d in arms.items():
        best = [max(a) for a in d.values()]
        cells = [f'best {st.mean(best):.2f}+-{st.stdev(best):.2f}']
        for name, f in METRICS:
            e = {s: f(a, target(s)) for s, a in d.items()}
            if None in e.values():
                cells.append(f'{name} missed on {sum(v is None for v in e.values())}/{len(e)}'); continue
            q = [f(arms['baseline'][s], target(s)) / e[s] for s in e if s in arms['baseline']]
            cells.append(f'{name} {st.mean(e.values()):.1f}+-{st.stdev(e.values()):.1f} (x{st.mean(q):.2f})')
        print(f'  {arm:16} n={len(d)}  ' + '  '.join(cells))


def main():
    c10, short, vgg, c100 = load()
    table('ResNet-18/CIFAR-10, 90%', c10, lambda s: 90)
    table('Short-schedule control, 90%', short, lambda s: 90)
    table('VGG-16/CIFAR-10, 90%', vgg, lambda s: 90)
    for q in (.95, .97, .98):
        table(f'ResNet-18/CIFAR-100, {q:.0%} of baseline best', c100, lambda s, q=q: q * max(c100['baseline'][s]))
    for t in (60, 65):
        table(f'ResNet-18/CIFAR-100, {t}%', {k: c100[k] for k in ('baseline', 'physics')}, lambda s, t=t: t)
    print('\nOriginal single-seed hybrid comparison (seed 42), 90%')
    for arm, r in json.loads((X / 'hybrid/hybrid_experiment_results.json').read_text()).items():
        a = [e['test_acc'] for e in r['log']]
        print(f'  {arm:42}', *(f'{n} {f(a, 90)}' for n, f in METRICS))
    print('\nTest accuracy after the Hybrid-90 switch')
    w = {'hybrid90': [], 'baseline': [], 'physics': []}
    for s, a in c10['hybrid90'].items():
        e = first(a, 90)
        for k in w:
            w[k].append(st.mean(c10[k][s][e:e + 20]))
    print('  mean over the 20 epochs after the first touch:', {k: round(st.mean(v), 1) for k, v in w.items()})
    drop = [a[first(a, 90) - 1] - a[first(a, 90)] for a in c10['hybrid90'].values()]
    print(f'  drop in the next epoch: {st.mean(drop):.1f} pp')
    j = [abs(a[e] - a[e - 1]) for a in c10['baseline'].values() for e in range(21, 100)]
    print(f'  baseline epoch-to-epoch change, epochs 21-100: mean {st.mean(j):.1f}, max {max(j):.1f} pp')


if __name__ == '__main__':
    main()
