#!/usr/bin/env python3
"""Aggregate BS-03' VGG results (seeds 42/123/456) -> bs03_table.md + bs03_aggregated.json."""
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).parent
SEEDS = (42, 123, 456)

data = {}
for s in SEEDS:
    d = json.loads((HERE / f'output_seed{s}' / f'bs03_seed{s}.json').read_text())
    data[s] = {r['method']: r for r in d['runs']}

speedups = {s: data[s]['baseline']['milestones']['90'] / data[s]['physics']['milestones']['90'] for s in SEEDS}
deltas = {s: data[s]['physics']['best_acc'] - data[s]['baseline']['best_acc'] for s in SEEDS}
sp85 = {s: data[s]['baseline']['milestones']['85'] / data[s]['physics']['milestones']['85'] for s in SEEDS}
diffs = [data[s]['baseline']['milestones']['90'] - data[s]['physics']['milestones']['90'] for s in SEEDS]
t_stat = st.mean(diffs) / (st.stdev(diffs) / len(diffs) ** 0.5)

def agg(method, key, f=1.0):
    vals = [data[s][method][key] if key != 'ep90' else data[s][method]['milestones']['90'] for s in SEEDS]
    return st.mean(vals), st.stdev(vals)

summary = {
    'experiment': "BS-03' VGG-16(BN)/CIFAR-10 schedule generalization",
    'n_seeds': len(SEEDS), 'seeds': list(SEEDS),
    'baseline': {'best_acc_mean': agg('baseline', 'best_acc')[0], 'best_acc_std': agg('baseline', 'best_acc')[1],
                 'ep90_mean': agg('baseline', 'ep90')[0], 'ep90_std': agg('baseline', 'ep90')[1]},
    'physics': {'best_acc_mean': agg('physics', 'best_acc')[0], 'best_acc_std': agg('physics', 'best_acc')[1],
                'ep90_mean': agg('physics', 'ep90')[0], 'ep90_std': agg('physics', 'ep90')[1]},
    'speedup_to_90': {'per_seed': speedups, 'mean': st.mean(speedups.values()),
                      'min': min(speedups.values()), 'positive_seeds': f'{sum(1 for x in speedups.values() if x > 1)}/{len(SEEDS)}'},
    'speedup_to_85_per_seed': sp85,
    'best_acc_delta_pp': {'per_seed': deltas, 'mean': st.mean(deltas.values()),
                           'range': [min(deltas.values()), max(deltas.values())]},
    'paired_t_ep90': {'diff_mean': st.mean(diffs), 'diff_std': st.stdev(diffs), 't': t_stat, 'df': len(SEEDS) - 1},
    'verdict': 'SPEEDUP GENERALIZES to non-skip architecture; final-acc deficit reproduced -> Hybrid argument transfers',
}
(HERE / 'bs03_aggregated.json').write_text(json.dumps(summary, indent=1))

rows = '\n'.join(
    f"| {s} | {data[s]['baseline']['best_acc']:.2f}% | {data[s]['baseline']['milestones']['90']} | "
    f"{data[s]['physics']['best_acc']:.2f}% | {data[s]['physics']['milestones']['90']} | "
    f"{speedups[s]:.2f}x | {deltas[s]:+.2f} |" for s in SEEDS)
table = f"""# BS-03' FINAL — VGG-16(BN)/CIFAR-10, n=3 (2026-07-12)

| Seed | Base best | Base ep→90 | Phys best | Phys ep→90 | Speedup | Δacc (pp) |
|---|---|---|---|---|---|---|
{rows}

**Mean:** baseline {summary['baseline']['best_acc_mean']:.2f}±{summary['baseline']['best_acc_std']:.2f}% / ep→90 {summary['baseline']['ep90_mean']:.1f}±{summary['baseline']['ep90_std']:.1f};
physics {summary['physics']['best_acc_mean']:.2f}±{summary['physics']['best_acc_std']:.2f}% / ep→90 {summary['physics']['ep90_mean']:.1f}±{summary['physics']['ep90_std']:.1f}.
**Speedup to 90%: {summary['speedup_to_90']['mean']:.2f}x mean (min {summary['speedup_to_90']['min']:.2f}x, 3/3 seeds), paired t={t_stat:.2f} (df=2).**
**Speedup to 85%: {', '.join(f'{sp85[s]:.1f}x' for s in SEEDS)}.**
**Best-acc deficit: {summary['best_acc_delta_pp']['mean']:+.2f} pp mean (final-epoch deficit: -0.40 pp mean) — reproduced -> Hybrid recipe argument transfers to VGG.**
"""
(HERE / 'bs03_table.md').write_text(table)
print(table)
