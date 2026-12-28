#!/usr/bin/env python3
"""Aggregate BS-04' CIFAR-100 results (seeds 42/123/456) -> bs04_table.md + bs04_aggregated.json.

Derived milestone (defined in v3-campaign/PLAN.md): first epoch at which a method
reaches 95% of the BASELINE's final best top-1 accuracy (per seed).
Decision tree (EXECUTION_PLAN T4): derived-milestone speedup >= 1.3x on >= 2/3 seeds
-> "generalizes"; otherwise -> "dataset-scoped" (paper VARIANT-B).
"""
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).parent
SEEDS = (42, 123, 456)

data = {}
for s in SEEDS:
    d = json.loads((HERE / f'output_seed{s}' / f'bs04_seed{s}.json').read_text())
    data[s] = {r['method']: r for r in d['runs']}

def ep_to(curve, thr):
    return next((i + 1 for i, a in enumerate(curve) if a >= thr), None)

rows, m_speedups, deltas, sp60, sp65 = [], {}, {}, {}, {}
for s in SEEDS:
    b, p = data[s]['baseline'], data[s]['physics']
    thr = 0.95 * b['best_acc']
    eb, ep = ep_to(b['test_acc'], thr), ep_to(p['test_acc'], thr)
    m_speedups[s] = eb / ep
    deltas[s] = p['best_acc'] - b['best_acc']
    sp60[s] = b['milestones']['60'] / p['milestones']['60']
    sp65[s] = b['milestones']['65'] / p['milestones']['65']
    rows.append((s, b['best_acc'], eb, p['best_acc'], ep, m_speedups[s], deltas[s]))

positive = sum(1 for x in m_speedups.values() if x >= 1.3)
verdict = 'generalizes' if positive >= 2 else 'dataset-scoped (VARIANT-B)'

summary = {
    'experiment': "BS-04' ResNet-18/CIFAR-100 schedule generalization",
    'n_seeds': len(SEEDS), 'seeds': list(SEEDS),
    'milestone_def': 'first epoch reaching 95% of baseline final best acc (per seed)',
    'baseline_best': {s: data[s]['baseline']['best_acc'] for s in SEEDS},
    'physics_best': {s: data[s]['physics']['best_acc'] for s in SEEDS},
    'milestone_speedup': {'per_seed': m_speedups, 'mean': st.mean(m_speedups.values()),
                          'seeds_over_1.3x': f'{positive}/{len(SEEDS)}'},
    'early_speedup_to_60': sp60, 'early_speedup_to_65': sp65,
    'final_acc_delta_pp': {'per_seed': deltas, 'mean': st.mean(deltas.values())},
    'decision_tree_verdict': verdict,
}
(HERE / 'bs04_aggregated.json').write_text(json.dumps(summary, indent=1))

lines = '\n'.join(
    f"| {s} | {r[1]:.2f}% | {r[2]} | {r[3]:.2f}% | {r[4]} | {r[5]:.2f}x | {r[6]:+.2f} |"
    for s, *r0 in [(row[0], row) for row in rows] for r in [r0[0]])
table = f"""# BS-04' FINAL — ResNet-18/CIFAR-100, n=3 (2026-07-13)

Milestone = epochs to 95% of baseline final best (accuracy-matched).

| Seed | Base best | Base ep→m | Phys best | Phys ep→m | m-Speedup | Δacc (pp) |
|---|---|---|---|---|---|---|
{lines}

**Milestone speedup: {summary['milestone_speedup']['mean']:.2f}x mean; seeds with ≥1.3x: {summary['milestone_speedup']['seeds_over_1.3x']}.**
**Early speedup: →60% {', '.join(f'{sp60[s]:.1f}x' for s in SEEDS)}; →65% {', '.join(f'{sp65[s]:.1f}x' for s in SEEDS)}.**
**Final-acc deficit: {summary['final_acc_delta_pp']['mean']:+.2f} pp mean — larger than on CIFAR-10/VGG.**
**Decision tree → {verdict}.**
"""
(HERE / 'bs04_table.md').write_text(table)
print(table)
