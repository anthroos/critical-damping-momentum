#!/usr/bin/env python3
"""Regenerate the three paper figures from committed raw data (BS-01 gen-B, seed 42).

Fixes vs the March ad-hoc figures:
- fig_regimes: rows match their labels (Physics/Baseline were swapped); classification
  uses the APPLIED (clamped) momentum with the paper's |mu - mu_c| <= 0.05 rule --
  the same rule as tab:regimes; legend outside the axes.
- fig_momentum: legend outside the axes (was hiding the physics clamp-detach region).
- fig_convergence: title notes single seed (42).

Counts printed at the end are the source of truth for tab:regimes.
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
BS01 = HERE.parent / 'bs01-multiseed' / 'output_seed42' / 'bs01_results'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / 'paper'
EPOCHS = 200


def curve(method):
    hist = json.loads((BS01 / f'bs01_seed_42_{method}_history.json').read_text())
    return hist['test_acc'] if isinstance(hist, dict) else [e['test_acc'] for e in hist]


def alpha(e):  # 1-indexed epoch, cosine as in bs01_multiseed.py (denominator EPOCHS-1)
    return 1e-4 + 0.5 * (0.1 - 1e-4) * (1 + math.cos(math.pi * (e - 1) / (EPOCHS - 1)))


def mu_c(a):
    return 1 - 2 * math.sqrt(a)


def mu_physics(e):
    return max(0.5, min(0.99, mu_c(alpha(e))))


def mu_1cycle(e1):  # V-shape per bs01_multiseed.py onecycle_momentum (0-indexed e)
    e = e1 - 1
    half = EPOCHS // 2
    if e < half:
        return 0.95 - 0.10 * e / (half - 1)
    return 0.85 + 0.10 * (e - half) / (half - 1)


METHOD_MU = {
    'baseline': lambda e: 0.9,
    '1cycle': mu_1cycle,
    'physics': mu_physics,
}
LABELS = {'baseline': 'Baseline ($\\mu=0.9$)', '1cycle': 'Cyclical momentum', 'physics': 'Physics'}
COLORS = {'baseline': '#7f7f7f', '1cycle': '#1f77b4', 'physics': '#2ca02c'}


def classify(mu_fn):
    out = []
    for e in range(1, EPOCHS + 1):
        d = mu_fn(e) - mu_c(alpha(e))
        out.append('critical' if abs(d) <= 0.05 else ('under' if d > 0.05 else 'over'))
    return out


# ---- fig_convergence -------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
for m in ('baseline', 'physics', '1cycle'):
    ax.plot(range(1, EPOCHS + 1), curve(m), label=LABELS[m], color=COLORS[m], lw=1.5)
ax.axhline(90, color='k', ls=':', lw=0.8)
ax.text(197, 90.4, '90%', fontsize=8, ha='right')
ax.set_xlabel('Epoch')
ax.set_ylabel('Test accuracy (%)')
ax.set_ylim(30, 97)
ax.set_title('Convergence, ResNet-18/CIFAR-10 (seed 42)')
ax.legend(loc='lower right', fontsize=9)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / 'fig_convergence.pdf')
plt.close(fig)

# ---- fig_momentum ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
xs = list(range(1, EPOCHS + 1))
ax.plot(xs, [mu_c(alpha(e)) for e in xs], 'k--', lw=1.2, label='$\\mu_c = 1-2\\sqrt{\\alpha}$ (unclamped)')
for m in ('baseline', '1cycle', 'physics'):
    ax.plot(xs, [METHOD_MU[m](e) for e in xs], label=LABELS[m] + (' (applied)' if m == 'physics' else ''),
            color=COLORS[m], lw=1.6)
ax.set_xlabel('Epoch')
ax.set_ylabel('Momentum $\\mu$')
ax.set_ylim(0.3, 1.02)
ax.set_title('Momentum trajectories under the 200-epoch cosine LR schedule')
ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=9, frameon=False)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / 'fig_momentum.pdf', bbox_inches='tight')
plt.close(fig)

# ---- fig_regimes -----------------------------------------------------------
REG_COLOR = {'under': '#d62728', 'critical': '#2ca02c', 'over': '#1f77b4'}
rows = ['physics', '1cycle', 'baseline']  # bottom to top
fig, ax = plt.subplots(figsize=(7, 2.6))
counts = {}
for yi, m in enumerate(rows):
    regs = classify(METHOD_MU[m])
    counts[m] = {r: regs.count(r) for r in ('under', 'critical', 'over')}
    for e, r in enumerate(regs, start=1):
        ax.barh(yi, 1, left=e - 1, height=0.6, color=REG_COLOR[r], edgecolor='none')
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([LABELS[m].split(' (')[0] for m in rows])
ax.set_xlabel('Epoch')
ax.set_xlim(0, EPOCHS)
ax.set_title('Damping regime per epoch (applied momentum, $|\\mu-\\mu_c|\\leq 0.05$ critical band)')
handles = [plt.Rectangle((0, 0), 1, 1, color=REG_COLOR[r]) for r in ('under', 'critical', 'over')]
ax.legend(handles, ['Underdamped', 'Critical', 'Overdamped'],
          loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=9, frameon=False)
fig.tight_layout()
fig.savefig(OUT / 'fig_regimes.pdf', bbox_inches='tight')
plt.close(fig)

print('Counts for tab:regimes (under / critical / over):')
for m in ('baseline', '1cycle', 'physics'):
    c = counts.get(m) or {r: classify(METHOD_MU[m]).count(r) for r in ('under', 'critical', 'over')}
    print(f"  {m}: {c['under']} / {c['critical']} / {c['over']}")
print('Figures written to', OUT)
