"""Merge BS-02b parts, rank all 35 combos, compute exact p for the diagnostic pick."""
import json
from pathlib import Path

HERE = Path(__file__).parent
DIAG = 'conv1+layer2+layer3'

p0 = json.load(open(HERE / 'bs02b_part0.json'))
p1 = json.load(open(HERE / 'bs02b_part1.json'))
arms = {**p0['arms'], **p1['arms']}
assert len(arms) == 35, len(arms)

rows = sorted(arms.items(), key=lambda x: -x[1]['net'])
rank = next(i for i, (l, _) in enumerate(rows, 1) if l == DIAG)

lines = ["# BS-02b exhaustive ranking (all 35 combos of 3-of-7)\n",
         f"Baseline: acc {p0['acc_before']}%, {p0['errors_before']} errors. "
         f"Protocol: 30 ep surgery, physics mu, substring unfreeze.\n",
         "| # | Combo | Fixed | New | Net |", "|---|---|---|---|---|"]
for i, (l, a) in enumerate(rows, 1):
    tag = ' **(DIAG)**' if l == DIAG else ''
    lines.append(f"| {i} | {l}{tag} | {a['fixed']} | {a['new']} | {a['net']:+d} |")

with3 = [a['net'] for l, a in arms.items() if 'layer3' in l]
without3 = [a['net'] for l, a in arms.items() if 'layer3' not in l]
lines += ["",
          f"**Diagnostic pick rank: {rank}/35 → exact p = {rank}/35 = {rank/35:.3f}**",
          f"Replicate check: diag net here {arms[DIAG]['net']:+d} vs BS-02 +8.",
          f"layer3 combos mean net: {sum(with3)/len(with3):+.1f} (n={len(with3)}); "
          f"non-layer3: {sum(without3)/len(without3):+.1f} (n={len(without3)}).",
          "Bottom of table = layer4/fc-heavy combos → ranking predicts harm "
          "avoidance, not optimal selection."]

(HERE / 'bs02b_ranking.md').write_text("\n".join(lines) + "\n")
print("\n".join(lines[-5:]))
