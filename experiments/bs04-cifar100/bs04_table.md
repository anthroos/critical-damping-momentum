# BS-04' FINAL — ResNet-18/CIFAR-100, n=3 (2026-07-13)

Milestone = epochs to 95% of baseline final best (accuracy-matched).

| Seed | Base best | Base ep→m | Phys best | Phys ep→m | m-Speedup | Δacc (pp) |
|---|---|---|---|---|---|---|
| 42 | 78.89% | 152 | 77.12% | 134 | 1.13x | -1.77 |
| 123 | 79.03% | 154 | 77.00% | 138 | 1.12x | -2.03 |
| 456 | 78.40% | 152 | 77.09% | 131 | 1.16x | -1.31 |

**Milestone speedup: 1.14x mean; seeds with ≥1.3x: 0/3.**
**Early speedup: →60% 2.2x, 2.6x, 2.9x; →65% 2.3x, 3.9x, 2.4x.**
**Final-acc deficit: -1.70 pp mean — larger than on CIFAR-10/VGG.**
**Decision tree → dataset-scoped (VARIANT-B).**
