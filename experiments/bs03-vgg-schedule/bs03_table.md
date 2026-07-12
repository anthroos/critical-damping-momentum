# BS-03' FINAL — VGG-16(BN)/CIFAR-10, n=3 (2026-07-12)

| Seed | Base best | Base ep→90 | Phys best | Phys ep→90 | Speedup | Δacc (pp) |
|---|---|---|---|---|---|---|
| 42 | 93.74% | 134 | 93.67% | 70 | 1.91x | -0.07 |
| 123 | 94.30% | 133 | 93.69% | 74 | 1.80x | -0.61 |
| 456 | 94.00% | 119 | 93.56% | 83 | 1.43x | -0.44 |

**Mean:** baseline 94.01±0.28% / ep→90 128.7±8.4;
physics 93.64±0.07% / ep→90 75.7±6.7.
**Speedup to 90%: 1.72x mean (min 1.43x, 3/3 seeds), paired t=6.15 (df=2).**
**Speedup to 85%: 4.9x, 2.9x, 2.7x.**
**Best-acc deficit: -0.37 pp mean (final-epoch deficit: -0.40 pp mean) — reproduced -> Hybrid recipe argument transfers to VGG.**
