# BS-02b exhaustive ranking (all 35 combos of 3-of-7)

Baseline: acc 95.47%, 453 errors. Protocol: 30 ep surgery, physics mu, substring unfreeze.

| # | Combo | Fixed | New | Net |
|---|---|---|---|---|
| 1 | conv1+bn1+layer3 | 58 | 40 | +18 |
| 2 | bn1+layer3+layer4 | 66 | 51 | +15 |
| 3 | conv1+bn1+layer2 | 52 | 38 | +14 |
| 4 | bn1+layer3+fc | 50 | 37 | +13 |
| 5 | layer2+layer3+fc | 60 | 47 | +13 |
| 6 | layer1+layer2+layer3 | 61 | 50 | +11 |
| 7 | conv1+layer2+fc | 49 | 40 | +9 |
| 8 | bn1+layer2+layer3 | 59 | 50 | +9 |
| 9 | conv1+layer1+layer4 | 46 | 38 | +8 |
| 10 | layer1+layer2+fc | 39 | 31 | +8 |
| 11 | conv1+layer2+layer3 **(DIAG)** | 66 | 59 | +7 |
| 12 | layer3+layer4+fc | 54 | 47 | +7 |
| 13 | layer1+layer3+fc | 47 | 41 | +6 |
| 14 | bn1+layer1+layer3 | 49 | 44 | +5 |
| 15 | bn1+layer1+fc | 36 | 31 | +5 |
| 16 | conv1+layer2+layer4 | 52 | 50 | +2 |
| 17 | conv1+layer3+fc | 50 | 48 | +2 |
| 18 | layer1+layer2+layer4 | 46 | 44 | +2 |
| 19 | conv1+layer4+fc | 49 | 48 | +1 |
| 20 | bn1+layer2+layer4 | 39 | 38 | +1 |
| 21 | conv1+layer1+layer2 | 45 | 45 | +0 |
| 22 | conv1+layer1+layer3 | 55 | 56 | -1 |
| 23 | layer2+layer3+layer4 | 62 | 63 | -1 |
| 24 | layer2+layer4+fc | 45 | 46 | -1 |
| 25 | conv1+bn1+fc | 41 | 43 | -2 |
| 26 | conv1+layer1+fc | 45 | 47 | -2 |
| 27 | conv1+bn1+layer1 | 42 | 46 | -4 |
| 28 | conv1+layer3+layer4 | 58 | 63 | -5 |
| 29 | bn1+layer2+fc | 40 | 45 | -5 |
| 30 | layer1+layer3+layer4 | 57 | 63 | -6 |
| 31 | bn1+layer1+layer2 | 42 | 50 | -8 |
| 32 | conv1+bn1+layer4 | 43 | 52 | -9 |
| 33 | bn1+layer1+layer4 | 36 | 49 | -13 |
| 34 | bn1+layer4+fc | 26 | 40 | -14 |
| 35 | layer1+layer4+fc | 24 | 44 | -20 |

**Diagnostic pick rank: 11/35 → exact p = 11/35 = 0.314**
Replicate check: diag net here +7 vs BS-02 +8.
layer3 combos mean net: +6.2 (n=15); non-layer3: -1.4 (n=20).
Bottom of table = layer4/fc-heavy combos → ranking predicts harm avoidance, not optimal selection.
