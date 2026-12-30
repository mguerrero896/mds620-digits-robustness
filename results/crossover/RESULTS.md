# Does matching the training and evaluation grids help?

## Methods

Post hoc analysis after viewing the main results. Each of 20 CPU refits kept the same 410 labels and shifted the original 25% training masks circularly by (+1,+1) pixels. Each training row received one extra masked copy. Images stayed fixed. Total fit time was 1.68 seconds.

A denotes aligned and S shifted, training first. The same-grid advantage averages AA − SA and SS − AS in percentage points. Positive values favor a matching grid. Signs follow seeds 0 through 4. SD describes the five overlapping splits.

| Learner | Hidden | AA − SA | SS − AS | Same grid | SD | Signs |
|---|---:|---:|---:|---:|---:|---|
| LR lr_margin | 25% | +19.32 | +20.28 | +19.80 | 1.36 | `+++++` |
| LR lr_margin | 50% | +22.57 | +22.32 | +22.45 | 1.33 | `+++++` |
| LR random | 25% | +17.40 | +16.26 | +16.83 | 1.15 | `+++++` |
| LR random | 50% | +22.79 | +22.15 | +22.47 | 1.34 | `+++++` |
| RF random | 25% | +5.28 | +4.83 | +5.05 | 0.40 | `+++++` |
| RF random | 50% | +9.28 | +8.37 | +8.82 | 1.20 | `+++++` |
| RF rf_entropy | 25% | +4.64 | +4.97 | +4.81 | 0.34 | `+++++` |
| RF rf_entropy | 50% | +7.87 | +7.72 | +7.79 | 0.42 | `+++++` |

## Comparison with no extra copy

Masked gains equal augmented minus original accuracy in points. Clean costs reverse that subtraction, so a positive cost indicates lost clean accuracy.

| Learner | Hidden | AA | AS | SA | SS | Clean cost A | Clean cost S |
|---|---:|---:|---:|---:|---:|---:|---:|
| LR lr_margin | 25% | +14.59 | -4.89 | -4.73 | +15.40 | +3.02 | +2.13 |
| LR lr_margin | 50% | +20.74 | -1.44 | -1.83 | +20.89 | +3.02 | +2.13 |
| LR random | 25% | +13.33 | -4.55 | -4.07 | +11.71 | +2.84 | +2.76 |
| LR random | 50% | +21.95 | -1.76 | -0.84 | +20.39 | +2.84 | +2.76 |
| RF random | 25% | +9.94 | +2.48 | +4.65 | +7.31 | +0.18 | +0.40 |
| RF random | 50% | +16.56 | +4.35 | +7.28 | +12.72 | +0.18 | +0.40 |
| RF rf_entropy | 25% | +10.47 | +1.14 | +5.83 | +6.11 | +0.09 | +0.22 |
| RF rf_entropy | 50% | +16.03 | +3.24 | +8.16 | +10.96 | +0.09 | +0.22 |

The shift changes visible strokes and wraps at image boundaries. These effects cannot be isolated from grid alignment here. Test images were reused. This exploratory check leaves the primary recommendation unchanged.
