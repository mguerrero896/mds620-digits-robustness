# UCI writer holdout

This exploratory check reverses the official benchmark. Each learner trains on the smaller Digits partition. All five fits per condition use the same 3,823 images from `optdigits.tra` for evaluation only. UCI attributes that partition to 30 writers. The table contains no writer IDs.

These models use overlapping training sets. Variation across seeds is descriptive. This check cannot change the primary decision.

## Mean accuracy across five fits (%)

| Learner | Clean | Aligned 25% | Shifted 25% | Aligned 50% | Shifted 50% |
|---|---:|---:|---:|---:|---:|
| LR random | 92.97 | 67.35 | 69.13 | 41.19 | 43.69 |
| LR margin | 94.58 | 65.00 | 65.57 | 37.93 | 39.24 |
| RF random | 93.12 | 72.49 | 74.41 | 48.13 | 49.84 |
| RF entropy | 95.85 | 71.61 | 75.25 | 43.38 | 48.03 |
| ViT random | 84.40 | 66.65 | 45.06 | 40.63 | 23.09 |
| ConvNeXt random | 95.60 | 62.62 | 68.51 | 34.27 | 40.26 |

## Paired accuracy gaps at 50% occlusion (percentage points)

Classical gaps subtract random from active selection. Each interaction in `effects.csv` subtracts the clean gap from its masked counterpart. D is aligned minus shifted accuracy. Δ is D for ViT minus D for ConvNeXt.

| Seed | LR clean | LR aligned | LR shifted | RF clean | RF aligned | RF shifted | ViT D | ConvNeXt D | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +1.62 | -3.76 | -3.64 | +2.38 | -2.79 | -0.27 | +18.29 | -5.76 | +24.05 |
| 1 | +1.88 | -2.23 | -3.08 | +3.14 | -0.88 | +2.77 | +12.76 | -3.12 | +15.88 |
| 2 | +0.97 | -2.34 | -2.98 | +2.77 | -4.79 | -2.88 | +14.25 | -8.73 | +22.98 |
| 3 | +1.33 | -4.60 | -7.67 | +2.07 | -4.66 | -3.22 | +22.08 | -10.07 | +32.15 |
| 4 | +2.25 | -3.35 | -4.89 | +3.32 | -10.65 | -5.49 | +20.34 | -2.26 | +22.60 |
| mean | +1.61 | -3.25 | -4.45 | +2.74 | -4.75 | -1.82 | +17.54 | -5.99 | +23.53 |

`summary.csv` reports mean accuracy and macro-F1 as fractions. `effects.csv` includes both severities and ConvNeXt minus ViT accuracy gaps.

E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Checks fixed before scoring this panel

A reversal requires a strictly positive mean clean gap and a strictly negative mean aligned gap with 50% hidden. The last column gives each of the ten digits the same weight, regardless of its frequency.

| Family | Reversal in the means | Paired reversals | Aligned gap (pp) | Equal-class gap (pp) |
|---|---|---:|---:|---:|
| LR | Yes | 5/5 | -3.25 | -3.27 |
| RF | Yes | 5/5 | -4.75 | -4.80 |

The neural contrast was +23.53 pp. ConvNeXt minus ViT was +17.17 pp on shifted half-drop and +11.20 pp on clean digits. ConvNeXt won 5 of the five shifted comparisons. Applying the original three numerical criteria to this panel selects **ConvNeXt**.

All 877,500 original predictions and ten final network state digests matched before computing the panel results. All 5,620 pixel rows across both files were unique. The generator recipe repeats a random-stream prefix across panels.

[Plan](../../docs/WRITERS_PLAN.md) · [Class-balanced effects](balanced_effects.csv) · [Replay receipts](replays.csv) · [Gate details](checks.json) · [Data provenance](../../data/README.md)
