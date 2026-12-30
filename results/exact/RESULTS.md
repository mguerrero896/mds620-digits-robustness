# Exhaustive tile check

The clean advantage turns negative at aligned half-drop for both families.

Each entry compares active with random selection in percentage points. The gap subtracts the 16-view estimate from the exhaustive estimate. The clean baseline uses one view. Distinct weighting counts each source image once after averaging its split appearances.

| Model | View | Exact | 16 views | Gap | Exact minus clean | Distinct | Omit one split |
|---|---|---:|---:|---:|---:|---:|---:|
| LR | clean | +1.511 | +1.511 | +0.000 | +0.000 | +1.209 | +1.167 to +2.056 |
| LR | aligned25 | -2.691 | -2.847 | +0.156 | -4.202 | -2.537 | -3.085 to -2.354 |
| LR | shifted25 | -3.828 | -3.892 | +0.064 | -5.339 | -3.625 | -4.283 to -3.213 |
| LR | aligned50 | -3.436 | -3.678 | +0.242 | -4.947 | -3.270 | -3.728 to -2.872 |
| LR | shifted50 | -4.653 | -4.339 | -0.314 | -6.164 | -4.422 | -5.030 to -3.635 |
| RF | clean | +2.533 | +2.533 | +0.000 | +0.000 | +2.747 | +2.333 to +2.667 |
| RF | aligned25 | -0.169 | -0.433 | +0.265 | -2.702 | +0.178 | -0.649 to +0.854 |
| RF | shifted25 | +1.436 | +1.497 | -0.061 | -1.097 | +1.763 | +0.917 to +1.876 |
| RF | aligned50 | -4.703 | -4.958 | +0.256 | -7.236 | -4.385 | -5.589 to -3.217 |
| RF | shifted50 | -1.618 | -1.592 | -0.027 | -4.152 | -1.263 | -2.777 to -0.731 |

## Paired splits

Each cell gives the exact contrast and its signed gap in parentheses. A dagger marks a strict sign reversal relative to the 16-view contrast.

| Model | Seed | Clean | Aligned 25 | Shifted 25 | Aligned 50 | Shifted 50 |
|---|---:|---:|---:|---:|---:|---:|
| LR | 0 | +1.333 (+0.000) | -2.935 (+0.385) | -2.008 (+0.367) | -3.453 (+0.727) | -3.547 (-0.367) |
| LR | 1 | +2.000 (+0.000) | -2.987 (-0.376) | -3.445 (-0.014) | -2.384 (+0.241) | -3.144 (-0.255) |
| LR | 2 | -0.667 (+0.000) | -1.112 (+0.485) | -3.993 (-0.312) | -2.270 (+0.327) | -3.178 (-0.290) |
| LR | 3 | +2.000 (+0.000) | -4.038 (-0.038) | -6.287 (-0.051) | -5.692 (+0.141) | -8.721 (-0.138) |
| LR | 4 | +2.889 (+0.000) | -2.383 (+0.326) | -3.405 (+0.331) | -3.381 (-0.229) | -4.672 (-0.519) |
| RF | 0 | +2.889 (+0.000) | +1.753 (+0.350) | +2.240 (+0.351) | -2.376 (-0.279) | -0.154 (+0.193) |
| RF | 1 | +2.000 (+0.000) | +1.580 (+0.566) | +3.514 (+0.041) | -1.160 (+0.354) | +3.018 (-0.329) |
| RF | 2 | +3.333 (+0.000) | +0.042 (+0.153)† | +1.305 (-0.084) | -4.419 (+0.567) | -2.422 (-0.200) |
| RF | 3 | +2.000 (+0.000) | +0.041 (+0.055)† | +0.446 (-0.165) | -4.911 (+0.436) | -3.367 (-0.006) |
| RF | 4 | +2.444 (+0.000) | -4.259 (+0.199) | -0.323 (-0.448)† | -10.648 (+0.200) | -5.166 (+0.209) |

Across 20 refits, all 585,000 clean and sampled predictions matched. The 264,420,000 masked evaluations covered 1,820 quarter-drop and 12,870 half-drop masks per grid and test appearance. Wall time was 117.40 s.

Direct and selected methods agreed on the same 2,350,400 benchmark rows. Summed worker times were 6.347 s and 2.464 s respectively (2.58×).

The average over masks is exact for these images, fits and grids. Overlapping test sets still limit population inference. This exploratory check does not change the neural comparison.
