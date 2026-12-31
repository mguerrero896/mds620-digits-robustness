# What was verified

## Reference experiment

The [design](PROTOCOL.md) and [machine-readable protocol](../protocol.json) were committed at `8a45fb7` before training. The numerical results are exploratory because the original clean and masked comparisons were familiar. The [finite-mask](EXACT_PLAN.md), [crossover](CROSSOVER_PLAN.md) and [additional writer](WRITERS_PLAN.md) questions were separately recorded at `19d0536`, `15e9bfe` and `43d7120` before their respective evaluations. The last two were motivated by observed outcomes.

The [main manifest](../results/raw/manifest.json) names the training commit. A later commit adds the resulting tables. SHA-256 of that manifest is `eb47500fd405b70ea35e74a024e9c54be0adbe4f0056461c06d4db1aaf7f2c15`. The [writer replay](../results/writers/manifest.json) records its own source revision and the same main manifest digest. No pre-trained weights are required.

| Stage in a complete reproduction | Classical fits | Neural fits | Coverage |
| --- | ---: | ---: | --- |
| Acquisition curves | 1,230 | 0 | Six paths × 41 budgets × five splits |
| Full supervision, controls, transfers and redraws | 170 | 0 | 10 + 70 + 10 + 80 |
| Neural matrix | 0 | 40 | Two architectures × two pass counts × two acquisition sets × five splits |
| Exhaustive masks | 20 | 0 | 264,420,000 masked predictions |
| Shifted training augmentation | 20 | 0 | 585,000 predictions |
| Writer panel | 20 | 10 | 877,500 reference checks followed by 7,454,850 predictions |
| **One full command** | **1,460** | **50** | Includes the ten network replays |

The main run alone stores 8,775,000 predictions for 300 scored fits. Earlier budgets used for stress tests reuse the relevant curve fits. The writer supplement refits existing conditions to avoid retaining checkpoints. Its extra ten fits supply no new training seeds.

## Repetition and environments

Windows used Python 3.12.12, PyTorch 2.10.0+cu128, CUDA runtime 12.8, driver 616.87 and an NVIDIA GeForce RTX 5090 Laptop GPU with compute capability 12.0. The installed wheel advertised the corresponding architecture. Both networks passed finite forward, backward and deterministic repeat checks before the full runs.

| Main run | Source revision | Wall time for the main matrix | Manifest SHA-256 prefix |
| --- | --- | ---: | --- |
| First complete run | `3f5d6b6` | 534.0 s | `bc8d65c533835af9` |
| After input validation changes | `77ea7ec` | 548.0 s | `c413d2ee8dd854c5` |
| Included reference | `dfa9766` | 668.1 s | `eb47500fd405b70e` |
| Clean archive replay | `645b4be` | 614.6 s | `7642377f47a2d549` |

The archive replay used a new locked environment and the [one-command workflow](REPRODUCE.md). A source archive has no Git metadata, so its runtime commit field is null. The archived revision was recorded separately. The four runs produced identical acquired IDs, query order, per-view class predictions, ink arrays, training losses, initialization and final state digests, minibatch orders, and metrics. Timestamps, timings, machine metadata and memory peaks were excluded from equivalence. Repetition tests reproducibility on the same stack. It adds no independent evidence for a scientific claim.

The reference report regenerated with all 29 tracked payloads byte-identical. An isolated Linux x86-64 environment with Python 3.12.12 and PyTorch 2.10.0+cpu reproduced the 21 included main CSV tables byte for byte from the recorded evidence. Rendering the PDF succeeded on both operating systems. Only repeated Windows renderings were checked for identical PDF bytes. The full GPU training comparison ran on Windows.

## Independent challenges

| Possible failure | Check and result |
| --- | --- |
| Hidden state or a cached original run | The original definition and four calls raised the two-argument binding error in isolation. The corrected 1.7.2 replay performed 830 fits. The cleared 1.8.0 pilot executed all seven code cells. See [version and source limits](PROVENANCE.md). |
| Baseline drift | All 820 paired accuracy and macro-F1 curve entries, ten supervised pairs, 800 non-initial query batches in order and 20 initial sets agreed. Thirty pilot endpoint pools and 360 masked scalar comparisons matched. |
| Overspending the label budget | Independent tests exposed overlong, Boolean and negative proposed offsets. The boundary now validates type, count, range and uniqueness **before** indexing or spending labels. Retests rejected 27 invalid proposals atomically. |
| Silent arithmetic errors | Rechecked all 64 pairs of signed and unsigned digit dtypes. Budget vectors must be strictly increasing positive integers. Curves integrate in double precision. |
| Confusing a quick test with the scientific run | The 30-label smoke test has explicit 450-image curve and 64-image stress denominators. It cannot generate a scientific decision. |
| A misleading parameter match | Independent operator tracing checked calls, gradients and multiply–accumulates. The two-pass networks differ by 1.68% in parameter count and 76% in multiply–accumulates. [Calculation](NETWORKS.md) |
| Errors in the measured effects | An independent implementation rebuilt 1,500 score rows and 15,000 class rows from saved predictions. The primary Δ was +24.994444 pp. Reweighting each distinct test ID equally gave +24.891015 pp. |
| A fast but incorrect mask enumeration | The [stock-estimator check](../tools/check_exact.py) agreed on all 45,000 per-image rows, covering 180,000 integer fields. The optimized run and the direct audit each evaluated 264,420,000 masked inputs. |
| Training masks aligned by accident | The shifted-training replay reproduced all 20 prediction arrays and the complete per-split and aggregate tables on repetition. |
| A result confined to familiar test images | The two UCI files contain 5,620 distinct pixel arrays. All 30 original prediction matrices and ten network state digests matched before comparing other handwriting. An independent scoring pass matched 450 scalar checks across the 150 new rows. |

The finite-mask implementation also benchmarked both prediction paths on the same 2,350,400 examples within the reference run. Summed worker times were 6.347 seconds for direct prediction and 2.464 seconds for the selected methods, a 2.58× ratio on that workload. End-to-end timings across different worker counts or machine loads are not comparable.

## Checks a reviewer can run

- The CPU suite passed **151 tests** on Windows and Linux. An additional Windows run passed all 151 in a source tree without `results/` or `runs/`. A separate CPU smoke test also succeeded offline using cached public packages.
- Local CPU checks used an unprivileged, temporary Linux container. The [first hosted GitHub Actions run](https://github.com/mguerrero896/mds620-digits-robustness/actions/runs/52885438878) on the [original research snapshot](https://github.com/mguerrero896/mds620-digits-robustness/commit/074c1687a19f735c2bf7dc34a3ba8b862d750f18) passed all 151 tests, verified the 29 report files and executed the eight notebook cells. [Current checks](https://github.com/mguerrero896/mds620-digits-robustness/actions/workflows/ci.yml) run on Ubuntu with CPU PyTorch.
- The [notebook](../Study.ipynb) executed eight cells from cleared outputs. The README tables, paired error accounting, mask counts, crossover and writer summaries each have a machine check in the [reproduction guide](REPRODUCE.md).

The independent reviews used parallel software agents and separate code paths. They do not constitute external peer review. Exact replay of stored results cannot establish that real annotation costs, other image distributions or different model designs will preserve the rankings.
