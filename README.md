# When active learning loses its edge

[![CPU checks](https://github.com/mguerrero896/mds620-digits-robustness/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mguerrero896/mds620-digits-robustness/actions/workflows/ci.yml) &nbsp; [Research brief (PDF)](docs/RESEARCH_BRIEF.pdf) · [Full results](results/report/REPORT.md) · [Notebook](Study.ipynb) · [Protocol](docs/PROTOCOL.md) · [Reproduce](#reproduce-the-study)

**Which digits are worth labeling if parts of the image might disappear?** With 410 labels, uncertainty sampling beat random sampling on clean digits. Hiding half the pixels reversed the average advantage for both logistic regression and random forests. The reversal also held on 3,823 images from 30 other writers.

![Both logistic regressions read the clean digit as 2. Under mask A the margin model predicts 0 and the random model predicts 2. Under mask B their predictions are 2 and 3.](docs/paired-example.svg)

*Both masks hide 32 of 64 pixels, shown in brown.* With mask A, only the logistic regression trained by random sampling reads the 2 correctly. With mask B, only the one trained by margin sampling does. These [selected examples](results/report/examples.csv) illustrate how coverage changes the outcome.

## How far does the reversal go?

![Active minus random accuracy for both classifiers on two panels. Both gains become losses under 50 percent occlusion. Random forest retains a small advantage at 25 percent shifted occlusion.](docs/overview.png)

Positive values favor active selection. At 50% occlusion, the aligned mask hides eight of sixteen 2 × 2 tiles. The shifted mask moves those tiles one pixel right and down with wraparound. The image stays fixed.

<details>
<summary>See the mean accuracy gaps in percentage points</summary>

<!-- results:selection -->

| Active rule | Evaluation | Clean | 50% aligned | 50% shifted |
| --- | --- | ---: | ---: | ---: |
| Logistic regression · margin | Original splits | +1.51 | −3.68 | −4.34 |
| Logistic regression · margin | Other writers | +1.61 | −3.25 | −4.45 |
| Random forest · entropy | Original splits | +2.53 | −4.96 | −1.59 |
| Random forest · entropy | Other writers | +2.74 | −4.75 | −1.82 |

<!-- end:selection -->

</details>

Each split starts with one example per class, which assumes privileged class access in the simulation. An oracle then reveals only the requested labels. All learners see the same test images and 16 paired views per condition. The second panel uses the same training sets and verified replays of the original fits.

- **Mask sampling.** Averaging all 12,870 half-image masks on the original splits leaves aligned gaps of −3.44 and −4.70 points. [Exhaustive check](results/exact/RESULTS.md)
- **Other handwriting.** Both reversals held in all five pairs of fits on one shared evaluation panel. The original UCI training file served exclusively as additional test data. [Writer comparison](results/writers/RESULTS.md)
- **A counterexample.** With 25% hidden on the shifted grid, forest entropy sampling still won by 1.50 points on the original splits. The sign also depended on the label budget. [Alternative explanations](docs/INTERPRETATION.md)
- **Which errors cost the most?** The largest losses occurred on images both models had classified correctly when clean. [Paired error decomposition](docs/INTERPRETATION.md#where-does-the-deficit-arise)
- **Training intervention.** Masked augmentation helped most when the training and evaluation grids matched. Moving the training grid moved the gains. [Post-hoc crossover](results/crossover/RESULTS.md)

## A one-pixel shift also changed the neural ranking

The two vision models trained from scratch and reused weights over two passes. All four models below used the same 410 examples per split. The first ten cover all classes and the remaining 400 were selected uniformly at random. Entries are mean accuracy on the original splits.

<!-- results:models -->

| Model | Clean | 50% aligned | 50% shifted |
| --- | ---: | ---: | ---: |
| ViT | 87.07% | 42.56% | 23.38% |
| ConvNeXt | 97.51% | 35.58% | 41.39% |
| Logistic regression | 95.38% | 42.32% | 43.97% |
| Random forest | 95.11% | 50.61% | 51.74% |

<!-- end:models -->

The ViT led on aligned masks. ConvNeXt won on shifted masks in all five splits and cleared the [prespecified practical thresholds](docs/PROTOCOL.md). **Random forest had the highest shifted accuracy of these four.** ConvNeXt used 1.68% more parameters than ViT and 1.76 times as many multiply–accumulates per forward pass.

<details>
<summary>See the five paired network estimates</summary>

D is aligned minus shifted accuracy at 50% occlusion. Δ is D for ViT minus D for ConvNeXt. Positive Δ means the shift hurt ViT more. All values are percentage points.

<!-- results:paired -->

| Seed | D for ViT | D for ConvNeXt | Δ |
| --- | ---: | ---: | ---: |
| 0 | +17.93 | −4.88 | +22.81 |
| 1 | +16.54 | −3.04 | +19.58 |
| 2 | +15.82 | −9.00 | +24.82 |
| 3 | +24.10 | −10.67 | +34.76 |
| 4 | +21.51 | −1.49 | +23.00 |
| Mean | +19.18 | −5.81 | +24.99 |
| Sample SD | 3.52 | 3.91 | 5.78 |

<!-- end:paired -->

The splits overlap. The standard deviation describes split variation. There are 1,362 distinct test images across 2,250 appearances. The original pilot results were known before the extension.

</details>

[Learning curves](results/report/curves.png) · [Architecture and costs](docs/NETWORKS.md) · [Class errors](results/report/confusion.png) · [Paired failures](results/report/examples.png)

## Reproduce the study

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) on Windows or Linux x86-64. To check the saved evidence without fitting models, run

```sh
git clone https://github.com/mguerrero896/mds620-digits-robustness.git
cd mds620-digits-robustness
uv run --frozen python -m digits verify results
```

To train from scratch, rebuild the report and run all three supplemental analyses, use

```sh
uv run --frozen python -m digits reproduce --workers 4
```

This creates a fresh directory under `runs/`. The lock selects CUDA 12.8 PyTorch on Windows and CPU PyTorch on Linux. The Windows build falls back to CPU when CUDA is unavailable. The project includes the evaluation data. Only dependency installation requires network access.

[Reproduction guide](docs/REPRODUCE.md) · [Validation](docs/VALIDATION.md) · [Artifact definitions](docs/ARTIFACTS.md) · [Tests](tests) · [Releases](https://github.com/mguerrero896/mds620-digits-robustness/releases)

## Scope and credit

This exploratory study uses 8 × 8 digits, black masks, one training seed per split and a single source collection. It cannot isolate the effect of weight sharing from executed depth, or establish that one selection rule is generally better.

Miguel Guerrero and Oscar Martinez developed the original clean-data study. The extension adapts the alignment test in [Yang, Moon and Bhattad, Appendix D](https://arxiv.org/html/2612.37755v1#A4) to Digits. See [provenance and attribution](docs/PROVENANCE.md), the [UCI data license](data/README.md) and [citation metadata](CITATION.cff).
