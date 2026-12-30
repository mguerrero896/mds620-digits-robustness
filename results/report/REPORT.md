# When uncertainty sampling meets missing strokes

**Exploratory study on scikit-learn Digits** · 5 paired splits · 410-label endpoint · 16 masks per severity and alignment

The study asks two questions. How much does the apparent benefit of acquiring uncertain examples depend on visibility? Does a one-pixel shift in each axis affect a small patch transformer and a convolutional network differently? All numbers below come from the recorded predictions and learning trajectories.

[Architecture comparison](#primary-comparison) · [Active learning](#does-uncertainty-sampling-still-help-when-strokes-disappear) · [Learning curves](#clean-learning-curves) · [Errors](#which-digits-break) · [Costs and limits](#compute-and-interpretation)

## Primary comparison

**ConvNeXt clears all three thresholds, with +18.01 pp on shifted images, +10.44 pp on clean images and 5/5 shifted wins.** This recommendation applies only to the two tested neural families. The rule requires at least 2 pp better mean shifted accuracy, at most 1 pp worse clean accuracy and at least four strict shifted wins. It has no significance interpretation.

The rule prioritizes one specific mask position. On the aligned half-drop grid the ViT-minus-ConvNeXt difference is +6.98 pp, compared with -18.01 pp on the shifted grid. For perspective, shifted accuracy on exactly the same 410 random IDs was RF 51.74%, LR 43.97%, ConvNeXt 41.39%, ViT 23.38%. The recommendation makes no claim about the strongest model across all four families.

The paired estimate is **Δ = +24.99 pp** (sample SD 5.78 pp). For each learner, D = 100 × (aligned − shifted accuracy). Δ = D(ViT) − D(ConvNeXt). A positive value means moving the mask hurts ViT more, measured relative to each network’s own aligned accuracy. Negative D means that shifting helped.

![Paired penalties, their difference and absolute accuracies](primary.png)

Percent correct, two passes and the same 410 training labels. The first ten are one per class. The other 400 are sampled uniformly without replacement. A and S denote aligned and shifted masks covering half the image. The last three columns are percentage points.

| Seed | ViT clean | ViT A | ViT S | Conv clean | Conv A | Conv S | D ViT | D Conv | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 85.56 | 41.81 | 23.88 | 97.33 | 34.86 | 39.74 | +17.93 | -4.88 | +22.81 |
| 1 | 86.22 | 38.35 | 21.81 | 97.11 | 35.18 | 38.22 | +16.54 | -3.04 | +19.58 |
| 2 | 87.33 | 38.62 | 22.81 | 97.78 | 36.06 | 45.06 | +15.82 | -9.00 | +24.82 |
| 3 | 90.44 | 49.67 | 25.57 | 97.56 | 33.86 | 44.53 | +24.10 | -10.67 | +34.76 |
| 4 | 85.78 | 44.38 | 22.86 | 97.78 | 37.94 | 39.43 | +21.51 | -1.49 | +23.00 |
| **Mean** | 87.07 | 42.56 | 23.38 | 97.51 | 35.58 | 41.39 | +19.18 | -5.81 | +24.99 |

| Network | View | Accuracy % | SD pp | Retained % | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ViT | clean | 87.07 | 2.01 | 100.00 | 0.8702 |
| ViT | aligned50 | 42.56 | 4.68 | 48.84 | 0.4044 |
| ViT | shifted50 | 23.38 | 1.42 | 26.85 | 0.2146 |
| ConvNeXt | clean | 97.51 | 0.29 | 100.00 | 0.9750 |
| ConvNeXt | aligned50 | 35.58 | 1.54 | 36.49 | 0.3348 |
| ConvNeXt | shifted50 | 41.39 | 3.16 | 42.45 | 0.3974 |

Removing one split at a time gives Δ from 22.55 to 26.35 pp. Averaging repeat appearances within each original image first yields 24.89 pp. Restricting each split to images both models classified correctly in clean form yields 27.71 pp across 1,942 appearances. This last subset conditions on outcomes and answers a different question. Neither check makes the splits independent.

The [decision file](decision.json) records the gates separately. The [primary table](primary.csv) includes the quarter-drop views. All retentions are computed within split before taking their mean.

## Does uncertainty sampling still help when strokes disappear?

LR switched from a clean win to an aligned loss in 4/5 splits and to a shifted loss in 4/5. RF switched from a clean win to an aligned loss in 5/5 splits and to a shifted loss in 4/5. The comparison is within each family. LR uses minimum margin and RF maximum entropy. A sign reversal requires a strictly positive clean advantage and a strictly negative masked one.

![Accuracy and active minus uniform contrasts by view](sensitivity.png)

Active minus uniform accuracy in pp. A25 and S25 hide four tiles. A50 and S50 hide eight. The interaction I subtracts the clean advantage from the masked advantage at 50%. A negative interaction can occur without a sign reversal.

| Method · seed | Clean | A25 | S25 | A50 | S50 | I aligned | I shifted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LR · 0 | +1.33 | -3.32 | -2.37 | -4.18 | -3.18 | -5.51 | -4.51 |
| LR · 1 | +2.00 | -2.61 | -3.43 | -2.62 | -2.89 | -4.63 | -4.89 |
| LR · 2 | -0.67 | -1.60 | -3.68 | -2.60 | -2.89 | -1.93 | -2.22 |
| LR · 3 | +2.00 | -4.00 | -6.24 | -5.83 | -8.58 | -7.83 | -10.58 |
| LR · 4 | +2.89 | -2.71 | -3.74 | -3.15 | -4.15 | -6.04 | -7.04 |
| RF · 0 | +2.89 | +1.40 | +1.89 | -2.10 | -0.35 | -4.99 | -3.24 |
| RF · 1 | +2.00 | +1.01 | +3.47 | -1.51 | +3.35 | -3.51 | +1.35 |
| RF · 2 | +3.33 | -0.11 | +1.39 | -4.99 | -2.22 | -8.32 | -5.56 |
| RF · 3 | +2.00 | -0.01 | +0.61 | -5.35 | -3.36 | -7.35 | -5.36 |
| RF · 4 | +2.44 | -4.46 | +0.12 | -10.85 | -5.38 | -13.29 | -7.82 |
| **LR mean** | +1.51 | -2.85 | -3.89 | -3.68 | -4.34 | -5.19 | -5.85 |
| **RF mean** | +2.53 | -0.43 | +1.50 | -4.96 | -1.59 | -7.49 | -4.13 |

### Dependence on label budget

| Model | Labels | Clean pp | A50 pp | S50 pp |
| --- | ---: | ---: | ---: | ---: |
| LR | 110 | +4.18 | -4.75 | -3.69 |
| LR | 210 | +3.11 | -7.51 | -8.94 |
| LR | 310 | +2.09 | -6.25 | -7.39 |
| LR | 410 | +1.51 | -3.68 | -4.34 |
| RF | 110 | -1.24 | -5.15 | -2.39 |
| RF | 210 | +3.02 | +0.66 | +1.71 |
| RF | 310 | +3.87 | -2.97 | +0.06 |
| RF | 410 | +2.53 | -4.96 | -1.59 |

The 410-label result alone cannot establish a monotone trend. [Every paired difference](selection_by_seed.csv) and [dispersion, signs and leave-one-split-out ranges](selection_effects.csv) are available for inspection.

## Attempts to explain or overturn the reversal

### Same labels, different training choices

The first three numeric columns are active minus uniform accuracy in pp. For the crossed policies, the **learner** is the classifier that gets fitted. The **selector** names the model that collected the labels. Transfer reuses the other family’s pool. The eight extra uniform pools share the ten initial examples. They are averaged within split before averaging across splits.

| Learner | Selector | Condition | Clean | A50 | S50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR | LR entropy | standard | +1.51 | -3.56 | -4.14 |
| LR | LR margin | balanced | +1.60 | -3.19 | -4.10 |
| LR | LR margin | duplicate | +1.33 | -3.42 | -4.30 |
| LR | LR margin | fixed | +2.09 | -3.83 | -4.58 |
| LR | LR margin | masked_copy | +1.33 | -4.89 | -4.02 |
| LR | LR margin | standard | +1.51 | -3.68 | -4.34 |
| LR | RF entropy | transfer | +0.80 | -5.08 | -5.77 |
| RF | LR margin | transfer | +2.27 | -1.84 | -2.21 |
| RF | RF entropy | balanced | +2.58 | -4.54 | -0.88 |
| RF | RF entropy | duplicate | +2.00 | -4.66 | -0.09 |
| RF | RF entropy | masked_copy | +2.62 | -5.48 | -2.71 |
| RF | RF entropy | standard | +2.53 | -4.96 | -1.59 |
| RF | RF margin | standard | +3.02 | -4.28 | -1.34 |
| LR | LR margin | vs. 8 redraws | +2.00 | -3.69 | -4.95 |
| RF | RF entropy | vs. 8 redraws | +2.90 | -4.05 | -0.72 |

![Five paired differences and the mean for each intervention](diagnostics.png)

Against the eight within-split redraw means, RF under shifted half-drop has an active advantage of -0.72 pp. Active selection wins on 2/5 splits with this alternative reference. The random baseline matters. The [individual draw ranges](random_controls_by_seed.csv) show how much.

The fixed-scale diagnostic changes the LR input map to x/16 after acquisition. This also changes the effective regularization on raw features. Class weights use only acquired class frequencies. The duplicate control adds an exact second copy of every row. It can affect effective regularization and tree bootstraps. These interventions test specific explanations without isolating a unique cause.

### Does augmentation buy general robustness?

Changes in pp relative to the stated reference, on the same labels. One aligned training copy with 25% hidden doubles 410 rows to 820, uses a separate training generator and requires no additional labels. Fit time is the median for the intervention alone. The [timing breakdown](intervention_costs.csv) includes paired extra seconds.

| Model | Pool | Intervention | vs. | Clean | A50 | S50 | Fit ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LR | LR margin | fixed | standard | -0.09 | +2.59 | +4.66 | 15.3 |
| LR | LR margin | masked_copy | duplicate | -2.84 | +21.26 | -0.72 | 16.0 |
| LR | LR margin | masked_copy | standard | -3.02 | +20.74 | -1.44 | 16.0 |
| LR | random | fixed | standard | -0.67 | +2.74 | +4.89 | 10.8 |
| LR | random | masked_copy | duplicate | -2.84 | +22.72 | -1.00 | 10.5 |
| LR | random | masked_copy | standard | -2.84 | +21.95 | -1.76 | 10.5 |
| RF | random | masked_copy | duplicate | -0.98 | +17.28 | +6.06 | 176.1 |
| RF | random | masked_copy | standard | -0.18 | +16.56 | +4.35 | 176.1 |
| RF | RF entropy | masked_copy | duplicate | -0.36 | +16.45 | +3.44 | 196.8 |
| RF | RF entropy | masked_copy | standard | -0.09 | +16.03 | +3.24 | 196.8 |

The clean duplicate comparison controls the number of rows. A gain confined to one alignment is evidence against a general benefit across mask locations. [All intervention differences](interventions_by_seed.csv) include the 25% views.

### Selection changes who gets labelled

The table shows mean counts of two illustrative digits, total variation from a uniform ten-class distribution, overlap with the uniform pool and mean summed pixel intensity per acquired image.

| Pool | Zeros | Eights | TV | Shared IDs | Ink |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR margin | 17.2 | 68.2 | 0.167 | 129.8 | 309.1 |
| random | 42.6 | 40.6 | 0.043 | 410.0 | 312.3 |
| RF entropy | 23.4 | 64.4 | 0.105 | 128.8 | 309.0 |

The two largest negative class contributions to the aligned half-drop gap for each classifier follow. Conditional difference averages only that class. Contribution multiplies this by its fraction of test appearances. Contributions across all ten digits sum to the overall gap.

| Model | True digit | Conditional pp | Contribution pp |
| --- | ---: | ---: | ---: |
| LR | 6 | -10.17 | -1.02 |
| LR | 3 | -9.59 | -0.98 |
| RF | 0 | -28.36 | -2.84 |
| RF | 3 | -15.76 | -1.61 |

A class-frequency difference is descriptive. It cannot explain which examples within a digit were chosen. See [all class contributions](class_contributions.csv) and [training composition](pool_composition.csv).

### Repeat appearances and paired errors

All columns are in percentage points. Distinct gives each original image the same weight after averaging its appearances. Both clean selects the images correctly classified cleanly by both learners. The final columns report the share of all paired views on which exactly one classifier was correct.

| Model | View | Equal splits | Distinct | Both clean | Active only | Random only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LR | aligned50 | -3.68 | -3.50 | -4.01 | 6.69 | 10.37 |
| LR | shifted50 | -4.34 | -3.94 | -4.69 | 6.89 | 11.23 |
| RF | aligned50 | -4.96 | -4.61 | -5.55 | 9.19 | 14.15 |
| RF | shifted50 | -1.59 | -1.10 | -2.09 | 10.63 | 12.22 |

[Per-image sensitivity summaries](image_sensitivity.csv) include all views, subset sizes and the leave-one-split-out ranges.

## Clean learning curves

![Mean accuracy over 41 budgets and two supervised references](curves.png)

Each train split has 1,347 labelled examples available to the simulator. A privileged class-stratified start supplies one per digit. After that the policies see probabilities or a pool size. Each fit starts over. AULC is the trapezoidal integral of accuracy over 10–410 labels divided by 400, computed per split. Parentheses count **misses out of five**. First-crossing means are conditional on reaching the threshold at least once.

| Method | Accuracy | Macro-F1 | AULC | 85% (miss) | 90% (miss) | 95% (miss) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LR · entropy | 0.9689 | 0.9689 | 0.8935 | 108 (0) | 132 (0) | 220 (0) |
| LR · margin | 0.9689 | 0.9689 | 0.9269 | 56 (0) | 78 (0) | 146 (0) |
| LR · random | 0.9538 | 0.9535 | 0.8957 | 70 (0) | 134 (0) | 352.5 (1) |
| RF · random | 0.9511 | 0.9510 | 0.8804 | 90 (0) | 158 (0) | 310 (1) |
| RF · entropy | 0.9764 | 0.9762 | 0.8920 | 96 (0) | 142 (0) | 202 (0) |
| RF · margin | 0.9813 | 0.9814 | 0.9250 | 64 (0) | 86 (0) | 130 (0) |

The separate 1,347-label references have mean accuracy 0.9693 for LR and 0.9751 for RF. They are empirical comparisons without an acquisition curve. LR entropy and RF margin are extensions. A comparison that changes both the learner and the policy cannot identify either effect alone.

### Agreement with the historical four curves

| Method | Old accuracy | New accuracy | Old AULC | New AULC | Δ AULC pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR · margin | 0.9689 | 0.9689 | 0.9269 | 0.9269 | -0.0039 |
| LR · random | 0.9538 | 0.9538 | 0.8957 | 0.8957 | -0.0039 |
| RF · random | 0.9511 | 0.9511 | 0.8804 | 0.8804 | +0.0039 |
| RF · entropy | 0.9764 | 0.9764 | 0.8920 | 0.8920 | -0.0011 |

The historical report rounded to four decimals. A tiny difference from a rounded value is expected. The earlier workflow displayed integer crossing means. For example, a conditional mean of 352.5 can display as 352 with ties-to-even formatting. See [all split-level first crossings](learning_by_seed.csv) and [unrounded comparisons](learning.csv).

## Transfer, extra passes and failure modes

Within each architecture, the following contrasts are paired by split, in pp. Transfer means using LR-margin indices for training. Neither neural network selected any labels. Extra passes also increase executed depth, so these differences cannot be attributed to weight sharing alone.

| Network | Difference | Held fixed | Clean | A50 | S50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ConvNeXt | LR margin − uniform | pass 1 | +1.16 | -2.82 | -5.34 |
| ConvNeXt | LR margin − uniform | pass 2 | +1.07 | -3.26 | -6.51 |
| ConvNeXt | 2 − 1 passes | lr margin | -0.09 | -0.09 | -0.50 |
| ConvNeXt | 2 − 1 passes | random | 0.00 | +0.36 | +0.68 |
| ViT | LR margin − uniform | pass 1 | -5.38 | -4.79 | -3.17 |
| ViT | LR margin − uniform | pass 2 | -4.62 | -5.48 | -3.31 |
| ViT | 2 − 1 passes | lr margin | -0.40 | -0.19 | -0.69 |
| ViT | 2 − 1 passes | random | -1.16 | +0.50 | -0.55 |

[Split-level secondary contrasts](secondary_by_seed.csv) and [their dispersion](secondary.csv) cover both severities. The grid has one label budget for neural models. It cannot establish their label efficiency.

### Which digits break?

The primary networks under shifted half-drop. For each image, count the fraction of its 16 masked views classified incorrectly or as the specified wrong digit. These rates are averaged within its true class and then equally across splits.

| True digit | ViT error % | ViT confusion | Conv error % | Conv confusion |
| --- | ---: | ---: | ---: | ---: |
| 0 | 82.2 | 4 (20.1%) | 67.3 | 2 (14.3%) |
| 1 | 88.1 | 2 (16.6%) | 63.0 | 4 (18.9%) |
| 2 | 70.3 | 7 (15.6%) | 51.5 | 1 (13.4%) |
| 3 | 71.8 | 5 (14.2%) | 55.7 | 2 (13.6%) |
| 4 | 68.9 | 7 (14.4%) | 28.3 | 1 (7.4%) |
| 5 | 69.1 | 7 (14.2%) | 50.8 | 4 (10.4%) |
| 6 | 77.3 | 5 (19.0%) | 49.9 | 4 (16.0%) |
| 7 | 63.8 | 2 (11.3%) | 56.6 | 4 (19.9%) |
| 8 | 94.8 | 3 (19.6%) | 89.1 | 4 (18.3%) |
| 9 | 80.4 | 3 (18.2%) | 75.2 | 3 (17.2%) |

![Five-split mean row-normalized confusion matrices for shifted half-drop](confusion.png)

The [class table](neural_errors.csv) includes every class and severity. Estimates average the 16 views of each image before aggregating. Macro-F1 uses fractional confusion counts, with all ten classes weighted equally. The [summary](summary.csv) also records the pilot convention of averaging per-draw macro-F1. These nonlinear estimands can differ.

### Same area, different visible evidence

At 50% masking each pixel is hidden exactly eight times in either alignment. Every image therefore loses half its intensity on average. The mean absolute difference in the fraction of ink removed **within a paired draw** is 9.72 pp at 50% and 8.53 pp at 25%. Area matching does not equate the visible strokes or the location of wrapped edges.

![Paired errors and the percentage of ink hidden on the very same digit](examples.png)

For each direction of a classical disagreement on the aligned grid, the example is the first eligible split, test row and draw. For neural cases one model changes from correct to wrong when the mask shifts while the other stays correct. Both models must be correct on clean input and the hidden ink fraction must change. This selection illustrates possibilities. Frequency estimates use the whole sample. The [source IDs and zero-based draw numbers](examples.csv) reconstruct the examples. Inference used a zero fill, with brown used only to show hidden pixels.

## Compute and interpretation

| Learner | Pool | Passes | Device | Params | MACs | Fit s | Path s | µs/view | MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvNeXt | random | 1 | CUDA | 78,586 | 1,919,712 | 7.5367 | — | 10.06 | 88.7 |
| ConvNeXt | random | 2 | CUDA | 78,586 | 3,751,392 | 11.7488 | — | 9.37 | 109.0 |
| LR | LR margin | — | CPU | — | — | 0.0087 | 0.314 | 0.44 | — |
| LR | random | — | CPU | — | — | 0.0059 | 0.191 | 0.38 | — |
| RF | random | — | CPU | — | — | 0.1066 | 4.049 | 6.92 | — |
| RF | RF entropy | — | CPU | — | — | 0.1209 | 5.011 | 7.07 | — |
| ViT | random | 1 | CUDA | 77,290 | 1,280,320 | 12.3390 | — | 11.00 | 82.6 |
| ViT | random | 2 | CUDA | 77,290 | 2,132,288 | 18.6938 | — | 17.69 | 91.2 |

Median fit wall time per final model and median prediction time per view from a batch of clean and corrupted examples. For LR/RF the path column includes all fits and policy evaluation at the 41 budgets (initial fit plus 40 acquisition rounds), excluding test scoring. Neural network training excludes the prior cost of selecting its rows. MiB is the maximum allocated GPU memory during training across the indicated fits, excluding host memory and the CUDA allocator’s reserved cache. The network timer starts after CPU model construction and initial hashing. It includes device transfer, optimizer setup and all epochs. The classical fit timer excludes mask preparation. First-use library overhead and concurrent work affect timings.

One multiply–accumulate counts as one MAC. The estimate includes convolution, linear maps and both attention matrix products, and excludes nonlinearities, normalization and residual additions. The parameter counts include each shared tensor once. The two families are matched on trainable size, with different compute and feature grids. Classical costs are observed wall times. There is no claimed equivalence between tree operations and neural MACs. [All conditions and costs](costs.csv) include both supervised references.

The run used NVIDIA GeForce RTX 5090 Laptop GPU for the network cells and CPU for classical fits. It completed 1,400 classical fits and 40 neural fits. The 8,775,000 stored class predictions describe repeated views from 300 scored fits. They are not independent data points.

## Limits

- The test partitions and pilot effects were known before the extension. The experiment is exploratory. The main splits reuse the same 13-writer source and have no writer-level separation. No family-specific hyperparameters were optimized. The separate UCI writer panel is an exploratory follow-up.
- Each of the five splits contains 450 test images, with 2,250 appearances in total. Splits reuse test and training examples. Standard deviations describe split variation. Neither masks nor overlapping splits are independent sampling units. No null-hypothesis test or population interval is claimed.
- The simulated start has privileged access to classes. Real annotation costs and noise are unknown. Fixed-width small models, a single training recipe, black occluders and a toroidal offset make conclusions specific to these interventions. The clean performance gap and the changed strokes offer alternative explanations for shifted accuracy.
- These images come from the scikit-learn copy of the UCI digit test subset. This study repartitions that subset. It does not evaluate the original UCI train/test protocol. The paper that motivated the intervention evaluated ImageNet. Its findings are not evidence about these Digits classifiers.
