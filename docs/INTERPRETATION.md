# What could explain the reversal?

The unit of comparison is a pair of trained classifiers evaluated on the same test images and the same occluders. The clean learner did not see the test masks while acquiring labels. Losing an advantage under corruption is compatible with several mechanisms. It does not show that active learning generally fails.

## What survived a challenge

**All tile subsets.** Averaging every possible choice of eight tiles gives aligned gaps of −3.44 pp for LR and −4.70 pp for RF, both negative in every split. At quarter-drop, three individual RF signs differ from the 16-view estimates. In particular, the tiny mean aligned deficit of 0.17 pp changes sign when individual splits are left out. Its leave-one-out range is −0.65 to +0.85 pp. This [finite-mask analysis](../results/exact/RESULTS.md) removes mask sampling variability for the tested grids only.

**A different random pool.** The historical comparison uses ten class-informed labels plus 400 uniform draws. Replacing those 400 with eight additional independently drawn sets per split leaves the aligned half-drop contrast negative on average for both families. The shifted RF result is less stable. The deficit narrows from 1.59 to 0.72 percentage points and the active learner beats the new within-split average on two splits. See [redraw means and ranges](../results/report/random_controls_by_seed.csv).

**Feature scaling.** Refitting LR on the same rows using x/16 preserves the reversal. At half-drop the aligned deficit is 3.83 pp and the shifted deficit 4.58 pp. This argues against fitted standardization as a sufficient explanation. The intervention changes the effective regularization in input space, so it does not identify a pure scaling effect.

**Class prevalence.** The LR-margin and RF-entropy pools contain an average of 17.2 and 23.4 zeros, versus 42.6 in the uniform pool. They contain 68.2 and 64.4 eights, versus 40.6. Balanced training weights narrow some gaps without eliminating the aligned sign change. Reweighting the examples already acquired cannot recover absent within-class variation. See [pool composition](../results/report/pool_composition.csv) and [selection contrasts](../results/report/selection_effects.csv).

**Which examples within a class matter?** For RF the zeros contribute −2.84 pp and the threes −1.61 pp to a net aligned gap of −4.96 pp. For LR the two largest deficits come from sixes and threes. Other digits offset some losses. This decomposition describes where the gap occurs. It cannot prove that acquiring a particular additional zero would have prevented it.

**Choice of model and policy.** At 410 labels RF margin reaches 98.13% on clean images, yet its aligned half-drop accuracy falls 4.28 pp below RF random. The two LR policies finish at the same mean clean accuracy with materially different areas under the learning curve. Transferring LR-margin indices to the two-pass ConvNeXt gives +1.07 pp on clean data and −6.51 pp under shifted half-drop. An acquired set can transfer differently depending on the learner and evaluation distribution. The [secondary comparisons](../results/report/secondary.csv) separate transfer from additional passes.

## Counterexamples to a simple story

- In the registered 16-view quarter-drop comparison on the shifted grid, RF entropy **beats** uniform selection in all five splits by 1.50 pp on average. The interaction is still negative because the clean gain was larger. An interaction and a rank reversal are different events.
- At 210 labels, RF entropy has a small positive aligned half-drop advantage. At 410 it has a negative one. The sign depends on budget.
- In the main neural comparison the ViT wins on aligned half-drop in all five splits. ConvNeXt wins on shifted half-drop in all five. On both grids the two networks have low absolute performance. With identical random labels, ordinary RF beats ConvNeXt by 10.35 pp on shifted images, while losing 2.40 pp on clean images.
- Training with one masked copy lifts LR on the matching aligned grid and hurts it on shifted images. Merely doubling clean rows does not explain this pattern. In the [post-hoc crossover](../results/crossover/RESULTS.md), adding an aligned copy to LR margin improved aligned accuracy by 20.74 pp and reduced shifted accuracy by 1.44 pp at half-drop. Adding a shifted copy instead reduced aligned accuracy by 1.83 pp and improved shifted accuracy by 20.89 pp. Averaging the two matched-versus-mismatched contrasts gives +22.45 pp for LR margin and +7.79 pp for RF entropy. Both interventions use exactly the same labels. The [finite-mask analysis](../results/exact/RESULTS.md) separately checks whether 16 draws were atypical.

## Limits on the inference

The five partitions overlap. Multiple views of one digit share the same strokes. Neither nominal sample count provides independent replications. Giving each distinct image one vote leaves the primary Δ close to its equal-split value. That sensitivity check changes the weighting while retaining training dependence. The labels were already known for the warm start, real annotation costs were not measured, and the study did not test unseen writers explicitly.

At half-drop the paired aligned and shifted masks remove equal mean intensity per image only after averaging over complements. The typical absolute difference within an individual pair is 9.72 percentage points of original intensity. Translating the grid changes which strokes survive, and sometimes wraps a block across an edge. The intervention does not isolate tokenization from visibility, padding geometry or normalization.

A stronger external study would freeze a target distribution of occlusions, label cost and operating metric before collecting new writer-disjoint data. It would match the two neural families on both clean performance and training compute, compare tied and untied models at identical executed depth, use independent training seeds within each split, and reserve a new test population. None of those stronger claims is required for this benchmark.
