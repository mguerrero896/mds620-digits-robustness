# Evidence and data dictionary

The [raw directory](../results/raw) contains one full experiment. The [report](../results/report/REPORT.md) derives its tables and figures from those files. Separate [exhaustive](../results/exact/RESULTS.md), [training-grid](../results/crossover/RESULTS.md) and [writer-panel](../results/writers/RESULTS.md) analyses have their own manifests. Main training and test row IDs are zero-based indices in the original scikit-learn array. IDs never identify people.

## Trace one result

For split 0, the two-pass uniformly selected ViT at 410 labels has fit ID `s0_vit_random_p2_standard_410`. Look it up in `scores.csv`, `costs.csv`, `epochs.csv` and `class_errors.csv`. The same key opens one unsigned-byte prediction array in `predictions.npz`. Recorded endpoint counts and scores can be checked without saved model weights. The notebook uses the same verification path as the CLI.

| Raw artifact | Meaning |
| --- | --- |
| `manifest.json` | Data encoding and digest, configuration and source digests, Git commit if available, versions, hardware, counts, start and elapsed time |
| `config.json` | Effective run plan, including seeds, decisions, optimizer settings and scope |
| `splits.json` | Ordered training and test IDs, plus the warm start in class order |
| `acquisitions.json` | Class-ordered warm start then 40 query batches in returned order, keyed by split and strategy |
| `pools.json` | Final IDs in original training order, including full supervision and additional random draws |
| `curves.csv` | 1,230 clean budget checkpoints with fit and acquisition times, six conditions × 41 budgets × five splits |
| `costs.csv` | 300 scored fits, including intermediate budgets, controls, references and neural fits. Pool hash uses signed 64-bit little-endian global IDs in fitting order |
| `scores.csv` | Five estimates per scored fit. Accuracy, macro-F1, per-draw macro-F1, retention and removed ink are fractions |
| `epochs.csv` | Learning rate and training cross-entropy at all 120 epochs for each of 40 networks |
| `predictions.npz` | Predicted classes 0–9, one 65 × 450 array per scored fit. Read with `allow_pickle=False` |
| `removed_ink.npz` | Fraction of summed nonnegative intensity removed. One 65 × 450 float array per split |
| `class_errors.csv` | One row per fit, view and true digit. Support counts images. Columns `p0`–`p9` are row-normalized prediction frequencies |

## Array layout

Rows below are zero-based and inclusive. Columns follow that split’s test order. A shifted row is paired with the same draw number and the same test image in its aligned block. At 50% the last eight draws complement the first eight in each orientation. The shifted mask wraps around the image. Pixels outside a wrapped edge are never discarded.

| Rows | View | Number of pixels hidden |
| --- | --- | ---: |
| 0 | clean | 0 |
| 1–16 | aligned25 | 16 |
| 17–32 | shifted25 | 16 |
| 33–48 | aligned50 | 32 |
| 49–64 | shifted50 | 32 |

For every nonblank image under half-drop, mean hidden intensity is exactly 50% in both orientations. The 16 outcomes of one image are dependent. The primary calculation averages correctness across draws within image and then across images. Macro-F1 is calculated from the resulting fractional confusion counts. The pilot’s per-draw mean of macro-F1 is kept as a separate estimator. Retention divides each split’s masked accuracy by that split’s clean accuracy before reporting means.

## Conditions

- `selection` names the source of the training labels. `lr_margin`, `rf_entropy`, `lr_entropy`, and `rf_margin` specify the acquiring learner and rule. `random` is the one shared historical trajectory. `random_0` through `random_7` are endpoint controls. `full` spends 1,347 labels.
- `model` is the fitted learner. `passes` is zero for classical models. In neural rows, `lr_margin` always means transfer. The network never queries labels.
- `standard` uses the baseline recipe. `fixed` replaces the fitted scaler with x/16. `duplicate` duplicates clean rows. `masked_copy` appends one independent training corruption per row. `balanced` sets class weights from the acquired labels. `transfer` switches the downstream classical learner. `redraw` is a uniform endpoint control.
- The 1,400 classical fits comprise 1,230 acquisition fits, 10 supervised references, 70 intervention fits, 10 cross-learner transfers and 80 random redraw fits. Scoring at 110, 210, 310 and 410 reuses the appropriate fresh fit from the curve. The 20 exhaustive refits and 20 post-hoc shifted-copy fits are additional.

## Useful derived tables

[Learning by split](../results/report/learning_by_seed.csv) preserves never-reached thresholds as blanks. [Reversal by split](../results/report/reversal_by_seed.csv) separates negative interactions from literal sign changes. [Image sensitivity](../results/report/image_sensitivity.csv) provides equal-split and distinct-ID summaries. [Network results](../results/report/primary.csv), [decision](../results/report/decision.json) and [secondary differences](../results/report/secondary_by_seed.csv) retain the pairing. Fields ending in `_pp` are percentage points. The five view columns in the reversal file are also percentage-point contrasts. The five accuracy columns per network in the primary file are fractions.

The exact supplement saves **integer counts** in [counts.csv](../results/exact/counts.csv). Each row represents one source image, split, method and view. The crossover stores 20 shifted-training prediction arrays and [paired results](../results/crossover/per_seed.csv). Both analyses preserve the main numerical evidence.

## Additional writer panel

[Thirty replays](../results/writers/replays.csv) add 20 classical fits and ten two-pass neural fits. The replay file contains the original predictions’ digest over C-order unsigned-byte arrays. It also records the final network digests and times. [Panel predictions](../results/writers/predictions.npz) preserve the 65-row scheme. The 3,823 columns follow the **UCI training file's original order** for every fit, with no data from that file entering any training step.

[Scores](../results/writers/scores.csv) include balanced accuracy, the mean of the ten per-class recalls. [Effects](../results/writers/effects.csv) and [equal-class effects](../results/writers/balanced_effects.csv) give paired percentage-point differences. [Checks](../results/writers/checks.json) contains the sign criteria and the original gates evaluated with 3,823 clean and 61,168 masked outcomes per fit and grid. These counts describe coverage only. All five sets of fits share one panel.
