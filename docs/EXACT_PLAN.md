# Finite-mask sensitivity check

This addendum was written after the four clean/occluded pilot pairs were known and before fitting any models for the exhaustive check. It leaves [the frozen main design](PROTOCOL.md), its 16-view estimates and the architecture decision untouched. The motivation comes from the already observed reversal. The calculation is exploratory.

## Question

Does the change in sign for clean versus aligned half-drop performance persist when the Monte Carlo draw of tiles is removed? Also check the quarter-drop and shifted conditions. Refutation would be an active-minus-random contrast at or above zero under aligned half-drop in either family on the five-split mean, given a positive clean contrast in that family. Report all split contrasts and departures from the 16-view estimates including contrary signs.

## Design

1. Take the recorded five sets of clean training and test row IDs from a verified full run. Refit each of the four classical policies' final learners at exactly 410 labels from its saved pool using the same code and training order. This step requires 20 fresh fits, with no new labels, optimizer choices or acquisition. Require predictions on clean images and the complete 16-view pilot protocol to match the saved predictions exactly before counting the exhaustive results.
2. Enumerate every subset of four and of eight tiles in a 4 × 4 grid, once each. There are 1,820 and 12,870 equiprobable subsets respectively. No symmetry reduction or stochastic approximation. Pair each with the same (+1,+1) toroidal shift. Only the mask moves. Zero is inserted before standardization.
3. Save integer correct counts per source image, model, split, severity and alignment, total views and elapsed cost. Aggregate fractions within image then within split. For each family, report active minus uniform accuracy and subtract its clean advantage in percentage points. Compare to the 16-view estimates, giving all signed discrepancies. Give distinct-image and leave-one-split-out checks. The population of source images and fitted classifiers is unchanged. Exhaustion removes uncertainty about the mask average conditional on those images, classifiers and geometry, never population uncertainty.
4. Check mask uniqueness, coverage, complements, cardinality, tile order and shifted pixel placement against an independent small construction. Benchmark any optimized path against ordinary masked-image prediction. Use only CPU workers bounded by an explicit CLI option. Save source and input digests. No extra neural contrast or architecture recommendation is drawn from this check.
