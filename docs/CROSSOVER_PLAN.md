# Exploratory follow-up on the augmentation grid

This question arose **after** the first full run. In the aligned-copy intervention, LR improved markedly on aligned half-drop but declined on shifted half-drop. RF improved more on aligned than shifted images. These observations motivated the following attempt to falsify a general occlusion benefit. The primary design, thresholds, grids and analysis remain unchanged. This is an unregistered follow-up on reused images.

## Intervention and estimand

Use the same four historical learners, five splits and 410 acquired rows in the same order. Add exactly one 25% masked training copy per original as before. For **20 additional fits**, translate the existing independent training masks by (+1,+1) circularly instead of leaving them aligned. Keep images fixed. Generate them from [810621, split] over all 1,347 training positions, then index by the acquired rows. No evaluation mask enters the intervention. Reuse the original aligned-copy scores as the other arm. Compare clean, aligned and shifted accuracies on the same 450 test rows and 16 views at both severities. Save fit times and per-view predictions.

For each split, learner and severity, let AA, AS, SA and SS denote accuracy with the training grid first and evaluation grid second. Use the mean same-grid advantage in points, 50 × [(AA − SA) + (SS − AS)]. Positive values favor aligning the training and test occluders. Report both components, clean cost and all five signs, even if the effect is negative. Compare with the no-copy scores. An equal-row-count clean duplicate control is already in the main experiment. This contrast cannot separate grid position from stroke content or edge wraparound. It does not alter the recommendation or select a deployment recipe.
