# One additional evaluation panel from different writers

**Status** · Separate falsification study specified after seeing the Digits results and before scoring the extra panel. The primary study, budget, splits, transformations and decision remain frozen in [the original plan](PROTOCOL.md). These data will be used for evaluation only, with no tuning or further acquisition.

## Why test another panel?

The five familiar test splits reuse images and handwriting. The [UCI description](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) assigns the 1,797 rows of `optdigits.tes` to 13 writers and the 3,823 rows of `optdigits.tra` to 30 other writers. Verify the test file against scikit-learn in order, including labels. Compute the number of unique pixel rows, cross-file matches, and label conflicts. If pixels overlap, retain the declared full panel and also report the result excluding overlapping pixels. Stop if the files or their interpretation cannot be verified.

Use the larger partition in the reverse of its official role. It is a single additional evaluation panel from the same collection. Writer separation relies on UCI's account. The distributed tables do not provide identifiers for writer-level inference. No claim of representativeness beyond this source is justified.

## Frozen comparison

1. Recover the original acquired IDs for each of the five seeds. Refit standard LR margin, LR uniform, RF entropy and RF uniform at 410 labels. Replay the two-pass ViT and ConvNeXt trained on the identical uniform sets. Use the frozen settings, order and seeds. No fitting, preprocessing estimates, class-informed initialization or model selection may involve the extra images.
2. Require exact original-panel class-prediction agreement for all 30 replays and identical final parameters by digest for the ten networks. If this fails, stop. Release new-panel scores only for a complete, matched grid.
3. Keep the same clean and paired 25% and 50% masks, generator recipe, complements, toroidal (+1,+1) shift and aggregation. A shared random-stream prefix across panels is intentional. Within each original seed the same masks are used across models. Each image has equal weight after averaging over views. Report accuracy and macro-F1 as in the original study.
4. For each family separately, the clean-to-aligned reversal carries over only if the mean clean active advantage is strictly positive **and** the mean aligned 50% active advantage is strictly negative. Report the shifted contrast separately, the interactions, every seed and counterexamples. A negative interaction alone is insufficient.
5. For neural models, check whether the mean paired Δ is positive at 50%. Separately apply the same shifted accuracy, clean accuracy and consistency gates for comparison. These checks do not revise the original recommendation. Record absolute accuracies.
6. As a sensitivity check compute accuracy with ten equally weighted digit classes. This fixed target helps assess the role of differences in digit prevalence. Keep the empirical distribution as the main estimand.

Each of the 3,823 images is shared across the five paired sets of fits. Average over these five equally. Any variation across them reflects training and mask variation conditional on one panel. No independent-panel inference, writer-level confidence intervals or hypothesis tests. Report all outcomes whether or not they agree with the pilot.
