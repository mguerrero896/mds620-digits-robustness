# Origin, credit and scope

## From a course study to an independent extension

Miguel Guerrero and Oscar Martinez developed the original clean-data active-learning study for MDS620, Probabilistic Artificial Intelligence, Assessment 2. Guerrero worked on logistic regression and margin sampling. Martinez worked on random forests and entropy sampling. Both policies had a uniform baseline and a fully supervised reference. Credit for the shared study does not imply that both authors reviewed or endorsed the later work.

The supplied follow-up pilot corrected the loop calls and added paired aligned and shifted masks to the six classical conditions. This repository adds a restricted acquisition interface, independent replays, two crossed acquisition rules, class and preprocessing controls, transfer and augmentation experiments, a 40-cell neural comparison, a complete enumeration of classical occlusion masks, a training-mask crossover and an additional evaluation panel from 30 other writers. The software and analyses were developed with AI coding and independent review agents. They remain exploratory and have not undergone external peer review.

No submitted notebook, private report, student ID, lecture material, cached model, credential or original work order is needed to run this repository. The original files and private audit are separate. No distribution license has been granted here for the joint submission.

## What was actually checked

- The clean notebook matched the expected SHA-256. Four calls omitted both required parameters. The stored notebook indicated cache loads. Isolating the original definition and calls reproduced four binding errors without reading a serialized cache. The pilot supplied both `n_iterations=40` and `batch_size=10` via one call path.
- The requested final report PDF could not be located. Two identical Word report copies supplied Tables 1 and 2. A differently named PDF gave different scores and was excluded. The reference numbers in this project come from the matching tables and were checked against the pilot.
- A separate Python 3.10.11, NumPy 2.2.6, scikit-learn 1.7.2 replay executed the original selected definitions with explicit arguments, unused full-label policy inputs removed and a single forest worker. SciPy, joblib and threadpoolctl were pinned to compatible locally available versions. Their original versions were unconfirmed. This was a behavioral reproduction.
- The pilot was executed from cleared outputs in another empty directory. Its seven code cells ran under Python 3.12.12 with NumPy 2.3.5 and scikit-learn 1.8.0. The pilot metadata had listed Python 3.12.16. The fresh split file was identical, and the values in the four numeric pilot tables matched. CSV line endings differed.
- Across the historical and new implementations, all 820 clean accuracy and macro-F1 pairs and all ten supervised reference pairs matched. All 800 non-initial query batches agreed in order, and all 20 warm starts agreed as sets. Initialization is now logged in class order, while fitting preserves original training order.
- The two random methods reached 95% in only four of five splits. The original integer formatting hid the half-label in the LR conditional mean of 352.5. The RF conditional mean was 310. Computing gains from already rounded table entries can also change the last displayed decimal.

## Data and transformations

The input is [scikit-learn’s Digits dataset](https://scikit-learn.org/1.8/modules/generated/sklearn.datasets.load_digits.html), distributed with the library. It contains 1,797 grayscale images with 64 entries in [0, 16] and labels 0 through 9. Scikit-learn describes it as a copy of the test subset of the original UCI data. This study repartitions that subset, which rules out direct comparison with the original UCI evaluation.

Credit goes to E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study splits the data and modifies example images by zeroing selected pixels. Figures tint occluded pixels to distinguish them from true background. The repository contains row IDs, derived statistics, predictions and selected examples. [The original UCI tables](../data/README.md) are included under their own license in losslessly compressed form. The [additional panel](WRITERS_PLAN.md) reverses the UCI training file’s usual role and uses it exclusively for evaluation.

## Sources and judgments

- [Yang, Moon and Bhattad, Figure 18](https://arxiv.org/html/2612.37755v1#A4.F18) and [Table 12](https://arxiv.org/html/2612.37755v1#A4.T12) motivate comparing patch alignment and retention. Their ImageNet comparison used a different scale, task and number of passes. The [protocol](PROTOCOL.md) specifies every Digits adaptation.
- [Farquhar, Gal and Rainforth (2021)](https://arxiv.org/abs/2101.11665) explain how acquisition can alter a training distribution and why effects can go in either direction. The class weights here use observed class counts. They do not implement propensity correction.
- [Tifrea, Clarysse and Yang (2023)](https://proceedings.mlr.press/v202/tifrea23a.html) establish conditions under which margin sampling can underperform passive sampling. Their high-dimensional logistic analysis cannot establish the cause of an occlusion interaction in ten-class Digits.
- [Naseer et al. (2021)](https://papers.neurips.cc/paper/2021/hash/c404a5adbf90e09631678b13b05d9d7a-Abstract.html) provide evidence for strong transformer occlusion performance in other regimes. This is a reason to keep the present finding specific to the training recipe, grid and data.

The [GitHub README guide](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes) informed the entry points and relative links. [GitHub’s security guidance](https://docs.github.com/en/actions/reference/security/secure-use) informed pinned actions, read-only repository permissions and the absence of workflow secrets.
