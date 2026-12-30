# Public evaluation data

**E. Alpaydin and C. Kaynak (1998).** [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The two original tabular files are redistributed here with lossless gzip compression. Their contents and order are unchanged after decompression. UCI and the authors do not endorse this analysis. The study generates occluded views and reverses the usual role of the training partition for a separate evaluation. All training and selection still use [scikit-learn Digits](https://scikit-learn.org/1.8/modules/generated/sklearn.datasets.load_digits.html).

| File in the [UCI distribution](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip) | Rows | Use | SHA-256 of original bytes |
| --- | ---: | --- | --- |
| `optdigits.tes` | 1,797 | Check against scikit-learn | `6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8` |
| `optdigits.tra` | 3,823 | Additional evaluation only | `e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd` |

The distribution downloaded on 2026-12-30 had SHA-256 `0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0`. Each record has 64 intensities in row-major order followed by a digit label. The [source documentation](https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.names) describes the disjoint writer cohorts. No writer-level identifier is present in either table. See the [analysis plan](../docs/WRITERS_PLAN.md).
