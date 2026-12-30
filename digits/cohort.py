"""Split generation and the simulated annotation boundary."""

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedShuffleSplit


@dataclass(frozen=True)
class Cohort:
    train: np.ndarray
    test: np.ndarray
    initial: np.ndarray
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray


def cohort(seed: int) -> Cohort:
    x, y = load_digits(return_X_y=True)
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train, test = next(split.split(x, y))
    train_y = y[train]
    # Simulation privilege only. This step is not a blind cold start.
    rng = np.random.RandomState(seed)
    initial = np.array(
        [
            rng.choice(np.flatnonzero(train_y == digit), size=1, replace=False)[0]
            for digit in range(10)
        ]
    )
    return Cohort(train, test, initial, x[train], x[test], train_y, y[test])


def positions(values, *, size, count=None):
    """Canonicalize one batch before NumPy can interpret booleans or negative offsets."""
    raw = np.array(values, copy=True)
    if (
        raw.ndim != 1
        or raw.dtype.kind not in "iu"
        or not raw.size
        or (count is not None and raw.size != count)
        or raw.min() < 0
        or raw.max() >= size
        or np.unique(raw).size != raw.size
    ):
        raise ValueError("Expected exactly the requested number of distinct pool positions")
    batch = raw.astype(np.intp, copy=False)
    batch.flags.writeable = False
    return batch


class LabelOracle:
    """One independent, non-reusable annotation ledger per selection path."""

    __slots__ = ("__labels", "__seen")

    def __init__(self, labels):
        self.__labels = np.asarray(labels).copy()
        self.__seen = np.zeros(len(labels), dtype=bool)

    def reveal(self, indices):
        index = positions(indices, size=len(self.__seen))
        if self.__seen[index].any():
            raise ValueError("An annotation has already been spent on this sample")
        self.__seen[index] = True
        return self.__labels[index].copy()
