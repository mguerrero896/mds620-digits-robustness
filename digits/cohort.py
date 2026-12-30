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


class LabelOracle:
    """One independent, non-reusable annotation ledger per selection path."""

    __slots__ = ("__labels", "__seen")

    def __init__(self, labels):
        self.__labels = np.asarray(labels).copy()
        self.__seen = np.zeros(len(labels), dtype=bool)

    def reveal(self, indices):
        index = np.asarray(indices)
        if (
            index.ndim != 1
            or not index.size
            or index.dtype.kind not in "iu"
            or np.any(index < 0)
            or np.any(index >= self.__labels.size)
            or np.unique(index).size != index.size
            or self.__seen[index].any()
        ):
            raise ValueError("Queries must contain distinct, unseen training positions")
        self.__seen[index] = True
        return self.__labels[index].copy()
