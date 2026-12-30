"""Clean acquisition paths. Evaluation lives outside this module."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .cohort import positions
from .policies import query_entropy_sampling, query_margin_sampling, query_random

HISTORICAL = (("lr", "margin"), ("lr", "random"), ("rf", "entropy"), ("rf", "random"))
CROSSED = (("lr", "entropy"), ("rf", "margin"))
RULES = {"margin": query_margin_sampling, "entropy": query_entropy_sampling}


def selection_name(family, policy):
    return "random" if policy == "random" else f"{family}_{policy}"


def classifier(family, *, trees=100):
    if family == "lr":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=0),
        )
    if family == "rf":
        return RandomForestClassifier(n_estimators=trees, n_jobs=1, random_state=0)
    raise ValueError(f"Unknown learner {family!r}")


@dataclass(frozen=True)
class Round:
    indices: np.ndarray
    labels: np.ndarray
    query: np.ndarray
    estimator: object
    fit_seconds: float
    query_seconds: float


def active_learning_loop(
    x, oracle, initial, *, family, policy, seed, n_iterations, batch_size, trees=100
):
    """Yield each fresh fit. Neither scores nor test labels enter this loop."""
    if any(
        isinstance(v, bool) or not isinstance(v, (int, np.integer))
        for v in (n_iterations, batch_size)
    ):
        raise ValueError("Round and batch sizes must be integer counts")
    n_iterations, batch_size = int(n_iterations), int(batch_size)
    initial = positions(initial, size=len(x), count=10)
    if n_iterations < 0 or batch_size <= 0 or len(initial) + n_iterations * batch_size > len(x):
        raise ValueError("Invalid acquisition budget")
    if policy not in (*RULES, "random"):
        raise ValueError("Unknown acquisition policy")
    known = np.full(len(x), -1, dtype=np.int64)
    query = initial
    query_seconds = 0.0
    for t in range(n_iterations + 1):
        known[query] = oracle.reveal(query)
        acquired = np.flatnonzero(known >= 0)
        labels = known[acquired]
        estimator = classifier(family, trees=trees)
        start = perf_counter()
        estimator.fit(x[acquired], labels)
        yield Round(
            acquired.copy(),
            labels.copy(),
            query.copy(),
            estimator,
            perf_counter() - start,
            query_seconds,
        )
        if t == n_iterations:
            break
        start = perf_counter()
        pool = np.flatnonzero(known < 0)
        if policy == "random":
            offsets = query_random(len(pool), batch_size, seed * 1000 + t + 1)
        else:
            probabilities = estimator.predict_proba(x[pool])
            offsets = RULES[policy](probabilities, batch_size)
        query = pool[positions(offsets, size=len(pool), count=batch_size)]
        query_seconds = perf_counter() - start
