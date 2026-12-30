"""Executable behavior pinned from the clean pilot, with adversarial interface checks."""

import inspect

import numpy as np
import pytest

from digits.classical import active_learning_loop, classifier
from digits.cohort import LabelOracle, cohort
from digits.policies import query_entropy_sampling, query_margin_sampling, query_random


@pytest.mark.parametrize("seed", range(5))
def test_disjoint_stratification_and_warm_start(seed):
    data = cohort(seed)
    assert (len(data.train), len(data.test)) == (1347, 450)
    assert np.array_equal(np.sort(np.r_[data.train, data.test]), np.arange(1797))
    assert np.array_equal(data.y_train[data.initial], np.arange(10))
    np.testing.assert_array_equal(cohort(seed).initial, data.initial)


def test_pilot_fixture_in_training_order():
    data = cohort(0)
    assert data.train[:3].tolist() == [447, 836, 1749]
    assert data.test[:3].tolist() == [1364, 1579, 1023]
    assert data.train[np.sort(data.initial)].tolist() == [
        889,
        883,
        1409,
        1282,
        1577,
        552,
        60,
        1243,
        1578,
        1419,
    ]


def _kwargs():
    data = cohort(0)
    return dict(
        x=data.x_train,
        oracle=LabelOracle(data.y_train),
        initial=data.initial,
        family="lr",
        policy="margin",
        seed=0,
        trees=100,
    )


def test_four_original_calls_would_fail_without_explicit_budgets():
    for family, policy in (
        ("lr", "margin"),
        ("lr", "random"),
        ("rf", "entropy"),
        ("rf", "random"),
    ):
        params = _kwargs() | dict(family=family, policy=policy)
        with pytest.raises(TypeError, match="n_iterations.*batch_size"):
            active_learning_loop(**params)
        inspect.signature(active_learning_loop).bind(**params, n_iterations=40, batch_size=10)


def test_refit_and_clean_pilot_trace():
    data = cohort(0)
    records = list(active_learning_loop(**_kwargs(), n_iterations=2, batch_size=10))
    assert [len(r.indices) for r in records] == [10, 20, 30]
    assert len({id(r.estimator) for r in records}) == 3
    for r, hits in zip(records, [260, 274, 322], strict=True):
        assert (r.estimator.predict(data.x_test) == data.y_test).sum() == hits
        assert len(set(r.indices)) == len(r.indices)
        np.testing.assert_allclose(r.estimator[0].mean_, data.x_train[r.indices].mean(axis=0))
        np.testing.assert_array_equal(data.y_train[r.indices], r.labels)


def test_policies_are_blind_and_stable():
    for f in (query_margin_sampling, query_entropy_sampling):
        assert tuple(inspect.signature(f).parameters) == ("probabilities", "batch_size")
        probs = np.array([[1.0, 0, 0], [0.34, 0.33, 0.33], [0.34, 0.33, 0.33], [0.55, 0.45, 0.0]])
        before = probs.copy()
        assert f(probs, 2).tolist() == [1, 2]
        np.testing.assert_array_equal(probs, before)
    assert tuple(inspect.signature(query_random).parameters) == ("pool_size", "batch_size", "seed")
    assert (
        query_random(80, 10, 4031).tolist()
        == np.random.RandomState(4031).choice(80, size=10, replace=False).tolist()
    )


@pytest.mark.parametrize("indices", [[1, 1], [-1], [5], [1.2], [True], [], [[2]]])
def test_invalid_query_is_atomic(indices):
    oracle = LabelOracle(np.array([5, 4, 3, 2, 1]))
    with pytest.raises(ValueError):
        oracle.reveal(indices)
    assert oracle.reveal([1, 2]).tolist() == [4, 3]
    with pytest.raises(ValueError):
        oracle.reveal([3, 1])
    assert oracle.reveal([3]).tolist() == [2]


def test_duplicate_warm_start_and_overdraw_are_refused():
    params = _kwargs()
    params["initial"][1] = params["initial"][0]
    with pytest.raises(ValueError):
        list(active_learning_loop(**params, n_iterations=1, batch_size=10))
    with pytest.raises(ValueError):
        list(active_learning_loop(**_kwargs(), n_iterations=134, batch_size=10))


def test_classifier_contract():
    lr = classifier("lr")
    rf = classifier("rf")
    assert (lr[1].C, lr[1].solver, lr[1].max_iter, lr[1].random_state) == (1.0, "lbfgs", 2000, 0)
    assert (rf.n_estimators, rf.n_jobs, rf.random_state) == (100, 1, 0)


@pytest.mark.parametrize(
    "response",
    [
        [-1, 1, 2],
        [0, 1, 1],
        [0, 1, 1337],
        [0, 1, 2, 3],
        [0],
        np.ones(1337, dtype=bool),
        [[0, 1, 2]],
        [0.0, 1.0, 2.0],
        np.array([1, 2, 2**64 - 1], dtype=np.uint64),
    ],
)
def test_hostile_policies_cannot_change_a_budget(monkeypatch, response):
    from digits.classical import RULES

    params = _kwargs()
    monkeypatch.setitem(RULES, "margin", lambda _, n: response)
    path = active_learning_loop(**params, n_iterations=1, batch_size=3)
    first = next(path)
    with pytest.raises(ValueError):
        next(path)
    # A rejected batch cannot spend even a single additional annotation.
    unlabelled = np.setdiff1d(np.arange(len(params["x"])), first.indices)
    assert len(params["oracle"].reveal(unlabelled)) == len(params["x"]) - 10


@pytest.mark.parametrize("n,b", [(True, 1), (1, True), (2.5, 10), (1, 0), (-1, 5), (1, 3.5)])
def test_budget_requires_nonnegative_integral_counts(n, b):
    with pytest.raises(ValueError):
        next(active_learning_loop(**_kwargs(), n_iterations=n, batch_size=b))


def test_acquisition_never_depends_on_hidden_labels_for_next_batch():
    a = _kwargs()
    b = _kwargs()
    hidden = np.setdiff1d(np.arange(len(a["x"])), a["initial"])
    perturbed = cohort(0).y_train.copy()
    perturbed[hidden] = (perturbed[hidden] + 1) % 10
    b["oracle"] = LabelOracle(perturbed)

    def second(params):
        path = active_learning_loop(**params, n_iterations=1, batch_size=10)
        next(path)
        return next(path)

    left, right = second(a), second(b)
    np.testing.assert_array_equal(left.query, right.query)
    assert not np.array_equal(left.labels, right.labels)
