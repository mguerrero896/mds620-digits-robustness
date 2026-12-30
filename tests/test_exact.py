"""Independent, synthetic checks. None of these tests fits the Digits dataset."""

import json
from math import comb
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

from digits import exact
from digits.classical import classifier
from digits.masks import make_views


@pytest.fixture(autouse=True)
def cpu():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="module")
def masks():
    return exact.all_masks()


@pytest.mark.parametrize("blocks", [4, 8])
def test_subsets_and_wrap_around(masks, blocks):
    level = 100 * blocks // 16
    a = masks[f"aligned{level}"].reshape(-1, 8, 8)
    b = masks[f"shifted{level}"].reshape(-1, 8, 8)
    assert len(a) == comb(16, blocks)
    assert len(set(map(bytes, np.packbits(a.reshape(-1, 64), axis=1)))) == len(a)
    assert (a.sum((1, 2)) == 4 * blocks).all()
    assert (b.sum(0) == comb(15, blocks - 1)).all()
    assert np.array_equal(a[:, -1, -1], b[:, 0, 0])
    for j in (0, 1, 32, 201, len(a) - 1):
        hidden = np.zeros((8, 8), dtype=bool)
        for r, c in zip(*np.nonzero(a[j]), strict=True):
            hidden[(r + 1) % 8, (c + 1) % 8] = True
        assert np.array_equal(hidden, b[j])
    bad = masks[f"aligned{level}"].copy()
    bad[0] = bad[1]
    with pytest.raises(ValueError, match="geometry"):
        exact.check_geometry(bad, blocks, 0)
    with pytest.raises(ValueError, match="geometry"):
        exact.check_geometry(a.reshape(-1, 64), blocks, 1)


def synthetic():
    rng = np.random.default_rng(186)
    x = rng.integers(0, 17, (426, 64)).astype(float)
    x[:, 3] = 7  # Nonzero constant pixel exercises the scaler's zero-variance path.
    y = rng.choice([1, 3, 8], size=len(x))
    return SimpleNamespace(
        train=rng.permutation(421),
        x_train=x[:-5],
        y_train=y[:-5],
        test=np.arange(421, 426),
        x_test=x[-5:],
        y_test=y[-5:],
    )


@pytest.mark.parametrize("family", ["lr", "rf"])
def test_exact_counts_equal_ordinary_masked_predictions(masks, family):
    data = synthetic()
    est = classifier(family, trees=7).fit(data.x_train[:80], data.y_train[:80])
    x, y = data.x_test, data.y_test
    extra = x.copy()
    counts, costs = exact.count_views(family, est, x, y, masks)
    assert np.array_equal(x, extra)
    assert costs["method"] == ("scaled_pixels" if family == "lr" else "pure_leaf_votes")
    assert costs["benchmark_predictions"] == 4 * 29380
    assert costs["predictions"] == 5 * 29380
    for row, hidden in zip(counts, masks.values(), strict=True):
        for i, img in enumerate(x):
            predictions = est.predict(img * (~hidden))
            assert row[i] == np.count_nonzero(predictions == y[i])


def test_impure_leaves_use_exact_probabilities():
    x = np.ones((5, 64))
    mixed = RandomForestClassifier(n_estimators=3, bootstrap=False).fit(x, [1, 1, 2, 2, 2])
    method, predict = exact.predictor("rf", mixed)
    assert method == "direct"
    assert predict(x, np.ones((2, 64), dtype=bool)).tolist() == [2] * 10


def test_refit_requires_exact_pilot_and_selected_training_order(monkeypatch):
    data = synthetic()
    take = np.arange(11, 421)
    ids = data.train[take]
    pixels = make_views(data.x_test, 3).pixels
    known = classifier("lr").fit(data.x_train[take], data.y_train[take])
    pilot = known.predict(pixels.reshape(-1, 64)).reshape(65, -1)
    seen = []
    oracle = exact.LabelOracle

    class Spy(oracle):
        def reveal(self, indices):
            seen.append(indices.copy())
            return super().reveal(indices)

    monkeypatch.setattr(exact, "LabelOracle", Spy)
    _, costs = exact.refit(data, ids, "lr", pilot, pixels)
    assert costs["matched_predictions"] == pilot.size
    assert len(seen) == 1 and np.array_equal(seen[0], take)
    for bad in (ids[::-1], ids[1:], np.r_[ids[1:], data.test[0]]):
        with pytest.raises(ValueError, match="410 acquired"):
            exact.refit(data, bad, "lr", pilot, pixels)
    pilot[-1, -1] = 99
    with pytest.raises(ValueError, match="Refit differs"):
        exact.refit(data, ids, "lr", pilot, pixels)


def test_optimal_path_must_match_classes_even_when_both_wrong(monkeypatch):
    class Constant:
        def predict(self, pixels):
            return np.ones(len(pixels))

    def wrong(x, mask):
        return np.zeros(len(x) * len(mask))

    monkeypatch.setattr(exact, "predictor", lambda m, clf: ("wrong", wrong))
    with pytest.raises(ValueError, match="predictions disagree"):
        exact.count_views("rf", Constant(), np.ones((2, 64)), np.array([8, 8]), {"a": [True]})


def synthetic_rows(n, size):
    rows = []
    for seed in range(n):
        for model, selection in exact.ENDPOINTS:
            active = selection != "random"
            for view, views in exact.VIEWS.items():
                clean = view == "clean"
                views16 = 1 if clean else 16
                image_id = np.arange(size) + seed
                # All active fits win on clean and sampled images. With all masks,
                # repeated image 1 favors active. Exclusive images favor random.
                win = image_id == 1
                rows.append(
                    pd.DataFrame(
                        dict(
                            seed=seed,
                            model=model,
                            selection=selection,
                            image_id=image_id,
                            view=view,
                            correct=active if clean else (win == active) * views,
                            views=views,
                            correct16=active * views16,
                            views16=views16,
                        )
                    )
                )
    return pd.concat(rows, ignore_index=True).astype({"correct": "int64"})


def test_exact_ties_and_overlapping_images_have_different_weights():
    table = exact.contrasts(synthetic_rows(2, 2))
    case = table[(table.model == "lr") & (table.view == "aligned50")]
    assert case[case.scope == "split"].delta_pp.tolist() == [0, 0]
    assert case[case.scope == "omit"].delta_pp.tolist() == [0, 0]
    mean = case[case.scope == "mean"].iloc[0]
    assert mean.delta_pp == 0 and not mean.sign_change
    assert mean.minus_clean_pp == -100 and mean.discrepancy_pp == -100
    distinct = case[case.scope == "distinct"].iloc[0]
    assert distinct.delta_pp == pytest.approx(-100 / 3)
    assert distinct.minus_clean_pp == pytest.approx(-400 / 3)
    assert distinct.sign_change


def test_rebuild_report_and_detect_resealed_tampering(tmp_path, monkeypatch):
    from digits.artifacts import seal, sha256

    frame = synthetic_rows(5, 450)
    metadata = frame.drop(columns=["correct"])
    costs = metadata[["seed", "model", "selection"]].drop_duplicates().reset_index(drop=True)
    costs = costs.assign(
        method=np.where(costs.model == "lr", "scaled_pixels", "pure_leaf_votes"),
        fit_seconds=0.1,
        pilot_seconds=0.1,
        predict_seconds=0.5,
        predictions=450 * 29380,
        matched_predictions=450 * 65,
        benchmark_predictions=4 * 29380,
        benchmark_direct_seconds=0.2,
        benchmark_used_seconds=0.111,
    )
    counts = exact.check_records(frame, costs, metadata)
    assert counts["predictions"] == 264420000
    assert counts["matched_predictions"] == 585000
    monkeypatch.setattr(exact, "load_inputs", lambda base, fit: (metadata, []))
    monkeypatch.setattr(exact, "provenance", lambda base: {})
    frame.to_csv(tmp_path / "counts.csv", index=False)
    costs.to_csv(tmp_path / "costs.csv", index=False)
    for name, content in exact.render(frame, costs, 2).items():
        (tmp_path / name).write_bytes(content.encode())
    config = dict(provenance={}, views=exact.VIEWS, threads=1, workers=1, device="cpu")
    seal(tmp_path, config, counts, 2)
    assert exact.audit(tmp_path, tmp_path) == counts
    bad = tmp_path / "contrasts.csv"
    bad.write_bytes(bad.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Changed exhaustive"):
        exact.audit(tmp_path, tmp_path)
    path = tmp_path / "manifest.json"
    seal_data = json.loads(path.read_bytes())
    seal_data["files"][bad.name] = sha256(bad)
    path.write_bytes(json.dumps(seal_data).encode())
    with pytest.raises(ValueError, match="Cannot reproduce contrasts"):
        exact.audit(tmp_path, tmp_path)
    frame.loc[0, "correct"] = -1
    with pytest.raises(ValueError, match="Invalid exhaustive"):
        exact.check_records(frame, costs, metadata)
