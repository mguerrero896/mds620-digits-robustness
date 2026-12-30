"""Synthetic grid crossover. Never fit an estimator or load the Digits dataset."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from digits import crossover as cross
from digits.artifacts import sha256, write_csv, write_json
from digits.masks import VIEW_SLICES, training_masks


def _arm(clean, aligned, shifted):
    """Zero is correct. Set exact hit counts per 450 synthetic images."""
    pred = np.ones((65, 450), dtype=np.uint8)
    for name, view in VIEW_SLICES.items():
        count = clean if name == "clean" else aligned if name.startswith("aligned") else shifted
        pred[view, :count] = 0
    return pred


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    write_json(base / "manifest.json", {"mode": "full", "files": {}})
    write_json(
        base / "config.json",
        dict(seeds=list(range(5)), rf_trees=100, diagnostics={"training_mask_seed": 810621}),
    )
    train = np.random.default_rng(4).permutation(1347)
    data = SimpleNamespace(
        train=train,
        x_train=np.repeat(np.arange(len(train))[:, None], 64, axis=1),
        y_train=np.arange(len(train)) % 10,
        x_test=np.ones((450, 64)),
        y_test=np.zeros(450, dtype=int),
    )
    monkeypatch.setattr(cross, "verify", lambda path: None)
    monkeypatch.setattr(cross, "cohort", lambda seed: data)
    costs, predictions, paths, expected = [], {}, {}, []
    for seed in range(5):
        paths[seed] = {}
        masks = np.roll(training_masks(seed, len(train)), (1, 1), axis=(1, 2)).reshape(-1, 64)
        for family, policy in cross.HISTORICAL:
            selection = cross.selection_name(family, policy)
            idx = np.arange(410) * 3 + (policy != "random")
            paths[seed][selection] = train[idx][::-1].reshape(41, 10).tolist()
            expected.append((seed, family, idx, masks[idx]))
            for var, pred in [
                ("standard", _arm(360, 180, 180)),
                ("masked_copy", _arm(405, 315, 225)),
            ]:
                key = f"{seed}_{family}_{selection}_{var}"
                costs.append(
                    dict(
                        seed=seed,
                        model=family,
                        selection=selection,
                        variant=var,
                        budget=410,
                        passes=0,
                        fit_id=key,
                    )
                )
                predictions[key] = pred
    write_json(base / "acquisitions.json", paths)
    write_csv(base / "costs.csv", costs)
    np.savez_compressed(base / "predictions.npz", **predictions)

    def substitute(x, y, model, variant, trees, mask):
        seed, family, idx, expected_mask = expected.pop(0)
        assert (model, variant, trees) == (family, "masked_copy", 100)
        np.testing.assert_array_equal(x, data.x_train[idx])
        np.testing.assert_array_equal(y, data.y_train[idx])
        np.testing.assert_array_equal(mask, expected_mask)
        assert np.all(mask.sum(1) == 16)
        pred = _arm(360, 135, 405) if seed < 3 else _arm(360, 315, 225 if seed == 3 else 0)
        fake = SimpleNamespace(predict=lambda pixels: pred.ravel())
        return fake, dict(device="cpu", fit_seconds=0.0, train_rows=820)

    monkeypatch.setattr(cross, "diagnostic_fit", substitute)
    out = tmp_path / "supplement"
    counts = cross.run(base, out)
    assert not expected
    assert counts == dict(cpu_fits=20, training_rows=16400, predictions=585000)
    return base, out


def test_paired_components_and_read_only_verification(synthetic):
    base, out = synthetic
    assert cross.run(base, out, check=True)["cpu_fits"] == 20
    with pytest.raises(FileExistsError):
        cross.run(base, out)
    detail = pd.read_csv(out / "per_seed.csv")
    means = pd.read_csv(out / "aggregate.csv")
    assert len(detail) == 40 and len(means) == 8
    assert set(means.signs) == {"+++0-"}
    assert (means.same_grid_pp == 19).all()
    assert (means.clean_cost_of_shift_pp == 10).all()
    assert (means.aligned_clean_cost_pp == -10).all() and (means.shifted_clean_cost_pp == 0).all()
    assert (detail[detail.seed == 0].aligned_component_pp == 40).all()
    assert (detail[detail.seed == 0].shifted_component_pp == 40).all()
    assert "Post hoc" in (out / "RESULTS.md").read_text(encoding="utf8")


@pytest.mark.parametrize("name", ["aggregate.csv", "per_seed.csv", "RESULTS.md"])
def test_rehashed_false_summary(synthetic, name):
    base, out = synthetic
    path = out / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        cross.run(base, out, check=True)
    manifest = cross.read_json(out / "manifest.json")
    manifest["files"][name] = sha256(path)
    write_json(out / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Recomputed"):
        cross.run(base, out, check=True)


def test_prediction_replay_and_provenance(synthetic):
    base, out = synthetic
    path = out / "manifest.json"
    manifest = cross.read_json(path)
    for bad, reason in [
        ({"elapsed_seconds": -1}, "cost mismatch"),
        ({"source_files": {}}, "input or code"),
    ]:
        write_json(path, manifest | bad)
        with pytest.raises(ValueError, match=reason):
            cross.run(base, out, check=True)
    archive = out / "predictions.npz"
    with np.load(archive, allow_pickle=False) as a:
        arrays = dict(a)
    next(iter(arrays.values()))[0, 0] = 1
    np.savez_compressed(archive, **arrays)
    manifest["files"][archive.name] = sha256(archive)
    write_json(path, manifest)
    with pytest.raises(ValueError, match="Recomputed"):
        cross.run(base, out, check=True)
