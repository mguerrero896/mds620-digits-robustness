"""Independent corruption checks on the compact CPU pipeline. No committed run is needed."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from digits.artifacts import sha256, write_json
from digits.experiment import run
from digits.verify import verify


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    base = tmp_path_factory.mktemp("runs") / "first"
    result = run(base, smoke=True, device="cpu")
    assert result == dict(
        classical_fits=38,
        acquisition_fits=18,
        neural_fits=8,
        scored_fits=34,
        view_rows=170,
        predictions=141440,
    )
    assert verify(base) == result
    return base


def test_no_stale_result_reuse(fresh):
    manifest = (fresh / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        run(fresh, smoke=False, device="cpu")
    assert (fresh / "manifest.json").read_bytes() == manifest


@pytest.mark.parametrize(
    ("filename", "mode"),
    [
        ("acquisitions.json", "duplicate"),
        ("pools.json", "wrong_order"),
        ("scores.csv", "flip"),
        ("scores.csv", "metadata"),
        ("costs.csv", "pool"),
        ("predictions.npz", "class"),
        ("removed_ink.npz", "ink"),
        ("class_errors.csv", "error"),
        ("epochs.csv", "epoch"),
        ("config.json", "changed"),
        ("curves.csv", "missing"),
    ],
)
def test_malformed_run_fails_even_with_rewritten_file_digest(fresh, tmp_path, filename, mode):
    base = tmp_path / "edited"
    shutil.copytree(fresh, base)
    file = base / filename
    if file.suffix == ".json":
        doc = json.loads(file.read_text())
        if mode == "duplicate":
            doc["0"]["random"][1][1] = doc["0"]["random"][1][0]
        elif mode == "wrong_order":
            doc["0"]["lr_margin"].reverse()
        else:
            doc["neural"]["epochs"] = 77
        write_json(file, doc)
    elif file.suffix == ".npz":
        with np.load(file, allow_pickle=False) as f:
            arrays = {key: f[key] for key in f.files}
        arr = next(iter(arrays.values()))
        arr[0, 0] = 99 if mode == "class" else 0.5
        np.savez_compressed(file, **arrays)
    else:
        data = pd.read_csv(file)
        if mode == "missing":
            data = data.iloc[1:]
        else:
            column, value = {
                "metadata": ("model", "wrong"),
                "flip": ("accuracy", 0.998765),
                "pool": ("pool_sha256", "changed"),
                "epoch": ("epoch", 35),
                "error": ("error_rate", 0.9294),
            }[mode]
            data.loc[0, column] = value
        data.to_csv(file, index=False)
    with pytest.raises(ValueError, match="Digest mismatch"):
        verify(base)
    manifest = json.loads((base / "manifest.json").read_text())
    manifest["files"][filename] = sha256(file)
    write_json(base / "manifest.json", manifest)
    with pytest.raises((ValueError, AssertionError)):
        verify(base)
