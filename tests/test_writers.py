"""Do not assume five panels, 450 denominators or unrestricted training access."""

import gzip
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from digits.artifacts import digest_ids, plan_for
from digits.cohort import cohort
from digits.contrasts import decision
from digits.panel_data import panel
from digits.panel_tables import LEARNERS, VIEWS, report_panel
from digits.verify import read_json
from digits.writers import _fit, _grid


def test_published_panel_and_reference_have_disjoint_pixels():
    pixels, y = panel()
    assert pixels.shape == (3823, 64)
    assert np.bincount(y).tolist() == [376, 389, 380, 389, 387, 376, 377, 387, 380, 382]
    assert not pixels.flags.writeable and not y.flags.writeable


def test_replay_grid_joins_by_identity_and_rejects_a_mislabeled_cell(tmp_path):
    rows = []
    for seed in range(5):
        for model, selection in LEARNERS:
            passes = 2 if model in ("vit", "convnext") else 0
            fid = f"s{seed}_{model}_{selection}_p{passes}_standard_410"
            rows.append(
                dict(
                    fit_id=fid,
                    seed=seed,
                    model=model,
                    selection=selection,
                    passes=passes,
                    variant="standard",
                    budget=410,
                )
            )
    table = pd.DataFrame(rows[::-1])
    table.to_csv(tmp_path / "costs.csv", index=False)
    assert set(_grid(tmp_path)) == set(table.fit_id)
    table.loc[4, "budget"] = 110
    table.to_csv(tmp_path / "costs.csv", index=False)
    with pytest.raises(ValueError, match="reference cell"):
        _grid(tmp_path)


def test_corrupt_archive_cannot_be_used(tmp_path):
    (tmp_path / "optdigits.tes.gz").write_bytes(gzip.compress(b"0,1"))
    with pytest.raises(ValueError, match="bytes changed"):
        panel(tmp_path)


def test_refit_refuses_test_ids_permutations_and_swapped_pools():
    c = cohort(0)
    ref = SimpleNamespace(pool_sha256=digest_ids(c.train[:410]))
    for ids in (c.test[:410], c.train[:410][::-1], c.train[1:411], c.train[:409]):
        with pytest.raises(ValueError, match="order|images"):
            _fit(c, ids, ref, plan_for(), "cpu")


@pytest.mark.parametrize("images", [0, 450.0, True, 3824])
def test_wrong_exposure_unit_fails(images):
    with pytest.raises(ValueError, match="panel size"):
        decision(pd.DataFrame(), plan_for(), images=images)


def test_integer_gates_and_mixed_signs_on_a_shared_panel(tmp_path):
    rows = []
    for seed in range(5):
        for model, policy in LEARNERS:
            for view in VIEWS:
                clean = view == "clean"
                denom = 3823 if clean else 3823 * 16
                hits = denom // 2
                if model == "convnext" and view == "shifted50":
                    hits += 1600 if seed else -1
                if policy == "lr_margin":
                    hits += 1 if clean else -1
                if policy == "rf_entropy":
                    hits -= 1 if clean else 200
                rows.append((seed, model, policy, view, hits / denom, 0.6, 0.55))
    scores = pd.DataFrame(
        rows,
        columns=[
            "seed",
            "model",
            "selection",
            "view",
            "accuracy",
            "macro_f1",
            "balanced_accuracy",
        ],
    )
    report_panel(scores, tmp_path, plan_for(), 3823)
    checks = read_json(tmp_path / "checks.json")
    assert checks["architecture_gates"]["winner"] == "convnext"
    assert checks["architecture_gates"]["convnext"]["wins"] == 4
    assert checks["aligned_reversal"]["lr"] == {"mean": True, "pairs": 5}
    assert checks["aligned_reversal"]["rf"] == {"mean": False, "pairs": 0}
    balanced = pd.read_csv(tmp_path / "balanced_effects.csv")
    assert balanced.lr_aligned50_gap_pp.eq(0).all()
    assert checks["delta_pp"] == pytest.approx(100 * 6399 / (5 * 3823 * 16))
