"""Synthetic checks with deliberately different clean and masked rankings."""

import pandas as pd
import pytest

from digits.panel_tables import summarize


@pytest.fixture
def scores():
    rates = {
        ("lr", "random"): (80, 70, 60, 50, 40),
        ("lr", "lr_margin"): (85, 65, 75, 35, 30),
        ("rf", "random"): (90, 75, 65, 55, 45),
        ("rf", "rf_entropy"): (89, 70, 72, 60, 41),
        ("vit", "random"): (85, 72, 75, 65, 50),
        ("convnext", "random"): (87, 71, 70, 59, 56),
    }
    views = ("clean", "aligned25", "shifted25", "aligned50", "shifted50")
    rows = []
    for seed in range(5):
        for (model, selection), values in rates.items():
            for view, value in zip(views, values, strict=True):
                change = seed if model == "vit" and view == "aligned50" else 0
                rows.append(
                    dict(
                        seed=seed,
                        model=model,
                        selection=selection,
                        view=view,
                        accuracy=(value + change) / 100,
                        macro_f1=0.7 + 0.01 * seed,
                        extra=1,
                    )
                )
    return pd.DataFrame(rows)


def test_tables_and_reordering(scores, tmp_path):
    summarize(scores, tmp_path)
    summary = pd.read_csv(tmp_path / "summary.csv").set_index(["model", "selection", "view"])
    assert len(summary) == 30
    row = summary.loc[("vit", "random", "aligned50")]
    assert row.accuracy == pytest.approx(0.67)
    assert row.macro_f1 == pytest.approx(0.72)
    effects = pd.read_csv(tmp_path / "effects.csv").set_index("seed")
    assert effects.index.tolist() == ["0", "1", "2", "3", "4", "mean"]
    assert effects.delta50_pp.tolist() == pytest.approx([12, 13, 14, 15, 16, 14])
    for name, expected in {
        "lr_clean_gap_pp": 5,
        "lr_aligned50_gap_pp": -15,
        "lr_aligned50_interaction_pp": -20,
        "rf_shifted25_gap_pp": 7,
        "rf_shifted25_interaction_pp": 8,
        "vit_D25_pp": -3,
        "convnext_D25_pp": 1,
        "delta25_pp": -4,
        "convnext_minus_vit_clean_pp": 2,
        "convnext_minus_vit_shifted50_pp": 6,
    }.items():
        assert effects.at["mean", name] == pytest.approx(expected)
    report = (tmp_path / "RESULTS.md").read_text(encoding="utf8")
    assert "3,823" in report and "30 writers" in report and "+14.00" in report
    first = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    summarize(scores.sample(frac=1, random_state=3), tmp_path)
    assert first == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize("issue", ["duplicate", "missing", "policy", "nan", "infinite", "outside"])
def test_invalid_panel_rejected_before_writing(scores, tmp_path, issue):
    if issue == "duplicate":
        scores.iloc[1] = scores.iloc[0]
    elif issue == "missing":
        scores = scores.iloc[1:]
    elif issue == "policy":
        scores.at[0, "selection"] = "rf_entropy"
    elif issue == "nan":
        scores.at[0, "accuracy"] = float("nan")
    elif issue == "infinite":
        scores.at[0, "macro_f1"] = float("inf")
    else:
        scores.at[0, "macro_f1"] = 1.001
    with pytest.raises(ValueError):
        summarize(scores, tmp_path)
    assert not list(tmp_path.iterdir())
