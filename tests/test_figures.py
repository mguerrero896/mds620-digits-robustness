"""Plot contracts on small synthetic tables. No fitted models or test images."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from digits.figures import VIEWS, _confusion, _effects, _panel, _primary, make_figures


def _tables():
    rng = np.random.default_rng(17)
    scores, curves, errors = [], [], []
    for seed in range(5):
        for model in ["lr", "rf", "vit", "convnext"]:
            classical = model in ("lr", "rf")
            active = "lr_margin" if model == "lr" else "rf_entropy"
            if classical:
                scores.append((None, seed, model, "full", 0, "standard", 1347, "clean", 0.985))
                for policy in ["random", f"{model}_entropy", f"{model}_margin"]:
                    rate = {"random": 90, "lr_margin": 45, "rf_entropy": 75}.get(policy, 60)
                    for n in range(10, 411, 10):
                        accuracy = 0.96 - 0.55 * np.exp(-n / rate) + rng.normal(0, 0.01)
                        curves.append((seed, model, policy, n, accuracy))
            variants = ["standard"]
            if classical:
                variants += ["duplicate", "balanced", "masked_copy"]
            if model == "lr":
                variants += ["fixed"]
            for variant in variants:
                for selection in ["random", active] if classical else ["random"]:
                    fit = f"{seed}-{model}-{variant}-{selection}"
                    base = np.array([0.94, 0.80, 0.76, 0.63, 0.59])
                    if selection == active:
                        base += np.array([2, -1, -2, -4, -3]) * (seed + 1) / 300
                    if model == "vit":
                        base[-1] -= 0.06
                    if not classical or variant != "standard":
                        base += rng.normal(0, 0.018, 5)
                    for view, value in zip(VIEWS, base, strict=True):
                        scores.append(
                            (
                                fit,
                                seed,
                                model,
                                selection,
                                0 if classical else 2,
                                variant,
                                410,
                                view,
                                value,
                            )
                        )
                    if not classical:
                        for digit in range(10):
                            probs = np.zeros(10)
                            probs[digit] = 0.5 + 0.08 * seed
                            probs[(digit + 1) % 10] = 1 - probs[digit]
                            errors.append((fit, "shifted50", digit, *probs))
    return (
        pd.DataFrame(
            scores,
            columns="fit_id seed model selection passes variant budget view accuracy".split(),
        ),
        pd.DataFrame(curves, columns="seed model selection budget accuracy".split()),
        pd.DataFrame(errors, columns=["fit_id", "view", "digit", *(f"p{i}" for i in range(10))]),
    )


def test_paired_effects_ignore_extras_and_reject_missing_splits():
    scores, _, _ = _tables()
    extra = [scores.assign(**kw) for kw in ({"budget": 210}, {"passes": 1}, {"variant": "redraw"})]
    mixed = pd.concat([scores, *extra]).sample(frac=1, random_state=11)
    effects = _effects(mixed, "lr")
    np.testing.assert_allclose(effects[:, 0], 2 * np.arange(1, 6) / 3)
    np.testing.assert_allclose(effects[:, 3], -4 * np.arange(1, 6) / 3)
    with pytest.raises(ValueError, match="Incomplete"):
        _panel(scores[scores.seed != 3], "vit", "random")


def test_confusion_rows_are_true_digits_and_average_splits():
    scores, _, errors = _tables()
    fig = _confusion(scores, errors.sample(frac=1, random_state=3))
    for ax in fig.axes[:2]:
        matrix = ax.images[0].get_array()
        np.testing.assert_allclose(matrix.sum(axis=1), 100)
        np.testing.assert_allclose(matrix[2, [2, 3, 1]], [66, 34, 0])
    fig.clear()


def test_primary_displays_vit_minus_convnext_penalties_in_points():
    scores, _, _ = _tables()
    scores.loc[scores.view == "aligned50", "accuracy"] = 0.60
    scores.loc[scores.view == "shifted50", "accuracy"] = 0.55
    vit = (scores.model == "vit") & (scores.view == "shifted50")
    scores.loc[vit, "accuracy"] = 0.56 - 0.01 * scores.loc[vit, "seed"]
    fig = _primary(scores.sample(frac=1, random_state=31))
    labels = [float(text.get_text()) for text in fig.axes[1].texts]
    assert labels == [-1, 0, 1, 2, 3, 1]
    fig.clear()


def test_render_all_figures(tmp_path):
    make_figures(*_tables(), tmp_path)
    assert {p.stem for p in tmp_path.glob("*.png")} == {
        "curves",
        "sensitivity",
        "primary",
        "confusion",
        "diagnostics",
    }
    for path in tmp_path.glob("*.png"):
        with Image.open(path) as image:
            assert image.width >= 1200 and image.height >= 700
            image.verify()
