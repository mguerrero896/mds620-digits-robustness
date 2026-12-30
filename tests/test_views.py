import numpy as np
import pytest
from sklearn.metrics import f1_score

from digits.masks import evaluation_masks, make_views, training_masks
from digits.metrics import curve_metrics, evaluate


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("blocks", [4, 8])
def test_mask_geometry_and_pairing(seed, blocks):
    a, b = evaluation_masks(seed, blocks, 450)
    assert a.shape == b.shape == (16, 450, 8, 8)
    assert np.all(a.sum(axis=(-1, -2)) == 4 * blocks)
    assert np.array_equal(a, a[:, :, ::2, ::2].repeat(2, axis=-1).repeat(2, axis=-2))
    np.testing.assert_array_equal(np.roll(b, (-1, -1), axis=(-2, -1)), a)
    if blocks == 8:
        np.testing.assert_array_equal(~a[:8], a[8:])
        assert np.all(a.sum(axis=0) == 8)
    if seed == 0:
        np.testing.assert_array_equal(a, evaluation_masks(seed, blocks, 450)[0])


def test_training_masks_use_independent_generator():
    m = training_masks(0, 450)
    assert m.shape == (450, 8, 8)
    assert np.all(m.sum(axis=(-1, -2)) == 16)
    assert not np.array_equal(evaluation_masks(0, 4, 450)[0][0], m)
    np.testing.assert_array_equal(m, training_masks(0, 450))


def test_only_occluder_moves_and_ink_mass_is_paired():
    x = np.arange(1, 1 + 2 * 64).reshape(2, 64)
    v = make_views(x, 0)
    assert v.pixels.shape == (65, 2, 64)
    assert np.all((v.pixels == 0) | (v.pixels == x))
    np.testing.assert_allclose(v.ink[33:49].mean(axis=0), 0.5)
    np.testing.assert_allclose(v.ink[49:].mean(axis=0), 0.5)
    assert not np.array_equal(v.ink[33:49], v.ink[49:])
    np.testing.assert_array_equal(v.pixels[0], x)


def test_blank_image_and_invalid_levels_are_rejected():
    with pytest.raises(ValueError):
        make_views(np.zeros((1, 64)), 0)
    with pytest.raises(ValueError):
        evaluation_masks(1, 5, 17)


def test_metrics_average_per_image_and_distinguish_f1_estimands():
    y = np.tile(np.arange(10), 2)
    predictions = np.stack([y, np.zeros_like(y)])
    result, confusion = evaluate(y, predictions)
    assert result["accuracy"] == pytest.approx(0.55)
    np.testing.assert_allclose(confusion.sum(1), 2.0)
    assert result["macro_f1"] == pytest.approx(
        f1_score(np.tile(y, 2), predictions.ravel(), average="macro")
    )
    assert result["pilot_macro_f1"] == pytest.approx(
        np.mean([f1_score(y, p, average="macro") for p in predictions])
    )
    assert not np.isclose(result["pilot_macro_f1"], result["macro_f1"])


def test_first_crossing_is_not_a_persistence_requirement():
    a = curve_metrics([10, 20, 30, 40], [0.5, 0.91, 0.79, 0.92])
    assert a["first_85"] == 20 and a["first_90"] == 20 and a["first_95"] is None
    assert a["aulc"] == pytest.approx((0.5 + 2 * 0.91 + 2 * 0.79 + 0.92) / 6)


@pytest.mark.parametrize("budgets", [[10], [10, 10], [30, 20]])
def test_degenerate_curve_refused(budgets):
    with pytest.raises(ValueError):
        curve_metrics(budgets, [0.55] * len(budgets))


@pytest.mark.parametrize(
    "budgets",
    [
        [10.1, 11.2],
        [10, np.inf],
        [10, np.nan],
        [-1, 10],
        [0, 20],
        np.array([20, 10], dtype=np.uint64),
    ],
)
def test_curves_refuse_invalid_label_units(budgets):
    with pytest.raises(ValueError):
        curve_metrics(budgets, [0.5, 0.6])


def test_uint64_predictions_keep_integer_confusion_indices():
    p = np.arange(10, dtype=np.uint64)
    stats, c = evaluate(p, p[None, :])
    assert stats["macro_f1"] == 1.0
    np.testing.assert_array_equal(c, np.eye(10))


@pytest.mark.parametrize("values", [[True, True], [".1", ".9"], [0.2 + 0j, 0.6 + 0j]])
def test_only_real_accuracy_fractions(values):
    with pytest.raises(ValueError):
        curve_metrics([10, 20], values)
