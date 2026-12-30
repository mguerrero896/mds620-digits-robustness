"""Descriptive paired metrics. The evaluation unit within a split is an image."""

import numpy as np


def _macro_f1(counts):
    diag = np.diagonal(counts, axis1=-2, axis2=-1)
    denominator = counts.sum(axis=-1) + counts.sum(axis=-2)
    return np.divide(
        2 * diag, denominator, out=np.zeros_like(diag, dtype=float), where=denominator > 0
    ).mean(axis=-1)


def evaluate(y, predictions):
    """Average each image's contribution over its views before summing counts."""
    preds = np.asarray(predictions)
    y = np.asarray(y)
    if (
        preds.ndim != 2
        or preds.shape[1:] != y.shape
        or not preds.size
        or any(a.dtype.kind not in "iu" or a.min() < 0 or a.max() > 9 for a in (y, preds))
    ):
        raise ValueError("Expected [draw, image] digit predictions and one label per image")
    y = y.astype(np.int64, copy=False)
    preds = preds.astype(np.int64, copy=False)
    draw_index = np.arange(len(preds))[:, None]
    codes = 100 * draw_index + 10 * y[None, :] + preds
    draws = np.bincount(codes.ravel(), minlength=100 * len(preds)).reshape(-1, 10, 10)
    counts = draws.mean(axis=0)
    return {
        "accuracy": float((preds == y).mean(axis=0).mean()),
        "macro_f1": float(_macro_f1(counts)),
        "pilot_macro_f1": float(_macro_f1(draws).mean()),
    }, counts


def curve_metrics(budgets, accuracy):
    x = np.asarray(budgets)
    y = np.asarray(accuracy)
    if (
        x.ndim != 1
        or x.size < 2
        or x.shape != y.shape
        or y.dtype.kind not in "iuf"
        or x.dtype.kind not in "iu"
        or x[0] < 1
        or x[-1] > 1347
        or not np.all(x[1:] > x[:-1])
        or not np.isfinite(y).all()
        or (y < 0).any()
        or (y > 1).any()
    ):
        raise ValueError("A curve requires increasing budgets and finite fractions")
    x = x.astype(np.int64, copy=False)
    y = y.astype(np.float64, copy=False)
    result = {"aulc": float(np.trapezoid(y, x) / (x[-1] - x[0]))}
    for threshold in (85, 90, 95):
        first = x[y >= threshold / 100]
        result[f"first_{threshold}"] = int(first[0]) if first.size else None
    return result
