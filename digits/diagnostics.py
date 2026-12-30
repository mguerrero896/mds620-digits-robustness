"""Descriptive stress tests for dependence, composition and shared failures."""

import numpy as np
import pandas as pd

from .cohort import cohort
from .contrasts import VIEWS
from .masks import VIEW_SLICES
from .verify import read_json


def _pool_summary(seed, data, pools):
    random = set(pools["random"])
    ix = {int(row): i for i, row in enumerate(data.train)}
    for name, ids in pools.items():
        indices = [ix[i] for i in ids]
        x = data.x_train[indices]
        counts = np.bincount(data.y_train[indices], minlength=10)
        yield dict(
            seed=seed,
            selection=name,
            labels=len(ids),
            tv_uniform=np.abs(counts / len(ids) - 0.1).sum() / 2,
            ink_mean=x.sum(axis=1).mean(),
            shared_with_random=len(random.intersection(ids)),
            **{f"n{i}": int(n) for i, n in enumerate(counts)},
        )


def _case_ids(scores, seed):
    s = scores[
        (scores.seed == seed)
        & (scores.variant == "standard")
        & (scores.budget == 410)
        & (scores.view == "clean")
    ]

    def key(model, policy, passes):
        return s.loc[
            (s.model == model) & (s.selection == policy) & (s.passes == passes), "fit_id"
        ].item()

    return {
        "lr": (key("lr", "lr_margin", 0), key("lr", "random", 0)),
        "rf": (key("rf", "rf_entropy", 0), key("rf", "random", 0)),
        "neural": (key("vit", "random", 2), key("convnext", "random", 2)),
    }


def _image_effects(seed, data, name, left, right):
    y = data.y_test
    a = left == y
    b = right == y
    together = a[0] & b[0]
    delta = {}
    for view in VIEWS:
        sl = VIEW_SLICES[view]
        delta[view] = 100 * (a[sl].mean(axis=0) - b[sl].mean(axis=0))
        yield pd.DataFrame(
            dict(
                seed=seed,
                image_id=data.test,
                digit=y,
                comparison=name,
                view=view,
                both_clean=together,
                effect_pp=delta[view],
                left_only=(a[sl] & ~b[sl]).mean(axis=0),
                right_only=(b[sl] & ~a[sl]).mean(axis=0),
            )
        )
    if name == "neural":
        yield pd.DataFrame(
            dict(
                seed=seed,
                image_id=data.test,
                digit=y,
                comparison=name,
                view="D",
                both_clean=together,
                effect_pp=delta["aligned50"] - delta["shifted50"],
            )
        )


def _find_example(seed, data, ink, comparison, left, right, examples):
    y = data.y_test
    both = (left[0] == y) & (right[0] == y)
    aligned, shifted = VIEW_SLICES["aligned50"], VIEW_SLICES["shifted50"]
    if comparison == "neural":
        # Which network flips from correct to incorrect while the other stays correct?
        a = (
            (left[aligned] == y)
            & (left[shifted] != y)
            & (right[aligned] == y)
            & (right[shifted] == y)
        )
        b = (
            (right[aligned] == y)
            & (right[shifted] != y)
            & (left[aligned] == y)
            & (left[shifted] == y)
        )
        candidates = [("vit_flip", a), ("convnext_flip", b)]
    else:
        candidates = [
            (comparison + "_random_only", (left[aligned] != y) & (right[aligned] == y)),
            (comparison + "_active_only", (left[aligned] == y) & (right[aligned] != y)),
        ]
    for kind, valid in candidates:
        if kind in examples:
            continue
        # First eligible split, then the first test row and draw, with a visible ink change.
        hits = np.argwhere((valid & both & (np.abs(ink[aligned] - ink[shifted]) > 1e-12)).T)
        if hits.size:
            i, j = map(int, hits[0])
            examples[kind] = dict(
                case=kind,
                comparison=comparison,
                seed=seed,
                image_id=int(data.test[i]),
                position=i,
                draw=j,
                digit=int(y[i]),
                aligned_ink=ink[33 + j, i],
                shifted_ink=ink[49 + j, i],
                **{
                    f"{tag}_{k}": int(p[view, i])
                    for tag, p in (("left", left), ("right", right))
                    for k, view in (("clean", 0), ("aligned", 33 + j), ("shifted", 49 + j))
                },
            )


def diagnose(base, scores):
    """No output here is used for fitting or choosing a checkpoint."""
    pools = read_json(base / "pools.json")
    by_image = []
    selected = []
    ink_changes = []
    examples = {}
    with (
        np.load(base / "predictions.npz", allow_pickle=False) as pred,
        np.load(base / "removed_ink.npz", allow_pickle=False) as removed,
    ):
        for seed in range(5):
            data = cohort(seed)
            selected.extend(_pool_summary(seed, data, pools[str(seed)]))
            ink = removed[str(seed)]
            for level in ("25", "50"):
                a, b = [ink[VIEW_SLICES[k + level]] for k in ("aligned", "shifted")]
                ink_changes.append(
                    dict(
                        seed=seed,
                        percent=int(level),
                        mean_abs_gap_pp=100 * np.abs(a - b).mean(),
                        equal_mass_pairs=int((a == b).sum()),
                        pairs=a.size,
                        mean_abs_within_image_gap_pp=100 * np.abs(a.mean(0) - b.mean(0)).mean(),
                    )
                )
            for name, (left_id, right_id) in _case_ids(scores, seed).items():
                left, right = pred[left_id], pred[right_id]
                by_image.extend(_image_effects(seed, data, name, left, right))
                _find_example(seed, data, ink, name, left, right, examples)
    full = pd.concat(by_image, ignore_index=True)
    checks = []
    errors = []
    for (comparison, view), r in full.groupby(["comparison", "view"]):
        both = r[r.both_clean]
        paired = r.groupby("seed").effect_pp.mean()
        checks.append(
            dict(
                comparison=comparison,
                view=view,
                split_mean_pp=paired.mean(),
                distinct_mean_pp=r.groupby("image_id").effect_pp.mean().mean(),
                unique_images=r.image_id.nunique(),
                appearances=len(r),
                shared_clean_appearances=len(both),
                both_clean_pp=both.groupby("seed").effect_pp.mean().mean(),
                left_only_pp=100 * r.left_only.mean(),
                right_only_pp=100 * r.right_only.mean(),
                omit_min_pp=((paired.sum() - paired) / 4).min(),
                omit_max_pp=((paired.sum() - paired) / 4).max(),
            )
        )
        for digit, c in r.groupby("digit"):
            errors.append(
                dict(
                    comparison=comparison,
                    view=view,
                    digit=digit,
                    appearances=len(c),
                    distinct=c.image_id.nunique(),
                    conditional_pp=c.effect_pp.mean(),
                    contribution_pp=c.effect_pp.sum() / len(r),
                )
            )
    return {
        "pool_composition": pd.DataFrame(selected),
        "image_sensitivity": pd.DataFrame(checks),
        "class_contributions": pd.DataFrame(errors),
        "ink_changes": pd.DataFrame(ink_changes),
        "examples": pd.DataFrame(examples.values()),
    }
