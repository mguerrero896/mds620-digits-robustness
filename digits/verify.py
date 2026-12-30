"""Check immutable inputs, assignment, model grids and all saved endpoint estimates."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import PLAN_SHA256, ROOT, dataset_digest, digest_ids, plan_for, sha256
from .classical import CROSSED, HISTORICAL, selection_name
from .cohort import cohort
from .masks import VIEW_SLICES, make_views
from .metrics import evaluate
from .networks import network_cost

FILES = {
    "config.json",
    "curves.csv",
    "scores.csv",
    "class_errors.csv",
    "costs.csv",
    "epochs.csv",
    "predictions.npz",
    "removed_ink.npz",
    "splits.json",
    "pools.json",
    "acquisitions.json",
}
KEYS = ["seed", "model", "selection", "passes", "variant", "budget"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integrity(base):
    manifest = read_json(base / "manifest.json")
    require(set(manifest["files"]) == FILES, "Missing or unexpected run artifacts")
    for k, v in manifest["files"].items():
        require(sha256(base / k) == v, f"Digest mismatch for {k}")
    require(manifest["protocol_sha256"] == PLAN_SHA256, "Different protocol")
    require(manifest["config_sha256"] == sha256(base / "config.json"), "Different configuration")
    require(manifest["dataset"]["sha256"] == dataset_digest(), "Different dataset")
    require(manifest["lock_sha256"] == sha256(ROOT / "uv.lock"), "Environment lock changed")
    require(manifest["mode"] in ("smoke", "full"), "Unknown run mode")
    plan = plan_for(manifest["mode"] == "smoke")
    require(
        read_json(base / "config.json") == plan and manifest["seeds"] == plan["seeds"],
        "Configuration does not match run mode",
    )
    return manifest, plan


def _grid(plan):
    end = 10 + plan["n_iterations"] * plan["batch_size"]
    for s in plan["seeds"]:
        for m, q in HISTORICAL + CROSSED:
            yield s, m, selection_name(m, q), 0, "standard", end
        for m, q in HISTORICAL:
            policy = selection_name(m, q)
            for budget in plan["diagnostics"]["intermediate"]:
                yield s, m, policy, 0, "standard", budget
            for variant in ("masked_copy", "duplicate", "balanced"):
                yield s, m, policy, 0, variant, end
            if m == "lr":
                yield s, m, policy, 0, "fixed", end
        for m in ("lr", "rf"):
            yield s, m, "full", 0, "standard", 1347
            yield s, m, "rf_entropy" if m == "lr" else "lr_margin", 0, "transfer", end
            for draw in range(plan["diagnostics"]["random_controls"]):
                yield s, m, f"random_{draw}", 0, "redraw", end
        neural = plan["neural"]
        for m in neural["families"]:
            for n in neural["passes"]:
                for selection in neural["selections"]:
                    yield s, m, selection, n, "standard", end


def _pools(seed, data, plan, split, paths, pools):
    tr = data.train.tolist()
    init = data.train[data.initial].tolist()
    require(split == dict(train=tr, test=data.test.tolist(), initial=init), "Split mismatch")
    require(len(set(tr + split["test"])) == 1797, "Train/test overlap or missing ID")
    remaining = [i for i in tr if i not in init]
    batch = plan["batch_size"]
    size = batch * plan["n_iterations"]
    cfg = plan["diagnostics"]
    expected = {selection_name(m, q) for m, q in HISTORICAL + CROSSED}
    require(set(paths) == expected, "Selection path grid")
    require(
        set(pools) == expected | {"full"} | {f"random_{i}" for i in range(cfg["random_controls"])},
        "Pool grid",
    )
    require(pools["full"] == tr, "Incorrect supervised reference")
    for policy, path in paths.items():
        require(len(path) == plan["n_iterations"] + 1 and path[0] == init, "Bad acquisition start")
        seen = set(init)
        for t, ids in enumerate(path[1:], 1):
            require(
                len(ids) == len(set(ids)) == batch and not seen.intersection(ids),
                "Acquisition duplicated labels or used a wrong batch size",
            )
            if policy == "random":
                candidate = [i for i in tr if i not in seen]
                check = np.random.RandomState(1000 * seed + t).choice(
                    candidate, batch, replace=False
                )
                require(ids == check.tolist(), "Random path mismatch")
            seen.update(ids)
        require(
            seen.issubset(tr) and pools[policy] == [i for i in tr if i in seen],
            "Test leakage or wrong acquired pool",
        )
    for j in range(cfg["random_controls"]):
        rng = np.random.default_rng([cfg["random_control_base"], seed, j])
        sample = set(init) | set(rng.choice(remaining, size, replace=False))
        require(pools[f"random_{j}"] == [i for i in tr if i in sample], "Wrong redraw")


def _check_curves(curves, plan):
    keys = ["seed", "model", "selection", "budget"]
    budgets = range(10, 11 + plan["n_iterations"] * plan["batch_size"], plan["batch_size"])
    expected = {
        (s, m, selection_name(m, q), b)
        for s in plan["seeds"]
        for m, q in HISTORICAL + CROSSED
        for b in budgets
    }
    require(
        len(curves) == len(expected)
        and set(curves[keys].itertuples(index=False, name=None)) == expected,
        "Incomplete learning curves",
    )
    require(
        curves[["accuracy", "macro_f1"]].apply(lambda x: x.between(0, 1)).all().all(),
        "Invalid curve fractions",
    )
    hits = curves.accuracy.to_numpy() * 450
    np.testing.assert_allclose(hits, np.rint(hits), rtol=0, atol=1e-10)
    return curves.set_index(keys)


def _check_pairing(costs, epochs, plan):
    net = costs[costs.passes > 0]
    cfg = plan["neural"]
    require(set(epochs.fit_id) == set(net.fit_id), "Missing neural trace")
    require(
        net.groupby(["seed", "model"]).init_sha256.nunique().eq(1).all(),
        "Initialization not paired",
    )
    require(net.groupby("seed").order_sha256.nunique().eq(1).all(), "Training order not paired")
    require(net.training_seed.eq(net.seed + cfg["seed_base"]).all(), "Training seed changed")
    require(np.isfinite(epochs.train_loss).all(), "Non-finite loss")
    for r in net.itertuples():
        log = epochs.loc[epochs.fit_id == r.fit_id]
        require(log.epoch.tolist() == list(range(1, cfg["epochs"] + 1)), "Missing training epoch")
        require(
            r.steps == math.ceil(r.budget / cfg["batch_size"]) * cfg["epochs"], "Wrong step count"
        )
        require(
            all(getattr(r, k) == v for k, v in network_cost(r.model, r.passes).items()),
            "Cost mismatch",
        )


def _predictions(base, costs, scores, errors, curves, plan, smoke):
    """Rebuild views from X and recompute every image-weighted score and confusion row."""
    splits, pools, paths = [
        read_json(base / f"{name}.json") for name in ("splits", "pools", "acquisitions")
    ]
    seeds = set(map(str, plan["seeds"]))
    n = 64 if smoke else 450
    require(all(set(d) == seeds for d in (splits, pools, paths)), "Unexpected split IDs")
    expected = []
    error_rows = []
    with (
        np.load(base / "predictions.npz", allow_pickle=False) as preds,
        np.load(base / "removed_ink.npz", allow_pickle=False) as inks,
    ):
        require(
            set(preds.files) == set(costs.fit_id) and set(inks.files) == seeds,
            "Wrong archive keys",
        )
        for seed in plan["seeds"]:
            s = str(seed)
            data = cohort(seed)
            _pools(seed, data, plan, splits[s], paths[s], pools[s])
            v = make_views(data.x_test[:n], seed)
            np.testing.assert_array_equal(inks[s], v.ink)
            for row in costs[costs.seed == seed].itertuples():
                ids = pools[s][row.selection]
                if row.budget < len(ids):
                    rounds = 1 + (row.budget - 10) // plan["batch_size"]
                    seen = {i for part in paths[s][row.selection][:rounds] for i in part}
                    ids = [i for i in ids if i in seen]
                require(
                    len(ids) == row.budget and digest_ids(ids) == row.pool_sha256,
                    "Learner used different labels",
                )
                multiplier = 2 if row.variant in ("duplicate", "masked_copy") else 1
                require(row.train_rows == multiplier * row.budget, "Wrong number of training rows")
                p = preds[row.fit_id]
                require(p.shape == (65, n) and p.dtype == np.uint8, "Prediction shape or type")
                clean = float((p[0] == data.y_test[:n]).mean())
                for view, sl in VIEW_SLICES.items():
                    values, counts = evaluate(data.y_test[:n], p[sl])
                    if (
                        not smoke
                        and view == "clean"
                        and not row.passes
                        and row.variant == "standard"
                        and row.selection != "full"
                    ):
                        observed = curves.loc[(seed, row.model, row.selection, row.budget)]
                        np.testing.assert_allclose(
                            [observed.accuracy, observed.macro_f1],
                            [clean, values["macro_f1"]],
                            atol=1e-12,
                            rtol=0,
                        )
                    expected.append(
                        [
                            row.fit_id,
                            view,
                            values["accuracy"],
                            values["macro_f1"],
                            values["pilot_macro_f1"],
                            values["accuracy"] / clean if clean else np.nan,
                            v.ink[sl].mean(),
                        ]
                    )
                    for digit, c in enumerate(counts):
                        support = c.sum()
                        rates = c / support if support else np.full(10, np.nan)
                        error_rows.append(
                            [row.fit_id, view, digit, support, 1 - rates[digit], *rates]
                        )
    for actual, rows, keys, cols in (
        (
            scores,
            expected,
            ["fit_id", "view"],
            ["accuracy", "macro_f1", "pilot_macro_f1", "retention", "ink_removed"],
        ),
        (
            errors,
            error_rows,
            ["fit_id", "view", "digit"],
            ["support", "error_rate", *[f"p{i}" for i in range(10)]],
        ),
    ):
        ref = pd.DataFrame(rows, columns=keys + cols).set_index(keys).sort_index()
        got = actual.set_index(keys).sort_index()
        require(got.index.equals(ref.index), "Duplicate or missing score/class keys")
        np.testing.assert_allclose(got[cols], ref, rtol=0, atol=1e-12, equal_nan=True)


def verify(base):
    manifest, plan = integrity(base)
    smoke = manifest["mode"] == "smoke"
    costs, scores, errors, curves, epochs = [
        pd.read_csv(base / f"{name}.csv")
        for name in ("costs", "scores", "class_errors", "curves", "epochs")
    ]
    grid = set(_grid(plan))
    require(
        len(costs) == len(grid)
        and costs.fit_id.is_unique
        and set(costs[KEYS].itertuples(index=False, name=None)) == grid,
        "Invalid fit grid",
    )
    mapping = costs.set_index("fit_id")[KEYS].loc[scores.fit_id].reset_index(drop=True)
    require(mapping.equals(scores[KEYS]), "Score and fit metadata disagree")
    curves = _check_curves(curves, plan)
    _check_pairing(costs, epochs, plan)
    _predictions(base, costs, scores, errors, curves, plan, smoke)
    nnet = int((costs.passes > 0).sum())
    auxiliary = int(((costs.passes == 0) & costs.cumulative_fit_seconds.isna()).sum())
    counts = dict(
        classical_fits=len(curves) + auxiliary,
        acquisition_fits=len(curves),
        neural_fits=nnet,
        scored_fits=len(grid),
        view_rows=len(scores),
        predictions=len(grid) * 65 * (64 if smoke else 450),
    )
    require(manifest["counts"] == counts, "Manifest counts do not reconcile")
    return counts
