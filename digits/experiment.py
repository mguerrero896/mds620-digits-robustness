"""Run the frozen design. Fit code consumes training rows, evaluators consume predictions."""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from .artifacts import begin, digest_ids, plan_for, seal, write_csv, write_json
from .classical import CROSSED, HISTORICAL, active_learning_loop, classifier, selection_name
from .cohort import LabelOracle, cohort
from .masks import VIEW_SLICES, make_views, training_masks
from .metrics import evaluate
from .training import configure, predict_network, train_network


@dataclass
class Records:
    curves: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    costs: list = field(default_factory=list)
    epochs: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    splits: dict = field(default_factory=dict)
    pools: dict = field(default_factory=dict)
    acquisitions: dict = field(default_factory=dict)
    predictions: dict = field(default_factory=dict)
    ink: dict = field(default_factory=dict)

    def save(self, out):
        for name, rows in (
            ("curves", self.curves),
            ("scores", self.scores),
            ("costs", self.costs),
            ("epochs", self.epochs),
            ("class_errors", self.errors),
        ):
            write_csv(out / f"{name}.csv", rows)
        for name, values in (
            ("splits", self.splits),
            ("pools", self.pools),
            ("acquisitions", self.acquisitions),
        ):
            write_json(out / f"{name}.json", values)
        np.savez_compressed(out / "predictions.npz", **self.predictions)
        np.savez_compressed(out / "removed_ink.npz", **self.ink)


@dataclass(frozen=True)
class Pool:
    indices: np.ndarray
    labels: np.ndarray


def _add_scores(
    records,
    seed,
    data,
    views,
    fitted,
    cost,
    indices,
    model,
    selection,
    variant="standard",
    passes=0,
):
    budget = len(indices)
    key = f"s{seed}_{model}_{selection}_p{passes}_{variant}_{budget}"
    if key in records.predictions:
        raise RuntimeError(f"Duplicate fit {key}")
    info = dict(
        fit_id=key,
        seed=seed,
        model=model,
        selection=selection,
        passes=passes,
        variant=variant,
        budget=budget,
    )
    pixels = views.pixels.reshape(-1, 64)
    start = perf_counter()
    raw = predict_network(fitted, pixels, cost["device"]) if passes else fitted.predict(pixels)
    elapsed = perf_counter() - start
    preds = raw.reshape(views.pixels.shape[:2])
    records.costs.append(
        info
        | cost
        | dict(
            predict_seconds=elapsed, images=len(raw), pool_sha256=digest_ids(data.train[indices])
        )
    )
    y = data.y_test[: preds.shape[1]]
    clean = float(np.mean(preds[0] == y))
    for view, sl in VIEW_SLICES.items():
        metrics, counts = evaluate(y, preds[sl])
        records.scores.append(
            info
            | dict(view=view)
            | metrics
            | dict(
                retention=metrics["accuracy"] / clean if clean else None,
                ink_removed=float(views.ink[sl].mean(axis=0).mean()),
            )
        )
        for digit, row in enumerate(counts):
            support = int(row.sum())
            records.errors.append(
                dict(
                    fit_id=key,
                    view=view,
                    digit=digit,
                    support=support,
                    error_rate=1 - row[digit] / support if support else None,
                    **{f"p{i}": v / support if support else None for i, v in enumerate(row)},
                )
            )
    records.predictions[key] = preds.astype(np.uint8)
    return key


def _paths(records, data, seed, views, plan):
    pools = {}
    budgets = set(plan["diagnostics"]["intermediate"])
    for family, policy in HISTORICAL + CROSSED:
        selection = selection_name(family, policy)
        path = []
        fit_time = query_time = 0.0
        for r in active_learning_loop(
            data.x_train,
            LabelOracle(data.y_train),
            data.initial,
            family=family,
            policy=policy,
            seed=seed,
            n_iterations=plan["n_iterations"],
            batch_size=plan["batch_size"],
            trees=plan["rf_trees"],
        ):
            budget = len(r.indices)
            fit_time += r.fit_seconds
            query_time += r.query_seconds
            path.append(data.train[r.query].tolist())
            pred = r.estimator.predict(data.x_test)
            metrics, _ = evaluate(data.y_test, pred[None, :])
            records.curves.append(
                dict(
                    seed=seed,
                    model=family,
                    selection=selection,
                    budget=budget,
                    accuracy=metrics["accuracy"],
                    macro_f1=metrics["macro_f1"],
                    fit_seconds=r.fit_seconds,
                    query_seconds=r.query_seconds,
                )
            )
            if len(path) == plan["n_iterations"] + 1 or (
                budget in budgets and (family, policy) in HISTORICAL
            ):
                cost = dict(
                    device="cpu",
                    fit_seconds=r.fit_seconds,
                    train_rows=budget,
                    cumulative_fit_seconds=fit_time,
                    cumulative_query_seconds=query_time,
                )
                key = _add_scores(
                    records, seed, data, views, r.estimator, cost, r.indices, family, selection
                )
                clean = records.predictions[key][0]
                if not np.array_equal(pred[: len(clean)], clean):
                    raise RuntimeError("Clean predictions changed in batched evaluation")
        old = records.acquisitions[seed].setdefault(selection, path)
        if old != path:
            raise RuntimeError("Random paths must match across learners")
        pools[selection] = Pool(r.indices, r.labels)
    return pools


def _fixed_scale(x):
    return x / 16


def diagnostic_fit(x, y, family, variant, trees, mask=None):
    """All interventions operate on already acquired examples only."""
    clf = classifier(family, trees=trees)
    if variant == "fixed":
        if family != "lr":
            raise ValueError("Fixed-scale diagnostic applies only to LR")
        clf.steps[0] = ("fixed", FunctionTransformer(_fixed_scale))
    elif variant == "balanced":
        (clf[-1] if family == "lr" else clf).set_params(class_weight="balanced")
    elif variant in {"masked_copy", "duplicate"}:
        if variant == "masked_copy" and (mask is None or mask.shape != x.shape):
            raise ValueError("One training mask required per acquired row")
        extra = np.where(mask, 0, x) if variant == "masked_copy" else x
        x = np.concatenate((x, extra))
        y = np.tile(y, 2)
    elif variant not in {"standard", "transfer", "redraw"}:
        raise ValueError("Unknown intervention")
    start = perf_counter()
    clf.fit(x, y)
    return clf, dict(device="cpu", fit_seconds=perf_counter() - start, train_rows=len(y))


def _classical_controls(records, data, seed, views, plan, pools):
    cfg = plan["diagnostics"]
    mask = training_masks(seed, len(data.train), training_seed=cfg["training_mask_seed"]).reshape(
        -1, 64
    )

    def fit(family, selection, variant):
        pool = pools[selection]
        clf, cost = diagnostic_fit(
            data.x_train[pool.indices],
            pool.labels,
            family,
            variant,
            plan["rf_trees"],
            mask[pool.indices] if variant == "masked_copy" else None,
        )
        _add_scores(
            records, seed, data, views, clf, cost, pool.indices, family, selection, variant
        )

    for family, policy in HISTORICAL:
        selection = selection_name(family, policy)
        for variant in ("masked_copy", "duplicate", "balanced"):
            fit(family, selection, variant)
        if family == "lr":
            fit(family, selection, "fixed")
    fit("lr", "rf_entropy", "transfer")
    fit("rf", "lr_margin", "transfer")

    candidates = np.setdiff1d(np.arange(len(data.train)), data.initial)
    size = plan["n_iterations"] * plan["batch_size"]
    for draw in range(cfg["random_controls"]):
        rng = np.random.default_rng([cfg["random_control_base"], seed, draw])
        extra = rng.choice(candidates, size, replace=False)
        ids = np.sort(np.r_[data.initial, extra])
        name = f"random_{draw}"
        pools[name] = Pool(ids, LabelOracle(data.y_train).reveal(ids))
        for family in ("lr", "rf"):
            fit(family, name, "redraw")
    # A separate, explicitly fully supervised oracle. Never a source for acquisition.
    full = np.arange(len(data.train))
    pools["full"] = Pool(full, LabelOracle(data.y_train).reveal(full))
    for family in ("lr", "rf"):
        fit(family, "full", "standard")


def _networks(records, data, seed, views, plan, pools, device):
    cfg = plan["neural"]
    for selection in cfg["selections"]:
        pool = pools[selection]
        for family in cfg["families"]:
            for passes in cfg["passes"]:
                model, cost, trace = train_network(
                    data.x_train[pool.indices],
                    pool.labels,
                    family=family,
                    passes=passes,
                    seed=seed,
                    plan=cfg,
                    device=device,
                )
                key = _add_scores(
                    records,
                    seed,
                    data,
                    views,
                    model,
                    cost,
                    pool.indices,
                    family,
                    selection,
                    passes=passes,
                )
                records.epochs.extend(dict(fit_id=key, **r) for r in trace)
                print(f"Finished {key} in {cost['fit_seconds']:.2f}s", flush=True)
                del model


def run(out, *, smoke=False, device="auto"):
    plan = plan_for(smoke)
    device = configure(device)
    start = perf_counter()
    manifest = begin(out, plan, device, smoke)
    records = Records()
    with threadpool_limits(limits=1):
        for seed in plan["seeds"]:
            data = cohort(seed)
            records.splits[seed] = dict(
                train=data.train.tolist(),
                test=data.test.tolist(),
                initial=data.train[data.initial].tolist(),
            )
            records.acquisitions[seed] = {}
            # Smoke still acquires on the full training pool; only stress evaluation is reduced.
            views = make_views(
                data.x_test[:64] if smoke else data.x_test,
                seed,
                mask_seed=plan["evaluation"]["mask_seed"],
            )
            records.ink[str(seed)] = views.ink
            pools = _paths(records, data, seed, views, plan)
            _classical_controls(records, data, seed, views, plan, pools)
            records.pools[seed] = {k: data.train[v.indices].tolist() for k, v in pools.items()}
            print(f"Finished classical fits for split {seed}", flush=True)
            _networks(records, data, seed, views, plan, pools, device)
    records.save(out)
    neural = sum(c["passes"] > 0 for c in records.costs)
    path_refits = len(records.curves)
    auxiliary = sum(c["passes"] == 0 and "cumulative_fit_seconds" not in c for c in records.costs)
    counts = dict(
        classical_fits=path_refits + auxiliary,
        acquisition_fits=path_refits,
        neural_fits=neural,
        scored_fits=len(records.costs),
        view_rows=len(records.scores),
        predictions=sum(p.size for p in records.predictions.values()),
    )
    seal(out, manifest, counts, perf_counter() - start)
    return counts
