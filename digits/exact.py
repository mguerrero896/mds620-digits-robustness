"""Enumerate the finite tile experiment specified in docs/EXACT_PLAN.md."""

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .classical import HISTORICAL, classifier, selection_name
from .cohort import LabelOracle, cohort
from .masks import VIEW_SLICES, make_views

ADDENDUM = "b101bedc8c142a5b9f3e3863aa2c78d966bb84794db0bde46fd11400185df39c"
ENDPOINTS = tuple((m, selection_name(m, q)) for m, q in HISTORICAL)
VIEWS = {"clean": 1}
for blocks in (4, 8):
    for grid in ("aligned", "shifted"):
        VIEWS[f"{grid}{100 * blocks // 16}"] = math.comb(16, blocks)
BATCH = 4  # At most 51,480 rows per inference call.
OUTPUTS = ("counts.csv", "contrasts.csv", "costs.csv", "RESULTS.md")


def check_geometry(masks, blocks, shift):
    """Independent bit enumeration in lexicographic subset order, inverse pixel map."""
    codes = np.arange(65535, -1, -1, dtype=np.int32)
    codes = codes[np.bitwise_count(codes) == blocks]
    row, col = divmod(np.arange(64), 8)
    tile = 4 * (((row - shift) % 8) // 2) + ((col - shift) % 8) // 2
    expected = (codes[:, None] >> (15 - tile)) & 1
    if masks.dtype != bool or not np.array_equal(expected, masks):
        raise ValueError("Wrong mask geometry, subset coverage or tile order")
    if not (masks.sum(0) == math.comb(15, blocks - 1)).all():
        raise ValueError("Unequal pixel exposure")
    if blocks == 8 and not np.array_equal(masks[::-1], ~masks):
        raise ValueError("Missing complements")


def all_masks():
    masks = {}
    for blocks in (4, 8):
        indices = np.array(list(combinations(range(16), blocks)))
        tiles = np.zeros((len(indices), 16), dtype=bool)
        tiles[np.arange(len(indices))[:, None], indices] = True
        aligned = tiles.reshape(-1, 4, 4).repeat(2, 1).repeat(2, 2)
        for shift, grid in enumerate(("aligned", "shifted")):
            pixels = np.roll(aligned, (shift, shift), axis=(1, 2)).reshape(-1, 64)
            check_geometry(pixels, blocks, shift)
            masks[f"{grid}{100 * blocks // 16}"] = pixels
    return masks


def direct(estimator, x, mask):
    return estimator.predict(np.where(mask, 0, x[:, None, :]).reshape(-1, 64))


def predictor(model, estimator):
    """Keep sklearn's class order and first-maximum tie rule."""
    if model == "lr":
        scale, lr = estimator.steps[0][1], estimator.steps[1][1]
        # StandardScaler acts feature by feature. A hidden pixel gets T(0).
        zero = scale.transform(np.zeros((1, 64)))

        def scaled(x, mask):
            pixels = np.where(mask, zero, scale.transform(x)[:, None, :])
            return lr.predict(pixels.reshape(-1, 64))

        return "scaled_pixels", scaled

    trees = estimator.estimators_
    labels = []
    for tree in trees:
        values = tree.tree_.value[:, 0]
        leaves = values[tree.tree_.children_left < 0]
        if not (np.isin(leaves, [0, 1]).all() and (leaves.sum(1) == 1).all()):
            break
        labels.append(values.argmax(1))
    if len(labels) != len(trees) or len(trees) > np.iinfo(np.uint8).max:
        return "direct", lambda x, mask: direct(estimator, x, mask)

    def votes(x, mask):
        # Only one-hot leaves reach here. The probability sum is the vote count,
        # and division by a common positive number preserves the argmax.
        pixels = np.where(mask, np.float32(0), x.astype(np.float32)[:, None, :]).reshape(-1, 64)
        k = len(estimator.classes_)
        offset = k * np.arange(len(pixels))
        counts = np.zeros(len(pixels) * k, dtype=np.uint8)
        for tree, classes in zip(trees, labels, strict=True):
            leaf = tree.apply(pixels, check_input=False)
            counts[offset + classes[leaf]] += 1  # Disjoint indices by construction.
        return estimator.classes_[counts.reshape(-1, k).argmax(1)]

    return "pure_leaf_votes", votes


def refit(data, ids, model, pilot, pixels):
    indices = np.flatnonzero(np.isin(data.train, ids))
    if len(indices) != 410 or not np.array_equal(data.train[indices], ids):
        raise ValueError("Expected 410 acquired row IDs in training order")
    labels = LabelOracle(data.y_train).reveal(indices)
    estimator = classifier(model)
    start = perf_counter()
    estimator.fit(data.x_train[indices], labels)
    trained = perf_counter()
    predicted = estimator.predict(pixels.reshape(-1, 64)).reshape(65, len(data.test))
    if not np.array_equal(predicted, pilot):
        raise ValueError("Refit differs from saved clean or masked predictions")
    return estimator, dict(
        fit_seconds=trained - start,
        pilot_seconds=perf_counter() - trained,
        matched_predictions=predicted.size,
    )


def load_inputs(base, *, fit):
    """Verify the whole primary study. Finish all refit checks before dispatching jobs."""
    # Keep torch and the primary verification stack out of spawned CPU workers.
    from .verify import read_json, verify

    if read_json(base / "manifest.json")["mode"] != "full":
        raise ValueError("Exhaustive evaluation requires the full run")
    verify(base)
    pools = read_json(base / "pools.json")
    metadata, jobs = [], []
    with np.load(base / "predictions.npz", allow_pickle=False) as archive:
        for seed in range(5):
            data = cohort(seed)
            pixels = make_views(data.x_test, seed).pixels if fit else None
            fitted = []
            for model, selection in ENDPOINTS:
                pilot = archive[f"s{seed}_{model}_{selection}_p0_standard_410"]
                if fit:
                    ids = pools[str(seed)][selection]
                    fitted.append(refit(data, ids, model, pilot, pixels))
                for view in VIEWS:
                    sl = VIEW_SLICES[view]
                    metadata.append(
                        pd.DataFrame(
                            dict(
                                seed=seed,
                                model=model,
                                selection=selection,
                                image_id=data.test,
                                view=view,
                                views=VIEWS[view],
                                correct16=(pilot[sl] == data.y_test).sum(0),
                                views16=len(pilot[sl]),
                            )
                        )
                    )
            jobs.append((seed, data.x_test, data.y_test, fitted))
    return pd.concat(metadata, ignore_index=True), jobs


def count_views(model, estimator, x, y, masks):
    """Enumerate every subset per image. Compare both paths on the same first batch."""
    method, predict = predictor(model, estimator)
    counts = np.empty((len(masks), len(x)), dtype=np.int64)
    direct_s = matched_s = total_s = compared = 0
    for j, mask in enumerate(masks.values()):
        for start in range(0, len(x), BATCH):
            sl = slice(start, start + BATCH)
            images = x[sl]
            tic = perf_counter()
            pred = predict(images, mask)
            seconds = perf_counter() - tic
            total_s += seconds
            if start == 0:
                tic = perf_counter()
                reference = direct(estimator, images, mask)
                direct_s += perf_counter() - tic
                if not np.array_equal(reference, pred):
                    raise ValueError("Optimized and direct predictions disagree")
                matched_s += seconds
                compared += pred.size
            counts[j, sl] = (pred.reshape(len(images), len(mask)) == y[sl, None]).sum(1)
    return counts, dict(
        method=method,
        predict_seconds=total_s,
        predictions=sum(map(len, masks.values())) * len(x),
        benchmark_predictions=compared,
        benchmark_direct_seconds=direct_s,
        benchmark_used_seconds=matched_s,
    )


def count_split(job):
    seed, x, y, fitted = job
    with threadpool_limits(limits=1):
        geometry = all_masks()
        masks = {view: geometry[view] for view in VIEWS if view != "clean"}
        counts, costs = [], []
        for (model, selection), (estimator, cost) in zip(ENDPOINTS, fitted, strict=True):
            result, timings = count_views(model, estimator, x, y, masks)
            counts.append(result)
            costs.append(dict(seed=seed, model=model, selection=selection) | cost | timings)
        return np.stack(counts), costs


def scopes(frame):
    """Integer weights preserve exact ties, including when a row occurs repeatedly."""
    seeds = sorted(frame.seed.unique())
    for seed in seeds:
        yield "split", seed, (frame.seed == seed).astype("int64")
    yield "mean", None, np.ones(len(frame), dtype=np.int64)
    multiplicity = frame[["seed", "image_id"]].drop_duplicates().image_id.value_counts()
    yield "distinct", None, math.lcm(*range(1, len(seeds) + 1)) // frame.image_id.map(multiplicity)
    for seed in seeds:
        yield "omit", seed, (frame.seed != seed).astype("int64")


def contrasts(frame):
    """Equal-size splits. Integer counts and common denominators give exact signs."""
    rows = []
    columns = ["correct", "views", "correct16", "views16"]
    for scope, seed, weights in scopes(frame):
        totals = (
            frame[columns]
            .mul(weights, axis=0)
            .groupby([frame.model, frame.selection, frame.view])
            .sum()
        )
        for model, active in ENDPOINTS:
            if active == "random":
                continue
            for view in VIEWS:
                a, n, b, k = map(int, totals.loc[(model, active, view)])
                r, nr, s, ks = map(int, totals.loc[(model, "random", view)])
                if (n, k) != (nr, ks):
                    raise ValueError("Unpaired denominator")
                delta = Fraction(100 * (a - r), n)
                pilot = Fraction(100 * (b - s), k)
                if view == "clean":
                    clean = delta
                rows.append(
                    dict(
                        scope=scope,
                        seed=seed,
                        model=model,
                        view=view,
                        active_pp=100 * a / n,
                        random_pp=100 * r / n,
                        active16_pp=100 * b / k,
                        random16_pp=100 * s / k,
                        active_discrepancy_pp=float(Fraction(100 * a, n) - Fraction(100 * b, k)),
                        random_discrepancy_pp=float(Fraction(100 * r, n) - Fraction(100 * s, k)),
                        delta_pp=float(delta),
                        delta16_pp=float(pilot),
                        discrepancy_pp=float(delta - pilot),
                        minus_clean_pp=float(delta - clean),
                        minus_clean16_pp=float(pilot - clean),
                        sign_change=delta * pilot < 0,
                    )
                )
    return pd.DataFrame(rows).astype({"seed": "Int64"})


def report(table, costs, elapsed):
    mean = table[table.scope == "mean"]
    distinct = table[table.scope == "distinct"].set_index(["model", "view"])
    omitted = table[table.scope == "omit"].groupby(["model", "view"]).delta_pp
    split = table[table.scope == "split"]
    clean = mean[mean.view == "clean"].set_index("model").delta_pp
    half = mean[mean.view == "aligned50"].set_index("model").delta_pp
    if ((clean > 0) & (half >= 0)).any():
        verdict = "The aligned half-drop result meets the stated refutation criterion."
    elif (clean > 0).all():
        verdict = "The clean advantage turns negative at aligned half-drop for both families."
    else:
        verdict = "At least one family lacks a positive mean clean contrast."
    lines = [
        "# Exhaustive tile check",
        "",
        verdict,
        "",
        "Each entry compares active with random selection in percentage points. "
        "The gap subtracts the 16-view estimate from the exhaustive estimate. "
        "The clean baseline uses one view. Distinct weighting counts each source image "
        "once after averaging its split appearances.",
        "",
        "| Model | View | Exact | 16 views | Gap | Exact minus clean | Distinct | Omit one split |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    ranges = omitted.agg(["min", "max"])
    for r in mean.itertuples():
        key = (r.model, r.view)
        low, high = ranges.loc[key]
        lines.append(
            f"| {r.model.upper()} | {r.view} | {r.delta_pp:+.3f} | {r.delta16_pp:+.3f} "
            f"| {r.discrepancy_pp:+.3f} | {r.minus_clean_pp:+.3f} "
            f"| {distinct.loc[key, 'delta_pp']:+.3f} | {low:+.3f} to {high:+.3f} |"
        )
    lines += [
        "",
        "## Paired splits",
        "",
        "Each cell gives the exact contrast and its signed gap in parentheses. "
        "A dagger marks a strict sign reversal relative to the 16-view contrast.",
        "",
        "| Model | Seed | Clean | Aligned 25 | Shifted 25 | Aligned 50 | Shifted 50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (model, seed), group in split.groupby(["model", "seed"]):
        cells = [
            f"{r.delta_pp:+.3f} ({r.discrepancy_pp:+.3f})" + ("†" if r.sign_change else "")
            for r in group.itertuples()
        ]
        lines.append(f"| {model.upper()} | {seed} | " + " | ".join(cells) + " |")
    times = costs[["benchmark_direct_seconds", "benchmark_used_seconds"]].sum()
    lines += [
        "",
        f"Across {len(costs)} refits, all {costs.matched_predictions.sum():,} clean and sampled "
        f"predictions matched. The {costs.predictions.sum():,} masked evaluations covered "
        "1,820 quarter-drop and 12,870 half-drop masks per grid and test appearance. "
        f"Wall time was {elapsed:.2f} s.",
        "",
        f"Direct and selected methods agreed on the same {costs.benchmark_predictions.sum():,} "
        f"benchmark rows. Summed worker times were {times.iloc[0]:.3f} s and "
        f"{times.iloc[1]:.3f} s respectively ({times.iloc[0] / times.iloc[1]:.2f}×).",
        "",
        "The average over masks is exact for these images, fits and grids. "
        "Overlapping test sets still limit population inference. "
        "This exploratory check does not change the neural comparison.",
        "",
    ]
    return "\n".join(lines)


def provenance(base):
    from .artifacts import ROOT, sha256

    source = [
        "docs/EXACT_PLAN.md",
        "protocol.json",
        "uv.lock",
        "digits/exact.py",
        "digits/classical.py",
        "digits/cohort.py",
        "digits/masks.py",
        "digits/verify.py",
        "digits/artifacts.py",
    ]
    sources = {name: sha256(ROOT / name) for name in source}
    if sources["docs/EXACT_PLAN.md"] != ADDENDUM:
        raise ValueError("Changed finite-mask plan")
    inputs = ["manifest.json", "splits.json", "pools.json", "predictions.npz", "costs.csv"]
    return dict(source_files=sources, input_files={name: sha256(base / name) for name in inputs})


def check_records(frame, costs, metadata):
    pd.testing.assert_frame_equal(frame.drop(columns="correct"), metadata)
    if frame.correct.dtype.kind not in "iu" or not frame.correct.between(0, frame.views).all():
        raise ValueError("Invalid exhaustive counts")
    clean = frame[frame.view == "clean"]
    if not clean.correct.equals(clean.correct16):
        raise ValueError("Changed clean predictions")
    keys = ["seed", "model", "selection"]
    pd.testing.assert_frame_equal(
        costs[keys], metadata[keys].drop_duplicates().reset_index(drop=True)
    )
    masked = sum(VIEWS.values()) - 1
    expected = dict(
        predictions=450 * masked,
        matched_predictions=450 * 65,
        benchmark_predictions=BATCH * masked,
    )
    for name, count in expected.items():
        if not costs[name].eq(count).all():
            raise ValueError(f"Invalid {name}")
    allowed = {"lr": ["scaled_pixels"], "rf": ["pure_leaf_votes", "direct"]}
    for model, methods in allowed.items():
        if not costs.loc[costs.model == model, "method"].isin(methods).all():
            raise ValueError("Wrong prediction method")
    timings = costs[
        [
            "fit_seconds",
            "pilot_seconds",
            "predict_seconds",
            "benchmark_direct_seconds",
            "benchmark_used_seconds",
        ]
    ].to_numpy()
    if not (np.isfinite(timings) & (timings > 0)).all():
        raise ValueError("Invalid measured duration")
    return dict(
        refits=len(costs),
        image_rows=len(frame),
        distinct_images=frame.image_id.nunique(),
        **{name: int(costs[name].sum()) for name in expected},
    )


def render(frame, costs, elapsed):
    table = contrasts(frame)
    return {
        "contrasts.csv": table.to_csv(index=False, float_format="%.12f", lineterminator="\n"),
        "RESULTS.md": report(table, costs, elapsed),
    }


def audit(base, out):
    """Verify primary inputs, seals, pilot counts and regenerated summaries without refitting."""
    from .artifacts import sha256

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf8"))
    if (
        manifest["views"] != VIEWS
        or manifest["threads"] != 1
        or manifest["device"] != "cpu"
        or not 1 <= manifest["workers"] <= 5
        or not 0 < manifest["elapsed_seconds"] < math.inf
    ):
        raise ValueError("Invalid exhaustive run metadata")
    if manifest["provenance"] != provenance(base):
        raise ValueError("Changed source or primary inputs")
    if manifest["files"] != {k: sha256(out / k) for k in OUTPUTS}:
        raise ValueError("Changed exhaustive results")
    metadata, _ = load_inputs(base, fit=False)
    frame = pd.read_csv(out / "counts.csv")
    costs = pd.read_csv(out / "costs.csv", float_precision="round_trip")
    counts = check_records(frame, costs, metadata)
    if manifest["counts"] != counts:
        raise ValueError("Changed evaluation totals")
    for name, text in render(frame, costs, manifest["elapsed_seconds"]).items():
        if (out / name).read_bytes() != text.encode("utf8"):
            raise ValueError(f"Cannot reproduce {name} from counts")
    return counts


def run(base, out, workers):
    from .artifacts import seal

    if workers < 1:
        raise ValueError("Use at least one worker")
    start = perf_counter()
    inputs = provenance(base)
    out.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        metadata, jobs = load_inputs(base, fit=True)
    print("All 20 refits matched the saved predictions.", flush=True)
    workers = min(workers, len(jobs))
    masked, rows = [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for seed, (counts, timings) in enumerate(pool.map(count_split, jobs)):
            masked.append(counts)
            rows.extend(timings)
            print(f"Checked all masks for split {seed}.", flush=True)
    elapsed = perf_counter() - start
    costs = pd.DataFrame(rows)
    frame = metadata.copy()
    frame.insert(5, "correct", frame.correct16)
    frame.loc[frame.view != "clean", "correct"] = np.stack(masked).ravel()
    totals = check_records(frame, costs, metadata)
    frame.to_csv(out / "counts.csv", index=False, lineterminator="\n")
    costs.to_csv(out / "costs.csv", index=False, lineterminator="\n")
    for name, text in render(frame, costs, elapsed).items():
        (out / name).write_text(text, encoding="utf8", newline="\n")
    if inputs != provenance(base):
        raise ValueError("Source or primary inputs changed during evaluation")
    manifest = dict(provenance=inputs, workers=workers, threads=1, device="cpu", views=VIEWS)
    seal(out, manifest, totals, elapsed)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Verified full primary run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true", help="Audit existing output without fits")
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    if args.verify:
        print(audit(args.base, args.out))
    else:
        print(run(args.base, args.out, args.workers))


if __name__ == "__main__":
    main()
