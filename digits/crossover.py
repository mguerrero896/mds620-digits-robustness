"""Exploratory training-grid crossover on the verified full run, after primary analysis."""

import argparse
from math import fsum
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .artifacts import ROOT, TRAINING_SOURCES, digest_ids, seal, sha256
from .classical import HISTORICAL, selection_name
from .cohort import LabelOracle, cohort, positions
from .experiment import diagnostic_fit
from .masks import VIEW_SLICES, make_views, training_masks
from .verify import read_json, require, verify

OUTPUTS = {"predictions.npz", "per_seed.csv", "aggregate.csv", "RESULTS.md"}
GROUP = ["model", "selection", "severity"]


def _inputs(base):
    verify(base)
    manifest = read_json(base / "manifest.json")
    require(manifest["mode"] == "full", "Crossover requires the full experiment")
    sources = [f"digits/{s}.py" for s in (*TRAINING_SOURCES, "verify", "crossover")]
    return dict(
        analysis="post hoc",
        device="cpu",
        threads=1,
        base_manifest_sha256=sha256(base / "manifest.json"),
        input_files=manifest["files"],
        source_files={
            f: sha256(ROOT / f) for f in sources + ["docs/CROSSOVER_PLAN.md", "uv.lock"]
        },
    )


def _cells(base, *, fitting):
    plan = read_json(base / "config.json")
    paths = read_json(base / "acquisitions.json")
    for seed in plan["seeds"]:
        data = cohort(seed)
        masks = training_masks(
            seed, len(data.train), training_seed=plan["diagnostics"]["training_mask_seed"]
        )
        shifted = np.roll(masks, (1, 1), axis=(-2, -1)).reshape(-1, 64)
        views = make_views(data.x_test, seed).pixels.reshape(-1, 64) if fitting else None
        for model, policy in HISTORICAL:
            selection = selection_name(model, policy)
            acquired = np.asarray(paths[str(seed)][selection]).ravel()
            # Membership preserves the original training order, independent of query order.
            idx = positions(
                np.flatnonzero(np.isin(data.train, acquired)), size=len(data.train), count=410
            )
            key = f"s{seed}_{model}_{selection}"
            meta = dict(
                seed=seed,
                model=model,
                selection=selection,
                pool_sha256=digest_ids(data.train[idx]),
                mask_sha256=digest_ids(shifted[idx]),
            )
            if fitting:
                labels = LabelOracle(data.y_train).reveal(idx)
                fitted, cost = diagnostic_fit(
                    data.x_train[idx], labels, model, "masked_copy", plan["rf_trees"], shifted[idx]
                )
                start = perf_counter()
                raw = fitted.predict(views)
                meta.update(cost, predict_seconds=perf_counter() - start)
                require(
                    raw.dtype.kind in "iu" and raw.min() >= 0 and raw.max() < 10, "Invalid class"
                )
                yield key, meta, raw.reshape(65, 450).astype(np.uint8)
            else:
                yield key, meta, data.y_test


def _row(meta, truth, baseline, aligned, shifted, severity):
    # Every image receives the same number of draws. Integer differences keep ties exact.
    def hits(pred, view):
        return int(np.count_nonzero(pred[VIEW_SLICES[view]] == truth))

    a, s = f"aligned{severity}", f"shifted{severity}"
    aa, sa = hits(aligned, a), hits(shifted, a)
    ss, a_s = hits(shifted, s), hits(aligned, s)
    ba, bs = hits(baseline, a), hits(baseline, s)
    bc, ac, sc = [hits(p, "clean") for p in (baseline, aligned, shifted)]
    clean = 100 / len(truth)
    pp = clean / 16
    return dict(
        seed=meta["seed"],
        model=meta["model"],
        selection=meta["selection"],
        severity=severity,
        AA_pct=aa * pp,
        AS_pct=a_s * pp,
        SA_pct=sa * pp,
        SS_pct=ss * pp,
        aligned_component_pp=(aa - sa) * pp,
        shifted_component_pp=(ss - a_s) * pp,
        same_grid_pp=((aa - sa) + (ss - a_s)) * pp / 2,
        base_aligned_pct=ba * pp,
        base_shifted_pct=bs * pp,
        AA_gain_pp=(aa - ba) * pp,
        AS_gain_pp=(a_s - bs) * pp,
        SA_gain_pp=(sa - ba) * pp,
        SS_gain_pp=(ss - bs) * pp,
        base_clean_pct=bc * clean,
        aligned_clean_pct=ac * clean,
        shifted_clean_pct=sc * clean,
        aligned_clean_cost_pp=(bc - ac) * clean,
        shifted_clean_cost_pp=(bc - sc) * clean,
        clean_cost_of_shift_pp=(ac - sc) * clean,
    )


def _tables(base, out, fits):
    costs = pd.read_csv(base / "costs.csv")
    endpoint = costs[(costs.budget == 410) & (costs.passes == 0)]
    ids = endpoint.set_index(["seed", "model", "selection", "variant"]).fit_id
    rows = []
    with (
        np.load(base / "predictions.npz", allow_pickle=False) as original,
        np.load(out / "predictions.npz", allow_pickle=False) as new,
    ):
        require(sorted(new.files) == sorted(fits) and len(fits) == 20, "Wrong crossover grid")
        for key, meta, y in _cells(base, fitting=False):
            require(
                key in fits and fits[key].items() >= meta.items(), "Pool or training mask mismatch"
            )
            fit = fits[key]
            require(fit["device"] == "cpu" and fit["train_rows"] == 820, "Invalid CPU fit")
            for field in ("fit_seconds", "predict_seconds"):
                require(0 <= fit[field] < float("inf"), "Invalid timing")
            shifted = new[key]
            require(
                shifted.shape == (65, 450) and shifted.dtype == np.uint8 and shifted.max() < 10,
                "Invalid crossover predictions",
            )
            idx = meta["seed"], meta["model"], meta["selection"]
            plain, aligned = (original[ids.loc[(*idx, v)]] for v in ("standard", "masked_copy"))
            rows.extend(_row(meta, y, plain, aligned, shifted, level) for level in (25, 50))
    detail = pd.DataFrame(rows).sort_values(GROUP + ["seed"])
    groups = detail.groupby(GROUP)
    means = groups.mean().drop(columns="seed")
    means["sd_pp"] = groups.same_grid_pp.std()
    means["signs"] = groups.same_grid_pp.agg(
        lambda xs: "".join("+" if x > 0 else "-" if x < 0 else "0" for x in xs)
    )
    return detail, means.reset_index()


def _report(means, fit_seconds):
    lines = [
        "# Does matching the training and evaluation grids help?",
        "",
        "## Methods",
        "",
        "Post hoc analysis after viewing the main results. Each of 20 CPU refits kept the same "
        "410 labels and shifted the original 25% training masks circularly by (+1,+1) pixels. "
        "Each training row received one extra masked copy. Images stayed fixed. "
        f"Total fit time was {fit_seconds:.2f} seconds.",
        "",
        "A denotes aligned and S shifted, training first. The same-grid advantage averages "
        "AA − SA and SS − AS in percentage points. Positive values favor a matching grid. "
        "Signs follow seeds 0 through 4. SD describes the five overlapping splits.",
        "",
        "| Learner | Hidden | AA − SA | SS − AS | Same grid | SD | Signs |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in means.itertuples():
        lines.append(
            f"| {r.model.upper()} {r.selection} | {r.severity}% | {r.aligned_component_pp:+.2f} "
            f"| {r.shifted_component_pp:+.2f} | {r.same_grid_pp:+.2f} | {r.sd_pp:.2f} | `{r.signs}` |"
        )
    lines += [
        "",
        "## Comparison with no extra copy",
        "",
        "Masked gains equal augmented minus original accuracy in points. Clean costs reverse "
        "that subtraction, so a positive cost indicates lost clean accuracy.",
        "",
        "| Learner | Hidden | AA | AS | SA | SS | Clean cost A | Clean cost S |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in means.itertuples():
        lines.append(
            f"| {r.model.upper()} {r.selection} | {r.severity}% | {r.AA_gain_pp:+.2f} "
            f"| {r.AS_gain_pp:+.2f} | {r.SA_gain_pp:+.2f} | {r.SS_gain_pp:+.2f} "
            f"| {r.aligned_clean_cost_pp:+.2f} | {r.shifted_clean_cost_pp:+.2f} |"
        )
    lines += [
        "",
        "The shift changes visible strokes and wraps at image boundaries. These effects cannot "
        "be isolated from grid alignment here. Test images were reused. This exploratory check "
        "leaves the primary recommendation unchanged.",
    ]
    return "\n".join(lines) + "\n"


def run(base, out, *, check=False):
    inputs = _inputs(base)
    if check:
        manifest = read_json(out / "manifest.json")
        require(
            all(manifest[k] == v for k, v in inputs.items()), "Crossover input or code changed"
        )
        require(set(manifest["files"]) == OUTPUTS, "Crossover files missing")
        for name, digest in manifest["files"].items():
            require(sha256(out / name) == digest, f"Crossover digest mismatch for {name}")
        fits = manifest["fits"]
    else:
        out.mkdir(parents=True, exist_ok=False)
        start = perf_counter()
        fits, predictions = {}, {}
        with threadpool_limits(limits=1):
            for key, meta, pred in _cells(base, fitting=True):
                fits[key], predictions[key] = meta, pred
        np.savez_compressed(out / "predictions.npz", **predictions)
    detail, means = _tables(base, out, fits)
    counts = dict(
        cpu_fits=len(fits),
        training_rows=sum(f["train_rows"] for f in fits.values()),
        predictions=len(fits) * 65 * 450,
    )
    seconds = fsum(f["fit_seconds"] for f in fits.values())
    predict_seconds = fsum(f["predict_seconds"] for f in fits.values())
    texts = {
        "per_seed.csv": detail.to_csv(index=False, lineterminator="\n", float_format="%.12g"),
        "aggregate.csv": means.to_csv(index=False, lineterminator="\n", float_format="%.12g"),
        "RESULTS.md": _report(means, seconds),
    }
    for folder, files in ((ROOT, inputs["source_files"]), (base, inputs["input_files"])):
        require(
            all(sha256(folder / k) == v for k, v in files.items()),
            "Inputs changed during analysis",
        )
    require(
        sha256(base / "manifest.json") == inputs["base_manifest_sha256"], "Base manifest changed"
    )
    if check:
        require(
            counts == manifest["counts"]
            and seconds == manifest["fit_seconds"]
            and predict_seconds == manifest["predict_seconds"]
            and seconds + predict_seconds <= manifest["elapsed_seconds"] < float("inf"),
            "Crossover cost mismatch",
        )
        for name, text in texts.items():
            require((out / name).read_bytes() == text.encode(), f"Recomputed {name} mismatch")
    else:
        for name, text in texts.items():
            (out / name).write_bytes(text.encode())
        costs = dict(fits=fits, fit_seconds=seconds, predict_seconds=predict_seconds)
        seal(out, inputs | costs, counts, perf_counter() - start)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--verify", action="store_true", help="Recompute summaries without fitting"
    )
    args = parser.parse_args()
    print(run(args.base, args.out, check=args.verify))


if __name__ == "__main__":
    main()
