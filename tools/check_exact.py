"""Slow independent oracle for the classical finite-mask study.

This script uses only stock scikit-learn predictions. It imports no study code
and builds the masks by mapping each pixel to its covering tile in reverse.
It reads existing results and never writes or changes an experiment.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

METHODS = (("rf", "rf_entropy"), ("rf", "random"), ("lr", "lr_margin"), ("lr", "random"))
KEY = ["seed", "model", "selection", "image_id", "view"]
COLUMNS = ["correct", "views", "correct16", "views16"]


def tile_ids(offset):
    r, c = np.indices((8, 8)).reshape(2, -1)
    return 4 * (((r - offset) % 8) // 2) + ((c - offset) % 8) // 2


def every_mask():
    keep = {}
    for k in (4, 8):
        n = comb(16, k)
        blocked = np.zeros((n, 16), dtype=bool)
        blocked[np.arange(n)[:, None], list(combinations(range(16), k))] = True
        for shift, name in enumerate(("aligned", "shifted")):
            visible = ~blocked[:, tile_ids(shift)]
            np.testing.assert_array_equal(visible.sum(axis=1), np.full(n, 64 - 4 * k))
            np.testing.assert_array_equal(visible.sum(axis=0), np.full(64, comb(15, k)))
            keep[f"{name}{k * 100 // 16}"] = visible
    return keep


def sample_views(x, seed):
    images = [x[None]]
    for k in (4, 8):
        rng = np.random.default_rng([20261230, seed, k])
        keys = rng.random((16 if k == 4 else 8, len(x), 16))
        threshold = np.partition(keys, k - 1, axis=2)[:, :, k - 1 : k]
        blocked = keys <= threshold
        if not (blocked.sum(axis=2) == k).all():
            raise ValueError("Tied keys in the independent sampler")
        if k == 8:
            blocked = np.concatenate([blocked, ~blocked])
        images.extend(x[None] * ~blocked[:, :, tile_ids(s)] for s in (0, 1))
    return np.concatenate(images)


def matched_fits(raw):
    x, y = load_digits(return_X_y=True)
    pools = json.loads((raw / "pools.json").read_bytes())
    queries = json.loads((raw / "acquisitions.json").read_bytes())
    with np.load(raw / "predictions.npz", allow_pickle=False) as saved:
        for seed in range(5):
            split = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
            train, test = next(split.split(x, y))
            baseline = sample_views(x[test], seed)
            for model, policy in METHODS:
                ids = np.asarray(pools[str(seed)][policy])
                batches = np.asarray(queries[str(seed)][policy])
                if batches.shape != (41, 10) or np.unique(batches).size != 410:
                    raise ValueError("Incomplete acquisition history")
                np.testing.assert_array_equal(ids, train[np.isin(train, batches)])
                if model == "lr":
                    clf = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(solver="lbfgs", C=1, max_iter=2000, random_state=0),
                    )
                else:
                    clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
                clf.fit(x[ids], y[ids])
                pred = clf.predict(baseline.reshape(-1, 64)).reshape(65, 450)
                fid = f"s{seed}_{model}_{policy}_p0_standard_410"
                np.testing.assert_array_equal(pred, saved[fid], err_msg=fid)
                yield (seed, model, policy), clf, x[test], y[test], test, pred


def recount(job, masks):
    (seed, model, policy), clf, pixels, truth, test, pred = job
    pixels = pixels.astype(np.float32 if model == "rf" else np.float64)
    tables = []
    for i, view in enumerate(["clean", *masks]):
        start = 1 + (i - 1) * 16
        subset = pred[start : start + 16] if i else pred[:1]
        sampled = (subset == truth).sum(axis=0)
        if view == "clean":
            n, correct = 1, sampled
        else:
            n = len(masks[view])
            correct = np.zeros(len(truth), dtype=np.int64)
            for offset in range(0, n, 80):
                keep = masks[view][offset : offset + 80]
                inputs = pixels[:, None, :] * keep[None, :, :]
                answers = clf.predict(inputs.reshape(-1, 64)).reshape(len(truth), len(keep))
                correct += (answers == truth[:, None]).sum(axis=1)
        tables.append(
            pd.DataFrame(
                dict(
                    seed=seed,
                    model=model,
                    selection=policy,
                    image_id=test,
                    view=view,
                    correct=correct,
                    views=n,
                    correct16=sampled,
                    views16=len(subset),
                )
            )
        )
    return pd.concat(tables)


def audit(results, workers):
    start = perf_counter()
    actual = pd.read_csv(results / "exact/counts.csv").set_index(KEY, verify_integrity=True)
    with threadpool_limits(limits=1):
        masks = every_mask()
        jobs = sorted(matched_fits(results / "raw"), key=lambda item: item[0][1] != "rf")
        print("20 refits matched all 585,000 clean and sampled predictions.", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tables = list(pool.map(lambda j: recount(j, masks), jobs))
    expected = pd.concat(tables).set_index(KEY, verify_integrity=True)
    pd.testing.assert_frame_equal(
        expected[COLUMNS].sort_index(), actual[COLUMNS].sort_index(), check_exact=True
    )
    total = expected.views.sum() - int((expected.index.get_level_values("view") == "clean").sum())
    print(f"{total:,} masked predictions. All {len(actual):,} image-level rows agree.")
    print(f"Elapsed {perf_counter() - start:.2f} seconds with {workers} workers.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Evidence root with raw/ and exact/")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=3)
    args = parser.parse_args()
    audit(args.results, args.workers)
