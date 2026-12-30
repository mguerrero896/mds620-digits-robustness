"""Replay frozen fits, then score them on one separate UCI writer panel."""

import hashlib
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import artifacts
from .artifacts import ROOT, digest_ids, seal, sha256, write_csv
from .classical import classifier
from .cohort import LabelOracle, cohort
from .masks import VIEW_SLICES, make_views
from .metrics import evaluate
from .panel_data import panel
from .panel_tables import LEARNERS, report_panel
from .replication import check_sources
from .training import configure, predict_network, train_network
from .verify import integrity, read_json, require, verify

PLAN_HASH = "3d0491d579b2028f5dd228d88f188834bfa7b6d850fff565c575d5a89e4c68ba"
PANEL_SIZE = 3823
TOTALS = {
    "classical_replays": 20,
    "neural_replays": 10,
    "reference_predictions": 30 * 65 * 450,
    "panel_predictions": 30 * 65 * PANEL_SIZE,
    "unique_panel_images": PANEL_SIZE,
}
SUMMARY = {
    "scores.csv",
    "summary.csv",
    "effects.csv",
    "balanced_effects.csv",
    "checks.json",
    "RESULTS.md",
}
FILES = SUMMARY | {"predictions.npz", "replays.csv"}


def _inputs(base):
    check_sources(base)
    sources = ("writers", "panel_data", "panel_tables", "contrasts", "verify", "replication")
    paths = [f"digits/{stem}.py" for stem in sources]
    paths += ["docs/WRITERS_PLAN.md", "data/optdigits.tes.gz", "data/optdigits.tra.gz"]
    source_files = {p: sha256(ROOT / p) for p in paths}
    require(source_files["docs/WRITERS_PLAN.md"] == PLAN_HASH, "Different writer protocol")
    return {"source_files": source_files, "main_sha256": sha256(base / "manifest.json")}


def _grid(base):
    table = pd.read_csv(base / "costs.csv", keep_default_na=False).set_index("fit_id")
    rows = {}
    for seed in range(5):
        for family, policy in LEARNERS:
            passes = 2 if family in ("vit", "convnext") else 0
            fid = f"s{seed}_{family}_{policy}_p{passes}_standard_410"
            r = table.loc[fid]
            require(
                (r.seed, r.model, r.selection, r.passes, r.variant, r.budget)
                == (seed, family, policy, passes, "standard", 410),
                "Wrong reference cell",
            )
            rows[fid] = r
    return rows


def _fit(data, ids, ref, plan, device):
    idx = np.flatnonzero(np.isin(data.train, ids))
    require(len(idx) == 410 and np.array_equal(data.train[idx], ids), "Acquired order mismatch")
    require(digest_ids(ids) == ref.pool_sha256, "Wrong selected images")
    x = data.x_train[idx]
    y = LabelOracle(data.y_train).reveal(idx)
    if ref.passes:
        model, costs, _ = train_network(
            x,
            y,
            family=ref.model,
            passes=2,
            seed=int(ref.seed),
            plan=plan["neural"],
            device=device,
        )
        for name in ("init_sha256", "state_sha256", "order_sha256"):
            require(costs[name] == ref[name], f"Replay drift in {name}")
        return model, costs["fit_seconds"]
    model = classifier(ref.model, trees=plan["rf_trees"])
    start = perf_counter()
    model.fit(x, y)
    return model, perf_counter() - start


def _predict(model, pixels, passes, device):
    x = pixels.reshape(-1, 64)
    p = predict_network(model, x, device) if passes else model.predict(x)
    require(p.dtype.kind in "iu" and p.min() >= 0 and p.max() <= 9, "Invalid predicted class")
    return p.reshape(pixels.shape[:2]).astype(np.uint8)


def _reference(fid, ref, pred):
    return dict(
        fit_id=fid,
        pool_sha256=ref.pool_sha256,
        state_sha256=ref.state_sha256,
        device=ref.device,
        original_sha256=hashlib.sha256(pred.astype("u1").tobytes()).hexdigest(),
    )


def _replay(base, out, pixels, grid, plan, device):
    pools = read_json(base / "pools.json")
    predictions, replays = {}, []
    with np.load(base / "predictions.npz", allow_pickle=False) as expected:
        for seed in plan["seeds"]:
            data = cohort(seed)
            previous = make_views(data.x_test, seed).pixels
            current = make_views(pixels, seed).pixels
            for fid, ref in grid.items():
                if ref.seed != seed:
                    continue
                ids = pools[str(seed)][ref.selection]
                model, fit_s = _fit(data, ids, ref, plan, device)
                p = _predict(model, previous, ref.passes, device)
                require(np.array_equal(p, expected[fid]), f"Unmatched replay {fid}")
                start = perf_counter()
                predictions[fid] = _predict(model, current, ref.passes, device)
                cost = dict(fit_seconds=fit_s, predict_seconds=perf_counter() - start)
                replays.append(_reference(fid, ref, p) | cost)
                del model
            del current
            print(f"Verified six replays for split {seed}", flush=True)
    np.savez_compressed(out / "predictions.npz", **predictions)
    write_csv(out / "replays.csv", replays)


def _check_replays(base, out, grid):
    replay = pd.read_csv(out / "replays.csv", keep_default_na=False)
    require(replay.fit_id.tolist() == list(grid), "Wrong set of replays")
    with np.load(base / "predictions.npz", allow_pickle=False) as original:
        for row in replay.to_dict("records"):
            fid = row["fit_id"]
            expected = _reference(fid, grid[fid], original[fid])
            require(all(row[k] == v for k, v in expected.items()), "Replay identity changed")
            for k in ("fit_seconds", "predict_seconds"):
                require(np.isfinite(row[k]) and row[k] > 0, "Bad replay cost")


def _materialize(out, dest, grid, pixels, y, plan):
    rows = []
    with np.load(out / "predictions.npz", allow_pickle=False) as preds:
        require(sorted(preds.files) == sorted(grid), "Incomplete panel predictions")
        for seed in plan["seeds"]:
            ink = make_views(pixels, seed).ink
            for fid, ref in grid.items():
                if ref.seed != seed:
                    continue
                p = preds[fid]
                require(
                    p.shape == (65, PANEL_SIZE) and p.dtype == np.uint8, "Bad panel shape or dtype"
                )
                for view, sl in VIEW_SLICES.items():
                    scores, confusion = evaluate(y, p[sl])
                    balanced = float((np.diag(confusion) / confusion.sum(axis=1)).mean())
                    info = dict(
                        fit_id=fid, seed=seed, model=ref.model, selection=ref.selection, view=view
                    )
                    rows.append(
                        info
                        | scores
                        | dict(
                            balanced_accuracy=balanced,
                            ink_removed=float(ink[sl].mean(axis=0).mean()),
                        )
                    )
    write_csv(dest / "scores.csv", rows)
    report_panel(pd.DataFrame(rows), dest, plan, PANEL_SIZE)


def run(base, out, *, check=False):
    """Require an immutable full reference, and never train in verification mode."""
    start = perf_counter()
    reference, plan = integrity(base)
    require(reference["mode"] == "full", "Writer evaluation requires a full main run")
    inputs = _inputs(base)
    grid = _grid(base)
    pixels, y = panel()
    if check:
        manifest = read_json(out / "manifest.json")
        require(
            manifest["inputs"] == inputs and manifest["counts"] == TOTALS, "Panel manifest changed"
        )
        require(
            {p.name for p in out.iterdir()} == FILES | {"manifest.json"}, "Unexpected panel files"
        )
        require(manifest["files"] == {k: sha256(out / k) for k in FILES}, "Panel evidence changed")
        _check_replays(base, out, grid)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            _materialize(out, dest, grid, pixels, y, plan)
            for name in SUMMARY:
                require(sha256(dest / name) == sha256(out / name), f"Writer table drift in {name}")
    else:
        verify(base)
        device = configure(reference["hardware"]["device"])
        manifest = {"source": artifacts._git(), "inputs": inputs, "device": device}
        out.mkdir(parents=True, exist_ok=False)
        with threadpool_limits(limits=1):
            _replay(base, out, pixels, grid, plan, device)
        _check_replays(base, out, grid)
        _materialize(out, out, grid, pixels, y, plan)
        integrity(base)
        require(_inputs(base) == inputs, "Panel inputs changed during replay")
        seal(out, manifest, TOTALS.copy(), perf_counter() - start)
    return TOTALS.copy()
