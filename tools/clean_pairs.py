"""Attribute the aligned half-drop gap to four disjoint clean prediction groups."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

ROOT = Path(__file__).resolve().parents[1]
CELLS = ("both", "active_only", "random_only", "neither")


def partition(active, random):
    """Inputs have one clean row followed by 16 aligned views, one column per image."""
    a, b = np.asarray(active), np.asarray(random)
    if (
        a.shape != b.shape
        or a.ndim != 2
        or a.shape[0] != 17
        or not a.size
        or a.dtype.kind != "b"
        or b.dtype.kind != "b"
    ):
        raise ValueError("Expected two nonempty 17 by n arrays of correctness indicators")
    x, y = a[0], b[0]
    groups = (x & y, x & ~y, ~x & y, ~x & ~y)
    scale = 100 / (16 * a.shape[1])
    diff = a[1:].sum(axis=0) - b[1:].sum(axis=0)
    contribution = [int(diff[g].sum()) for g in groups]
    clean = 16 * (int(x.sum()) - int(y.sum()))
    losses = int((x & ~a[1:]).sum()) - int((y & ~b[1:]).sum())
    recoveries = int((~x & a[1:]).sum()) - int((~y & b[1:]).sum())
    gap = int(diff.sum())
    if sum(contribution) != gap or clean - losses + recoveries != gap:
        raise RuntimeError("Paired error partitions failed to reconcile")
    return {
        "clean": clean * scale,
        "masked": gap * scale,
        "excess_losses": losses * scale,
        "extra_recoveries": recoveries * scale,
        "share_both": 100 * (x & y).sum() / a.shape[1],
        **{name: c * scale for name, c in zip(CELLS, contribution, strict=True)},
    }


def contrasts(results):
    raw = results / "raw"
    targets = load_digits().target
    splits = json.loads((raw / "splits.json").read_bytes())
    with gzip.open(ROOT / "data/optdigits.tra.gz", "rb") as file:
        other = np.loadtxt(file, delimiter=",", usecols=64, dtype=int)
    original = pd.read_csv(results / "report/reversal_by_seed.csv").set_index(["model", "seed"])
    panel = pd.read_csv(results / "writers/effects.csv", index_col="seed")
    rows = []
    for folder, label in (("raw", "Original"), ("writers", "Other writers")):
        with np.load(results / folder / "predictions.npz", allow_pickle=False) as p:
            for m, rule in (("lr", "lr_margin"), ("rf", "rf_entropy")):
                for seed in range(5):
                    y = targets[splits[str(seed)]["test"]] if folder == "raw" else other
                    pair = [
                        p[f"s{seed}_{m}_{k}_p0_standard_410"][[0, *range(33, 49)]] == y
                        for k in (rule, "random")
                    ]
                    record = partition(*pair)
                    for key, view in (("clean", "clean"), ("masked", "aligned50")):
                        expected = (
                            original.at[(m, seed), view]
                            if folder == "raw"
                            else panel.at[str(seed), f"{m}_{view}_gap_pp"]
                        )
                        if not np.isclose(record[key], expected, atol=1e-9, rtol=0):
                            raise ValueError("Error contributions and recorded contrasts disagree")
                    rows.append(dict(panel=label, model=m, seed=seed, **record))
    return pd.DataFrame(rows)


def tables(frame):
    contributions = [
        "| Panel | Model | Both correct (%) | Both | Active only | Random only | Neither | Masked gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    transitions = [
        "| Panel | Model | Clean gap | Extra losses | Extra recoveries | Masked gap |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (panel, model), r in frame.groupby(["panel", "model"], sort=False).mean().iterrows():
        base = f"| {panel} | {model.upper()} | "
        parts = " | ".join(f"{r[k]:+.3f}" for k in CELLS)
        contributions.append(base + f"{r.share_both:.2f} | {parts} | {r.masked:+.3f} |")
        transitions.append(
            base + f"{r.clean:+.3f} | {r.excess_losses:+.3f} | "
            f"{r.extra_recoveries:+.3f} | {r.masked:+.3f} |"
        )
    return "\n".join(contributions), "\n".join(transitions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Require both tables in the interpretation"
    )
    args = parser.parse_args()
    blocks = tables(contrasts(ROOT / "results"))
    if args.check:
        doc = (ROOT / "docs/INTERPRETATION.md").read_text(encoding="utf8")
        if any(doc.count(t) != 1 for t in blocks):
            raise SystemExit("The paired error tables need review")
        print("Both paired error decompositions agree with the predictions.")
    else:
        print("\n\n".join(blocks))
