"""Keep the three README tables in sync with verified results."""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _table(headers, rows, *, text_columns):
    def row(values):
        if len(values) != len(headers):
            raise ValueError("Wrong table width")
        return "| " + " | ".join(values) + " |"

    alignment = ["---"] * text_columns + ["---:"] * (len(headers) - text_columns)
    return "\n".join([row(headers), row(alignment), *map(row, rows)])


def _pp(value):
    return f"{value:+.2f}".replace("-", "−")


def selection(results):
    basic = pd.read_csv(results / "report/reversal_by_seed.csv").groupby("model").mean()
    other = pd.read_csv(results / "writers/effects.csv", index_col="seed").loc["mean"]
    views = ["clean", "aligned50", "shifted50"]
    rows = []
    for family, label in (
        ("lr", "Logistic regression · margin"),
        ("rf", "Random forest · entropy"),
    ):
        rows.append([label, "Original splits", *[_pp(basic.at[family, v]) for v in views]])
        rows.append([label, "Other writers", *[_pp(other[f"{family}_{v}_gap_pp"]) for v in views]])
    return _table(
        ["Active rule", "Evaluation", "Clean", "50% aligned", "50% shifted"], rows, text_columns=2
    )


def models(results):
    summary = pd.read_csv(results / "report/summary.csv")
    frame = summary[
        (summary.variant == "standard")
        & (summary.selection == "random")
        & (summary.budget == 410)
        & summary.passes.isin([0, 2])
    ].set_index(["model", "view"])
    rows = []
    for model, label in (
        ("vit", "ViT"),
        ("convnext", "ConvNeXt"),
        ("lr", "Logistic regression"),
        ("rf", "Random forest"),
    ):
        values = [frame.at[(model, v), "accuracy"] for v in ("clean", "aligned50", "shifted50")]
        rows.append([label, *[f"{value:.2%}" for value in values]])
    return _table(["Model", "Clean", "50% aligned", "50% shifted"], rows, text_columns=1)


def paired(results):
    primary = pd.read_csv(results / "report/primary.csv")
    cols = ["vit_D_pp", "convnext_D_pp", "delta_pp"]
    decision = json.loads((results / "report/decision.json").read_bytes())
    if abs(primary.delta_pp.mean() - decision["delta_pp"]) > 1e-8:
        raise ValueError("Decision and paired scores disagree")
    rows = [[str(int(r.seed)), *[_pp(r[k]) for k in cols]] for _, r in primary.iterrows()]
    rows.append(["Mean", *[_pp(primary[k].mean()) for k in cols]])
    rows.append(["Sample SD", *[f"{primary[k].std(ddof=1):.2f}" for k in cols]])
    return _table(["Seed", "D for ViT", "D for ConvNeXt", "Δ"], rows, text_columns=1)


def rebuild(text, results):
    for key, make in (("selection", selection), ("models", models), ("paired", paired)):
        start, end = f"<!-- results:{key} -->", f"<!-- end:{key} -->"
        if text.count(start) != 1 or text.count(end) != 1 or text.index(end) < text.index(start):
            raise ValueError(f"Invalid README markers for {key}")
        text = (
            text.partition(start)[0]
            + start
            + "\n\n"
            + make(results)
            + "\n\n"
            + end
            + text.partition(end)[2]
        )
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Replace only the three tables")
    args = parser.parse_args()
    path = ROOT / "README.md"
    current = path.read_text(encoding="utf8")
    updated = rebuild(current, ROOT / "results")
    if args.refresh:
        path.write_text(updated, encoding="utf8", newline="\n")
    elif current != updated:
        raise SystemExit("README tables changed. Inspect the findings before using --refresh.")
    print("All three README tables match the saved evidence")
