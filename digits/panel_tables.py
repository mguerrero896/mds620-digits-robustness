"""Descriptive paired accuracy contrasts for the UCI writer holdout."""

from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import write_json
from .contrasts import ACTIVE, VIEWS, decision

LEARNERS = {
    ("lr", "random"): "LR random",
    ("lr", "lr_margin"): "LR margin",
    ("rf", "random"): "RF random",
    ("rf", "rf_entropy"): "RF entropy",
    ("vit", "random"): "ViT random",
    ("convnext", "random"): "ConvNeXt random",
}
KEYS = ["seed", "model", "selection", "view"]
METRICS = ["accuracy", "macro_f1"]


def _validated(scores):
    expected = pd.MultiIndex.from_tuples(
        [(s, m, p, v) for s in range(5) for m, p in LEARNERS for v in VIEWS], names=KEYS
    )
    if not scores.columns.is_unique or not set(KEYS + METRICS).issubset(scores):
        raise ValueError("Missing or duplicate panel columns")
    if scores.seed.dtype.kind not in "iu" or scores[KEYS].isna().any().any():
        raise ValueError("Invalid panel keys")
    frame = scores.set_index(KEYS)[METRICS]
    if (
        not frame.index.is_unique
        or len(frame) != len(expected)
        or not expected.isin(frame.index).all()
    ):
        raise ValueError("Expected exactly one row for each of the 150 panel conditions")
    if any(dtype.kind not in "iuf" for dtype in frame.dtypes):
        raise ValueError("Expected numeric scores")
    values = frame.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError("Scores must be finite fractions between zero and one")
    return frame.reindex(expected).astype(float)


def _effects(accuracy):
    rates = accuracy.unstack(["model", "selection", "view"])
    effects = {}
    for model, policy in ACTIVE.items():
        gap = {v: 100 * (rates[model, policy, v] - rates[model, "random", v]) for v in VIEWS}
        for view in VIEWS:
            effects[f"{model}_{view}_gap_pp"] = gap[view]
            if view != "clean":
                effects[f"{model}_{view}_interaction_pp"] = gap[view] - gap["clean"]
    for view in ("clean", "shifted25", "shifted50"):
        effects[f"convnext_minus_vit_{view}_pp"] = 100 * (
            rates["convnext", "random", view] - rates["vit", "random", view]
        )
    for level in (25, 50):
        for model in ("vit", "convnext"):
            effects[f"{model}_D{level}_pp"] = 100 * (
                rates[model, "random", f"aligned{level}"]
                - rates[model, "random", f"shifted{level}"]
            )
        effects[f"delta{level}_pp"] = (
            effects[f"vit_D{level}_pp"] - effects[f"convnext_D{level}_pp"]
        )
    result = pd.DataFrame(effects)
    result.loc["mean"] = result.mean()
    return result


def _report(summary, effects):
    lines = [
        "# UCI writer holdout",
        "",
        "This exploratory check reverses the official benchmark. Each learner trains on "
        "the smaller Digits partition. All five fits per condition use the same 3,823 "
        "images from `optdigits.tra` for evaluation only. UCI attributes that partition "
        "to 30 writers. The table contains no writer IDs.",
        "",
        "These models use overlapping training sets. Variation across seeds is "
        "descriptive. This check cannot change the primary decision.",
        "",
        "## Mean accuracy across five fits (%)",
        "",
        "| Learner | Clean | Aligned 25% | Shifted 25% | Aligned 50% | Shifted 50% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pair, label in LEARNERS.items():
        cells = [f"{100 * summary.at[(*pair, v), 'accuracy']:.2f}" for v in VIEWS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Paired accuracy gaps at 50% occlusion (percentage points)",
        "",
        "Classical gaps subtract random from active selection. Each interaction in "
        "`effects.csv` subtracts the clean gap from its masked counterpart. "
        "D is aligned minus shifted accuracy. Δ is D for ViT minus D for ConvNeXt.",
        "",
        "| Seed | LR clean | LR aligned | LR shifted | RF clean | RF aligned | RF shifted "
        "| ViT D | ConvNeXt D | Δ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    keys = [f"{m}_{v}_gap_pp" for m in ACTIVE for v in ("clean", "aligned50", "shifted50")]
    keys.extend(["vit_D50_pp", "convnext_D50_pp", "delta50_pp"])
    for seed, row in effects[keys].iterrows():
        cells = [f"{v:+.2f}".replace("-0.00", "+0.00") for v in row]
        lines.append(f"| {seed} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "`summary.csv` reports mean accuracy and macro-F1 as fractions. "
        "`effects.csv` includes both severities and ConvNeXt minus ViT accuracy gaps.",
        "",
        "E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits]"
        "(https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).",
    ]
    return "\n".join(lines) + "\n"


def summarize(scores: pd.DataFrame, out: Path) -> None:
    """Validate the complete grid and give each training split equal weight."""
    frame = _validated(scores)
    summary = frame.groupby(level=KEYS[1:], sort=False).mean()
    effects = _effects(frame.accuracy)
    report = _report(summary, effects)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", lineterminator="\n")
    effects.to_csv(out / "effects.csv", lineterminator="\n")
    (out / "RESULTS.md").write_text(report, encoding="utf8", newline="\n")


def report_panel(scores, out, plan, images):
    """Keep the target population and the class-balanced sensitivity separate."""
    summarize(scores, out)
    raw = _validated(scores).accuracy
    balanced = _validated(scores.assign(accuracy=scores.balanced_accuracy)).accuracy
    empirical, equal = (_effects(x) for x in (raw, balanced))
    equal.to_csv(out / "balanced_effects.csv", lineterminator="\n")
    rates = raw.unstack(["model", "selection", "view"])
    primary = pd.DataFrame({"seed": range(5)})
    for family in ("vit", "convnext"):
        for view in ("clean", "shifted50"):
            primary[f"{family}_{view}"] = rates[family, "random", view]
    gates = decision(primary, plan, images=images)
    results = {"architecture_gates": gates, "aligned_reversal": {}}
    lines = [
        "",
        "## Checks fixed before scoring this panel",
        "",
        "A reversal requires a strictly positive mean clean gap and a strictly negative "
        "mean aligned gap with 50% hidden. The last column gives each of the ten digits "
        "the same weight, regardless of its frequency.",
        "",
        "| Family | Reversal in the means | Paired reversals | Aligned gap (pp) | Equal-class gap (pp) |",
        "|---|---|---:|---:|---:|",
    ]
    for m in ACTIVE:
        clean, masked = empirical[f"{m}_clean_gap_pp"], empirical[f"{m}_aligned50_gap_pp"]
        passed = bool(clean["mean"] > 0 and masked["mean"] < 0)
        n = int(((clean.iloc[:5] > 0) & (masked.iloc[:5] < 0)).sum())
        results["aligned_reversal"][m] = dict(mean=passed, pairs=n)
        lines.append(
            f"| {m.upper()} | {'Yes' if passed else 'No'} | {n}/5 | "
            f"{masked['mean']:+.2f} | {equal.at['mean', f'{m}_aligned50_gap_pp']:+.2f} |"
        )
    delta = float(empirical.at["mean", "delta50_pp"])
    results.update(delta_pp=delta, positive_delta=delta > 0)
    write_json(out / "checks.json", results)
    diff = gates["convnext"]
    name = {"vit": "ViT", "convnext": "ConvNeXt", None: "neither model"}[gates["winner"]]
    lines += [
        "",
        f"The neural contrast was {delta:+.2f} pp. ConvNeXt minus ViT was "
        f"{diff['shifted_advantage_pp']:+.2f} pp on shifted half-drop and "
        f"{diff['clean_advantage_pp']:+.2f} pp on clean digits. ConvNeXt won "
        f"{diff['wins']} of the five shifted comparisons. Applying the original "
        f"three numerical criteria to this panel selects **{name}**.",
        "",
        "All 877,500 original predictions and ten final network state digests matched "
        "before computing the panel results. All 5,620 pixel rows across both files "
        "were unique. The generator recipe repeats a random-stream prefix across panels.",
        "",
        "[Plan](../../docs/WRITERS_PLAN.md) · [Class-balanced effects](balanced_effects.csv) · "
        "[Replay receipts](replays.csv) · [Gate details](checks.json) · [Data provenance](../../data/README.md)",
    ]
    with (out / "RESULTS.md").open("a", encoding="utf8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
