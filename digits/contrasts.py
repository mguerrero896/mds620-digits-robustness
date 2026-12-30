"""Paired contrasts. Every reported split mean gives each of five splits equal weight."""

import numpy as np
import pandas as pd

from .metrics import curve_metrics

KEYS = ["model", "selection", "passes", "variant", "budget"]
VIEWS = ["clean", "aligned25", "shifted25", "aligned50", "shifted50"]
ACTIVE = {"lr": "lr_margin", "rf": "rf_entropy"}
HISTORICAL = {
    ("lr", "lr_margin"): (0.9689, 0.9689, 0.9269),
    ("lr", "random"): (0.9538, 0.9535, 0.8957),
    ("rf", "rf_entropy"): (0.9764, 0.9762, 0.8920),
    ("rf", "random"): (0.9511, 0.9510, 0.8804),
}


def summarize_learning(curves):
    rows = []
    for (seed, model, policy), part in curves.groupby(["seed", "model", "selection"]):
        path = part.sort_values("budget")
        if path.budget.tolist() != list(range(10, 411, 10)):
            raise ValueError("Full learning curve missing")
        rows.append(
            dict(
                seed=seed,
                model=model,
                selection=policy,
                accuracy=path.accuracy.iloc[-1],
                macro_f1=path.macro_f1.iloc[-1],
                **curve_metrics(path.budget, path.accuracy),
            )
        )
    detail = pd.DataFrame(rows)
    means = []
    for (model, policy), part in detail.groupby(["model", "selection"]):
        row = {"model": model, "selection": policy}
        historical = HISTORICAL.get((model, policy))
        for i, col in enumerate(("accuracy", "macro_f1", "aulc")):
            row[col] = part[col].mean()
            row[f"{col}_sd"] = part[col].std()
            if historical:
                row[f"{col}_historical"] = historical[i]
                row[f"{col}_difference_pp"] = 100 * (row[col] - historical[i])
        for level in (85, 90, 95):
            hits = part[f"first_{level}"]
            row[f"conditional_mean_{level}"] = hits.mean()
            row[f"missed_{level}"] = int(hits.isna().sum())
        means.append(row)
    return detail, pd.DataFrame(means)


def matrix(scores, model, selection, *, passes=0, variant="standard", budget=410):
    r = scores[
        (scores.model == model)
        & (scores.selection == selection)
        & (scores.passes == passes)
        & (scores.variant == variant)
        & (scores.budget == budget)
    ]
    wide = r.pivot(index="seed", columns="view", values="accuracy").reindex(columns=VIEWS)
    if wide.index.tolist() != list(range(5)) or not np.all((wide >= 0) & (wide <= 1)):
        raise ValueError(f"Incomplete five-split grid for {model}/{selection}/{variant}")
    return wide


def decision(primary, plan, *, images=450):
    """Integer counts make inclusive thresholds and strict per-split wins unambiguous."""
    if type(images) is not int or images not in (450, 3823):
        raise ValueError("Unknown evaluation panel size")
    rule = plan["primary"]
    if sorted(primary.seed.tolist()) != list(range(5)):
        raise ValueError("The architecture decision requires all five paired splits")

    def hits(family, view, n):
        x = primary[f"{family}_{view}"].to_numpy() * n
        if not np.all((x >= 0) & (x <= n) & (np.abs(x - np.rint(x)) < 1e-7)):
            raise ValueError("Accuracy incompatible with the registered denominator")
        return np.rint(x).astype(np.int64)

    shifted = hits("vit", "shifted50", images * 16) - hits("convnext", "shifted50", images * 16)
    clean = hits("vit", "clean", images) - hits("convnext", "clean", images)
    result = {"winner": None}
    for family, sign in (("vit", 1), ("convnext", -1)):
        gain = 100 * int(sign * shifted.sum()) / (5 * images * 16)
        clean_gain = 100 * int(sign * clean.sum()) / (5 * images)
        wins = int((sign * shifted > 0).sum())
        checks = dict(
            shifted=gain >= rule["shifted_gain_pp"],
            clean=clean_gain >= -rule["clean_loss_cap_pp"],
            consistency=wins >= rule["min_seed_wins"],
        )
        result[family] = dict(
            shifted_advantage_pp=gain, clean_advantage_pp=clean_gain, wins=wins, criteria=checks
        )
        if all(checks.values()):
            result["winner"] = family
    return result


def neural_contrasts(scores, plan):
    main = pd.DataFrame({"seed": range(5)})
    other = []
    for family in ("vit", "convnext"):
        panels = {
            (policy, p): matrix(scores, family, policy, passes=p)
            for policy in ("random", "lr_margin")
            for p in (1, 2)
        }
        panel = panels["random", 2]
        for view in VIEWS:
            main[f"{family}_{view}"] = panel[view]
        main[f"{family}_D_pp"] = 100 * (panel.aligned50 - panel.shifted50)
        for policy in ("random", "lr_margin"):
            c = panels[policy, 2] - panels[policy, 1]
            other.append(_long(c, model=family, comparison="two_minus_one", held_fixed=policy))
        for p in (1, 2):
            c = panels["lr_margin", p] - panels["random", p]
            other.append(
                _long(c, model=family, comparison="lr_margin_minus_random", held_fixed=f"pass_{p}")
            )
    delta = main["delta_pp"] = main.vit_D_pp - main.convnext_D_pp
    result = decision(main, plan)
    result.update(
        delta_pp=float(delta.mean()),
        delta_sd_pp=float(delta.std()),
        delta_by_seed_pp=delta.tolist(),
        delta_omit_one_pp=[float(delta.drop(i).mean()) for i in delta.index],
    )
    return main, pd.concat(other, ignore_index=True), result


def _long(difference, **labels):
    df = (
        (100 * difference)
        .reset_index()
        .melt(id_vars="seed", var_name="view", value_name="effect_pp")
    )
    return df.assign(**labels)


def selection_effects(scores):
    rows = []
    interventions = []
    for model, active in ACTIVE.items():
        baseline = matrix(scores, model, "random")
        for variant in (
            "standard",
            "balanced",
            "duplicate",
            "masked_copy",
            *(["fixed"] if model == "lr" else []),
        ):
            for budget in [110, 210, 310, 410] if variant == "standard" else [410]:
                selected = matrix(scores, model, active, variant=variant, budget=budget)
                random = matrix(scores, model, "random", variant=variant, budget=budget)
                rows.append(
                    _long(
                        selected - random,
                        model=model,
                        selection=active,
                        variant=variant,
                        budget=budget,
                    )
                )
            if variant != "standard":
                for policy in (active, "random"):
                    new = matrix(scores, model, policy, variant=variant)
                    ref = matrix(scores, model, policy)
                    interventions.append(
                        _long(
                            new - ref,
                            model=model,
                            selection=policy,
                            variant=variant,
                            reference="standard",
                        )
                    )
                    if variant == "masked_copy":
                        dup = matrix(scores, model, policy, variant="duplicate")
                        interventions.append(
                            _long(
                                new - dup,
                                model=model,
                                selection=policy,
                                variant=variant,
                                reference="duplicate",
                            )
                        )
        for policy, variant in (
            (("lr_entropy" if model == "lr" else "rf_margin"), "standard"),
            (("rf_entropy" if model == "lr" else "lr_margin"), "transfer"),
        ):
            selected = matrix(scores, model, policy, variant=variant)
            rows.append(
                _long(
                    selected - baseline, model=model, selection=policy, variant=variant, budget=410
                )
            )
        for j in range(8):
            control = matrix(scores, model, f"random_{j}", variant="redraw")
            rows.append(
                _long(
                    matrix(scores, model, active) - control,
                    model=model,
                    selection=active,
                    variant=f"vs_redraw_{j}",
                    budget=410,
                )
            )
    detail = pd.concat(rows, ignore_index=True)
    keys = ["seed", "model", "selection", "variant", "budget"]
    clean = detail[detail.view == "clean"][keys + ["effect_pp"]].rename(
        columns={"effect_pp": "clean_pp"}
    )
    detail = detail.merge(clean, on=keys, validate="many_to_one")
    detail["interaction_pp"] = detail.effect_pp - detail.clean_pp
    return detail, pd.concat(interventions, ignore_index=True)


def group_means(scores):
    return scores.groupby(KEYS + ["view"], as_index=False).agg(
        accuracy=("accuracy", "mean"),
        sd=("accuracy", "std"),
        macro_f1=("macro_f1", "mean"),
        pilot_macro_f1=("pilot_macro_f1", "mean"),
        retention=("retention", "mean"),
        ink_removed=("ink_removed", "mean"),
    )


def describe_effects(effects, groups):
    """SD describes variation across dependent splits. It is not a standard error."""
    rows = []
    for index, part in effects.groupby(groups):
        e = part.sort_values("seed")
        if e.seed.tolist() != list(range(5)):
            raise ValueError("Unbalanced contrast")
        row = dict(zip(groups, index, strict=True))
        v = e.effect_pp
        omitted = (v.sum() - v) / 4
        row.update(
            mean_pp=v.mean(),
            sd_pp=v.std(),
            wins=int((v > 1e-10).sum()),
            losses=int((v < -1e-10).sum()),
            omit_min_pp=omitted.min(),
            omit_max_pp=omitted.max(),
        )
        if "interaction_pp" in e:
            row.update(
                interaction_pp=e.interaction_pp.mean(), interaction_sd_pp=e.interaction_pp.std()
            )
        rows.append(row)
    return pd.DataFrame(rows)
