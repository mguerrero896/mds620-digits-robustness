"""Build all report tables from a verified full run, with no training or cached state."""

import numpy as np
import pandas as pd

from .contrasts import (
    ACTIVE,
    KEYS,
    VIEWS,
    describe_effects,
    group_means,
    neural_contrasts,
    selection_effects,
    summarize_learning,
)
from .diagnostics import diagnose
from .verify import read_json


def _redraws(detail):
    d = detail[detail.variant.str.startswith("vs_redraw_")]
    # Average the eight controls within a split before contrasting splits.
    by_seed = d.groupby(["seed", "model", "view"], as_index=False).agg(
        effect_pp=("effect_pp", "mean"),
        interaction_pp=("interaction_pp", "mean"),
        min_pp=("effect_pp", "min"),
        max_pp=("effect_pp", "max"),
        active_wins=("effect_pp", lambda x: int((x > 1e-10).sum())),
    )
    return by_seed, describe_effects(by_seed, ["model", "view"])


def _reversal_by_seed(effects):
    sel = effects[
        (effects.budget == 410)
        & (effects.variant == "standard")
        & (effects.selection == effects.model.map(ACTIVE))
    ]
    wide = sel.pivot(index=["model", "seed"], columns="view", values="effect_pp")[
        VIEWS
    ].reset_index()
    for view in VIEWS[1:]:
        wide[f"{view}_interaction_pp"] = wide[view] - wide.clean
        wide[f"{view}_reversal"] = (wide.clean > 1e-10) & (wide[view] < -1e-10)
    return wide


def _costs(costs):
    costs = costs.copy()
    costs["predict_us_per_view"] = 1e6 * costs.predict_seconds / costs.images
    costs["peak_mib"] = costs.peak_cuda_bytes / (1024**2)
    costs["path_time"] = costs.cumulative_fit_seconds + costs.cumulative_query_seconds
    costs["training_examples_seen"] = costs.train_rows * costs.epochs.fillna(1)
    return costs.groupby(KEYS + ["device"], as_index=False).agg(
        parameters=("parameters", "first"),
        macs=("macs", "first"),
        rows=("train_rows", "first"),
        steps=("steps", "first"),
        exposures=("training_examples_seen", "first"),
        median_fit_s=("fit_seconds", "median"),
        mean_fit_s=("fit_seconds", "mean"),
        median_path_s=("path_time", "median"),
        median_predict_us=("predict_us_per_view", "median"),
        peak_mib=("peak_mib", "max"),
    )


def _intervention_cost(costs):
    origin = costs[(costs.passes == 0) & (costs.variant == "standard") & (costs.budget == 410)]
    extra = costs[costs.variant.isin(["masked_copy", "duplicate", "balanced", "fixed"])]
    comparison = extra.merge(
        origin[["model", "selection", "seed", "fit_seconds"]],
        on=["model", "selection", "seed"],
        validate="many_to_one",
        suffixes=("", "_base"),
    )
    comparison["extra_fit_seconds"] = comparison.fit_seconds - comparison.fit_seconds_base
    return comparison[
        [
            "seed",
            "model",
            "selection",
            "variant",
            "train_rows",
            "fit_seconds",
            "fit_seconds_base",
            "extra_fit_seconds",
        ]
    ]


def _neural_errors(errors, scores):
    main = scores[(scores.passes == 2) & (scores.selection == "random")]
    df = errors.merge(
        main[["fit_id", "model", "seed", "view"]], on=["fit_id", "view"], validate="many_to_one"
    )
    out = df.groupby(["model", "view", "digit"], as_index=False).agg(
        error_rate=("error_rate", "mean"),
        split_sd=("error_rate", "std"),
        appearances=("support", "sum"),
        **{f"p{i}": (f"p{i}", "mean") for i in range(10)},
    )
    values = out[[f"p{i}" for i in range(10)]].to_numpy(copy=True)
    values[np.arange(len(out)), out.digit] = -1
    out["most_common_wrong_digit"] = values.argmax(axis=1)
    out["wrong_digit_rate"] = values.max(axis=1)
    return out


def tables(base):
    if read_json(base / "manifest.json")["mode"] != "full":
        raise ValueError("Smoke runs cannot support scientific comparisons")
    scores, curves, errors, costs = [
        pd.read_csv(base / (name + ".csv"))
        for name in ("scores", "curves", "class_errors", "costs")
    ]
    primary, secondary, decision = neural_contrasts(scores, read_json(base / "config.json"))
    learning, historical = summarize_learning(curves)
    effects, interventions = selection_effects(scores)
    redraws, control_summary = _redraws(effects)
    regular = effects[~effects.variant.str.startswith("vs_redraw_")]
    normal = describe_effects(regular, ["model", "selection", "variant", "budget", "view"])
    paired = describe_effects(secondary, ["model", "comparison", "held_fixed", "view"])
    changes = describe_effects(
        interventions, ["model", "selection", "variant", "reference", "view"]
    )
    data = dict(
        summary=group_means(scores),
        primary=primary,
        secondary_by_seed=secondary,
        secondary=paired,
        learning_by_seed=learning,
        learning=historical,
        reversal_by_seed=_reversal_by_seed(effects),
        selection_by_seed=effects,
        selection_effects=normal,
        interventions_by_seed=interventions,
        interventions=changes,
        random_controls_by_seed=redraws,
        random_controls=control_summary,
        costs=_costs(costs),
        intervention_costs=_intervention_cost(costs),
        neural_errors=_neural_errors(errors, scores),
        **diagnose(base, scores),
    )
    return data, decision, (scores, curves, errors)
