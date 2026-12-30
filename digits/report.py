"""Regenerate the study report entirely from verified prediction artifacts."""

import pandas as pd

from .artifacts import sha256, write_json
from .contrasts import ACTIVE
from .figures import draw_examples, make_figures
from .tables import tables
from .verify import read_json, verify

NAMES = {"vit": "ViT", "convnext": "ConvNeXt", "lr": "LR", "rf": "RF"}
CONDITIONS = {
    "lr_margin": "LR margin",
    "rf_entropy": "RF entropy",
    "lr_entropy": "LR entropy",
    "rf_margin": "RF margin",
    "random": "random",
    "full": "supervised",
}
HALF = ("clean", "aligned50", "shifted50")


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return "\n".join(
        [
            line(headers),
            line(["---"] + ["---:"] * (len(headers) - 1)),
            *(line(row) for row in rows),
        ]
    )


def pp(value):
    return f"{value:+.2f}" if abs(value) >= 0.005 else "0.00"


def _paired(data, keys, values="mean_pp"):
    return data.pivot(index=keys, columns="view", values=values).sort_index()


def _primary(t, d):
    p = t["primary"]
    key = d["winner"]
    recommendation = (
        f"{NAMES[key]} clears all three thresholds, with "
        f"{d[key]['shifted_advantage_pp']:+.2f} pp on shifted images, "
        f"{d[key]['clean_advantage_pp']:+.2f} pp on clean images and "
        f"{d[key]['wins']}/5 shifted wins."
        if key
        else "Neither family clears all three thresholds. There is no clear winner."
    )
    rows = []
    for i in range(6):
        r = p.iloc[i] if i < 5 else p.mean()
        rows.append(
            [
                i if i < 5 else "**Mean**",
                *[f"{100 * r[f'{m}_{v}']:.2f}" for m in ("vit", "convnext") for v in HALF],
                pp(r.vit_D_pp),
                pp(r.convnext_D_pp),
                pp(r.delta_pp),
            ]
        )
    summary = t["summary"]
    nets = summary[(summary.passes == 2) & (summary.selection == "random")]
    net_rows = []
    for m in ("vit", "convnext"):
        for v in HALF:
            x = nets[(nets.model == m) & (nets.view == v)].iloc[0]
            net_rows.append(
                [
                    NAMES[m],
                    v,
                    f"{100 * x.accuracy:.2f}",
                    f"{100 * x.sd:.2f}",
                    f"{100 * x.retention:.2f}",
                    f"{x.macro_f1:.4f}",
                ]
            )
    robust = t["image_sensitivity"].query("view=='D'").iloc[0]
    same_pool = summary[
        (summary.selection == "random")
        & (summary.budget == 410)
        & (summary.variant == "standard")
        & (summary.view == "shifted50")
        & summary.passes.isin([0, 2])
    ].set_index("model")
    comparison = ", ".join(
        f"{NAMES[m]} {100 * same_pool.loc[m, 'accuracy']:.2f}%"
        for m in ("rf", "lr", "convnext", "vit")
    )
    return f"""## Primary comparison

**{recommendation}** This recommendation applies only to the two tested neural families. The rule requires at least 2 pp better mean shifted accuracy, at most 1 pp worse clean accuracy and at least four strict shifted wins. It has no significance interpretation.

The rule prioritizes one specific mask position. On the aligned half-drop grid the ViT-minus-ConvNeXt difference is {pp(100 * (p.vit_aligned50 - p.convnext_aligned50).mean())} pp, compared with {pp(100 * (p.vit_shifted50 - p.convnext_shifted50).mean())} pp on the shifted grid. For perspective, shifted accuracy on exactly the same 410 random IDs was {comparison}. The recommendation makes no claim about the strongest model across all four families.

The paired estimate is **Δ = {pp(d["delta_pp"])} pp** (sample SD {d["delta_sd_pp"]:.2f} pp). For each learner, D = 100 × (aligned − shifted accuracy). Δ = D(ViT) − D(ConvNeXt). A positive value means moving the mask hurts ViT more, measured relative to each network’s own aligned accuracy. Negative D means that shifting helped.

![Paired penalties, their difference and absolute accuracies](primary.png)

Percent correct, two passes and the same 410 training labels. The first ten are one per class. The other 400 are sampled uniformly without replacement. A and S denote aligned and shifted masks covering half the image. The last three columns are percentage points.

{table(["Seed", "ViT clean", "ViT A", "ViT S", "Conv clean", "Conv A", "Conv S", "D ViT", "D Conv", "Δ"], rows)}

{table(["Network", "View", "Accuracy %", "SD pp", "Retained %", "Macro-F1"], net_rows)}

Removing one split at a time gives Δ from {robust.omit_min_pp:.2f} to {robust.omit_max_pp:.2f} pp. Averaging repeat appearances within each original image first yields {robust.distinct_mean_pp:.2f} pp. Restricting each split to images both models classified correctly in clean form yields {robust.both_clean_pp:.2f} pp across {int(robust.shared_clean_appearances):,} appearances. This last subset conditions on outcomes and answers a different question. Neither check makes the splits independent.

The [decision file](decision.json) records the gates separately. The [primary table](primary.csv) includes the quarter-drop views. All retentions are computed within split before taking their mean."""


def _reversal(t):
    a = t["reversal_by_seed"]
    detail = [
        [
            f"{r.model.upper()} · {r.seed}",
            *[
                pp(getattr(r, k))
                for k in (
                    "clean",
                    "aligned25",
                    "shifted25",
                    "aligned50",
                    "shifted50",
                    "aligned50_interaction_pp",
                    "shifted50_interaction_pp",
                )
            ],
        ]
        for r in a.itertuples()
    ]
    for m, part in a.groupby("model"):
        detail.append(
            [
                f"**{m.upper()} mean**",
                *[
                    pp(part[k].mean())
                    for k in (
                        "clean",
                        "aligned25",
                        "shifted25",
                        "aligned50",
                        "shifted50",
                        "aligned50_interaction_pp",
                        "shifted50_interaction_pp",
                    )
                ],
            ]
        )
    rates = t["selection_effects"]
    r = rates[(rates.selection == rates.model.map(ACTIVE)) & (rates.variant == "standard")]
    mid = _paired(r, ["model", "budget"])
    time_rows = [
        [name.upper(), b, *[pp(row[k]) for k in HALF]] for (name, b), row in mid.iterrows()
    ]
    signs = []
    for model in ACTIVE:
        part = a[a.model == model]
        signs.append(
            f"{model.upper()} switched from a clean win to an aligned loss in "
            f"{int(part.aligned50_reversal.sum())}/5 splits and to a shifted loss in "
            f"{int(part.shifted50_reversal.sum())}/5."
        )
    return f"""## Does uncertainty sampling still help when strokes disappear?

{" ".join(signs)} The comparison is within each family. LR uses minimum margin and RF maximum entropy. A sign reversal requires a strictly positive clean advantage and a strictly negative masked one.

![Accuracy and active minus uniform contrasts by view](sensitivity.png)

Active minus uniform accuracy in pp. A25 and S25 hide four tiles. A50 and S50 hide eight. The interaction I subtracts the clean advantage from the masked advantage at 50%. A negative interaction can occur without a sign reversal.

{table(["Method · seed", "Clean", "A25", "S25", "A50", "S50", "I aligned", "I shifted"], detail)}

### Dependence on label budget

{table(["Model", "Labels", "Clean pp", "A50 pp", "S50 pp"], time_rows)}

The 410-label result alone cannot establish a monotone trend. [Every paired difference](selection_by_seed.csv) and [dispersion, signs and leave-one-split-out ranges](selection_effects.csv) are available for inspection."""


def _alternatives(t):
    effects = t["selection_effects"]
    effects = effects[effects.budget == 410]
    grouped = _paired(effects, ["model", "selection", "variant"])
    methods = [
        [m.upper(), CONDITIONS[q], v, *[pp(row[k]) for k in HALF]]
        for (m, q, v), row in grouped.iterrows()
    ]
    for m, p in _paired(t["random_controls"], ["model"]).iterrows():
        methods.append(
            [m.upper(), CONDITIONS[ACTIVE[m]], "vs. 8 redraws", *[pp(p[k]) for k in HALF]]
        )
    movement = t["interventions"]
    changes = _paired(
        movement[movement.variant.isin(["fixed", "masked_copy"])],
        ["model", "selection", "variant", "reference"],
    )
    costs = t["intervention_costs"].groupby(["model", "selection", "variant"]).fit_seconds.median()
    gains = [
        [
            m.upper(),
            CONDITIONS[q],
            v,
            ref,
            *[pp(row[k]) for k in HALF],
            f"{costs[m, q, v] * 1000:.1f}",
        ]
        for (m, q, v, ref), row in changes.iterrows()
    ]
    selected = t["pool_composition"]
    freq = (
        selected[selected.selection.isin(["lr_margin", "rf_entropy", "random"])]
        .groupby("selection")
        .mean()
    )
    selection = [
        [
            CONDITIONS[k],
            f"{r.n0:.1f}",
            f"{r.n8:.1f}",
            f"{r.tv_uniform:.3f}",
            f"{r.shared_with_random:.1f}",
            f"{r.ink_mean:.1f}",
        ]
        for k, r in freq.iterrows()
    ]
    image = t["image_sensitivity"]
    tests = [
        [
            r.comparison.upper(),
            r.view,
            pp(r.split_mean_pp),
            pp(r.distinct_mean_pp),
            pp(r.both_clean_pp),
            f"{r.left_only_pp:.2f}",
            f"{r.right_only_pp:.2f}",
        ]
        for r in image.itertuples()
        if r.view in HALF[1:] and r.comparison in ACTIVE
    ]
    breakdown = t["class_contributions"]
    costs_by_digit = []
    for m in ACTIVE:
        part = breakdown[(breakdown.comparison == m) & (breakdown.view == "aligned50")]
        for r in part.nsmallest(2, "contribution_pp").itertuples():
            costs_by_digit.append(
                [m.upper(), r.digit, pp(r.conditional_pp), pp(r.contribution_pp)]
            )
    return f"""## Attempts to explain or overturn the reversal

### Same labels, different training choices

The first three numeric columns are active minus uniform accuracy in pp. For the crossed policies, the **learner** is the classifier that gets fitted. The **selector** names the model that collected the labels. Transfer reuses the other family’s pool. The eight extra uniform pools share the ten initial examples. They are averaged within split before averaging across splits.

{table(["Learner", "Selector", "Condition", "Clean", "A50", "S50"], methods)}

![Five paired differences and the mean for each intervention](diagnostics.png)

Against the eight within-split redraw means, RF under shifted half-drop has an active advantage of {pp(t["random_controls"].query("model=='rf' and view=='shifted50'").mean_pp.item())} pp. Active selection wins on {int(t["random_controls"].query("model=='rf' and view=='shifted50'").wins.item())}/5 splits with this alternative reference. The random baseline matters. The [individual draw ranges](random_controls_by_seed.csv) show how much.

The fixed-scale diagnostic changes the LR input map to x/16 after acquisition. This also changes the effective regularization on raw features. Class weights use only acquired class frequencies. The duplicate control adds an exact second copy of every row. It can affect effective regularization and tree bootstraps. These interventions test specific explanations without isolating a unique cause.

### Does augmentation buy general robustness?

Changes in pp relative to the stated reference, on the same labels. One aligned training copy with 25% hidden doubles 410 rows to 820, uses a separate training generator and requires no additional labels. Fit time is the median for the intervention alone. The [timing breakdown](intervention_costs.csv) includes paired extra seconds.

{table(["Model", "Pool", "Intervention", "vs.", "Clean", "A50", "S50", "Fit ms"], gains)}

The clean duplicate comparison controls the number of rows. A gain confined to one alignment is evidence against a general benefit across mask locations. [All intervention differences](interventions_by_seed.csv) include the 25% views.

### Selection changes who gets labelled

The table shows mean counts of two illustrative digits, total variation from a uniform ten-class distribution, overlap with the uniform pool and mean summed pixel intensity per acquired image.

{table(["Pool", "Zeros", "Eights", "TV", "Shared IDs", "Ink"], selection)}

The two largest negative class contributions to the aligned half-drop gap for each classifier follow. Conditional difference averages only that class. Contribution multiplies this by its fraction of test appearances. Contributions across all ten digits sum to the overall gap.

{table(["Model", "True digit", "Conditional pp", "Contribution pp"], costs_by_digit)}

A class-frequency difference is descriptive. It cannot explain which examples within a digit were chosen. See [all class contributions](class_contributions.csv) and [training composition](pool_composition.csv).

### Repeat appearances and paired errors

All columns are in percentage points. Distinct gives each original image the same weight after averaging its appearances. Both clean selects the images correctly classified cleanly by both learners. The final columns report the share of all paired views on which exactly one classifier was correct.

{table(["Model", "View", "Equal splits", "Distinct", "Both clean", "Active only", "Random only"], tests)}

[Per-image sensitivity summaries](image_sensitivity.csv) include all views, subset sizes and the leave-one-split-out ranges."""


def _learning(t):
    frame = t["learning"]
    learning = []
    historical = []
    for r in frame.itertuples():
        hits = []
        for threshold in (85, 90, 95):
            typical = getattr(r, f"conditional_mean_{threshold}")
            missed = getattr(r, f"missed_{threshold}")
            hits.append(f"{typical:g} ({missed})" if pd.notna(typical) else f"— ({missed})")
        name = f"{r.model.upper()} · {CONDITIONS[r.selection].split()[-1]}"
        learning.append([name, f"{r.accuracy:.4f}", f"{r.macro_f1:.4f}", f"{r.aulc:.4f}", *hits])
        if pd.notna(r.accuracy_historical):
            historical.append(
                [
                    name,
                    f"{r.accuracy_historical:.4f}",
                    f"{r.accuracy:.4f}",
                    f"{r.aulc_historical:.4f}",
                    f"{r.aulc:.4f}",
                    f"{r.aulc_difference_pp:+.4f}",
                ]
            )
    full = t["summary"].query("selection=='full' and view=='clean'").set_index("model")
    return f"""## Clean learning curves

![Mean accuracy over 41 budgets and two supervised references](curves.png)

Each train split has 1,347 labelled examples available to the simulator. A privileged class-stratified start supplies one per digit. After that the policies see probabilities or a pool size. Each fit starts over. AULC is the trapezoidal integral of accuracy over 10–410 labels divided by 400, computed per split. Parentheses count **misses out of five**. First-crossing means are conditional on reaching the threshold at least once.

{table(["Method", "Accuracy", "Macro-F1", "AULC", "85% (miss)", "90% (miss)", "95% (miss)"], learning)}

The separate 1,347-label references have mean accuracy {full.loc["lr", "accuracy"]:.4f} for LR and {full.loc["rf", "accuracy"]:.4f} for RF. They are empirical comparisons without an acquisition curve. LR entropy and RF margin are extensions. A comparison that changes both the learner and the policy cannot identify either effect alone.

### Agreement with the historical four curves

{table(["Method", "Old accuracy", "New accuracy", "Old AULC", "New AULC", "Δ AULC pp"], historical)}

The historical report rounded to four decimals. A tiny difference from a rounded value is expected. The earlier workflow displayed integer crossing means. For example, a conditional mean of 352.5 can display as 352 with ties-to-even formatting. See [all split-level first crossings](learning_by_seed.csv) and [unrounded comparisons](learning.csv)."""


def _neural_and_errors(t):
    secondary = _paired(t["secondary"], ["model", "comparison", "held_fixed"])
    rows = [
        [
            NAMES[m],
            "2 − 1 passes" if c == "two_minus_one" else "LR margin − uniform",
            fixed.replace("_", " "),
            *[pp(row[k]) for k in HALF],
        ]
        for (m, c, fixed), row in secondary.iterrows()
    ]
    err = t["neural_errors"].query("view=='shifted50'").set_index(["model", "digit"])
    erows = []
    for digit in range(10):
        row = [digit]
        for m in ("vit", "convnext"):
            r = err.loc[m, digit]
            row.extend(
                [
                    f"{100 * r.error_rate:.1f}",
                    f"{int(r.most_common_wrong_digit)} ({100 * r.wrong_digit_rate:.1f}%)",
                ]
            )
        erows.append(row)
    ink = t["ink_changes"].groupby("percent").mean()
    return f"""## Transfer, extra passes and failure modes

Within each architecture, the following contrasts are paired by split, in pp. Transfer means using LR-margin indices for training. Neither neural network selected any labels. Extra passes also increase executed depth, so these differences cannot be attributed to weight sharing alone.

{table(["Network", "Difference", "Held fixed", "Clean", "A50", "S50"], rows)}

[Split-level secondary contrasts](secondary_by_seed.csv) and [their dispersion](secondary.csv) cover both severities. The grid has one label budget for neural models. It cannot establish their label efficiency.

### Which digits break?

The primary networks under shifted half-drop. For each image, count the fraction of its 16 masked views classified incorrectly or as the specified wrong digit. These rates are averaged within its true class and then equally across splits.

{table(["True digit", "ViT error %", "ViT confusion", "Conv error %", "Conv confusion"], erows)}

![Five-split mean row-normalized confusion matrices for shifted half-drop](confusion.png)

The [class table](neural_errors.csv) includes every class and severity. Estimates average the 16 views of each image before aggregating. Macro-F1 uses fractional confusion counts, with all ten classes weighted equally. The [summary](summary.csv) also records the pilot convention of averaging per-draw macro-F1. These nonlinear estimands can differ.

### Same area, different visible evidence

At 50% masking each pixel is hidden exactly eight times in either alignment. Every image therefore loses half its intensity on average. The mean absolute difference in the fraction of ink removed **within a paired draw** is {ink.loc[50, "mean_abs_gap_pp"]:.2f} pp at 50% and {ink.loc[25, "mean_abs_gap_pp"]:.2f} pp at 25%. Area matching does not equate the visible strokes or the location of wrapped edges.

![Paired errors and the percentage of ink hidden on the very same digit](examples.png)

For each direction of a classical disagreement on the aligned grid, the example is the first eligible split, test row and draw. For neural cases one model changes from correct to wrong when the mask shifts while the other stays correct. Both models must be correct on clean input and the hidden ink fraction must change. This selection illustrates possibilities. Frequency estimates use the whole sample. The [source IDs and zero-based draw numbers](examples.csv) reconstruct the examples. Inference used a zero fill, with brown used only to show hidden pixels."""


def _cost(t, manifest):
    data = t["costs"]
    base = data[
        (data.variant == "standard")
        & (data.budget == 410)
        & (
            (data.selection == "random")
            | ((data.passes == 0) & (data.selection == data.model.map(ACTIVE)))
        )
    ]
    lines = []
    for r in base.itertuples():
        p = int(r.passes)
        path = "—" if p else f"{r.median_path_s:.3f}"
        lines.append(
            [
                NAMES[r.model],
                CONDITIONS[r.selection],
                p or "—",
                r.device.upper(),
                f"{int(r.parameters):,}" if p else "—",
                f"{int(r.macs):,}" if p else "—",
                f"{r.median_fit_s:.4f}",
                path,
                f"{r.median_predict_us:.2f}",
                f"{r.peak_mib:.1f}" if pd.notna(r.peak_mib) else "—",
            ]
        )
    counts = manifest["counts"]
    hw = manifest["hardware"]
    return f"""## Compute and interpretation

{table(["Learner", "Pool", "Passes", "Device", "Params", "MACs", "Fit s", "Path s", "µs/view", "MiB"], lines)}

Median fit wall time per final model and median prediction time per view from a batch of clean and corrupted examples. For LR/RF the path column includes all fits and policy evaluation at the 41 budgets (initial fit plus 40 acquisition rounds), excluding test scoring. Neural network training excludes the prior cost of selecting its rows. MiB is the maximum allocated GPU memory during training across the indicated fits, excluding host memory and the CUDA allocator’s reserved cache. The network timer starts after CPU model construction and initial hashing. It includes device transfer, optimizer setup and all epochs. The classical fit timer excludes mask preparation. First-use library overhead and concurrent work affect timings.

One multiply–accumulate counts as one MAC. The estimate includes convolution, linear maps and both attention matrix products, and excludes nonlinearities, normalization and residual additions. The parameter counts include each shared tensor once. The two families are matched on trainable size, with different compute and feature grids. Classical costs are observed wall times. There is no claimed equivalence between tree operations and neural MACs. [All conditions and costs](costs.csv) include both supervised references.

The run used {hw.get("gpu", hw["cpu"])} for the network cells and CPU for classical fits. It completed {counts["classical_fits"]:,} classical fits and {counts["neural_fits"]} neural fits. The {counts["predictions"]:,} stored class predictions describe repeated views from {counts["scored_fits"]} scored fits. They are not independent data points.

## Limits

- The test partitions and pilot effects were known before the extension. The experiment is exploratory. The main splits reuse the same 13-writer source and have no writer-level separation. No family-specific hyperparameters were optimized. The separate UCI writer panel is an exploratory follow-up.
- Each of the five splits contains 450 test images, with 2,250 appearances in total. Splits reuse test and training examples. Standard deviations describe split variation. Neither masks nor overlapping splits are independent sampling units. No null-hypothesis test or population interval is claimed.
- The simulated start has privileged access to classes. Real annotation costs and noise are unknown. Fixed-width small models, a single training recipe, black occluders and a toroidal offset make conclusions specific to these interventions. The clean performance gap and the changed strokes offer alternative explanations for shifted accuracy.
- These images come from the scikit-learn copy of the UCI digit test subset. This study repartitions that subset. It does not evaluate the original UCI train/test protocol. The paper that motivated the intervention evaluated ImageNet. Its findings are not evidence about these Digits classifiers."""


def generate(base, out):
    manifest = read_json(base / "manifest.json")
    if manifest["mode"] != "full":
        raise ValueError("A smoke run is not a scientific result")
    verify(base)
    t, d, plots = tables(base)
    out.mkdir(parents=True, exist_ok=False)
    for name, data in t.items():
        data.to_csv(out / f"{name}.csv", index=False, lineterminator="\n", float_format="%.12g")
    write_json(out / "decision.json", d)
    make_figures(*plots, out)
    draw_examples(t["examples"], out)
    intro = """# When uncertainty sampling meets missing strokes

**Exploratory study on scikit-learn Digits** · 5 paired splits · 410-label endpoint · 16 masks per severity and alignment

The study asks two questions. How much does the apparent benefit of acquiring uncertain examples depend on visibility? Does a one-pixel shift in each axis affect a small patch transformer and a convolutional network differently? All numbers below come from the recorded predictions and learning trajectories.

[Architecture comparison](#primary-comparison) · [Active learning](#does-uncertainty-sampling-still-help-when-strokes-disappear) · [Learning curves](#clean-learning-curves) · [Errors](#which-digits-break) · [Costs and limits](#compute-and-interpretation)"""
    sections = [
        intro,
        _primary(t, d),
        _reversal(t),
        _alternatives(t),
        _learning(t),
        _neural_and_errors(t),
        _cost(t, manifest),
    ]
    (out / "REPORT.md").write_text("\n\n".join(sections) + "\n", encoding="utf8", newline="\n")
    write_json(out / "checksums.json", {p.name: sha256(p) for p in sorted(out.iterdir())})
    return d
