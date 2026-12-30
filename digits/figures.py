"""Publication figures from saved scores, with one vote per split."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

INK, MUTED, GRID = "#152e45", "#506274", "#dce5ed"
BLUE, ORANGE, TEAL = "#006fa6", "#b84c00", "#00756c"
SEEDS = range(5)
VIEWS = ["clean", "aligned25", "shifted25", "aligned50", "shifted50"]
HALF = ["clean", "aligned50", "shifted50"]
ACTIVE = {"lr": "lr_margin", "rf": "rf_entropy"}
NETWORKS = {"vit": ("ViT", BLUE, "o"), "convnext": ("ConvNeXt", ORANGE, "D")}
LEVEL = LinearSegmentedColormap.from_list("level", ["#f4f9fc", "#9ccfdf", "#005c89", "#102e49"])
GAP = LinearSegmentedColormap.from_list("gap", [ORANGE, "#f7f9fb", BLUE])


def _canvas(title, subtitle, height):
    fig = Figure(figsize=(12, height))
    FigureCanvasAgg(fig)
    fig.text(0.045, 1 - 0.38 / height, title, size=18, weight="bold")
    fig.text(0.045, 1 - 0.67 / height, subtitle, size=10.5, color=MUTED)
    return fig


def _grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if axis == "x":
        ax.axvline(0, color=MUTED, lw=1)
        ax.xaxis.set_major_locator(MaxNLocator(5))


def _panel(scores, model, selection, variant="standard", views=VIEWS):
    """Pivot before subtracting to retain the pairing of overlapping splits."""
    rows = scores[
        (scores.model == model)
        & (scores.selection == selection)
        & (scores.variant == variant)
        & (scores.passes == (2 if model in NETWORKS else 0))
        & (scores.budget == 410)
    ]
    table = rows.pivot(index="seed", columns="view", values="accuracy")
    panel = table.reindex(index=SEEDS, columns=views).to_numpy()
    if not np.all((panel >= 0) & (panel <= 1)):
        raise ValueError(f"Incomplete or invalid scores for {model}/{selection}/{variant}")
    return 100 * panel


def _effects(scores, model, variant="standard", views=VIEWS):
    active = _panel(scores, model, ACTIVE[model], variant, views)
    return active - _panel(scores, model, "random", variant, views)


def _curves(scores, curves):
    fig = _canvas(
        "Clean accuracy as labels accumulate",
        "Mean of five splits   •   Each point uses a fresh fit   •   Full supervision uses 1,347 labels",
        5.45,
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.77, bottom=0.23, wspace=0.13)
    for ax, model, name in zip(
        axes, ACTIVE, ["Logistic regression", "Random forest"], strict=True
    ):
        ax.set_title(name, loc="left")
        _grid(ax, "y")
        for policy, label, color, marker in [
            ("margin", "Margin", BLUE, "o"),
            ("entropy", "Entropy", ORANGE, "^"),
            ("random", "Uniform random", MUTED, "s"),
        ]:
            key = f"{model}_{policy}" if policy != "random" else policy
            path = curves[(curves.model == model) & (curves.selection == key)]
            line = path.pivot(index="budget", columns="seed", values="accuracy")
            line = line.reindex(index=range(10, 411, 10), columns=SEEDS)
            if line.isna().any().any():
                raise ValueError(f"Incomplete learning curve for {model}/{policy}")
            ax.plot(
                line.index,
                100 * line.mean(axis=1),
                label=label,
                color=color,
                lw=2,
                marker=marker,
                markevery=4,
                ms=4.8,
            )
        full = (
            scores[
                (scores.model == model)
                & (scores.selection == "full")
                & (scores.budget == 1347)
                & (scores.view == "clean")
                & (scores.variant == "standard")
                & (scores.passes == 0)
            ]
            .set_index("seed")
            .accuracy.reindex(SEEDS)
        )
        if full.isna().any():
            raise ValueError(f"Missing full-supervision score for {model}")
        ax.axhline(100 * full.mean(), label="Full supervision", color=TEAL, ls="--", lw=1.8)
        ax.set(xticks=[10, 110, 210, 310, 410], xlim=(5, 415), xlabel="Labels acquired")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(max(0, 10 * np.floor((100 * curves.accuracy.min() - 2) / 10)), 100)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=4)
    return fig


def _cells(ax, data, rows, cols, *, signed=False, small=False):
    limit = max(1, abs(data).max()) if signed else 100
    image = ax.imshow(
        data,
        vmin=-limit if signed else 0,
        vmax=limit,
        cmap=GAP if signed else LEVEL,
        aspect="equal" if small else "auto",
        interpolation="nearest",
    )
    ax.set_yticks(range(len(rows)), labels=rows)
    ax.set_xticks(range(len(cols)), labels=cols)
    ax.set_xticks(np.arange(len(cols) - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(len(rows) - 1) + 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=1 if small else 2)
    ax.tick_params(which="both", length=0)
    # Choose the higher-contrast foreground using linear-light sRGB luminance.
    rgb = image.to_rgba(data)[..., :3]
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ [0.2126, 0.7152, 0.0722]
    for (row, col), value in np.ndenumerate(data):
        label = f"{value:+z.2f}" if signed else f"{value:.1f}"
        if small and value < 0.1:
            label = "<0.1" if value > 0 else "0"
        ax.text(
            col,
            row,
            label,
            ha="center",
            va="center",
            size=8.5 if small else 11,
            color="white" if luminance[row, col] < 0.179 else "black",
            weight="bold" if small and row == col else "normal",
        )
    return image


def _sensitivity(scores):
    fig = _canvas(
        "Accuracy under paired occlusion",
        "410 labels   •   Mean across five splits   •   Both networks use two passes and uniform selection",
        6.0,
    )
    top, bottom = fig.subplots(2, 1, height_ratios=[3, 1])
    fig.subplots_adjust(left=0.20, right=0.96, top=0.75, bottom=0.07, hspace=0.45)
    cols = ["Clean", "25% aligned", "25% shifted", "50% aligned", "50% shifted"]
    rows = [
        ("lr", "lr_margin", "LR · margin"),
        ("lr", "random", "LR · random"),
        ("rf", "rf_entropy", "RF · entropy"),
        ("rf", "random", "RF · random"),
        ("vit", "random", "ViT · random"),
        ("convnext", "random", "ConvNeXt · random"),
    ]
    data = np.stack([_panel(scores, m, s).mean(0) for m, s, _ in rows])
    _cells(top, data, [r[2] for r in rows], cols)
    top.xaxis.tick_top()
    top.set_title("Accuracy (%)", loc="left", pad=11)
    effects = np.stack([_effects(scores, m).mean(0) for m in ACTIVE])
    _cells(bottom, effects, ["LR · margin", "RF · entropy"], cols, signed=True)
    bottom.set_title("Active − random (percentage points)", loc="left")
    bottom.tick_params(labelbottom=False)
    return fig


def _primary(scores):
    fig = _canvas(
        "Sensitivity to shifting the mask one pixel per axis",
        "410 labels   •   Uniform selection   •   Two passes   •   50% occlusion   •   D = aligned − shifted accuracy",
        5.5,
    )
    pair, gap, level = fig.subplots(1, 3, width_ratios=[1.1, 0.92, 1.05])
    fig.subplots_adjust(left=0.10, right=0.965, top=0.765, bottom=0.21, wspace=0.39)
    pair.set_title("Shift penalty D", loc="left")
    gap.set_title("Δ = D(ViT) − D(ConvNeXt)", loc="left")
    level.set_title("Mean accuracy", loc="left")
    rows = np.r_[list(SEEDS), 5.5]
    for ax in [pair, gap]:
        _grid(ax)
        ax.axhspan(5, 6, color="#edf3f8", zorder=-1)
        ax.set(ylim=(6, -0.5), xlabel="Percentage points")
    pair.set_yticks(rows, labels=[f"Split {s}" for s in SEEDS] + ["Mean"])
    gap.set_yticks([])
    panels = [_panel(scores, model, "random", views=HALF) for model in NETWORKS]
    d = np.stack([p[:, 1] - p[:, 2] for p in panels])
    d = np.column_stack([d, d.mean(axis=1)])
    pair.hlines(rows, *d, color="#9baebd", lw=2.2)
    pair.set_xlim(min(0, d.min()) - 1.8, max(0, d.max()) + 1.8)
    for i, (name, color, marker) in enumerate(NETWORKS.values()):
        pair.scatter(
            d[i], rows, s=56, color=color, marker=marker, label=name, ec="white", zorder=3
        )
        y = np.arange(3) + (i - 0.5) * 0.33
        bars = level.barh(y, panels[i].mean(0), height=0.29, color=color)
        for bar in bars:
            value = bar.get_width()
            inside = value >= 25
            level.text(
                value - 2 if inside else value + 2,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}",
                color="white" if inside else INK,
                weight="bold",
                va="center",
                ha="right" if inside else "left",
                size=9.5,
            )
    level.set(
        yticks=range(3),
        yticklabels=["Clean", "Aligned", "Shifted"],
        ylim=(2.55, -0.55),
        xlim=(0, 100),
        xticks=[0, 25, 50, 75, 100],
        xlabel="Accuracy (%)",
    )
    delta = d[0] - d[1]
    limit = max(1, abs(delta).max()) * 1.55
    gap.set_xlim(-limit, limit)
    gap.hlines(rows, 0, delta, lw=2, color=TEAL)
    gap.scatter(delta, rows, s=35, color=TEAL, zorder=3)
    for y, x in zip(rows, delta, strict=True):
        gap.annotate(
            f"{x:+z.2f}",
            (x, y),
            xytext=(7 if x >= 0 else -7, 0),
            textcoords="offset points",
            va="center",
            ha="left" if x >= 0 else "right",
            size=9.5,
            weight="bold" if y == rows[-1] else "normal",
        )
    fig.legend(
        *pair.get_legend_handles_labels(), loc="lower left", ncols=2, bbox_to_anchor=(0.035, 0.005)
    )
    fig.text(
        0.955, 0.045, "Positive Δ means a larger shift penalty for ViT.", ha="right", color=MUTED
    )
    return fig


def _confusion(scores, class_errors):
    fig = _canvas(
        "Predictions under shifted 50% occlusion",
        "410 labels   •   Uniform selection   •   Two passes   •   Mean of five row-normalized matrices (%)",
        6.45,
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.07, right=0.91, bottom=0.11, top=0.79, wspace=0.12)
    selected = scores[
        (scores.variant == "standard")
        & (scores.selection == "random")
        & (scores.passes == 2)
        & (scores.budget == 410)
        & (scores.view == "shifted50")
    ]
    errors = class_errors[class_errors.view == "shifted50"].merge(
        selected[["fit_id", "model", "seed"]], on="fit_id", validate="many_to_one"
    )
    cols = [f"p{d}" for d in range(10)]
    for ax, (model, (name, _, _)) in zip(axes, NETWORKS.items(), strict=True):
        rows = errors[errors.model == model].sort_values(["seed", "digit"])
        keys = rows[["seed", "digit"]].to_numpy()
        expected = [(s, d) for s in SEEDS for d in range(10)]
        probs = rows[cols].to_numpy()
        if (
            not np.array_equal(keys, expected)
            or (probs < 0).any()
            or not np.allclose(probs.sum(1), 1, atol=1e-6)
        ):
            raise ValueError(f"Missing or invalid confusion rows for {model}")
        matrix = 100 * probs.reshape(5, 10, 10).mean(0)
        image = _cells(ax, matrix, range(10), range(10), small=True)
        ax.set_title(name, loc="left")
        ax.set_xlabel("Predicted digit")
    axes[0].set_ylabel("True digit")
    fig.colorbar(image, cax=fig.add_axes((0.932, 0.11, 0.012, 0.68)), ticks=[0, 25, 50, 75, 100])
    return fig


def _diagnostics(scores):
    fig = _canvas(
        "Active vs. random selection across training variants",
        "410 labels   •   LR uses margin and RF uses entropy   •   Positive values favor active selection",
        6.05,
    )
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=0.205, right=0.96, top=0.79, bottom=0.22, wspace=0.12)
    variants = {
        "standard": "Standard",
        "fixed": "Fixed scale",
        "balanced": "Class weights",
        "duplicate": "Duplicate",
        "masked_copy": "Masked copy",
    }
    labels, panels = [], []
    for model in ACTIVE:
        for variant, name in variants.items():
            if model == "rf" and variant == "fixed":
                continue
            labels.append(f"{model.upper()} · {name}")
            panels.append(_effects(scores, model, variant, HALF))
    effects = np.stack(panels)
    limit = max(1, abs(effects).max()) * 1.1
    rows = np.r_[np.arange(5), 5.5 + np.arange(4)]
    for ax, title, data in zip(
        axes, ["Clean", "50% aligned", "50% shifted"], effects.transpose(2, 0, 1), strict=True
    ):
        _grid(ax)
        ax.set_title(title)
        ax.axhline(4.75, color=GRID)
        ax.set(xlim=(-limit, limit), ylim=(9.1, -0.6))
        ax.scatter(
            data,
            rows[:, None] + np.linspace(-0.15, 0.15, 5),
            s=23,
            facecolors="white",
            edgecolors=MUTED,
            lw=1,
        )
        ax.scatter(data.mean(axis=1), rows, marker="D", color=BLUE, ec="white", s=62, zorder=3)
    axes[0].set_yticks(rows, labels=labels)
    axes[1].set_xlabel("Active − random (percentage points)")
    fig.legend(
        handles=[
            Line2D([], [], label="Individual split", ls="", marker="o", mfc="white", mec=MUTED),
            Line2D([], [], label="Mean across five splits", ls="", marker="D", color=BLUE),
        ],
        loc="lower center",
        ncols=2,
    )
    return fig


def make_figures(scores, curves, class_errors, out: Path):
    """Write five fixed-size PNGs without changing the caller's plotting defaults."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.labelpad": 8,
        "axes.titlepad": 9,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "legend.frameon": False,
        **{f"axes.spines.{side}": False for side in ("left", "right", "top", "bottom")},
        **{f"{axis}tick.color": MUTED for axis in "xy"},
        **{f"{axis}tick.major.size": 0 for axis in "xy"},
    }
    with mpl.rc_context(style):
        for name, draw, args in [
            ("curves", _curves, (curves,)),
            ("sensitivity", _sensitivity, ()),
            ("primary", _primary, ()),
            ("confusion", _confusion, (class_errors,)),
            ("diagnostics", _diagnostics, ()),
        ]:
            fig = draw(scores, *args)
            fig.canvas.print_figure(out / f"{name}.png", dpi=150, facecolor="white")
            fig.clear()


def draw_examples(examples, out):
    """First eligible matched failures in each direction, with the hidden pixels tinted."""
    from .cohort import cohort
    from .masks import evaluation_masks

    names = {
        "lr": ("LR · margin", "LR · random"),
        "rf": ("RF · entropy", "RF · random"),
        "neural": ("ViT", "ConvNeXt"),
    }
    n = len(examples)
    if not n:
        raise ValueError("No examples available")
    height = 2.08 + 1.43 * n
    fig = Figure(figsize=(12, height), facecolor="white")
    FigureCanvasAgg(fig)
    navy = "#162f48"
    tint = mpl.colors.to_rgb("#965526")

    def text(x, top, label, *, size=10, weight="normal", color=navy, align="left"):
        fig.text(
            x,
            1 - top / height,
            label,
            ha=align,
            va="center",
            color=color,
            fontsize=size,
            weight=weight,
            family="DejaVu Sans",
        )

    text(0.035, 0.27, "What a one-pixel shift hides", size=19, weight="bold")
    text(
        0.035,
        0.62,
        "Brown marks hidden pixels. The number below each mask is the percentage of ink removed.",
        size=11,
        color=MUTED,
    )
    for x, title in zip(
        [0.235, 0.355, 0.475, 0.757, 0.842, 0.927],
        ["Clean", "Aligned", "Shifted"] * 2,
        strict=True,
    ):
        text(x, 1.06, title, weight="bold", align="center")
    text(0.035, 1.06, "Image", weight="bold")
    text(0.565, 1.06, "Predictions", weight="bold")
    cache = {}
    for r, row in enumerate(examples.itertuples()):
        if row.seed not in cache:
            data = cohort(row.seed)
            cache[row.seed] = (data, evaluation_masks(row.seed, 8, len(data.test)))
        data, masks = cache[row.seed]
        pos = row.position
        if data.test[pos] != row.image_id or data.y_test[pos] != row.digit:
            raise ValueError("Incorrect image source")
        top = 1.24 + 1.43 * r
        y = 1 - top / height
        fig.add_artist(
            Line2D([0.035, 0.97], [y, y], transform=fig.transFigure, color="#DCE6ED", lw=1)
        )
        text(0.035, top + 0.36, f"Digit {row.digit}", size=13, weight="bold")
        text(0.035, top + 0.68, f"ID {row.image_id} · split {row.seed}", size=9, color=MUTED)
        text(0.035, top + 0.93, f"Draw {row.draw + 1} of 16", size=9, color=MUTED)
        image = data.x_test[pos].reshape(8, 8)
        for i, x in enumerate([0.235, 0.355, 0.475]):
            rgb = np.repeat((image / 16)[:, :, None], 3, axis=2)
            if i:
                mask = masks[i - 1][row.draw, pos]
                rgb[mask] = tint
                lost = 100 * image[mask].sum() / image.sum()
                text(x, top + 1.25, f"{lost:.1f}%", align="center", color=MUTED, size=9)
            ax = fig.add_axes([x - 0.040, 1 - (top + 1.09) / height, 0.08, 0.96 / height])
            ax.imshow(rgb, interpolation="nearest")
            ax.set_axis_off()
        for i, (side, title) in enumerate(
            zip(("left", "right"), names[row.comparison], strict=True)
        ):
            center = top + 0.44 + i * 0.42
            text(0.565, center, title, weight="bold")
            for x, k in zip([0.757, 0.842, 0.927], ["clean", "aligned", "shifted"], strict=True):
                pred = getattr(row, f"{side}_{k}")
                text(
                    x,
                    center,
                    str(pred),
                    color="#006F63" if pred == row.digit else "#B14216",
                    weight="bold",
                    align="center",
                    size=12,
                )
    text(
        0.035,
        height - 0.33,
        "Both models were correct on the clean image. The six selected examples illustrate failures, not their frequency.",
        size=10,
        color=MUTED,
    )
    fig.canvas.print_figure(out / "examples.png", dpi=150, facecolor="white")
    fig.clear()
