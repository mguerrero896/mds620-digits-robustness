"""Render the five-page portfolio brief from the recorded, verified study tables."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.image as image
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
W, H = 612, 792
INK, SLATE, BLUE, TEAL, RUST = "#112D43", "#40596B", "#06679B", "#00756C", "#A94112"
PALE, EDGE = "#F1F6F8", "#CDDAE0"


class Page:
    def __init__(self, pdf, n, section):
        self.pdf = pdf
        self.fig = Figure(figsize=(W / 72, H / 72), dpi=72)
        self.renderer = FigureCanvasAgg(self.fig).get_renderer()
        self.box(38, 30, 8, 8, TEAL)
        self.text(52, 29, "DIGITS    /    RESEARCH BRIEF", 8, TEAL, True)
        self.text(W - 38, 29, section.upper(), 8, SLATE, True, "right")
        self.line(51)
        self.line(750)
        self.text(38, 760, "MDS620  ·  DATA SCIENCE   /   COMPUTER VISION", 7.6, SLATE, True)
        self.text(W - 38, 759, f"{n}   /   5", 9, INK, True, "right")

    def box(self, x, y, w, h, color):
        self.fig.add_artist(
            Rectangle(
                (x / W, 1 - (y + h) / H),
                w / W,
                h / H,
                transform=self.fig.transFigure,
                facecolor=color,
                edgecolor="none",
                zorder=-1,
            )
        )

    def line(self, y):
        self.fig.add_artist(
            Line2D(
                [38 / W, 1 - 38 / W],
                [1 - y / H] * 2,
                transform=self.fig.transFigure,
                color=EDGE,
                lw=0.75,
            )
        )

    def text(self, x, y, value, size=10, color=INK, bold=False, align="left", link=None):
        t = self.fig.text(
            x / W,
            1 - y / H,
            value,
            ha=align,
            va="top",
            family="DejaVu Sans",
            fontsize=size,
            weight="bold" if bold else "normal",
            color=color,
            url=link,
        )
        rect = t.get_window_extent(self.renderer)
        if rect.x0 < 28 or rect.x1 > W - 28 or rect.y0 < 16:
            raise ValueError(f"Text outside page margins: {value}")
        return rect.width

    def paragraph(self, top, value, *, x=38, width=536, size=10, leading=14.2, color=SLATE):
        font = FontProperties(family="DejaVu Sans", size=size)
        line = ""
        for word in value.split():
            longer = (line + " " + word).strip()
            if self.renderer.get_text_width_height_descent(longer, font, False)[0] > width - 4:
                self.text(x, top, line, size, color)
                line = word
                top += leading
            else:
                line = longer
        self.text(x, top, line, size, color)
        return top + leading

    def chart(self, path, y, wide=536):
        img = image.imread(path)
        height = wide * img.shape[0] / img.shape[1]
        ax = self.fig.add_axes([(W - wide) / 2 / W, 1 - (y + height) / H, wide / W, height / H])
        ax.imshow(img, interpolation="none")
        ax.set_axis_off()
        return y + height

    def table(self, top, columns, rows, widths, *, height=24, size=9):
        if sum(widths) != 536:
            raise ValueError("Table must fill text width")
        for i, row in enumerate([columns, *rows]):
            y = top + i * height
            self.box(38, y, 536, height, INK if i == 0 else (PALE if i % 2 else "#FFFFFF"))
            x = 38
            for j, (value, w) in enumerate(zip(row, widths, strict=True)):
                anchor = x + 7 if j == 0 else x + w - 7
                width = self.text(
                    anchor,
                    y + (height - size) / 2 - 0.7,
                    str(value),
                    size,
                    "white" if i == 0 else INK,
                    i == 0 or j == 0,
                    "left" if j == 0 else "right",
                )
                if width > w - 8:
                    raise ValueError(f"Cell text too wide: {value}")
                x += w
        bottom = top + (1 + len(rows)) * height
        self.line(bottom)
        return bottom

    def finish(self):
        self.pdf.savefig(self.fig)
        self.fig.clear()


def _selection(pdf, report, exact):
    p = Page(pdf, 1, "Selection and occlusion")
    p.text(38, 72, "When active learning loses its edge", 24, INK, True)
    p.paragraph(
        115,
        "On clean digits, uncertainty sampling helped logistic regression (LR) and random forest (RF). Hiding half the image reversed both gains. The reversal survived averaging over all 12,870 aligned masks.",
        size=11,
        leading=15.5,
    )
    p.chart(report / "sensitivity.png", 180)
    p.text(38, 465, "What if we average over every possible mask?", 14, INK, True)
    p.paragraph(
        492,
        "The primary estimates use 16 views of each test image. An independent check enumerated all 12,870 ways to hide eight of sixteen tiles. Values below are active minus uniform accuracy in percentage points.",
    )
    a = pd.read_csv(report / "reversal_by_seed.csv").groupby("model").mean()
    e = exact[exact.scope == "mean"].set_index(["model", "view"])
    rows = []
    for m, name in (("lr", "LR · margin"), ("rf", "RF · entropy")):
        rows.append(
            [
                name,
                f"{a.loc[m, 'clean']:+.2f}",
                f"{a.loc[m, 'aligned50']:+.2f}",
                f"{e.loc[(m, 'aligned50'), 'delta_pp']:+.2f}",
                f"{e.loc[(m, 'shifted50'), 'delta_pp']:+.2f}",
            ]
        )
    p.table(
        545,
        ["Method", "Clean", "16 aligned", "All aligned", "All shifted"],
        rows,
        [142, 80, 105, 106, 103],
    )
    p.paragraph(
        642,
        "Every split had a negative aligned contrast at half-drop. This does not hold at every severity. With one quarter hidden on the shifted grid, random forest entropy sampling still beat random selection on average.",
    )
    p.paragraph(
        702,
        "Exploratory benchmark  ·  scikit-learn Digits  ·  1,797 grayscale images  ·  five overlapping splits",
        size=9,
        color=TEAL,
    )
    p.finish()


def _networks(pdf, report):
    p = Page(pdf, 2, "Architecture comparison")
    p.text(38, 72, "A one-pixel shift changes the ranking", 23, INK, True)
    p.paragraph(
        111,
        "Two networks trained from scratch on identical rows. Both used two passes, 120 epochs and 410 labels per split. Ten labels came from a class-informed start and 400 from uniform sampling.",
    )
    p.chart(report / "primary.png", 153)
    a = pd.read_csv(report / "primary.csv")
    d = json.loads((report / "decision.json").read_text())
    p.text(38, 417, "How the lead changes hands", 14, INK, True)
    p.paragraph(
        442,
        f"ViT led by {100 * (a.vit_aligned50 - a.convnext_aligned50).mean():.2f} points with aligned masks. ConvNeXt led by {d['convnext']['shifted_advantage_pp']:.2f} after shifting them. The difference between the models’ shift penalties was {d['delta_pp']:.2f} points (split SD {d['delta_sd_pp']:.2f}). A negative penalty means shifting helped.",
    )
    s = pd.read_csv(report / "summary.csv")
    f = s[
        (s.variant == "standard")
        & (s.selection == "random")
        & (s.budget == 410)
        & s.passes.isin([0, 2])
    ]
    rows = []
    for m, name in (
        ("vit", "ViT"),
        ("convnext", "ConvNeXt"),
        ("lr", "Logistic regression"),
        ("rf", "Random forest"),
    ):
        q = f[f.model == m].set_index("view")
        rows.append(
            [
                name,
                *[
                    f"{100 * q.loc[v, 'accuracy']:.2f}%"
                    for v in ("clean", "aligned50", "shifted50")
                ],
                f"{100 * q.loc['shifted50', 'retention']:.2f}%",
                f"{q.loc['shifted50', 'macro_f1']:.3f}",
            ]
        )
    p.table(
        506,
        ["Same random pool", "Clean", "Aligned", "Shifted", "Retained", "Shift F1"],
        rows,
        [147, 75, 76, 76, 87, 75],
        height=22.5,
    )
    p.paragraph(
        637,
        "ConvNeXt met the neural-only rule. It gained at least two shifted points, lost at most one clean point and won at least four splits. Both classical models surpassed its shifted accuracy. Retention is the mean within-split ratio to clean accuracy. F1 is macro-averaged.",
    )
    p.paragraph(
        706,
        "ViT  77,290 parameters  /  2.13M MACs       ·       ConvNeXt  78,586 parameters  /  3.75M MACs",
        size=9,
        color=TEAL,
    )
    p.finish()


def _interventions(pdf, report, cross):
    p = Page(pdf, 3, "Robustness checks")
    p.text(38, 72, "The training grid matters", 24, INK, True)
    p.paragraph(
        113,
        "The active pools contained fewer zeros and more eights than the uniform pools. Reweighting acquired classes left the aligned deficit in place. Changing LR scaling to x/16 also left the sign unchanged.",
    )
    p.chart(report / "diagnostics.png", 163)
    p.text(38, 445, "Move only the training mask", 14, INK, True)
    p.paragraph(
        470,
        "After seeing the first results, we tested the opposite augmentation grid. Each training image received one extra copy with 25% hidden. The table shows changes against clean-only training at 50% test occlusion. First letter = training grid. Second letter = test grid.",
    )
    rows = []
    for r in cross[cross.severity == 50].itertuples():
        label = {"lr_margin": "margin", "rf_entropy": "entropy", "random": "random"}[r.selection]
        rows.append(
            [
                r.model.upper() + " · " + label,
                *[f"{getattr(r, v + '_gain_pp'):+.2f}" for v in ("AA", "AS", "SA", "SS")],
                f"{r.same_grid_pp:+.2f}",
            ]
        )
    p.table(
        535,
        ["A aligned · S shifted", "AA", "AS", "SA", "SS", "Match gain"],
        rows,
        [148, 68, 68, 68, 68, 116],
        height=21,
    )
    p.paragraph(
        655,
        "The matching-grid advantage averages AA − SA and SS − AS. LR improved sharply when the grids matched. Its benefit disappeared on the other grid. Changing the grid also changes which strokes are hidden. This diagnostic cannot isolate a single mechanism.",
    )
    p.paragraph(
        714,
        "Post-hoc analysis  ·  20 additional fits  ·  same labels and separate training randomness",
        size=9,
        color=TEAL,
    )
    p.finish()


def _overview(report, panel):
    """Compare identical estimands across two panels and both mask grids."""
    main = pd.read_csv(report / "reversal_by_seed.csv").groupby("model").mean()
    views = ["clean", "aligned25", "shifted25", "aligned50", "shifted50"]
    labels = ["Clean", "25%\naligned", "25%\nshifted", "50%\naligned", "50%\nshifted"]
    fig = Figure(figsize=(12, 5.35), dpi=160)
    FigureCanvasAgg(fig)
    fig.text(
        0.035,
        0.91,
        "Does the active learning advantage survive occlusion?",
        size=19,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.035,
        0.848,
        "Active minus random accuracy in percentage points    /    410 labels    /    Mean of five paired fits",
        size=11.2,
        color=SLATE,
    )
    for j, (m, name) in enumerate(
        (("lr", "Logistic regression  ·  margin"), ("rf", "Random forest  ·  entropy"))
    ):
        ax = fig.add_axes([0.06 + 0.49 * j, 0.205, 0.425, 0.505])
        ax.text(0, 1.05, name, transform=ax.transAxes, size=13.5, weight="bold", color=INK)
        ax.set_ylim(-6.1, 4.05)
        ax.set_xlim(-0.52, 4.52)
        ax.set_yticks([-6, -4, -2, 0, 2, 4], ["−6", "−4", "−2", "0", "+2", "+4"])
        ax.tick_params(length=0, labelsize=10, colors=SLATE, pad=6)
        ax.set_xticks(range(5), labels)
        ax.grid(axis="y", color=EDGE, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.axhline(0, color=SLATE, linewidth=1.1)
        ax.spines[:].set_visible(False)
        series = [
            (BLUE, -0.19, [main.loc[m, v] for v in views]),
            (RUST, 0.19, [panel[f"{m}_{v}_gap_pp"] for v in views]),
        ]
        for color, dx, values in series:
            pos = [i + dx for i in range(len(views))]
            ax.bar(pos, values, width=0.325, color=color, zorder=3)
            for x, v in zip(pos, values, strict=True):
                ax.text(
                    x,
                    v + (0.16 if v >= 0 else -0.16),
                    f"{v:+.1f}".replace("-", "−"),
                    color=color,
                    weight="bold",
                    size=9,
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.20},
                )
    for x, c, label in [
        (0.062, BLUE, "Original splits · 450 test images per split"),
        (0.55, RUST, "Other writers · 3,823 shared test images"),
    ]:
        fig.add_artist(
            Rectangle(
                (x, 0.043), 0.016, 0.032, transform=fig.transFigure, facecolor=c, edgecolor="none"
            )
        )
        fig.text(x + 0.025, 0.045, label, size=11, weight="bold", color=INK)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white", metadata={"Software": "Digits study"})
    fig.clear()
    return buf.getvalue()


def _writers(pdf, results, chart):
    p = Page(pdf, 4, "New handwriting")
    p.text(38, 72, "The reversal carries over to other writers", 22, INK, True)
    p.paragraph(
        111,
        "The original benchmark reuses handwriting across splits. UCI attributes a separate set of 3,823 images to 30 other people. We used that training file only for evaluation. All 5,620 pixel arrays were distinct.",
    )
    p.chart(io.BytesIO(chart), 167)
    p.text(38, 433, "One shared evaluation panel", 14, INK, True)
    p.paragraph(
        459,
        "We reproduced all original predictions for the 30 classifiers before scoring new images. Each row below compares active with uniform selection at 50% occlusion. The last column gives equal weight to all ten digit classes on the aligned grid.",
    )
    panel = pd.read_csv(results / "writers/effects.csv", index_col="seed").loc["mean"]
    balanced = pd.read_csv(results / "writers/balanced_effects.csv", index_col="seed").loc["mean"]
    rows = []
    for family, label in (("lr", "LR · margin"), ("rf", "RF · entropy")):
        rows.append(
            [
                label,
                *[
                    f"{panel[f'{family}_{v}_gap_pp']:+.2f}"
                    for v in ("clean", "aligned50", "shifted50")
                ],
                f"{balanced[f'{family}_aligned50_gap_pp']:+.2f}",
            ]
        )
    p.table(
        519,
        ["New writers", "Clean", "Aligned", "Shifted", "Equal-class aligned"],
        rows,
        [135, 80, 82, 89, 150],
        height=22,
    )
    p.paragraph(
        606,
        f"Both aligned reversals held in all five pairs of fits. The networks also retained their ordering on shifted images. ConvNeXt led ViT by {panel['convnext_minus_vit_shifted50_pp']:.2f} points. The difference between their shift penalties was {panel['delta50_pp']:.2f} points.",
    )
    p.paragraph(
        667,
        "All five comparisons share the same panel. Writer separation relies on UCI documentation. These tables lack person identifiers, so they cannot measure variation between writers.",
        size=9.5,
        color=TEAL,
    )
    p.finish()


def _verify_inputs(results):
    for section in ("report", "exact", "crossover", "writers"):
        folder = results / section
        if section == "report":
            digests = json.loads((folder / "checksums.json").read_bytes())
        else:
            digests = json.loads((folder / "manifest.json").read_bytes())["files"]
        for name, expected in digests.items():
            if (
                Path(name).name != name
                or hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected
            ):
                raise ValueError(f"Changed results in {section}")


def _limits(pdf, report):
    p = Page(pdf, 5, "Design and limits")
    p.text(38, 72, "How to interpret the evidence", 23, INK, True)
    p.paragraph(
        113,
        "Each row summarizes five learning curves. Every budget uses a fresh fit. The normalized area divides trapezoidal accuracy by the 400-label span. Misses count splits that never reached 95%.",
    )
    learning = pd.read_csv(report / "learning.csv")
    rows = []
    for r in learning.itertuples():
        name = r.model.upper() + " · " + r.selection.split("_")[-1]
        rows.append(
            [
                name,
                f"{100 * r.accuracy:.2f}%",
                f"{r.macro_f1:.4f}",
                f"{r.aulc:.4f}",
                f"{r.conditional_mean_95:g}",
                int(r.missed_95),
            ]
        )
    p.table(
        158,
        ["Clean endpoint", "Accuracy", "Macro-F1", "Area", "Labels*", "Misses"],
        rows,
        [137, 89, 85, 82, 76, 67],
        height=21.5,
    )
    p.paragraph(
        323,
        "* Mean labels to the first 95% crossing among successful splits only.",
        size=9,
        color=TEAL,
    )
    p.text(38, 365, "What the controls establish", 14, INK, True)
    p.paragraph(
        392,
        "All methods saw the same test rows. Each classifier was refitted on its acquired labels. The network transfer arm used LR-margin indices without querying labels itself. Tied passes reuse the same objects, while also changing executed depth and cost.",
    )
    sensitivity = pd.read_csv(report / "image_sensitivity.csv").query("view=='D'").iloc[0]
    p.paragraph(
        456,
        f"Views were averaged within each image. The 2,250 test appearances cover {int(sensitivity.unique_images):,} distinct digits. Giving each original ID one vote yields a difference of {sensitivity.distinct_mean_pp:.2f} points between network penalties. These overlapping splits cannot support independent-sample significance claims.",
    )
    p.paragraph(
        520,
        "The original test set was familiar. Only one training seed was used per split. Both panels come from one source. Black occluders, circular shifts and 8 × 8 images define a narrow stress test. A new collection with realistic missing strokes could change the ranking.",
    )
    p.line(587)
    p.text(38, 604, "Reproduce from the repository root", 12, INK, True)
    p.text(38, 629, "uv run --frozen python -m digits reproduce --workers 4", 10, TEAL, True)
    p.paragraph(
        662,
        "Original clean study by Miguel Guerrero and Oscar Martinez. AI-assisted research extension. Data adapted from Alpaydin and Kaynak, UCI Optical Recognition of Handwritten Digits (1998), CC BY 4.0. The alignment test adapts Yang, Moon and Bhattad, Appendix D, to a different dataset and resolution.",
        size=8.9,
        leading=12.5,
    )
    p.text(
        38,
        717,
        "Dataset DOI 10.24432/C50P49",
        8.8,
        BLUE,
        True,
        link="https://doi.org/10.24432/C50P49",
    )
    p.text(
        253,
        717,
        "Paper arXiv:2612.37755v1",
        8.8,
        BLUE,
        True,
        link="https://arxiv.org/html/2612.37755v1#A4",
    )
    p.text(
        477, 717, "CC BY 4.0", 8.8, BLUE, True, link="https://creativecommons.org/licenses/by/4.0/"
    )
    p.finish()


def render(results, out, overview=None):
    _verify_inputs(results)
    report = results / "report"
    exact = pd.read_csv(results / "exact/contrasts.csv")
    cross = pd.read_csv(results / "crossover/aggregate.csv")
    panel = pd.read_csv(results / "writers/effects.csv", index_col="seed").loc["mean"]
    metadata = {
        "Title": "When active learning loses its edge",
        "CreationDate": None,
        "ModDate": None,
    }
    with (
        mpl.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}),
        PdfPages(out, metadata=metadata) as pdf,
    ):
        chart = _overview(report, panel)
        _selection(pdf, report, exact)
        _networks(pdf, report)
        _interventions(pdf, report, cross)
        _writers(pdf, results, chart)
        _limits(pdf, report)
    if overview is not None:
        overview.write_bytes(chart)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overview", type=Path, help="Also export the key comparison as PNG")
    args = parser.parse_args()
    if args.out.exists() or (
        args.overview and (args.overview.exists() or args.overview.resolve() == args.out.resolve())
    ):
        parser.error("Use a new output file")
    render(ROOT / "results", args.out, args.overview)
