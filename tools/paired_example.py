"""Build the README illustration from a recorded disagreement in each direction."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

from digits.masks import VIEW_SLICES, evaluation_masks

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/paired-example.svg"


def example():
    """Require the same clean digit, then check labels against the archived predictions."""
    raw = ROOT / "results/raw"
    with (ROOT / "results/report/examples.csv").open(encoding="utf8", newline="") as f:
        cases = {r["case"]: r for r in csv.DictReader(f)}
    rows = [cases[k] for k in ("lr_random_only", "lr_active_only")]
    identities = {
        tuple(int(r[k]) for k in ("seed", "image_id", "position", "digit")) for r in rows
    }
    if len(identities) != 1:
        raise ValueError("The two examples must show one image in one split")
    seed, image, position, digit = identities.pop()
    test = json.loads((raw / "splits.json").read_bytes())[str(seed)]["test"]
    x, y = load_digits(return_X_y=True)
    if test[position] != image or y[image] != digit:
        raise ValueError("Unexpected test image")
    draws = [int(r["draw"]) for r in rows]
    aligned, _ = evaluation_masks(seed, 8, len(test))
    masks = [np.zeros((8, 8), dtype=bool), *aligned[draws, position]]
    predictions = []
    indices = [0] + [VIEW_SLICES["aligned50"].start + d for d in draws]
    with np.load(raw / "predictions.npz", allow_pickle=False) as saved:
        for policy, side in (("lr_margin", "left"), ("random", "right")):
            key = f"s{seed}_lr_{policy}_p0_standard_410"
            pred = saved[key][indices, position].tolist()
            expected = [digit] + [int(r[f"{side}_aligned"]) for r in rows]
            if pred != expected:
                raise ValueError("Archived predictions and examples disagree")
            predictions.append(pred)
    return digit, x[image].reshape(8, 8), masks, predictions


def render():
    digit, pixels, masks, predictions = example()
    cols = (325, 517, 709)
    paper, muted = "#f5f9fb", "#b8cddd"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="832" height="326" '
        'viewBox="0 0 832 326" role="img" aria-labelledby="title">',
        f'<title id="title">Two different half-image masks change which model recognizes {digit}</title>',
        '<rect width="832" height="326" rx="12" fill="#102a40"/>',
        '<g font-family="DejaVu Sans, sans-serif" text-anchor="middle">',
    ]

    def text(x, y, value, size, color=paper, weight=600, align="middle"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{value}</text>'
        )

    text(121, 40, "True label", 19, muted)
    text(121, 158, digit, 105)
    for x, title, mask in zip(cols, ("Clean", "Mask A", "Mask B"), masks, strict=True):
        text(x, 40, title, 19, muted)
        for (i, j), intensity in np.ndenumerate(pixels):
            gray = round(255 * intensity / 16)
            fill = "#ab5b29" if mask[i, j] else "#" + f"{gray:02x}" * 3
            parts.append(
                f'<rect x="{x - 64 + 16 * j}" y="{61 + 16 * i}" width="16" height="16" fill="{fill}"/>'
            )
    parts.append('<path d="M32 211 H800" stroke="#486178"/>')
    for y, name, row in zip((251, 299), ("Margin", "Random"), predictions, strict=True):
        text(42, y, name, 22, align="start")
        for x, value in zip(cols, row, strict=True):
            hit = value == digit
            color = "#80ebca" if hit else "#ffb48c"
            text(x - 13, y, value, 26, color, 700)
            shape = "m-8 0 6 6 11 -13" if hit else "m-6 -6 12 12 m0 -12 -12 12"
            parts.append(
                f'<path d="M{x + 15} {y - 9} {shape}" stroke="{color}" fill="none" '
                'stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>'
            )
    return "\n".join(parts + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh", action="store_true", help="Regenerate the published illustration"
    )
    args = parser.parse_args()
    svg = render()
    if args.refresh:
        OUTPUT.write_text(svg, encoding="utf8", newline="\n")
    if OUTPUT.read_text(encoding="utf8") != svg:
        raise SystemExit("Paired example changed. Review the source rows.")
    print("README illustration agrees with the predictions and masks.")
