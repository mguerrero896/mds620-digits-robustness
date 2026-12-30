import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from digits.contrasts import VIEWS, decision, describe_effects, neural_contrasts

PLAN = json.loads((Path(__file__).parents[1] / "protocol.json").read_text())


def frame(wins, clean_loss=22):
    return pd.DataFrame(
        dict(
            seed=range(5),
            vit_shifted50=0.5 + np.array(wins) / 7200,
            convnext_shifted50=0.5,
            vit_clean=(405 - np.array([clean_loss, 0, 0, 0, 0])) / 450,
            convnext_clean=0.9,
        )
    )


@pytest.mark.parametrize(
    ("gains", "loss", "expected"),
    [
        ([180] * 4 + [0], 22, "vit"),
        ([180] * 4 + [0], 23, None),
        ([180] * 3 + [179, 0], 22, None),
        ([240] * 3 + [0, 0], 22, None),
        ([-180] * 4 + [0], 0, "convnext"),
        ([0] * 5, 0, None),
    ],
)
def test_decision_respects_all_gates_and_ties(gains, loss, expected):
    assert decision(frame(gains, loss), PLAN)["winner"] == expected


def test_no_inference_from_missing_duplicate_or_off_grid_data():
    valid = frame([180] * 4 + [0])
    for broken in (valid.iloc[:4], valid.assign(seed=0), valid.assign(vit_clean=0.5123456)):
        with pytest.raises(ValueError):
            decision(broken, PLAN)
    with pytest.raises(ValueError):
        describe_effects(
            pd.DataFrame(dict(seed=[1, 2], effect_pp=[10, 20], model="x", selection="y")),
            ["model", "selection"],
        )


def test_signed_d_is_distinct_from_absolute_shifted_winner():
    rows = []
    for seed in range(5):
        for model in ("vit", "convnext"):
            for passes in (1, 2):
                for policy in ("lr_margin", "random"):
                    for view, value in zip(
                        VIEWS,
                        [
                            0.9,
                            0.7,
                            0.6,
                            0.6 if model == "vit" else 0.4,
                            0.5 if model == "vit" else 0.55,
                        ],
                        strict=True,
                    ):
                        rows.append(
                            dict(
                                model=model,
                                seed=seed,
                                passes=passes,
                                selection=policy,
                                variant="standard",
                                budget=410,
                                view=view,
                                accuracy=value,
                            )
                        )
    scores = pd.DataFrame(rows).sample(frac=1, random_state=7)
    main, other, verdict = neural_contrasts(scores, PLAN)
    np.testing.assert_allclose(main.delta_pp, 25)
    np.testing.assert_allclose(other.effect_pp, 0)
    assert verdict["winner"] == "convnext"
    with pytest.raises(ValueError):
        neural_contrasts(scores.iloc[1:], PLAN)
