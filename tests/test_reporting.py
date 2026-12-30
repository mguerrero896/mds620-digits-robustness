import json

import numpy as np
import pandas as pd
import pytest

from digits.artifacts import sha256, write_json
from digits.diagnostics import _image_effects
from digits.metrics import evaluate
from digits.replication import check_report
from digits.report import generate
from digits.tables import _reversal_by_seed


def test_smoke_cannot_support_decision(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(dict(mode="smoke")))
    out = tmp_path / "report"
    with pytest.raises(ValueError, match="smoke"):
        generate(tmp_path, out)
    assert not out.exists()


def test_report_integrity_uses_actual_bytes(tmp_path):
    for name in ("REPORT.md", "decision.json"):
        (tmp_path / name).write_text("example")
    write_json(tmp_path / "checksums.json", {p.name: sha256(p) for p in tmp_path.iterdir()})
    assert check_report(tmp_path) == 2
    (tmp_path / "REPORT.md").write_text("changed")
    with pytest.raises(ValueError):
        check_report(tmp_path)


def test_reversal_is_stricter_than_negative_interaction():
    pairs = []
    for seed, clean in enumerate((1, -0.1, 0)):
        for view in ("clean", "aligned25", "shifted25", "aligned50", "shifted50"):
            pairs.append(
                dict(
                    seed=seed,
                    model="lr",
                    selection="lr_margin",
                    budget=410,
                    view=view,
                    variant="standard",
                    effect_pp=clean if view == "clean" else -1.0,
                )
            )
    observed = _reversal_by_seed(pd.DataFrame(pairs))
    assert observed.aligned50_reversal.tolist() == [True, False, False]
    np.testing.assert_allclose(observed.aligned50_interaction_pp, [-2, -0.9, -1])


def test_complete_within_image_contrast():
    from types import SimpleNamespace

    y = np.arange(10)
    data = SimpleNamespace(test=np.arange(10), y_test=y)
    left = np.tile(y, (65, 1))
    right = left.copy()
    left[49:, 0] = 3
    right[33:49, 1] = 4
    df = pd.concat(_image_effects(0, data, "neural", left, right))
    difference = df[df.view == "D"]
    assert difference.effect_pp.mean() == 20
    a = evaluate(y, left[49:])[0]["accuracy"]
    b = evaluate(y, right[33:49])[0]["accuracy"]
    assert 100 * ((1 - a) - (b - 1)) == pytest.approx(difference.effect_pp.mean())
