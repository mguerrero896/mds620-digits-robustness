import json
from pathlib import Path

import numpy as np
import pytest
import torch

from digits.training import configure, learning_rate, predict_network, train_network

PLAN = json.loads((Path(__file__).parents[1] / "protocol.json").read_text())["neural"]


def test_lr_boundaries():
    assert learning_rate(1, PLAN) == pytest.approx(0.00015)
    assert learning_rate(10, PLAN) == pytest.approx(0.0015)
    assert learning_rate(120, PLAN) == pytest.approx(0.000015)


@pytest.mark.parametrize("family", ["vit", "convnext"])
def test_pairing_and_repeatability(family):
    configure("cpu")
    x = np.random.default_rng(11).integers(0, 17, (21, 64))
    y = np.arange(21) % 10
    args = dict(
        family=family,
        seed=2,
        plan=PLAN | dict(epochs=2, warmup_epochs=1, batch_size=8),
        device="cpu",
    )
    model, a, ta = train_network(x, y, passes=2, **args)
    predictions = predict_network(model, x, "cpu")
    torch.manual_seed(169)
    torch.randn(3)
    model2, b, tb = train_network(x, y, passes=2, **args)
    assert a["state_sha256"] == b["state_sha256"] and ta == tb and a["steps"] == 6
    assert np.array_equal(predictions, predict_network(model2, x, "cpu"))
    _, c, _ = train_network(x, y, passes=1, **args)
    assert a["init_sha256"] == c["init_sha256"]
    assert a["order_sha256"] == c["order_sha256"]
    assert a["state_sha256"] != c["state_sha256"]
