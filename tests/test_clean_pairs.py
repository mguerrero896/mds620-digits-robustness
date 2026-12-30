"""Keep unconditional contributions separate from conditional accuracy differences."""

import numpy as np
import pytest

from tools.clean_pairs import partition


def test_clean_group_membership_and_common_denominator():
    a = np.zeros((17, 4), dtype=bool)
    b = np.zeros_like(a)
    a[0] = [1, 1, 0, 0]
    b[0] = [1, 0, 1, 0]
    a[1:, 1] = True
    b[1:, 0] = True
    b[1:9, 2] = True
    a[1:5, 3] = True
    r = partition(a, b)
    assert r == {
        "clean": 0,
        "masked": -6.25,
        "excess_losses": 12.5,
        "extra_recoveries": 6.25,
        "both": -25,
        "active_only": 25,
        "random_only": -12.5,
        "neither": 6.25,
        "share_both": 25,
    }


@pytest.mark.parametrize("same", [True, False])
def test_empty_strata_do_not_require_imputing_accuracy(same):
    a = np.zeros((17, 4), dtype=bool)
    b = a if same else ~a
    r = partition(a, b)
    assert r["share_both"] == 0 and r["both"] == 0
    assert r["masked"] == (0 if same else -100)


@pytest.mark.parametrize("bad", [np.ones((17, 2)), np.ones((16, 2), bool), np.ones((17, 0), bool)])
def test_partition_requires_frame_shape_and_boolean_correctness(bad):
    with pytest.raises(ValueError, match="correctness"):
        partition(bad, bad)
