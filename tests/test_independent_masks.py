"""Differential tests for the optional stock-estimator enumeration."""

import numpy as np
import pytest

from digits.masks import make_views
from tools.check_exact import every_mask, sample_views, tile_ids


@pytest.mark.parametrize("seed", range(5))
def test_inverse_mapping_agrees_with_paired_views(seed):
    unique_pixels = np.arange(1, 65, dtype=float)
    x = unique_pixels[None] + np.arange(37)[:, None]
    np.testing.assert_array_equal(sample_views(x, seed), make_views(x, seed).pixels)


def test_all_masks_represent_the_expected_subsets_and_offsets():
    masks = every_mask()
    for s, n in [(25, 1820), (50, 12870)]:
        a = masks[f"aligned{s}"]
        b = masks[f"shifted{s}"]
        assert np.unique(a, axis=0).shape == (n, 64)
        expected = np.roll(a.reshape(n, 8, 8), (1, 1), axis=(1, 2))
        np.testing.assert_array_equal(b, expected.reshape(n, 64))
        if s == 50:
            np.testing.assert_array_equal(a, ~a[::-1])
    # The shifted lower-right tile wraps into all four corners.
    assert np.flatnonzero(tile_ids(1) == 15).tolist() == [0, 7, 56, 63]
