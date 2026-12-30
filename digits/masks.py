"""Mask generation has no dependency on labels, learners or predictions."""

from dataclasses import dataclass

import numpy as np

VIEW_SLICES = {
    "clean": slice(0, 1),
    "aligned25": slice(1, 17),
    "shifted25": slice(17, 33),
    "aligned50": slice(33, 49),
    "shifted50": slice(49, 65),
}


def _expand(tiles):
    grid = tiles.reshape(*tiles.shape[:-1], 4, 4)
    return grid.repeat(2, axis=-2).repeat(2, axis=-1)


def evaluation_masks(seed, blocks, n_images, *, mask_seed=20261230):
    if blocks not in (4, 8) or n_images < 1:
        raise ValueError("Requires nonempty images and 4 or 8 hidden tiles")
    rng = np.random.default_rng([mask_seed, seed, blocks])
    keys = rng.random((8 if blocks == 8 else 16, n_images, 16))
    tiles = keys.argsort(axis=-1).argsort(axis=-1) < blocks
    if blocks == 8:
        tiles = np.concatenate((tiles, ~tiles), axis=0)
    aligned = _expand(tiles)
    return aligned, np.roll(aligned, (1, 1), axis=(-2, -1))


def training_masks(seed, n_images, *, training_seed=810621):
    """One independent mask per training position, consistent across selected pools."""
    keys = np.random.default_rng([training_seed, seed]).random((n_images, 16))
    return _expand(keys.argsort(axis=-1).argsort(axis=-1) < 4)


@dataclass(frozen=True)
class Views:
    pixels: np.ndarray
    ink: np.ndarray


def make_views(x, seed, *, mask_seed=20261230):
    x = np.asarray(x).reshape(-1, 64)
    mass = x.sum(axis=1)
    if np.any(mass <= 0):
        raise ValueError("Undefined fraction of ink for a blank image")
    blocks = [x[None, :, :]]
    for count in (4, 8):
        for mask in evaluation_masks(seed, count, len(x), mask_seed=mask_seed):
            if not np.all(mask.sum(axis=(-2, -1)) == 4 * count):
                raise RuntimeError("Mask violates area constraint")
            blocks.append(np.where(mask.reshape(16, len(x), 64), 0, x[None, :, :]))
    pixels = np.concatenate(blocks)
    ink = 1 - pixels.sum(axis=-1) / mass
    if not all(
        np.allclose(ink[VIEW_SLICES[name]].mean(axis=0), 0.5)
        for name in ("aligned50", "shifted50")
    ):
        raise RuntimeError("Complement pairing failed")
    return Views(pixels, ink)
