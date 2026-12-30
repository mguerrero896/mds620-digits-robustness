"""Check UCI files and reconstruct a read-only panel with a disjoint pixel vocabulary."""

import gzip
import hashlib
import io

import numpy as np
from sklearn.datasets import load_digits

from .artifacts import ROOT
from .verify import require

ORIGINALS = {
    "tes": (1797, "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"),
    "tra": (3823, "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd"),
}


def _read(folder, ext):
    length, expected = ORIGINALS[ext]
    with gzip.open(folder / f"optdigits.{ext}.gz", "rb") as f:
        raw = f.read(1_000_000)
    require(hashlib.sha256(raw).hexdigest() == expected, f"UCI {ext} bytes changed")
    data = np.loadtxt(io.BytesIO(raw), delimiter=",", dtype=np.int64)
    require(data.shape == (length, 65), f"Unexpected UCI {ext} shape")
    return data[:, :64], data[:, 64]


def panel(folder=ROOT / "data"):
    ref, target = _read(folder, "tes")
    x, y = load_digits(return_X_y=True)
    require(np.array_equal(ref, x) and np.array_equal(target, y), "Different Digits row order")
    pixels, digits = _read(folder, "tra")
    combined = np.vstack([ref, pixels])
    # With the two pinned files every row is distinct, including across partitions.
    # This also rules out identical pixels paired with conflicting labels.
    require(len(np.unique(combined, axis=0)) == len(combined), "Repeated UCI image")
    x = pixels.astype(np.float64)
    x.flags.writeable = False
    digits.flags.writeable = False
    return x, digits
