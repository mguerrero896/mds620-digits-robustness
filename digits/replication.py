"""Compare evidence, excluding clocks, memory utilization and machine metadata."""

from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import ROOT, sha256
from .verify import read_json, require, verify


def check_sources(base):
    recorded = read_json(base / "manifest.json")["source_files"]
    from .artifacts import TRAINING_SOURCES

    expected = {f"digits/{name}.py" for name in TRAINING_SOURCES}
    require(set(recorded) == expected, "Incomplete training source record")
    for name, h in recorded.items():
        require(sha256(ROOT / name) == h, f"Training source has changed since fitting: {name}")


def compare_runs(left, right):
    a = verify(left)
    b = verify(right)
    require(a == b, "Different experimental grids")
    for name in ("config", "splits", "acquisitions", "pools"):
        require(
            read_json(left / f"{name}.json") == read_json(right / f"{name}.json"),
            f"Mismatch in {name}",
        )
    for name in ("predictions", "removed_ink"):
        with (
            np.load(left / f"{name}.npz", allow_pickle=False) as x,
            np.load(right / f"{name}.npz", allow_pickle=False) as y,
        ):
            require(sorted(x.files) == sorted(y.files), f"Different keys in {name}")
            for key in x.files:
                np.testing.assert_array_equal(x[key], y[key])
    for name in ("scores", "class_errors", "curves", "costs", "epochs"):

        def load(base, table=name):
            data = pd.read_csv(base / f"{table}.csv", float_precision="round_trip")
            return data[[k for k in data if not k.endswith("_seconds") and k != "peak_cuda_bytes"]]

        pd.testing.assert_frame_equal(load(left), load(right), check_exact=True)
    return a


def check_report(report, rebuilt=None):
    registry = read_json(report / "checksums.json")
    files = {
        p.name: sha256(p) for p in report.iterdir() if p.is_file() and p.name != "checksums.json"
    }
    require(
        "REPORT.md" in files and "decision.json" in files and registry == files,
        "Incomplete or changed report",
    )
    if rebuilt is not None:
        require(
            sha256(report / "checksums.json") == sha256(Path(rebuilt) / "checksums.json"),
            "Report regeneration changed one or more bytes",
        )
    return len(files)
