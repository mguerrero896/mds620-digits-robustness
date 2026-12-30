"""Immutable run directories with explicit data, environment and source provenance."""

import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits

ROOT = Path(__file__).resolve().parents[1]
PLAN_SHA256 = "c1a0c2cfe4fa547b6ce9ac60a85fa88ec7d46a57c8359ec65028f409c67a112e"
TRAINING_SOURCES = (
    "artifacts",
    "classical",
    "cohort",
    "experiment",
    "masks",
    "metrics",
    "networks",
    "policies",
    "training",
)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest_ids(row_ids):
    return hashlib.sha256(np.asarray(row_ids, dtype="<i8").tobytes()).hexdigest()


def dataset_digest():
    x, y = load_digits(return_X_y=True)
    return hashlib.sha256(x.astype("<f8").tobytes() + y.astype("<i8").tobytes()).hexdigest()


def write_json(path, values):
    path.write_text(
        json.dumps(values, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def _query(*args):
    try:
        return subprocess.check_output(
            args, cwd=ROOT, stderr=subprocess.DEVNULL, text=True, timeout=10
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return None


def _git():
    root = _query("git", "rev-parse", "--show-toplevel")
    if not root or Path(root).resolve() != ROOT:
        return {"commit": None, "tracked_changes": None}
    return {
        "commit": _query("git", "rev-parse", "HEAD"),
        "tracked_changes": bool(_query("git", "status", "--porcelain", "--untracked-files=no")),
    }


def plan_for(smoke=False):
    source = ROOT / "protocol.json"
    if sha256(source) != PLAN_SHA256:
        raise ValueError("Protocol changed. Version a new design and digest before running.")
    plan = json.loads(source.read_text(encoding="utf8"))
    if smoke:
        plan.update(
            seeds=[0],
            n_iterations=2,
            rf_trees=5,
            primary=None,
            smoke_scope={"endpoint": 30, "curve_images": 450, "evaluation_images": 64},
        )
        plan["neural"].update(epochs=2, warmup_epochs=1)
        plan["diagnostics"].update(intermediate=[], random_controls=1)
    return plan


def begin(out, plan, device, smoke):
    """Exclusively claim a new folder. A failed or changed run can never be resumed by accident."""
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", plan)
    cuda = device == "cuda"
    hardware = {
        "device": device,
        "platform": platform.system(),
        "machine": platform.machine(),
        "cpu": platform.processor(),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
    }
    if cuda:
        hardware.update(
            gpu=torch.cuda.get_device_name(),
            compute_capability=list(torch.cuda.get_device_capability()),
            gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
            driver=_query("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
        )
    packages = (
        "torch",
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "joblib",
        "threadpoolctl",
        "matplotlib",
    )
    manifest = dict(
        mode="smoke" if smoke else "full",
        started_utc=datetime.now(UTC).isoformat(),
        protocol_sha256=PLAN_SHA256,
        config_sha256=sha256(out / "config.json"),
        dataset={
            "name": plan["dataset"],
            "rows": 1797,
            "classes": 10,
            "shape": [8, 8],
            "sha256": dataset_digest(),
            "encoding": "C-order little-endian float64 X, int64 y",
        },
        source=_git(),
        source_files={
            f"digits/{k}.py": sha256(ROOT / "digits" / f"{k}.py") for k in TRAINING_SOURCES
        },
        lock_sha256=sha256(ROOT / "uv.lock"),
        hardware=hardware,
        python=sys.version.split()[0],
        versions={name: version(name) for name in packages},
        seeds=plan["seeds"],
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        threads=1,
    )
    return manifest


def seal(out, manifest, counts, seconds):
    manifest.update(
        counts=counts,
        elapsed_seconds=seconds,
        completed_utc=datetime.now(UTC).isoformat(),
        files={p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
    )
    # A missing manifest always means an incomplete run.
    write_json(out / "manifest.json", manifest)
