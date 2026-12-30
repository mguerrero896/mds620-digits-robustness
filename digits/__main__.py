"""Command line entry point. Thread and CUDA settings are local to this process."""

import argparse
import os
from datetime import UTC, datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="python -m digits")
    parser.add_argument("action", choices=["run", "smoke"])
    parser.add_argument("--out", type=Path, help="New output directory")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["MPLBACKEND"] = "Agg"

    from .experiment import run

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    dest = args.out or Path("runs") / f"{args.action}-{stamp}"
    print(f"Writing {dest}", flush=True)
    print(run(dest, smoke=args.action == "smoke", device=args.device))


if __name__ == "__main__":
    main()
