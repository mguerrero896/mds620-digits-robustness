"""One entry point for a clean run, partial rerenders and evidence checks."""

import argparse
import os
from datetime import UTC, datetime
from pathlib import Path


def arguments():
    parser = argparse.ArgumentParser(prog="python -m digits")
    commands = parser.add_subparsers(dest="action", required=True)
    for name, help_text in [
        ("reproduce", "Run the complete study and its three supplements"),
        ("run", "Run only the main experiment including its controls"),
        ("smoke", "Run a reduced engineering check, never a scientific decision"),
    ]:
        p = commands.add_parser(name, help=help_text)
        p.add_argument("--out", type=Path, help="New output directory")
        p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
        if name == "reproduce":
            p.add_argument(
                "--workers",
                type=int,
                default=4,
                choices=range(1, 6),
                help="CPU workers for the finite-mask check",
            )
    p = commands.add_parser("writers", help="Replay thirty main fits on the opposite UCI panel")
    p.add_argument("directory", type=Path, help="Verified main raw run on the same device")
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("verify", help="Check saved evidence without training")
    p.add_argument("directory", type=Path, help="Evidence bundle or raw run")
    p.add_argument("--regenerate", action="store_true", help="Also compare all report bytes")
    p = commands.add_parser("report", help="Render a full run from saved predictions")
    p.add_argument("directory", type=Path, help="Raw full run")
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("compare", help="Compare two raw runs, ignoring measurements of cost")
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    return parser.parse_args()


def _check_bundle(root, regenerate):
    from tempfile import TemporaryDirectory

    from . import crossover, exact, writers
    from .replication import check_report, check_sources
    from .report import generate
    from .verify import verify

    base = root / "raw"
    check_sources(base)
    print("Main", verify(base))
    print("Finite masks", exact.audit(base, root / "exact"))
    print("Crossover", crossover.run(base, root / "crossover", check=True))
    print("Writer panel", writers.run(base, root / "writers", check=True))
    if regenerate:
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "regenerated"
            generate(base, dest)
            print("Identical report files", check_report(root / "report", dest))
    else:
        print("Verified report files", check_report(root / "report"))


def main():
    args = arguments()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["MPLBACKEND"] = "Agg"
    if args.action == "report":
        from .report import generate

        print(generate(args.directory, args.out))
    elif args.action == "writers":
        from . import writers

        print(writers.run(args.directory, args.out))
        print("Verified", writers.run(args.directory, args.out, check=True))
    elif args.action == "compare":
        from .replication import compare_runs

        print("Identical evidence", compare_runs(args.left, args.right))
    elif args.action == "verify":
        if (args.directory / "raw").is_dir():
            _check_bundle(args.directory, args.regenerate)
        else:
            from .verify import verify

            if args.regenerate:
                raise ValueError("--regenerate requires a complete bundle, not a raw run")
            print(verify(args.directory))
    else:
        from .experiment import run

        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        dest = args.out or Path("runs") / f"{args.action}-{stamp}"
        print(f"Writing {dest}", flush=True)
        if args.action == "reproduce":
            from . import crossover, exact, writers
            from .report import generate

            dest.mkdir(parents=True, exist_ok=False)
            base = dest / "raw"
            print(run(base, device=args.device))
            print(generate(base, dest / "report"))
            print(exact.run(base, dest / "exact", args.workers))
            print(crossover.run(base, dest / "crossover"))
            print(writers.run(base, dest / "writers"))
            _check_bundle(dest, True)
        else:
            from .verify import verify

            run(dest, smoke=args.action == "smoke", device=args.device)
            print(verify(dest))


if __name__ == "__main__":
    main()
