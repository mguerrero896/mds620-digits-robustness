# Reproduce or inspect the study

Use these commands from the repository root. If you only want the findings, open the [report](../results/report/REPORT.md) or the [reading notebook](../Study.ipynb). Neither requires a graphics card to read.

## Prepare the environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). The reference runs used uv 0.9.24 and CPython 3.12.12. The project selects the interpreter through `.python-version`. The first installation requires network access for the public dependencies. Digits ships with scikit-learn. The additional UCI tables are [included under CC BY 4.0](../data/README.md). Training needs no account, access key, model weights, data download, or external service.

| System | Locked PyTorch build | Execution |
| --- | --- | --- |
| Windows x86-64 | 2.10.0+cu128 | CUDA with a compatible NVIDIA driver, or CPU |
| Linux x86-64 | 2.10.0+cpu | CPU, including the CI workflow |

The CUDA wheel is a multi-gigabyte download. Leave room for its unpacked files and the uv cache. The lock targets the two platforms above. See the [official PyTorch wheels](https://pytorch.org/get-started/previous-versions/) and [uv’s PyTorch index guidance](https://docs.astral.sh/uv/guides/integration/pytorch/) for the installation model.

```sh
uv sync --locked
uv run --frozen python -m pytest -q
```

The tests include short CPU training from an empty output directory, model-call traces, gradient equivalence, acquisition failures, altered evidence and decision boundaries. The CPU check uses 30 labels, five trees and two neural epochs. Its clean curves use 450 test rows, while stress scores use the first 64. It has no architecture decision.

## Verify the supplied results without training

```sh
uv run --frozen python -m digits verify results
uv run --frozen python tools/check_notebook.py
```

The first command verifies digests, row identities, sampled masks, paired training metadata, predicted classes, confusion counts and all three supplementary summaries. The second clears the notebook outputs **in memory**, starts a fresh kernel and checks all cells. To rewrite the notebook locally after a new verified run, use `--refresh`.

For a byte-level report check, run the following on the same software and rendering platform as the recording.

```sh
uv run --frozen python -m digits verify results --regenerate
```

This re-creates tables, figures, the decision file and the report in a temporary folder. PNG bytes may differ with font rendering libraries across platforms. The ordinary verification command checks the recorded files without requiring a matching renderer.

## Run the complete experiment

```sh
uv run --frozen python -m digits reproduce --workers 4
```

The command prints a fresh directory under `runs/`. It selects CUDA when available. Use `--device cuda` to require it, or `--device cpu` for CPU. The worker count controls the independent CPU enumeration, with one to five workers. Each forest has one internal worker. The full command fits the 40 networks, evaluates every acquisition condition and diagnostic, generates the report, runs all three supplements and checks the rebuilt evidence. The terminal should finish with an identical-report file count.

To give the directory a predictable name, append `--out runs/my-study` once. Every command that produces a study requires a **new** output directory. The application never resumes from an earlier partial run. A missing manifest indicates an incomplete stage. A changed frozen configuration fails before fitting. Version a new plan and digest for a new experiment.

### Smaller commands

| Goal | Command |
| --- | --- |
| Quick CPU integration check | `uv run --frozen python -m digits smoke --device cpu` |
| Primary experiment and controls only | `uv run --frozen python -m digits run --out runs/main` |
| Compare all 45,000 exhaustive rows against direct CPU predictions | `uv run --frozen python tools/check_exact.py results --workers 3` |
| Reconstruct both paired error decompositions | `uv run --frozen python tools/clean_pairs.py --check` |
| Check the example digit, paired masks and recorded predictions | `uv run --frozen python -m tools.paired_example` |
| Check the three generated README tables | `uv run --frozen python tools/check_readme.py` |
| Render the edited PDF and README chart from the included study | `uv run --frozen python tools/brief.py --out reading.pdf --overview reading.png` |
| Rebuild the main report without fitting | `uv run --frozen python -m digits report results/raw --out runs/reading` |
| Enumerate masks from a verified full run | `uv run --frozen python -m digits.exact results/raw --out runs/all-masks --workers 4` |
| Replay original fits on the other writer group, on the original device | `uv run --frozen python -m digits writers results/raw --out runs/writers` |
| Fit the shifted-copy intervention | `uv run --frozen python -m digits.crossover results/raw --out runs/shifted-copies` |
| Compare a new main run to the reference | `uv run --frozen python -m digits compare results/raw runs/main` |

The writer supplement replays 20 classical models and ten two-pass networks. The main manifest determines the device. All 877,500 predicted classes on the original splits and all ten final network digests must match before scoring the second panel. To change devices, run the full command to create a new primary run and a new matched panel together.

The direct CPU check is a slower independent implementation. It fits twenty classifiers directly with scikit-learn and evaluates 264,420,000 masked cases. It does not import the research package. Use it separately when auditing the optimized implementation.

The brief is a typeset interpretation of the included release. For new settings or findings, read the dynamically generated report and review the text before editing the brief.

The comparison checks the saved labels, query order, predictions, ink, losses, initialization, optimizer batch order, final state hashes and metrics exactly. It excludes timings, memory peaks and host metadata. Compare identical hardware and package builds first. A CPU/GPU difference does not automatically indicate an implementation error. See [PyTorch’s reproducibility note](https://docs.pytorch.org/docs/stable/notes/randomness.html).

## Interpret failures

- **CUDA unavailable or unsupported.** Check `nvidia-smi` and the driver, then use the CPU command if necessary. The runner checks the installed wheel’s compiled architecture list before fitting. No driver or global Python setting is changed.
- **Directory already exists.** Choose a fresh name or omit `--out` on the main runner. An old directory remains untouched.
- **Digest or reconstruction error.** Preserve the failing run. Check the commit, the lock and the configuration in the manifest. Compare with an unmodified checkout. Do not edit digests to force a pass.
- **Kernel selection.** Use `uv run --frozen python tools/check_notebook.py` from the root. The notebook has no hidden setup cells.

The [artifact dictionary](ARTIFACTS.md) explains the row keys and score denominators.
