"""Execute the reading notebook in a fresh kernel. Refresh the tracked copy only on request."""

import argparse
import asyncio
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Study.ipynb"


def execute(refresh=False):
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    book = nbformat.read(NOTEBOOK, as_version=4)
    for cell in book.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    NotebookClient(book, kernel_name="python3", timeout=180, record_timing=False).execute(
        cwd=str(ROOT)
    )
    code = [c for c in book.cells if c.cell_type == "code"]
    if any(
        c.execution_count is None or any(o.output_type == "error" for o in c.outputs) for c in code
    ):
        raise RuntimeError("Notebook execution incomplete")
    for c in book.cells:
        c.metadata = {}
    book.metadata = {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    nbformat.validate(book)
    if refresh:
        NOTEBOOK.write_text(nbformat.writes(book) + "\n", encoding="utf8", newline="\n")
    print(f"{len(code)} cells executed from empty outputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="Save the executed outputs locally")
    execute(parser.parse_args().refresh)
