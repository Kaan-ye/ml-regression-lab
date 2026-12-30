"""Run every notebook from a fresh kernel and save the outputs in place.

Pass paths to run only those notebooks. Execution stops at the first error.
"""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from mllab.config import PROJECT_ROOT


def main(paths: list[str]) -> None:
    notebooks = [Path(p) for p in paths] or sorted((PROJECT_ROOT / "notebooks").rglob("*.ipynb"))
    for path in notebooks:
        notebook = nbformat.read(path, as_version=4)
        NotebookClient(
            notebook, timeout=600, kernel_name="python3",
            resources={"metadata": {"path": str(path.parent)}},
        ).execute()
        for cell in notebook.cells:
            cell.metadata.pop("execution", None)  # timestamps only create noisy diffs
        nbformat.write(notebook, path)
        print(f"Executed {path.name}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
