"""Execute each notebook from a fresh kernel, save outputs and export HTML."""
import os
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
output = ROOT / "reports" / "notebooks"
output.mkdir(parents=True, exist_ok=True)
for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    print(f"Executing {path.name}", flush=True)
    notebook = nbformat.read(path, as_version=4)
    manager = KernelManager(kernel_name="python3", transport=os.environ.get("ML_LAB_TRANSPORT", "tcp"))
    NotebookClient(notebook, km=manager, timeout=600, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(notebook, path)
    html, _ = HTMLExporter().from_notebook_node(notebook)
    (output / (path.stem + ".html")).write_text(html, encoding="utf-8")
    print(f"Saved notebook and HTML: {path.stem}", flush=True)
