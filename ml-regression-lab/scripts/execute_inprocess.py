"""Execute one notebook with IPython when local kernel sockets are unavailable.

Each invocation has a fresh interpreter. Used for the delivered outputs;
render_notebooks.py remains the standard Jupyter kernel execution route.
"""
import contextlib
import io
import sys
from pathlib import Path

import nbformat
from IPython.core.interactiveshell import InteractiveShell
from nbconvert import HTMLExporter

path = Path(sys.argv[1]).resolve()
root = path.parents[1]
sys.path.insert(0, str(root))
notebook = nbformat.read(path, as_version=4)
shell = InteractiveShell.instance()
# No GUI event loop is needed for the noninteractive inline backend.
shell.enable_gui = lambda *args, **kwargs: None
for count, cell in enumerate((c for c in notebook.cells if c.cell_type == "code"), 1):
    outputs = []
    cell.outputs = outputs
    cell.execution_count = count

    def publish(data, metadata=None, outputs=outputs, **kwargs):
        outputs.append(nbformat.v4.new_output("display_data", data=data, metadata=metadata or {}))

    def result_data(data, metadata=None, outputs=outputs, count=count):
        outputs.append(nbformat.v4.new_output("execute_result", data=data,
                       metadata=metadata or {}, execution_count=count))

    shell.display_pub.publish = publish
    shell.displayhook.write_format_data = result_data
    shell.displayhook.write_output_prompt = lambda: None
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        result = shell.run_cell(cell.source, store_history=True)
    if result.error_before_exec or result.error_in_exec:
        raise RuntimeError(f"Cell {count} failed: {stdout.getvalue()} {stderr.getvalue()}")
    streams = []
    for name, stream in [("stdout", stdout), ("stderr", stderr)]:
        if stream.getvalue().strip():
            streams.append(nbformat.v4.new_output("stream", name=name, text=stream.getvalue()))
    cell.outputs = streams + outputs
    print(f"{path.name}: cell {count}, outputs {len(cell.outputs)}", flush=True)
nbformat.write(notebook, path)
html, _ = HTMLExporter().from_notebook_node(notebook)
folder = root / "reports/notebooks"
folder.mkdir(parents=True, exist_ok=True)
(folder / (path.stem + ".html")).write_text(html, encoding="utf-8")
