"""Checks on the repository itself: links, notebooks and generated tables."""

import json
import re

import pandas as pd
import pytest

from mllab.config import PROJECT_ROOT
from mllab.reporting import markdown_table

NOTEBOOKS = sorted((PROJECT_ROOT / "notebooks").rglob("*.ipynb"))
LINK = re.compile(r"\]\(([^)#\s]+)\)")


def broken_links(text, folder):
    targets = [t for t in LINK.findall(text) if "://" not in t]
    return [t for t in targets if not (folder / t).exists()]


@pytest.mark.parametrize("path", [PROJECT_ROOT / "README.md", *sorted((PROJECT_ROOT / "docs").glob("*.md"))],
                         ids=lambda p: p.name)
def test_document_links_exist(path):
    assert broken_links(path.read_text(encoding="utf-8"), path.parent) == []


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_is_executed_and_links_exist(path):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    markdown = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    assert broken_links(markdown, path.parent) == []
    code = [c for c in cells if c["cell_type"] == "code"]
    assert all(c["execution_count"] for c in code)
    outputs = [o for c in code for o in c["outputs"]]
    assert not [o for o in outputs if o["output_type"] == "error" or o.get("name") == "stderr"]


def test_every_notebook_is_listed_in_the_readme():
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert [p.name for p in NOTEBOOKS if p.name not in readme] == []


def test_markdown_table_formats_numbers_and_missing_values():
    frame = pd.DataFrame({"model_name": ["a", "b"], "score": [0.12345, None], "size": [3, 4]})
    assert markdown_table(frame).splitlines() == [
        "| model name | score | size |", "|---|---|---|", "| a | 0.123 | 3 |", "| b | n/a | 4 |",
    ]
