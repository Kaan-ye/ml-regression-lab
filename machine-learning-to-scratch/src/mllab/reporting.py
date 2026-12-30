"""Helpers that write generated tables into the repository."""

from __future__ import annotations

import re

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from .config import PROJECT_ROOT, REPORTS_DIR


def update_readme(marker: str, table: str) -> None:
    """Replace the README text between ``marker:START`` and ``marker:END``."""
    start, end = f"<!-- {marker}:START -->", f"<!-- {marker}:END -->"
    path = PROJECT_ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    if start not in text or end not in text:
        raise ValueError(f"README.md has no {marker} section")
    pattern = re.escape(start) + ".*?" + re.escape(end)
    text = re.sub(pattern, lambda _: f"{start}\n{table}\n{end}", text, flags=re.S)
    path.write_text(text, encoding="utf-8")


def markdown_table(frame: pd.DataFrame, digits: int = 3) -> str:
    """Format a dataframe as a markdown table; missing values become ``n/a``."""

    def cell(value) -> str:
        if pd.isna(value):
            return "n/a"
        return f"{value:.{digits}f}" if isinstance(value, float) else str(value)

    header = [str(c).replace("_", " ") for c in frame.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += [
        "| " + " | ".join(cell(v) for v in row) + " |"
        for row in frame.astype(object).itertuples(index=False)
    ]
    return "\n".join(lines)


def save_study(
    name: str, results: pd.DataFrame, figures: dict[str, Figure], tables: dict[str, pd.DataFrame] | None = None
) -> None:
    """Write the results, extra tables and figures of one study to ``reports/name/``."""
    output = REPORTS_DIR / name
    (output / "figures").mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "metrics.csv", index=False, float_format="%.4f")
    text = markdown_table(results)
    (output / "RESULTS.md").write_text(text + "\n", encoding="utf-8")
    for table_name, table in (tables or {}).items():
        table.to_csv(output / f"{table_name}.csv", index=False, float_format="%.4f")
    for figure_name, figure in figures.items():
        figure.savefig(output / "figures" / f"{figure_name}.png")
        plt.close(figure)
    print(f"{name}\n{text}\n")
