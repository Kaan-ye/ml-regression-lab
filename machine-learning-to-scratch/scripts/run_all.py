"""Rebuild every dataset, table, figure and page, one script after another."""

import subprocess
import sys
from pathlib import Path

STUDIES = [
    "data", "housing", "polynomial", "elastic_net", "logistic", "knn", "naive_bayes", "svm",
    "decision_tree", "ensembles", "clustering", "decomposition", "neural",
]


def main() -> None:
    folder = Path(__file__).parent
    for name in ["generate_data", *(f"run_{study}" for study in STUDIES), "build_site"]:
        print(f"== {name}", flush=True)
        subprocess.run([sys.executable, str(folder / f"{name}.py")], check=True)


if __name__ == "__main__":
    main()
