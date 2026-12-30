"""Run the support vector machine study and write ``reports/svm/``."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mllab.classification import svm_plots as figures
from mllab.classification.svm import N_TEST, TEST_SEED, build_models, grid_scores, score_models, svm
from mllab.config import REPORTS_DIR
from mllab.datasets.inspection import generate_data, load_data, split_xy, two_groups
from mllab.plots import apply_style
from mllab.reporting import update_readme

OUTPUT = REPORTS_DIR / "svm"


def main() -> None:
    apply_style()
    (OUTPUT / "figures").mkdir(parents=True, exist_ok=True)
    X, y = split_xy(load_data())
    fitted = {name: model.fit(X, y) for name, model in build_models().items()}
    scores = score_models(fitted, *split_xy(generate_data(N_TEST, seed=TEST_SEED)))
    scores.to_csv(OUTPUT / "metrics.csv", index=False, float_format="%.4f")
    grid = grid_scores(fitted["RBF SVM"])
    grid.to_csv(OUTPUT / "rbf_grid.csv", float_format="%.4f")
    maps = {
        "Polynomial, degree 2": fitted["Polynomial SVM (degree 2)"],
        "RBF (selected)": fitted["RBF SVM"],
        "RBF with gamma = 100": svm(C=100, gamma=100).fit(X, y),
        "Best possible rule": None,
    }
    for name, fig in [
        ("01_margins", figures.margins(*two_groups(), c_values=(0.02, 100))),
        ("02_grid", figures.grid_heatmap(grid)),
        ("03_regions", figures.regions(maps, X, y)),
    ]:
        fig.savefig(OUTPUT / "figures" / f"{name}.png")
        plt.close(fig)

    lines = ["| Model | Test accuracy | Macro F1 | Support vectors (of 800) |", "|---|---:|---:|---:|"]
    for r in scores.itertuples():
        vectors = "n/a" if pd.isna(r.support_vectors) else r.support_vectors
        lines.append(f"| {r.model} | {r.accuracy:.3f} | {r.macro_f1:.3f} | {vectors} |")
    table = "\n".join(lines)
    (OUTPUT / "RESULTS.md").write_text(table + "\n", encoding="utf-8")
    update_readme("SVM", table)
    print(table)


if __name__ == "__main__":
    main()
