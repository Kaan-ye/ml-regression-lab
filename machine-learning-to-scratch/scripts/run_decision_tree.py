"""Run the decision tree study and write ``reports/decision_tree/``."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mllab.config import REPORTS_DIR
from mllab.datasets.loans import generate_data, load_data, split_xy
from mllab.plots import apply_style
from mllab.reporting import update_readme
from mllab.trees import plots as figures
from mllab.trees.decision_tree import (
    N_TEST,
    TEST_SEED,
    build_models,
    depth_search,
    importance_table,
    score_models,
)

OUTPUT = REPORTS_DIR / "decision_tree"


def main() -> None:
    apply_style()
    (OUTPUT / "figures").mkdir(parents=True, exist_ok=True)
    X, y = split_xy(load_data())
    X_test, y_test = split_xy(generate_data(N_TEST, seed=TEST_SEED))
    fitted = {name: model.fit(X, y) for name, model in build_models().items()}
    scores = score_models(fitted, X, y, X_test, y_test)
    scores.to_csv(OUTPUT / "metrics.csv", index=False, float_format="%.4f")
    pruned = fitted["Pruned tree"].best_estimator_
    importance = {
        "Full tree": importance_table(fitted["Full tree"], X_test, y_test),
        "Pruned tree": importance_table(pruned, X_test, y_test),
    }
    pd.concat(importance, names=["model"]).to_csv(OUTPUT / "importance.csv", float_format="%.4f")
    for name, fig in [
        ("01_tree", figures.fitted_tree(pruned, list(X.columns))),
        ("02_depth", figures.depth_curve(depth_search().fit(X, y))),
        ("03_importance", figures.importances(importance)),
    ]:
        fig.savefig(OUTPUT / "figures" / f"{name}.png")
        plt.close(fig)

    lines = [
        "| Model | Leaves | Train accuracy | Test accuracy | Recall | ROC AUC | Log loss |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in scores.itertuples():
        leaves = "n/a" if pd.isna(r.leaves) else r.leaves
        lines.append(
            f"| {r.model} | {leaves} | {r.train_accuracy:.3f} | {r.accuracy:.3f} "
            f"| {r.recall:.3f} | {r.roc_auc:.3f} | {r.log_loss:.3f} |"
        )
    table = "\n".join(lines)
    (OUTPUT / "RESULTS.md").write_text(table + "\n", encoding="utf-8")
    update_readme("DECISION_TREE", table)
    print(table)


if __name__ == "__main__":
    main()
