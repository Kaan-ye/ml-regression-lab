"""Run the logistic regression study and write ``reports/logistic_regression/``."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mllab.classification import plots as figures
from mllab.classification.logistic import (
    build_model,
    coefficient_table,
    compare_on_test,
    out_of_fold_probability,
)
from mllab.classification.metrics import best_threshold
from mllab.config import REPORTS_DIR
from mllab.datasets.churn import load_data, split_data, true_probability
from mllab.plots import apply_style
from mllab.reporting import update_readme

OUTPUT = REPORTS_DIR / "logistic_regression"


def results_table(scores) -> str:
    lines = [
        "| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC AUC | Log loss | Cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in scores.itertuples():
        precision = f"{row.precision:.3f}" if row.recall > 0 else "n/a"
        lines.append(
            f"| {row.model} | {row.threshold:.2f} | {row.accuracy:.3f} | {precision} "
            f"| {row.recall:.3f} | {row.f1:.3f} | {row.roc_auc:.3f} | {row.log_loss:.3f} "
            f"| {row.cost:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    apply_style()
    (OUTPUT / "figures").mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = split_data(load_data())
    model = build_model().fit(X_train, y_train)
    training_probability = out_of_fold_probability(model, X_train, y_train)
    threshold = best_threshold(y_train, training_probability)
    probability, truth = model.predict_proba(X_test)[:, 1], true_probability(X_test)

    scores = compare_on_test(y_train, y_test, probability, truth, threshold)
    scores.to_csv(OUTPUT / "metrics.csv", index=False, float_format="%.4f")
    coefficient_table(model, list(X_train.columns)).to_csv(
        OUTPUT / "coefficients.csv", float_format="%.4f"
    )
    curves = {"Logistic regression": probability, "True probability": truth}
    for name, fig in [
        ("01_threshold_cost", figures.threshold_costs(y_train, training_probability, threshold)),
        ("02_confusion", figures.confusion(y_test, probability, [0.5, threshold])),
        ("03_ranking_curves", figures.ranking_curves(y_test, curves)),
        ("04_calibration", figures.calibration(y_test, probability)),
    ]:
        fig.savefig(OUTPUT / "figures" / f"{name}.png")
        plt.close(fig)

    table = results_table(scores)
    (OUTPUT / "RESULTS.md").write_text(table + "\n", encoding="utf-8")
    update_readme("LOGISTIC", table)
    print(table)


if __name__ == "__main__":
    main()
