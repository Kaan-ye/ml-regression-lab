"""Run the Naive Bayes study and write ``reports/naive_bayes/``."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mllab.classification import naive_bayes_plots as figures
from mllab.classification.naive_bayes import (
    N_TEST,
    REPEAT_RATE,
    TEST_SEED,
    build_models,
    learning_curve,
    score_table,
    spam_probabilities,
    word_evidence,
)
from mllab.config import REPORTS_DIR
from mllab.datasets.messages import TARGET, generate_data, load_data
from mllab.plots import apply_style
from mllab.reporting import update_readme

OUTPUT = REPORTS_DIR / "naive_bayes"


def main() -> None:
    apply_style()
    (OUTPUT / "figures").mkdir(parents=True, exist_ok=True)
    datasets = {
        "Independent words": (load_data(), generate_data(N_TEST, seed=TEST_SEED)),
        "Repeated words": (
            generate_data(repeat_rate=REPEAT_RATE),
            generate_data(N_TEST, seed=TEST_SEED, repeat_rate=REPEAT_RATE),
        ),
    }
    scores = pd.concat(
        [
            score_table(train, test, known_truth=name == "Independent words").assign(data=name)
            for name, (train, test) in datasets.items()
        ]
    )
    scores.to_csv(OUTPUT / "metrics.csv", index=False, float_format="%.4f")
    curve = learning_curve()
    curve.to_csv(OUTPUT / "learning_curve.csv", index=False, float_format="%.4f")

    train = datasets["Independent words"][0]
    model = build_models()["Naive Bayes"].fit(train["message"], train[TARGET]).best_estimator_
    best_accuracy = scores.loc[scores["model"] == "Exact probability", "accuracy"].iloc[0]
    panels = {name: (test[TARGET], spam_probabilities(train, test))
              for name, (train, test) in datasets.items()}
    for name, fig in [
        ("01_word_evidence", figures.word_evidence(word_evidence(model))),
        ("02_learning_curve", figures.learning_curve(curve, best_accuracy)),
        ("03_calibration", figures.calibration(panels)),
    ]:
        fig.savefig(OUTPUT / "figures" / f"{name}.png")
        plt.close(fig)

    lines = [
        "| Data | Model | Accuracy | Precision | Recall | ROC AUC | Log loss |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in scores.itertuples():
        precision = f"{r.precision:.3f}" if r.recall > 0 else "n/a"
        lines.append(
            f"| {r.data} | {r.model} | {r.accuracy:.3f} | {precision} | {r.recall:.3f} "
            f"| {r.roc_auc:.3f} | {r.log_loss:.3f} |"
        )
    table = "\n".join(lines)
    (OUTPUT / "RESULTS.md").write_text(table + "\n", encoding="utf-8")
    update_readme("NAIVE_BAYES", table)
    print(table)


if __name__ == "__main__":
    main()
