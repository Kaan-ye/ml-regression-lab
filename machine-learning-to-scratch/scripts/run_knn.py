"""Run the K-nearest neighbours study and write ``reports/knn/``."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mllab.classification import knn_plots as figures
from mllab.classification.knn import (
    N_TEST,
    TEST_SEED,
    build_models,
    irrelevant_feature_effect,
    knn,
    score_models,
)
from mllab.config import REPORTS_DIR
from mllab.datasets.habitats import generate_data, load_data, split_xy
from mllab.plots import apply_style
from mllab.reporting import update_readme

OUTPUT = REPORTS_DIR / "knn"


def main() -> None:
    apply_style()
    (OUTPUT / "figures").mkdir(parents=True, exist_ok=True)
    X, y = split_xy(load_data())
    X_test, y_test = split_xy(generate_data(N_TEST, seed=TEST_SEED))
    fitted = {name: model.fit(X, y) for name, model in build_models().items()}
    scores = score_models(fitted, X_test, y_test)
    scores.to_csv(OUTPUT / "metrics.csv", index=False, float_format="%.4f")
    noise = irrelevant_feature_effect(X, y)
    noise.to_csv(OUTPUT / "irrelevant_features.csv", index=False, float_format="%.4f")

    search = fitted["KNN, scaled features"]
    k = search.best_params_["model__n_neighbors"]
    curve = pd.DataFrame(search.cv_results_).rename(
        columns={"param_model__n_neighbors": "k", "mean_train_score": "train", "mean_test_score": "validation"}
    )
    curve[["k", "train", "validation"]].to_csv(OUTPUT / "neighbours.csv", index=False, float_format="%.4f")
    maps = {
        "k = 1": knn(1).fit(X, y),
        f"k = {k} (selected)": search,
        "k = 401": knn(401).fit(X, y),
        "Best possible rule": None,
    }
    for name, fig in [
        ("01_data", figures.data(X, y)),
        ("02_neighbours", figures.neighbours_curve(search)),
        ("03_regions", figures.regions(maps, X)),
        ("04_irrelevant_features", figures.irrelevant_features(noise)),
    ]:
        fig.savefig(OUTPUT / "figures" / f"{name}.png")
        plt.close(fig)

    lines = ["| Model | Test accuracy | Macro F1 |", "|---|---:|---:|"]
    lines += [f"| {r.model} | {r.accuracy:.3f} | {r.macro_f1:.3f} |" for r in scores.itertuples()]
    table = "\n".join(lines)
    (OUTPUT / "RESULTS.md").write_text(table + "\n", encoding="utf-8")
    update_readme("KNN", table)
    print(table)


if __name__ == "__main__":
    main()
