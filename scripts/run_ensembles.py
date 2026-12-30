"""Run the random forest, AdaBoost and gradient boosting studies."""

import matplotlib

matplotlib.use("Agg")

from mllab.datasets import bikes, machines
from mllab.plots import apply_style
from mllab.reporting import save_study
from mllab.trees import ensemble_plots as figures
from mllab.trees import ensembles as study
from mllab.trees import plots
from mllab.trees.decision_tree import importance_table


def run_classifiers() -> None:
    X, y = machines.split_xy(machines.load_data())
    X_test, y_test = machines.split_xy(machines.generate_data(study.N_TEST, seed=study.TEST_SEED))
    candidates = study.max_features_table(X, y, X_test)
    max_features = int(candidates.loc[candidates["oob_accuracy"].idxmax(), "max_features"])
    fitted = {n: m.fit(X, y) for n, m in study.machine_models(max_features).items()}
    scores = study.score_classifiers(fitted, X_test, y_test)
    accuracy = scores.set_index("model")["accuracy"]

    importance = importance_table(fitted["Random forest"], X_test, y_test)
    curve = study.forest_size_curve(X, y, X_test, y_test, max_features)
    save_study(
        "random_forest",
        scores[~scores["model"].str.startswith("AdaBoost")],
        {
            "01_forest_size": figures.forest_size(
                curve, accuracy["Single tree (pruned)"], accuracy["True probability"]
            ),
            "02_max_features": figures.max_features(candidates),
            "03_importance": plots.importances({"Random forest": importance}),
        },
        {"max_features": candidates, "importance": importance.reset_index()},
    )

    rounds = {
        f"Trees of depth {depth}": study.staged_accuracy(
            fitted[f"AdaBoost, depth {depth}"].best_estimator_, X, y, X_test, y_test
        )
        for depth in (1, 2)
    }
    noise = study.label_noise_table(
        X, y, X_test, y_test,
        {"Random forest": fitted["Random forest"],
         "AdaBoost, depth 2": fitted["AdaBoost, depth 2"].best_estimator_},
    )
    save_study(
        "adaboost",
        scores,
        {
            "01_rounds": figures.boosting_rounds(rounds, accuracy["True probability"]),
            "02_label_noise": figures.label_noise(noise),
        },
        {"label_noise": noise},
    )


def run_boosting() -> None:
    X, y = bikes.split_xy(bikes.load_data())
    X_test, y_test = bikes.split_xy(bikes.generate_data(study.N_TEST, seed=study.TEST_SEED))
    fitted = {name: model.fit(X, y) for name, model in study.bike_models().items()}
    scores = study.score_regressors(fitted, X_test, y_test)
    rates = {
        f"learning rate {rate}": study.boosting(learning_rate=rate).fit(X, y)
        for rate in (0.01, 0.1, 1.0)
    }
    best = scores.set_index("model").loc["True mean", "rmse"]
    save_study(
        "gradient_boosting",
        scores,
        {
            "01_first_steps": figures.first_steps(*study.first_steps(X, y)),
            "02_learning_rate": figures.learning_rates(
                study.staged_rmse(rates, X_test, y_test), best
            ),
            "03_hourly_profile": figures.hourly_profile(
                study.hourly_profile(fitted["Gradient boosting"])
            ),
        },
    )


if __name__ == "__main__":
    apply_style()
    run_classifiers()
    run_boosting()
