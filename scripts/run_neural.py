"""Run the perceptron and multi-layer perceptron studies."""

import matplotlib

matplotlib.use("Agg")

from mllab.datasets import digits, fruits
from mllab.neural import plots as figures
from mllab.neural import studies as study
from mllab.plots import apply_style
from mllab.reporting import save_study


def run_perceptron() -> None:
    train = fruits.load_data()
    mixed = fruits.generate_data(gap=0.0, flip_near=0.3)
    X, y = train[fruits.FEATURES], train[fruits.TARGET]
    curves = {
        "Separable fruits": study.mistakes_per_epoch(X, y),
        "Overlapping fruits": study.mistakes_per_epoch(mixed[fruits.FEATURES], mixed[fruits.TARGET]),
    }
    save_study(
        "perceptron",
        study.fruit_results(train, fruits.generate_data(study.N_TEST, seed=study.TEST_SEED, gap=0.0)),
        {
            "01_borders": figures.borders(X, y, [study.perceptron(s).fit(X, y) for s in range(8)]),
            "02_mistakes": figures.mistakes(curves),
            "03_xor": figures.xor(study.xor_models(), study.XOR_X, study.XOR_Y),
        },
    )


def run_mlp() -> None:
    X, y = digits.split_xy(digits.load_data())
    X_test, y_test = digits.split_xy(digits.generate_data(study.N_TEST, seed=study.TEST_SEED))
    fitted = {name: model.fit(X, y) for name, model in study.digit_models().items()}
    network = fitted["Neural network (tuned)"]
    print("Selected network:", network.best_params_)
    shifts = study.shift_table()
    save_study(
        "mlp",
        study.digit_results(fitted, (X, y), (X_test, y_test)),
        {
            "01_images": figures.images(X, y),
            "02_learning_rate": figures.losses(study.loss_curves(X, y)),
            "03_confusion": figures.confusion(y_test, network.predict(X_test)),
            "04_shifts": figures.shifts(shifts),
        },
        {"shifts": shifts},
    )


if __name__ == "__main__":
    apply_style()
    run_perceptron()
    run_mlp()
