"""Uçtan uca deney: veri → bölme → CV → eğitim → test → grafikler → metrics.csv

Kullanım (repo kök dizininden):
    python scripts/run_experiments.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import plots  # noqa: E402
from src.data import FIGURES_DIR, REPORTS_DIR, TARGET, data_quality_report, load_data, split_data  # noqa: E402
from src.evaluate import evaluate_on_test, residual_summary  # noqa: E402
from src.gradient_descent import LinearRegressionGD, StandardScalerNP  # noqa: E402
from src.train import (  # noqa: E402
    SIMPLE_FEATURE,
    build_experiments,
    coefficient_table,
    cross_validate_experiments,
    fit_experiments,
)


def main() -> None:
    pd.set_option("display.width", 120)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Veri ve kalite kontrolü
    df = load_data()
    report = data_quality_report(df)
    print(f"Satır: {report.attrs['n_rows']}, tekrar eden satır: {report.attrs['n_duplicates']}")
    print(report, "\n")

    # 2) Test setini en başta ayır
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Eğitim: {len(X_train)}, test: {len(X_test)}\n")

    # 3) Cross-validation (yalnızca eğitim verisi)
    experiments = build_experiments(list(X_train.columns))
    cv_results = cross_validate_experiments(experiments, X_train, y_train)

    # 4) Eğitim + nihai test değerlendirmesi
    fitted = fit_experiments(experiments, X_train, y_train)
    test_results, preds = evaluate_on_test(fitted, experiments, X_test, y_test)

    metrics = cv_results.merge(test_results, on="model")
    metrics.to_csv(REPORTS_DIR / "metrics.csv", index=False, float_format="%.4f")
    print(metrics.round(4).to_string(index=False), "\n")

    coefs = coefficient_table(fitted["multiple_linear"], list(X_train.columns))
    coefs.to_csv(REPORTS_DIR / "coefficients_multiple_linear.csv", index=False, float_format="%.4f")
    print("Çoklu regresyon katsayıları (standartlaştırılmış özellikler):")
    print(coefs.round(4).to_string(index=False), "\n")

    print("Gerçek değer aralığına göre residual (çoklu regresyon):")
    print(residual_summary(y_test, preds["multiple_linear"]).round(3), "\n")

    # 5) Grafikler
    plots.plot_target_distribution(y_train, FIGURES_DIR / "01_target_distribution.png")
    plots.plot_simple_regression(
        X_train[SIMPLE_FEATURE], y_train, fitted["simple_linear_MedInc"],
        path=FIGURES_DIR / "02_simple_regression.png",
    )
    plots.plot_actual_vs_predicted(
        y_test, preds["multiple_linear"], "Gerçek – tahmin (çoklu regresyon, test)",
        FIGURES_DIR / "03_actual_vs_predicted.png",
    )
    plots.plot_residuals(
        y_test, preds["multiple_linear"], "Tahmin – residual (çoklu regresyon, test)",
        FIGURES_DIR / "04_residuals.png",
    )
    plots.plot_metric_comparison(test_results, FIGURES_DIR / "05_model_comparison.png")
    plt.close("all")

    # 6) NumPy gradient descent: learning rate ve scaling etkisi
    scaler = StandardScalerNP().fit(X_train)
    X_tr_s = scaler.transform(X_train)
    histories = {}
    for lr in (0.001, 0.01, 0.1):
        gd = LinearRegressionGD(learning_rate=lr, n_iters=500).fit(X_tr_s, y_train)
        histories[f"scaled, lr={lr}"] = gd.loss_history_
    gd_raw = LinearRegressionGD(learning_rate=1e-7, n_iters=500).fit(X_train.to_numpy(), y_train)
    histories["unscaled, lr=1e-7"] = gd_raw.loss_history_
    plots.plot_loss_curves(
        histories, "Gradient descent: learning rate ve scaling etkisi",
        FIGURES_DIR / "06_gd_loss_curves.png",
    )
    plt.close("all")

    print(f"Metrikler: {REPORTS_DIR / 'metrics.csv'}")
    print(f"Grafikler: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
