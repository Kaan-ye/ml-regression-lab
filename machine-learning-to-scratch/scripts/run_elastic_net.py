"""Run the Elastic Net study and write its artefacts to ``reports/elastic_net/``."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mllab.config import REPORTS_DIR
from mllab.datasets.sensors import generate_data, load_data, split_xy
from mllab.plots import apply_style
from mllab.regression import elastic_net_plots as figures
from mllab.regression.elastic_net import N_TEST, TEST_SEED, fit_and_score, repeated_simulation
from mllab.reporting import update_readme

OUTPUT = REPORTS_DIR / "elastic_net"


def results_table(results) -> str:
    """Markdown table with the mean and spread over all repeats."""
    lines = [
        "| Model | Test RMSE | Test R² | Relevant kept (of 15) | Irrelevant kept (of 35) | Coefficient RMSE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, rows in results.groupby("model", sort=False):
        mean, std = rows.drop(columns="model").mean(), rows.drop(columns="model").std()
        lines.append(
            f"| {name} | {mean.rmse:.3f} ± {std.rmse:.3f} | {mean.r2:.3f} "
            f"| {mean.relevant_kept:.1f} | {mean.irrelevant_kept:.1f} "
            f"| {mean.coefficient_rmse:.3f} ± {std.coefficient_rmse:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    apply_style()
    (OUTPUT / "figures").mkdir(parents=True, exist_ok=True)
    train = load_data()
    _, scores, coefficients = fit_and_score(train, generate_data(N_TEST, seed=TEST_SEED))
    scores.to_csv(OUTPUT / "single_run.csv", index=False, float_format="%.4f")
    coefficients.to_csv(OUTPUT / "coefficients.csv", float_format="%.4f")
    results = repeated_simulation()
    results.to_csv(OUTPUT / "repeated_runs.csv", index=False, float_format="%.4f")

    for name, fig in [
        ("01_coefficients", figures.coefficients(coefficients)),
        ("02_paths", figures.paths(*split_xy(train))),
        ("03_repeated_runs", figures.repeated(results)),
    ]:
        fig.savefig(OUTPUT / "figures" / f"{name}.png")
        plt.close(fig)

    table = results_table(results)
    (OUTPUT / "RESULTS.md").write_text(table + "\n", encoding="utf-8")
    update_readme("ELASTIC", table)
    print(table)


if __name__ == "__main__":
    main()
