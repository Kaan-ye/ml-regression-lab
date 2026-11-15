# ML Polynomial Regression Lab

**Synthetic CO₂, polynomial trends and seasonal regression — fully offline.**

A reproducible English-language learning project with 300 monthly observations,
four executed notebooks, plots, CSV results and browser-readable HTML copies.
**All CO₂ values are simulated. This is not a real atmospheric dataset or climate forecast.**

![Synthetic CO2 series](reports/figures/01_series.png)

## Explore the study

| Order | Notebook | Focus |
|---|---|---|
| 01 | [Synthetic data and EDA](notebooks/01_synthetic_data_eda.ipynb) | Generator, quality checks, trend, seasonal cycle and noise |
| 02 | [Linear vs polynomial](notebooks/02_linear_vs_polynomial.ipynb) | Degree comparison, MSE, overfitting and chronological CV |
| 03 | [Seasonality and regularisation](notebooks/03_seasonality_regularization.ipynb) | Annual harmonics, Ridge, Lasso and coefficient effects |
| 04 | [Evaluation and limits](notebooks/04_evaluation_and_limits.ipynb) | Five-year predictions, errors and interpretation |

Open the notebooks on GitHub, or download the project and open
[`reports/notebooks/`](reports/notebooks/) HTML files in your browser. Tables and
plots are embedded; HTML formula rendering may use online MathJax.

## Dataset

January 2000–December 2024, monthly; seed 42. With `t = month_index / 12`:

```text
trend = 370 + 1.5*t + 0.025*t**2
seasonal = 3*sin(2*pi*t) + 1.2*cos(2*pi*t)
noise ~ Normal(0, 0.6**2)
co2_ppm = trend + seasonal + noise
```

The numbers are illustrative simulation parameters. The generator does not fit
or reproduce Mauna Loa measurements. [Data card](docs/DATA_CARD.md).

- `data/synthetic_co2.csv`: date, month index and observed simulated CO₂.
- `data/generator_truth.csv`: separated components for explanation only; never model predictors.
- `src/data.py`: reproducible generator; no downloads or API calls.

## Evaluation protocol

**Training:** 2000–2019 (240 months). **Holdout:** 2020–2024 (60 months).
Four expanding training folds each validate on 24 future months. All feature
scalers are learned inside each fold. Mean CV RMSE selects from a fixed grid of
polynomial, seasonal, Ridge and Lasso models. Final holdout scores do not select
or tune models. The CV horizon is shorter than the final forecast horizon.

![Chronological validation](reports/figures/03_cv_splits.png)

## Computed results

<!-- RESULTS:START -->
| Model | Selected by CV | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|
| Polynomial d=1 |  | 3.459 | 4.117 | -0.004 |
| Polynomial d=2 |  | 2.053 | 2.347 | 0.673 |
| Polynomial d=3 |  | 2.285 | 2.852 | 0.518 |
| Polynomial d=5 |  | 8.715 | 10.542 | -5.586 |
| Polynomial d=8 |  | 54.200 | 74.681 | -329.500 |
| Seasonal d=1 |  | 3.173 | 3.349 | 0.335 |
| Seasonal d=2 | Yes | 0.467 | 0.625 | 0.977 |
| Seasonal d=3 |  | 0.569 | 0.702 | 0.971 |
| Ridge seasonal d=3 a=0.0001 |  | 0.569 | 0.701 | 0.971 |
| Ridge seasonal d=3 a=0.01 |  | 0.564 | 0.697 | 0.971 |
| Ridge seasonal d=3 a=1 |  | 0.500 | 0.657 | 0.974 |
| Lasso seasonal d=3 a=0.0001 |  | 0.557 | 0.690 | 0.972 |
| Lasso seasonal d=3 a=0.01 |  | 0.471 | 0.627 | 0.977 |
| Lasso seasonal d=3 a=1 |  | 2.814 | 3.168 | 0.405 |
| Seasonal naive |  | 8.031 | 8.873 | -3.665 |
<!-- RESULTS:END -->

Errors use simulated ppm. Selection is by CV, not by the best test score.
[Findings](reports/FINDINGS.md) · [CV folds](reports/cv_folds.csv) ·
[Test predictions](reports/test_predictions.csv)

![Holdout predictions](reports/figures/05_test_predictions.png)

## Run on Windows

Extract to `D:\ml-projects\ml-polynomial-regression-lab` and open PowerShell there:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts/run_experiments.py
.venv\Scripts\python.exe scripts/render_notebooks.py
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m jupyterlab
```

On macOS/Linux, use `.venv/bin/python` instead. Dependencies require installation;
after that, generating data and running models need no internet or API credentials.
The CSV and saved outputs are already included. [Detailed setup](docs/SETUP.md).

## Repository structure

| Folder | Purpose |
|---|---|
| `src/` | Generator, model pipelines, CV, metrics and plotting |
| `notebooks/` | Executed lessons with visible outputs |
| `data/` | Reproducible simulation and diagnostic truth |
| `scripts/` | Regenerate every report and notebook export |
| `reports/` | Metrics, figures, predictions, findings and HTML |
| `tests/` | Offline checks of generation, leakage boundaries and numerical recovery |
| `docs/` | Data card, learning guide and installation/publishing steps |

## What this project demonstrates

Polynomial regression remains linear in coefficients. Raising degree changes the
feature representation, not the least-squares objective. A low training loss need
not imply good extrapolation. Annual sine/cosine features represent repeating
seasonality separately from the long-term trend; Ridge and Lasso control coefficient
size after scaling. The known generator favours compatible models by construction.

This is an educational comparison on one simulated series. It does not establish
real-world climate forecasting accuracy, causality or uncertainty coverage.

## License

[MIT](LICENSE), covering project code and generated synthetic data.
