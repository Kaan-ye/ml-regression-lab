# ml-regression-lab

**Housing price prediction — understanding linear regression**

[![tests](https://github.com/YOUR-USERNAME/ml-regression-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/YOUR-USERNAME/ml-regression-lab/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://docs.astral.sh/ruff/)

A study of linear regression on the California Housing dataset, built as a
sequence of experiments that share one data split and one set of metrics: a mean
baseline, a one-variable regression, a full eight-feature regression, and the
same model implemented from scratch in NumPy with gradient descent.

> **This is not a house price estimator.** Each row of the dataset is a **census
> block group** — a small area of roughly 600–3,000 people from the 1990 US
> Census — and the target is the **median house value within that area**. Nothing
> in the data describes an individual property, so no model trained here can
> price one.

---

## Contents

- [The question](#the-question)
- [Dataset](#dataset)
- [Method](#method)
- [Results](#results)
- [Figures](#figures)
- [Findings](#findings)
- [Limitations](#limitations)
- [Getting started](#getting-started)
- [Repository layout](#repository-layout)
- [Roadmap](#roadmap)
- [References](#references)
- [License](#license)

---

## The question

1. How much of the variation in median house value is explained by a block
   group's median income alone?
2. How much do the remaining seven features add on top of that?

From one predictor:

$$\hat{y} = b_0 + b_1 x$$

to several:

$$\hat{y} = b_0 + b_1 x_1 + b_2 x_2 + \cdots + b_p x_p$$

Both are *linear* models. "Linear" describes the parameters, not the number of
features: the prediction stays a weighted sum.

## Dataset

| | |
|---|---|
| **Source** | [`sklearn.datasets.fetch_california_housing`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html), originally from the StatLib repository |
| **Original paper** | Pace, R. K. & Barry, R. (1997). *Sparse Spatial Autoregressions.* Statistics & Probability Letters, 33(3), 291–297 |
| **Rows** | 20,640 census block groups (1990 US Census) |
| **Features** | 8 numeric |
| **Target** | `MedHouseVal` — median house value in units of \$100,000, capped at 5.0 |

| Feature | Description |
|---|---|
| `MedInc` | Median income in the block group (in \$10,000s) |
| `HouseAge` | Median age of the houses (years, capped at 52) |
| `AveRooms` | Average number of rooms per household |
| `AveBedrms` | Average number of bedrooms per household |
| `Population` | Block group population |
| `AveOccup` | Average number of household members |
| `Latitude` / `Longitude` | Block group location |

The dataset is downloaded on first run into `data/`, which is git-ignored — it is
never committed. Its terms of use belong to the source linked above and are not
covered by this repository's licence.

## Method

![Workflow](docs/workflow.png)

| Stage | What happens | Where |
|---|---|---|
| Data quality | Types, missing values, duplicates, value ranges | [`src/data.py`](src/data.py) · [01](notebooks/01_eda.ipynb) |
| Split | 80 / 20, `random_state=42`, **before any analysis** | [`src/data.py`](src/data.py) |
| Exploration | Distributions, correlations, geography — training set only | [01](notebooks/01_eda.ipynb) |
| Baseline | Predicts the training mean for every row | [`src/train.py`](src/train.py) |
| Simple regression | Ordinary least squares on `MedInc` | [02](notebooks/02_linear_regression.ipynb) |
| Multiple regression | All eight features, standardised inside a `Pipeline` | [02](notebooks/02_linear_regression.ipynb) |
| Model selection | 5-fold cross-validation **inside the training set** | [`src/train.py`](src/train.py) |
| Final evaluation | Test set, used once: MAE, RMSE, R² | [`src/evaluate.py`](src/evaluate.py) |
| Error analysis | Actual-vs-predicted, residuals, residuals by band | [02](notebooks/02_linear_regression.ipynb) |
| From scratch | MSE loss, gradients, learning rate, scaling, convergence | [`src/gradient_descent.py`](src/gradient_descent.py) · [03](notebooks/03_gradient_descent.ipynb) |

**Three habits the structure enforces**

- **The test set is held out first and touched once.** Choosing features or
  models against test scores turns the test set into a second training set and
  makes the reported numbers optimistic.
- **Learned transformations live inside a `Pipeline`.** Scaling is fitted on each
  cross-validation training fold rather than on the whole dataset, which is where
  data leakage usually creeps in.
- **One split, one metric set, every model.** Each new model on the roadmap is
  measured against the same rows, so improvements are comparable rather than
  coincidental.

## Results

Run `python scripts/run_experiments.py`. It writes `reports/metrics.csv`,
`reports/coefficients.csv` and `reports/RESULTS.md`; paste the generated table
below.

<!-- RESULTS:START — replace this block with the contents of reports/RESULTS.md -->

| Model | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|---|
| Baseline (mean) | | | | | | |
| Simple linear (`MedInc`) | | | | | | |
| Multiple linear (8 features) | | | | | | |

<!-- RESULTS:END -->

**Reading the metrics.** MAE and RMSE are in units of \$100,000, so an MAE of
`0.50` means the prediction is off by roughly \$50,000 on average. RMSE weighs
large errors more heavily, so RMSE well above MAE indicates a minority of badly
predicted block groups. R² is measured against the mean baseline: 0 matches it,
1 is perfect, and negative values are worse than the baseline.

Regression has no "accuracy" — a percentage score on a continuous target is a
category error.

## Figures

All seven are written to `reports/figures/` by `scripts/run_experiments.py`.

> Run that script once and commit `reports/` before pushing — otherwise these
> images are missing and the section renders empty on GitHub.

| | |
|---|---|
| ![Target distribution](reports/figures/01_target_distribution.png) | ![Simple regression](reports/figures/02_simple_regression.png) |
| **1 · Target distribution.** The spike at 5.0 is the cap. | **2 · Simple regression.** One feature, one line. |
| ![Actual vs predicted](reports/figures/03_actual_vs_predicted.png) | ![Residuals](reports/figures/04_residuals.png) |
| **3 · Actual vs. predicted.** Perfect predictions lie on the diagonal. | **4 · Residuals.** A sloping mean line means systematic bias. |
| ![Model comparison](reports/figures/05_model_comparison.png) | ![Coefficients](reports/figures/06_coefficients.png) |
| **5 · Model comparison.** Test error, lower is better. | **6 · Coefficients.** Standardised, so bars are comparable. |
| ![Loss curves](reports/figures/07_gd_loss_curves.png) | |
| **7 · Gradient descent.** Learning rate and scaling against the loss. | |

## Findings

<!-- Replace with 3–5 bullets written from your own run. -->

- **Baseline → simple regression:** …
- **Simple → multiple regression:** …
- **Where the model fails:** …
- **From-scratch implementation:** gradient descent reproduces scikit-learn's
  coefficients to several decimal places once features are scaled and the
  learning rate is reasonable.

## Limitations

| Limitation | Consequence |
|---|---|
| Target capped at 5.0 | Expensive block groups are systematically under-predicted; no model can fix what the data does not record |
| Linear functional form | Cannot represent the curved effect of location or the flattening of value at high incomes |
| Random split | Neighbouring block groups appear in both train and test, so scores likely flatter generalisation to **new regions**. A spatial split is on the roadmap |
| Correlated features | Coefficients of related pairs such as `AveRooms` / `AveBedrms` are not reliable importance measures |
| Association, not causation | The model describes how areas differ, not what would happen if something changed |
| 1990 census data | Describes California as it was; it says nothing about current prices |

A modest score is not a failed project — diagnosing *why* the score is what it is
is itself the result.

## Getting started

Python 3.10 or newer.

```bash
git clone https://github.com/YOUR-USERNAME/ml-regression-lab.git
cd ml-regression-lab

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/run_experiments.py  # metrics, coefficients and all seven figures
pytest                             # 26 tests, no download required
jupyter lab                        # then open notebooks/ in order
```

Step-by-step instructions, including publishing the repository to GitHub, are in
[`docs/SETUP.md`](docs/SETUP.md).

## Repository layout

```
ml-regression-lab/
├── notebooks/
│   ├── 01_eda.ipynb                  # What the data is and what limits the model
│   ├── 02_linear_regression.ipynb    # Baseline → simple → multiple, plus error analysis
│   └── 03_gradient_descent.ipynb     # The same model, fitted from scratch
├── src/
│   ├── config.py                     # Split seed, paths, target, shared constants
│   ├── data.py                       # Loading, quality report, train/test split
│   ├── train.py                      # Experiment definitions, cross-validation, fitting
│   ├── evaluate.py                   # Metrics, test evaluation, residual analysis
│   ├── gradient_descent.py           # NumPy implementation of linear regression
│   └── plots.py                      # Every figure, one shared style
├── scripts/
│   ├── run_experiments.py            # End-to-end run → reports/
│   └── make_workflow_diagram.py      # Regenerates docs/workflow.png
├── tests/                            # 26 tests; run without downloading the data
├── reports/
│   ├── figures/                      # Generated figures
│   ├── metrics.csv                   # Generated scores
│   └── RESULTS.md                    # Generated markdown table for this README
├── docs/
│   ├── SETUP.md                      # Install, run, and publish to GitHub
│   └── workflow.png
├── .github/workflows/tests.yml       # Runs the suite on every push
├── requirements.txt
├── pyproject.toml                    # Tooling configuration (ruff, pytest)
└── LICENSE
```

## Roadmap

Each model is added to the same split and the same metric table, so the question
is always "what did this buy over the previous one?".

- [x] Mean baseline, simple and multiple linear regression
- [x] Gradient descent from scratch, verified against scikit-learn
- [ ] Spatial split, to measure generalisation to unseen regions
- [ ] Ridge and Lasso — regularisation and the role of scaling
- [ ] Decision tree and random forest — non-linear location effects
- [ ] Gradient boosting
- [ ] Summary dashboard across all models

## References

- Pace, R. K. & Barry, R. (1997). Sparse Spatial Autoregressions. *Statistics &
  Probability Letters*, 33(3), 291–297.
- [scikit-learn — California Housing dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
- [scikit-learn — common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html)

## License

Code released under the [MIT License](LICENSE). The dataset is not covered by it;
see [Dataset](#dataset) for its source and attribution.
