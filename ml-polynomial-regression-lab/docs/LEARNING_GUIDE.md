# Learning path

1. Inspect the generator and identify trend, annual pattern and random error.
2. Compare degree 1 and 2. Both are linear in unknown coefficients.
3. Read training versus forward-validation RMSE. Explain why degree 8 can fail.
4. Add annual sine/cosine terms and compare validation scores.
5. Inspect how Ridge and Lasso change scaled coefficients.
6. Evaluate the preselected model on 2020–2024 and inspect errors by year.

## Completed scope

- [x] Seeded synthetic CSV and transparent formula.
- [x] Training-only diagnostics and chronological model selection.
- [x] Linear and polynomial degree comparisons.
- [x] MSE explanation, scaling and overfitting plots.
- [x] Seasonal features and Ridge/Lasso comparisons.
- [x] Fixed-origin five-year evaluation and baseline.
- [x] Executed notebooks, HTML exports, reproducible reports and tests.

## Optional experiments

Repeat with several seeds; increase noise; introduce a structural break or changing
seasonal amplitude. Fix the new evaluation protocol before inspecting its holdout.
These are extensions, not unfinished cells. Gradient descent from scratch is covered
by the earlier linear-regression lab; this lab focuses on feature design and time validation.
