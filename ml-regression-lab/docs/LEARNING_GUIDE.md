# Learning guide and task status

## Concepts

| Concept | Meaning | Evidence |
|---|---|---|
| EDA | Inspect data quality and relationships before fitting | Notebook 01 |
| Simple regression | One predictor plus an intercept | Notebook 02 fitted equation |
| Multiple regression | Several predictors, still linear in coefficients | Notebook 02 |
| MSE loss | Mean squared prediction error used for optimisation | Notebook 03 |
| MAE / RMSE | Evaluation errors in the target's units | Notebook 02 |
| R² | Improvement relative to predicting the evaluation-set mean; may be negative | Notebook 02 |
| Gradient descent | Repeated parameter updates opposite the gradient | Notebook 03 |
| Scaling | Training mean/std applied consistently to later rows | Notebooks 03–04 |
| Ridge | L2 coefficient penalty | Notebook 04 |
| Lasso | L1 coefficient penalty, potentially sparse coefficients | Notebook 04 |
| Cross-validation | Repeat fit/evaluation within the training data | Notebooks 02–04 |
| Data leakage | Held-out information affects fitting or model selection | Prevented by pipelines and nested CV |

For MSE, $L=\frac1n\sum(\hat y-y)^2$, the gradients are
$\nabla_wL=\frac2nX^T(\hat y-y)$ and
$\partial L/\partial b=\frac2n\sum(\hat y-y)$.
Update $w\leftarrow w-\eta\nabla_wL$ and likewise for $b$.
MAE is less sensitive to large errors than MSE/RMSE. Optimising MSE and RMSE
has the same minimiser because square root is monotonic.

## Completed deliverables

- [x] Restore consistent project layout and readable English documentation.
- [x] Execute and save outputs for all four notebooks.
- [x] EDA: quality checks, histograms, correlations and geographic scatter.
- [x] Baseline, simple regression and multiple regression.
- [x] Loss formulas, manual gradient update, learning-rate and scaling experiments.
- [x] Compare NumPy gradient descent with least squares and scikit-learn.
- [x] Ridge/Lasso pipelines, alpha selection and nested validation.
- [x] Coefficient comparison and Lasso regularisation path.
- [x] Actual result tables, residual analysis and browser-readable exports.

## Optional exercises with checkpoints

1. **Change the learning rate.** Predict whether loss falls or diverges, then
   compare to notebook 03. A large step can increase the loss.
2. **Increase Lasso alpha.** Inspect the coefficient path. Stronger penalties
   generally produce more zero coefficients; this can also cause underfitting.
3. **Compare MAE and RMSE rankings.** They can disagree because RMSE weights
   large misses more heavily. Quote both instead of claiming a universal winner.
4. **Design a spatial holdout.** Separate geographic groups before EDA and
   use grouped inner and outer folds. This remains a future extension.

Optional exercises do not need to be completed to run the delivered project.
