# Findings from the delivered run

- Baseline test RMSE: **1.1449**.
- Income-only regression test RMSE: **0.8421**;
  multiple regression: **0.7456**.
- Multiple regression reduces baseline test RMSE by
  **34.9%**.
  Its test R² is **0.5758**. This is a measure of
  explained variation relative to the evaluation mean, not classification accuracy.
- Ridge and Lasso test RMSE: **0.7456** and
  **0.7446**. The holdout gains are very small.
  Multiple OLS has the lowest mean outer-CV RMSE (0.7205),
  so these results do not justify calling Lasso the overall winner.
- Selected Ridge alpha: **1**;
  selected Lasso alpha: **0.001**.
  The selected Lasso retains **8 / 8** coefficients.
  Sparsity is possible, not guaranteed at the best predictive penalty.
- Mean residual in the lowest actual-value quintile is **-0.312**;
  in the highest it is **0.854**. Since residual = actual − predicted,
  the model overpredicts cheaper areas and underpredicts more expensive areas on average.

Errors and residuals use $100,000 units: RMSE 0.7456 corresponds to about $74,560
in historical recorded area-level values, not an estimate of present-day pricing error.
Do not tune further using this holdout. Spatial validation is a separate future experiment.
