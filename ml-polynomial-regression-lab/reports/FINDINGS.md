# Findings

Selected using training-only CV: **Seasonal d=2**. Holdout RMSE: **0.625 ppm**; MAE: **0.467 ppm**.

The data generator deliberately contains a quadratic trend and annual seasonality. A compatible model has a structural advantage; these scores are not evidence of real climate forecasting skill. Compare the degree-error plot: increasing complexity can reduce training error while worsening forward validation. The 24-month CV horizon is shorter than the 60-month holdout horizon. All holdout scores are reported transparently, but they did not select the winner.
