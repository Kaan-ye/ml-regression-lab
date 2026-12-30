| Model | Leaves | Train accuracy | Test accuracy | Recall | ROC AUC | Log loss |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (nobody defaults) | n/a | 0.655 | 0.655 | 0.000 | 0.500 | 0.644 |
| Logistic regression | n/a | 0.742 | 0.744 | 0.463 | 0.787 | 0.527 |
| Full tree | 380 | 1.000 | 0.716 | 0.632 | 0.696 | 10.244 |
| Pruned tree | 5 | 0.815 | 0.833 | 0.725 | 0.859 | 0.421 |
| True rules | 5 | 0.815 | 0.834 | 0.730 | 0.861 | 0.416 |
