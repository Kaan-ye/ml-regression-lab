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
