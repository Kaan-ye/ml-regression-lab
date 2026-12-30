# Machine Learning to Scratch

Twenty-two machine learning algorithms, explained and tested with **scikit-learn** on
**synthetic data generated in this repository**. No external datasets are used.

Because the process behind each dataset is known, every model is compared with more than a
score: with the true coefficients, the true groups or the best result anyone could reach.

| Group | Algorithms |
|---|---|
| [Regression](#regression) | Linear · Polynomial · Ridge · Lasso · Elastic Net |
| [Classification](#classification) | Logistic Regression · K-Nearest Neighbours · Naive Bayes · Support Vector Machine |
| [Trees and ensembles](#trees-and-ensembles) | Decision Tree · Random Forest · AdaBoost · Gradient Boosting |
| [Clustering](#clustering) | K-Means · Hierarchical · DBSCAN · Gaussian Mixture |
| [Dimensionality reduction](#dimensionality-reduction) | PCA · LDA · t-SNE |
| [Neural networks](#neural-networks) | Perceptron · Multi-Layer Perceptron |

Most notebooks follow the same path: the question, the idea in one formula, the data, the
model, a check on new data, and a case in which the method fails.

## See it as web pages

Open [docs/index.html](docs/index.html) in a browser after cloning. It leads to one page for
[the generated data](docs/data.html) and one per group:
[regression](docs/regression.html) · [classification](docs/classification.html) ·
[trees](docs/trees.html) · [clustering](docs/clustering.html) ·
[dimensionality reduction](docs/dimensions.html) · [neural networks](docs/neural.html).
Each algorithm has its idea, figures, results, what I learned and where it fails. Five sliders
show how a setting changes the result, and three animations show gradient descent, K-Means and the
perceptron learning step by step. To publish the pages, choose the `docs` folder under
*Settings → Pages* on GitHub.

![Six of the generated datasets](reports/data/overview.png)

## Results at a glance

Classifiers and regressors are scored on data not used for training. Clustering and maps have
no target, so they are compared with the hidden groups.

| Algorithm | Task | Measure | Simple reference | Model | Best possible |
|---|---|---|---:|---:|---:|
| Linear regression | House prices | R² | 0.00 (mean) | 0.64 | |
| Polynomial, with season | CO₂ forecast | RMSE, lower is better | 4.12 (straight line) | 0.63 | |
| Elastic Net | Factory sensors | RMSE, lower is better | 3.96 (no penalty) | 3.25 | |
| Logistic regression | Customer churn | ROC AUC | 0.50 | 0.78 | 0.78 |
| K-nearest neighbours | Plant species | Accuracy | 0.69 (logistic) | 0.82 | 0.84 |
| Naive Bayes | Spam | Accuracy | 0.70 (no spam) | 0.88 | 0.88 |
| Support vector machine | Part inspection | Accuracy | 0.64 (linear) | 0.92 | 0.93 |
| Decision tree | Loans | Accuracy | 0.74 (logistic) | 0.83 | 0.83 |
| Random forest | Machine failure | ROC AUC | 0.74 (single tree) | 0.83 | 0.88 |
| AdaBoost | Machine failure | ROC AUC | 0.74 (single tree) | 0.83 | 0.88 |
| Gradient boosting | Bike rentals | RMSE, lower is better | 49.6 (linear) | 16.2 | 14.0 |
| K-Means | Customer segments | ARI | 0.23 (unscaled) | 0.97 | |
| Hierarchical (Ward) | Leaf species | ARI | 0.60 (single linkage) | 1.00 | 1.00 |
| DBSCAN | Delivery areas | ARI | 0.29 (K-Means) | 0.94 | |
| Gaussian mixture | Crystal types | ARI | 0.34 (K-Means) | 0.87 | 0.88 |
| LDA, two components | Grain varieties | Accuracy | 0.60 (PCA) | 0.88 | 0.89 |
| t-SNE | Sound map | KNN accuracy on the map | 0.75 (PCA) | 1.00 | |
| Perceptron (mean of 20 orders) | Fruit sorting | Accuracy | | 0.99 | 1.00 |
| Multi-layer perceptron | Digit images | Accuracy | 0.70 (logistic) | 0.93 | |

ARI is the adjusted Rand index: 1 means identical groups, about 0 means chance. The remaining
three algorithms are judged differently: **Ridge** and **Lasso** match linear regression on the
housing data and show their strength on the sensors, and **PCA** finds the three hidden abilities
behind twelve test scores. Not every method wins: on the digit images, an RBF SVM (0.96) and KNN
(0.97) beat the neural network.

## Regression

| Notebook | What it covers |
|---|---|
| [01 · Housing data](notebooks/01_regression/01_housing_data.ipynb) | The generator, data quality, skew, correlation and location |
| [02 · Linear regression](notebooks/01_regression/02_linear_regression.ipynb) | Baseline, one feature, all features, residuals, comparison with the true effects |
| [03 · Gradient descent](notebooks/01_regression/03_gradient_descent.ipynb) | How a linear model is optimised: loss, gradient, learning rate, scaling (NumPy) |
| [04 · Ridge and Lasso](notebooks/01_regression/04_ridge_and_lasso.ipynb) | L2 and L1 penalties, nested cross-validation, coefficient paths |
| [05 · CO₂ data](notebooks/01_regression/05_co2_data.ipynb) | A simulated monthly series: trend, season and noise |
| [06 · Polynomial regression](notebooks/01_regression/06_polynomial_regression.ipynb) | Degree selection, overfitting, time-ordered validation |
| [07 · Seasonality and regularisation](notebooks/01_regression/07_seasonality_and_regularization.ipynb) | Annual sine and cosine features with Ridge and Lasso |
| [08 · Polynomial evaluation](notebooks/01_regression/08_polynomial_evaluation.ipynb) | Five-year holdout and limits |
| [09 · Elastic Net](notebooks/01_regression/09_elastic_net.ipynb) | Groups of correlated features, L1 and L2 combined, repeated simulations |

![Holdout predictions](reports/polynomial/figures/05_test_predictions.png)

<details>
<summary>Housing results</summary>

<!-- HOUSING:START -->
<!-- Generated by scripts/run_housing.py — do not edit by hand. -->
| Model | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|---|
| Baseline (mean) | 0.742 ± 0.026 | 0.945 ± 0.031 | -0.001 | 0.758 | 0.952 | -0.001 |
| Simple linear (median_income) | 0.480 ± 0.014 | 0.611 ± 0.013 | 0.582 | 0.468 | 0.593 | 0.612 |
| Multiple linear (8 features) | 0.470 ± 0.012 | 0.600 ± 0.012 | 0.597 | 0.456 | 0.575 | 0.635 |
| Ridge | 0.470 ± 0.013 | 0.600 ± 0.012 | 0.596 | 0.456 | 0.575 | 0.635 |
| Lasso | 0.471 ± 0.012 | 0.600 ± 0.012 | 0.596 | 0.456 | 0.575 | 0.635 |

Errors are in $100,000s; ± is the standard deviation across CV folds.
<!-- HOUSING:END -->

Ridge and Lasso change almost nothing here, because 4,800 training rows are plenty for eight
coefficients. The largest missing signal is distance to the city centres, which a straight line
cannot represent.

</details>

<details>
<summary>CO₂ results</summary>

<!-- POLYNOMIAL:START -->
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
<!-- POLYNOMIAL:END -->

Errors are in simulated ppm. The model is selected by cross-validation on 2000 to 2019, never by
the 2020 to 2024 test score.

</details>

<details>
<summary>Elastic Net results</summary>

<!-- ELASTIC:START -->
| Model | Test RMSE | Test R² | Relevant kept (of 15) | Irrelevant kept (of 35) | Coefficient RMSE |
|---|---:|---:|---:|---:|---:|
| OLS | 3.964 ± 0.230 | 0.593 | 15.0 | 35.0 | 0.858 ± 0.150 |
| Ridge | 3.334 ± 0.087 | 0.713 | 15.0 | 35.0 | 0.177 ± 0.024 |
| Lasso | 3.241 ± 0.086 | 0.729 | 9.3 | 7.5 | 0.346 ± 0.058 |
| Elastic Net | 3.249 ± 0.112 | 0.727 | 13.7 | 13.2 | 0.198 ± 0.086 |
<!-- ELASTIC:END -->

Averages over 20 simulated training sets of 120 rows; 15 of the 50 features truly matter. Elastic
Net predicts about as well as Lasso, but keeps more of the features that matter. The price is that
it also keeps more irrelevant ones.

</details>

## Classification

| Notebook | What it covers |
|---|---|
| [01 · Logistic regression](notebooks/02_classification/01_logistic_regression.ipynb) | Log-odds, log loss, odds ratios, confusion matrix, ROC, calibration, choosing a threshold |
| [02 · K-nearest neighbours](notebooks/02_classification/02_k_nearest_neighbours.ipynb) | Curved borders, choosing k, feature scaling, irrelevant features |
| [03 · Naive Bayes](notebooks/02_classification/03_naive_bayes.ipynb) | Bayes' rule on text, smoothing, small samples, overconfident probabilities |
| [04 · Support vector machine](notebooks/02_classification/04_support_vector_machine.ipynb) | Margin, support vectors, the kernel trick, tuning C and gamma |

![Decision regions of the SVM](reports/svm/figures/03_regions.png)

<details>
<summary>Churn results</summary>

<!-- LOGISTIC:START -->
| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC AUC | Log loss | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (nobody leaves) | 0.50 | 0.784 | n/a | 0.000 | 0.000 | 0.500 | 0.522 | 1.080 |
| Logistic regression | 0.50 | 0.808 | 0.628 | 0.273 | 0.381 | 0.776 | 0.435 | 0.820 |
| Logistic regression | 0.16 | 0.600 | 0.331 | 0.833 | 0.474 | 0.776 | 0.435 | 0.544 |
| True probability | 0.50 | 0.803 | 0.596 | 0.273 | 0.375 | 0.779 | 0.432 | 0.825 |
| True probability | 0.16 | 0.595 | 0.328 | 0.833 | 0.471 | 0.779 | 0.432 | 0.549 |
<!-- LOGISTIC:END -->

*True probability* scores the generator's own probabilities, so the remaining error is randomness.
Cost counts 5 for a missed customer and 1 for a false alarm.

</details>

<details>
<summary>K-nearest neighbours results</summary>

<!-- KNN:START -->
| Model | Test accuracy | Macro F1 |
|---|---:|---:|
| Baseline (most common species) | 0.381 | 0.184 |
| Logistic regression | 0.692 | 0.654 |
| KNN, unscaled features | 0.734 | 0.727 |
| KNN, scaled features | 0.824 | 0.816 |
| Best possible rule | 0.840 | 0.832 |
<!-- KNN:END -->

Without scaling, rainfall in millimetres dominates the distance and accuracy drops.

</details>

<details>
<summary>Naive Bayes results</summary>

<!-- NAIVE_BAYES:START -->
| Data | Model | Accuracy | Precision | Recall | ROC AUC | Log loss |
|---|---|---:|---:|---:|---:|---:|
| Independent words | Baseline (nothing is spam) | 0.702 | n/a | 0.000 | 0.500 | 0.609 |
| Independent words | Naive Bayes | 0.876 | 0.808 | 0.766 | 0.934 | 0.293 |
| Independent words | Logistic regression | 0.874 | 0.817 | 0.741 | 0.932 | 0.300 |
| Independent words | Exact probability | 0.879 | 0.790 | 0.808 | 0.936 | 0.284 |
| Repeated words | Baseline (nothing is spam) | 0.702 | n/a | 0.000 | 0.500 | 0.609 |
| Repeated words | Naive Bayes | 0.817 | 0.675 | 0.746 | 0.882 | 0.711 |
| Repeated words | Logistic regression | 0.819 | 0.755 | 0.581 | 0.875 | 0.395 |
<!-- NAIVE_BAYES:END -->

When words repeat, Naive Bayes counts the same evidence several times and its probabilities become
worse than those of the baseline (log loss).

</details>

<details>
<summary>Support vector machine results</summary>

<!-- SVM:START -->
| Model | Test accuracy | Macro F1 | Support vectors (of 800) |
|---|---:|---:|---:|
| Baseline (most common result) | 0.635 | 0.388 | n/a |
| Linear SVM | 0.635 | 0.388 | 613 |
| Polynomial SVM (degree 2) | 0.797 | 0.788 | 452 |
| RBF SVM | 0.921 | 0.915 | 144 |
| Best possible rule | 0.930 | 0.925 | n/a |
<!-- SVM:END -->

Accepted parts lie in a banana-shaped region that no straight border can describe.

</details>

## Trees and ensembles

| Notebook | What it covers |
|---|---|
| [01 · Decision tree](notebooks/03_trees/01_decision_tree.ipynb) | Splits and impurity, overfitting, pruning, importance, instability |
| [02 · Random forest](notebooks/03_trees/02_random_forest.ipynb) | Bootstrap, random features, out-of-bag score, permutation importance |
| [03 · AdaBoost](notebooks/03_trees/03_adaboost.ipynb) | Row weights, stumps, interactions, wrong labels |
| [04 · Gradient boosting](notebooks/03_trees/04_gradient_boosting.ipynb) | Fitting residuals, learning rate, early stopping |

![First steps of gradient boosting](reports/gradient_boosting/figures/01_first_steps.png)

<details>
<summary>Decision tree results</summary>

<!-- DECISION_TREE:START -->
| Model | Leaves | Train accuracy | Test accuracy | Recall | ROC AUC | Log loss |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (nobody defaults) | n/a | 0.655 | 0.655 | 0.000 | 0.500 | 0.644 |
| Logistic regression | n/a | 0.742 | 0.744 | 0.463 | 0.787 | 0.527 |
| Full tree | 380 | 1.000 | 0.716 | 0.632 | 0.696 | 10.244 |
| Pruned tree | 5 | 0.815 | 0.833 | 0.725 | 0.859 | 0.421 |
| True rules | 5 | 0.815 | 0.834 | 0.730 | 0.861 | 0.416 |
<!-- DECISION_TREE:END -->

The full tree memorises the training data. The pruned tree finds the same five rules that generated
the loans.

</details>

More results: [random forest](reports/random_forest/RESULTS.md) ·
[AdaBoost](reports/adaboost/RESULTS.md) ·
[gradient boosting](reports/gradient_boosting/RESULTS.md)

## Clustering

| Notebook | What it covers |
|---|---|
| [01 · K-Means](notebooks/04_clustering/01_k_means.ipynb) | Two steps, scaling, choosing k, the influence of the start |
| [02 · Hierarchical clustering](notebooks/04_clustering/02_hierarchical_clustering.ipynb) | Dendrogram, four linkage rules, groups inside groups |
| [03 · DBSCAN](notebooks/04_clustering/03_dbscan.ipynb) | Density, curved clusters, noise, choosing the radius |
| [04 · Gaussian mixture](notebooks/04_clustering/04_gaussian_mixture.ipynb) | EM, tilted clusters, BIC, membership probabilities |

![Three methods on the same map](reports/dbscan/figures/02_maps.png)

More results: [K-Means](reports/kmeans/RESULTS.md) ·
[hierarchical](reports/hierarchical/RESULTS.md) · [DBSCAN](reports/dbscan/RESULTS.md) ·
[Gaussian mixture](reports/gaussian_mixture/RESULTS.md)

## Dimensionality reduction

| Notebook | What it covers |
|---|---|
| [01 · PCA](notebooks/05_dimensionality_reduction/01_pca.ipynb) | Eigenvalues, number of components, loadings, scaling |
| [02 · LDA](notebooks/05_dimensionality_reduction/02_lda.ipynb) | Directions that separate classes, comparison with PCA, overfitted plots |
| [03 · t-SNE](notebooks/05_dimensionality_reduction/03_tsne.ipynb) | Neighbour maps, perplexity, what distances on the map do not mean |

![PCA and t-SNE maps](reports/tsne/figures/01_maps.png)

More results: [PCA](reports/pca/RESULTS.md) · [LDA](reports/lda/RESULTS.md) ·
[t-SNE](reports/tsne/RESULTS.md)

## Neural networks

| Notebook | What it covers |
|---|---|
| [01 · Perceptron](notebooks/06_neural_networks/01_perceptron.ipynb) | The learning rule, convergence, XOR |
| [02 · Multi-layer perceptron](notebooks/06_neural_networks/02_multi_layer_perceptron.ipynb) | Backpropagation, learning rate, digit images, moving digits |

![Perceptron and hidden layer on XOR](reports/perceptron/figures/03_xor.png)

More results: [perceptron](reports/perceptron/RESULTS.md) · [MLP](reports/mlp/RESULTS.md)

## Run it

```bash
python -m venv .venv             # Python 3.12 or later
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,notebooks]"

python scripts/run_all.py            # rebuild all data, tables, figures and pages
python scripts/execute_notebooks.py  # run every notebook
pytest
```

Each study can also be run alone, for example `python scripts/run_clustering.py`. Afterwards
`python scripts/build_site.py` updates the pages.

## Structure

| Path | Contents |
|---|---|
| `src/mllab/datasets/` | Synthetic data generators |
| `src/mllab/regression/`, `classification/`, `trees/` | Supervised models and their figures |
| `src/mllab/clustering/`, `decomposition/`, `neural/` | Clustering, dimensionality reduction and neural networks |
| `src/mllab/evaluation.py`, `plots.py`, `reporting.py` | Shared metrics, figure style and report writing |
| `src/mllab/site/` | Texts, sliders and layout of the web pages |
| `docs/*.html` | The generated web pages |
| `notebooks/` | Executed lessons, one folder per algorithm group |
| `scripts/` | Rebuild data, reports and notebooks |
| `data/`, `reports/` | Generated datasets, metrics and figures |
| `docs/DATA_CARDS.md` | [How each dataset is generated](docs/DATA_CARDS.md) |
| `tests/` | Tests for generators, models, links and notebooks |

The models come from scikit-learn. A few notebooks also work through the core calculation by
hand in NumPy, such as gradient descent, one AdaBoost round, PCA and backpropagation.

## Limits

Scores describe simulated data only. They are not evidence about real house prices, customers
or the real climate, and models that match the generator have a built-in advantage.

## License

[MIT](LICENSE), covering the code and the generated data.
