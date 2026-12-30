"""Texts of the pages. Every number shown next to them is read from ``reports/``."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Bars:
    """Comparison read from one CSV: a label column, a value column and the rows to show."""

    csv: str
    label: str
    value: str
    measure: str
    rows: dict[str, tuple[str, str]]  # row in the file -> (shown name, role: ref / model / best)
    lower_is_better: bool = False
    where: tuple[str, str] | None = None


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    data: str
    question: str
    idea: str
    learned: tuple[str, ...]
    limit: str
    notebook: str
    figures: tuple[tuple[str, str], ...]
    bars: Bars | None = None
    table: str | None = None
    demo: str | None = None


@dataclass(frozen=True)
class Group:
    key: str
    name: str
    lead: str
    models: tuple[Model, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Dataset:
    key: str
    name: str
    row: str
    recipe: str
    used_by: tuple[tuple[str, str], ...]  # (page, model key)


REGRESSION = Group("regression", "Regression", "Predicting a number: house values, CO₂ and product strength.", (
    Model(
        "linear", "Linear regression", "housing",
        "How much of a house price can a weighted sum of a neighbourhood's features explain?",
        "Every feature gets one weight. The weights are chosen so that the squared errors are as small as "
        "possible. I also wrote this model myself in NumPy with gradient descent and compared it with the exact solution.",
        ("Income alone explains most of what the full model explains.",
         "Gradient descent reaches the exact solution, but only with a suitable learning rate and scaled features.",
         "Residuals that form a pattern are information the model failed to use."),
        "A model that is linear in the raw coordinates misses almost all of the effect of the two city centres.",
        "01_regression/02_linear_regression.ipynb",
        (("housing/01_target_distribution", "House values are cut off at 5.0, which creates the bar at the right edge."),
         ("housing/02_simple_regression", "One feature, one line: the value rises with income, and so does the spread."),
         ("housing/03_actual_vs_predicted", "On the orange line a prediction would be perfect. Expensive areas are predicted too low."),
         ("housing/04_residuals", "The mean error per bin stays near zero, except for the cheapest predictions."),
         ("housing/05_model_comparison", "The step from the mean to one feature is large, every later step is small."),
         ("housing/06_coefficients", "Effect of each feature when it rises by one standard deviation."),
         ("housing/07_gd_loss_curves", "My gradient descent: a small step is slow, and without scaling it hardly moves.")),
        Bars("housing/metrics.csv", "model", "test_r2", "R² on test data", {
            "baseline_mean": ("Predict the mean", "ref"), "simple_linear": ("Income only", "ref"),
            "multiple_linear": ("All eight features", "model")}),
        "housing", "descent",
    ),
    Model(
        "polynomial", "Polynomial regression", "co2",
        "Which curve continues five years into the future without running away?",
        "Powers of time become extra features, so a linear model can draw a curve. Sine and cosine terms add the yearly cycle.",
        ("A higher degree always fits the past better and can be useless for the future.",
         "Time series need validation in time order, never shuffled folds.",
         "Describing the season with two extra features helps more than any higher degree."),
        "The generator contains a quadratic trend and a yearly cycle, so the selected model has the right shape by design.",
        "01_regression/06_polynomial_regression.ipynb",
        (("polynomial/01_series", "The last five years were kept aside until the end."),
         ("polynomial/02_components", "What the generator added up: trend, season and noise."),
         ("polynomial/03_cv_splits", "Each validation window lies after the data used for training."),
         ("polynomial/04_degree_errors", "Training error keeps falling while the error on later months explodes."),
         ("polynomial/05_test_predictions", "Only the model with a season follows the yearly waves."),
         ("polynomial/06_residuals", "The remaining errors look like noise, without a clear pattern.")),
        Bars("polynomial/test_metrics.csv", "model", "rmse", "RMSE on the last five years, in ppm", {
            "Polynomial d=1": ("Straight line", "ref"), "Polynomial d=2": ("Degree 2", "ref"),
            "Polynomial d=5": ("Degree 5", "ref"), "Seasonal d=2": ("Degree 2 with season", "model")}, True),
        "polynomial", "poly",
    ),
    Model(
        "ridge", "Ridge", "sensors",
        "What happens when large weights are punished?",
        "Ridge adds the squared weights to the error. All weights shrink, none becomes exactly zero.",
        ("With 4,800 rows and eight features the penalty changes almost nothing.",
         "With 120 rows and 50 features it lowers the error clearly.",
         "Of the four models it estimates the true sensor weights best."),
        "Ridge keeps every feature, so it never gives a shorter list of the ones that matter.",
        "01_regression/04_ridge_and_lasso.ipynb",
        (("ridge_lasso/01_alpha", "On the housing data the error stays flat until the penalty becomes very strong."),
         ("ridge_lasso/02_coefficients", "The housing weights of all three models are nearly identical.")),
        Bars("elastic_net/repeated_runs.csv", "model", "rmse", "Mean RMSE over 20 simulated factories", {
            "OLS": ("No penalty", "ref"), "Ridge": ("Ridge", "model")}, True),
        "ridge_lasso",
    ),
    Model(
        "lasso", "Lasso", "sensors",
        "Can a model pick the important features by itself?",
        "Lasso adds the absolute weights to the error. This pushes some weights to exactly zero.",
        ("It drops most of the irrelevant sensors without being told which they are.",
         "The order in which weights reach zero shows what the model can do without.",
         "Among near copies it keeps some and drops the others almost by chance."),
        "A dropped sensor is not proof that the sensor is irrelevant: a near copy may have taken its place.",
        "01_regression/04_ridge_and_lasso.ipynb",
        (("ridge_lasso/03_lasso_path", "Housing data: from left to right the penalty grows and features leave. Income stays longest."),
         ("elastic_net/01_coefficients", "Sensor data: the orange steps are the true weights, the bars are the estimates.")),
        Bars("elastic_net/repeated_runs.csv", "model", "rmse", "Mean RMSE over 20 simulated factories", {
            "OLS": ("No penalty", "ref"), "Lasso": ("Lasso", "model")}, True),
        "ridge_lasso",
    ),
    Model(
        "elastic-net", "Elastic Net", "sensors",
        "What if the important features come in groups of near copies?",
        "It mixes both penalties: Lasso removes features, Ridge lets near copies share the weight.",
        ("It keeps far more of the sensors that matter than Lasso does.",
         "Its error is practically the same as that of Lasso, so it is not better by default.",
         "One lucky dataset proves little. I repeated the experiment 20 times."),
        "It also keeps more irrelevant channels than Lasso and has a second setting to tune.",
        "01_regression/09_elastic_net.ipynb",
        (("elastic_net/02_paths", "Sensors of one colour separate under Lasso and move together under Elastic Net."),
         ("elastic_net/03_repeated_runs", "Each point is one simulated factory. Without a penalty the results scatter widely.")),
        Bars("elastic_net/repeated_runs.csv", "model", "rmse", "Mean RMSE over 20 simulated factories", {
            "OLS": ("No penalty", "ref"), "Lasso": ("Lasso", "ref"), "Elastic Net": ("Elastic Net", "model")}, True),
        "elastic_net",
    ),
))

CLASSIFICATION = Group("classification", "Classification", "Predicting a category: churn, plant species, spam and quality.", (
    Model(
        "logistic", "Logistic regression", "churn",
        "Which customers of a subscription service are likely to leave?",
        "A weighted sum is turned into a probability between 0 and 1. A separate threshold turns the probability into a decision.",
        ("The threshold is a business decision. If a missed customer costs five times a false alarm, 0.16 beats 0.50.",
         "Accuracy hides the errors that matter when one class is rare.",
         "The model reaches nearly the best possible score because the data really are linear in the log-odds."),
        "Curved borders need extra features or a different model.",
        "02_classification/01_logistic_regression.ipynb",
        (("logistic_regression/01_threshold_cost", "Average cost for every threshold, measured on training data."),
         ("logistic_regression/02_confusion", "The lower threshold finds many more leaving customers and raises more false alarms."),
         ("logistic_regression/03_ranking_curves", "The model ranks customers almost as well as the true probabilities."),
         ("logistic_regression/04_calibration", "Close to the diagonal: a predicted 30% really means about 30%.")),
        Bars("logistic_regression/metrics.csv", "model", "roc_auc", "ROC AUC on test data", {
            "Baseline (nobody leaves)": ("Nobody leaves", "ref"), "Logistic regression": ("Logistic regression", "model"),
            "True probability": ("Best possible", "best")}),
        "logistic_regression", "threshold",
    ),
    Model(
        "knn", "K-nearest neighbours", "habitats",
        "Which plant species lives in this climate?",
        "Look at the k most similar known plants and let them vote.",
        ("It follows curved borders without being told their shape.",
         "Small k memorises single points, large k blurs the map. Cross-validation finds the middle.",
         "Without scaling, rainfall in millimetres drowns out temperature."),
        "Every irrelevant feature hides the real neighbours: with 20 of them KNN falls behind a straight line.",
        "02_classification/02_k_nearest_neighbours.ipynb",
        (("knn/01_data", "1,200 observed plants from three invented species."),
         ("knn/02_neighbours", "Training accuracy starts perfect and means nothing. The validation curve peaks at k = 21."),
         ("knn/03_regions", "From memorising to blurring, next to the best possible rule."),
         ("knn/04_irrelevant_features", "Accuracy falls quickly as columns of pure noise are added.")),
        Bars("knn/metrics.csv", "model", "accuracy", "Accuracy on 5,000 new plants", {
            "Logistic regression": ("Logistic regression", "ref"), "KNN, unscaled features": ("KNN without scaling", "ref"),
            "KNN, scaled features": ("KNN with scaling", "model"), "Best possible rule": ("Best possible", "best")}),
        "knn", "knn",
    ),
    Model(
        "naive-bayes", "Naive Bayes", "messages",
        "Is a message spam, judging only by its words?",
        "Every word counts as separate evidence for or against spam, and the evidence is added up.",
        ("The evidence of each word can be read directly.",
         "It learns faster than logistic regression when there are few messages.",
         "Its class is often right even when its assumption is wrong."),
        "When words repeat, it counts the same evidence several times and becomes far too sure of itself.",
        "02_classification/03_naive_bayes.ipynb",
        (("naive_bayes/01_word_evidence", "Learned evidence per word. The black dots are the values used by the generator."),
         ("naive_bayes/02_learning_curve", "With 50 messages Naive Bayes is clearly ahead. With 2,000 both are equal."),
         ("naive_bayes/03_calibration", "Independent words give honest probabilities, repeated words do not.")),
        Bars("naive_bayes/metrics.csv", "model", "accuracy", "Accuracy on new messages", {
            "Baseline (nothing is spam)": ("Nothing is spam", "ref"), "Logistic regression": ("Logistic regression", "ref"),
            "Naive Bayes": ("Naive Bayes", "model"), "Exact probability": ("Best possible", "best")},
            where=("data", "Independent words")),
        "naive_bayes",
    ),
    Model(
        "svm", "Support vector machine", "inspection",
        "Does a machined part pass inspection, given two measured errors?",
        "It looks for the border with the widest margin. A kernel lets that border bend.",
        ("Only the points at the edge, the support vectors, decide where the border is.",
         "The right kernel matters more than fine tuning: the linear version is no better than guessing.",
         "C and gamma have to be tuned together."),
        "It returns a score and not a probability, and training becomes slow with many rows.",
        "02_classification/04_support_vector_machine.ipynb",
        (("svm/01_margins", "A soft margin uses many support vectors (circled), a hard one only a few."),
         ("svm/02_grid", "Good settings form a diagonal region, so one setting cannot be judged alone."),
         ("svm/03_regions", "The RBF kernel finds the banana. With a very large gamma its edge becomes ragged.")),
        Bars("svm/metrics.csv", "model", "accuracy", "Accuracy on new parts", {
            "Linear SVM": ("Linear kernel", "ref"), "Polynomial SVM (degree 2)": ("Polynomial kernel", "ref"),
            "RBF SVM": ("RBF kernel", "model"), "Best possible rule": ("Best possible", "best")}),
        "svm",
    ),
))

TREES = Group("trees", "Trees and ensembles", "Rules that can be read, and what happens when many trees work together.", (
    Model(
        "decision-tree", "Decision tree", "loans",
        "Can a model find the rules that decide whether a loan is repaid?",
        "The data are split again and again by the question that separates the classes best.",
        ("The pruned tree finds the same five rules that I used to generate the loans.",
         "Without limits a tree memorises noise: 380 leaves and a perfect training score.",
         "Importance from an overfitted tree is misleading. I checked it on new data."),
        "Splits are parallel to the axes, so a diagonal or smooth border needs many steps.",
        "03_trees/01_decision_tree.ipynb",
        (("decision_tree/01_tree", "The whole model fits on one screen and can be checked by a person."),
         ("decision_tree/02_depth", "After depth 3 the tree only learns the training data by heart."),
         ("decision_tree/03_importance", "The full tree gives weight to age and loan amount, which have no influence at all.")),
        Bars("decision_tree/metrics.csv", "model", "accuracy", "Accuracy on new loans", {
            "Logistic regression": ("Logistic regression", "ref"), "Full tree": ("Full tree", "ref"),
            "Pruned tree": ("Pruned tree", "model"), "True rules": ("Best possible", "best")}),
        "decision_tree",
    ),
    Model(
        "random-forest", "Random forest", "machines",
        "Which machines will fail soon?",
        "Many deep trees see different rows and different features. Their average is the answer.",
        ("Averaging different trees removes much of the instability of a single one.",
         "Limiting the features per split makes the trees less alike, and that is why it helps.",
         "Permutation importance on new data exposes the four noise channels."),
        "It can no longer be read like a single tree.",
        "03_trees/02_random_forest.ipynb",
        (("random_forest/01_forest_size", "Accuracy rises until about 100 trees. More trees only cost time."),
         ("random_forest/02_max_features", "Fewer candidate features make the trees less alike. Two work best here."),
         ("random_forest/03_importance", "Orange gives noise channels credit, blue does not.")),
        Bars("random_forest/metrics.csv", "model", "roc_auc", "ROC AUC on new machines", {
            "Logistic regression": ("Logistic regression", "ref"), "Single tree (pruned)": ("Single tree", "ref"),
            "Random forest": ("Random forest", "model"), "True probability": ("Best possible", "best")}),
        "random_forest",
    ),
    Model(
        "adaboost", "AdaBoost", "machines",
        "Can many weak models become one strong model?",
        "Trees are grown one after another. Each new one pays more attention to the rows that were wrong so far.",
        ("The depth of the trees decides which combinations of features the model can see.",
         "Good ranking does not mean good probabilities: its log loss is worse than that of a single tree.",
         "It is often called sensitive to wrong labels. In my experiment it was not more sensitive than the forest."),
        "Single-split trees can never represent an effect such as load and speed together.",
        "03_trees/03_adaboost.ipynb",
        (("adaboost/01_rounds", "Depth 2 can combine two features and clearly beats single splits."),
         ("adaboost/02_label_noise", "I flipped a share of the training labels. Both methods lose about equally.")),
        Bars("adaboost/metrics.csv", "model", "roc_auc", "ROC AUC on new machines", {
            "Single tree (pruned)": ("Single tree", "ref"), "AdaBoost, depth 1": ("AdaBoost, depth 1", "ref"),
            "AdaBoost, depth 2": ("AdaBoost, depth 2", "model"), "True probability": ("Best possible", "best")}),
        "adaboost",
    ),
    Model(
        "gradient-boosting", "Gradient boosting", "bikes",
        "How many bikes will be rented in a given hour?",
        "Each small tree is fitted to the errors that are left after all the trees before it.",
        ("It found the different patterns of working days and weekends without being told.",
         "Many small steps beat a few large ones.",
         "The number of trees has to be limited, for example by early stopping."),
        "Like all tree models it cannot predict beyond the range of the training data.",
        "03_trees/04_gradient_boosting.ipynb",
        (("gradient_boosting/01_first_steps", "From one rough step to the full daily pattern."),
         ("gradient_boosting/02_learning_rate", "A rate of 1.0 is fast and gets worse again. 0.01 is still not finished after 400 trees."),
         ("gradient_boosting/03_hourly_profile", "Learned pattern against the formula in the generator.")),
        Bars("gradient_boosting/metrics.csv", "model", "rmse", "RMSE in rentals per hour", {
            "Linear regression": ("Linear regression", "ref"), "Single tree (tuned)": ("Single tree", "ref"),
            "Random forest": ("Random forest", "ref"), "Gradient boosting": ("Gradient boosting", "model"),
            "True mean": ("Best possible", "best")}, True),
        "gradient_boosting", "boosting",
    ),
))

CLUSTERING = Group("clustering", "Clustering", "Finding groups when nobody has labelled the data.", (
    Model(
        "k-means", "K-Means", "customers",
        "Which kinds of customers does a shop have?",
        "Assign every point to the closest centre, move each centre to the middle of its points, and repeat.",
        ("Scaling decides everything here. Without it the agreement with the true groups falls from 0.97 to 0.23.",
         "The elbow and the silhouette both point to four groups, which is the true number.",
         "A single unlucky start can end in a bad solution, so I keep the best of ten."),
        "It assumes round groups of similar size and always returns k clusters, even when there are none.",
        "04_clustering/01_k_means.ipynb",
        (("kmeans/01_rounds", "The centres (black) start badly and settle within a few rounds."),
         ("kmeans/02_choose_k", "Two guides for choosing k that never look at the true groups.")),
        Bars("kmeans/metrics.csv", "method", "ari", "Agreement with the hidden groups (ARI)", {
            "K-Means, k = 4, unscaled": ("Without scaling", "ref"), "K-Means, k = 4, scaled": ("With scaling", "model")}),
        "kmeans", "kmeans",
    ),
    Model(
        "hierarchical", "Hierarchical clustering", "leaves",
        "Can leaves be sorted into species and also into families of species?",
        "Every leaf starts alone. The two closest groups merge again and again until one is left.",
        ("One calculation shows groups at every level, and k can be chosen afterwards.",
         "The linkage rule is a real decision: Ward finds all seven species, single linkage does not.",
         "Long vertical lines in the tree mean clearly separated groups."),
        "A merge is never undone, and all pairwise distances are needed, so it suits small datasets.",
        "04_clustering/02_hierarchical_clustering.ipynb",
        (("hierarchical/01_dendrogram", "Cutting at the upper line gives three families, at the lower line seven species."),
         ("hierarchical/02_linkages", "All rules find the families. The species separate good rules from bad ones.")),
        Bars("hierarchical/metrics.csv", "linkage", "ari_species", "Agreement with the seven species (ARI)", {
            "single": ("Single linkage", "ref"), "complete": ("Complete linkage", "ref"),
            "average": ("Average linkage", "ref"), "ward": ("Ward linkage", "model")}),
        "hierarchical",
    ),
    Model(
        "dbscan", "DBSCAN", "deliveries",
        "Where are the dense delivery areas, and which addresses belong to none?",
        "A cluster is a region where points lie close together. Everything outside is called noise.",
        ("It finds a ring, a centre and a river that K-Means cuts into pieces.",
         "It may say that a point belongs to no group.",
         "The number of clusters is a result and not a setting."),
        "The radius needs care, and one radius fails when some groups are much denser than others.",
        "04_clustering/03_dbscan.ipynb",
        (("dbscan/01_distances", "The bend in this curve suggests a radius of about 0.4 km."),
         ("dbscan/02_maps", "The same addresses seen by three methods. Only DBSCAN finds the real shapes.")),
        Bars("dbscan/metrics.csv", "method", "ari", "Agreement with the hidden groups (ARI)", {
            "Single linkage, 3 clusters": ("Single linkage", "ref"), "K-Means, k = 3": ("K-Means", "ref"),
            "DBSCAN, eps = 0.4": ("DBSCAN", "model")}),
        "dbscan", "dbscan",
    ),
    Model(
        "gaussian-mixture", "Gaussian mixture", "crystals",
        "How certain is it that a crystal belongs to one type and not to another?",
        "The data are described as a sum of bell-shaped clouds, each with its own centre, size and tilt.",
        ("It handles tilted and overlapping groups that K-Means splits wrongly.",
         "It returns probabilities, so doubtful crystals can be checked again.",
         "BIC chooses the number and the shape of the clouds together."),
        "The probabilities of doubtful crystals are off by up to about 0.2 here, so they are a guide and not exact.",
        "04_clustering/04_gaussian_mixture.ipynb",
        (("gaussian_mixture/01_bic", "The lowest point is at three clouds with free shape, which is the truth."),
         ("gaussian_mixture/02_components", "K-Means cuts across the tilted clouds, the mixture follows them."),
         ("gaussian_mixture/03_probabilities", "Below the diagonal: the model is too careful about type alpha.")),
        Bars("gaussian_mixture/metrics.csv", "method", "ari", "Agreement with the hidden groups (ARI)", {
            "K-Means, k = 3": ("K-Means", "ref"), "Gaussian mixture, 3 full components": ("Gaussian mixture", "model"),
            "True probabilities": ("Best possible", "best")}),
        "gaussian_mixture",
    ),
))

DIMENSIONS = Group("dimensions", "Dimensionality reduction", "Turning many columns into a few that can be seen.", (
    Model(
        "pca", "PCA", "scores",
        "Do twelve test scores really measure twelve different things?",
        "Find the directions in which the data vary most and keep only the first few.",
        ("Three components are enough to read all three hidden abilities.",
         "Without scaling the first component takes 96% of the variance and is only the test in milliseconds.",
         "Shuffled data are a simple reference for how many components are real."),
        "Components are mixtures of the abilities. PCA looks for variance, not for meaning.",
        "05_dimensionality_reduction/01_pca.ipynb",
        (("pca/01_variance", "Only three components lie above the line of shuffled data."),
         ("pca/02_loadings", "The first component is a general level, the others separate the kinds of tests.")),
        Bars("pca/metrics.csv", "method", "r2_spatial", "Spatial ability recovered (R²)", {
            "PCA, unscaled": ("Without scaling", "ref"), "PCA, scaled": ("With scaling", "model")}),
        "pca",
    ),
    Model(
        "lda", "LDA", "grains",
        "Which two views of six measurements separate three grain varieties best?",
        "It uses the class labels and looks for directions in which the classes lie far apart.",
        ("The directions with the most variance need not be the useful ones.",
         "Two LDA components keep nearly everything, two PCA components lose a lot.",
         "A beautiful plot can be made from pure noise, so I always check on new rows."),
        "It gives at most one component fewer than there are classes, and its borders are straight.",
        "05_dimensionality_reduction/02_lda.ipynb",
        (("lda/01_projections", "PCA shows the size of the grains, LDA shows the variety."),
         ("lda/02_noise", "Random labels: perfect groups on the training rows, nothing on new rows.")),
        Bars("lda/metrics.csv", "method", "accuracy", "Accuracy with two components", {
            "PCA (2 components) + KNN": ("Two PCA components", "ref"), "LDA (2 components) + KNN": ("Two LDA components", "model"),
            "Best possible rule": ("Best possible", "best")}),
        "lda",
    ),
    Model(
        "tsne", "t-SNE", "sounds",
        "Can thirty columns be drawn as a map that keeps similar recordings together?",
        "Points are moved on a plane until neighbours in thirty dimensions are neighbours on the map.",
        ("It keeps neighbourhoods almost perfectly, much better than PCA.",
         "Distances between groups on the map mean little. PCA keeps those better.",
         "With a very low perplexity it draws clumps in pure noise."),
        "It has no formula for new points, so it is a tool for looking and not a step before a model.",
        "05_dimensionality_reduction/03_tsne.ipynb",
        (("tsne/01_maps", "Eight sources overlap in PCA and become eight rings in t-SNE."),
         ("tsne/02_noise", "There are no groups in these data. The left map suggests some anyway.")),
        Bars("tsne/metrics.csv", "method", "knn_accuracy", "Sources recognised on the map (accuracy)", {
            "PCA": ("PCA map", "ref"), "t-SNE, perplexity 30": ("t-SNE map", "model")}),
        "tsne",
    ),
))

NEURAL = Group("neural", "Neural networks", "From one artificial neuron to a network that reads digits.", (
    Model(
        "perceptron", "Perceptron", "fruits",
        "Can a machine learn to sort fruit by correcting its own mistakes?",
        "One neuron looks at one fruit at a time and shifts its border only when it was wrong.",
        ("If a straight border exists it finds one, but not a particularly good one.",
         "On overlapping data it never settles.",
         "One neuron cannot solve XOR. A hidden layer with four neurons can."),
        "It gives no probabilities, and the result depends on the order of the data.",
        "06_neural_networks/01_perceptron.ipynb",
        (("perceptron/01_borders", "Eight different data orders give eight different borders."),
         ("perceptron/02_mistakes", "Mistakes vanish on separable fruits and keep jumping on overlapping ones."),
         ("perceptron/03_xor", "The problem that needs a second layer.")),
        Bars("perceptron/metrics.csv", "model", "accuracy", "Accuracy on new fruits", {
            "Perceptron (worst order)": ("Perceptron, worst order", "ref"),
            "Perceptron (mean of 20 orders)": ("Perceptron, mean of 20", "model"),
            "Linear SVM": ("Linear SVM", "ref"), "True line": ("Best possible", "best")}),
        "perceptron", "perceptron",
    ),
    Model(
        "mlp", "Multi-layer perceptron", "digits",
        "Can a network read digits that are noisy, damaged and not always in the same place?",
        "Layers of neurons mix the pixels and bend the result. Backpropagation tells each weight how to change. "
        "In the notebook I worked through one step by hand.",
        ("Hidden layers handle digits that move, where one weight per pixel fails.",
         "The learning rate decides whether training crawls, works or jitters.",
         "Simple models can still win: KNN and an RBF SVM beat my network on these images."),
        "It has to learn every position separately. Convolutional networks solve this, and I have not covered them here.",
        "06_neural_networks/02_multi_layer_perceptron.ipynb",
        (("mlp/01_images", "Images from my own generator: moved, partly erased and noisy."),
         ("mlp/02_learning_rate", "The same network with three learning rates."),
         ("mlp/03_confusion", "The most frequent mistakes are an 8 read as a 6 or a 9."),
         ("mlp/04_shifts", "The further the digits move, the more the linear model loses.")),
        Bars("mlp/metrics.csv", "model", "test_accuracy", "Accuracy on 5,000 new images", {
            "Logistic regression": ("Logistic regression", "ref"), "Neural network (tuned)": ("Neural network", "model"),
            "RBF SVM": ("RBF SVM", "ref"), "KNN, k = 5": ("KNN", "ref")}),
        "mlp",
    ),
))

GROUPS = (REGRESSION, CLASSIFICATION, TREES, CLUSTERING, DIMENSIONS, NEURAL)

DATASETS = (
    Dataset("housing", "Housing", "a neighbourhood in an invented region",
            "Eight features with known effects on the price, plus two city centres. A few extreme rows, linked features and a "
            "price limit make it realistic.",
            (("regression", "linear"), ("regression", "ridge"), ("regression", "lasso"))),
    Dataset("co2", "CO₂ series", "a month from 2000 to 2024",
            "370 + 1.5t + 0.025t² plus a yearly wave and random noise. The constants are invented.", (("regression", "polynomial"),)),
    Dataset("sensors", "Factory sensors", "a production batch",
            "Four conditions, each measured by five sensors that are near copies, and 30 channels of noise. Only three conditions matter.",
            (("regression", "ridge"), ("regression", "lasso"), ("regression", "elastic-net"))),
    Dataset("churn", "Customer churn", "a customer of a subscription service",
            "Known effects add up to log-odds, and each customer then leaves with that probability. The newsletter has no effect.",
            (("classification", "logistic"),)),
    Dataset("habitats", "Plant habitats", "an observed plant",
            "Three species with known probabilities over temperature and rainfall. The borders are curved on purpose.",
            (("classification", "knn"),)),
    Dataset("messages", "Messages", "a short message in random word order",
            "Words are drawn one by one. 20 words are more likely in spam and 20 in normal messages.",
            (("classification", "naive-bayes"),)),
    Dataset("inspection", "Part inspection", "a machined part",
            "A length error can be balanced by the right angle error, which gives a banana-shaped region with a soft edge.",
            (("classification", "svm"),)),
    Dataset("loans", "Loans", "a loan",
            "Five if-then rules set the risk. Age and loan amount are included but have no influence.", (("trees", "decision-tree"),)),
    Dataset("machines", "Machine failures", "a machine",
            "Temperature hurts in both directions, load and speed only matter together, and four channels are noise.",
            (("trees", "random-forest"), ("trees", "adaboost"))),
    Dataset("bikes", "Bike rentals", "one hour in an invented city",
            "Two commuting peaks on working days, one wide peak at weekends, scaled by temperature and rain. Wind does nothing.",
            (("trees", "gradient-boosting"),)),
    Dataset("customers", "Shop customers", "a customer",
            "Four round segments in four features with very different units.", (("clustering", "k-means"),)),
    Dataset("leaves", "Leaves", "a leaf",
            "Seven species that belong to three families, described by six measurements.", (("clustering", "hierarchical"),)),
    Dataset("deliveries", "Deliveries", "a delivery address",
            "Addresses along a ring road, in a centre and along a river, and 10% scattered at random.", (("clustering", "dbscan"),)),
    Dataset("crystals", "Crystals", "a crystal",
            "Three normal distributions. Two of them are tilted and overlap a little.", (("clustering", "gaussian-mixture"),)),
    Dataset("scores", "Test scores", "a person",
            "Three hidden abilities are mixed into twelve test results. One test is in milliseconds, the others in points.",
            (("dimensions", "pca"),)),
    Dataset("grains", "Grains", "a grain",
            "Overall size moves four of the measurements together and hides the small differences between three varieties.",
            (("dimensions", "lda"),)),
    Dataset("sounds", "Sounds", "a recording with 30 frequency bands",
            "Eight sources. Each one traces a closed curve in 30 dimensions, plus noise.", (("dimensions", "tsne"),)),
    Dataset("fruits", "Fruits", "an apple or a pear",
            "A straight line in weight and redness decides the label. Fruits very close to the line are left out.",
            (("neural", "perceptron"),)),
    Dataset("digits", "Digit images", "a 12 × 12 image",
            "I typed ten small patterns into the code. Each image is moved, partly erased, dimmed and covered with noise.",
            (("neural", "mlp"),)),
)
