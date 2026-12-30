"""Decision trees on the synthetic loan data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ..classification.metrics import classification_metrics
from ..config import N_SPLITS, RANDOM_STATE
from ..datasets.loans import true_probability

#: Pruning strengths: a branch must lower the impurity by at least this much.
PRUNING = [0.0, *np.geomspace(0.0003, 0.05, 14)]
DEPTHS = list(range(1, 21))
#: Fresh rows generated for the final evaluation, and the seed that creates them.
N_TEST = 5_000
TEST_SEED = 7


def folds() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def tree(**parameters) -> DecisionTreeClassifier:
    """A decision tree with a fixed seed, which only breaks ties between splits."""
    return DecisionTreeClassifier(random_state=RANDOM_STATE, **parameters)


def pruned_tree() -> GridSearchCV:
    """Tree whose pruning strength is chosen by cross-validated log loss."""
    return GridSearchCV(tree(), {"ccp_alpha": PRUNING}, scoring="neg_log_loss", cv=folds())


def depth_search() -> GridSearchCV:
    """Accuracy for every maximum depth, on training and validation folds."""
    return GridSearchCV(tree(), {"max_depth": DEPTHS}, cv=folds(), return_train_score=True)


def build_models() -> dict[str, BaseEstimator]:
    """Models compared in the study."""
    return {
        "Baseline (nobody defaults)": DummyClassifier(strategy="prior"),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "Full tree": tree(),
        "Pruned tree": pruned_tree(),
    }


def leaf_count(model: BaseEstimator) -> int | None:
    """Number of leaves, if the model is a tree."""
    model = getattr(model, "best_estimator_", model)
    return int(model.get_n_leaves()) if isinstance(model, DecisionTreeClassifier) else None


def score_models(
    fitted: dict[str, BaseEstimator],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Training accuracy and test metrics, with the generator's rules as a reference."""
    rows = []
    for name, model in fitted.items():
        probability = model.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "model": name,
                "leaves": leaf_count(model),
                "train_accuracy": float((model.predict(X_train) == y_train).mean()),
                **classification_metrics(y_test, probability),
            }
        )
    rows.append(
        {
            "model": "True rules",
            "leaves": 5,
            "train_accuracy": float(((true_probability(X_train) >= 0.5) == y_train).mean()),
            **classification_metrics(y_test, true_probability(X_test)),
        }
    )
    return pd.DataFrame(rows).astype({"leaves": "Int64"})


def importance_table(
    model: DecisionTreeClassifier, X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """Impurity importance from training next to the loss of ROC AUC on new data when shuffled."""
    permutation = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=RANDOM_STATE
    )
    return pd.DataFrame(
        {"impurity": model.feature_importances_, "permutation": permutation.importances_mean},
        index=pd.Index(X_test.columns, name="feature"),
    )


def disagreement(X: pd.DataFrame, y: pd.Series, X_new: pd.DataFrame, n_repeats: int = 30, **tree_parameters) -> float:
    """Share of new rows on which two trees from resampled training data disagree."""
    rng = np.random.default_rng(RANDOM_STATE)
    votes = []
    for _ in range(n_repeats):
        rows = rng.integers(len(X), size=len(X))
        votes.append(tree(**tree_parameters).fit(X.iloc[rows], y.iloc[rows]).predict(X_new))
    share = np.mean(votes, axis=0)
    # Chance that two different trees out of n_repeats give different answers.
    return float(np.mean(2 * share * (1 - share)) * n_repeats / (n_repeats - 1))
