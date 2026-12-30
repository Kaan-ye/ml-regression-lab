"""PCA, linear discriminant analysis and t-SNE studies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.manifold import TSNE, trustworthiness
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import RANDOM_STATE
from ..datasets.latent import ABILITIES, GRAIN_FEATURES, SCORE_WEIGHTS, best_grain_rule

TESTS = list(SCORE_WEIGHTS.index)
#: Fresh rows generated for the final evaluation, and the seed that creates them.
N_TEST = 5_000
TEST_SEED = 7


# PCA -------------------------------------------------------------------------


def variance_table(X: pd.DataFrame, n_shuffles: int = 50) -> pd.DataFrame:
    """Explained variance per component, next to data whose columns were shuffled.

    Shuffling every column separately destroys the correlations. Components that do
    not beat the shuffled data carry no shared structure (parallel analysis).
    """
    Z = StandardScaler().fit_transform(X)
    rng = np.random.default_rng(RANDOM_STATE)
    shuffled = [
        PCA().fit(rng.permuted(Z, axis=0)).explained_variance_ratio_ for _ in range(n_shuffles)
    ]
    ratio = PCA().fit(Z).explained_variance_ratio_
    return pd.DataFrame(
        {
            "component": np.arange(1, len(ratio) + 1),
            "explained": ratio,
            "cumulative": ratio.cumsum(),
            "shuffled": np.quantile(shuffled, 0.95, axis=0),
        }
    )


def loadings(X: pd.DataFrame, n_components: int = 3) -> pd.DataFrame:
    """Correlation between every column and every component; signs are arbitrary."""
    pca = PCA(n_components).fit(StandardScaler().fit_transform(X))
    values = pca.components_.T * np.sqrt(pca.explained_variance_ * (len(X) - 1) / len(X))
    return pd.DataFrame(values, index=X.columns, columns=[f"PC{i + 1}" for i in range(n_components)])


def ability_recovery(df: pd.DataFrame, n_components: int = 3) -> pd.DataFrame:
    """R² when each hidden ability is explained by the first components."""
    X = df[TESTS]
    rows = []
    for name, model in {
        "PCA, unscaled": PCA(n_components),
        "PCA, scaled": make_pipeline(StandardScaler(), PCA(n_components)),
    }.items():
        components = model.fit_transform(X)
        pca = model if isinstance(model, PCA) else model[-1]
        row = {"method": name, "first_component_share": float(pca.explained_variance_ratio_[0])}
        for ability in ABILITIES:
            truth = df[f"true_{ability}"]
            row[f"r2_{ability}"] = LinearRegression().fit(components, truth).score(components, truth)
        rows.append(row)
    return pd.DataFrame(rows)


# LDA -------------------------------------------------------------------------


def grain_models() -> dict[str, BaseEstimator]:
    """Classifiers on two components, and LDA as a classifier of its own."""
    return {
        "PCA (2 components) + KNN": make_pipeline(StandardScaler(), PCA(2), KNeighborsClassifier(15)),
        "LDA (2 components) + KNN": make_pipeline(
            LinearDiscriminantAnalysis(n_components=2), KNeighborsClassifier(15)
        ),
        "LDA as classifier": LinearDiscriminantAnalysis(),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
    }


def grain_results(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Test accuracy, with the rule based on the true distributions as a reference."""
    rows = [
        {"method": name, "accuracy": model.fit(train[GRAIN_FEATURES], train["variety"]).score(
            test[GRAIN_FEATURES], test["variety"])}
        for name, model in grain_models().items()
    ]
    best = float((best_grain_rule(test) == test["variety"]).mean())
    return pd.DataFrame([*rows, {"method": "Best possible rule", "accuracy": best}])


def projections(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Test rows projected to two dimensions by PCA and by LDA."""
    pca = make_pipeline(StandardScaler(), PCA(2)).fit(train[GRAIN_FEATURES])
    lda = LinearDiscriminantAnalysis(n_components=2).fit(train[GRAIN_FEATURES], train["variety"])
    return {
        "PCA": pca.transform(test[GRAIN_FEATURES]), "LDA": lda.transform(test[GRAIN_FEATURES]),
    }


def noise_projection(n_rows: int = 90, n_features: int = 60) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """LDA fitted on pure noise with random labels, shown on old and on new rows."""
    rng = np.random.default_rng(RANDOM_STATE)
    X, X_new = rng.normal(size=(2, n_rows, n_features))
    y, y_new = rng.integers(3, size=(2, n_rows))
    model = LinearDiscriminantAnalysis(n_components=2).fit(X, y)
    return {
        f"Training rows: accuracy {model.score(X, y):.2f}": (model.transform(X), y),
        f"New rows: accuracy {model.score(X_new, y_new):.2f}": (model.transform(X_new), y_new),
    }


# t-SNE -----------------------------------------------------------------------


def tsne(perplexity: float = 30, seed: int = RANDOM_STATE) -> TSNE:
    return TSNE(perplexity=perplexity, random_state=seed)


def map_quality(X: np.ndarray, embedding: np.ndarray, labels: pd.Series) -> dict[str, float]:
    """How well a map keeps neighbours, groups and distances between groups."""
    centres_high = pd.DataFrame(np.asarray(X)).groupby(np.asarray(labels)).mean()
    centres_low = pd.DataFrame(embedding).groupby(np.asarray(labels)).mean()
    return {
        "trustworthiness": float(trustworthiness(X, embedding, n_neighbors=10)),
        "knn_accuracy": float(cross_val_score(KNeighborsClassifier(10), embedding, labels, cv=5).mean()),
        "group_distance_rank_correlation": float(
            spearmanr(pdist(centres_high), pdist(centres_low)).statistic
        ),
    }


def sound_maps(df: pd.DataFrame, perplexities=(5, 30, 100)) -> dict[str, np.ndarray]:
    """Two-dimensional maps from PCA and from t-SNE with several perplexities."""
    X = df.drop(columns=["source"]).to_numpy()
    maps = {"PCA": PCA(2).fit_transform(X)}
    for perplexity in perplexities:
        maps[f"t-SNE, perplexity {perplexity}"] = tsne(perplexity).fit_transform(X)
    return maps


def sound_results(df: pd.DataFrame, maps: dict[str, np.ndarray]) -> pd.DataFrame:
    """Quality of each map."""
    X = df.drop(columns=["source"]).to_numpy()
    return pd.DataFrame(
        [{"method": name, **map_quality(X, embedding, df["source"])} for name, embedding in maps.items()]
    )


def noise_maps(n_rows: int = 300, perplexities=(2, 30)) -> dict[str, np.ndarray]:
    """t-SNE maps of data without any groups."""
    X = np.random.default_rng(RANDOM_STATE).normal(size=(n_rows, 30))
    return {f"Pure noise, perplexity {p}": tsne(p).fit_transform(X) for p in perplexities}
