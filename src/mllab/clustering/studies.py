"""K-Means, hierarchical clustering, DBSCAN and Gaussian mixture studies.

Clusterings are compared with the hidden groups by the **adjusted Rand index**
(ARI): 1 means identical groups, about 0 means no better than chance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from ..config import RANDOM_STATE
from ..datasets.groups import (
    CRYSTAL_FEATURES,
    CRYSTAL_MEANS,
    CRYSTAL_NAMES,
    CUSTOMER_CENTRES,
    CUSTOMER_FEATURES,
    DELIVERY_FEATURES,
    GROUP,
    LEAF_FEATURES,
    crystal_probabilities,
)

LINKAGES = ["ward", "average", "complete", "single"]
MIN_SAMPLES = 8
COVARIANCE_TYPES = ["spherical", "diag", "tied", "full"]


def kmeans(k: int, **parameters) -> KMeans:
    """K-Means that keeps the best of ten starts."""
    return KMeans(k, **({"n_init": 10, "random_state": RANDOM_STATE} | parameters))


def scaled(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Standardised features."""
    return StandardScaler().fit_transform(df[features])


# K-Means ---------------------------------------------------------------------


def choose_k(Z: np.ndarray, k_values=range(2, 9)) -> pd.DataFrame:
    """Inertia and silhouette for several numbers of clusters. Uses no true groups."""
    rows = []
    for k in k_values:
        model = kmeans(k).fit(Z)
        rows.append(
            {"k": k, "inertia": model.inertia_, "silhouette": silhouette_score(Z, model.labels_)}
        )
    return pd.DataFrame(rows)


def lloyd_steps(Z: np.ndarray, k: int, steps: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Centres and assignments after each round of K-Means from one random start."""
    centres = Z[np.random.default_rng(seed).choice(len(Z), k, replace=False)]
    history = []
    for _ in range(steps):
        labels = ((Z[:, None, :] - centres) ** 2).sum(axis=2).argmin(axis=1)
        history.append((centres, labels))
        centres = np.array(
            [Z[labels == j].mean(axis=0) if (labels == j).any() else centres[j] for j in range(k)]
        )
    return history


def bad_start_share(Z: np.ndarray, k: int, n_starts: int = 100) -> pd.DataFrame:
    """Share of single starts that end clearly worse than the best known solution."""
    best = kmeans(k).fit(Z).inertia_
    rows = []
    for init in ("random", "k-means++"):
        inertia = [kmeans(k, init=init, n_init=1, random_state=s).fit(Z).inertia_ for s in range(n_starts)]
        rows.append({"start": init, "bad_share": float(np.mean(np.array(inertia) > 1.02 * best))})
    return pd.DataFrame(rows)


def customer_results(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Agreement with the true segments with and without scaling."""
    return pd.DataFrame(
        [
            {"method": f"K-Means, k = {k}, unscaled",
             "ari": adjusted_rand_score(df[GROUP], kmeans(k).fit_predict(df[CUSTOMER_FEATURES]))},
            {"method": f"K-Means, k = {k}, scaled",
             "ari": adjusted_rand_score(df[GROUP], kmeans(k).fit_predict(scaled(df, CUSTOMER_FEATURES)))},
        ]
    )


def segment_profiles(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Cluster means in original units, named after the closest true segment."""
    labels = kmeans(k).fit_predict(scaled(df, CUSTOMER_FEATURES))
    profile = df[CUSTOMER_FEATURES].groupby(labels).mean()
    spread = df[CUSTOMER_FEATURES].std()
    distance = [((CUSTOMER_CENTRES - row) / spread).pow(2).sum(axis=1).idxmin() for _, row in profile.iterrows()]
    profile.insert(0, "customers", np.bincount(labels))
    profile.insert(0, "closest_true_segment", distance)
    return profile.reset_index(drop=True)


# Hierarchical clustering -----------------------------------------------------


def merge_table(Z: np.ndarray, method: str = "ward") -> np.ndarray:
    """SciPy linkage matrix: which clusters merge, and at what distance."""
    return linkage(Z, method=method)


def linkage_results(df: pd.DataFrame) -> pd.DataFrame:
    """Agreement with families and species for every linkage rule."""
    Z = scaled(df, LEAF_FEATURES)
    rows = []
    for method in LINKAGES:
        row = {"linkage": method}
        for level, column in (("families", "family"), ("species", GROUP)):
            model = AgglomerativeClustering(df[column].nunique(), linkage=method)
            row[f"ari_{level}"] = adjusted_rand_score(df[column], model.fit_predict(Z))
        rows.append(row)
    return pd.DataFrame(rows)


# DBSCAN ----------------------------------------------------------------------


def dbscan(eps: float, min_samples: int = MIN_SAMPLES) -> DBSCAN:
    return DBSCAN(eps=eps, min_samples=min_samples)


def neighbour_distances(X: pd.DataFrame, min_samples: int = MIN_SAMPLES) -> np.ndarray:
    """Sorted distance from every point to its ``min_samples``-th closest, itself included."""
    distance, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
    return np.sort(distance[:, -1])


def eps_table(df: pd.DataFrame, eps_values=(0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 1.0, 1.5)) -> pd.DataFrame:
    """Number of clusters, noise share and agreement for several radii."""
    rows = []
    for eps in eps_values:
        labels = dbscan(eps).fit_predict(df[DELIVERY_FEATURES])
        rows.append(
            {"eps": eps, "clusters": int(labels.max() + 1), "noise_share": float((labels == -1).mean()),
             "ari": adjusted_rand_score(df[GROUP], labels)}
        )
    return pd.DataFrame(rows)


def delivery_results(df: pd.DataFrame, eps: float) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Agreement and labels of three methods; noise counts as a group of its own."""
    X = df[DELIVERY_FEATURES]
    labels = {
        "K-Means, k = 3": kmeans(3).fit_predict(X),
        "Single linkage, 3 clusters": AgglomerativeClustering(3, linkage="single").fit_predict(X),
        f"DBSCAN, eps = {eps}": dbscan(eps).fit_predict(X),
    }
    table = pd.DataFrame(
        [{"method": name, "ari": adjusted_rand_score(df[GROUP], found)} for name, found in labels.items()]
    )
    return table, labels


# Gaussian mixture ------------------------------------------------------------


def mixture(k: int, covariance_type: str = "full") -> GaussianMixture:
    """Gaussian mixture that keeps the best of five starts."""
    return GaussianMixture(k, covariance_type=covariance_type, n_init=5, random_state=RANDOM_STATE)


def bic_table(X: pd.DataFrame, k_values=range(1, 7)) -> pd.DataFrame:
    """BIC for every shape and number of components (lower is better)."""
    return pd.DataFrame(
        {shape: [mixture(k, shape).fit(X).bic(X) for k in k_values] for shape in COVARIANCE_TYPES},
        index=pd.Index(k_values, name="components"),
    )


def matched_probabilities(model: GaussianMixture, X: pd.DataFrame) -> np.ndarray:
    """Component probabilities reordered to match ``CRYSTAL_NAMES``."""
    distance = ((model.means_[:, None, :] - CRYSTAL_MEANS) ** 2).sum(axis=2)
    return model.predict_proba(X)[:, distance.argmin(axis=0)]


def crystal_results(df: pd.DataFrame) -> pd.DataFrame:
    """Agreement of K-Means, the mixture and the best possible assignment."""
    X = df[CRYSTAL_FEATURES]
    best = np.array(CRYSTAL_NAMES)[crystal_probabilities(X).argmax(axis=1)]
    labels = {
        "K-Means, k = 3": kmeans(3).fit_predict(scaled(df, CRYSTAL_FEATURES)),
        "Gaussian mixture, 3 full components": mixture(3).fit(X).predict(X),
        "True probabilities": best,
    }
    return pd.DataFrame(
        [{"method": name, "ari": adjusted_rand_score(df[GROUP], found)} for name, found in labels.items()]
    )
