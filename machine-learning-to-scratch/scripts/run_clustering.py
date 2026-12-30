"""Run the K-Means, hierarchical, DBSCAN and Gaussian mixture studies."""

import matplotlib

matplotlib.use("Agg")

from mllab.clustering import plots as figures
from mllab.clustering import studies as study
from mllab.datasets import groups
from mllab.plots import apply_style
from mllab.reporting import save_study


def run_kmeans() -> None:
    df = groups.load_data("customers")
    Z = study.scaled(df, groups.CUSTOMER_FEATURES)
    candidates = study.choose_k(Z)
    k = int(candidates.loc[candidates["silhouette"].idxmax(), "k"])
    two = study.scaled(df, ["visits_per_month", "discount_share"])
    save_study(
        "kmeans",
        study.customer_results(df, k),
        {
            "01_rounds": figures.lloyd(two, study.lloyd_steps(two, 3, 12, seed=1), ("visits", "discount share")),
            "02_choose_k": figures.choose_k(candidates),
        },
        {"choose_k": candidates, "profiles": study.segment_profiles(df, k),
         "starts": study.bad_start_share(Z, k)},
    )


def run_hierarchical() -> None:
    df = groups.load_data("leaves")
    merges = study.merge_table(study.scaled(df, groups.LEAF_FEATURES))
    heights = merges[:, 2]
    cuts = {"7 clusters": heights[-7:-5].mean(), "3 clusters": heights[-3:-1].mean()}
    results = study.linkage_results(df)
    save_study(
        "hierarchical",
        results,
        {"01_dendrogram": figures.tree(merges, cuts), "02_linkages": figures.linkages(results)},
    )


def run_dbscan(eps: float = 0.4) -> None:
    df = groups.load_data("deliveries")
    X = df[groups.DELIVERY_FEATURES]
    results, labels = study.delivery_results(df, eps)
    save_study(
        "dbscan",
        results,
        {
            "01_distances": figures.neighbour_distances(study.neighbour_distances(X), eps),
            "02_maps": figures.maps(X, labels),
        },
        {"eps": study.eps_table(df)},
    )


def run_mixture() -> None:
    df = groups.load_data("crystals")
    X = df[groups.CRYSTAL_FEATURES]
    model = study.mixture(3).fit(X)
    kmeans_labels = study.kmeans(3).fit_predict(study.scaled(df, groups.CRYSTAL_FEATURES))
    bic = study.bic_table(X)
    save_study(
        "gaussian_mixture",
        study.crystal_results(df),
        {
            "01_bic": figures.bic(bic),
            "02_components": figures.mixture(X, kmeans_labels, model),
            "03_probabilities": figures.probabilities(
                study.matched_probabilities(model, X)[:, 0], groups.crystal_probabilities(X)[:, 0], "alpha"
            ),
        },
        {"bic": bic.reset_index()},
    )


if __name__ == "__main__":
    apply_style()
    run_kmeans()
    run_hierarchical()
    run_dbscan()
    run_mixture()
