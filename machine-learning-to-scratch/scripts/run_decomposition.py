"""Run the PCA, LDA and t-SNE studies."""

import matplotlib

matplotlib.use("Agg")

from mllab.datasets import latent
from mllab.decomposition import plots as figures
from mllab.decomposition import studies as study
from mllab.plots import apply_style
from mllab.reporting import save_study


def run_pca() -> None:
    df = latent.load_data("scores")
    X = df[study.TESTS]
    variance, loadings = study.variance_table(X), study.loadings(X)
    save_study(
        "pca",
        study.ability_recovery(df),
        {"01_variance": figures.variance(variance), "02_loadings": figures.loadings(loadings)},
        {"variance": variance, "loadings": loadings.reset_index(names="test")},
    )


def run_lda() -> None:
    train = latent.load_data("grains")
    test = latent.grains(study.N_TEST, seed=study.TEST_SEED)
    sample = test.head(600)
    save_study(
        "lda",
        study.grain_results(train, test),
        {
            "01_projections": figures.embeddings(study.projections(train, sample), sample["variety"]),
            "02_noise": figures.noise_projection(study.noise_projection()),
        },
    )


def run_tsne() -> None:
    df = latent.load_data("sounds")
    maps = study.sound_maps(df)
    save_study(
        "tsne",
        study.sound_results(df, maps),
        {
            "01_maps": figures.embeddings(maps, df["source"]),
            "02_noise": figures.embeddings(study.noise_maps(), None),
        },
    )


if __name__ == "__main__":
    apply_style()
    run_pca()
    run_lda()
    run_tsne()
