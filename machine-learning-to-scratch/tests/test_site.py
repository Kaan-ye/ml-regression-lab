"""Checks on the web pages: complete, linked and in step with the reports."""

import re

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mllab.config import DATA_DIR, PROJECT_ROOT, REPORTS_DIR
from mllab.datasets.plots import FIGURES, draw
from mllab.site.build import bar_values, build
from mllab.site.content import DATASETS, GROUPS
from mllab.site.demos import DEMOS

MODELS = [m for g in GROUPS for m in g.models]
LOCAL = re.compile(r'(?:href|src)="(?!https:)([^"#]*)(?:#([^"]*))?"')


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    return {p.name: p.read_text(encoding="utf-8") for p in build(tmp_path_factory.mktemp("site"))}


def test_all_algorithms_and_datasets_are_presented():
    assert len(MODELS) == 22
    files = {p.stem.removeprefix("synthetic_") for p in DATA_DIR.glob("synthetic_*.csv")}
    assert {d.key for d in DATASETS} == files == set(FIGURES)


def test_every_report_figure_is_shown():
    shown = {name for m in MODELS for name, _ in m.figures} | {f"data/{d.key}" for d in DATASETS}
    saved = {f"{p.parts[-3]}/{p.stem}" for p in REPORTS_DIR.glob("*/figures/*.png")}
    assert shown == saved


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.key)
def test_model_texts_and_scores(model):
    assert (PROJECT_ROOT / "notebooks" / model.notebook).exists()
    assert [role for _, role, _ in bar_values(model.bars)].count("model") == 1


def test_links_between_pages_work(pages):
    for name, text in pages.items():
        for target, anchor in LOCAL.findall(text):
            if target.startswith("assets/"):
                assert (PROJECT_ROOT / "docs" / target).exists(), target
                continue
            page = pages[target or name]
            assert not anchor or f'id="{anchor}"' in page, (name, target, anchor)


def test_committed_pages_are_up_to_date(pages):
    for name, text in pages.items():
        saved = (PROJECT_ROOT / "docs" / name).read_text(encoding="utf-8")
        strip = re.compile(r'<script type="application/json".*?</script>', re.S)  # rounding may differ by platform
        assert strip.sub("", saved) == strip.sub("", text), f"{name}: run scripts/build_site.py"


@pytest.mark.parametrize("name", FIGURES)
def test_dataset_figures_build(name):
    assert draw(name).axes
    plt.close("all")


def test_animations_end_where_the_models_end():
    descent = DEMOS["descent"]()
    assert descent["steps"][-1]["line"] == pytest.approx(descent["exact"], abs=0.05)
    losses = [s["loss"] for s in descent["steps"]]
    assert losses == sorted(losses, reverse=True)
    inertia = [s["inertia"] for s in DEMOS["kmeans"]()["steps"]]
    assert inertia == sorted(inertia, reverse=True)
    assert DEMOS["perceptron"]()["steps"][-1]["wrong"] == 0
