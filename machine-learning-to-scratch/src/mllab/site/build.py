"""Build the static pages in ``docs/`` from the texts, figures and tables of the repository."""

from __future__ import annotations

import json
import shutil
from html import escape
from pathlib import Path

import pandas as pd
from PIL import Image

from ..config import DATA_DIR, PROJECT_ROOT, REPORTS_DIR
from .content import DATASETS, GROUPS, Bars, Dataset, Group, Model
from .demos import DEMOS

OUTPUT = PROJECT_ROOT / "docs"
ASSETS = Path(__file__).parent / "assets"
#: Address of the public repository, e.g. "https://github.com/name/repo". Empty: paths are shown as text.
REPOSITORY_URL = ""

DATA = {d.key: d for d in DATASETS}
FONTS = "https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@500;700&display=swap"


# Small pieces ----------------------------------------------------------------


def _source(path: str) -> str:
    if REPOSITORY_URL:
        return f'<a href="{REPOSITORY_URL}/blob/main/{path}">{escape(path)}</a>'
    return f"<code>{escape(path)}</code>"


def _picture(name: str, folder: Path) -> tuple[int, int]:
    """Copy one report figure with a reduced palette and return its size."""
    study, figure = name.split("/")
    target = folder / f"{study}-{figure}.png"
    with Image.open(REPORTS_DIR / study / "figures" / f"{figure}.png") as image:
        image.convert("RGB").quantize(255, dither=Image.Dither.NONE).save(target, optimize=True)
        return image.size


def _figure(name: str, caption: str, folder: Path) -> str:
    width, height = _picture(name, folder)
    source = f"assets/figures/{name.replace('/', '-')}.png"
    wide = " wide" if width / height > 2.1 else ""
    return (f'<figure class="shot{wide}"><button type="button" aria-label="Enlarge figure"><img src="{source}" '
            f'width="{width}" height="{height}" loading="lazy" alt="{escape(caption)}"></button>'
            f"<figcaption>{escape(caption)}</figcaption></figure>")


def bar_values(bars: Bars) -> list[tuple[str, str, float]]:
    """Shown name, role and value of each bar; repeated rows are averaged."""
    table = pd.read_csv(REPORTS_DIR / bars.csv)
    if bars.where:
        table = table[table[bars.where[0]] == bars.where[1]]
    values = table.groupby(bars.label)[bars.value].mean()
    return [(name, role, float(values[row])) for row, (name, role) in bars.rows.items()]


def _bars(bars: Bars) -> str:
    values = bar_values(bars)
    top = max(v for *_, v in values) if bars.lower_is_better else 1.0
    digits = 1 if top > 20 else 2
    rows = "".join(
        f'<div class="bar {role}"><span>{escape(name)}</span><i><b style="width:{100 * max(v, 0) / top:.1f}%"></b></i>'
        f"<strong>{abs(v) if abs(v) < 0.005 else v:.{digits}f}</strong></div>"
        for name, role, v in values
    )
    hint = "lower is better" if bars.lower_is_better else "higher is better"
    return f'<div class="bars"><p>{escape(bars.measure)}, {hint}</p>{rows}</div>'


def _results(study: str) -> str:
    """The generated markdown table of a study as HTML."""
    lines = (REPORTS_DIR / study / "RESULTS.md").read_text(encoding="utf-8").splitlines()
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines if line.startswith("|")]
    head, body = rows[0], rows[2:]
    cells = "".join(f"<th>{escape(c)}</th>" for c in head)
    text = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in row) + "</tr>" for row in body)
    return (f'<details><summary>All results in numbers</summary><div class="scroll"><table><thead><tr>{cells}</tr></thead>'
            f"<tbody>{text}</tbody></table></div></details>")


def _demo(key: str) -> str:
    payload = json.dumps(DEMOS[key](), separators=(",", ":"))
    return f'<div class="demo" data-demo="{key}"></div><script type="application/json" id="demo-{key}">{payload}</script>'


def _page(title: str, description: str, current: str, body: str) -> str:
    links = [("index", "Overview"), ("data", "The data"), *((g.key, g.name) for g in GROUPS)]
    nav = "".join(
        f'<a href="{key}.html"{" aria-current=page" if key == current else ""}>{escape(name)}</a>' for key, name in links
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{escape(title)}</title>
<meta name="claude:search" content="{escape(description)}">
<meta name="description" content="{escape(description)}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="{escape(FONTS)}">
<link rel="stylesheet" href="assets/site.css">
</head>
<body>
<nav class="scroll" aria-label="Pages">{nav}</nav>
{body}
<footer class="band"><p>All data are simulated by code in this repository, so the scores say nothing about real houses,
customers or the climate. The models come from scikit-learn. Gradient descent and several single steps are also worked out by hand in NumPy.</p></footer>
<dialog id="zoom"><button type="button">Close</button><img alt=""></dialog>
<script src="assets/site.js"></script>
</body>
</html>
"""


# Pages -----------------------------------------------------------------------


def _model(model: Model, folder: Path) -> str:
    dataset = DATA[model.data]
    learned = "".join(f"<li>{escape(text)}</li>" for text in model.learned)
    figures = "".join(_figure(name, caption, folder) for name, caption in model.figures)
    return f"""<section class="band model" id="{model.key}">
<h2>{escape(model.name)}</h2>
<p class="question">{escape(model.question)}</p>
<div class="split">
<div><h3>How it works</h3><p>{escape(model.idea)}</p>
<p>Data: <a href="data.html#{dataset.key}">{escape(dataset.name)}</a>, generated for this project.</p>
{_bars(model.bars) if model.bars else ""}</div>
<div class="learned"><h3>What I learned</h3><ul>{learned}</ul><h3>Where it reaches its limit</h3><p>{escape(model.limit)}</p></div>
</div>
{_demo(model.demo) if model.demo else ""}
<div class="shots">{figures}</div>
{_results(model.table) if model.table else ""}
<p class="source">Notebook: {_source("notebooks/" + model.notebook)}</p>
</section>"""


def group_page(group: Group, folder: Path) -> str:
    links = "".join(f'<a href="#{m.key}">{escape(m.name)}</a>' for m in group.models)
    head = (f'<header class="band top"><h1>{escape(group.name)}</h1><p>{escape(group.lead)}</p>'
            f'<div class="chips">{links}</div></header>')
    names = ", ".join(m.name for m in group.models)
    return _page(group.name, f"{group.name} study page: {names}. Explains each algorithm with figures, results and what was "
                 "learned, on simulated data.", group.key, head + "".join(_model(m, folder) for m in group.models))


def _dataset(dataset: Dataset, folder: Path) -> str:
    frame = pd.read_csv(DATA_DIR / f"synthetic_{dataset.key}.csv")
    names = {(g.key, m.key): m.name for g in GROUPS for m in g.models}
    used = ", ".join(f'<a href="{page}.html#{key}">{escape(names[page, key])}</a>' for page, key in dataset.used_by)
    sample = frame.iloc[:4, : min(8, frame.shape[1])]
    if frame.shape[1] > 8:  # always show the last column, which holds the answer
        sample = pd.concat([frame.iloc[:4, :6], frame.iloc[:4, -1:]], axis=1)
    head = "".join(f"<th>{escape(c)}</th>" for c in sample.columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
                   for row in sample.itertuples(index=False))
    note = f" (7 of {frame.shape[1]} columns)" if frame.shape[1] > 8 else ""
    return f"""<article id="{dataset.key}">
{_figure(f"data/{dataset.key}", f"{len(frame):,} rows. One row is {dataset.row}.", folder)}
<div><h2>{escape(dataset.name)}</h2><p>{escape(dataset.recipe)}</p><p>Used by {used}</p>
<details><summary>First rows{note}</summary><div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div></details>
</div></article>"""


def data_page(folder: Path) -> str:
    rows = sum(len(pd.read_csv(DATA_DIR / f"synthetic_{d.key}.csv")) for d in DATASETS)
    cards = "".join(_dataset(d, folder) for d in DATASETS)
    body = f"""<header class="band top"><h1>I generated every dataset myself</h1>
<p>{len(DATASETS)} datasets with {rows:,} rows, all written by code with a fixed seed. Nothing was downloaded.
Because I know the rule behind each one, I can check whether a model found the truth and not only whether its score is high.</p></header>
<section class="band datasets">{cards}</section>"""
    return _page("Generated datasets", "Gallery of the simulated datasets used in the machine learning studies: one figure per "
                 "dataset, how it was generated, sample rows and which algorithm uses it.", "data", body)


def _summary() -> str:
    """Reference, model and best possible score of every study measured between 0 and 1."""
    rows = []
    for group in GROUPS:
        for model in group.models:
            if not model.bars or model.bars.lower_is_better:
                continue
            values = bar_values(model.bars)
            score = next(v for _, role, v in values if role == "model")
            reference = next(((n, v) for n, role, v in values if role == "ref"), None)
            best = next((v for _, role, v in values if role == "best"), None)
            low = max(reference[1], 0)
            mark = f'<u style="left:{100 * best:.1f}%"></u>' if best is not None else ""
            tail = f", best possible {best:.2f}" if best is not None else ""
            rows.append(
                f'<a class="dot" href="{group.key}.html#{model.key}"><span>{escape(model.name)}</span>'
                f'<i><s style="left:{100 * min(low, score):.1f}%;width:{100 * abs(score - low):.1f}%"></s>{mark}'
                f'<em style="left:{100 * low:.1f}%"></em><b style="left:{100 * score:.1f}%"></b></i>'
                f"<strong>{score:.2f}</strong><small>{escape(model.bars.measure)}. {escape(reference[0])}: {low:.2f}{tail}</small></a>"
            )
    return "".join(rows)


def index_page(folder: Path) -> str:
    count = sum(len(g.models) for g in GROUPS)
    figures = sum(len(m.figures) for g in GROUPS for m in g.models) + len(DATASETS)
    cards = "".join(
        f'<a class="card" href="{g.key}.html"><img src="assets/figures/{cover}.png" alt="" loading="lazy">'
        f"<h3>{escape(g.name)}</h3><p>{escape(', '.join(m.name for m in g.models))}</p></a>"
        for g, cover in zip(GROUPS, ("polynomial-05_test_predictions", "svm-03_regions", "decision_tree-01_tree",
                                     "gaussian_mixture-02_components", "tsne-01_maps", "perceptron-03_xor"), strict=True)
    )
    body = f"""<header class="band top home"><div><h1>{count} machine learning algorithms, tested on data I made myself</h1>
<p>I wrote a generator for every dataset. So I know the right answer and can see what each algorithm finds, and where it fails.</p>
<p class="facts"><span><b>{count}</b> algorithms</span><span><b>{len(DATASETS)}</b> generated datasets</span><span><b>{figures}</b> figures</span></p>
<p><a class="go" href="data.html">See the data</a></p></div>
{_demo("knn")}</header>
<section class="band"><h2>Six groups, one page each</h2><div class="cards">{cards}</div></section>
<section class="band watch"><h2>Watch three models learn</h2><div class="steps three">
<a href="regression.html#linear"><h3>Gradient descent</h3><p>A flat line tilts, update by update, until it fits the houses.</p></a>
<a href="clustering.html#k-means"><h3>K-Means</h3><p>Three badly placed centres walk to the middle of their groups.</p></a>
<a href="neural.html#perceptron"><h3>Perceptron</h3><p>The border turns after every fruit it gets wrong.</p></a></div></section>
<section class="band tint"><h2>How close each model came to the best possible score</h2>
<p class="key"><span class="k1">simple reference</span><span class="k2">model</span><span class="k3">best possible, where it is known</span></p>
<div class="dots">{_summary()}</div>
<p>Scores run from 0 to 1 but use different measures, so compare inside a row and not between rows. Polynomial regression, Ridge,
Lasso, Elastic Net and gradient boosting are measured by their error instead. Their results are on the group pages.</p></section>
<section class="band"><h2>How I worked</h2><ol class="steps">
<li><h3>Generate</h3><p>Write down a rule, add noise, fix the seed. The rule is the truth to be found.</p></li>
<li><h3>Compare</h3><p>Every model competes with a simple reference and, where possible, with the best score anyone could reach.</p></li>
<li><h3>Check on new data</h3><p>Settings are chosen on training data. Predictive models are then scored on rows they have not seen.</p></li>
<li><h3>Break it</h3><p>Each study includes a case in which the method fails, because that shows when not to use it.</p></li></ol></section>"""
    return _page("Machine learning studies", "Overview of 22 machine learning algorithms studied on simulated data, with an interactive "
                 "nearest-neighbour map, a comparison of all scores and links to six topic pages.", "index", body)


def build(output: Path = OUTPUT) -> list[Path]:
    """Write all pages and their files, and return the pages."""
    assets = output / "assets"
    if assets.exists():
        shutil.rmtree(assets)
    folder = assets / "figures"
    folder.mkdir(parents=True)
    for file in ("site.css", "site.js"):
        shutil.copyfile(ASSETS / file, assets / file)
    (output / ".nojekyll").touch()
    pages = {"index": index_page(folder), "data": data_page(folder)} | {g.key: group_page(g, folder) for g in GROUPS}
    for key, text in pages.items():
        (output / f"{key}.html").write_text(text, encoding="utf-8")
    return [output / f"{key}.html" for key in pages]
