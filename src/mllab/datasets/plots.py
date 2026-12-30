"""One figure per generated dataset, each showing the structure put in by its generator."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import DATA_DIR, REPORTS_DIR
from ..plots import AQUA, AXIS, BLUE, INK, INK_SOFT, ORANGE, SERIES
from . import digits, fruits, habitats, loans, messages

SIZE = (7, 4.4)


def _scatter(df, x, y, group, names, title, colors=SERIES, size=12):
    fig, ax = plt.subplots(figsize=SIZE)
    for name, color in zip(names, colors, strict=False):
        rows = df[df[group] == name]
        ax.scatter(rows[x], rows[y], s=size, color=color, alpha=0.7, linewidths=0, label=str(name))
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), markerscale=1.6)
    return fig, ax


def _bars(values: pd.Series, title: str, xlabel: str, fmt: str = "{:.0%}", color=BLUE):
    fig, ax = plt.subplots(figsize=SIZE)
    bars = ax.barh(values.index, values, color=color, height=0.65)
    ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=4, color=INK_SOFT)
    ax.invert_yaxis()
    ax.margins(x=0.14)
    ax.set(title=title, xlabel=xlabel)
    ax.grid(axis="y", visible=False)
    return fig


def _correlation(df: pd.DataFrame, title: str, ticks: list[tuple[float, str]]):
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    image = ax.imshow(df.corr(), cmap="RdBu_r", vmin=-1, vmax=1)
    positions, names = zip(*ticks, strict=True)
    ax.set_xticks(positions, names, rotation=35, ha="right")
    ax.set_yticks(positions, names)
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Correlation")
    return fig


def housing(df):
    fig, ax = plt.subplots(figsize=SIZE)
    cells = ax.hexbin(df["x_km"], df["y_km"], C=df["median_house_value"], gridsize=24, mincnt=3, cmap="Blues",
                      linewidths=0.3)
    fig.colorbar(cells, ax=ax, label="Mean house value ($100,000s)")
    ax.set(xlabel="East (km)", ylabel="North (km)", title="Two city centres raise the prices around them")
    ax.grid(False)
    return fig


def co2(df):
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot(pd.to_datetime(df["date"]), df["co2_ppm"], color=BLUE, lw=1.4)
    ax.set(ylabel="Simulated CO₂ (ppm)", title="A curved trend, a yearly cycle and noise")
    return fig


def sensors(df):
    groups = ["temperature", "pressure", "flow", "vibration"]
    ticks = [(5 * i + 2, name) for i, name in enumerate(groups)] + [(34.5, "30 noise channels")]
    return _correlation(df.drop(columns="product_strength"), "Sensors of one group are near copies", ticks)


def churn(df):
    rate = df.groupby(["support_calls", "annual_contract"])["churned"].agg(["mean", "size"]).reset_index()
    fig, ax = plt.subplots(figsize=SIZE)
    for contract, color, name in ((0, ORANGE, "Monthly contract"), (1, BLUE, "Annual contract")):
        rows = rate[(rate["annual_contract"] == contract) & (rate["size"] >= 30)]
        ax.plot(rows["support_calls"], 100 * rows["mean"], color=color, marker="o", label=name)
    ax.set(xlabel="Support calls in three months", ylabel="Customers who left (%)", ylim=(0, None),
           title="Support calls raise churn, annual contracts lower it")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.legend()
    return fig


def habitats_map(df):
    fig, ax = _scatter(df, "temperature_c", "rainfall_mm", "species", habitats.SPECIES,
                       "One species lives in an island, two share a wavy border", (ORANGE, BLUE, AQUA))
    ax.set(xlabel="Temperature (°C)", ylabel="Rainfall (mm)")
    return fig


def message_words(df):
    words = messages.SPAM_WORDS[:6] + messages.NORMAL_WORDS[:6]
    texts = df["message"].str.split().map(set)
    share = {
        label: [100 * texts[df["is_spam"] == spam].map(lambda t, w=w: w in t).mean() for w in words]
        for label, spam in (("Spam", 1), ("Normal", 0))
    }
    x = np.arange(len(words))
    fig, ax = plt.subplots(figsize=SIZE)
    ax.bar(x - 0.2, share["Spam"], 0.38, color=ORANGE, label="Spam")
    ax.bar(x + 0.2, share["Normal"], 0.38, color=BLUE, label="Normal")
    ax.set_xticks(x, words, rotation=35, ha="right")
    ax.set(ylabel="Messages with the word (%)", title="Some words are typical of spam, others of normal mail")
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.2)
    ax.legend(loc="upper center", ncol=2)
    return fig


def inspection(df):
    named = df.assign(result=np.where(df["passed"] == 1, "Passed", "Rejected"))
    fig, ax = _scatter(named, "length_error_um", "angle_error_mrad", "result", ["Passed", "Rejected"],
                       "Accepted parts form a banana")
    ax.set(xlabel="Length error (µm)", ylabel="Angle error (mrad)")
    return fig


def loan_rules(df):
    rule = pd.Series(loans.true_probability(df), index=df.index)
    names = {0.80: "2+ missed payments", 0.75: "High debt, low income", 0.35: "New in the job",
             0.25: "High debt, higher income", 0.06: "Everyone else"}
    rate = df["defaulted"].groupby(rule).mean()
    return _bars(pd.Series({names[p]: rate[p] for p in names}), "Five rules decide the default risk",
                 "Share of loans not repaid")


def machines(df):
    bands = pd.cut(df["temperature_c"], [-np.inf, 58, 62, 66, 70, 74, 78, 82, np.inf])
    rate = 100 * df.groupby(bands, observed=True)["failed"].mean()
    names = ["<58", "58–62", "62–66", "66–70", "70–74", "74–78", "78–82", ">82"]
    fig, ax = plt.subplots(figsize=SIZE)
    bars = ax.bar(names, rate, color=BLUE, width=0.7)
    ax.bar_label(bars, fmt="%.0f", padding=3, color=INK_SOFT)
    ax.set(xlabel="Temperature (°C)", ylabel="Machines that failed (%)", title="Too cold and too hot are both dangerous")
    ax.grid(axis="x", visible=False)
    return fig


def bikes(df):
    dry = df[df["rain_mm"] == 0]
    fig, ax = plt.subplots(figsize=SIZE)
    for weekend, color, name in ((0, BLUE, "Working day"), (1, ORANGE, "Weekend")):
        ax.plot(dry[dry["weekend"] == weekend].groupby("hour")["rentals"].mean(), color=color, marker="o",
                ms=4, label=name)
    ax.set(xlabel="Hour of day", ylabel="Mean rentals (dry hours)", title="Commuters on working days, leisure at weekends")
    ax.legend(loc="upper left")
    return fig


def customers(df):
    fig, ax = _scatter(df, "visits_per_month", "basket_usd", "true_group", sorted(df["true_group"].unique()),
                       "Four hidden customer segments")
    ax.set(xlabel="Visits per month", ylabel="Basket ($)")
    return fig


def leaves(df):
    named = df.assign(name="Family " + df["family"].astype(str))
    fig, ax = _scatter(named, "length_cm", "width_cm", "name", sorted(named["name"].unique()),
                       "Seven species inside three families", size=26)
    for species, rows in df.groupby("true_group"):
        ax.annotate(species, (rows["length_cm"].mean(), rows["width_cm"].mean()), color=INK, weight="bold",
                    ha="center", va="center", bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8})
    ax.set(xlabel="Length (cm)", ylabel="Width (cm)")
    return fig


def deliveries(df):
    palette = {"ring road": BLUE, "centre": ORANGE, "river": AQUA, "noise": AXIS}
    fig, ax = _scatter(df, "x_km", "y_km", "true_group", list(palette), "A ring road, a centre, a river and stray addresses",
                       list(palette.values()))
    ax.set(xlabel="East (km)", ylabel="North (km)")
    return fig


def crystals(df):
    fig, ax = _scatter(df, "length_mm", "width_mm", "true_group", sorted(df["true_group"].unique()),
                       "Two tilted clouds that touch, and a round one")
    ax.set(xlabel="Length (mm)", ylabel="Width (mm)")
    return fig


def scores(df):
    tests = df.loc[:, ~df.columns.str.startswith("true_")]
    return _correlation(tests, "Twelve tests, three hidden abilities", list(enumerate(tests.columns)))


def grains(df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    views = [("length", "mass", "Size hides the variety"), ("size-free", "gloss", "Proportions reveal part of it")]
    free = df.assign(**{"size-free": df["length"] - df["width"]})
    for ax, (x, y, title) in zip(axes, views, strict=True):
        for name, color in zip(sorted(df["variety"].unique()), SERIES, strict=False):
            rows = free[free["variety"] == name]
            ax.scatter(rows[x], rows[y], s=10, color=color, alpha=0.7, linewidths=0, label=name)
        ax.set(xlabel="Length minus width" if x == "size-free" else x.title(), ylabel=y.title(), title=title)
    handles, names = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, markerscale=1.6)
    return fig


def sounds(df):
    rows = df.sort_values("source", kind="stable")
    fig, ax = plt.subplots(figsize=SIZE)
    image = ax.imshow(rows.drop(columns="source"), aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4,
                      interpolation="nearest")
    counts = rows["source"].value_counts(sort=False)
    ends = counts.cumsum()
    ax.hlines(ends[:-1] - 0.5, -0.5, 29.5, color="white", lw=1.5)
    ax.set_yticks(ends - counts / 2, counts.index)
    ax.set(xlabel="Frequency band", title="Every source has its own pattern over 30 bands")
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Level")
    return fig


def fruit_line(df):
    named = df.assign(name=np.where(df["is_apple"] == 1, "Apple", "Pear"))
    fig, ax = _scatter(named, "weight_g", "redness", "name", ["Apple", "Pear"], "A straight line separates the fruits", size=18)
    weight = np.array([df["weight_g"].min(), df["weight_g"].max()])
    grid = np.linspace(-1, 2, 2_001)
    border = [grid[np.abs(fruits.line_score(pd.DataFrame({"weight_g": w, "redness": grid}))).argmin()] for w in weight]
    ax.plot(weight, border, color=INK, lw=1.4)
    ax.set(xlabel="Weight (g)", ylabel="Redness", ylim=(df["redness"].min() - 0.02, df["redness"].max() + 0.02))
    return fig


def digit_images(df):
    X, y = digits.split_xy(df)
    fig, axes = plt.subplots(3, 10, figsize=(9, 3.1))
    clean = np.pad(digits.patterns(), ((0, 0), (2, 3), (3, 4)))  # centred on the 12 x 12 canvas
    for digit in range(10):
        examples = X[y == digit].head(2).to_numpy().reshape(-1, digits.SIZE, digits.SIZE)
        for row, image in enumerate([clean[digit], *examples]):
            axes[row, digit].imshow(image, cmap="gray", vmin=0, vmax=1)
            axes[row, digit].set(xticks=[], yticks=[])
            axes[row, digit].grid(False)
    axes[0, 0].set_ylabel("Typed pattern", rotation=0, ha="right", va="center")
    axes[1, 0].set_ylabel("Generated", rotation=0, ha="right", va="center")
    axes[2, 0].set_ylabel("Generated", rotation=0, ha="right", va="center")
    fig.tight_layout(pad=0.4)
    return fig


FIGURES = {
    "housing": housing, "co2": co2, "sensors": sensors, "churn": churn, "habitats": habitats_map,
    "messages": message_words, "inspection": inspection, "loans": loan_rules, "machines": machines,
    "bikes": bikes, "customers": customers, "leaves": leaves, "deliveries": deliveries,
    "crystals": crystals, "scores": scores, "grains": grains, "sounds": sounds, "fruits": fruit_line,
    "digits": digit_images,
}


def draw(name: str):
    """Figure of one bundled dataset."""
    return FIGURES[name](pd.read_csv(DATA_DIR / f"synthetic_{name}.csv"))


def contact_sheet(names: list[str], columns: int = 3):
    """Saved figures of several datasets in one picture."""
    rows = -(-len(names) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, name in zip(axes.ravel(), names, strict=False):
        ax.imshow(plt.imread(REPORTS_DIR / "data" / "figures" / f"{name}.png"))
    fig.tight_layout(pad=0.5)
    return fig
