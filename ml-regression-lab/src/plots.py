"""Projedeki grafikler. Her fonksiyon bir Figure döndürür; kaydetmek isteğe bağlıdır."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PRIMARY = "#2563eb"
SECONDARY = "#f97316"
NEUTRAL = "#6b7280"
TARGET_LABEL = "Medyan konut değeri (100.000 USD)"


def _save(fig, path: Path | str | None):
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_target_distribution(y, path=None):
    """1. Hedef değişkenin dağılımı (5.0 civarındaki üst sınır yığılmasına dikkat)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(y, bins=60, color=PRIMARY, alpha=0.85)
    ax.axvline(np.max(y), color=SECONDARY, ls="--", lw=1.5, label=f"Üst sınır ≈ {np.max(y):.2f}")
    ax.set(xlabel=TARGET_LABEL, ylabel="Blok grubu sayısı", title="Hedef değişkenin dağılımı")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)


def plot_simple_regression(x, y, model, feature_name="MedInc", path=None, sample=5000, seed=42):
    """2. Gelir–konut değeri saçılım grafiği ve tek değişkenli regresyon doğrusu."""
    x, y = np.asarray(x), np.asarray(y)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=min(sample, len(x)), replace=False)
    grid = np.linspace(x.min(), x.max(), 200)
    line = model.predict(pd.DataFrame({feature_name: grid}))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(x[idx], y[idx], s=6, alpha=0.25, color=NEUTRAL, label="Eğitim verisi (örneklem)")
    lin = model.named_steps["model"] if hasattr(model, "named_steps") else model
    ax.plot(grid, line, color=SECONDARY, lw=2.5,
            label=f"ŷ = {lin.intercept_:.2f} + {lin.coef_[0]:.2f}·{feature_name}")
    ax.set(xlabel="Medyan gelir (10.000 USD)", ylabel=TARGET_LABEL,
           title="Tek değişkenli regresyon: gelir → konut değeri")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)


def plot_actual_vs_predicted(y_true, y_pred, title="Gerçek değer – tahmin", path=None):
    """3. Gerçek değer–tahmin grafiği. Noktalar y = x doğrusuna ne kadar yakınsa o kadar iyi."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_true, y_pred, s=6, alpha=0.25, color=PRIMARY)
    ax.plot([lo, hi], [lo, hi], color=SECONDARY, lw=2, label="Mükemmel tahmin (y = x)")
    ax.set(xlabel="Gerçek değer", ylabel="Tahmin", title=title)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)


def plot_residuals(y_true, y_pred, title="Tahmin – residual", path=None):
    """4. Tahmin–residual grafiği: model nerelerde sistematik hata yapıyor?"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(y_pred, residuals, s=6, alpha=0.25, color=PRIMARY)
    ax.axhline(0, color=SECONDARY, lw=2)
    ax.set(xlabel="Tahmin", ylabel="Residual (gerçek − tahmin)", title=title)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)


def plot_metric_comparison(metrics: pd.DataFrame, path=None):
    """5. Baseline, basit ve çoklu regresyonun test hatası karşılaştırması (MAE ve RMSE)."""
    models = metrics["model"].tolist()
    x = np.arange(len(models))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    b1 = ax.bar(x - w / 2, metrics["test_mae"], w, label="MAE", color=PRIMARY)
    b2 = ax.bar(x + w / 2, metrics["test_rmse"], w, label="RMSE", color=SECONDARY)
    ax.bar_label(b1, fmt="%.3f", fontsize=8, padding=2)
    ax.bar_label(b2, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, models)
    ax.set(ylabel="Hata (100.000 USD)", title="Test seti hata karşılaştırması (düşük daha iyi)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)


def plot_loss_curves(histories: dict[str, list[float]], title="Loss – iterasyon", path=None, log=True):
    """6. Gradient descent: farklı ayarlar için iterasyon–loss eğrileri."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for label, hist in histories.items():
        ax.plot(np.arange(1, len(hist) + 1), hist, lw=2, label=label)
    if log:
        ax.set_yscale("log")
    ax.set(xlabel="İterasyon", ylabel="MSE loss (eğitim)", title=title)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)
