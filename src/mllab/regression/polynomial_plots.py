"""Figures shared by reports and notebooks."""
import matplotlib.pyplot as plt
import numpy as np

from ..plots import AQUA, AXIS, BLUE, INK, INK_SOFT, ORANGE, apply_style
from .polynomial import time_folds


def style():
    """Shared repository style, with wider figures for the time series."""
    apply_style()
    plt.rcParams["figure.figsize"] = (10, 4.5)


def series(df):
    fig, ax = plt.subplots()
    ax.plot(df.date, df.co2_ppm, color=BLUE, lw=1.4)
    ax.axvline(df.date.iloc[240], color=ORANGE, ls="--", label="Holdout begins")
    ax.set(title="Synthetic CO₂ • 300 monthly observations", ylabel="Simulated CO₂ (ppm)", xlabel="Date")
    ax.legend()
    return fig


def components(truth):
    fig, axes = plt.subplots(3,1,figsize=(10,7),sharex=True)
    for ax, col, color in zip(axes, ["trend_ppm","seasonal_ppm","noise_ppm"], [BLUE, ORANGE, INK_SOFT], strict=True):
        ax.plot(truth.date, truth[col], color=color)
        ax.set_ylabel(col.replace("_ppm", "")+" (ppm)")
    axes[0].set_title("Known simulation components • diagnostic use only")
    fig.tight_layout()
    return fig


def folds(train):
    fig, ax=plt.subplots(figsize=(10,4))
    for i,(a,b) in enumerate(time_folds(len(train)),1):
        ax.plot(train.date.iloc[a],np.full(len(a),i),lw=10,color=BLUE,label="Training" if i==1 else None)
        ax.plot(train.date.iloc[b],np.full(len(b),i),lw=10,color=ORANGE,label="Validation" if i==1 else None)
    ax.set(yticks=[1,2,3,4],ylabel="Expanding fold",xlabel="Date",title="Chronological validation • training period only")
    ax.legend()
    return fig


def degree_curve(cv):
    frame=cv[cv.model.str.startswith("Polynomial")].copy()
    frame["degree"]=frame.model.str.extract(r"d=(\d+)").astype(int)
    frame=frame.sort_values("degree")
    fig,ax=plt.subplots()
    ax.plot(frame.degree,frame.train_rmse,"o-",color=ORANGE,label="Training RMSE")
    ax.plot(frame.degree,frame.cv_rmse,"o-",color=BLUE,label="Forward-validation RMSE")
    ax.set(yscale="log",xlabel="Polynomial degree",ylabel="RMSE (ppm), log scale",title="Lower training error can hide unstable extrapolation")
    ax.legend()
    return fig


def predictions(test, predictions, winner):
    fig,ax=plt.subplots()
    ax.plot(test.date,test.co2_ppm,color=INK,label="Synthetic observations",lw=1.5)
    for name, color in zip(["Polynomial d=1","Polynomial d=2",winner], (ORANGE, AQUA, BLUE), strict=True):
        ax.plot(test.date,predictions[name],label=name,lw=2,color=color)
    ax.set(title="Five-year holdout • fixed-origin predictions",xlabel="Date",ylabel="Simulated CO₂ (ppm)")
    ax.legend(fontsize=8)
    return fig


def residuals(test,prediction):
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    error=test.co2_ppm.to_numpy()-np.asarray(prediction)
    axes[0].plot(test.date,error,color=BLUE)
    axes[0].axhline(0,color=AXIS,ls="--")
    axes[0].set(title="Selected model: residual over time",ylabel="Actual − predicted (ppm)")
    axes[1].scatter(prediction,error,color=ORANGE,s=18)
    axes[1].axhline(0,color=AXIS,ls="--")
    axes[1].set(title="Residual versus prediction",xlabel="Prediction (ppm)")
    fig.tight_layout()
    return fig
