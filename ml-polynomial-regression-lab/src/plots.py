"""Figures shared by reports and notebooks."""
import matplotlib.pyplot as plt
import numpy as np

from .models import time_folds


def style():
    plt.rcParams.update({"figure.figsize":(10,4.5), "figure.dpi":110,
        "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
        "grid.alpha":0.2,"axes.titleweight":"bold","savefig.bbox":"tight"})


def series(df):
    fig, ax = plt.subplots()
    ax.plot(df.date, df.co2_ppm, color="#147d92", lw=1.4)
    ax.axvline(df.date.iloc[240], color="#d66b32", ls="--", label="Holdout begins")
    ax.set(title="Synthetic CO₂ • 300 monthly observations", ylabel="Simulated CO₂ (ppm)", xlabel="Date")
    ax.legend()
    return fig


def components(truth):
    fig, axes = plt.subplots(3,1,figsize=(10,7),sharex=True)
    for ax, col, color in zip(axes, ["trend_ppm","seasonal_ppm","noise_ppm"], ["#147d92","#d66b32","#667085"], strict=True):
        ax.plot(truth.date, truth[col], color=color)
        ax.set_ylabel(col.replace("_ppm", "")+" (ppm)")
    axes[0].set_title("Known simulation components • diagnostic use only")
    fig.tight_layout()
    return fig


def folds(train):
    fig, ax=plt.subplots(figsize=(10,4))
    for i,(a,b) in enumerate(time_folds(len(train)),1):
        ax.plot(train.date.iloc[a],np.full(len(a),i),lw=10,color="#147d92",label="Training" if i==1 else None)
        ax.plot(train.date.iloc[b],np.full(len(b),i),lw=10,color="#d66b32",label="Validation" if i==1 else None)
    ax.set(yticks=[1,2,3,4],ylabel="Expanding fold",xlabel="Date",title="Chronological validation • training period only")
    ax.legend()
    return fig


def degree_curve(cv):
    frame=cv[cv.model.str.startswith("Polynomial")].copy()
    frame["degree"]=frame.model.str.extract(r"d=(\d+)").astype(int)
    frame=frame.sort_values("degree")
    fig,ax=plt.subplots()
    ax.plot(frame.degree,frame.train_rmse,"o-",label="Training RMSE")
    ax.plot(frame.degree,frame.cv_rmse,"o-",label="Forward-validation RMSE")
    ax.set(yscale="log",xlabel="Polynomial degree",ylabel="RMSE (ppm), log scale",title="Lower training error can hide unstable extrapolation")
    ax.legend()
    return fig


def predictions(test, predictions, winner):
    fig,ax=plt.subplots()
    ax.plot(test.date,test.co2_ppm,color="#182230",label="Synthetic observations",lw=1.5)
    for name in ["Polynomial d=1","Polynomial d=2",winner]:
        ax.plot(test.date,predictions[name],label=name,lw=2)
    ax.set(title="Five-year holdout • fixed-origin predictions",xlabel="Date",ylabel="Simulated CO₂ (ppm)")
    ax.legend(fontsize=8)
    return fig


def residuals(test,prediction):
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    error=test.co2_ppm.to_numpy()-np.asarray(prediction)
    axes[0].plot(test.date,error,color="#147d92")
    axes[0].axhline(0,color="grey",ls="--")
    axes[0].set(title="Selected model: residual over time",ylabel="Actual − predicted (ppm)")
    axes[1].scatter(prediction,error,color="#d66b32",s=18)
    axes[1].axhline(0,color="grey",ls="--")
    axes[1].set(title="Residual versus prediction",xlabel="Prediction (ppm)")
    fig.tight_layout()
    return fig
