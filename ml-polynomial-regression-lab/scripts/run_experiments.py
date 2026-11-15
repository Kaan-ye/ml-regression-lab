"""Generate data, select using time CV, then evaluate a fixed holdout."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import plots
from src.data import ROOT, generate_data, split_data
from src.models import candidates, compare_cv, metrics


def main():
    report=ROOT/"reports"
    figures=report/"figures"
    figures.mkdir(parents=True,exist_ok=True)
    df,truth=generate_data()
    df.to_csv(ROOT/"data/synthetic_co2.csv",index=False)
    truth.to_csv(ROOT/"data/generator_truth.csv",index=False)
    train,test=split_data(df)
    cv,folds=compare_cv(train)
    cv.to_csv(report/"cv_summary.csv",index=False)
    folds.to_csv(report/"cv_folds.csv",index=False)
    winner=cv.iloc[0].model
    predictions={}
    results=[]
    for name,estimator in candidates().items():
        fitted=clone(estimator).fit(train[["month_index"]],train.co2_ppm)
        prediction=fitted.predict(test[["month_index"]])
        predictions[name]=prediction
        results.append({"model":name,"selected_by_cv":name==winner,**metrics(test.co2_ppm,prediction)})
    # Repeat the final observed calendar year for the whole horizon, without future updates.
    predictions["Seasonal naive"]=np.tile(train.co2_ppm.iloc[-12:].to_numpy(),5)
    results.append({"model":"Seasonal naive","selected_by_cv":False,**metrics(test.co2_ppm,predictions["Seasonal naive"])})
    results=pd.DataFrame(results)
    results.to_csv(report/"test_metrics.csv",index=False)
    pd.DataFrame({"date":test.date.to_numpy(),"actual":test.co2_ppm.to_numpy(),**predictions}).to_csv(report/"test_predictions.csv",index=False)
    (report/"selection.json").write_text(json.dumps({"selected_model":winner,"criterion":"mean forward-validation RMSE", "seed":42},indent=2))
    plots.style()
    for name,fig in [
        ("01_series",plots.series(df)),("02_components",plots.components(truth)),
        ("03_cv_splits",plots.folds(train)),("04_degree_errors",plots.degree_curve(cv)),
        ("05_test_predictions",plots.predictions(test,predictions,winner)),
        ("06_residuals",plots.residuals(test,predictions[winner]))]:
        fig.savefig(figures/f"{name}.png",dpi=150)
        plt.close(fig)
    lines=["| Model | Selected by CV | Test MAE | Test RMSE | Test R² |", "|---|---|---:|---:|---:|"]
    for row in results.itertuples():
        lines.append(f"| {row.model} | {'Yes' if row.selected_by_cv else ''} | {row.mae:.3f} | {row.rmse:.3f} | {row.r2:.3f} |")
    table="\n".join(lines)
    (report/"RESULTS.md").write_text(table+"\n")
    selected=results.loc[results.selected_by_cv].iloc[0]
    findings=(f"# Findings\n\nSelected using training-only CV: **{winner}**. "
        f"Holdout RMSE: **{selected.rmse:.3f} ppm**; MAE: **{selected.mae:.3f} ppm**.\n\n"
        "The data generator deliberately contains a quadratic trend and annual seasonality. "
        "A compatible model has a structural advantage; these scores are not evidence of real climate forecasting skill. "
        "Compare the degree-error plot: increasing complexity can reduce training error while worsening forward validation. "
        "The 24-month CV horizon is shorter than the 60-month holdout horizon. "
        "All holdout scores are reported transparently, but they did not select the winner.\n")
    (report/"FINDINGS.md").write_text(findings)
    readme=ROOT/"README.md"
    if readme.exists():
        import re
        s=readme.read_text()
        s=re.sub(r"<!-- RESULTS:START -->.*?<!-- RESULTS:END -->",lambda _:"<!-- RESULTS:START -->\n"+table+"\n<!-- RESULTS:END -->",s,flags=re.S)
        readme.write_text(s)
    print(findings)
    print(results.round(4).to_string(index=False))


if __name__=="__main__":
    main()
