# Setup and publishing

## Read the saved results

Extract the ZIP and open `reports/notebooks/01_synthetic_data_eda.html` in a browser.
Continue through 02, 03 and 04. No Python is needed for viewing saved plots/tables.
Editable notebooks live in `notebooks/` and already contain their outputs.

## Install and rerun

Use Python 3.10 or newer. From the project root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts/run_experiments.py
.venv\Scripts\python.exe scripts/render_notebooks.py
.venv\Scripts\python.exe -m pytest
```

macOS/Linux: use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.
The environment is invoked directly, so no PowerShell execution-policy change is needed.
Use `--no-cache-dir` with pip if you want to avoid its package-download cache.

`run_experiments.py` regenerates data, CV scores, final scores, predictions, figures,
findings and README result table. Changing the generator changes the experiment;
rerun both scripts to keep saved notebooks consistent.

In this hosted build, kernel sockets are restricted. Delivered notebooks are
executed in fresh per-notebook IPython processes via the fallback below. The
standard Jupyter socket execution route is provided for local use but was not
validated in this environment:

```bash
python scripts/execute_inprocess.py notebooks/01_synthetic_data_eda.ipynb
python scripts/execute_inprocess.py notebooks/02_linear_vs_polynomial.ipynb
python scripts/execute_inprocess.py notebooks/03_seasonality_regularization.ipynb
python scripts/execute_inprocess.py notebooks/04_evaluation_and_limits.ipynb
```

## Publish as a NEW repository

This is separate from `ml-regression-lab`. Create an empty GitHub repository named
`ml-polynomial-regression-lab`. Do not add a generated README or licence on GitHub.
In your local project folder (where README.md is directly visible):

```bash
git init
git add .
git commit -m "Add synthetic CO2 polynomial regression study"
git branch -M main
```

Copy the repository URL from your own GitHub page and run `git remote add origin`
followed by that URL. Then run:

```bash
git push -u origin main
```

For subsequent updates use `git add .`, `git commit -m "Update experiments"`, and
`git push`. Never delete `.git`. Avoid nesting the project folder inside itself.

## Troubleshooting

- `src` import fails: run commands from the project root.
- Empty outputs after edits: run all cells and save, or rerun the export script.
- Different scores: compare versions in `reports/environment.txt` and use seed 42.
- Dataset missing: run `scripts/run_experiments.py`; it creates the CSV locally.
