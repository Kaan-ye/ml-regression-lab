# Setup and viewing results

## View without installing

Extract the ZIP. Open `reports/notebooks/01_eda.html` in your browser; continue
through 02, 03 and 04. Tables and plots are embedded. For editable code, open the
`.ipynb` files in Jupyter. GitHub also renders their saved outputs.

## Windows — keep the project on D:

Put the extracted folder at `D:\ml-projects\ml-regression-lab`. Open PowerShell:

```powershell
cd D:\ml-projects\ml-regression-lab
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts/run_experiments.py
.venv\Scripts\python.exe scripts/render_notebooks.py
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m jupyterlab
```

Use Python 3.10 or later. These commands use the environment directly; PowerShell
activation and changes to execution policy are unnecessary. Pip caches may still
use your system drive; add `--no-cache-dir` to the install command if needed.

## macOS / Linux

```bash
cd ml-regression-lab
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/run_experiments.py
.venv/bin/python scripts/render_notebooks.py
.venv/bin/python -m pytest
.venv/bin/python -m jupyterlab
```

## Reproducibility and outputs

`run_experiments.py` regenerates CSV reports, seven PNG figures and the README
results table. `render_notebooks.py` starts a fresh kernel for each notebook,
executes every cell, saves the outputs back into the notebook and exports HTML.
It stops on errors instead of producing a supposedly successful blank notebook.
`reports/FINDINGS.md` describes the delivered run; update that interpretation if
you change data, splits or models. Tested dependency versions are recorded in
`reports/environment.txt`; `requirements.txt` gives supported minimums.

The first data load downloads California Housing. Later runs use `data/`.
The ZIP contains all computed outputs but excludes the dataset cache and virtual
environment. Tests use synthetic fixtures and need no dataset download.

## Update an existing GitHub repository

Copy the package contents into your existing repository folder, preserving its
`.git` directory. Review changes before committing:

```bash
git status
git diff --stat
git add README.md docs notebooks src scripts tests reports requirements.txt pyproject.toml .gitignore .github LICENSE
git commit -m "Complete regression study with executed notebooks and regularization"
git push
```

Do not delete the repository or reinitialise its history. Before a first-time
publication, set the MIT copyright holder in LICENSE to the intended owner;
this package uses a neutral project-contributor attribution.

## Troubleshooting

| Symptom | Action |
|---|---|
| Empty notebook outputs after editing | Run all cells, then save, or rerun `scripts/render_notebooks.py` |
| Jupyter kernel lacks packages | Launch Jupyter with the same environment Python used above |
| `src` cannot be imported | Run commands from the project root |
| Dataset download blocked | Restore a trusted scikit-learn cache in `data/`, or rerun with network access |
| GitHub notebook view temporarily fails | Download and open the accompanying HTML copy |
| Remote origin already exists | Inspect `git remote -v`; keep the existing correct remote |

## Execution used for this package

The hosted build environment disallows local kernel sockets. The delivered
notebooks were executed in separate fresh Python processes with IPython using
`scripts/execute_inprocess.py`, which captures actual text, tables and inline PNGs.
For the same socket-free route, run once per notebook:

```bash
python scripts/execute_inprocess.py notebooks/01_eda.ipynb
python scripts/execute_inprocess.py notebooks/02_linear_regression.ipynb
python scripts/execute_inprocess.py notebooks/03_gradient_descent.ipynb
python scripts/execute_inprocess.py notebooks/04_ridge_lasso.ipynb
```

The usual `render_notebooks.py` kernel workflow is provided for local Jupyter
installations; its socket-based launch could not be validated in this environment.
