# Setup guide

From an unzipped folder to a published repository, in order. Commands are given
for Windows PowerShell first, then macOS/Linux.

---

## Step 1 — Put the folder where it belongs

Keep projects in one parent folder, with each repository as a direct child:

```
D:\ml-projects\
└── ml-regression-lab\        ← this repository
```

Open `ml-regression-lab` and confirm you see `README.md`, `src/` and
`notebooks/` **directly** inside it. If instead there is another
`ml-regression-lab` folder nested inside, move the inner contents up one level —
a double-nested folder breaks every relative path in the project.

## Step 2 — Install Python and Git

- **Python 3.10 or newer** — <https://www.python.org/downloads/>. On Windows,
  tick *"Add python.exe to PATH"* during installation.
- **Git** — <https://git-scm.com/downloads>.

Verify both:

```powershell
python --version
git --version
```

## Step 3 — Create a virtual environment

A virtual environment keeps this project's packages separate from everything
else on the machine. It lives in `.venv/`, which is git-ignored.

**Windows (PowerShell)**

```powershell
cd D:\ml-projects\ml-regression-lab
python -m venv .venv
.venv\Scripts\activate
```

> If PowerShell reports that running scripts is disabled, run this once and try
> again: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**macOS / Linux**

```bash
cd ~/ml-projects/ml-regression-lab
python3 -m venv .venv
source .venv/bin/activate
```

The prompt now starts with `(.venv)`. Activate it in every new terminal session
before working on the project.

## Step 4 — Install the dependencies

```bash
pip install -r requirements.txt
```

## Step 5 — Run the experiments

```bash
python scripts/run_experiments.py
```

The first run downloads the dataset (a few MB) into `data/`; later runs read it
from there. When it finishes you will have:

- `reports/metrics.csv` — cross-validation and test scores
- `reports/coefficients.csv` — standardised coefficients
- `reports/RESULTS.md` — the same scores as a markdown table
- `reports/figures/*.png` — seven figures

## Step 6 — Run the tests

```bash
pytest
```

All 26 tests should pass. They use a small synthetic frame rather than the real
dataset, so they run in seconds and need no network connection.

## Step 7 — Run the notebooks and save their output

```bash
jupyter lab
```

Open `notebooks/` and work through `01`, `02`, `03` in order. In each one choose
**Run → Run All Cells**, wait for it to finish, then **save**.

This step matters for a portfolio repository: saving a notebook stores its
tables and figures inside the `.ipynb` file, and GitHub renders them. A visitor
then sees your results without installing anything. An unexecuted notebook shows
only code.

## Step 8 — Fill in the README

Three edits, all in `README.md`:

1. **Results table** — replace the block between `<!-- RESULTS:START -->` and
   `<!-- RESULTS:END -->` with the contents of `reports/RESULTS.md`.
2. **Findings** — write three to five bullets from your own numbers. Say what
   each model bought over the previous one and where the model fails. Point at
   the specific bands in the residual table rather than describing the errors in
   general terms.
3. **Placeholders** — replace every `YOUR-USERNAME` with your GitHub username
   (it appears in the badges and in the clone command), and replace
   `YOUR NAME` in `LICENSE` with your own name.

## Step 9 — Create the repository on GitHub

On <https://github.com> choose **+ → New repository**:

| Field | Value |
|---|---|
| Repository name | `ml-regression-lab` |
| Description | `Comparing regression models on California Housing — from a mean baseline and linear regression (incl. gradient descent from scratch) to Ridge, Lasso, trees and boosting, on identical splits and metrics.` |
| Visibility | **Public** |
| Add a README / .gitignore / licence | **Leave all three unticked** |

Those files already exist here; creating them again causes a conflict on the
first push.

## Step 10 — Push

Set your identity once per machine:

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

Then, from the project folder:

```bash
git init
git add .
git commit -m "Linear regression on California Housing: baseline, simple, multiple, gradient descent"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/ml-regression-lab.git
git push -u origin main
```

A browser window opens for GitHub sign-in on the first push; afterwards the
credentials are remembered.

Check the repository page: the README should render with its figures, and the
**Actions** tab should show the test workflow running.

## Step 11 — Finish the repository page

On the repository page, next to **About**, click the gear icon and add topics so
the project is discoverable:

```
machine-learning  regression  linear-regression  scikit-learn
numpy  gradient-descent  california-housing  data-science
```

---

## Adding the next model

Each new model goes into this same repository, not a new one — that is what
makes the comparison table meaningful.

1. Add an `Experiment` to `build_experiments()` in
   [`src/train.py`](../src/train.py). It is picked up automatically by the
   cross-validation, the test evaluation and the comparison figure.
2. Add a notebook, for example `notebooks/04_ridge_lasso.ipynb`.
3. Add a test if the model brings new code of its own.
4. Re-run and commit:

   ```bash
   python scripts/run_experiments.py
   pytest
   git add .
   git commit -m "Add Ridge and Lasso"
   git push
   ```

5. Update the results table and tick the roadmap item in `README.md`.

Small, focused commits show how the project developed — far more informative to
a reader than one large commit at the end.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the repository root, with `.venv` activated |
| `python` not recognised (Windows) | Reinstall Python with *"Add python.exe to PATH"* ticked |
| Activation blocked in PowerShell | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then reopen the terminal |
| Download of the dataset fails | Check the connection, then delete `data/` and run the script again |
| Notebook figures look unstyled | The first cell must run: it calls `plots.apply_style()` |
| `error: remote origin already exists` | `git remote set-url origin <your-url>` |
| Push rejected as non-fast-forward | The GitHub repository was created with a README; either start from an empty one or run `git pull --rebase origin main` first |
