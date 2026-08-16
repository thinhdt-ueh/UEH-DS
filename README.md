# UEH-DS

A Python web application for statistics & econometrics — University of Economics Ho Chi Minh City (UEH).

Upload a dataset and run a broad range of models through a Streamlit UI: linear
models, panel data, time series, volatility/GARCH, regime switching, discrete
choice, causal inference, survival analysis, shrinkage/ML, and
simulation/bootstrap.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Open the **Data** page first to upload a CSV/Excel file or load one of the
bundled sample datasets (`sample_data/`), then open any model category from
the sidebar.

## Run with Docker

```bash
docker compose up --build
```

Then open **http://localhost:8501**. The first build compiles CmdStan
(Prophet's Stan backend) and installs several heavy ML libraries (torch,
xgboost, lightgbm, catboost, shap, umap-learn) — expect it to take several
minutes and produce a multi-GB image. Subsequent builds are cached and much
faster unless `requirements.txt` changes.

To develop with live code reload instead of rebuilding the image on every
change, uncomment the `volumes:` line in `docker-compose.yml` and run
`docker compose up` again.

To stop: `docker compose down`. To rebuild from scratch after a dependency
change: `docker compose build --no-cache`.

## Windows desktop launcher

For users without a dev setup: download `UEH-DS-Launcher.zip` from the
[latest release](https://github.com/thinhdt-ueh/UEH-DS/releases), unzip it
anywhere, and run `UEH-DS-Launcher.exe`. It auto-detects an installed Python
3.10+ on the machine (no bundled interpreter, no fixed path), and on first
run creates a private `.venv_runtime/` next to itself and installs the app's
dependencies into it — see `launcher_autopy.py`.

## Tests

```bash
pytest
```

`tests/test_models_smoke.py` runs every model function on the bundled sample
data and asserts it returns a populated result — a fast check against
import/signature/library-version breakage.

## Notes on custom implementations

Most models are thin wrappers around mature, widely-used libraries
(`statsmodels`, `linearmodels`, `arch`, `lifelines`, `scikit-learn`). A few
models have no vetted Python package and are implemented in-house:

- Dynamic Panel GMM (Arellano-Bond / Blundell-Bond) — one-step GMM with
  collapsed instruments.
- Panel VAR — within-transformation (LSDV) panel VAR.
- Panel Cointegration (Pedroni/Kao style) — residual-based ADF tests with a
  normal approximation instead of exact tabulated critical values.
- ARFIMA — GPH fractional-differencing estimate + ARMA on the differenced
  series.
- Tobit — maximum-likelihood censored-normal regression via `scipy.optimize`.
- Heckman selection — two-step Probit + OLS with inverse Mills ratio.
- PSM — nearest-neighbor matching on estimated propensity scores.
- RDD — local polynomial regression around the cutoff.

Every page for these models shows an in-app warning. Validate results against
Stata/R before using them in a publication.

## Project layout

- `app.py` — entry point / landing page.
- `core/` — shared Streamlit-facing helpers (session state, data I/O, result
  rendering, formula builders, diagnostic plots).
- `models/` — pure-Python model-running functions (no Streamlit dependency),
  one file per category, each returning a `core.model_result.ModelResult`.
- `pages/` — one Streamlit page per model category; thin UI over `models/`.
- `sample_data/` — bundled synthetic datasets (see `scripts/generate_sample_data.py`).
- `tests/` — smoke tests over every model function.
