"""Monte Carlo simulation and Bootstrap resampling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm

from core.model_result import ModelResult

ERROR_DISTS = {
    "Normal": lambda rng, n, scale: rng.normal(0, scale, n),
    "Student-t (df=3, heavy tails)": lambda rng, n, scale: rng.standard_t(3, n) * scale,
    "Uniform": lambda rng, n, scale: rng.uniform(-scale * np.sqrt(3), scale * np.sqrt(3), n),
}


def run_monte_carlo_ols(
    n_obs: int = 100,
    true_intercept: float = 1.0,
    true_slope: float = 2.0,
    error_sd: float = 1.0,
    error_dist: str = "Normal",
    n_simulations: int = 1000,
    random_state: int = 42,
) -> ModelResult:
    rng = np.random.default_rng(random_state)
    x = rng.normal(0, 1, n_obs)
    X = sm.add_constant(x)

    intercept_estimates = np.zeros(n_simulations)
    slope_estimates = np.zeros(n_simulations)
    ci_covers_slope = np.zeros(n_simulations, dtype=bool)

    for i in range(n_simulations):
        eps = ERROR_DISTS[error_dist](rng, n_obs, error_sd)
        y = true_intercept + true_slope * x + eps
        res = sm.OLS(y, X).fit()
        intercept_estimates[i] = res.params[0]
        slope_estimates[i] = res.params[1]
        ci = np.asarray(res.conf_int())[1]
        ci_covers_slope[i] = ci[0] <= true_slope <= ci[1]

    summary_stats = pd.DataFrame(
        {
            "true value": [true_intercept, true_slope],
            "mean estimate": [intercept_estimates.mean(), slope_estimates.mean()],
            "bias": [intercept_estimates.mean() - true_intercept, slope_estimates.mean() - true_slope],
            "MC std error": [intercept_estimates.std(ddof=1), slope_estimates.std(ddof=1)],
        },
        index=["intercept", "slope"],
    )

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=slope_estimates, nbinsx=40, name="Slope estimates"))
    fig.add_vline(x=true_slope, line_color="red", line_dash="dash", annotation_text="True slope")
    fig.update_layout(title=f"Monte Carlo sampling distribution of OLS slope ({n_simulations} simulations)")

    return ModelResult(
        title="Monte Carlo Simulation — OLS sampling distribution",
        summary_text=(
            f"Simulated y = {true_intercept} + {true_slope}*x + e, e ~ {error_dist}(sd={error_sd}), "
            f"n={n_obs}, {n_simulations} replications.\n"
            f"95% CI empirical coverage for the slope: {ci_covers_slope.mean() * 100:.1f}% (nominal 95%)."
        ),
        coef_table=summary_stats,
        stats={"Empirical 95% CI coverage (slope)": float(ci_covers_slope.mean()), "N simulations": n_simulations},
        fitted_model=None,
        plots={"Slope sampling distribution": fig},
    )


def run_bootstrap_ols(
    df: pd.DataFrame,
    dep_var: str,
    indep_vars: list[str],
    method: str = "Pairs (case) bootstrap",
    n_boot: int = 1000,
    block_size: int = 10,
    random_state: int = 42,
) -> ModelResult:
    sub = df[[dep_var] + indep_vars].dropna().reset_index(drop=True)
    y = sub[dep_var].astype(float).values
    X = sm.add_constant(sub[indep_vars].astype(float)).values
    n = len(sub)
    rng = np.random.default_rng(random_state)

    base_res = sm.OLS(y, X).fit()
    base_params = base_res.params
    base_resid = base_res.resid
    fitted = base_res.fittedvalues

    boot_params = np.zeros((n_boot, X.shape[1]))

    for b in range(n_boot):
        if method.startswith("Pairs"):
            idx = rng.integers(0, n, n)
            Xb, yb = X[idx], y[idx]
        elif method.startswith("Residual"):
            resampled_resid = rng.choice(base_resid, size=n, replace=True)
            yb = fitted + resampled_resid
            Xb = X
        else:  # Block bootstrap (for dependent/time-series data)
            n_blocks = int(np.ceil(n / block_size))
            starts = rng.integers(0, max(n - block_size, 1), n_blocks)
            idx = np.concatenate([np.arange(s, min(s + block_size, n)) for s in starts])[:n]
            Xb, yb = X[idx], y[idx]

        boot_params[b] = sm.OLS(yb, Xb).fit().params

    names = ["const"] + indep_vars
    boot_se = boot_params.std(axis=0, ddof=1)
    boot_ci_lower = np.percentile(boot_params, 2.5, axis=0)
    boot_ci_upper = np.percentile(boot_params, 97.5, axis=0)
    asym_ci = np.asarray(base_res.conf_int())

    comparison = pd.DataFrame(
        {
            "coef": np.asarray(base_params),
            "asymptotic_se": np.asarray(base_res.bse),
            "bootstrap_se": boot_se,
            "asymptotic_CI_lower": asym_ci[:, 0],
            "asymptotic_CI_upper": asym_ci[:, 1],
            "bootstrap_CI_lower (percentile)": boot_ci_lower,
            "bootstrap_CI_upper (percentile)": boot_ci_upper,
        },
        index=names,
    )

    slope_idx = 1 if X.shape[1] > 1 else 0
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=boot_params[:, slope_idx], nbinsx=40, name=f"Bootstrap dist. of {names[slope_idx]}"))
    fig.add_vline(x=np.asarray(base_params)[slope_idx], line_color="red", line_dash="dash", annotation_text="Point estimate")
    fig.update_layout(title=f"Bootstrap sampling distribution — {names[slope_idx]} ({method})")

    return ModelResult(
        title=f"Bootstrap — {method}",
        summary_text=(
            f"{n_boot} bootstrap replications on an OLS regression of {dep_var} on {', '.join(indep_vars)}.\n"
            "Compares asymptotic (analytic) standard errors/CIs against bootstrap standard errors and "
            "percentile confidence intervals."
        ),
        coef_table=comparison,
        stats={"N boot": n_boot, "N obs": n},
        fitted_model=base_res,
        plots={"Bootstrap distribution": fig},
    )
