"""OLS, GLS, WLS, GLM and Quantile Regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from core.diagnostics import histogram, qq_plot, residual_vs_fitted
from core.model_result import ModelResult

GLM_FAMILIES = {
    "Gaussian": sm.families.Gaussian,
    "Binomial": sm.families.Binomial,
    "Poisson": sm.families.Poisson,
    "Gamma": sm.families.Gamma,
    "Inverse Gaussian": sm.families.InverseGaussian,
    "Negative Binomial": sm.families.NegativeBinomial,
}


def _xy(df: pd.DataFrame, dep_var: str, indep_vars: list[str]):
    sub = df[[dep_var] + indep_vars].dropna()
    y = sub[dep_var].astype(float)
    X = sm.add_constant(sub[indep_vars].astype(float))
    return y, X, sub


def _coef_table(res) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "coef": res.params,
            "std_err": res.bse,
            "t/z": res.tvalues,
            "p_value": res.pvalues,
            "ci_lower": res.conf_int().iloc[:, 0],
            "ci_upper": res.conf_int().iloc[:, 1],
        }
    )


def _diag_plots(res, y) -> dict:
    fitted = np.asarray(res.fittedvalues)
    resid = np.asarray(res.resid)
    return {
        "Residuals vs Fitted": residual_vs_fitted(fitted, resid),
        "Normal Q-Q": qq_plot(resid),
        "Residual distribution": histogram(resid, "Residual distribution"),
    }


def run_ols(df: pd.DataFrame, dep_var: str, indep_vars: list[str], robust_se: str = "none") -> ModelResult:
    y, X, _ = _xy(df, dep_var, indep_vars)
    model = sm.OLS(y, X)
    cov_type = {"none": "nonrobust", "HC1 (heteroskedasticity-robust)": "HC1", "HAC (Newey-West)": "HAC"}.get(
        robust_se, "nonrobust"
    )
    cov_kwds = {"maxlags": 1} if cov_type == "HAC" else None
    res = model.fit(cov_type=cov_type, cov_kwds=cov_kwds)
    return ModelResult(
        title="OLS — Ordinary Least Squares",
        summary_text=str(res.summary()),
        coef_table=_coef_table(res),
        stats={"R-squared": res.rsquared, "Adj. R-squared": res.rsquared_adj, "N": int(res.nobs), "F-stat": res.fvalue},
        fitted_model=res,
        plots=_diag_plots(res, y),
    )


def run_wls(df: pd.DataFrame, dep_var: str, indep_vars: list[str], weight_var: str) -> ModelResult:
    sub = df[[dep_var, weight_var] + indep_vars].dropna()
    y = sub[dep_var].astype(float)
    X = sm.add_constant(sub[indep_vars].astype(float))
    w = sub[weight_var].astype(float)
    res = sm.WLS(y, X, weights=w).fit()
    return ModelResult(
        title="WLS — Weighted Least Squares",
        summary_text=str(res.summary()),
        coef_table=_coef_table(res),
        stats={"R-squared": res.rsquared, "Adj. R-squared": res.rsquared_adj, "N": int(res.nobs)},
        fitted_model=res,
        plots=_diag_plots(res, y),
    )


def run_gls(
    df: pd.DataFrame,
    dep_var: str,
    indep_vars: list[str],
    structure: str = "AR(1) autocorrelation",
) -> ModelResult:
    y, X, sub = _xy(df, dep_var, indep_vars)
    n = len(y)
    if structure == "AR(1) autocorrelation":
        ols_res = sm.OLS(y, X).fit()
        resid = ols_res.resid.values
        rho = np.corrcoef(resid[:-1], resid[1:])[0, 1] if n > 2 else 0.0
        rho = np.clip(rho, -0.99, 0.99)
        order = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        sigma = rho**order
    else:  # supplied variance proportional to a variable not available -> fall back to identity
        sigma = np.eye(n)
    res = sm.GLS(y, X, sigma=sigma).fit()
    return ModelResult(
        title="GLS — Generalized Least Squares",
        summary_text=str(res.summary()),
        coef_table=_coef_table(res),
        stats={"R-squared": res.rsquared, "Adj. R-squared": res.rsquared_adj, "N": int(res.nobs)},
        fitted_model=res,
        plots=_diag_plots(res, y),
        warnings=[f"AR(1) correlation structure estimated with rho ≈ {rho:.3f}."] if structure == "AR(1) autocorrelation" else [],
    )


def run_glm(
    df: pd.DataFrame, dep_var: str, indep_vars: list[str], family: str = "Gaussian", link: str | None = None
) -> ModelResult:
    y, X, _ = _xy(df, dep_var, indep_vars)
    family_cls = GLM_FAMILIES[family]
    fam = family_cls()
    res = sm.GLM(y, X, family=fam).fit()
    return ModelResult(
        title=f"GLM — Generalized Linear Model ({family} family)",
        summary_text=str(res.summary()),
        coef_table=_coef_table(res),
        stats={"Deviance": res.deviance, "Log-likelihood": res.llf, "AIC": res.aic, "N": int(res.nobs)},
        fitted_model=res,
        plots={
            "Residuals vs Fitted": residual_vs_fitted(np.asarray(res.fittedvalues), np.asarray(res.resid_deviance)),
            "Residual distribution": histogram(np.asarray(res.resid_deviance), "Deviance residual distribution"),
        },
    )


def run_quantile_regression(
    df: pd.DataFrame, dep_var: str, indep_vars: list[str], quantiles: list[float]
) -> ModelResult:
    sub = df[[dep_var] + indep_vars].dropna()
    rows = []
    last_res = None
    coef_paths = {v: [] for v in ["const"] + indep_vars}
    for q in quantiles:
        formula = f'Q("{dep_var}") ~ ' + " + ".join(f'Q("{v}")' for v in indep_vars)
        mod = smf.quantreg(formula, sub)
        res = mod.fit(q=q)
        last_res = res
        for name in coef_paths:
            key = name if name == "const" else f'Q("{name}")'
            coef_paths[name].append(res.params.get(key, np.nan))
        for name, val in res.params.items():
            rows.append({"quantile": q, "term": name, "coef": val, "std_err": res.bse.get(name), "p_value": res.pvalues.get(name)})

    coef_table = pd.DataFrame(rows)
    import plotly.graph_objects as go

    fig = go.Figure()
    for name, path in coef_paths.items():
        fig.add_trace(go.Scatter(x=quantiles, y=path, mode="lines+markers", name=name))
    fig.update_layout(title="Coefficient paths across quantiles", xaxis_title="Quantile", yaxis_title="Coefficient")

    return ModelResult(
        title="Quantile Regression",
        summary_text=str(last_res.summary()) if last_res is not None else "",
        coef_table=coef_table.set_index(["quantile", "term"]),
        stats={"N": len(sub), "Quantiles": ", ".join(str(q) for q in quantiles)},
        fitted_model=last_res,
        plots={"Coefficient paths": fig},
    )
