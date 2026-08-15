"""Discrete & limited dependent variable models.

Logit/Probit/Multinomial/Ordered/Poisson/Negative-Binomial use statsmodels.
Tobit and Heckman have no mature statsmodels/linearmodels implementation, so
they are custom MLE / two-step implementations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats
from statsmodels.miscmodels.ordinal_model import OrderedModel

from core.model_result import ModelResult


def _xy(df: pd.DataFrame, dep_var: str, indep_vars: list[str]):
    sub = df[[dep_var] + indep_vars].dropna()
    y = sub[dep_var].astype(float)
    X = sm.add_constant(sub[indep_vars].astype(float))
    return y, X, sub


def _coef_table(res) -> pd.DataFrame:
    return pd.DataFrame(
        {"coef": res.params, "std_err": res.bse, "z": res.tvalues, "p_value": res.pvalues}
    )


def _marginal_effects_table(res) -> pd.DataFrame | None:
    try:
        me = res.get_margeff()
        return pd.DataFrame({"dy/dx": me.margeff, "std_err": me.margeff_se, "p_value": me.pvalues}, index=me.margeff_options if hasattr(me, "margeff_options") else None)
    except Exception:
        return None


def run_logit(df: pd.DataFrame, dep_var: str, indep_vars: list[str]) -> ModelResult:
    y, X, _ = _xy(df, dep_var, indep_vars)
    res = sm.Logit(y, X).fit(disp=0)
    extra = {}
    try:
        me = res.get_margeff()
        extra["Average marginal effects"] = pd.DataFrame({"dy/dx": me.margeff, "std_err": me.margeff_se, "p_value": me.pvalues}, index=X.columns[1:])
    except Exception:
        pass
    return ModelResult(
        title="Logit (binary)",
        summary_text=str(res.summary()),
        coef_table=_coef_table(res),
        extra_tables=extra,
        stats={"Pseudo R-squared": res.prsquared, "Log-likelihood": res.llf, "N": int(res.nobs)},
        fitted_model=res,
    )


def run_probit(df: pd.DataFrame, dep_var: str, indep_vars: list[str]) -> ModelResult:
    y, X, _ = _xy(df, dep_var, indep_vars)
    res = sm.Probit(y, X).fit(disp=0)
    extra = {}
    try:
        me = res.get_margeff()
        extra["Average marginal effects"] = pd.DataFrame({"dy/dx": me.margeff, "std_err": me.margeff_se, "p_value": me.pvalues}, index=X.columns[1:])
    except Exception:
        pass
    return ModelResult(
        title="Probit (binary)",
        summary_text=str(res.summary()),
        coef_table=_coef_table(res),
        extra_tables=extra,
        stats={"Pseudo R-squared": res.prsquared, "Log-likelihood": res.llf, "N": int(res.nobs)},
        fitted_model=res,
    )


def run_multinomial_logit(df: pd.DataFrame, dep_var: str, indep_vars: list[str]) -> ModelResult:
    sub = df[[dep_var] + indep_vars].dropna()
    y = sub[dep_var]
    X = sm.add_constant(sub[indep_vars].astype(float))
    res = sm.MNLogit(y, X).fit(disp=0)
    params = res.params
    outcomes = params.columns
    rows = []
    for outcome in outcomes:
        for term in params.index:
            rows.append(
                {
                    "outcome": outcome,
                    "term": term,
                    "coef": res.params.loc[term, outcome],
                    "std_err": res.bse.loc[term, outcome],
                    "p_value": res.pvalues.loc[term, outcome],
                }
            )
    coef_table = pd.DataFrame(rows).set_index(["outcome", "term"])
    return ModelResult(
        title="Multinomial Logit",
        summary_text=str(res.summary()),
        coef_table=coef_table,
        stats={"Pseudo R-squared": res.prsquared, "Log-likelihood": res.llf, "N": int(res.nobs)},
        fitted_model=res,
    )


def run_ordered_model(df: pd.DataFrame, dep_var: str, indep_vars: list[str], link: str = "logit") -> ModelResult:
    sub = df[[dep_var] + indep_vars].dropna()
    y = sub[dep_var]
    X = sub[indep_vars].astype(float)
    res = OrderedModel(y, X, distr=link).fit(method="bfgs", disp=0)
    coef_table = pd.DataFrame({"coef": res.params, "std_err": res.bse, "p_value": res.pvalues})
    return ModelResult(
        title=f"Ordered {'Logit' if link == 'logit' else 'Probit'}",
        summary_text=str(res.summary()),
        coef_table=coef_table,
        stats={"Log-likelihood": res.llf, "AIC": res.aic, "N": int(res.nobs)},
        fitted_model=res,
    )


def run_poisson(df: pd.DataFrame, dep_var: str, indep_vars: list[str]) -> ModelResult:
    y, X, _ = _xy(df, dep_var, indep_vars)
    res = sm.Poisson(y, X).fit(disp=0)
    return ModelResult(
        title="Poisson (count)",
        summary_text=str(res.summary()),
        coef_table=_coef_table(res),
        stats={"Pseudo R-squared": res.prsquared, "Log-likelihood": res.llf, "N": int(res.nobs)},
        fitted_model=res,
    )


def run_negative_binomial(df: pd.DataFrame, dep_var: str, indep_vars: list[str]) -> ModelResult:
    y, X, _ = _xy(df, dep_var, indep_vars)
    res = sm.NegativeBinomial(y, X).fit(disp=0)
    return ModelResult(
        title="Negative Binomial (count, overdispersed)",
        summary_text=str(res.summary()),
        coef_table=_coef_table(res),
        stats={"Pseudo R-squared": res.prsquared, "Log-likelihood": res.llf, "N": int(res.nobs)},
        fitted_model=res,
    )


# ---------------------------------------------------------------------------
# Tobit (custom MLE — censored normal likelihood)
# ---------------------------------------------------------------------------


def run_tobit(
    df: pd.DataFrame, dep_var: str, indep_vars: list[str], lower: float | None = 0.0, upper: float | None = None
) -> ModelResult:
    sub = df[[dep_var] + indep_vars].dropna()
    y = sub[dep_var].to_numpy(float)
    X = sm.add_constant(sub[indep_vars].astype(float)).to_numpy(float)
    n, k = X.shape

    def neg_loglike(theta):
        beta = theta[:k]
        log_sigma = theta[k]
        sigma = np.exp(log_sigma)
        xb = X @ beta
        ll = 0.0
        if lower is not None:
            left = y <= lower
        else:
            left = np.zeros(n, dtype=bool)
        if upper is not None:
            right = y >= upper
        else:
            right = np.zeros(n, dtype=bool)
        uncensored = ~left & ~right

        if uncensored.any():
            resid = (y[uncensored] - xb[uncensored]) / sigma
            ll += np.sum(stats.norm.logpdf(resid) - log_sigma)
        if left.any():
            ll += np.sum(stats.norm.logcdf((lower - xb[left]) / sigma))
        if right.any():
            ll += np.sum(stats.norm.logsf((upper - xb[right]) / sigma))
        return -ll

    ols_beta = np.linalg.lstsq(X, y, rcond=None)[0]
    theta0 = np.concatenate([ols_beta, [np.log(np.std(y - X @ ols_beta) + 1e-6)]])
    result = optimize.minimize(neg_loglike, theta0, method="BFGS")

    beta = result.x[:k]
    sigma = np.exp(result.x[k])
    hess_inv = result.hess_inv if hasattr(result, "hess_inv") else np.eye(k + 1)
    se = np.sqrt(np.clip(np.diag(np.atleast_2d(hess_inv)), 0, None))
    se_beta = se[:k]

    names = ["const"] + indep_vars
    z_stats = beta / se_beta
    p_values = 2 * (1 - stats.norm.cdf(np.abs(z_stats)))
    coef_table = pd.DataFrame({"coef": beta, "std_err": se_beta, "z": z_stats, "p_value": p_values}, index=names)

    return ModelResult(
        title=f"Tobit (censored at lower={lower}, upper={upper})",
        summary_text=(
            f"Maximum-likelihood censored-normal (Tobit) regression, custom implementation via scipy.optimize.\n"
            f"Estimated sigma = {sigma:.4f}. Converged: {result.success}."
        ),
        coef_table=coef_table,
        stats={"sigma": float(sigma), "Log-likelihood": -result.fun, "N": n},
        fitted_model=result,
        is_custom_implementation=True,
    )


# ---------------------------------------------------------------------------
# Heckman two-step selection model (custom)
# ---------------------------------------------------------------------------


def run_heckman(
    df: pd.DataFrame,
    outcome_var: str,
    outcome_vars: list[str],
    selection_var: str,
    selection_vars: list[str],
) -> ModelResult:
    needed = list({outcome_var, selection_var, *outcome_vars, *selection_vars})
    sub = df[needed].dropna()

    y_sel = sub[selection_var].astype(float)
    X_sel = sm.add_constant(sub[selection_vars].astype(float))
    probit_res = sm.Probit(y_sel, X_sel).fit(disp=0)

    xb = X_sel @ probit_res.params
    mills = stats.norm.pdf(xb) / stats.norm.cdf(xb)
    sub = sub.assign(_inv_mills=np.asarray(mills))

    selected = sub[sub[selection_var] == 1]
    X_out = sm.add_constant(selected[outcome_vars + ["_inv_mills"]].astype(float))
    y_out = selected[outcome_var].astype(float)
    outcome_res = sm.OLS(y_out, X_out).fit()

    coef_table = pd.DataFrame(
        {"coef": outcome_res.params, "std_err": outcome_res.bse, "t": outcome_res.tvalues, "p_value": outcome_res.pvalues}
    )
    selection_table = pd.DataFrame(
        {"coef": probit_res.params, "std_err": probit_res.bse, "z": probit_res.tvalues, "p_value": probit_res.pvalues}
    )

    mills_coef = outcome_res.params.get("_inv_mills", np.nan)
    mills_p = outcome_res.pvalues.get("_inv_mills", np.nan)
    note = (
        f"Coefficient on the inverse Mills ratio (lambda) = {mills_coef:.4f} (p={mills_p:.4f}). "
        "A significant lambda indicates sample-selection bias would have biased a naive OLS on the "
        "selected sample alone."
    )

    return ModelResult(
        title="Heckman Two-Step Selection Model (Heckit)",
        summary_text=(
            "Step 1: Probit selection equation. Step 2: OLS outcome equation on selected sample, "
            f"augmented with the inverse Mills ratio.\n\n{note}\n\n"
            + str(outcome_res.summary())
        ),
        coef_table=coef_table,
        extra_tables={"Selection equation (Probit, step 1)": selection_table},
        stats={"N selected": int(len(selected)), "N total": int(len(sub)), "Lambda (Mills coef)": float(mills_coef)},
        fitted_model=outcome_res,
        is_custom_implementation=True,
    )
