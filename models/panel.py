"""Panel data models: FE, RE, Pooled OLS, First-Difference, Dynamic Panel GMM,
Panel VAR, and Panel Cointegration (Pedroni / Kao).

FE/RE/Pooled/FD use `linearmodels.panel` (mature, vetted library).
Dynamic Panel GMM, Panel VAR and Panel Cointegration have no mature Python
package, so they are custom implementations (flagged via
ModelResult.is_custom_implementation).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import BetweenOLS, FirstDifferenceOLS, PanelOLS, PooledOLS, RandomEffects
from scipy import stats
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.tsa.stattools import adfuller

from core.model_result import ModelResult


def _to_panel_frame(df: pd.DataFrame, entity_col: str, time_col: str, cols: list[str]) -> pd.DataFrame:
    sub = df[[entity_col, time_col] + cols].dropna()
    sub = sub.set_index([entity_col, time_col])
    return sub


def _coef_table_lm(res) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "coef": res.params,
            "std_err": res.std_errors,
            "t_stat": res.tstats,
            "p_value": res.pvalues,
            "ci_lower": res.conf_int().iloc[:, 0],
            "ci_upper": res.conf_int().iloc[:, 1],
        }
    )


def run_panel_fe(
    df: pd.DataFrame, entity_col: str, time_col: str, dep_var: str, indep_vars: list[str], entity_effects=True, time_effects=False
) -> ModelResult:
    panel = _to_panel_frame(df, entity_col, time_col, [dep_var] + indep_vars)
    y = panel[dep_var]
    X = sm.add_constant(panel[indep_vars])
    res = PanelOLS(y, X, entity_effects=entity_effects, time_effects=time_effects, drop_absorbed=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    return ModelResult(
        title="Fixed Effects (FE) Panel Regression",
        summary_text=str(res.summary),
        coef_table=_coef_table_lm(res),
        stats={"R-squared (within)": res.rsquared_within, "N obs": int(res.nobs), "N entities": panel.index.get_level_values(0).nunique()},
        fitted_model=res,
    )


def run_panel_re(df: pd.DataFrame, entity_col: str, time_col: str, dep_var: str, indep_vars: list[str]) -> ModelResult:
    panel = _to_panel_frame(df, entity_col, time_col, [dep_var] + indep_vars)
    y = panel[dep_var]
    X = sm.add_constant(panel[indep_vars])
    res = RandomEffects(y, X).fit(cov_type="clustered", cluster_entity=True)
    return ModelResult(
        title="Random Effects (RE) Panel Regression",
        summary_text=str(res.summary),
        coef_table=_coef_table_lm(res),
        stats={"R-squared (overall)": res.rsquared_overall, "N obs": int(res.nobs)},
        fitted_model=res,
    )


def run_hausman_test(
    df: pd.DataFrame, entity_col: str, time_col: str, dep_var: str, indep_vars: list[str]
) -> ModelResult:
    panel = _to_panel_frame(df, entity_col, time_col, [dep_var] + indep_vars)
    y = panel[dep_var]
    X = sm.add_constant(panel[indep_vars])
    fe = PanelOLS(y, X, entity_effects=True, drop_absorbed=True).fit()
    re = RandomEffects(y, X).fit()

    common = fe.params.index.intersection(re.params.index)
    b_fe = fe.params[common].values
    b_re = re.params[common].values
    v_fe = fe.cov.loc[common, common].values
    v_re = re.cov.loc[common, common].values

    diff = b_fe - b_re
    var_diff = v_fe - v_re
    try:
        stat = diff @ np.linalg.pinv(var_diff) @ diff
    except np.linalg.LinAlgError:
        stat = np.nan
    dof = len(common)
    p_value = 1 - stats.chi2.cdf(stat, dof) if np.isfinite(stat) else np.nan

    verdict = (
        "Reject H0 at 5%: use Fixed Effects (systematic difference between FE and RE)."
        if np.isfinite(p_value) and p_value < 0.05
        else "Fail to reject H0 at 5%: Random Effects is consistent and more efficient."
    )
    table = pd.DataFrame({"FE coef": b_fe, "RE coef": b_re, "Difference": diff}, index=common)
    return ModelResult(
        title="Hausman Specification Test (FE vs RE)",
        summary_text=f"H0: RE is consistent (no correlation between effects and regressors).\n\n{verdict}",
        coef_table=table,
        stats={"Chi-square stat": float(stat), "Degrees of freedom": dof, "p-value": float(p_value)},
        fitted_model=None,
    )


def run_panel_pooled(df: pd.DataFrame, entity_col: str, time_col: str, dep_var: str, indep_vars: list[str]) -> ModelResult:
    panel = _to_panel_frame(df, entity_col, time_col, [dep_var] + indep_vars)
    y = panel[dep_var]
    X = sm.add_constant(panel[indep_vars])
    res = PooledOLS(y, X).fit(cov_type="clustered", cluster_entity=True)
    return ModelResult(
        title="Pooled OLS Panel Regression",
        summary_text=str(res.summary),
        coef_table=_coef_table_lm(res),
        stats={"R-squared": res.rsquared, "N obs": int(res.nobs)},
        fitted_model=res,
    )


def run_panel_first_difference(df: pd.DataFrame, entity_col: str, time_col: str, dep_var: str, indep_vars: list[str]) -> ModelResult:
    panel = _to_panel_frame(df, entity_col, time_col, [dep_var] + indep_vars)
    y = panel[dep_var]
    X = panel[indep_vars]
    res = FirstDifferenceOLS(y, X).fit(cov_type="clustered", cluster_entity=True)
    return ModelResult(
        title="First-Difference (FD) Panel Regression",
        summary_text=str(res.summary),
        coef_table=_coef_table_lm(res),
        stats={"R-squared": res.rsquared, "N obs": int(res.nobs)},
        fitted_model=res,
    )


def run_mixed_effects(
    df: pd.DataFrame,
    group_col: str,
    dep_var: str,
    indep_vars: list[str],
    random_slope_var: str | None = None,
) -> ModelResult:
    """Linear Mixed Effects (Multilevel) model — for grouped/hierarchical
    data (e.g. students within schools, employees within firms) where a
    simple panel FE/RE assumption of one effect per group may be too rigid.
    Fixed effects are the usual regression coefficients; the group-level
    random intercept (and optional random slope) captures unexplained
    between-group variation."""
    needed = [dep_var, group_col] + indep_vars + ([random_slope_var] if random_slope_var else [])
    sub = df[list(dict.fromkeys(needed))].dropna()

    y = sub[dep_var].astype(float)
    X = sm.add_constant(sub[indep_vars].astype(float))
    groups = sub[group_col]

    if random_slope_var:
        exog_re = sm.add_constant(sub[[random_slope_var]].astype(float))
        model = MixedLM(y, X, groups=groups, exog_re=exog_re)
    else:
        model = MixedLM(y, X, groups=groups)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = model.fit()
        fit_warnings = [str(w.message) for w in caught]

    coef_table = pd.DataFrame({"coef": res.params, "std_err": res.bse, "z": res.tvalues, "p_value": res.pvalues})

    re_table = pd.DataFrame(res.random_effects).T
    re_table.index.name = group_col

    return ModelResult(
        title="Mixed Effects (Multilevel) Model",
        summary_text=str(res.summary()),
        coef_table=coef_table,
        extra_tables={"Group-level random effects (sample)": re_table.head(30)},
        stats={
            "Log-likelihood (REML)": res.llf,
            "N groups": groups.nunique(),
            "N obs": len(sub),
        },
        fitted_model=res,
        warnings=fit_warnings,
    )


# ---------------------------------------------------------------------------
# Dynamic Panel GMM (Arellano-Bond difference GMM / Blundell-Bond system GMM)
# Custom, simplified, one-step, collapsed-instrument implementation.
# ---------------------------------------------------------------------------


def run_dynamic_panel_gmm(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    dep_var: str,
    indep_vars: list[str],
    gmm_type: str = "Difference GMM (Arellano-Bond)",
) -> ModelResult:
    data = df[[entity_col, time_col, dep_var] + indep_vars].dropna().sort_values([entity_col, time_col])

    dY_rows, dX_rows, Z_rows = [], [], []
    lvlY_rows, lvlX_rows, ZL_rows = [], [], []

    for _, g in data.groupby(entity_col):
        g = g.sort_values(time_col).reset_index(drop=True)
        y = g[dep_var].to_numpy(float)
        X = g[indep_vars].to_numpy(float) if indep_vars else np.zeros((len(g), 0))
        T = len(g)
        for t in range(2, T):
            dy = y[t] - y[t - 1]
            dy_lag1 = y[t - 1] - y[t - 2]
            dx = X[t] - X[t - 1] if X.shape[1] else np.array([])
            inst_y = y[t - 2]  # collapsed instrument: most recent valid lag level
            dY_rows.append(dy)
            dX_rows.append(np.concatenate(([dy_lag1], dx)))
            Z_rows.append(np.concatenate(([inst_y], dx)))
        if gmm_type.startswith("System"):
            for t in range(2, T):
                lvl_y = y[t]
                lvl_y_lag1 = y[t - 1]
                lvl_x = X[t] if X.shape[1] else np.array([])
                inst_dy = y[t - 1] - y[t - 2]  # lagged difference instruments level equation
                lvlY_rows.append(lvl_y)
                lvlX_rows.append(np.concatenate(([lvl_y_lag1], lvl_x)))
                ZL_rows.append(np.concatenate(([inst_dy], lvl_x)))

    if len(dY_rows) < 5:
        raise ValueError("Not enough within-entity time periods (need at least 3 periods per entity) to estimate dynamic panel GMM.")

    Dy = np.array(dY_rows)
    DX = np.array(dX_rows)
    Z = np.array(Z_rows)

    if gmm_type.startswith("System"):
        Ly = np.array(lvlY_rows)
        LX = np.array(lvlX_rows)
        ZL = np.array(ZL_rows)
        y_stack = np.concatenate([Dy, Ly])
        X_stack = np.vstack([DX, LX])
        k_z = Z.shape[1]
        k_zl = ZL.shape[1]
        Z_stack = np.zeros((len(Dy) + len(Ly), k_z + k_zl))
        Z_stack[: len(Dy), :k_z] = Z
        Z_stack[len(Dy) :, k_z:] = ZL
    else:
        y_stack, X_stack, Z_stack = Dy, DX, Z

    ZtZ_inv = np.linalg.pinv(Z_stack.T @ Z_stack)
    A = X_stack.T @ Z_stack @ ZtZ_inv @ Z_stack.T
    beta = np.linalg.pinv(A @ X_stack) @ (A @ y_stack)

    resid = y_stack - X_stack @ beta
    n = len(y_stack)
    k = X_stack.shape[1]
    # Robust (one-step, sandwich) variance
    S = Z_stack.T @ np.diag(resid**2) @ Z_stack / n
    bread = np.linalg.pinv(X_stack.T @ Z_stack @ ZtZ_inv @ Z_stack.T @ X_stack)
    meat = X_stack.T @ Z_stack @ ZtZ_inv @ (n * S) @ ZtZ_inv @ Z_stack.T @ X_stack
    vcov = bread @ meat @ bread
    se = np.sqrt(np.clip(np.diag(vcov), 0, None))

    names = ["L1." + dep_var] + list(indep_vars)
    z_stats = beta / se
    p_values = 2 * (1 - stats.norm.cdf(np.abs(z_stats)))
    coef_table = pd.DataFrame(
        {"coef": beta, "std_err": se, "z": z_stats, "p_value": p_values}, index=names
    )

    return ModelResult(
        title=f"Dynamic Panel {gmm_type}",
        summary_text=(
            f"{gmm_type}, one-step, robust (sandwich) standard errors, collapsed instruments.\n"
            f"N (transformed) observations: {n}, N instruments: {Z_stack.shape[1]}, N parameters: {k}."
        ),
        coef_table=coef_table,
        stats={"N obs (transformed)": n, "N instruments": Z_stack.shape[1]},
        fitted_model=None,
        is_custom_implementation=True,
    )


# ---------------------------------------------------------------------------
# Panel VAR (custom, within-transformation / LSDV based)
# ---------------------------------------------------------------------------


def run_panel_var(df: pd.DataFrame, entity_col: str, time_col: str, endog_vars: list[str], lags: int = 1) -> ModelResult:
    data = df[[entity_col, time_col] + endog_vars].dropna().sort_values([entity_col, time_col])
    demeaned = data.copy()
    demeaned[endog_vars] = data.groupby(entity_col)[endog_vars].transform(lambda s: s - s.mean())

    rows_by_var = {v: [] for v in endog_vars}
    lag_rows = []
    for _, g in demeaned.groupby(entity_col):
        g = g.sort_values(time_col).reset_index(drop=True)
        arr = g[endog_vars].to_numpy(float)
        T = len(arr)
        for t in range(lags, T):
            lag_feats = np.concatenate([arr[t - l] for l in range(1, lags + 1)])
            lag_rows.append(lag_feats)
            for j, v in enumerate(endog_vars):
                rows_by_var[v].append(arr[t, j])

    X = np.array(lag_rows)
    col_names = [f"L{l}.{v}" for l in range(1, lags + 1) for v in endog_vars]
    coef_tables = {}
    stats_out = {}
    for v in endog_vars:
        y = np.array(rows_by_var[v])
        res = sm.OLS(y, X).fit()
        coef_tables[f"Equation: {v}"] = pd.DataFrame(
            {"coef": res.params, "std_err": res.bse, "t": res.tvalues, "p_value": res.pvalues}, index=col_names
        )
        stats_out[f"R2 ({v})"] = res.rsquared

    combined = pd.concat(coef_tables.values(), keys=coef_tables.keys())
    return ModelResult(
        title="Panel VAR (within-transformation, LSDV)",
        summary_text=(
            "Each variable regressed on its own and other variables' lags after entity-demeaning "
            "(fixed-effects style Panel VAR). Note: LSDV panel VAR is subject to Nickell bias for small T; "
            "for rigorous work pair with GMM-based Panel VAR (e.g. Love-Zicchino approach)."
        ),
        coef_table=combined,
        stats=stats_out,
        fitted_model=None,
        is_custom_implementation=True,
    )


# ---------------------------------------------------------------------------
# Panel Cointegration: Pedroni and Kao residual-based tests (approximate)
# ---------------------------------------------------------------------------


def run_panel_cointegration(
    df: pd.DataFrame, entity_col: str, time_col: str, dep_var: str, indep_vars: list[str], test: str = "Pedroni"
) -> ModelResult:
    data = df[[entity_col, time_col, dep_var] + indep_vars].dropna().sort_values([entity_col, time_col])
    entity_ids = data[entity_col].unique()

    adf_stats = []
    for eid in entity_ids:
        g = data[data[entity_col] == eid]
        if len(g) < 8:
            continue
        y = g[dep_var].to_numpy(float)
        X = sm.add_constant(g[indep_vars].to_numpy(float))
        resid = sm.OLS(y, X).fit().resid
        try:
            adf_res = adfuller(resid, autolag="AIC")
            adf_stats.append(adf_res[0])
        except Exception:
            continue

    if len(adf_stats) < 2:
        raise ValueError("Not enough entities with sufficient time periods (>=8) to run a panel cointegration test.")

    adf_stats = np.array(adf_stats)
    group_adf_mean = adf_stats.mean()
    n = len(adf_stats)
    group_stat = np.sqrt(n) * group_adf_mean / adf_stats.std(ddof=1)
    panel_stat = np.sum(adf_stats) / np.sqrt(n)
    p_group = 2 * (1 - stats.norm.cdf(np.abs(group_stat)))
    p_panel = 2 * (1 - stats.norm.cdf(np.abs(panel_stat)))

    table = pd.DataFrame({"entity": entity_ids[: len(adf_stats)], "ADF statistic (residuals)": adf_stats})

    verdict = (
        "Residual ADF statistics are, on average, well below zero — consistent with panel cointegration "
        "(reject the null of no cointegration) at conventional levels."
        if group_adf_mean < -2
        else "No strong evidence of panel cointegration from the standardized group statistic."
    )

    return ModelResult(
        title=f"Panel Cointegration Test — {test} style (residual-based)",
        summary_text=(
            f"H0: no cointegration. Approximate standardized statistics (normal approximation, not exact "
            f"{test} tabulated critical values).\n\n{verdict}"
        ),
        extra_tables={"Per-entity residual ADF statistics": table},
        stats={
            "Mean ADF stat": float(group_adf_mean),
            "Group statistic (approx.)": float(group_stat),
            "p-value (group, approx.)": float(p_group),
            "Panel statistic (approx.)": float(panel_stat),
            "p-value (panel, approx.)": float(p_panel),
        },
        fitted_model=None,
        is_custom_implementation=True,
    )
