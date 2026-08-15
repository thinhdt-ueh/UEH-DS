"""Causal inference: IV/2SLS, DiD, PSM, RDD."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from linearmodels.iv import IV2SLS
from scipy.optimize import minimize
from sklearn.neighbors import NearestNeighbors

from core.model_result import ModelResult


def _lm_coef_table(res) -> pd.DataFrame:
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


def run_iv_2sls(
    df: pd.DataFrame,
    dep_var: str,
    exog_vars: list[str],
    endog_vars: list[str],
    instrument_vars: list[str],
) -> ModelResult:
    needed = list({dep_var, *exog_vars, *endog_vars, *instrument_vars})
    sub = df[needed].dropna()
    y = sub[dep_var].astype(float)
    exog = sm.add_constant(sub[exog_vars].astype(float)) if exog_vars else sm.add_constant(pd.DataFrame(index=sub.index))
    endog = sub[endog_vars].astype(float)
    instruments = sub[instrument_vars].astype(float)

    res = IV2SLS(y, exog, endog, instruments).fit(cov_type="robust")

    warnings = []
    try:
        first_stage = res.first_stage
        for ev in endog_vars:
            f_stat = first_stage.diagnostics.loc[ev, "f.stat"]
            if f_stat < 10:
                warnings.append(
                    f"Weak-instrument warning: first-stage F-stat for '{ev}' is {f_stat:.2f} (< 10 rule-of-thumb)."
                )
    except Exception:
        pass

    return ModelResult(
        title="IV / 2SLS (Instrumental Variables)",
        summary_text=str(res.summary),
        coef_table=_lm_coef_table(res),
        stats={"R-squared": res.rsquared, "N": int(res.nobs)},
        fitted_model=res,
        warnings=warnings,
    )


def run_did(
    df: pd.DataFrame,
    dep_var: str,
    treatment_var: str,
    post_var: str,
    controls: list[str] | None = None,
) -> ModelResult:
    controls = controls or []
    sub = df[[dep_var, treatment_var, post_var] + controls].dropna().copy()
    sub["_treat_x_post"] = sub[treatment_var] * sub[post_var]
    X = sm.add_constant(sub[[treatment_var, post_var, "_treat_x_post"] + controls].astype(float))
    y = sub[dep_var].astype(float)
    res = sm.OLS(y, X).fit(cov_type="HC1")

    coef_table = pd.DataFrame(
        {"coef": res.params, "std_err": res.bse, "t": res.tvalues, "p_value": res.pvalues}
    ).rename(index={"_treat_x_post": "DiD estimate (treat x post)"})

    means = sub.groupby([treatment_var, post_var])[dep_var].mean().unstack()
    fig = go.Figure()
    for treat_val in means.index:
        fig.add_trace(
            go.Scatter(
                x=["Pre", "Post"],
                y=means.loc[treat_val].values,
                mode="lines+markers",
                name=f"{treatment_var}={treat_val}",
            )
        )
    fig.update_layout(title="Difference-in-Differences: group means pre/post", yaxis_title=dep_var)

    did_coef = res.params.get("_treat_x_post", np.nan)
    did_p = res.pvalues.get("_treat_x_post", np.nan)

    return ModelResult(
        title="Difference-in-Differences (DiD)",
        summary_text=(
            f"DiD estimate (treatment x post interaction) = {did_coef:.4f} (p = {did_p:.4f}).\n\n" + str(res.summary())
        ),
        coef_table=coef_table,
        stats={"R-squared": res.rsquared, "N": int(res.nobs), "DiD estimate": float(did_coef), "DiD p-value": float(did_p)},
        fitted_model=res,
        plots={"Group means pre/post": fig},
    )


def run_psm(
    df: pd.DataFrame,
    treatment_var: str,
    outcome_var: str,
    covariates: list[str],
    n_neighbors: int = 1,
    caliper: float | None = None,
) -> ModelResult:
    sub = df[[treatment_var, outcome_var] + covariates].dropna()
    X = sm.add_constant(sub[covariates].astype(float))
    treat = sub[treatment_var].astype(int)

    ps_model = sm.Logit(treat, X).fit(disp=0)
    prop_score = ps_model.predict(X)
    sub = sub.assign(_pscore=prop_score.values)

    treated = sub[sub[treatment_var] == 1]
    control = sub[sub[treatment_var] == 0]

    nn = NearestNeighbors(n_neighbors=n_neighbors)
    nn.fit(control[["_pscore"]].values)
    distances, indices = nn.kneighbors(treated[["_pscore"]].values)

    matched_rows = []
    for i, (dist_row, idx_row) in enumerate(zip(distances, indices)):
        for dist, idx in zip(dist_row, idx_row):
            if caliper is not None and dist > caliper:
                continue
            matched_rows.append(
                {
                    "treated_outcome": treated.iloc[i][outcome_var],
                    "control_outcome": control.iloc[idx][outcome_var],
                    "treated_pscore": treated.iloc[i]["_pscore"],
                    "control_pscore": control.iloc[idx]["_pscore"],
                    "distance": dist,
                }
            )

    matched_df = pd.DataFrame(matched_rows)
    if matched_df.empty:
        raise ValueError("No matches found within the given caliper. Try a larger caliper or fewer neighbors.")

    att = (matched_df["treated_outcome"] - matched_df["control_outcome"]).mean()
    att_se = (matched_df["treated_outcome"] - matched_df["control_outcome"]).std(ddof=1) / np.sqrt(len(matched_df))

    balance_rows = []
    for cov in covariates:
        t_mean_before = treated[cov].mean()
        c_mean_before = control[cov].mean()
        balance_rows.append(
            {
                "covariate": cov,
                "treated_mean (before)": t_mean_before,
                "control_mean (before)": c_mean_before,
                "std_diff_before": (t_mean_before - c_mean_before) / sub[cov].std(),
            }
        )
    balance_table = pd.DataFrame(balance_rows).set_index("covariate")

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=treated["_pscore"], name="Treated", opacity=0.6, nbinsx=25))
    fig.add_trace(go.Histogram(x=control["_pscore"], name="Control", opacity=0.6, nbinsx=25))
    fig.update_layout(title="Propensity score distribution (common support)", barmode="overlay")

    return ModelResult(
        title="Propensity Score Matching (PSM)",
        summary_text=(
            f"Nearest-neighbor matching (k={n_neighbors}) on propensity scores from a Logit model.\n"
            f"ATT (Average Treatment effect on the Treated) = {att:.4f} (approx. SE = {att_se:.4f}, "
            f"naive matched-pairs SE — consider a bootstrap for inference)."
        ),
        coef_table=pd.DataFrame({"coef": ps_model.params, "std_err": ps_model.bse, "p_value": ps_model.pvalues}),
        extra_tables={"Covariate balance (before matching)": balance_table, "Matched pairs (sample)": matched_df.head(50)},
        stats={"ATT": float(att), "ATT SE (naive)": float(att_se), "N matched pairs": len(matched_df)},
        fitted_model=ps_model,
        plots={"Propensity score overlap": fig},
        is_custom_implementation=True,
    )


def run_rdd(
    df: pd.DataFrame,
    outcome_var: str,
    running_var: str,
    cutoff: float,
    bandwidth: float | None = None,
    polynomial_order: int = 1,
) -> ModelResult:
    sub = df[[outcome_var, running_var]].dropna().copy()
    sub["_centered"] = sub[running_var] - cutoff
    if bandwidth is None:
        bandwidth = 1.5 * sub["_centered"].abs().std()

    window = sub[sub["_centered"].abs() <= bandwidth].copy()
    window["_treat"] = (window["_centered"] >= 0).astype(int)

    terms = {"_treat": window["_treat"], "_centered": window["_centered"], "_treat_x_centered": window["_treat"] * window["_centered"]}
    for order in range(2, polynomial_order + 1):
        terms[f"_centered_{order}"] = window["_centered"] ** order
        terms[f"_treat_x_centered_{order}"] = window["_treat"] * window["_centered"] ** order

    X = sm.add_constant(pd.DataFrame(terms))
    y = window[outcome_var].astype(float)
    res = sm.OLS(y, X).fit(cov_type="HC1")

    coef_table = pd.DataFrame({"coef": res.params, "std_err": res.bse, "t": res.tvalues, "p_value": res.pvalues}).rename(
        index={"_treat": "RD estimate (discontinuity at cutoff)"}
    )

    fig = go.Figure()
    below = window[window["_treat"] == 0]
    above = window[window["_treat"] == 1]
    fig.add_trace(go.Scatter(x=below[running_var], y=below[outcome_var], mode="markers", name="Below cutoff", opacity=0.6))
    fig.add_trace(go.Scatter(x=above[running_var], y=above[outcome_var], mode="markers", name="Above cutoff", opacity=0.6))
    fig.add_vline(x=cutoff, line_dash="dash", line_color="red")
    fig.update_layout(title=f"Regression Discontinuity around cutoff = {cutoff}", xaxis_title=running_var, yaxis_title=outcome_var)

    rd_estimate = res.params.get("_treat", np.nan)
    rd_p = res.pvalues.get("_treat", np.nan)

    return ModelResult(
        title="Regression Discontinuity Design (RDD)",
        summary_text=(
            f"Local {'linear' if polynomial_order == 1 else f'polynomial (order {polynomial_order})'} regression "
            f"within bandwidth ±{bandwidth:.4g} of the cutoff.\n"
            f"RD treatment effect estimate = {rd_estimate:.4f} (p = {rd_p:.4f}), N in window = {len(window)}.\n\n"
            + str(res.summary())
        ),
        coef_table=coef_table,
        stats={"RD estimate": float(rd_estimate), "p-value": float(rd_p), "Bandwidth": float(bandwidth), "N in window": len(window)},
        fitted_model=res,
        plots={"Discontinuity plot": fig},
        is_custom_implementation=True,
    )


def run_synthetic_control(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    outcome_col: str,
    treated_unit,
    treatment_time,
) -> ModelResult:
    """Synthetic Control Method — builds a weighted combination of untreated
    donor units ('synthetic' version of the treated unit) that best
    reproduces its pre-treatment outcome path, then treats the post-
    treatment gap between the real and synthetic unit as the estimated
    treatment effect. Classic extension of DiD for single-treated-unit
    policy evaluation (Abadie et al.); implemented here as a constrained
    least-squares donor-weight optimization (no dedicated Python package)."""
    data = df[[entity_col, time_col, outcome_col]].dropna().sort_values([entity_col, time_col])
    pivot = data.pivot(index=time_col, columns=entity_col, values=outcome_col).sort_index()

    if treated_unit not in pivot.columns:
        raise ValueError(f"Treated unit '{treated_unit}' not found in '{entity_col}'.")
    donors = [c for c in pivot.columns if c != treated_unit]
    if len(donors) < 2:
        raise ValueError("Need at least 2 donor (control) units to build a synthetic control.")

    pre_mask = pivot.index < treatment_time
    if pre_mask.sum() < 2:
        raise ValueError("Not enough pre-treatment periods to fit a synthetic control (need at least 2).")

    Y1_pre = pivot.loc[pre_mask, treated_unit].values
    Y0_pre = pivot.loc[pre_mask, donors].values
    n_donors = len(donors)

    def loss(w):
        return np.sum((Y1_pre - Y0_pre @ w) ** 2)

    w0 = np.repeat(1 / n_donors, n_donors)
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(0, 1)] * n_donors
    opt = minimize(loss, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    weights = opt.x

    synthetic = pivot[donors].values @ weights
    treated_series = pivot[treated_unit].values
    gap = treated_series - synthetic

    pre_rmse = float(np.sqrt(np.mean((Y1_pre - Y0_pre @ weights) ** 2)))
    post_mask = ~np.asarray(pre_mask)
    post_effect = float(np.mean(gap[post_mask])) if post_mask.any() else float("nan")

    weights_table = pd.DataFrame({"donor": donors, "weight": weights}).sort_values("weight", ascending=False)
    weights_table = weights_table[weights_table["weight"] > 1e-4].set_index("donor")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pivot.index, y=treated_series, mode="lines", name=f"{treated_unit} (actual)"))
    fig.add_trace(go.Scatter(x=pivot.index, y=synthetic, mode="lines", name="Synthetic control", line=dict(dash="dash")))
    fig.add_vline(x=treatment_time, line_dash="dot", line_color="red", annotation_text="Treatment")
    fig.update_layout(title="Synthetic Control: actual vs synthetic", xaxis_title=time_col, yaxis_title=outcome_col)

    fig_gap = go.Figure(go.Scatter(x=pivot.index, y=gap, mode="lines+markers"))
    fig_gap.add_vline(x=treatment_time, line_dash="dot", line_color="red")
    fig_gap.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_gap.update_layout(title="Treatment effect (actual − synthetic) over time", xaxis_title=time_col, yaxis_title="Gap")

    return ModelResult(
        title=f"Synthetic Control: {treated_unit}",
        summary_text=(
            f"Donor weights chosen to minimize pre-treatment fit (RMSE={pre_rmse:.4f}) between {treated_unit} and a "
            f"weighted combination of {len(donors)} donor units. Average post-treatment gap "
            f"(treatment effect estimate) = {post_effect:.4f}. No inference (p-values/CIs) is computed — the standard "
            "approach is a placebo/permutation test across donor units, not implemented here."
        ),
        coef_table=weights_table,
        stats={
            "Pre-treatment RMSE": pre_rmse,
            "Avg. post-treatment effect": post_effect,
            "N donors used (weight > 0)": int((weights > 1e-4).sum()),
        },
        fitted_model=None,
        plots={"Actual vs Synthetic": fig, "Treatment effect (gap)": fig_gap},
        is_custom_implementation=True,
    )
