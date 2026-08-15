"""Survival analysis: Kaplan-Meier and Cox Proportional Hazards via lifelines."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from lifelines import CoxPHFitter, KaplanMeierFitter, LogLogisticAFTFitter, LogNormalAFTFitter, WeibullAFTFitter
from lifelines.statistics import proportional_hazard_test

from core.model_result import ModelResult

AFT_MODELS = {
    "Weibull": WeibullAFTFitter,
    "Log-Normal": LogNormalAFTFitter,
    "Log-Logistic": LogLogisticAFTFitter,
}


def run_kaplan_meier(df: pd.DataFrame, duration_var: str, event_var: str, group_var: str | None = None) -> ModelResult:
    sub = df[[duration_var, event_var] + ([group_var] if group_var else [])].dropna()
    fig = go.Figure()
    summary_rows = []

    if group_var:
        for grp, g in sub.groupby(group_var):
            kmf = KaplanMeierFitter()
            kmf.fit(g[duration_var], event_observed=g[event_var], label=str(grp))
            sf = kmf.survival_function_
            fig.add_trace(go.Scatter(x=sf.index, y=sf.iloc[:, 0], mode="lines", name=str(grp), line_shape="hv"))
            summary_rows.append({"group": grp, "N": len(g), "N events": int(g[event_var].sum()), "median survival": kmf.median_survival_time_})
    else:
        kmf = KaplanMeierFitter()
        kmf.fit(sub[duration_var], event_observed=sub[event_var])
        sf = kmf.survival_function_
        fig.add_trace(go.Scatter(x=sf.index, y=sf.iloc[:, 0], mode="lines", name="Overall", line_shape="hv"))
        summary_rows.append({"group": "Overall", "N": len(sub), "N events": int(sub[event_var].sum()), "median survival": kmf.median_survival_time_})

    fig.update_layout(title="Kaplan-Meier Survival Curve", xaxis_title=duration_var, yaxis_title="Survival probability")
    summary_table = pd.DataFrame(summary_rows).set_index("group")

    return ModelResult(
        title="Kaplan-Meier Survival Estimate",
        summary_text="Non-parametric survival function estimate via lifelines.KaplanMeierFitter.",
        extra_tables={"Group summary": summary_table},
        stats={"N": len(sub), "N events": int(sub[event_var].sum())},
        fitted_model=None,
        plots={"Survival curve": fig},
    )


def run_cox_ph(df: pd.DataFrame, duration_var: str, event_var: str, covariates: list[str]) -> ModelResult:
    sub = df[[duration_var, event_var] + covariates].dropna()
    cph = CoxPHFitter()
    cph.fit(sub, duration_col=duration_var, event_col=event_var)

    coef_table = cph.summary[["coef", "exp(coef)", "se(coef)", "p", "coef lower 95%", "coef upper 95%"]].rename(
        columns={"exp(coef)": "hazard_ratio", "se(coef)": "std_err", "p": "p_value"}
    )

    ph_warnings = []
    try:
        ph_test = proportional_hazard_test(cph, sub, time_transform="rank")
        violated = ph_test.summary[ph_test.summary["p"] < 0.05].index.tolist()
        if violated:
            ph_warnings.append(
                f"Proportional-hazards assumption may be violated for: {', '.join(violated)} (p < 0.05 in rank test)."
            )
    except Exception:
        pass

    fig = go.Figure()
    baseline = cph.baseline_survival_
    fig.add_trace(go.Scatter(x=baseline.index, y=baseline.iloc[:, 0], mode="lines", name="Baseline survival", line_shape="hv"))
    fig.update_layout(title="Cox PH — baseline survival function", xaxis_title=duration_var, yaxis_title="Survival probability")

    return ModelResult(
        title="Cox Proportional Hazards Model",
        summary_text=str(cph.summary),
        coef_table=coef_table,
        stats={"Concordance index": cph.concordance_index_, "Log-likelihood": cph.log_likelihood_, "N": len(sub), "N events": int(sub[event_var].sum())},
        fitted_model=cph,
        plots={"Baseline survival": fig},
        warnings=ph_warnings,
    )


def run_parametric_survival(df: pd.DataFrame, duration_var: str, event_var: str, covariates: list[str], distribution: str = "Weibull") -> ModelResult:
    """Parametric Accelerated Failure Time (AFT) model — unlike Cox (semi-
    parametric, hazard ratios), this assumes a specific baseline distribution
    for survival time and reports time ratios (exp(coef) speeds up/slows
    down time-to-event, rather than the hazard)."""
    sub = df[[duration_var, event_var] + covariates].dropna()
    warnings = []
    if (sub[duration_var] <= 0).any():
        positive = sub[duration_var][sub[duration_var] > 0]
        eps = (positive.min() / 100) if not positive.empty else 1e-6
        sub = sub.copy()
        sub[duration_var] = sub[duration_var].clip(lower=eps)
        warnings.append(
            f"{duration_var} contained non-positive durations, which AFT models cannot handle (they model "
            f"log-time) — those values were clipped to {eps:.6g} before fitting."
        )

    fitter_cls = AFT_MODELS[distribution]
    model = fitter_cls()
    model.fit(sub, duration_col=duration_var, event_col=event_var)

    summary = model.summary
    cols_present = [c for c in ["coef", "exp(coef)", "se(coef)", "p", "coef lower 95%", "coef upper 95%"] if c in summary.columns]
    coef_table = summary[cols_present].rename(columns={"exp(coef)": "time_ratio", "se(coef)": "std_err", "p": "p_value"})

    fig = go.Figure()
    median_covariates = sub[covariates].median().to_frame().T if covariates else None
    sf = model.predict_survival_function(median_covariates) if median_covariates is not None else model.predict_survival_function(sub.iloc[[0]])
    fig.add_trace(go.Scatter(x=sf.index, y=sf.iloc[:, 0], mode="lines", name="At median covariates"))
    fig.update_layout(title=f"{distribution} AFT — predicted survival at median covariates", xaxis_title=duration_var, yaxis_title="Survival probability")

    return ModelResult(
        title=f"{distribution} AFT (Parametric Survival)",
        summary_text=(
            f"Accelerated Failure Time model, {distribution} baseline distribution. "
            "exp(coef) is a time ratio: values > 1 mean the covariate is associated with a longer "
            "survival time (opposite direction from a Cox hazard ratio).\n\n" + str(summary)
        ),
        coef_table=coef_table,
        stats={
            "Concordance index": model.concordance_index_,
            "Log-likelihood": model.log_likelihood_,
            "AIC": model.AIC_,
            "N": len(sub),
            "N events": int(sub[event_var].sum()),
        },
        fitted_model=model,
        plots={"Predicted survival": fig},
        warnings=warnings,
    )
