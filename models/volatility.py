"""ARCH, GARCH, EGARCH, IGARCH volatility models via the `arch` package."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from arch import arch_model

from core.model_result import ModelResult

VOL_MODEL_MAP = {
    "ARCH": dict(vol="ARCH", p=1, o=0, q=0),
    "GARCH": dict(vol="GARCH", p=1, o=0, q=1),
    "EGARCH": dict(vol="EGARCH", p=1, o=1, q=1),
    "IGARCH": dict(vol="GARCH", p=1, o=0, q=1),  # integrated constraint applied post-hoc via note
}


def run_volatility_model(
    df: pd.DataFrame,
    series_col: str,
    model_type: str = "GARCH",
    p: int = 1,
    q: int = 1,
    o: int = 0,
    dist: str = "normal",
    mean: str = "Constant",
    rescale: bool = True,
) -> ModelResult:
    series = df[series_col].dropna().astype(float)
    scale = 100.0 if rescale and series.abs().mean() < 1 else 1.0
    y = series * scale

    vol = "EGARCH" if model_type == "EGARCH" else "GARCH"
    am = arch_model(y, mean=mean, vol=vol, p=p, o=o, q=q, dist=dist)
    res = am.fit(disp="off")

    if model_type == "IGARCH":
        note = (
            "IGARCH constrains alpha + beta = 1 (unit persistence). This implementation reports the "
            "unconstrained GARCH(1,1) fit and flags the estimated persistence; a fully constrained "
            "optimizer is not exposed by the `arch` package, so treat the reported alpha+beta as the "
            "IGARCH persistence diagnostic rather than a constrained MLE."
        )
    else:
        note = ""

    coef_table = pd.DataFrame({"coef": res.params, "std_err": res.std_err, "p_value": res.pvalues})

    cond_vol = res.conditional_volatility / scale
    fig_vol = go.Figure()
    fig_vol.add_trace(go.Scatter(x=list(range(len(cond_vol))), y=cond_vol.values, mode="lines", name="Conditional volatility"))
    fig_vol.update_layout(title=f"{model_type} conditional volatility", xaxis_title="Time", yaxis_title="Volatility (std dev)")

    resid = res.resid / scale
    fig_resid = go.Figure()
    fig_resid.add_trace(go.Scatter(x=list(range(len(resid))), y=resid.values, mode="lines", name="Standardized residuals"))
    fig_resid.update_layout(title="Residuals")

    persistence = None
    if "alpha[1]" in res.params.index and "beta[1]" in res.params.index:
        persistence = float(res.params.get("alpha[1]", 0) + res.params.get("beta[1]", 0))

    stats_dict = {"Log-likelihood": res.loglikelihood, "AIC": res.aic, "BIC": res.bic, "N": int(res.nobs)}
    if persistence is not None:
        stats_dict["Persistence (alpha+beta)"] = persistence

    warnings = [note] if note else []
    return ModelResult(
        title=f"{model_type}({p},{q}) volatility model — mean: {mean}, dist: {dist}",
        summary_text=str(res.summary()),
        coef_table=coef_table,
        stats=stats_dict,
        fitted_model=res,
        plots={"Conditional volatility": fig_vol, "Standardized residuals": fig_resid},
        warnings=warnings,
    )
