"""Markov-Switching regression and autoregression."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from core.model_result import ModelResult


def run_markov_switching(
    df: pd.DataFrame,
    series_col: str,
    k_regimes: int = 2,
    switching_variance: bool = True,
    model_kind: str = "Regression (mean-switching)",
    ar_order: int = 1,
) -> ModelResult:
    series = df[series_col].dropna().reset_index(drop=True)

    if model_kind.startswith("Autoregression"):
        model = MarkovAutoregression(series, k_regimes=k_regimes, order=ar_order, switching_variance=switching_variance)
    else:
        model = MarkovRegression(series, k_regimes=k_regimes, switching_variance=switching_variance)

    res = model.fit()

    coef_table = pd.DataFrame({"coef": res.params, "std_err": res.bse, "p_value": res.pvalues})

    smoothed = res.smoothed_marginal_probabilities
    fig = go.Figure()
    for regime in range(k_regimes):
        col = smoothed[regime] if hasattr(smoothed, "__getitem__") else smoothed.iloc[:, regime]
        fig.add_trace(go.Scatter(x=list(range(len(col))), y=col.values, mode="lines", name=f"Regime {regime}"))
    fig.update_layout(title="Smoothed regime probabilities", xaxis_title="Time", yaxis_title="Probability")

    fig_series = go.Figure()
    fig_series.add_trace(go.Scatter(x=list(range(len(series))), y=series.values, mode="lines", name=series_col))
    fig_series.update_layout(title=f"{series_col} over time")

    return ModelResult(
        title=f"Markov-Switching {model_kind} ({k_regimes} regimes)",
        summary_text=str(res.summary()),
        coef_table=coef_table,
        stats={"Log-likelihood": res.llf, "AIC": res.aic, "BIC": res.bic, "N": len(series)},
        fitted_model=res,
        plots={"Smoothed regime probabilities": fig, "Series": fig_series},
    )
