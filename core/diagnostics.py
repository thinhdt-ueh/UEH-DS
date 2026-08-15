"""Shared Plotly diagnostic plots reused across model pages."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from scipy import stats
from statsmodels.graphics.tsaplots import acf, pacf


def residual_vs_fitted(fitted: np.ndarray, resid: np.ndarray) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fitted, y=resid, mode="markers", marker=dict(size=6, opacity=0.7)))
    fig.add_hline(y=0, line_dash="dash", line_color="red")
    fig.update_layout(title="Residuals vs Fitted", xaxis_title="Fitted values", yaxis_title="Residuals")
    return fig


def qq_plot(resid: np.ndarray) -> go.Figure:
    resid = np.asarray(resid)
    resid = resid[~np.isnan(resid)]
    (osm, osr), (slope, intercept, r) = stats.probplot(resid, dist="norm")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Residuals"))
    fig.add_trace(go.Scatter(x=osm, y=slope * osm + intercept, mode="lines", name="Reference line"))
    fig.update_layout(title="Normal Q-Q Plot", xaxis_title="Theoretical quantiles", yaxis_title="Sample quantiles")
    return fig


def histogram(values: np.ndarray, title: str = "Distribution") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=values, nbinsx=30))
    fig.update_layout(title=title)
    return fig


def line_plot(x, y_dict: dict[str, np.ndarray], title: str = "") -> go.Figure:
    fig = go.Figure()
    for name, y in y_dict.items():
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name))
    fig.update_layout(title=title)
    return fig


def acf_pacf_plot(series: np.ndarray, nlags: int = 20) -> go.Figure:
    series = np.asarray(series)
    series = series[~np.isnan(series)]
    nlags = min(nlags, len(series) // 2 - 1) if len(series) > 4 else 1
    nlags = max(nlags, 1)
    acf_vals = acf(series, nlags=nlags, fft=True)
    pacf_vals = pacf(series, nlags=nlags)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(range(len(acf_vals))), y=acf_vals, name="ACF"))
    fig.add_trace(go.Bar(x=list(range(len(pacf_vals))), y=pacf_vals, name="PACF", visible="legendonly"))
    fig.update_layout(title="ACF (toggle legend for PACF)", barmode="group")
    return fig
