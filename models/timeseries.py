"""ARIMA, SARIMA, ARFIMA, VAR, VECM."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

from core.diagnostics import acf_pacf_plot, histogram, line_plot
from core.model_result import ModelResult

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def _forecast_plot(series: pd.Series, forecast: pd.Series, ci_lower=None, ci_upper=None, title="Forecast") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index.astype(str), y=series.values, mode="lines", name="Observed"))
    fig.add_trace(go.Scatter(x=forecast.index.astype(str), y=forecast.values, mode="lines", name="Forecast", line=dict(dash="dash")))
    if ci_lower is not None and ci_upper is not None:
        fig.add_trace(go.Scatter(x=list(forecast.index.astype(str)) + list(forecast.index.astype(str))[::-1],
                                  y=list(ci_upper) + list(ci_lower)[::-1], fill="toself",
                                  fillcolor="rgba(11,95,255,0.15)", line=dict(color="rgba(0,0,0,0)"), name="95% CI"))
    fig.update_layout(title=title)
    return fig


def run_arima(df: pd.DataFrame, series_col: str, p: int, d: int, q: int, forecast_steps: int = 10) -> ModelResult:
    series = df[series_col].dropna().reset_index(drop=True)
    model = ARIMA(series, order=(p, d, q))
    res = model.fit()
    fc = res.get_forecast(steps=forecast_steps)
    mean_fc = fc.predicted_mean
    ci = fc.conf_int()
    mean_fc.index = range(len(series), len(series) + forecast_steps)
    ci.index = mean_fc.index

    coef_table = pd.DataFrame({"coef": res.params, "std_err": res.bse, "p_value": res.pvalues})
    return ModelResult(
        title=f"ARIMA({p},{d},{q})",
        summary_text=str(res.summary()),
        coef_table=coef_table,
        stats={"AIC": res.aic, "BIC": res.bic, "Log-likelihood": res.llf, "N": len(series)},
        fitted_model=res,
        plots={
            "Forecast": _forecast_plot(series, mean_fc, ci.iloc[:, 0], ci.iloc[:, 1], f"ARIMA({p},{d},{q}) forecast"),
            "ACF/PACF of series": acf_pacf_plot(series.values),
            "Residual distribution": histogram(res.resid.values, "Residual distribution"),
        },
    )


def run_sarima(
    df: pd.DataFrame, series_col: str, order: tuple[int, int, int], seasonal_order: tuple[int, int, int, int], forecast_steps: int = 10
) -> ModelResult:
    series = df[series_col].dropna().reset_index(drop=True)
    model = SARIMAX(series, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    fc = res.get_forecast(steps=forecast_steps)
    mean_fc = fc.predicted_mean
    ci = fc.conf_int()
    mean_fc.index = range(len(series), len(series) + forecast_steps)
    ci.index = mean_fc.index

    coef_table = pd.DataFrame({"coef": res.params, "std_err": res.bse, "p_value": res.pvalues})
    return ModelResult(
        title=f"SARIMA{order}x{seasonal_order}",
        summary_text=str(res.summary()),
        coef_table=coef_table,
        stats={"AIC": res.aic, "BIC": res.bic, "Log-likelihood": res.llf, "N": len(series)},
        fitted_model=res,
        plots={
            "Forecast": _forecast_plot(series, mean_fc, ci.iloc[:, 0], ci.iloc[:, 1], "SARIMA forecast"),
            "ACF/PACF of series": acf_pacf_plot(series.values),
        },
    )


def run_exponential_smoothing(
    df: pd.DataFrame,
    series_col: str,
    trend: str | None = "add",
    seasonal: str | None = None,
    seasonal_periods: int | None = None,
    damped_trend: bool = False,
    forecast_steps: int = 10,
) -> ModelResult:
    series = df[series_col].dropna().reset_index(drop=True)
    if seasonal is not None and (not seasonal_periods or seasonal_periods < 2):
        raise ValueError("Seasonal periods must be >= 2 when a seasonal component is selected.")

    model = ExponentialSmoothing(
        series,
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=seasonal_periods if seasonal else None,
        damped_trend=damped_trend if trend else False,
        initialization_method="estimated",
    )
    res = model.fit()

    mean_fc = res.forecast(forecast_steps)
    mean_fc.index = range(len(series), len(series) + forecast_steps)

    # res.params is a plain dict that can mix scalars with an array (initial_seasons,
    # one value per season) — flatten so every cell is a plain scalar for display/export.
    params_rows = []
    for name, value in res.params.items():
        if isinstance(value, np.ndarray):
            for i, v in enumerate(value):
                params_rows.append({"parameter": f"{name}[{i}]", "value": float(v)})
        else:
            params_rows.append({"parameter": name, "value": value})
    params_table = pd.DataFrame(params_rows).set_index("parameter")

    method_desc = f"trend={trend or 'none'}, seasonal={seasonal or 'none'}"
    if seasonal:
        method_desc += f", seasonal_periods={seasonal_periods}"

    return ModelResult(
        title="Exponential Smoothing (Holt-Winters)",
        summary_text=str(res.summary()),
        coef_table=params_table,
        stats={"AIC": res.aic, "BIC": res.bic, "SSE": res.sse, "N": len(series)},
        fitted_model=res,
        plots={
            "Forecast": _forecast_plot(series, mean_fc, title=f"Exponential Smoothing forecast ({method_desc})"),
            "ACF/PACF of series": acf_pacf_plot(series.values),
        },
    )


def _fractional_diff(series: np.ndarray, d: float, threshold: float = 1e-4) -> np.ndarray:
    """Hosking-style fractional differencing filter."""
    max_lag = max(min(100, len(series) // 3), 1)
    weights = [1.0]
    k = 1
    while k <= max_lag:
        w_k = -weights[-1] * (d - k + 1) / k
        weights.append(w_k)
        if abs(w_k) < threshold and k > 10:
            break
        k += 1
    weights = np.array(weights)
    out = np.full(len(series), np.nan)
    for i in range(len(weights) - 1, len(series)):
        out[i] = np.dot(weights, series[i - len(weights) + 1 : i + 1][::-1])
    return out


def _estimate_d_gph(series: np.ndarray) -> float:
    """GPH (Geweke-Porter-Hudak) semiparametric estimate of the fractional
    differencing parameter d, based on the periodogram regression."""
    n = len(series)
    m = int(n**0.5)
    freqs = 2 * np.pi * np.arange(1, m + 1) / n
    fft_vals = np.fft.fft(series - series.mean())
    periodogram = (np.abs(fft_vals) ** 2) / (2 * np.pi * n)
    y = np.log(periodogram[1 : m + 1])
    x = np.log(4 * np.sin(freqs / 2) ** 2)
    import statsmodels.api as sm

    X = sm.add_constant(x)
    res = sm.OLS(y, X).fit()
    d_hat = -res.params[1]
    return float(d_hat)


def run_arfima(df: pd.DataFrame, series_col: str, p: int, q: int, d: float | None = None) -> ModelResult:
    series = df[series_col].dropna().to_numpy(float)
    d_hat = d if d is not None else _estimate_d_gph(series)
    diffed = _fractional_diff(series, d_hat)
    diffed = diffed[~np.isnan(diffed)]

    model = ARIMA(diffed, order=(p, 0, q))
    res = model.fit()
    coef_table = pd.DataFrame({"coef": res.params, "std_err": res.bse, "p_value": res.pvalues})
    return ModelResult(
        title=f"ARFIMA({p}, d={d_hat:.3f}, {q})",
        summary_text=(
            f"Fractional differencing parameter d estimated via GPH periodogram regression: d = {d_hat:.4f}.\n"
            f"An ARMA({p},{q}) model is then fit to the fractionally differenced series (Hosking filter).\n\n"
            + str(res.summary())
        ),
        coef_table=coef_table,
        stats={"d (fractional)": d_hat, "AIC": res.aic, "BIC": res.bic, "N": len(diffed)},
        fitted_model=res,
        plots={"ACF/PACF of fractionally differenced series": acf_pacf_plot(diffed)},
        is_custom_implementation=True,
    )


def run_var(df: pd.DataFrame, cols: list[str], maxlags: int = 8, ic: str = "aic", forecast_steps: int = 10) -> ModelResult:
    data = df[cols].dropna()
    model = VAR(data)
    res = model.fit(maxlags=maxlags, ic=ic)
    fc = res.forecast(data.values[-res.k_ar :], steps=forecast_steps)
    fc_df = pd.DataFrame(fc, columns=cols, index=range(len(data), len(data) + forecast_steps))

    term_names = list(res.params.index) if hasattr(res.params, "index") else [f"term{i}" for i in range(res.params.shape[0])]
    params_arr = np.asarray(res.params)
    stderr_arr = np.asarray(res.stderr)
    pvalues_arr = np.asarray(res.pvalues)

    coef_rows = []
    for i, col in enumerate(cols):
        for j, term in enumerate(term_names):
            coef_rows.append({"equation": col, "term": term, "coef": params_arr[j, i], "std_err": stderr_arr[j, i], "p_value": pvalues_arr[j, i]})
    coef_table = pd.DataFrame(coef_rows)

    plots = {"Forecast": line_plot(list(range(len(data))) + list(fc_df.index), {c: np.concatenate([data[c].values, fc_df[c].values]) for c in cols}, "VAR forecast (levels continue past observed range)")}

    return ModelResult(
        title=f"VAR (lag order {res.k_ar}, selected by {ic.upper()})",
        summary_text=str(res.summary()),
        coef_table=coef_table.set_index(["equation", "term"]),
        stats={"Lag order": res.k_ar, "AIC": res.aic, "BIC": res.bic, "N": len(data)},
        fitted_model=res,
        plots=plots,
    )


def run_vecm(df: pd.DataFrame, cols: list[str], coint_rank: int | None = None, k_ar_diff: int = 1) -> ModelResult:
    data = df[cols].dropna()
    johansen = coint_johansen(data, det_order=0, k_ar_diff=k_ar_diff)
    trace_stats = johansen.lr1
    crit_95 = johansen.cvt[:, 1]

    # Sequential trace test: start at rank<=0, keep incrementing the rank
    # only while the null "rank<=r" is rejected; stop (don't look further)
    # at the first r that is NOT rejected. Summing all individually-
    # significant rows (without this stopping rule) overstates the rank
    # whenever a later, less powerful test happens to be spuriously
    # significant on its own.
    rank_suggested = 0
    for stat, crit in zip(trace_stats, crit_95):
        if stat > crit:
            rank_suggested += 1
        else:
            break

    rank = coint_rank if coint_rank is not None else max(rank_suggested, 1)

    model = VECM(data, k_ar_diff=k_ar_diff, coint_rank=rank)
    res = model.fit()

    johansen_table = pd.DataFrame(
        {"rank <=": range(len(trace_stats)), "trace_stat": trace_stats, "critical_value_95%": crit_95}
    )

    coef_table = pd.DataFrame(res.alpha, index=cols, columns=[f"ECT{i+1}" for i in range(rank)])

    warnings = []
    if rank_suggested == 0:
        warnings.append(
            "The Johansen trace test found no evidence of cointegration (suggested rank = 0) — a VECM "
            f"forces rank >= 1 by construction, so rank={rank} is being fit anyway. Consider a VAR in "
            "differences instead if you don't have a specific cointegrating relationship in mind."
        )

    return ModelResult(
        title=f"VECM (cointegration rank = {rank}, Johansen-suggested = {rank_suggested})",
        summary_text=str(res.summary()),
        coef_table=coef_table,
        extra_tables={"Johansen trace test": johansen_table},
        stats={"Cointegration rank used": rank, "N": len(data)},
        fitted_model=res,
        warnings=warnings,
    )


def run_granger_causality(df: pd.DataFrame, cause_col: str, effect_col: str, max_lag: int = 4) -> ModelResult:
    """Tests whether `cause_col` Granger-causes `effect_col`: does the past
    of `cause_col` help predict `effect_col` beyond `effect_col`'s own past?"""
    data = df[[effect_col, cause_col]].dropna()
    result = grangercausalitytests(data, maxlag=max_lag)

    rows = []
    for lag, (tests, _) in result.items():
        rows.append(
            {
                "lag": lag,
                "F_stat": tests["ssr_ftest"][0],
                "F_pvalue": tests["ssr_ftest"][1],
                "chi2_stat": tests["ssr_chi2test"][0],
                "chi2_pvalue": tests["ssr_chi2test"][1],
            }
        )
    table = pd.DataFrame(rows).set_index("lag")
    best_lag = int(table["F_pvalue"].idxmin())
    best_p = float(table.loc[best_lag, "F_pvalue"])

    verdict = (
        f"'{cause_col}' Granger-causes '{effect_col}' at the 5% level (best p-value {best_p:.4f} at lag {best_lag})."
        if best_p < 0.05
        else f"No evidence that '{cause_col}' Granger-causes '{effect_col}' at the 5% level (best p-value {best_p:.4f} at lag {best_lag})."
    )

    fig = go.Figure(go.Scatter(x=table.index, y=table["F_pvalue"], mode="lines+markers", name="F-test p-value"))
    fig.add_hline(y=0.05, line_dash="dash", line_color="red", annotation_text="5% threshold")
    fig.update_layout(title=f"Granger causality: {cause_col} → {effect_col}", xaxis_title="Lag", yaxis_title="p-value (F-test)")

    return ModelResult(
        title=f"Granger Causality: {cause_col} → {effect_col}",
        summary_text=f"H0: '{cause_col}' does NOT Granger-cause '{effect_col}'.\n\n{verdict}",
        coef_table=table,
        stats={"Best lag": best_lag, "Best F p-value": best_p, "N": len(data)},
        fitted_model=None,
        plots={"p-value by lag": fig},
    )


def run_structural_time_series(
    df: pd.DataFrame,
    series_col: str,
    level: str = "local level",
    trend: bool = False,
    seasonal_periods: int | None = None,
    cycle: bool = False,
    forecast_steps: int = 10,
) -> ModelResult:
    """Structural / Unobserved Components time series model — a state-space
    (Kalman filter) alternative to ARIMA that decomposes the series into
    interpretable level, trend, seasonal and cycle components."""
    series = df[series_col].dropna().reset_index(drop=True)

    model = UnobservedComponents(
        series,
        level=level,
        trend=trend,
        freq_seasonal=[{"period": seasonal_periods, "harmonics": 2}] if seasonal_periods else None,
        cycle=cycle,
        stochastic_cycle=cycle,
    )
    res = model.fit(disp=False)

    fc = res.get_forecast(forecast_steps)
    mean_fc = fc.predicted_mean
    ci = fc.conf_int()
    mean_fc.index = range(len(series), len(series) + forecast_steps)
    ci.index = mean_fc.index

    coef_table = pd.DataFrame({"coef": res.params, "std_err": res.bse, "p_value": res.pvalues})

    components = pd.DataFrame({"observed": series.values}, index=series.index)
    for attr_name, col_name in (("level", "level"), ("trend", "trend")):
        try:
            comp = getattr(res, attr_name, None)
            if comp is not None:
                components[col_name] = np.asarray(comp["smoothed"])
        except Exception:
            pass
    fig_components = go.Figure()
    for col in components.columns:
        fig_components.add_trace(go.Scatter(x=components.index, y=components[col], mode="lines", name=col))
    fig_components.update_layout(title="Decomposed components")

    return ModelResult(
        title=f"Structural Time Series ({level}{', trend' if trend else ''}{', seasonal' if seasonal_periods else ''}{', cycle' if cycle else ''})",
        summary_text=str(res.summary()),
        coef_table=coef_table,
        stats={"AIC": res.aic, "BIC": res.bic, "Log-likelihood": res.llf, "N": len(series)},
        fitted_model=res,
        plots={
            "Forecast": _forecast_plot(series, mean_fc, ci.iloc[:, 0], ci.iloc[:, 1], "Structural time series forecast"),
            "Components": fig_components,
        },
    )


def run_prophet_forecast(
    df: pd.DataFrame,
    series_col: str,
    date_col: str | None = None,
    forecast_steps: int = 30,
    freq: str = "D",
    yearly_seasonality: str = "auto",
    weekly_seasonality: str = "auto",
) -> ModelResult:
    """Facebook/Meta Prophet — additive forecasting model (trend + seasonality
    + holiday effects) popular for business time series with strong seasonal
    patterns. Needs an actual date axis; if no date column is picked, a
    synthetic daily sequence is used and seasonality estimates should not be
    trusted."""
    cols = [series_col] + ([date_col] if date_col else [])
    sub = df[cols].dropna()

    if date_col:
        ds = pd.to_datetime(sub[date_col])
    else:
        ds = pd.date_range("2020-01-01", periods=len(sub), freq=freq)

    prophet_df = pd.DataFrame({"ds": pd.Series(ds).reset_index(drop=True), "y": sub[series_col].astype(float).reset_index(drop=True)})

    model = Prophet(yearly_seasonality=yearly_seasonality, weekly_seasonality=weekly_seasonality)
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=forecast_steps, freq=freq)
    forecast = model.predict(future)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prophet_df["ds"], y=prophet_df["y"], mode="markers", name="Observed", marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat"], mode="lines", name="Forecast"))
    fig.add_trace(
        go.Scatter(
            x=list(forecast["ds"]) + list(forecast["ds"])[::-1],
            y=list(forecast["yhat_upper"]) + list(forecast["yhat_lower"])[::-1],
            fill="toself", fillcolor="rgba(11,95,255,0.15)", line=dict(color="rgba(0,0,0,0)"), name="Uncertainty interval",
        )
    )
    fig.update_layout(title="Prophet forecast")

    fig_trend = go.Figure(go.Scatter(x=forecast["ds"], y=forecast["trend"], mode="lines"))
    fig_trend.update_layout(title="Trend component")

    coef_table = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(forecast_steps).set_index("ds")

    warnings = (
        []
        if date_col
        else ["No date column selected — using a synthetic daily date sequence starting 2020-01-01. Weekly/yearly seasonality estimates are not meaningful in this case."]
    )

    return ModelResult(
        title="Prophet Forecast",
        summary_text=(
            f"Prophet additive model, {'date column: ' + date_col if date_col else 'synthetic daily dates'}, "
            f"forecasting {forecast_steps} periods ahead (freq={freq})."
        ),
        coef_table=coef_table,
        stats={"N historical": len(prophet_df), "Forecast horizon": forecast_steps},
        fitted_model=model,
        plots={"Forecast": fig, "Trend component": fig_trend},
        warnings=warnings,
    )
