from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import all_columns, numeric_columns, require_dataset
from models.deep_learning import run_deep_learning_forecast
from models.timeseries import (
    run_arfima,
    run_arima,
    run_exponential_smoothing,
    run_granger_causality,
    run_prophet_forecast,
    run_sarima,
    run_structural_time_series,
    run_var,
    run_vecm,
)

page_header("⏱️ Time Series", "⏱️ Chuỗi Thời gian")

df = require_dataset()
if df is not None:
    num_cols = numeric_columns(df)
    cols = all_columns(df)
    tabs = st.tabs(
        [
            "ARIMA",
            "SARIMA",
            t("Exponential Smoothing", "Làm trơn Mũ (Holt-Winters)"),
            "ARFIMA",
            "VAR",
            "VECM",
            t("Granger Causality", "Kiểm định Nhân quả Granger"),
            t("Structural Time Series", "Chuỗi Thời gian Cấu trúc"),
            "Prophet",
            t("Deep Learning", "Học sâu"),
        ]
    )

    with tabs[0]:
        st.subheader("ARIMA")
        series_col = st.selectbox(t("Series", "Chuỗi"), num_cols, key="arima_series")
        c1, c2, c3 = st.columns(3)
        p = c1.number_input(t("p (AR order)", "p (bậc AR)"), 0, 10, 1, key="arima_p")
        d = c2.number_input(t("d (differencing)", "d (bậc sai phân)"), 0, 3, 1, key="arima_d")
        q = c3.number_input(t("q (MA order)", "q (bậc MA)"), 0, 10, 1, key="arima_q")
        steps = st.slider(t("Forecast steps", "Số bước dự báo"), 1, 50, 10, key="arima_steps")
        if st.button(t("Run ARIMA", "Chạy ARIMA"), key="run_arima"):
            render_result(run_arima(df, series_col, int(p), int(d), int(q), forecast_steps=steps))

    with tabs[1]:
        st.subheader("SARIMA")
        series_col = st.selectbox(t("Series", "Chuỗi"), num_cols, key="sarima_series")
        st.markdown(t("Non-seasonal order (p, d, q)", "Bậc phi mùa vụ (p, d, q)"))
        c1, c2, c3 = st.columns(3)
        p = c1.number_input("p", 0, 5, 1, key="sarima_p")
        d = c2.number_input("d", 0, 2, 1, key="sarima_d")
        q = c3.number_input("q", 0, 5, 1, key="sarima_q")
        st.markdown(t("Seasonal order (P, D, Q, s)", "Bậc mùa vụ (P, D, Q, s)"))
        c4, c5, c6, c7 = st.columns(4)
        P = c4.number_input("P", 0, 3, 1, key="sarima_P")
        D = c5.number_input("D", 0, 2, 0, key="sarima_D")
        Q = c6.number_input("Q", 0, 3, 1, key="sarima_Q")
        s = c7.number_input(t("s (season length)", "s (độ dài mùa vụ)"), 2, 365, 12, key="sarima_s")
        steps = st.slider(t("Forecast steps", "Số bước dự báo"), 1, 50, 10, key="sarima_steps")
        if st.button(t("Run SARIMA", "Chạy SARIMA"), key="run_sarima"):
            render_result(run_sarima(df, series_col, (int(p), int(d), int(q)), (int(P), int(D), int(Q), int(s)), forecast_steps=steps))

    with tabs[2]:
        st.subheader(t("Exponential Smoothing (Holt-Winters)", "Làm trơn Mũ (Holt-Winters)"))
        series_col = st.selectbox(t("Series", "Chuỗi"), num_cols, key="ets_series")
        c1, c2 = st.columns(2)
        trend_choice = c1.selectbox(t("Trend component", "Thành phần xu hướng"), ["None", "add", "mul"], key="ets_trend")
        damped = c2.checkbox(t("Damped trend", "Xu hướng suy giảm (damped)"), value=False, key="ets_damped", disabled=(trend_choice == "None"))
        c3, c4 = st.columns(2)
        use_seasonal = c3.checkbox(t("Include seasonal component", "Bao gồm thành phần mùa vụ"), value=False, key="ets_use_seasonal")
        seasonal_choice = c3.selectbox(t("Seasonal type", "Loại mùa vụ"), ["add", "mul"], key="ets_seasonal", disabled=not use_seasonal) if use_seasonal else None
        seasonal_periods = c4.number_input(t("Seasonal periods", "Chu kỳ mùa vụ"), 2, 365, 12, key="ets_periods", disabled=not use_seasonal) if use_seasonal else None
        steps = st.slider(t("Forecast steps", "Số bước dự báo"), 1, 50, 10, key="ets_steps")
        if st.button(t("Run Exponential Smoothing", "Chạy Làm trơn Mũ"), key="run_ets"):
            render_result(
                run_exponential_smoothing(
                    df, series_col,
                    trend=None if trend_choice == "None" else trend_choice,
                    seasonal=seasonal_choice,
                    seasonal_periods=int(seasonal_periods) if use_seasonal else None,
                    damped_trend=damped,
                    forecast_steps=steps,
                )
            )

    with tabs[3]:
        st.subheader("ARFIMA")
        st.caption(
            t(
                "Custom implementation — GPH estimate of the fractional differencing parameter d, then ARMA(p,q) on the fractionally differenced series.",
                "Cài đặt tự xây dựng — ước lượng tham số sai phân phân số d theo GPH, sau đó chạy ARMA(p,q) trên chuỗi đã sai phân phân số.",
            )
        )
        series_col = st.selectbox(t("Series", "Chuỗi"), num_cols, key="arfima_series")
        c1, c2 = st.columns(2)
        p = c1.number_input(t("p (AR order)", "p (bậc AR)"), 0, 5, 1, key="arfima_p")
        q = c2.number_input(t("q (MA order)", "q (bậc MA)"), 0, 5, 1, key="arfima_q")
        manual_d = st.checkbox(t("Set d manually (default: estimate via GPH)", "Tự đặt d (mặc định: ước lượng qua GPH)"), key="arfima_manual_d")
        d_val = st.slider("d", -0.5, 0.5, 0.2, key="arfima_d_val") if manual_d else None
        if st.button(t("Run ARFIMA", "Chạy ARFIMA"), key="run_arfima"):
            render_result(run_arfima(df, series_col, int(p), int(q), d=d_val))

    with tabs[4]:
        st.subheader(t("VAR — Vector Autoregression", "VAR — Tự hồi quy Vectơ"))
        endog = st.multiselect(t("Endogenous variables", "Biến nội sinh"), num_cols, key="var_endog")
        maxlags = st.slider(t("Max lags to search", "Số độ trễ tối đa để tìm"), 1, 20, 8, key="var_maxlags")
        ic = st.selectbox(t("Lag selection criterion", "Tiêu chí chọn độ trễ"), ["aic", "bic", "hqic", "fpe"], key="var_ic")
        steps = st.slider(t("Forecast steps", "Số bước dự báo"), 1, 50, 10, key="var_steps")
        if st.button(t("Run VAR", "Chạy VAR"), key="run_var") and len(endog) >= 2:
            render_result(run_var(df, endog, maxlags=maxlags, ic=ic, forecast_steps=steps))

    with tabs[5]:
        st.subheader(t("VECM — Vector Error-Correction Model", "VECM — Mô hình Hiệu chỉnh Sai số Vectơ"))
        endog = st.multiselect(t("Endogenous variables (I(1), cointegrated)", "Biến nội sinh (I(1), đồng liên kết)"), num_cols, key="vecm_endog")
        k_ar_diff = st.slider(t("Lagged differences (k_ar_diff)", "Số sai phân trễ (k_ar_diff)"), 1, 10, 1, key="vecm_lags")
        auto_rank = st.checkbox(t("Use Johansen-suggested cointegration rank", "Dùng hạng đồng liên kết theo gợi ý của Johansen"), value=True, key="vecm_auto_rank")
        rank = None if auto_rank else st.slider(t("Cointegration rank", "Hạng đồng liên kết"), 1, max(len(endog) - 1, 1), 1, key="vecm_rank")
        if st.button(t("Run VECM", "Chạy VECM"), key="run_vecm") and len(endog) >= 2:
            render_result(run_vecm(df, endog, coint_rank=rank, k_ar_diff=k_ar_diff))

    with tabs[6]:
        st.subheader(t("Granger Causality", "Kiểm định Nhân quả Granger"))
        st.caption(
            t(
                "Tests whether the past of one series helps predict another, beyond that series' own past. Does NOT imply true causation.",
                "Kiểm tra xem quá khứ của một chuỗi có giúp dự đoán chuỗi kia hay không, ngoài quá khứ của chính chuỗi đó. KHÔNG hàm ý quan hệ nhân quả thực sự.",
            )
        )
        c1, c2 = st.columns(2)
        cause_col = c1.selectbox(t("Cause (X)", "Biến nguyên nhân (X)"), num_cols, key="granger_cause")
        effect_col = c2.selectbox(t("Effect (Y)", "Biến kết quả (Y)"), [c for c in num_cols if c != cause_col], key="granger_effect")
        max_lag = st.slider(t("Max lag to test", "Số độ trễ tối đa"), 1, 20, 4, key="granger_maxlag")
        if st.button(t("Run Granger Causality test", "Chạy kiểm định Nhân quả Granger"), key="run_granger"):
            render_result(run_granger_causality(df, cause_col, effect_col, max_lag=max_lag))

    with tabs[7]:
        st.subheader(t("Structural Time Series (Unobserved Components)", "Chuỗi Thời gian Cấu trúc (Thành phần Ẩn)"))
        st.caption(
            t(
                "State-space (Kalman filter) alternative to ARIMA that decomposes the series into interpretable level, trend and seasonal components.",
                "Phương án thay thế ARIMA theo dạng không gian trạng thái (bộ lọc Kalman), phân rã chuỗi thành các thành phần dễ diễn giải: mức (level), xu hướng (trend), mùa vụ (seasonal).",
            )
        )
        series_col = st.selectbox(t("Series", "Chuỗi"), num_cols, key="sts_series")
        level_choice = st.selectbox(
            t("Level specification", "Đặc tả thành phần mức"),
            ["local level", "random walk", "local linear trend", "smooth trend"],
            key="sts_level",
        )
        c1, c2 = st.columns(2)
        use_trend = c1.checkbox(t("Include trend", "Bao gồm xu hướng"), value=False, key="sts_use_trend")
        use_cycle = c2.checkbox(t("Include cycle", "Bao gồm chu kỳ"), value=False, key="sts_use_cycle")
        use_seasonal = st.checkbox(t("Include seasonal component", "Bao gồm thành phần mùa vụ"), value=False, key="sts_use_seasonal")
        seasonal_periods = st.number_input(t("Seasonal periods", "Chu kỳ mùa vụ"), 2, 365, 12, key="sts_periods", disabled=not use_seasonal) if use_seasonal else None
        steps = st.slider(t("Forecast steps", "Số bước dự báo"), 1, 50, 10, key="sts_steps")
        if st.button(t("Run Structural Time Series", "Chạy Chuỗi Thời gian Cấu trúc"), key="run_sts"):
            render_result(
                run_structural_time_series(
                    df, series_col,
                    level=level_choice,
                    trend=use_trend,
                    seasonal_periods=int(seasonal_periods) if use_seasonal else None,
                    cycle=use_cycle,
                    forecast_steps=steps,
                )
            )

    with tabs[8]:
        st.subheader("Prophet")
        st.caption(
            t(
                "Facebook/Meta's additive forecasting model (trend + seasonality) — popular for business time series with strong weekly/yearly patterns. Works best with an actual date column.",
                "Mô hình dự báo cộng tính của Facebook/Meta (xu hướng + mùa vụ) — phổ biến cho chuỗi thời gian kinh doanh có mẫu hình tuần/năm rõ rệt. Hoạt động tốt nhất khi có cột ngày tháng thực sự.",
            )
        )
        series_col = st.selectbox(t("Series", "Chuỗi"), num_cols, key="prophet_series")
        use_date = st.checkbox(t("Use a date column", "Dùng một cột ngày tháng"), value=True, key="prophet_use_date")
        date_col = st.selectbox(t("Date column", "Cột ngày tháng"), [c for c in cols if c != series_col], key="prophet_date_col") if use_date else None
        c1, c2 = st.columns(2)
        freq = c1.selectbox(t("Frequency", "Tần suất"), ["D", "W", "M", "Q", "Y"], key="prophet_freq")
        steps = c2.slider(t("Forecast steps", "Số bước dự báo"), 1, 365, 30, key="prophet_steps")
        if st.button(t("Run Prophet", "Chạy Prophet"), key="run_prophet"):
            try:
                render_result(run_prophet_forecast(df, series_col, date_col=date_col, forecast_steps=steps, freq=freq))
            except (ValueError, RuntimeError) as exc:
                if "cmdstan" in str(exc).lower():
                    st.error(
                        t(
                            "Prophet requires a compiled CmdStan backend that isn't bundled with this build. This model is unavailable here.",
                            "Prophet cần một CmdStan đã biên dịch sẵn nhưng bản này không đi kèm. Mô hình này không khả dụng ở đây.",
                        )
                    )
                else:
                    raise

    with tabs[9]:
        st.subheader(t("Deep Learning (RNN / LSTM / 1D-CNN)", "Học sâu (RNN / LSTM / 1D-CNN)"))
        st.caption(
            t(
                "Custom PyTorch sequence-window forecaster — trains on a sliding window of past values to predict the next one, then forecasts recursively.",
                "Bộ dự báo tự xây dựng bằng PyTorch, dùng cửa sổ trượt các giá trị quá khứ để dự đoán giá trị kế tiếp, sau đó dự báo đệ quy nhiều bước.",
            )
        )
        series_col = st.selectbox(t("Series", "Chuỗi"), num_cols, key="dl_series")
        method = st.selectbox(t("Architecture", "Kiến trúc"), ["LSTM", "RNN", "1D-CNN"], key="dl_method")
        c1, c2, c3 = st.columns(3)
        window_size = c1.slider(t("Window size (lookback)", "Kích thước cửa sổ (nhìn lại)"), 3, 50, 10, key="dl_window")
        hidden_size = c2.slider(t("Hidden size (RNN/LSTM only)", "Kích thước ẩn (chỉ RNN/LSTM)"), 4, 128, 32, key="dl_hidden", disabled=(method == "1D-CNN"))
        n_epochs = c3.slider(t("Training epochs", "Số vòng lặp huấn luyện"), 20, 500, 100, step=20, key="dl_epochs")
        c4, c5, c6 = st.columns(3)
        learning_rate = c4.select_slider(t("Learning rate", "Tốc độ học"), options=[0.001, 0.003, 0.01, 0.03, 0.1], value=0.01, key="dl_lr")
        test_size = c5.slider(t("Test set size", "Tỷ lệ tập kiểm tra"), 0.1, 0.4, 0.2, key="dl_test")
        steps = c6.slider(t("Forecast steps", "Số bước dự báo"), 1, 100, 10, key="dl_steps")
        if st.button(t("Train forecaster", "Huấn luyện bộ dự báo"), key="run_dl"):
            render_result(
                run_deep_learning_forecast(
                    df, series_col, method=method, window_size=window_size, hidden_size=hidden_size,
                    n_epochs=n_epochs, learning_rate=learning_rate, test_size=test_size, forecast_steps=steps,
                )
            )

render_footer()
