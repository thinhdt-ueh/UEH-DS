from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import get_active_dataset, numeric_columns
from models.simulation import ERROR_DISTS, run_bootstrap_ols, run_monte_carlo_ols

page_header("🎲 Simulation / Bootstrap", "🎲 Mô phỏng / Bootstrap")

tab_mc, tab_boot = st.tabs([t("Monte Carlo Simulation", "Mô phỏng Monte Carlo"), "Bootstrap"])

with tab_mc:
    st.subheader(t("Monte Carlo Simulation — OLS bias & coverage demo", "Mô phỏng Monte Carlo — minh họa độ chệch & độ phủ CI của OLS"))
    st.caption(
        t(
            "Simulates y = intercept + slope*x + error many times to illustrate OLS sampling distribution, bias and CI coverage. Does not require a loaded dataset.",
            "Mô phỏng y = hệ số chặn + hệ số góc*x + sai số nhiều lần để minh họa phân phối mẫu, độ chệch và độ phủ khoảng tin cậy của OLS. Không cần tải dữ liệu.",
        )
    )
    c1, c2, c3 = st.columns(3)
    n_obs = c1.number_input(t("Sample size (n)", "Cỡ mẫu (n)"), 10, 5000, 100)
    true_intercept = c2.number_input(t("True intercept", "Hệ số chặn thực"), value=1.0)
    true_slope = c3.number_input(t("True slope", "Hệ số góc thực"), value=2.0)
    c4, c5, c6 = st.columns(3)
    error_sd = c4.number_input(t("Error std dev", "Độ lệch chuẩn sai số"), value=1.0, min_value=0.01)
    # Option values are dict keys looked up by the model function — keep them untranslated.
    error_dist = c5.selectbox(t("Error distribution", "Phân phối sai số"), list(ERROR_DISTS.keys()))
    n_sims = c6.number_input(t("Number of simulations", "Số lần mô phỏng"), 100, 20000, 1000, step=100)
    if st.button(t("Run Monte Carlo simulation", "Chạy mô phỏng Monte Carlo")):
        render_result(
            run_monte_carlo_ols(
                n_obs=int(n_obs), true_intercept=true_intercept, true_slope=true_slope,
                error_sd=error_sd, error_dist=error_dist, n_simulations=int(n_sims),
            )
        )

with tab_boot:
    st.subheader(t("Bootstrap Resampling", "Lấy mẫu lại Bootstrap"))
    st.caption(
        t(
            "Compares asymptotic standard errors/CIs from an OLS fit on your data against bootstrap standard errors and percentile CIs.",
            "So sánh sai số chuẩn/khoảng tin cậy tiệm cận từ OLS trên dữ liệu của bạn với sai số chuẩn và khoảng tin cậy phân vị từ bootstrap.",
        )
    )
    df = get_active_dataset()
    if df is None or df.empty:
        st.info(t("Load a dataset on the Data page to run the bootstrap on real data.", "Tải dữ liệu ở trang Data để chạy bootstrap trên dữ liệu thực."))
    else:
        num_cols = numeric_columns(df)
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="boot_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="boot_indep")
        method = st.selectbox(
            t("Bootstrap method", "Phương pháp Bootstrap"),
            ["Pairs (case) bootstrap", "Residual bootstrap", "Block bootstrap (time series)"],
            key="boot_method",
        )
        c1, c2 = st.columns(2)
        n_boot = c1.slider(t("Number of bootstrap replications", "Số lần lặp bootstrap"), 100, 5000, 1000, step=100, key="boot_n")
        block_size = c2.slider(t("Block size (block bootstrap only)", "Kích thước khối (chỉ block bootstrap)"), 2, 50, 10, key="boot_block") if method.startswith("Block") else 10
        if st.button(t("Run Bootstrap", "Chạy Bootstrap"), key="run_boot") and indep:
            render_result(run_bootstrap_ols(df, dep, indep, method=method, n_boot=n_boot, block_size=block_size))

render_footer()
