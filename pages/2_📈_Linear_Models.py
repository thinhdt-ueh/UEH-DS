from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import numeric_columns, require_dataset
from models.linear import GLM_FAMILIES, run_gls, run_glm, run_ols, run_quantile_regression, run_wls

page_header("📈 Linear Models", "📈 Mô hình Tuyến tính")

df = require_dataset()
if df is not None:
    num_cols = numeric_columns(df)
    tabs = st.tabs(["OLS", "WLS", "GLS", "GLM", t("Quantile Regression", "Hồi quy Phân vị")])

    with tabs[0]:
        st.subheader(t("OLS — Ordinary Least Squares", "OLS — Bình phương Tối thiểu Thông thường"))
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="ols_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="ols_indep")
        robust = st.selectbox(
            t("Standard errors", "Sai số chuẩn"),
            ["none", "HC1 (heteroskedasticity-robust)", "HAC (Newey-West)"],
            key="ols_robust",
        )
        if st.button(t("Run OLS", "Chạy OLS"), key="run_ols") and indep:
            render_result(run_ols(df, dep, indep, robust_se=robust))

    with tabs[1]:
        st.subheader(t("WLS — Weighted Least Squares", "WLS — Bình phương Tối thiểu có Trọng số"))
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="wls_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="wls_indep")
        weight = st.selectbox(t("Weight variable", "Biến trọng số"), [c for c in num_cols if c not in (dep, *indep)], key="wls_weight")
        if st.button(t("Run WLS", "Chạy WLS"), key="run_wls") and indep and weight:
            render_result(run_wls(df, dep, indep, weight))

    with tabs[2]:
        st.subheader(t("GLS — Generalized Least Squares", "GLS — Bình phương Tối thiểu Tổng quát"))
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="gls_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="gls_indep")
        structure = st.selectbox(
            t("Error covariance structure", "Cấu trúc hiệp phương sai sai số"),
            ["AR(1) autocorrelation", "Identity (equivalent to OLS)"],
            key="gls_structure",
        )
        if st.button(t("Run GLS", "Chạy GLS"), key="run_gls") and indep:
            render_result(run_gls(df, dep, indep, structure=structure))

    with tabs[3]:
        st.subheader(t("GLM — Generalized Linear Model", "GLM — Mô hình Tuyến tính Suy rộng"))
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="glm_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="glm_indep")
        family = st.selectbox(t("Family", "Họ phân phối"), list(GLM_FAMILIES.keys()), key="glm_family")
        if st.button(t("Run GLM", "Chạy GLM"), key="run_glm") and indep:
            render_result(run_glm(df, dep, indep, family=family))

    with tabs[4]:
        st.subheader(t("Quantile Regression", "Hồi quy Phân vị"))
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="qr_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="qr_indep")
        quantiles = st.multiselect(t("Quantiles", "Các phân vị"), [0.1, 0.25, 0.5, 0.75, 0.9], default=[0.25, 0.5, 0.75], key="qr_quantiles")
        if st.button(t("Run Quantile Regression", "Chạy Hồi quy Phân vị"), key="run_qr") and indep and quantiles:
            render_result(run_quantile_regression(df, dep, indep, sorted(quantiles)))

render_footer()
