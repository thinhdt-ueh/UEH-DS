from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import all_columns, numeric_columns, require_dataset
from models.discrete import (
    run_heckman,
    run_logit,
    run_multinomial_logit,
    run_negative_binomial,
    run_ordered_model,
    run_poisson,
    run_probit,
    run_tobit,
)

page_header("🎯 Discrete & Limited Dependent Variable Models", "🎯 Mô hình Biến Rời rạc & Giới hạn")

df = require_dataset()
if df is not None:
    num_cols = numeric_columns(df)
    cols = all_columns(df)
    tabs = st.tabs(
        [
            "Logit",
            "Probit",
            t("Multinomial Logit", "Logit Đa thức"),
            t("Ordered Logit/Probit", "Logit/Probit Thứ bậc"),
            "Poisson",
            t("Negative Binomial", "Nhị thức Âm"),
            "Tobit",
            "Heckman",
        ]
    )

    with tabs[0]:
        st.subheader(t("Logit — binary outcome (0/1)", "Logit — biến kết quả nhị phân (0/1)"))
        dep = st.selectbox(t("Dependent variable (binary)", "Biến phụ thuộc (nhị phân)"), num_cols, key="logit_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="logit_indep")
        if st.button(t("Run Logit", "Chạy Logit"), key="run_logit") and indep:
            render_result(run_logit(df, dep, indep))

    with tabs[1]:
        st.subheader(t("Probit — binary outcome (0/1)", "Probit — biến kết quả nhị phân (0/1)"))
        dep = st.selectbox(t("Dependent variable (binary)", "Biến phụ thuộc (nhị phân)"), num_cols, key="probit_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="probit_indep")
        if st.button(t("Run Probit", "Chạy Probit"), key="run_probit") and indep:
            render_result(run_probit(df, dep, indep))

    with tabs[2]:
        st.subheader(t("Multinomial Logit — unordered categorical outcome", "Logit Đa thức — biến kết quả phân loại không thứ tự"))
        dep = st.selectbox(t("Dependent variable (categorical)", "Biến phụ thuộc (phân loại)"), cols, key="mnl_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="mnl_indep")
        if st.button(t("Run Multinomial Logit", "Chạy Logit Đa thức"), key="run_mnl") and indep:
            render_result(run_multinomial_logit(df, dep, indep))

    with tabs[3]:
        st.subheader(t("Ordered Logit / Probit — ordinal outcome", "Logit/Probit Thứ bậc — biến kết quả có thứ bậc"))
        dep = st.selectbox(t("Dependent variable (ordinal, integer-coded)", "Biến phụ thuộc (thứ bậc, mã hóa số nguyên)"), num_cols, key="ord_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="ord_indep")
        # Values feed statsmodels' `distr` parameter directly — keep them untranslated.
        link = st.selectbox(t("Link", "Hàm liên kết"), ["logit", "probit"], key="ord_link")
        if st.button(t("Run Ordered Model", "Chạy mô hình Thứ bậc"), key="run_ord") and indep:
            render_result(run_ordered_model(df, dep, indep, link=link))

    with tabs[4]:
        st.subheader(t("Poisson — count outcome", "Poisson — biến kết quả dạng đếm"))
        dep = st.selectbox(t("Dependent variable (counts)", "Biến phụ thuộc (số đếm)"), num_cols, key="poisson_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="poisson_indep")
        if st.button(t("Run Poisson", "Chạy Poisson"), key="run_poisson") and indep:
            render_result(run_poisson(df, dep, indep))

    with tabs[5]:
        st.subheader(t("Negative Binomial — overdispersed count outcome", "Nhị thức Âm — biến kết quả đếm phân tán quá mức"))
        dep = st.selectbox(t("Dependent variable (counts)", "Biến phụ thuộc (số đếm)"), num_cols, key="nb_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="nb_indep")
        if st.button(t("Run Negative Binomial", "Chạy Nhị thức Âm"), key="run_nb") and indep:
            render_result(run_negative_binomial(df, dep, indep))

    with tabs[6]:
        st.subheader(t("Tobit — censored outcome", "Tobit — biến kết quả bị cắt xén"))
        st.caption(t("Custom implementation (maximum-likelihood censored-normal regression).", "Cài đặt tự xây dựng (hồi quy chuẩn cắt xén bằng hợp lý cực đại)."))
        dep = st.selectbox(t("Dependent variable (censored)", "Biến phụ thuộc (bị cắt xén)"), num_cols, key="tobit_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="tobit_indep")
        c1, c2 = st.columns(2)
        has_lower = c1.checkbox(t("Left-censored (lower bound)", "Cắt xén trái (giới hạn dưới)"), value=True, key="tobit_has_lower")
        lower = c1.number_input(t("Lower bound", "Giới hạn dưới"), value=0.0, key="tobit_lower") if has_lower else None
        has_upper = c2.checkbox(t("Right-censored (upper bound)", "Cắt xén phải (giới hạn trên)"), value=False, key="tobit_has_upper")
        upper = c2.number_input(t("Upper bound", "Giới hạn trên"), value=100.0, key="tobit_upper") if has_upper else None
        if st.button(t("Run Tobit", "Chạy Tobit"), key="run_tobit") and indep:
            render_result(run_tobit(df, dep, indep, lower=lower, upper=upper))

    with tabs[7]:
        st.subheader(t("Heckman Two-Step Selection Model", "Mô hình Chọn mẫu Hai bước Heckman"))
        st.caption(
            t(
                "Custom implementation (Probit selection step + OLS outcome step with inverse Mills ratio).",
                "Cài đặt tự xây dựng (bước chọn mẫu Probit + bước kết quả OLS có tỷ số nghịch đảo Mills).",
            )
        )
        selection_var = st.selectbox(t("Selection indicator (0/1: observed outcome?)", "Chỉ báo chọn mẫu (0/1: có quan sát được kết quả?)"), num_cols, key="heck_sel_var")
        selection_vars = st.multiselect(t("Selection equation regressors", "Biến giải thích của phương trình chọn mẫu"), [c for c in num_cols if c != selection_var], key="heck_sel_vars")
        outcome_var = st.selectbox(t("Outcome variable (observed only when selected)", "Biến kết quả (chỉ quan sát khi được chọn)"), [c for c in num_cols if c != selection_var], key="heck_out_var")
        outcome_vars = st.multiselect(t("Outcome equation regressors", "Biến giải thích của phương trình kết quả"), [c for c in num_cols if c not in (selection_var, outcome_var)], key="heck_out_vars")
        if st.button(t("Run Heckman", "Chạy Heckman"), key="run_heckman") and selection_vars and outcome_vars:
            render_result(run_heckman(df, outcome_var, outcome_vars, selection_var, selection_vars))

render_footer()
