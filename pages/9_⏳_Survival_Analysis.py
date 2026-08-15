from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import all_columns, numeric_columns, require_dataset
from models.survival import AFT_MODELS, run_cox_ph, run_kaplan_meier, run_parametric_survival

page_header("⏳ Survival Analysis", "⏳ Phân tích Sống sót")

df = require_dataset()
if df is not None:
    num_cols = numeric_columns(df)
    cols = all_columns(df)
    tabs = st.tabs(["Kaplan-Meier", t("Cox Proportional Hazards", "Cox — Rủi ro Tỷ lệ"), t("Parametric Survival (AFT)", "Mô hình Sống sót Tham số (AFT)")])

    with tabs[0]:
        st.subheader(t("Kaplan-Meier Survival Curve", "Đường cong Sống sót Kaplan-Meier"))
        duration = st.selectbox(t("Duration / time-to-event variable", "Biến thời lượng / thời gian đến sự kiện"), num_cols, key="km_duration")
        event = st.selectbox(t("Event indicator (1=event occurred, 0=censored)", "Chỉ báo sự kiện (1=xảy ra, 0=bị kiểm duyệt)"), [c for c in num_cols if c != duration], key="km_event")
        use_group = st.checkbox(t("Compare across a group variable", "So sánh theo một biến nhóm"), key="km_use_group")
        group = st.selectbox(t("Group variable", "Biến nhóm"), [c for c in cols if c not in (duration, event)], key="km_group") if use_group else None
        if st.button(t("Run Kaplan-Meier", "Chạy Kaplan-Meier"), key="run_km"):
            render_result(run_kaplan_meier(df, duration, event, group_var=group))

    with tabs[1]:
        st.subheader(t("Cox Proportional Hazards Model", "Mô hình Cox — Rủi ro Tỷ lệ"))
        duration = st.selectbox(t("Duration / time-to-event variable", "Biến thời lượng / thời gian đến sự kiện"), num_cols, key="cox_duration")
        event = st.selectbox(t("Event indicator (1=event occurred, 0=censored)", "Chỉ báo sự kiện (1=xảy ra, 0=bị kiểm duyệt)"), [c for c in num_cols if c != duration], key="cox_event")
        covariates = st.multiselect(t("Covariates", "Biến hiệp biến"), [c for c in num_cols if c not in (duration, event)], key="cox_covariates")
        if st.button(t("Run Cox PH", "Chạy Cox PH"), key="run_cox") and covariates:
            render_result(run_cox_ph(df, duration, event, covariates))

    with tabs[2]:
        st.subheader(t("Parametric Survival (AFT)", "Mô hình Sống sót Tham số (AFT)"))
        st.caption(
            t(
                "Accelerated Failure Time model — assumes a specific baseline distribution for survival time and reports time ratios (opposite direction from Cox's hazard ratios).",
                "Mô hình Thời gian Thất bại Gia tốc (AFT) — giả định một phân phối nền cụ thể cho thời gian sống sót và báo cáo tỷ số thời gian (ngược hướng với tỷ số rủi ro của Cox).",
            )
        )
        duration = st.selectbox(t("Duration / time-to-event variable", "Biến thời lượng / thời gian đến sự kiện"), num_cols, key="aft_duration")
        event = st.selectbox(t("Event indicator (1=event occurred, 0=censored)", "Chỉ báo sự kiện (1=xảy ra, 0=bị kiểm duyệt)"), [c for c in num_cols if c != duration], key="aft_event")
        covariates = st.multiselect(t("Covariates", "Biến hiệp biến"), [c for c in num_cols if c not in (duration, event)], key="aft_covariates")
        distribution = st.selectbox(t("Baseline distribution", "Phân phối nền"), list(AFT_MODELS.keys()), key="aft_distribution")
        if st.button(t("Run Parametric Survival", "Chạy Mô hình Sống sót Tham số"), key="run_aft") and covariates:
            render_result(run_parametric_survival(df, duration, event, covariates, distribution=distribution))

render_footer()
