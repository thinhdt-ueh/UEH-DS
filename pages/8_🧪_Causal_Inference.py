from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import all_columns, numeric_columns, require_dataset
from models.causal import run_did, run_iv_2sls, run_psm, run_rdd, run_synthetic_control

page_header("🧪 Causal Inference", "🧪 Suy luận Nhân quả")

df = require_dataset()
if df is not None:
    num_cols = numeric_columns(df)
    cols = all_columns(df)
    tabs = st.tabs(
        [
            "IV / 2SLS",
            t("Difference-in-Differences", "Khác biệt trong Khác biệt"),
            t("Propensity Score Matching", "Ghép cặp Điểm xu hướng"),
            t("Regression Discontinuity", "Hồi quy Gián đoạn"),
            t("Synthetic Control", "Kiểm soát Tổng hợp"),
        ]
    )

    with tabs[0]:
        st.subheader(t("IV / 2SLS — Instrumental Variables", "IV / 2SLS — Biến Công cụ"))
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="iv_dep")
        endog = st.multiselect(t("Endogenous regressor(s)", "Biến giải thích nội sinh"), [c for c in num_cols if c != dep], key="iv_endog")
        exog = st.multiselect(t("Exogenous control variable(s)", "Biến kiểm soát ngoại sinh"), [c for c in num_cols if c not in (dep, *endog)], key="iv_exog")
        instruments = st.multiselect(t("Instrument(s)", "Biến công cụ"), [c for c in num_cols if c not in (dep, *endog, *exog)], key="iv_instruments")
        if st.button(t("Run IV / 2SLS", "Chạy IV / 2SLS"), key="run_iv") and endog and instruments:
            render_result(run_iv_2sls(df, dep, exog, endog, instruments))

    with tabs[1]:
        st.subheader(t("Difference-in-Differences (DiD)", "Khác biệt trong Khác biệt (DiD)"))
        dep = st.selectbox(t("Outcome variable", "Biến kết quả"), num_cols, key="did_dep")
        treat = st.selectbox(t("Treatment group indicator (0/1)", "Chỉ báo nhóm xử lý (0/1)"), [c for c in num_cols if c != dep], key="did_treat")
        post = st.selectbox(t("Post-period indicator (0/1)", "Chỉ báo giai đoạn sau (0/1)"), [c for c in num_cols if c not in (dep, treat)], key="did_post")
        controls = st.multiselect(t("Control variables (optional)", "Biến kiểm soát (tùy chọn)"), [c for c in num_cols if c not in (dep, treat, post)], key="did_controls")
        if st.button(t("Run DiD", "Chạy DiD"), key="run_did"):
            render_result(run_did(df, dep, treat, post, controls=controls))

    with tabs[2]:
        st.subheader(t("Propensity Score Matching (PSM)", "Ghép cặp Điểm xu hướng (PSM)"))
        st.caption(t("Custom implementation — nearest-neighbor matching on estimated propensity scores.", "Cài đặt tự xây dựng — ghép cặp láng giềng gần nhất trên điểm xu hướng ước lượng được."))
        treat = st.selectbox(t("Treatment indicator (0/1)", "Chỉ báo xử lý (0/1)"), num_cols, key="psm_treat")
        outcome = st.selectbox(t("Outcome variable", "Biến kết quả"), [c for c in num_cols if c != treat], key="psm_outcome")
        covariates = st.multiselect(t("Covariates for propensity score", "Biến hiệp biến cho điểm xu hướng"), [c for c in num_cols if c not in (treat, outcome)], key="psm_covariates")
        c1, c2 = st.columns(2)
        n_neighbors = c1.slider(t("Neighbors per treated unit", "Số láng giềng mỗi đơn vị xử lý"), 1, 5, 1, key="psm_k")
        use_caliper = c2.checkbox(t("Use caliper", "Dùng ngưỡng caliper"), value=False, key="psm_use_caliper")
        caliper = c2.number_input(t("Caliper (max propensity-score distance)", "Caliper (khoảng cách điểm xu hướng tối đa)"), value=0.05, key="psm_caliper") if use_caliper else None
        if st.button(t("Run PSM", "Chạy PSM"), key="run_psm") and covariates:
            render_result(run_psm(df, treat, outcome, covariates, n_neighbors=n_neighbors, caliper=caliper))

    with tabs[3]:
        st.subheader(t("Regression Discontinuity Design (RDD)", "Thiết kế Hồi quy Gián đoạn (RDD)"))
        st.caption(t("Custom implementation — local polynomial regression around the cutoff.", "Cài đặt tự xây dựng — hồi quy đa thức cục bộ quanh ngưỡng cắt."))
        outcome = st.selectbox(t("Outcome variable", "Biến kết quả"), num_cols, key="rdd_outcome")
        running = st.selectbox(t("Running variable", "Biến chạy (running variable)"), [c for c in num_cols if c != outcome], key="rdd_running")
        cutoff = st.number_input(t("Cutoff value", "Giá trị ngưỡng cắt"), value=float(df[running].median()) if running else 0.0, key="rdd_cutoff")
        order = st.slider(t("Polynomial order", "Bậc đa thức"), 1, 3, 1, key="rdd_order")
        auto_bw = st.checkbox(t("Auto bandwidth (1.5 x std of centered running variable)", "Băng thông tự động (1.5 x độ lệch chuẩn biến chạy đã căn giữa)"), value=True, key="rdd_auto_bw")
        bandwidth = None if auto_bw else st.number_input(t("Bandwidth", "Băng thông"), value=1.0, key="rdd_bw")
        if st.button(t("Run RDD", "Chạy RDD"), key="run_rdd"):
            render_result(run_rdd(df, outcome, running, cutoff, bandwidth=bandwidth, polynomial_order=order))

    with tabs[4]:
        st.subheader(t("Synthetic Control Method", "Phương pháp Kiểm soát Tổng hợp"))
        st.caption(
            t(
                "Custom implementation — builds a weighted combination of untreated donor units that best matches the treated unit's pre-treatment path, for single-treated-unit panel data (e.g. one firm/region/country vs many controls).",
                "Cài đặt tự xây dựng — xây dựng một tổ hợp có trọng số từ các đơn vị đối chứng chưa xử lý sao cho khớp nhất với đường đi trước xử lý của đơn vị được xử lý, dùng cho dữ liệu bảng có một đơn vị xử lý duy nhất (vd: một công ty/vùng/quốc gia so với nhiều đối chứng).",
            )
        )
        c1, c2 = st.columns(2)
        sc_entity = c1.selectbox(t("Entity column", "Cột thực thể"), cols, key="sc_entity")
        sc_time = c2.selectbox(t("Time column", "Cột thời gian"), [c for c in cols if c != sc_entity], key="sc_time")
        sc_outcome = st.selectbox(t("Outcome variable", "Biến kết quả"), [c for c in num_cols if c not in (sc_entity, sc_time)], key="sc_outcome")
        entity_values = sorted(df[sc_entity].dropna().unique().tolist(), key=str) if sc_entity else []
        time_values = sorted(df[sc_time].dropna().unique().tolist()) if sc_time else []
        c3, c4 = st.columns(2)
        treated_unit = c3.selectbox(t("Treated unit", "Đơn vị được xử lý"), entity_values, key="sc_treated_unit")
        treatment_time = c4.selectbox(t("Treatment starts at", "Xử lý bắt đầu từ"), time_values, key="sc_treatment_time")
        if st.button(t("Run Synthetic Control", "Chạy Kiểm soát Tổng hợp"), key="run_sc"):
            render_result(run_synthetic_control(df, sc_entity, sc_time, sc_outcome, treated_unit=treated_unit, treatment_time=treatment_time))

render_footer()
