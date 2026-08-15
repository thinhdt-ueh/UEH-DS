from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import all_columns, numeric_columns, require_dataset
from models.panel import (
    run_dynamic_panel_gmm,
    run_hausman_test,
    run_mixed_effects,
    run_panel_cointegration,
    run_panel_fe,
    run_panel_first_difference,
    run_panel_pooled,
    run_panel_re,
    run_panel_var,
)

page_header("🧮 Panel Data", "🧮 Dữ liệu Bảng")

df = require_dataset()
if df is not None:
    cols = all_columns(df)
    num_cols = numeric_columns(df)

    with st.expander(t("Panel identifiers (entity & time columns)", "Định danh dữ liệu bảng (cột thực thể & thời gian)"), expanded=True):
        c1, c2 = st.columns(2)
        entity_col = c1.selectbox(t("Entity (id) column", "Cột thực thể (id)"), cols, key="panel_entity")
        time_col = c2.selectbox(t("Time column", "Cột thời gian"), [c for c in cols if c != entity_col], key="panel_time")

    tabs = st.tabs(
        [
            "FE / RE / Hausman",
            t("Pooled OLS", "Pooled OLS"),
            t("First-Difference", "Sai phân bậc nhất"),
            t("Dynamic Panel GMM", "GMM Động cho Dữ liệu Bảng"),
            "Panel VAR",
            t("Panel Cointegration", "Đồng liên kết Dữ liệu Bảng"),
            t("Mixed Effects", "Mô hình Đa cấp (Mixed Effects)"),
        ]
    )

    with tabs[0]:
        st.subheader(t("Fixed Effects / Random Effects", "Tác động Cố định / Tác động Ngẫu nhiên"))
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="fe_dep")
        indep = st.multiselect(
            t("Independent variables", "Biến độc lập"),
            [c for c in num_cols if c not in (dep, entity_col, time_col)],
            key="fe_indep",
        )
        time_fx = st.checkbox(t("Include time effects (FE only)", "Bao gồm tác động thời gian (chỉ FE)"), value=False, key="fe_time_effects")
        c1, c2, c3 = st.columns(3)
        if c1.button(t("Run FE", "Chạy FE"), key="run_fe") and indep:
            render_result(run_panel_fe(df, entity_col, time_col, dep, indep, entity_effects=True, time_effects=time_fx))
        if c2.button(t("Run RE", "Chạy RE"), key="run_re") and indep:
            render_result(run_panel_re(df, entity_col, time_col, dep, indep))
        if c3.button(t("Run Hausman test", "Chạy kiểm định Hausman"), key="run_hausman") and indep:
            render_result(run_hausman_test(df, entity_col, time_col, dep, indep))

    with tabs[1]:
        st.subheader(t("Pooled OLS", "Pooled OLS"))
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="pooled_dep")
        indep = st.multiselect(
            t("Independent variables", "Biến độc lập"),
            [c for c in num_cols if c not in (dep, entity_col, time_col)],
            key="pooled_indep",
        )
        if st.button(t("Run Pooled OLS", "Chạy Pooled OLS"), key="run_pooled") and indep:
            render_result(run_panel_pooled(df, entity_col, time_col, dep, indep))

    with tabs[2]:
        st.subheader(t("First-Difference", "Sai phân Bậc nhất"))
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="fd_dep")
        indep = st.multiselect(
            t("Independent variables", "Biến độc lập"),
            [c for c in num_cols if c not in (dep, entity_col, time_col)],
            key="fd_indep",
        )
        if st.button(t("Run First-Difference", "Chạy Sai phân Bậc nhất"), key="run_fd") and indep:
            render_result(run_panel_first_difference(df, entity_col, time_col, dep, indep))

    with tabs[3]:
        st.subheader(t("Dynamic Panel GMM (Arellano-Bond / Blundell-Bond)", "GMM Động cho Dữ liệu Bảng (Arellano-Bond / Blundell-Bond)"))
        st.caption(
            t(
                "Custom implementation — one-step GMM with collapsed instruments. Validate against Stata's xtabond2 for publication use.",
                "Cài đặt tự xây dựng — GMM một bước với biến công cụ rút gọn (collapsed). Cần đối chiếu với xtabond2 của Stata trước khi dùng cho công bố khoa học.",
            )
        )
        dep = st.selectbox(t("Dependent variable (also used as the lagged regressor)", "Biến phụ thuộc (cũng dùng làm biến trễ)"), num_cols, key="gmm_dep")
        indep = st.multiselect(
            t("Additional exogenous regressors", "Các biến ngoại sinh bổ sung"),
            [c for c in num_cols if c not in (dep, entity_col, time_col)],
            key="gmm_indep",
        )
        gmm_type = st.selectbox(
            t("GMM type", "Loại GMM"),
            ["Difference GMM (Arellano-Bond)", "System GMM (Blundell-Bond)"],
            key="gmm_type",
        )
        if st.button(t("Run Dynamic Panel GMM", "Chạy GMM Động"), key="run_gmm"):
            render_result(run_dynamic_panel_gmm(df, entity_col, time_col, dep, indep, gmm_type=gmm_type))

    with tabs[4]:
        st.subheader("Panel VAR")
        st.caption(
            t(
                "Custom implementation — within-transformation (LSDV) panel VAR. Subject to Nickell bias for small T.",
                "Cài đặt tự xây dựng — Panel VAR theo phép biến đổi within (LSDV). Có thể chịu độ chệch Nickell khi T nhỏ.",
            )
        )
        endog = st.multiselect(t("Endogenous variables (VAR system)", "Các biến nội sinh (hệ VAR)"), num_cols, key="pvar_endog")
        lags = st.slider(t("Lags", "Số độ trễ"), 1, 4, 1, key="pvar_lags")
        if st.button(t("Run Panel VAR", "Chạy Panel VAR"), key="run_pvar") and len(endog) >= 2:
            render_result(run_panel_var(df, entity_col, time_col, endog, lags=lags))

    with tabs[5]:
        st.subheader(t("Panel Cointegration (Pedroni / Kao style)", "Đồng liên kết Dữ liệu Bảng (kiểu Pedroni / Kao)"))
        st.caption(
            t(
                "Custom, approximate implementation — residual-based ADF tests standardized to a normal approximation, not exact tabulated critical values.",
                "Cài đặt tự xây dựng, mang tính xấp xỉ — kiểm định ADF trên phần dư, chuẩn hóa theo xấp xỉ phân phối chuẩn, không dùng giá trị tới hạn tra bảng chính xác.",
            )
        )
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="pcoint_dep")
        indep = st.multiselect(
            t("Independent variables", "Biến độc lập"),
            [c for c in num_cols if c not in (dep, entity_col, time_col)],
            key="pcoint_indep",
        )
        test = st.selectbox(t("Test style", "Kiểu kiểm định"), ["Pedroni", "Kao"], key="pcoint_test")
        if st.button(t("Run Panel Cointegration Test", "Chạy kiểm định Đồng liên kết"), key="run_pcoint") and indep:
            render_result(run_panel_cointegration(df, entity_col, time_col, dep, indep, test=test))

    with tabs[6]:
        st.subheader(t("Mixed Effects (Multilevel) Model", "Mô hình Đa cấp (Mixed Effects)"))
        st.caption(
            t(
                "For grouped/hierarchical data — adds a random intercept (and optional random slope) per group, rather than assuming one fixed effect per entity like FE/RE.",
                "Dành cho dữ liệu phân nhóm/phân cấp — thêm một hệ số chặn ngẫu nhiên (và tùy chọn hệ số góc ngẫu nhiên) theo từng nhóm, thay vì giả định một tác động cố định cho mỗi thực thể như FE/RE.",
            )
        )
        group_col = st.selectbox(t("Group column", "Cột nhóm"), cols, index=cols.index(entity_col), key="me_group")
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="me_dep")
        indep = st.multiselect(t("Independent variables (fixed effects)", "Biến độc lập (tác động cố định)"), [c for c in num_cols if c not in (dep, group_col)], key="me_indep")
        use_random_slope = st.checkbox(t("Add a random slope", "Thêm hệ số góc ngẫu nhiên"), value=False, key="me_use_slope")
        random_slope = st.selectbox(t("Random slope variable", "Biến có hệ số góc ngẫu nhiên"), [c for c in indep], key="me_slope_var") if use_random_slope and indep else None
        if st.button(t("Run Mixed Effects", "Chạy Mô hình Đa cấp"), key="run_me") and indep:
            render_result(run_mixed_effects(df, group_col, dep, indep, random_slope_var=random_slope))

render_footer()
