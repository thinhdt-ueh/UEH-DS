from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import numeric_columns, require_dataset
from models.shrinkage import run_shrinkage

page_header("🧵 Shrinkage / Machine Learning Regression", "🧵 Hồi quy Co rút / Học máy")

df = require_dataset()
if df is not None:
    num_cols = numeric_columns(df)
    dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols)
    indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep])
    method = st.selectbox(t("Method", "Phương pháp"), ["Lasso", "Ridge", "Elastic Net"])
    c1, c2, c3 = st.columns(3)
    cv_folds = c1.slider(t("CV folds", "Số fold CV"), 3, 10, 5)
    test_size = c2.slider(t("Test set size", "Tỷ lệ tập kiểm tra"), 0.1, 0.5, 0.2)
    l1_ratio = c3.slider(t("L1 ratio (Elastic Net only)", "Tỷ lệ L1 (chỉ Elastic Net)"), 0.0, 1.0, 0.5) if method == "Elastic Net" else 0.5
    if st.button(t("Run model", "Chạy mô hình")) and indep:
        render_result(run_shrinkage(df, dep, indep, method=method, cv_folds=cv_folds, test_size=test_size, l1_ratio=l1_ratio))

render_footer()
