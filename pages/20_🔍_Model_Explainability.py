from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import numeric_columns, require_dataset
from models.explainability import TREE_METHODS_CLASSIFICATION, TREE_METHODS_REGRESSION, run_shap_explanation

page_header("🔍 Model Explainability (SHAP)", "🔍 Giải thích Mô hình (SHAP)")
st.caption(
    t(
        "SHAP values explain individual predictions and global feature importance for tree-based models (fast, exact via TreeExplainer). Binary classification or regression only.",
        "Giá trị SHAP giải thích từng dự đoán riêng lẻ và mức độ quan trọng biến toàn cục cho các mô hình dựa trên cây (nhanh, chính xác qua TreeExplainer). Chỉ hỗ trợ phân loại nhị phân hoặc hồi quy.",
    )
)

df = require_dataset()
if df is not None:
    num_cols = numeric_columns(df)
    task_type = st.selectbox(t("Task type", "Loại bài toán"), ["Classification", "Regression"], key="shap_task")
    dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="shap_dep")
    indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="shap_indep")
    methods = TREE_METHODS_CLASSIFICATION if task_type == "Classification" else TREE_METHODS_REGRESSION
    method = st.selectbox(t("Model (tree-based only)", "Mô hình (chỉ dựa trên cây)"), methods, key="shap_method")
    c1, c2 = st.columns(2)
    test_size = c1.slider(t("Test set size", "Tỷ lệ tập kiểm tra"), 0.1, 0.5, 0.2, key="shap_test")
    sample_size = c2.slider(t("Max observations to explain", "Số quan sát tối đa cần giải thích"), 20, 500, 200, step=20, key="shap_sample")
    if st.button(t("Run SHAP Explanation", "Chạy Giải thích SHAP"), key="run_shap") and indep:
        render_result(run_shap_explanation(df, dep, indep, task_type=task_type, method=method, test_size=test_size, sample_size=sample_size))

render_footer()
