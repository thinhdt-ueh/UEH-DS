from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import numeric_columns, require_dataset
from models.ml_supervised import (
    REGRESSORS,
    run_catboost_regression,
    run_ensemble_regression,
    run_gradient_boosting_regression,
    run_lightgbm_regression,
    run_linear_regression,
    run_mlp_regression,
    run_polynomial_regression,
    run_xgboost_regression,
)
from models.shrinkage import run_shrinkage

page_header("🤖 ML Regression", "🤖 Hồi quy Học máy")
st.caption(
    t(
        "Machine-learning-style regression workflow: train/test split, evaluation metrics (R2, MAE, RMSE) and feature importance.",
        "Quy trình hồi quy theo phong cách học máy: chia tập huấn luyện/kiểm tra, các chỉ số đánh giá (R2, MAE, RMSE) và mức độ quan trọng của biến.",
    )
)

df = require_dataset()
if df is not None:
    num_cols = numeric_columns(df)
    tabs = st.tabs(
        [
            "Linear Regression",
            "Ridge",
            "Lasso",
            t("Polynomial Regression", "Hồi quy Đa thức"),
            "Gradient Boosting",
            "XGBoost",
            "LightGBM",
            "CatBoost",
            "Neural Network (MLP)",
            t("Ensemble", "Kết hợp Mô hình (Ensemble)"),
        ]
    )

    with tabs[0]:
        st.subheader(t("Linear Regression", "Hồi quy Tuyến tính"))
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="mlreg_lin_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="mlreg_lin_indep")
        test_size = st.slider(t("Test set size", "Tỷ lệ tập kiểm tra"), 0.1, 0.5, 0.2, key="mlreg_lin_test")
        if st.button(t("Run Linear Regression", "Chạy Hồi quy Tuyến tính"), key="run_mlreg_lin") and indep:
            render_result(run_linear_regression(df, dep, indep, test_size=test_size))

    with tabs[1]:
        st.subheader("Ridge Regression")
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="mlreg_ridge_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="mlreg_ridge_indep")
        cv_folds = st.slider(t("CV folds", "Số fold CV"), 3, 10, 5, key="mlreg_ridge_cv")
        if st.button(t("Run Ridge", "Chạy Ridge"), key="run_mlreg_ridge") and indep:
            render_result(run_shrinkage(df, dep, indep, method="Ridge", cv_folds=cv_folds))

    with tabs[2]:
        st.subheader("Lasso Regression")
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="mlreg_lasso_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="mlreg_lasso_indep")
        cv_folds = st.slider(t("CV folds", "Số fold CV"), 3, 10, 5, key="mlreg_lasso_cv")
        if st.button(t("Run Lasso", "Chạy Lasso"), key="run_mlreg_lasso") and indep:
            render_result(run_shrinkage(df, dep, indep, method="Lasso", cv_folds=cv_folds))

    with tabs[3]:
        st.subheader(t("Polynomial Regression", "Hồi quy Đa thức"))
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="mlreg_poly_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="mlreg_poly_indep")
        c1, c2 = st.columns(2)
        degree = c1.slider(t("Polynomial degree", "Bậc đa thức"), 2, 5, 2, key="mlreg_poly_degree")
        test_size = c2.slider(t("Test set size", "Tỷ lệ tập kiểm tra"), 0.1, 0.5, 0.2, key="mlreg_poly_test")
        if st.button(t("Run Polynomial Regression", "Chạy Hồi quy Đa thức"), key="run_mlreg_poly") and indep:
            render_result(run_polynomial_regression(df, dep, indep, degree=degree, test_size=test_size))

    with tabs[4]:
        st.subheader("Gradient Boosting")
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="mlreg_gb_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="mlreg_gb_indep")
        c1, c2, c3 = st.columns(3)
        n_estimators = c1.slider(t("Number of trees", "Số cây"), 50, 500, 200, step=50, key="mlreg_gb_n_estimators")
        max_depth = c2.slider(t("Max depth", "Độ sâu tối đa"), 1, 10, 3, key="mlreg_gb_max_depth")
        learning_rate = c3.slider(t("Learning rate", "Tốc độ học"), 0.01, 0.5, 0.1, key="mlreg_gb_lr")
        test_size = st.slider(t("Test set size", "Tỷ lệ tập kiểm tra"), 0.1, 0.5, 0.2, key="mlreg_gb_test")
        if st.button(t("Run Gradient Boosting", "Chạy Gradient Boosting"), key="run_mlreg_gb") and indep:
            render_result(run_gradient_boosting_regression(df, dep, indep, n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, test_size=test_size))

    with tabs[5]:
        st.subheader("XGBoost")
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="mlreg_xgb_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="mlreg_xgb_indep")
        c1, c2, c3 = st.columns(3)
        n_estimators = c1.slider(t("Number of trees", "Số cây"), 50, 500, 200, step=50, key="mlreg_xgb_n_estimators")
        max_depth = c2.slider(t("Max depth", "Độ sâu tối đa"), 1, 15, 6, key="mlreg_xgb_max_depth")
        learning_rate = c3.slider(t("Learning rate", "Tốc độ học"), 0.01, 0.5, 0.1, key="mlreg_xgb_lr")
        test_size = st.slider(t("Test set size", "Tỷ lệ tập kiểm tra"), 0.1, 0.5, 0.2, key="mlreg_xgb_test")
        if st.button(t("Run XGBoost", "Chạy XGBoost"), key="run_mlreg_xgb") and indep:
            render_result(run_xgboost_regression(df, dep, indep, n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, test_size=test_size))

    with tabs[6]:
        st.subheader("LightGBM")
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="mlreg_lgbm_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="mlreg_lgbm_indep")
        c1, c2, c3 = st.columns(3)
        n_estimators = c1.slider(t("Number of trees", "Số cây"), 50, 500, 200, step=50, key="mlreg_lgbm_n_estimators")
        limit_depth = c2.checkbox(t("Limit max depth", "Giới hạn độ sâu tối đa"), value=False, key="mlreg_lgbm_limit_depth")
        max_depth = c2.slider(t("Max depth", "Độ sâu tối đa"), 1, 15, 6, key="mlreg_lgbm_max_depth") if limit_depth else -1
        learning_rate = c3.slider(t("Learning rate", "Tốc độ học"), 0.01, 0.5, 0.1, key="mlreg_lgbm_lr")
        test_size = st.slider(t("Test set size", "Tỷ lệ tập kiểm tra"), 0.1, 0.5, 0.2, key="mlreg_lgbm_test")
        if st.button(t("Run LightGBM", "Chạy LightGBM"), key="run_mlreg_lgbm") and indep:
            render_result(run_lightgbm_regression(df, dep, indep, n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, test_size=test_size))

    with tabs[7]:
        st.subheader("CatBoost")
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="mlreg_cb_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="mlreg_cb_indep")
        c1, c2, c3 = st.columns(3)
        iterations = c1.slider(t("Iterations", "Số vòng lặp"), 50, 500, 200, step=50, key="mlreg_cb_iterations")
        depth = c2.slider(t("Depth", "Độ sâu"), 1, 12, 6, key="mlreg_cb_depth")
        learning_rate = c3.slider(t("Learning rate", "Tốc độ học"), 0.01, 0.5, 0.1, key="mlreg_cb_lr")
        test_size = st.slider(t("Test set size", "Tỷ lệ tập kiểm tra"), 0.1, 0.5, 0.2, key="mlreg_cb_test")
        if st.button(t("Run CatBoost", "Chạy CatBoost"), key="run_mlreg_cb") and indep:
            render_result(run_catboost_regression(df, dep, indep, iterations=iterations, depth=depth, learning_rate=learning_rate, test_size=test_size))

    with tabs[8]:
        st.subheader("Neural Network (MLP)")
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="mlreg_mlp_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="mlreg_mlp_indep")
        c1, c2 = st.columns(2)
        hidden_str = c1.text_input(t("Hidden layer sizes (comma-separated)", "Kích thước các lớp ẩn (cách nhau bởi dấu phẩy)"), value="64,32", key="mlreg_mlp_hidden")
        max_iter = c2.slider(t("Max iterations", "Số vòng lặp tối đa"), 100, 2000, 500, step=100, key="mlreg_mlp_iter")
        test_size = st.slider(t("Test set size", "Tỷ lệ tập kiểm tra"), 0.1, 0.5, 0.2, key="mlreg_mlp_test")
        if st.button(t("Run Neural Network", "Chạy Mạng nơ-ron"), key="run_mlreg_mlp") and indep:
            hidden_layer_sizes = tuple(int(x) for x in hidden_str.split(",") if x.strip()) or (64, 32)
            render_result(run_mlp_regression(df, dep, indep, hidden_layer_sizes=hidden_layer_sizes, max_iter=max_iter, test_size=test_size))

    with tabs[9]:
        st.subheader(t("Ensemble (Voting / Stacking)", "Kết hợp Mô hình (Voting / Stacking)"))
        st.caption(
            t(
                "Combine 2 or more of the base models above into a single ensemble prediction.",
                "Kết hợp 2 mô hình cơ sở trở lên ở trên thành một dự đoán tổng hợp duy nhất.",
            )
        )
        dep = st.selectbox(t("Dependent variable", "Biến phụ thuộc"), num_cols, key="mlreg_ens_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="mlreg_ens_indep")
        base_methods = st.multiselect(t("Base models to combine", "Các mô hình cơ sở cần kết hợp"), list(REGRESSORS.keys()), default=["Linear Regression", "Gradient Boosting"], key="mlreg_ens_base")
        ensemble_type = st.selectbox(t("Ensemble type", "Kiểu kết hợp"), ["Voting", "Stacking"], key="mlreg_ens_type")
        test_size = st.slider(t("Test set size", "Tỷ lệ tập kiểm tra"), 0.1, 0.5, 0.2, key="mlreg_ens_test")
        if st.button(t("Run Ensemble", "Chạy Kết hợp Mô hình"), key="run_mlreg_ens") and indep and len(base_methods) >= 2:
            render_result(run_ensemble_regression(df, dep, indep, base_methods=base_methods, ensemble_type=ensemble_type, test_size=test_size))

render_footer()
