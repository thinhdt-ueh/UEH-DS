from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import numeric_columns, require_dataset
from models.ml_supervised import CLASSIFIERS, run_classification, run_ensemble_classification

page_header("🌳 ML Classification", "🌳 Phân loại Học máy")
st.caption(
    t(
        "Train/test split, standardized features, and standard classification metrics (accuracy, precision, recall, F1, ROC-AUC) plus feature importance.",
        "Chia tập huấn luyện/kiểm tra, chuẩn hóa biến, và các chỉ số phân loại chuẩn (accuracy, precision, recall, F1, ROC-AUC) cùng mức độ quan trọng của biến.",
    )
)

df = require_dataset()
if df is not None:
    num_cols = numeric_columns(df)
    tab_single, tab_ensemble = st.tabs([t("Single Model", "Mô hình Đơn"), t("Ensemble", "Kết hợp Mô hình (Ensemble)")])

    with tab_single:
        dep = st.selectbox(t("Dependent variable (class label)", "Biến phụ thuộc (nhãn lớp)"), num_cols, key="mlcls_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="mlcls_indep")
        method = st.selectbox(t("Algorithm", "Thuật toán"), list(CLASSIFIERS.keys()), key="mlcls_method")
        test_size = st.slider(t("Test set size", "Tỷ lệ tập kiểm tra"), 0.1, 0.5, 0.2, key="mlcls_test")

        hyperparams = {}
        if method in ("Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost", "LightGBM", "CatBoost"):
            c1, c2 = st.columns(2)
            boosted = method in ("Gradient Boosting", "XGBoost", "LightGBM", "CatBoost")
            default_depth = 6 if method in ("XGBoost", "LightGBM", "CatBoost") else (3 if method == "Gradient Boosting" else None)
            limit_depth = c1.checkbox(t("Limit tree depth", "Giới hạn độ sâu cây"), value=boosted, key="mlcls_limit_depth")
            if limit_depth:
                hyperparams["max_depth"] = c2.slider(t("Max depth", "Độ sâu tối đa"), 1, 20, default_depth or 5, key="mlcls_max_depth")
            if method in ("Random Forest", "Gradient Boosting", "XGBoost", "LightGBM", "CatBoost"):
                hyperparams["n_estimators"] = st.slider(t("Number of trees", "Số cây"), 50, 500, 200, step=50, key="mlcls_n_estimators")
            if boosted:
                hyperparams["learning_rate"] = st.slider(t("Learning rate", "Tốc độ học"), 0.01, 0.5, 0.1, key="mlcls_learning_rate")
        elif method == "SVM":
            hyperparams["kernel"] = st.selectbox("Kernel", ["rbf", "linear", "poly"], key="mlcls_kernel")
        elif method == "KNN":
            hyperparams["n_neighbors"] = st.slider("K", 1, 30, 5, key="mlcls_k")
        elif method == "Neural Network (MLP)":
            c1, c2 = st.columns(2)
            hidden_str = c1.text_input(t("Hidden layer sizes (comma-separated)", "Kích thước các lớp ẩn (cách nhau bởi dấu phẩy)"), value="64,32", key="mlcls_mlp_hidden")
            hyperparams["max_iter"] = c2.slider(t("Max iterations", "Số vòng lặp tối đa"), 100, 2000, 500, step=100, key="mlcls_mlp_iter")
            hyperparams["hidden_layer_sizes"] = tuple(int(x) for x in hidden_str.split(",") if x.strip()) or (64, 32)

        if st.button(t("Run classifier", "Chạy mô hình phân loại"), key="run_mlcls") and indep:
            render_result(run_classification(df, dep, indep, method=method, test_size=test_size, **hyperparams))

    with tab_ensemble:
        st.caption(
            t(
                "Combine 2 or more of the algorithms above into a single ensemble prediction.",
                "Kết hợp 2 thuật toán trở lên ở trên thành một dự đoán tổng hợp duy nhất.",
            )
        )
        dep = st.selectbox(t("Dependent variable (class label)", "Biến phụ thuộc (nhãn lớp)"), num_cols, key="mlcls_ens_dep")
        indep = st.multiselect(t("Independent variables", "Biến độc lập"), [c for c in num_cols if c != dep], key="mlcls_ens_indep")
        base_methods = st.multiselect(
            t("Base algorithms to combine", "Các thuật toán cơ sở cần kết hợp"),
            list(CLASSIFIERS.keys()),
            default=["Logistic Regression", "Random Forest"],
            key="mlcls_ens_base",
        )
        c1, c2 = st.columns(2)
        ensemble_type = c1.selectbox(t("Ensemble type", "Kiểu kết hợp"), ["Voting", "Stacking"], key="mlcls_ens_type")
        voting = c2.selectbox(t("Voting rule", "Quy tắc bỏ phiếu"), ["soft", "hard"], key="mlcls_ens_voting", disabled=(ensemble_type != "Voting"))
        test_size = st.slider(t("Test set size", "Tỷ lệ tập kiểm tra"), 0.1, 0.5, 0.2, key="mlcls_ens_test")
        if st.button(t("Run Ensemble", "Chạy Kết hợp Mô hình"), key="run_mlcls_ens") and indep and len(base_methods) >= 2:
            render_result(run_ensemble_classification(df, dep, indep, base_methods=base_methods, ensemble_type=ensemble_type, voting=voting, test_size=test_size))

render_footer()
