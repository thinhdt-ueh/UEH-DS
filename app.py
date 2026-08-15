"""UEH-DS — entry point, top navigation, and landing page.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.state import get_active_dataset_name, has_active_dataset

st.set_page_config(page_title="UEH-DS", page_icon="📊", layout="wide", initial_sidebar_state="expanded")


def home_page() -> None:
    page_header("📊 UEH-DS", "📊 UEH-DS")

    st.markdown(
        t(
            "**Start on the Data page** to upload a CSV/Excel file or load a bundled "
            "sample dataset, then open any model category from the sidebar. New here? "
            "Check the **User Guide** in the sidebar for a full walkthrough and an "
            "explanation of every model.",
            "**Bắt đầu từ trang Dữ liệu** để tải lên file CSV/Excel hoặc chọn một bộ dữ liệu "
            "mẫu có sẵn, sau đó mở bất kỳ nhóm mô hình nào ở thanh bên trái. Lần đầu dùng? "
            "Xem **Hướng dẫn Sử dụng** ở thanh bên trái để có hướng dẫn đầy đủ và giải thích "
            "từng mô hình.",
        )
    )

    if has_active_dataset():
        st.success(
            t(
                f"Active dataset: **{get_active_dataset_name()}**. Pick a model category above.",
                f"Bộ dữ liệu đang dùng: **{get_active_dataset_name()}**. Chọn một nhóm mô hình ở trên.",
            )
        )
    else:
        st.info(
            t(
                "No dataset loaded yet — open **Data** above to get started.",
                "Chưa có dữ liệu nào được tải — mở **Dữ liệu** ở trên để bắt đầu.",
            )
        )

    st.markdown(t("### Model categories", "### Nhóm mô hình"))

    cols = st.columns(3)
    categories = [
        (t("Linear Models", "Mô hình Tuyến tính"), "OLS, GLS, WLS, GLM, Quantile Regression"),
        (
            t("Panel Data", "Dữ liệu Bảng"),
            "FE, RE, Pooled, First-Difference, Dynamic GMM, Panel VAR, Panel Cointegration, Mixed Effects",
        ),
        (t("Time Series", "Chuỗi Thời gian"), "ARIMA, SARIMA, ETS, ARFIMA, VAR, VECM, Granger Causality, Structural TS, Prophet, RNN/LSTM/CNN"),
        (t("Volatility / GARCH", "Biến động / GARCH"), "ARCH, GARCH, EGARCH, IGARCH"),
        (t("Regime Switching", "Chuyển đổi Trạng thái"), t("Markov-Switching regression & autoregression", "Hồi quy & tự hồi quy chuyển đổi Markov")),
        (
            t("Discrete Choice", "Lựa chọn Rời rạc"),
            "Logit, Probit, Multinomial/Ordered, Poisson, Neg. Binomial, Tobit, Heckman",
        ),
        (t("Causal Inference", "Suy luận Nhân quả"), "IV/2SLS, DiD, PSM, RDD, Synthetic Control"),
        (t("Survival Analysis", "Phân tích Sống sót"), "Kaplan-Meier, Cox PH, Parametric AFT (Weibull/Log-Normal/Log-Logistic)"),
        (t("Shrinkage / ML", "Co rút / Học máy"), "Lasso, Ridge, Elastic Net"),
        (t("Simulation / Bootstrap", "Mô phỏng / Bootstrap"), t("Monte Carlo simulation, Bootstrap resampling", "Mô phỏng Monte Carlo, lấy mẫu lại Bootstrap")),
        (t("ML Regression", "Hồi quy Học máy"), "Linear, Ridge, Lasso, Polynomial, Gradient Boosting, XGBoost, LightGBM, CatBoost, Neural Network (MLP), Ensemble"),
        (t("ML Classification", "Phân loại Học máy"), "Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM, CatBoost, SVM, KNN, Naive Bayes, Neural Network (MLP), Ensemble"),
        (t("Clustering", "Phân cụm"), "K-Means, Hierarchical, DBSCAN, Gaussian Mixture Model"),
        (t("Dimensionality Reduction", "Giảm chiều Dữ liệu"), "PCA, t-SNE, UMAP"),
        (t("Topic Modeling", "Mô hình hóa Chủ đề"), "LDA"),
        (t("Association Rules", "Luật Kết hợp"), "Apriori"),
        (t("Reinforcement Learning", "Học Tăng cường"), "Q-Learning, SARSA, DQN, Multi-Armed Bandit"),
        (t("Anomaly Detection", "Phát hiện Bất thường"), "Isolation Forest, One-Class SVM"),
        (t("Model Explainability", "Giải thích Mô hình"), "SHAP (tree-based models)"),
    ]
    for i, (name, desc) in enumerate(categories):
        with cols[i % 3]:
            st.markdown(f"**{name}**")
            st.caption(desc)

    render_footer()


PAGES = [
    st.Page(home_page, title=t("Home", "Trang chủ"), icon="📊", default=True, url_path="home"),
    st.Page("pages/0_📖_User_Guide.py", title=t("User Guide", "Hướng dẫn Sử dụng"), icon="📖", url_path="user-guide"),
    st.Page("pages/1_📂_Data.py", title=t("Data", "Dữ liệu"), icon="📂", url_path="data"),
    st.Page("pages/2_📈_Linear_Models.py", title=t("Linear Models", "Mô hình Tuyến tính"), icon="📈", url_path="linear-models"),
    st.Page("pages/3_🧮_Panel_Data.py", title=t("Panel Data", "Dữ liệu Bảng"), icon="🧮", url_path="panel-data"),
    st.Page("pages/4_⏱️_Time_Series.py", title=t("Time Series", "Chuỗi Thời gian"), icon="⏱️", url_path="time-series"),
    st.Page("pages/5_📉_Volatility_GARCH.py", title=t("Volatility / GARCH", "Biến động / GARCH"), icon="📉", url_path="volatility-garch"),
    st.Page("pages/6_🔀_Regime_Switching.py", title=t("Regime Switching", "Chuyển đổi Trạng thái"), icon="🔀", url_path="regime-switching"),
    st.Page("pages/7_🎯_Discrete_Choice.py", title=t("Discrete Choice", "Lựa chọn Rời rạc"), icon="🎯", url_path="discrete-choice"),
    st.Page("pages/8_🧪_Causal_Inference.py", title=t("Causal Inference", "Suy luận Nhân quả"), icon="🧪", url_path="causal-inference"),
    st.Page("pages/9_⏳_Survival_Analysis.py", title=t("Survival Analysis", "Phân tích Sống sót"), icon="⏳", url_path="survival-analysis"),
    st.Page("pages/10_🧵_Shrinkage_ML.py", title=t("Shrinkage / ML", "Co rút / Học máy"), icon="🧵", url_path="shrinkage-ml"),
    st.Page("pages/11_🎲_Simulation_Bootstrap.py", title=t("Simulation / Bootstrap", "Mô phỏng / Bootstrap"), icon="🎲", url_path="simulation-bootstrap"),
    st.Page("pages/12_🤖_ML_Regression.py", title=t("ML Regression", "Hồi quy Học máy"), icon="🤖", url_path="ml-regression"),
    st.Page("pages/13_🌳_ML_Classification.py", title=t("ML Classification", "Phân loại Học máy"), icon="🌳", url_path="ml-classification"),
    st.Page("pages/14_🧩_Clustering.py", title=t("Clustering", "Phân cụm"), icon="🧩", url_path="clustering"),
    st.Page("pages/15_🔻_Dimensionality_Reduction.py", title=t("Dimensionality Reduction", "Giảm chiều Dữ liệu"), icon="🔻", url_path="dimensionality-reduction"),
    st.Page("pages/16_📚_Topic_Modeling.py", title=t("Topic Modeling", "Mô hình hóa Chủ đề"), icon="📚", url_path="topic-modeling"),
    st.Page("pages/17_🛒_Association_Rules.py", title=t("Association Rules", "Luật Kết hợp"), icon="🛒", url_path="association-rules"),
    st.Page("pages/18_🕹️_Reinforcement_Learning.py", title=t("Reinforcement Learning", "Học Tăng cường"), icon="🕹️", url_path="reinforcement-learning"),
    st.Page("pages/19_🚨_Anomaly_Detection.py", title=t("Anomaly Detection", "Phát hiện Bất thường"), icon="🚨", url_path="anomaly-detection"),
    st.Page("pages/20_🔍_Model_Explainability.py", title=t("Model Explainability", "Giải thích Mô hình"), icon="🔍", url_path="model-explainability"),
]

pg = st.navigation(PAGES, position="sidebar")
pg.run()
