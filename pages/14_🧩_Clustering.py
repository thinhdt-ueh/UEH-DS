from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import numeric_columns, require_dataset
from models.ml_unsupervised import run_dbscan, run_gmm, run_hierarchical, run_kmeans

page_header("🧩 Clustering", "🧩 Phân cụm")

df = require_dataset()
if df is not None:
    num_cols = numeric_columns(df)
    tabs = st.tabs(["K-Means", t("Hierarchical Clustering", "Phân cụm Phân cấp"), "DBSCAN", "Gaussian Mixture Model"])

    with tabs[0]:
        st.subheader("K-Means")
        features = st.multiselect(t("Features", "Biến đặc trưng"), num_cols, key="km_features")
        k = st.slider(t("Number of clusters (k)", "Số cụm (k)"), 2, 10, 3, key="km_k")
        if st.button(t("Run K-Means", "Chạy K-Means"), key="run_km") and len(features) >= 2:
            render_result(run_kmeans(df, features, k=k))

    with tabs[1]:
        st.subheader(t("Hierarchical Clustering", "Phân cụm Phân cấp"))
        features = st.multiselect(t("Features", "Biến đặc trưng"), num_cols, key="hc_features")
        c1, c2 = st.columns(2)
        k = c1.slider(t("Number of clusters (k)", "Số cụm (k)"), 2, 10, 3, key="hc_k")
        linkage_method = c2.selectbox(t("Linkage", "Phương pháp liên kết"), ["ward", "complete", "average", "single"], key="hc_linkage")
        if st.button(t("Run Hierarchical Clustering", "Chạy Phân cụm Phân cấp"), key="run_hc") and len(features) >= 2:
            render_result(run_hierarchical(df, features, k=k, linkage_method=linkage_method))

    with tabs[2]:
        st.subheader("DBSCAN")
        st.caption(t("Density-based clustering — good at detecting outliers/noise.", "Phân cụm dựa trên mật độ — phát hiện tốt các điểm nhiễu/ngoại lai."))
        features = st.multiselect(t("Features", "Biến đặc trưng"), num_cols, key="db_features")
        c1, c2 = st.columns(2)
        eps = c1.slider("eps", 0.1, 5.0, 0.5, key="db_eps")
        min_samples = c2.slider("min_samples", 2, 20, 5, key="db_min_samples")
        if st.button(t("Run DBSCAN", "Chạy DBSCAN"), key="run_db") and len(features) >= 2:
            render_result(run_dbscan(df, features, eps=eps, min_samples=min_samples))

    with tabs[3]:
        st.subheader("Gaussian Mixture Model (GMM)")
        st.caption(
            t(
                "Soft/probabilistic clustering — each point gets a probability of belonging to each cluster, unlike K-Means' hard assignment.",
                "Phân cụm mềm/xác suất — mỗi điểm có một xác suất thuộc về từng cụm, khác với gán cứng của K-Means.",
            )
        )
        features = st.multiselect(t("Features", "Biến đặc trưng"), num_cols, key="gmm_features")
        c1, c2 = st.columns(2)
        k = c1.slider(t("Number of clusters (k)", "Số cụm (k)"), 2, 10, 3, key="gmm_k")
        covariance_type = c2.selectbox(t("Covariance type", "Kiểu ma trận hiệp phương sai"), ["full", "tied", "diag", "spherical"], key="gmm_cov")
        if st.button(t("Run GMM", "Chạy GMM"), key="run_gmm") and len(features) >= 2:
            render_result(run_gmm(df, features, k=k, covariance_type=covariance_type))

render_footer()
