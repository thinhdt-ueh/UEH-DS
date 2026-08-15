from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import all_columns, numeric_columns, require_dataset
from models.ml_unsupervised import run_pca, run_tsne, run_umap

page_header("🔻 Dimensionality Reduction", "🔻 Giảm chiều Dữ liệu")

df = require_dataset()
if df is not None:
    num_cols = numeric_columns(df)
    cols = all_columns(df)
    tabs = st.tabs(["PCA", "t-SNE", "UMAP"])

    with tabs[0]:
        st.subheader("PCA — Principal Component Analysis")
        features = st.multiselect(t("Features", "Biến đặc trưng"), num_cols, key="pca_features")
        n_components = st.slider(t("Number of components", "Số thành phần"), 2, 10, 2, key="pca_n")
        if st.button(t("Run PCA", "Chạy PCA"), key="run_pca") and len(features) >= 2:
            render_result(run_pca(df, features, n_components=min(n_components, len(features))))

    with tabs[1]:
        st.subheader("t-SNE")
        features = st.multiselect(t("Features", "Biến đặc trưng"), num_cols, key="tsne_features")
        c1, c2 = st.columns(2)
        perplexity = c1.slider("Perplexity", 5.0, 50.0, 30.0, key="tsne_perplexity")
        use_color = c2.checkbox(t("Color by a column", "Tô màu theo một cột"), key="tsne_use_color")
        color_by = st.selectbox(t("Color column", "Cột tô màu"), [c for c in cols if c not in features], key="tsne_color") if use_color else None
        if st.button(t("Run t-SNE", "Chạy t-SNE"), key="run_tsne") and len(features) >= 2:
            render_result(run_tsne(df, features, perplexity=perplexity, color_by=color_by))

    with tabs[2]:
        st.subheader("UMAP")
        st.caption(
            t(
                "Non-linear projection, similar goal to t-SNE but generally better at preserving global structure and faster on larger datasets.",
                "Phép chiếu phi tuyến, mục tiêu tương tự t-SNE nhưng thường giữ cấu trúc toàn cục tốt hơn và nhanh hơn trên dữ liệu lớn.",
            )
        )
        features = st.multiselect(t("Features", "Biến đặc trưng"), num_cols, key="umap_features")
        c1, c2 = st.columns(2)
        n_neighbors = c1.slider(t("Number of neighbors", "Số láng giềng"), 2, 100, 15, key="umap_neighbors")
        min_dist = c2.slider(t("Minimum distance", "Khoảng cách tối thiểu"), 0.0, 0.99, 0.1, key="umap_min_dist")
        use_color = st.checkbox(t("Color by a column", "Tô màu theo một cột"), key="umap_use_color")
        color_by = st.selectbox(t("Color column", "Cột tô màu"), [c for c in cols if c not in features], key="umap_color") if use_color else None
        if st.button(t("Run UMAP", "Chạy UMAP"), key="run_umap") and len(features) >= 2:
            render_result(run_umap(df, features, n_neighbors=n_neighbors, min_dist=min_dist, color_by=color_by))

render_footer()
