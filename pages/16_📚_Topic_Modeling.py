from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import all_columns, require_dataset
from models.ml_unsupervised import run_lda_topic_search, run_lda_topics

page_header("📚 Topic Modeling", "📚 Mô hình hóa Chủ đề")
st.caption(
    t(
        "LDA (Latent Dirichlet Allocation) extracts latent topics from a column of free text. Try the bundled 'Text: Customer reviews' sample dataset.",
        "LDA (Latent Dirichlet Allocation) trích xuất các chủ đề tiềm ẩn từ một cột văn bản tự do. Hãy thử bộ dữ liệu mẫu 'Text: Customer reviews'.",
    )
)

df = require_dataset()
if df is not None:
    cols = all_columns(df)
    # Default to the column most likely to hold free text (longest average string length).
    avg_len = {c: df[c].dropna().astype(str).str.len().mean() for c in cols}
    default_col = max(avg_len, key=avg_len.get) if avg_len else cols[0]
    default_idx = cols.index(default_col)

    tab_run, tab_search = st.tabs([t("Run LDA", "Chạy LDA"), t("Find optimal number of topics", "Tìm số chủ đề tối ưu")])

    with tab_run:
        text_col = st.selectbox(t("Text column", "Cột văn bản"), cols, index=default_idx, key="lda_text_col")
        c1, c2 = st.columns(2)
        n_topics = c1.slider(t("Number of topics", "Số chủ đề"), 2, 15, 4, key="lda_n_topics")
        n_top_words = c2.slider(t("Top words per topic", "Số từ khóa mỗi chủ đề"), 5, 20, 10, key="lda_n_words")
        if st.button(t("Run LDA", "Chạy LDA"), key="run_lda"):
            render_result(run_lda_topics(df, text_col, n_topics=n_topics, n_top_words=n_top_words))

    with tab_search:
        st.caption(
            t(
                "Fits LDA once per candidate number of topics and compares UMass coherence (closer to 0 is better) "
                "— scikit-learn's LDA has no built-in coherence metric, so this is computed directly from word "
                "co-occurrence in your documents.",
                "Chạy LDA lần lượt với từng số chủ đề ứng viên và so sánh chỉ số UMass coherence (càng gần 0 càng tốt) "
                "— LDA của scikit-learn không có sẵn chỉ số coherence, nên chỉ số này được tính trực tiếp từ mức độ "
                "đồng xuất hiện của các từ trong văn bản của bạn.",
            )
        )
        text_col_s = st.selectbox(t("Text column", "Cột văn bản"), cols, index=default_idx, key="lda_search_text_col")
        c1, c2, c3 = st.columns(3)
        min_topics = c1.slider(t("Min topics", "Số chủ đề tối thiểu"), 2, 10, 2, key="lda_search_min")
        max_topics = c2.slider(t("Max topics", "Số chủ đề tối đa"), 3, 20, 10, key="lda_search_max")
        n_top_words_s = c3.slider(t("Top words per topic", "Số từ khóa mỗi chủ đề"), 5, 20, 10, key="lda_search_n_words")
        if st.button(t("Search topic numbers", "Tìm số chủ đề"), key="run_lda_search") and max_topics >= min_topics:
            render_result(run_lda_topic_search(df, text_col_s, min_topics=min_topics, max_topics=max_topics, n_top_words=n_top_words_s))

render_footer()
