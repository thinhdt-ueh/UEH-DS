from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.data_io import SAMPLE_DATASETS, infer_column_summary, load_sample_dataset, load_uploaded_file
from core.i18n import t
from core.state import get_active_dataset, get_active_dataset_name, has_active_dataset, set_active_dataset

page_header("📂 Data", "📂 Dữ liệu")
st.caption(
    t(
        "Load a dataset here — every model page reads from this active dataset.",
        "Tải dữ liệu tại đây — mọi trang mô hình sẽ dùng bộ dữ liệu đang hoạt động này.",
    )
)

tab_upload, tab_sample = st.tabs(
    [t("Upload a file", "Tải lên file"), t("Use a sample dataset", "Dùng dữ liệu mẫu")]
)

with tab_upload:
    uploaded = st.file_uploader(t("CSV or Excel file", "File CSV hoặc Excel"), type=["csv", "xlsx", "xls"])
    if uploaded is not None:
        try:
            df = load_uploaded_file(uploaded)
            set_active_dataset(df, uploaded.name)
            st.success(
                t(
                    f"Loaded **{uploaded.name}** ({df.shape[0]} rows x {df.shape[1]} columns).",
                    f"Đã tải **{uploaded.name}** ({df.shape[0]} dòng x {df.shape[1]} cột).",
                )
            )
        except Exception as e:
            st.error(t(f"Could not load file: {e}", f"Không thể tải file: {e}"))

with tab_sample:
    label = st.selectbox(t("Sample dataset", "Bộ dữ liệu mẫu"), list(SAMPLE_DATASETS.keys()))
    if st.button(t("Load sample dataset", "Tải dữ liệu mẫu")):
        df = load_sample_dataset(label)
        set_active_dataset(df, label)
        st.success(
            t(
                f"Loaded sample dataset **{label}** ({df.shape[0]} rows x {df.shape[1]} columns).",
                f"Đã tải bộ dữ liệu mẫu **{label}** ({df.shape[0]} dòng x {df.shape[1]} cột).",
            )
        )

st.markdown("---")

if has_active_dataset():
    df = get_active_dataset()
    st.subheader(t(f"Active dataset: {get_active_dataset_name()}", f"Bộ dữ liệu đang dùng: {get_active_dataset_name()}"))
    st.dataframe(df.head(50), width="stretch")
    st.markdown(f"**{t('Column summary', 'Tóm tắt các cột')}**")
    st.dataframe(infer_column_summary(df), width="stretch")
    st.caption(t(f"{df.shape[0]} rows x {df.shape[1]} columns.", f"{df.shape[0]} dòng x {df.shape[1]} cột."))
else:
    st.info(t("No dataset loaded yet.", "Chưa có dữ liệu nào được tải."))

render_footer()
