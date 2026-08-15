"""Shared Streamlit session-state helpers.

Every page reads/writes the same active dataset through this module so a
user uploads (or picks a sample) once on the Data page and every model page
downstream sees it.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.i18n import t

DATA_KEY = "ueh_ds_active_df"
DATA_NAME_KEY = "ueh_ds_active_name"


def set_active_dataset(df: pd.DataFrame, name: str) -> None:
    st.session_state[DATA_KEY] = df
    st.session_state[DATA_NAME_KEY] = name


def get_active_dataset() -> pd.DataFrame | None:
    return st.session_state.get(DATA_KEY)


def get_active_dataset_name() -> str | None:
    return st.session_state.get(DATA_NAME_KEY)


def has_active_dataset() -> bool:
    df = get_active_dataset()
    return df is not None and not df.empty


def require_dataset() -> pd.DataFrame | None:
    """Render a standard notice and return None if no dataset is loaded yet."""
    if not has_active_dataset():
        st.info(
            t(
                "No dataset loaded yet. Go to the **Data** page to upload a file "
                "or load one of the bundled sample datasets.",
                "Chưa có dữ liệu nào được tải. Vào trang **Dữ liệu** để tải lên file "
                "hoặc chọn một bộ dữ liệu mẫu có sẵn.",
            )
        )
        return None
    return get_active_dataset()


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include="number").columns.tolist()


def all_columns(df: pd.DataFrame) -> list[str]:
    return df.columns.tolist()
