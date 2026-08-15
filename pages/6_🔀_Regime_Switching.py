from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import numeric_columns, require_dataset
from models.regime_switching import run_markov_switching

page_header("🔀 Regime Switching", "🔀 Chuyển đổi Trạng thái")

df = require_dataset()
if df is not None:
    num_cols = numeric_columns(df)
    series_col = st.selectbox(t("Series", "Chuỗi"), num_cols)
    # Option values feed model logic (.startswith checks) — keep them in English, only translate the field label.
    model_kind = st.selectbox(t("Model type", "Loại mô hình"), ["Regression (mean-switching)", "Autoregression (AR-switching)"])
    k_regimes = st.slider(t("Number of regimes", "Số trạng thái"), 2, 4, 2)
    switching_var = st.checkbox(t("Allow variance to switch across regimes", "Cho phép phương sai thay đổi giữa các trạng thái"), value=True)
    ar_order = st.slider(t("AR order (autoregression only)", "Bậc AR (chỉ áp dụng cho tự hồi quy)"), 1, 5, 1) if model_kind.startswith("Autoregression") else 1
    if st.button(t("Run Markov-Switching model", "Chạy mô hình Chuyển đổi Markov")):
        render_result(run_markov_switching(df, series_col, k_regimes=k_regimes, switching_variance=switching_var, model_kind=model_kind, ar_order=ar_order))

render_footer()
