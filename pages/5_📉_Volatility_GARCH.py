from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import numeric_columns, require_dataset
from models.volatility import run_volatility_model

page_header("📉 Volatility / GARCH family", "📉 Biến động / họ GARCH")

df = require_dataset()
if df is not None:
    num_cols = numeric_columns(df)
    series_col = st.selectbox(t("Return / price-change series", "Chuỗi lợi suất / biến động giá"), num_cols)
    model_type = st.selectbox(t("Model", "Mô hình"), ["ARCH", "GARCH", "EGARCH", "IGARCH"])
    c1, c2, c3 = st.columns(3)
    p = c1.number_input(t("p (ARCH order)", "p (bậc ARCH)"), 1, 5, 1)
    q = c2.number_input(t("q (GARCH order)", "q (bậc GARCH)"), 0, 5, 1 if model_type != "ARCH" else 0)
    o = c3.number_input(t("o (asymmetry/leverage order, EGARCH)", "o (bậc bất đối xứng/đòn bẩy, EGARCH)"), 0, 3, 1 if model_type == "EGARCH" else 0)
    c4, c5 = st.columns(2)
    dist = c4.selectbox(t("Error distribution", "Phân phối sai số"), ["normal", "t", "skewt"])
    mean = c5.selectbox(t("Mean model", "Mô hình trung bình"), ["Constant", "Zero", "AR"])
    if st.button(t("Run volatility model", "Chạy mô hình biến động")):
        render_result(run_volatility_model(df, series_col, model_type=model_type, p=int(p), q=int(q), o=int(o), dist=dist, mean=mean))

render_footer()
