from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import all_columns, require_dataset
from models.ml_unsupervised import run_apriori

page_header("🛒 Association Rules", "🛒 Luật Kết hợp")
st.caption(
    t(
        "Apriori — mines 'if X then Y' rules from transactional data (one row per transaction-item pair). Try the bundled 'Basket: Retail transactions' sample dataset.",
        "Apriori — khai phá các luật dạng 'nếu X thì Y' từ dữ liệu giao dịch (mỗi dòng là một cặp giao dịch-mặt hàng). Hãy thử bộ dữ liệu mẫu 'Basket: Retail transactions'.",
    )
)

df = require_dataset()
if df is not None:
    cols = all_columns(df)
    c1, c2 = st.columns(2)
    transaction_col = c1.selectbox(t("Transaction ID column", "Cột mã giao dịch"), cols, key="apriori_tid")
    item_col = c2.selectbox(t("Item column", "Cột mặt hàng"), [c for c in cols if c != transaction_col], key="apriori_item")
    c3, c4 = st.columns(2)
    min_support = c3.slider(t("Minimum support", "Ngưỡng support tối thiểu"), 0.01, 0.5, 0.05, key="apriori_support")
    min_confidence = c4.slider(t("Minimum confidence", "Ngưỡng confidence tối thiểu"), 0.05, 1.0, 0.3, key="apriori_confidence")
    if st.button(t("Run Apriori", "Chạy Apriori"), key="run_apriori"):
        render_result(run_apriori(df, transaction_col, item_col, min_support=min_support, min_confidence=min_confidence))

render_footer()
