from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from core.state import numeric_columns, require_dataset
from models.ml_unsupervised import run_anomaly_detection

page_header("🚨 Anomaly Detection", "🚨 Phát hiện Bất thường")
st.caption(
    t(
        "Flags the most unusual points in the data relative to the rest — useful for fraud/risk screening. Unsupervised: no labeled 'anomaly' column needed.",
        "Đánh dấu các điểm dữ liệu bất thường nhất so với phần còn lại — hữu ích cho sàng lọc gian lận/rủi ro. Không giám sát: không cần cột nhãn 'bất thường' có sẵn.",
    )
)

df = require_dataset()
if df is not None:
    num_cols = numeric_columns(df)
    features = st.multiselect(t("Features", "Biến đặc trưng"), num_cols, key="anom_features")
    method = st.selectbox(t("Method", "Phương pháp"), ["Isolation Forest", "One-Class SVM"], key="anom_method")
    contamination = st.slider(
        t("Expected anomaly fraction (contamination)", "Tỷ lệ bất thường kỳ vọng (contamination)"),
        0.01, 0.3, 0.05, key="anom_contamination",
    )
    if st.button(t("Run Anomaly Detection", "Chạy Phát hiện Bất thường"), key="run_anom") and len(features) >= 2:
        render_result(run_anomaly_detection(df, features, method=method, contamination=contamination))

render_footer()
