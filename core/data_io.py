"""Upload / parse CSV & Excel files and expose bundled sample datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"

SAMPLE_DATASETS = {
    "Panel: Firm ESG & financial performance (synthetic)": "panel_esg_sample.csv",
    "Time series: Daily asset price & returns (synthetic)": "timeseries_returns_sample.csv",
    "Cross-section: Firm survey with binary/censored outcomes (synthetic)": "cross_section_sample.csv",
    "Survival: Firm default/exit duration (synthetic)": "survival_sample.csv",
    "Text: Customer reviews for topic modeling (synthetic)": "text_reviews_sample.csv",
    "Basket: Retail transactions for association rules (synthetic)": "market_basket_sample.csv",
    "Multi-asset: 3 correlated/cointegrated series + seasonal index, for VAR/VECM/Granger/Prophet (synthetic)": "multi_asset_timeseries_sample.csv",
    "Customers: 4 spending segments + outliers, for Clustering/Dim.Reduction/Anomaly Detection (synthetic)": "customer_segments_sample.csv",
    "Scholarship: test score with a sharp cutoff, for Regression Discontinuity (synthetic)": "rdd_scholarship_sample.csv",
    "Schools: students nested in schools, for Mixed Effects (synthetic)": "school_students_sample.csv",
    "Marketing: ad spend by channel vs. sales, clean signal for Linear/ML Regression (synthetic)": "marketing_sales_sample.csv",
}


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    raise ValueError("Unsupported file type. Please upload a .csv or .xlsx/.xls file.")


def load_sample_dataset(label: str) -> pd.DataFrame:
    filename = SAMPLE_DATASETS[label]
    return pd.read_csv(SAMPLE_DIR / filename)


def infer_column_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        s = df[col]
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "n_missing": int(s.isna().sum()),
                "n_unique": int(s.nunique(dropna=True)),
                "example": s.dropna().iloc[0] if s.dropna().shape[0] else None,
            }
        )
    return pd.DataFrame(rows)
