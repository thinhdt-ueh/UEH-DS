"""Second batch of sample datasets — purpose-built for pages that the first
batch (panel/timeseries/cross-section/survival/text/basket) served poorly:
multi-series VAR/VECM/Granger/Prophet, Clustering/DimReduction/Anomaly
Detection (needs real cluster structure), RDD (needs a genuine
discontinuity), Mixed Effects (needs a clean multilevel structure), and a
clean-signal regression demo.
"""

import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "sample_data"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(123)


# 1. Multi-asset time series — cointegrated pair + independent series + a
#    seasonal series, for VAR / VECM / Granger Causality / Prophet.
n = 750  # ~3 years of business days
dates = pd.bdate_range("2021-01-04", periods=n)
# No deterministic drift in the cointegration-test series (coint_johansen is
# run with det_order=0 / no trend in the cointegrating relation) — a pure
# random walk keeps the Johansen rank test well-specified.
common_trend = np.cumsum(rng.normal(0, 0.5, n))


def ar1(n_, phi, sd, seed_offset):
    r = np.random.default_rng(123 + seed_offset)
    e = r.normal(0, sd, n_)
    x = np.zeros(n_)
    for i in range(1, n_):
        x[i] = phi * x[i - 1] + e[i]
    return x


asset_a = 100 + common_trend + ar1(n, 0.5, 0.6, 1)
asset_b = 80 + 0.9 * common_trend + ar1(n, 0.5, 0.6, 2)  # cointegrated with asset_a via common_trend
asset_c = 50 + np.cumsum(rng.normal(0, 0.5, n))  # independent random walk, not cointegrated with a/b

# market_index gets its own drift + seasonality — only used for VAR/Prophet
# demos, never for the Johansen cointegration test, so a trend here is fine.
day_of_week_effect = np.array([0.0, 0.3, 0.5, 0.3, -0.4])[dates.dayofweek]
yearly_effect = 3 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
market_index = 200 + 0.8 * common_trend + 0.03 * np.arange(n) + day_of_week_effect + yearly_effect + rng.normal(0, 1, n)

multi_asset = pd.DataFrame(
    {
        "date": dates,
        "asset_a": np.round(asset_a, 3),
        "asset_b": np.round(asset_b, 3),
        "asset_c": np.round(asset_c, 3),
        "market_index": np.round(market_index, 3),
    }
)
multi_asset.to_csv(OUT / "multi_asset_timeseries_sample.csv", index=False)


# 2. Customer segments — 4 well-separated clusters + injected outliers, for
#    Clustering / Dimensionality Reduction / Anomaly Detection.
segment_specs = {
    "Budget": dict(spend=(300, 60), freq=(2, 0.6), basket=(15, 4), n=150),
    "Regular": dict(spend=(900, 100), freq=(6, 1.0), basket=(35, 6), n=150),
    "Premium": dict(spend=(2200, 200), freq=(10, 1.5), basket=(60, 8), n=120),
    "VIP": dict(spend=(5000, 400), freq=(18, 2.0), basket=(120, 15), n=80),
}
rows = []
cust_id = 1
for seg, spec in segment_specs.items():
    for _ in range(spec["n"]):
        rows.append(
            {
                "customer_id": cust_id,
                "annual_spend": max(10, rng.normal(*spec["spend"])),
                "purchase_frequency": max(0.1, rng.normal(*spec["freq"])),
                "avg_basket_size": max(1, rng.normal(*spec["basket"])),
                "tenure_years": float(rng.uniform(0.2, 8)),
                "true_segment": seg,
                "is_outlier": 0,
            }
        )
        cust_id += 1
# Injected outliers: extreme, inconsistent combinations
for _ in range(20):
    rows.append(
        {
            "customer_id": cust_id,
            "annual_spend": float(rng.choice([rng.uniform(8000, 15000), rng.uniform(1, 20)])),
            "purchase_frequency": float(rng.choice([rng.uniform(25, 40), rng.uniform(0.01, 0.1)])),
            "avg_basket_size": float(rng.uniform(150, 400)),
            "tenure_years": float(rng.uniform(0, 10)),
            "true_segment": "Outlier",
            "is_outlier": 1,
        }
    )
    cust_id += 1

customers = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
for c in ["annual_spend", "purchase_frequency", "avg_basket_size", "tenure_years"]:
    customers[c] = customers[c].round(2)
customers.to_csv(OUT / "customer_segments_sample.csv", index=False)


# 3. RDD scholarship — a genuine sharp discontinuity at test_score = 80.
n_students = 600
test_score = np.clip(rng.normal(78, 12, n_students), 40, 100)
cutoff = 80.0
scholarship = (test_score >= cutoff).astype(int)
true_effect = 0.35
future_gpa = (
    2.0
    + 0.02 * (test_score - cutoff)  # smooth baseline relationship with the running variable
    + true_effect * scholarship  # discontinuous jump at the cutoff
    + rng.normal(0, 0.15, n_students)
)
future_gpa = np.clip(future_gpa, 0, 4.0)
rdd = pd.DataFrame(
    {
        "student_id": np.arange(1, n_students + 1),
        "test_score": np.round(test_score, 2),
        "scholarship": scholarship,
        "future_gpa": np.round(future_gpa, 3),
    }
)
rdd.to_csv(OUT / "rdd_scholarship_sample.csv", index=False)


# 4. School/student multilevel data — for Mixed Effects.
n_schools = 30
students_per_school = rng.integers(15, 35, n_schools)
school_random_effect = rng.normal(0, 6, n_schools)  # school "quality" effect on test scores
rows = []
sid = 1
for school_id in range(1, n_schools + 1):
    n_stu = students_per_school[school_id - 1]
    for _ in range(n_stu):
        hours_studied = max(0, rng.normal(10, 4))
        parental_education = int(rng.integers(8, 20))  # years of education
        test_score = (
            50
            + 1.8 * hours_studied
            + 0.9 * parental_education
            + school_random_effect[school_id - 1]
            + rng.normal(0, 5)
        )
        rows.append(
            {
                "student_id": sid,
                "school_id": school_id,
                "hours_studied": round(hours_studied, 2),
                "parental_education": parental_education,
                "test_score": round(float(np.clip(test_score, 0, 100)), 2),
            }
        )
        sid += 1
schools = pd.DataFrame(rows)
schools.to_csv(OUT / "school_students_sample.csv", index=False)


# 5. Clean-signal marketing regression — strong, recoverable linear signal
#    for Linear Models / ML Regression demos (panel_esg_sample's roa signal
#    is deliberately weak/noisy; this one is deliberately clean).
n_campaigns = 400
tv_spend = rng.uniform(0, 100, n_campaigns)
social_spend = rng.uniform(0, 80, n_campaigns)
search_spend = rng.uniform(0, 60, n_campaigns)
competitor_activity = rng.uniform(0, 10, n_campaigns)
sales = (
    50
    + 3.0 * tv_spend
    + 4.5 * social_spend
    + 5.5 * search_spend
    - 2.0 * competitor_activity
    + rng.normal(0, 15, n_campaigns)
)
marketing = pd.DataFrame(
    {
        "campaign_id": np.arange(1, n_campaigns + 1),
        "tv_spend": np.round(tv_spend, 2),
        "social_spend": np.round(social_spend, 2),
        "search_spend": np.round(search_spend, 2),
        "competitor_activity": np.round(competitor_activity, 2),
        "sales": np.round(sales, 2),
    }
)
marketing.to_csv(OUT / "marketing_sales_sample.csv", index=False)

print(
    "Generated:",
    [
        "multi_asset_timeseries_sample.csv",
        "customer_segments_sample.csv",
        "rdd_scholarship_sample.csv",
        "school_students_sample.csv",
        "marketing_sales_sample.csv",
    ],
)
