"""One-off generator for the bundled synthetic sample datasets. Not part of the app; run once and delete/keep for reproducibility."""

import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parent / "sample_data"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(7)

# 1. Panel: firm ESG & financial performance -----------------------------
n_firms, n_years = 40, 10
firms = np.arange(1, n_firms + 1)
years = np.arange(2015, 2015 + n_years)
rows = []
for f in firms:
    firm_fx = rng.normal(0, 1.5)
    size = rng.normal(15, 1.2)
    leverage0 = rng.uniform(0.2, 0.6)
    esg0 = rng.uniform(30, 60)
    for t, yr in enumerate(years):
        size += rng.normal(0.05, 0.05)
        leverage = np.clip(leverage0 + rng.normal(0, 0.03) + 0.01 * t, 0.05, 0.9)
        esg = np.clip(esg0 + 1.2 * t + rng.normal(0, 4), 0, 100)
        roa = 0.03 + 0.0008 * esg - 0.05 * leverage + 0.01 * firm_fx + rng.normal(0, 0.02)
        treated = 1 if f > n_firms / 2 else 0
        post = 1 if yr >= 2020 else 0
        rows.append(dict(firm_id=f, year=int(yr), size=size, leverage=leverage, esg_score=esg,
                          roa=roa, treated=treated, post=post, high_esg=int(esg > 55)))
panel = pd.DataFrame(rows)
panel.to_csv(OUT / "panel_esg_sample.csv", index=False)

# 2. Time series: daily price & returns -----------------------------------
n = 1500
mu, phi = 0.0003, 0.05
omega, alpha, beta = 1e-6, 0.08, 0.90
eps = rng.standard_normal(n)
h = np.zeros(n)
h[0] = omega / (1 - alpha - beta)
r = np.zeros(n)
for t in range(1, n):
    h[t] = omega + alpha * (r[t - 1] - mu) ** 2 + beta * h[t - 1]
    r[t] = mu + phi * (r[t - 1] - mu) + np.sqrt(h[t]) * eps[t]
price = 100 * np.exp(np.cumsum(r))
dates = pd.bdate_range("2019-01-02", periods=n)
ts = pd.DataFrame({"date": dates, "price": price, "return": r, "volume": rng.integers(1e5, 5e6, n)})
ts.to_csv(OUT / "timeseries_returns_sample.csv", index=False)

# 3. Cross-section: firm survey with binary/censored/count outcomes -------
n_obs = 600
size = rng.normal(15, 1.5, n_obs)
age = rng.integers(1, 40, n_obs)
rd_intensity = np.clip(rng.normal(0.05, 0.03, n_obs), 0, None)
export_share = np.clip(rng.beta(2, 5, n_obs), 0, 1)
latent_adopt = -2 + 0.3 * size + 4 * rd_intensity - 0.02 * age + rng.normal(0, 1, n_obs)
adopts_innovation = (latent_adopt > 0).astype(int)
grant_applied = (rng.uniform(size=n_obs) < 0.5 + 0.1 * adopts_innovation).astype(int)
grant_amount_latent = 5 + 2 * size + 10 * rd_intensity + rng.normal(0, 3, n_obs)
grant_amount = np.where(grant_applied == 1, np.clip(grant_amount_latent, 0, None), 0.0)
n_patents = rng.poisson(np.clip(0.5 + 3 * rd_intensity + 0.05 * size, 0.05, None))
satisfaction = np.clip(np.round(1 + 0.5 * adopts_innovation + rng.normal(2, 1, n_obs)), 1, 5).astype(int)
sector = rng.choice(["Manufacturing", "Services", "Technology"], n_obs, p=[0.4, 0.35, 0.25])
cross = pd.DataFrame({
    "firm_size_log": size, "firm_age": age, "rd_intensity": rd_intensity, "export_share": export_share,
    "adopts_innovation": adopts_innovation, "grant_applied": grant_applied, "grant_amount": grant_amount,
    "n_patents": n_patents, "satisfaction": satisfaction, "sector": sector,
})
cross.to_csv(OUT / "cross_section_sample.csv", index=False)

# 4. Survival: firm exit/default duration ----------------------------------
n_firms2 = 500
size2 = rng.normal(14, 1.3, n_firms2)
leverage2 = np.clip(rng.normal(0.4, 0.15, n_firms2), 0.05, 0.95)
sector2 = rng.choice(["Manufacturing", "Services", "Technology"], n_firms2)
baseline_hazard = 0.02
risk_score = np.exp(-0.3 * (size2 - size2.mean()) + 1.5 * (leverage2 - leverage2.mean()))
true_duration = rng.exponential(1 / (baseline_hazard * risk_score))
censor_time = rng.uniform(1, 15, n_firms2)
duration = np.minimum(true_duration, censor_time)
event = (true_duration <= censor_time).astype(int)
survival = pd.DataFrame({
    "firm_id": np.arange(1, n_firms2 + 1), "duration_years": np.round(duration, 2), "exited": event,
    "firm_size_log": size2, "leverage": leverage2, "sector": sector2,
})
survival.to_csv(OUT / "survival_sample.csv", index=False)

print("Generated:", [p.name for p in OUT.glob("*.csv")])
