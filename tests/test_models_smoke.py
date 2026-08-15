"""Smoke tests: call every run_xxx() function in models/ and assert it returns
a populated ModelResult without raising. Not a test of statistical accuracy —
catches import/signature/library-version breakage across the whole surface
cheaply. Uses the bundled sample datasets plus a few inline synthetic frames
for models that need a specific design (IV, DiD, RDD, PSM).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.model_result import ModelResult
from models import (
    causal,
    deep_learning,
    discrete,
    explainability,
    linear,
    ml_reinforcement,
    ml_supervised,
    ml_unsupervised,
    panel,
    regime_switching,
    shrinkage,
    simulation,
    survival,
    timeseries,
    volatility,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


@pytest.fixture(scope="module")
def panel_df():
    return pd.read_csv(SAMPLE_DIR / "panel_esg_sample.csv")


@pytest.fixture(scope="module")
def ts_df():
    return pd.read_csv(SAMPLE_DIR / "timeseries_returns_sample.csv")


@pytest.fixture(scope="module")
def cross_df():
    return pd.read_csv(SAMPLE_DIR / "cross_section_sample.csv")


@pytest.fixture(scope="module")
def survival_df():
    return pd.read_csv(SAMPLE_DIR / "survival_sample.csv")


@pytest.fixture(scope="module")
def text_df():
    return pd.read_csv(SAMPLE_DIR / "text_reviews_sample.csv")


@pytest.fixture(scope="module")
def basket_df():
    return pd.read_csv(SAMPLE_DIR / "market_basket_sample.csv")


@pytest.fixture(scope="module")
def multi_asset_df():
    return pd.read_csv(SAMPLE_DIR / "multi_asset_timeseries_sample.csv")


@pytest.fixture(scope="module")
def customers_df():
    return pd.read_csv(SAMPLE_DIR / "customer_segments_sample.csv")


@pytest.fixture(scope="module")
def rdd_scholarship_df():
    return pd.read_csv(SAMPLE_DIR / "rdd_scholarship_sample.csv")


@pytest.fixture(scope="module")
def schools_df():
    return pd.read_csv(SAMPLE_DIR / "school_students_sample.csv")


@pytest.fixture(scope="module")
def marketing_df():
    return pd.read_csv(SAMPLE_DIR / "marketing_sales_sample.csv")


@pytest.fixture(scope="module")
def causal_df():
    rng = np.random.default_rng(0)
    n = 400
    z = rng.normal(size=n)
    x_endog = 0.6 * z + rng.normal(size=n)
    y = 2 + 1.5 * x_endog + rng.normal(size=n)
    treat = rng.integers(0, 2, n)
    post = rng.integers(0, 2, n)
    y_did = 1 + 0.5 * treat + 0.3 * post + 2.0 * treat * post + rng.normal(size=n)
    cov1 = rng.normal(size=n)
    running = rng.normal(size=n)
    y_rdd = 1 + 0.5 * running + 3 * (running >= 0) + rng.normal(size=n)
    return pd.DataFrame(
        {"y": y, "x_endog": x_endog, "z": z, "treat": treat, "post": post, "y_did": y_did,
         "cov1": cov1, "running": running, "y_rdd": y_rdd}
    )


def _assert_ok(result: ModelResult):
    assert isinstance(result, ModelResult)
    assert result.title
    has_content = (result.coef_table is not None) or result.extra_tables or result.stats
    assert has_content


# -- Linear ------------------------------------------------------------------

def test_ols(panel_df):
    _assert_ok(linear.run_ols(panel_df, "roa", ["leverage", "esg_score", "size"]))


def test_wls(panel_df):
    df = panel_df.assign(w=1.0)
    _assert_ok(linear.run_wls(df, "roa", ["leverage", "esg_score"], "w"))


def test_gls(panel_df):
    _assert_ok(linear.run_gls(panel_df, "roa", ["leverage", "esg_score"]))


def test_glm(cross_df):
    _assert_ok(discrete.run_logit(cross_df, "adopts_innovation", ["firm_size_log", "rd_intensity"]))
    _assert_ok(linear.run_glm(cross_df, "adopts_innovation", ["firm_size_log", "rd_intensity"], family="Binomial"))


def test_quantile_regression(panel_df):
    _assert_ok(linear.run_quantile_regression(panel_df, "roa", ["leverage", "esg_score"], [0.25, 0.5, 0.75]))


# -- Panel ---------------------------------------------------------------

def test_panel_fe_re_hausman_pooled_fd(panel_df):
    _assert_ok(panel.run_panel_fe(panel_df, "firm_id", "year", "roa", ["leverage", "esg_score"]))
    _assert_ok(panel.run_panel_re(panel_df, "firm_id", "year", "roa", ["leverage", "esg_score"]))
    _assert_ok(panel.run_hausman_test(panel_df, "firm_id", "year", "roa", ["leverage", "esg_score"]))
    _assert_ok(panel.run_panel_pooled(panel_df, "firm_id", "year", "roa", ["leverage", "esg_score"]))
    _assert_ok(panel.run_panel_first_difference(panel_df, "firm_id", "year", "roa", ["leverage", "esg_score"]))


def test_dynamic_panel_gmm(panel_df):
    _assert_ok(panel.run_dynamic_panel_gmm(panel_df, "firm_id", "year", "roa", ["leverage"], gmm_type="Difference GMM (Arellano-Bond)"))
    _assert_ok(panel.run_dynamic_panel_gmm(panel_df, "firm_id", "year", "roa", ["leverage"], gmm_type="System GMM (Blundell-Bond)"))


def test_panel_var(panel_df):
    _assert_ok(panel.run_panel_var(panel_df, "firm_id", "year", ["roa", "leverage"], lags=1))


def test_panel_cointegration(panel_df):
    _assert_ok(panel.run_panel_cointegration(panel_df, "firm_id", "year", "roa", ["leverage"]))


# -- Time series -----------------------------------------------------------

def test_arima(ts_df):
    _assert_ok(timeseries.run_arima(ts_df.head(300), "return", 1, 0, 1, forecast_steps=5))


def test_sarima(ts_df):
    _assert_ok(timeseries.run_sarima(ts_df.head(200), "return", (1, 0, 0), (0, 0, 0, 4), forecast_steps=5))


def test_exponential_smoothing(ts_df):
    _assert_ok(timeseries.run_exponential_smoothing(ts_df.head(300), "price", trend="add", forecast_steps=5))
    _assert_ok(timeseries.run_exponential_smoothing(ts_df.head(300), "price", trend="add", seasonal="add", seasonal_periods=7, forecast_steps=5))


def test_arfima(ts_df):
    _assert_ok(timeseries.run_arfima(ts_df.head(300), "return", 1, 1))


def test_var_vecm(ts_df):
    df = ts_df.head(300)[["price", "return"]].copy()
    df["price2"] = df["price"] * 1.01 + np.random.default_rng(1).normal(0, 0.1, len(df))
    _assert_ok(timeseries.run_var(df[["return", "price2"]], ["return", "price2"], maxlags=3, forecast_steps=3))
    _assert_ok(timeseries.run_vecm(df[["price", "price2"]], ["price", "price2"], k_ar_diff=1))


# -- Volatility --------------------------------------------------------------

def test_garch(ts_df):
    _assert_ok(volatility.run_volatility_model(ts_df, "return", model_type="GARCH", p=1, q=1))
    _assert_ok(volatility.run_volatility_model(ts_df, "return", model_type="EGARCH", p=1, q=1, o=1))


# -- Regime switching ---------------------------------------------------------

def test_markov_switching(ts_df):
    _assert_ok(regime_switching.run_markov_switching(ts_df.head(300), "return", k_regimes=2))


# -- Discrete choice -----------------------------------------------------

def test_discrete_models(cross_df):
    _assert_ok(discrete.run_probit(cross_df, "adopts_innovation", ["firm_size_log", "rd_intensity"]))
    _assert_ok(discrete.run_multinomial_logit(cross_df, "sector", ["firm_size_log", "rd_intensity"]))
    _assert_ok(discrete.run_ordered_model(cross_df, "satisfaction", ["firm_size_log", "adopts_innovation"]))
    _assert_ok(discrete.run_poisson(cross_df, "n_patents", ["firm_size_log", "rd_intensity"]))
    _assert_ok(discrete.run_negative_binomial(cross_df, "n_patents", ["firm_size_log", "rd_intensity"]))


def test_tobit(cross_df):
    _assert_ok(discrete.run_tobit(cross_df, "grant_amount", ["firm_size_log", "rd_intensity"], lower=0.0, upper=None))


def test_heckman(cross_df):
    _assert_ok(
        discrete.run_heckman(
            cross_df, outcome_var="grant_amount", outcome_vars=["firm_size_log", "rd_intensity"],
            selection_var="grant_applied", selection_vars=["firm_size_log", "export_share"],
        )
    )


# -- Causal inference ----------------------------------------------------

def test_iv_2sls(causal_df):
    _assert_ok(causal.run_iv_2sls(causal_df, "y", [], ["x_endog"], ["z"]))


def test_did(causal_df):
    _assert_ok(causal.run_did(causal_df, "y_did", "treat", "post", controls=["cov1"]))


def test_psm(causal_df):
    _assert_ok(causal.run_psm(causal_df, "treat", "y", ["cov1", "z"]))


def test_rdd(causal_df):
    _assert_ok(causal.run_rdd(causal_df, "y_rdd", "running", 0.0))


# -- Survival ---------------------------------------------------------------

def test_survival(survival_df):
    _assert_ok(survival.run_kaplan_meier(survival_df, "duration_years", "exited"))
    _assert_ok(survival.run_kaplan_meier(survival_df, "duration_years", "exited", group_var="sector"))
    _assert_ok(survival.run_cox_ph(survival_df, "duration_years", "exited", ["firm_size_log", "leverage"]))


# -- Shrinkage -----------------------------------------------------------

def test_shrinkage(panel_df):
    for method in ["Lasso", "Ridge", "Elastic Net"]:
        _assert_ok(shrinkage.run_shrinkage(panel_df, "roa", ["leverage", "esg_score", "size"], method=method))


# -- Simulation ------------------------------------------------------------

def test_monte_carlo():
    _assert_ok(simulation.run_monte_carlo_ols(n_obs=50, n_simulations=100))


def test_bootstrap(panel_df):
    _assert_ok(simulation.run_bootstrap_ols(panel_df, "roa", ["leverage", "esg_score"], method="Pairs (case) bootstrap", n_boot=100))
    _assert_ok(simulation.run_bootstrap_ols(panel_df, "roa", ["leverage", "esg_score"], method="Block bootstrap (time series)", n_boot=100))


# -- ML supervised -----------------------------------------------------------

def test_ml_linear_regression(panel_df):
    _assert_ok(ml_supervised.run_linear_regression(panel_df, "roa", ["leverage", "esg_score", "size"]))


def test_ml_polynomial_regression(panel_df):
    _assert_ok(ml_supervised.run_polynomial_regression(panel_df, "roa", ["leverage", "esg_score"], degree=2))


def test_ml_gradient_boosting_regression(panel_df):
    _assert_ok(ml_supervised.run_gradient_boosting_regression(panel_df, "roa", ["leverage", "esg_score", "size"]))


def test_ml_mlp_regression(panel_df):
    _assert_ok(ml_supervised.run_mlp_regression(panel_df, "roa", ["leverage", "esg_score", "size"], max_iter=200))


def test_ml_classification(cross_df):
    # Covers every registered classifier, including Gradient Boosting and Neural Network (MLP).
    for method in ml_supervised.CLASSIFIERS:
        _assert_ok(ml_supervised.run_classification(cross_df, "adopts_innovation", ["firm_size_log", "rd_intensity", "export_share"], method=method))


# -- ML unsupervised ---------------------------------------------------------

def test_kmeans(panel_df):
    _assert_ok(ml_unsupervised.run_kmeans(panel_df, ["leverage", "esg_score", "size"], k=3))


def test_hierarchical(panel_df):
    _assert_ok(ml_unsupervised.run_hierarchical(panel_df, ["leverage", "esg_score", "size"], k=3))


def test_dbscan(panel_df):
    _assert_ok(ml_unsupervised.run_dbscan(panel_df, ["leverage", "esg_score", "size"], eps=1.0, min_samples=5))


def test_pca(panel_df):
    _assert_ok(ml_unsupervised.run_pca(panel_df, ["leverage", "esg_score", "size"], n_components=2))


def test_tsne(panel_df):
    _assert_ok(ml_unsupervised.run_tsne(panel_df.head(100), ["leverage", "esg_score", "size"], perplexity=10))


def test_lda_topics(text_df):
    result = ml_unsupervised.run_lda_topics(text_df, "review_text", n_topics=3, n_top_words=8)
    _assert_ok(result)
    assert "UMass coherence (avg)" in result.stats


def test_lda_topic_search(text_df):
    result = ml_unsupervised.run_lda_topic_search(text_df, "review_text", min_topics=2, max_topics=4, n_top_words=8)
    _assert_ok(result)
    assert "Best n_topics (by coherence)" in result.stats


def test_apriori(basket_df):
    _assert_ok(ml_unsupervised.run_apriori(basket_df, "transaction_id", "item", min_support=0.05, min_confidence=0.2))


# -- Reinforcement learning ---------------------------------------------------

def test_q_learning():
    _assert_ok(ml_reinforcement.run_q_learning(grid_size=4, n_pits=1, n_episodes=50, max_steps=50))


def test_dqn():
    _assert_ok(ml_reinforcement.run_dqn(grid_size=4, n_pits=1, n_episodes=20, max_steps=50, batch_size=8))


def test_sarsa():
    _assert_ok(ml_reinforcement.run_sarsa(grid_size=4, n_pits=1, n_episodes=50, max_steps=50))


def test_multi_armed_bandit():
    for strategy in ["Epsilon-Greedy", "UCB", "Thompson Sampling"]:
        _assert_ok(ml_reinforcement.run_multi_armed_bandit(n_arms=4, n_rounds=200, strategy=strategy))


# -- Newly added: Time Series extensions -------------------------------------

def test_granger_causality(ts_df):
    _assert_ok(timeseries.run_granger_causality(ts_df.head(300), "return", "price", max_lag=3))


def test_structural_time_series(ts_df):
    _assert_ok(timeseries.run_structural_time_series(ts_df.head(300), "price", level="local level", trend=True, forecast_steps=5))
    _assert_ok(timeseries.run_structural_time_series(ts_df.head(300), "price", level="local level", seasonal_periods=7, forecast_steps=5))


# -- Newly added: parametric survival -----------------------------------------

def test_parametric_survival(survival_df):
    for dist in survival.AFT_MODELS:
        _assert_ok(survival.run_parametric_survival(survival_df, "duration_years", "exited", ["firm_size_log", "leverage"], distribution=dist))


# -- Newly added: Mixed Effects -----------------------------------------------

def test_mixed_effects(panel_df):
    _assert_ok(panel.run_mixed_effects(panel_df, "firm_id", "roa", ["leverage", "esg_score"]))
    _assert_ok(panel.run_mixed_effects(panel_df, "firm_id", "roa", ["leverage", "esg_score"], random_slope_var="leverage"))


# -- Newly added: GMM + Anomaly Detection -------------------------------------

def test_gmm(panel_df):
    _assert_ok(ml_unsupervised.run_gmm(panel_df, ["leverage", "esg_score", "size"], k=3))


def test_anomaly_detection(panel_df):
    for method in ["Isolation Forest", "One-Class SVM"]:
        _assert_ok(ml_unsupervised.run_anomaly_detection(panel_df, ["leverage", "esg_score", "size"], method=method))


# -- Newly added: Ensembles ---------------------------------------------------

def test_ensemble_classification(cross_df):
    for ensemble_type in ["Voting", "Stacking"]:
        _assert_ok(
            ml_supervised.run_ensemble_classification(
                cross_df, "adopts_innovation", ["firm_size_log", "rd_intensity", "export_share"],
                base_methods=["Logistic Regression", "Random Forest", "Gradient Boosting"], ensemble_type=ensemble_type,
            )
        )


def test_ensemble_regression(panel_df):
    for ensemble_type in ["Voting", "Stacking"]:
        _assert_ok(
            ml_supervised.run_ensemble_regression(
                panel_df, "roa", ["leverage", "esg_score", "size"],
                base_methods=["Linear Regression", "Gradient Boosting"], ensemble_type=ensemble_type,
            )
        )


# -- Newly added: Synthetic Control -------------------------------------------

def test_synthetic_control(panel_df):
    _assert_ok(causal.run_synthetic_control(panel_df, "firm_id", "year", "roa", treated_unit=1, treatment_time=2020))


# -- Newly added: boosted trees (XGBoost / LightGBM / CatBoost) --------------

def test_xgboost_lightgbm_catboost_regression(panel_df):
    _assert_ok(ml_supervised.run_xgboost_regression(panel_df, "roa", ["leverage", "esg_score", "size"], n_estimators=50))
    _assert_ok(ml_supervised.run_lightgbm_regression(panel_df, "roa", ["leverage", "esg_score", "size"], n_estimators=50))
    _assert_ok(ml_supervised.run_catboost_regression(panel_df, "roa", ["leverage", "esg_score", "size"], iterations=50))


def test_xgboost_lightgbm_catboost_classification(cross_df):
    for method in ["XGBoost", "LightGBM", "CatBoost"]:
        _assert_ok(
            ml_supervised.run_classification(
                cross_df, "adopts_innovation", ["firm_size_log", "rd_intensity", "export_share"], method=method, n_estimators=50
            )
        )


# -- Newly added: UMAP --------------------------------------------------------

def test_umap(panel_df):
    _assert_ok(ml_unsupervised.run_umap(panel_df, ["leverage", "esg_score", "size"]))


# -- Newly added: Prophet ------------------------------------------------------

def test_prophet(ts_df):
    result = timeseries.run_prophet_forecast(ts_df.head(200), "price", date_col="date", forecast_steps=5)
    _assert_ok(result)
    result_no_date = timeseries.run_prophet_forecast(ts_df.head(200), "price", date_col=None, forecast_steps=5)
    _assert_ok(result_no_date)
    assert result_no_date.warnings


# -- Newly added: Deep Learning (RNN/LSTM/1D-CNN) -----------------------------

def test_deep_learning_forecast(ts_df):
    for method in ["LSTM", "RNN", "1D-CNN"]:
        _assert_ok(
            deep_learning.run_deep_learning_forecast(
                ts_df.head(200), "price", method=method, window_size=8, n_epochs=10, forecast_steps=5
            )
        )


# -- Newly added: SHAP explainability -----------------------------------------

def test_shap_explanation(cross_df, panel_df):
    for method in explainability.TREE_METHODS_CLASSIFICATION:
        _assert_ok(
            explainability.run_shap_explanation(
                cross_df, "adopts_innovation", ["firm_size_log", "rd_intensity", "export_share"],
                task_type="Classification", method=method, sample_size=50,
            )
        )
    for method in explainability.TREE_METHODS_REGRESSION:
        _assert_ok(
            explainability.run_shap_explanation(
                panel_df, "roa", ["leverage", "esg_score", "size"],
                task_type="Regression", method=method, sample_size=50,
            )
        )


# -- Newly added sample datasets: coverage on their target models -----------

def test_multi_asset_dataset(multi_asset_df):
    _assert_ok(timeseries.run_var(multi_asset_df, ["asset_a", "asset_b"], maxlags=3, forecast_steps=5))
    result = timeseries.run_vecm(multi_asset_df, ["asset_a", "asset_b"], k_ar_diff=1)
    _assert_ok(result)
    _assert_ok(timeseries.run_granger_causality(multi_asset_df, "asset_a", "asset_b", max_lag=3))
    _assert_ok(timeseries.run_prophet_forecast(multi_asset_df, "market_index", date_col="date", forecast_steps=10))


def test_customer_segments_dataset(customers_df):
    feats = ["annual_spend", "purchase_frequency", "avg_basket_size"]
    result = ml_unsupervised.run_kmeans(customers_df, feats, k=4)
    _assert_ok(result)
    assert result.stats["Silhouette score"] > 0.4  # dataset is designed to have well-separated clusters
    _assert_ok(ml_unsupervised.run_gmm(customers_df, feats, k=4))
    anomaly_result = ml_unsupervised.run_anomaly_detection(customers_df, feats, method="Isolation Forest", contamination=0.04)
    _assert_ok(anomaly_result)
    assert abs(anomaly_result.stats["N anomalies flagged"] - int(customers_df["is_outlier"].sum())) <= 5
    _assert_ok(ml_unsupervised.run_pca(customers_df, feats, n_components=2))


def test_rdd_scholarship_dataset(rdd_scholarship_df):
    result = causal.run_rdd(rdd_scholarship_df, "future_gpa", "test_score", cutoff=80.0)
    _assert_ok(result)
    assert 0.15 < result.stats["RD estimate"] < 0.55  # true injected effect is 0.35


def test_school_students_dataset(schools_df):
    result = panel.run_mixed_effects(schools_df, "school_id", "test_score", ["hours_studied", "parental_education"])
    _assert_ok(result)
    assert result.stats["N groups"] == schools_df["school_id"].nunique()


def test_marketing_sales_dataset(marketing_df):
    result = linear.run_ols(marketing_df, "sales", ["tv_spend", "social_spend", "search_spend", "competitor_activity"])
    _assert_ok(result)
    assert result.stats["R-squared"] > 0.9  # dataset is designed with a clean, strong signal
    _assert_ok(
        ml_supervised.run_linear_regression(marketing_df, "sales", ["tv_spend", "social_spend", "search_spend", "competitor_activity"])
    )
