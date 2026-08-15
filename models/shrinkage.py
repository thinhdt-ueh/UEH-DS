"""Lasso, Ridge, Elastic Net (shrinkage / regularized regression)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from core.model_result import ModelResult

MODEL_MAP = {"Lasso": LassoCV, "Ridge": RidgeCV, "Elastic Net": ElasticNetCV}


def run_shrinkage(
    df: pd.DataFrame,
    dep_var: str,
    indep_vars: list[str],
    method: str = "Lasso",
    cv_folds: int = 5,
    test_size: float = 0.2,
    l1_ratio: float = 0.5,
    random_state: int = 42,
) -> ModelResult:
    sub = df[[dep_var] + indep_vars].dropna()
    X = sub[indep_vars].astype(float).values
    y = sub[dep_var].astype(float).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=test_size, random_state=random_state)

    if method == "Ridge":
        alphas = np.logspace(-3, 3, 50)
        model = RidgeCV(alphas=alphas, cv=cv_folds)
    elif method == "Elastic Net":
        model = ElasticNetCV(l1_ratio=l1_ratio, cv=cv_folds, random_state=random_state, max_iter=10000)
    else:
        model = LassoCV(cv=cv_folds, random_state=random_state, max_iter=10000)

    model.fit(X_train, y_train)

    train_r2 = model.score(X_train, y_train)
    test_r2 = model.score(X_test, y_test)

    coef_table = pd.DataFrame({"coef (standardized)": model.coef_}, index=indep_vars)
    coef_table["selected"] = coef_table["coef (standardized)"].abs() > 1e-8

    alpha_used = getattr(model, "alpha_", None)

    fig_coef = go.Figure()
    fig_coef.add_trace(go.Bar(x=indep_vars, y=model.coef_))
    fig_coef.update_layout(title=f"{method} standardized coefficients (alpha = {alpha_used:.4g})" if alpha_used else "Coefficients")

    plots = {"Standardized coefficients": fig_coef}

    if method in ("Lasso", "Elastic Net") and hasattr(model, "alphas_") and hasattr(model, "mse_path_"):
        try:
            mean_mse = model.mse_path_.mean(axis=-1) if model.mse_path_.ndim > 1 else model.mse_path_
            fig_path = go.Figure()
            fig_path.add_trace(go.Scatter(x=np.log10(model.alphas_), y=mean_mse.mean(axis=1) if mean_mse.ndim > 1 else mean_mse, mode="lines"))
            fig_path.update_layout(title="Cross-validated MSE vs log10(alpha)", xaxis_title="log10(alpha)", yaxis_title="Mean CV MSE")
            plots["CV error path"] = fig_path
        except Exception:
            pass

    return ModelResult(
        title=f"{method} Regression",
        summary_text=(
            f"{method} with {cv_folds}-fold cross-validated alpha selection on standardized predictors.\n"
            f"Selected alpha = {alpha_used}\n"
            f"Train R-squared = {train_r2:.4f}, Test R-squared = {test_r2:.4f}"
        ),
        coef_table=coef_table,
        stats={"alpha": float(alpha_used) if alpha_used is not None else float("nan"), "Train R2": train_r2, "Test R2": test_r2, "N": len(sub)},
        fitted_model=model,
        plots=plots,
    )
