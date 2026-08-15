"""SHAP model explainability, scoped to tree-based models (Decision Tree,
Random Forest, Gradient Boosting, XGBoost, LightGBM, CatBoost) via
shap.TreeExplainer — fast and exact, unlike Kernel/Permutation explainers
needed for arbitrary black-box models. Binary classification or regression
only, to keep SHAP value array shapes unambiguous across libraries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
from sklearn.model_selection import train_test_split

from core.model_result import ModelResult

TREE_METHODS_CLASSIFICATION = ["Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost", "LightGBM", "CatBoost"]
TREE_METHODS_REGRESSION = ["Gradient Boosting", "XGBoost", "LightGBM", "CatBoost"]


def run_shap_explanation(
    df: pd.DataFrame,
    dep_var: str,
    indep_vars: list[str],
    task_type: str = "Classification",
    method: str = "Random Forest",
    test_size: float = 0.2,
    sample_size: int = 200,
    random_state: int = 42,
) -> ModelResult:
    from models.ml_supervised import CLASSIFIERS, REGRESSORS

    sub = df[[dep_var] + indep_vars].dropna()
    X_raw = sub[indep_vars].astype(float).values

    if task_type == "Classification":
        y = sub[dep_var]
        classes = sorted(y.unique().tolist())
        if len(classes) != 2:
            raise ValueError(f"SHAP explanation here supports binary classification only — '{dep_var}' has {len(classes)} distinct values.")
        X_train, X_test, y_train, y_test = train_test_split(X_raw, y.values, test_size=test_size, random_state=random_state, stratify=y.values)
        model = CLASSIFIERS[method]()
    else:
        y_vals = sub[dep_var].astype(float).values
        X_train, X_test, y_train, y_test = train_test_split(X_raw, y_vals, test_size=test_size, random_state=random_state)
        model = REGRESSORS[method]()

    model.fit(X_train, y_train)

    X_explain = X_test[: min(len(X_test), sample_size)]

    explainer = shap.TreeExplainer(model)
    raw_shap_values = explainer.shap_values(X_explain)

    # Normalize SHAP output to a plain (n_samples, n_features) array across
    # library/task combinations (list-of-arrays, or a 3D (n, f, n_classes) array).
    if isinstance(raw_shap_values, list):
        sv = np.array(raw_shap_values[1] if len(raw_shap_values) > 1 else raw_shap_values[0])
    else:
        sv = np.array(raw_shap_values)
        if sv.ndim == 3:
            sv = sv[:, :, -1]

    mean_abs = np.abs(sv).mean(axis=0)
    importance = pd.DataFrame({"mean_abs_shap_value": mean_abs}, index=indep_vars).sort_values("mean_abs_shap_value", ascending=False)

    fig_bar = go.Figure(go.Bar(x=importance["mean_abs_shap_value"], y=importance.index, orientation="h"))
    fig_bar.update_layout(title="Global feature importance (mean |SHAP value|)", xaxis_title="mean |SHAP value|")
    fig_bar.update_yaxes(autorange="reversed")

    order = importance.index.tolist()
    rng = np.random.default_rng(0)
    fig_beeswarm = go.Figure()
    for i, feat in enumerate(order):
        j = indep_vars.index(feat)
        fvals = X_explain[:, j]
        span = fvals.max() - fvals.min()
        norm = (fvals - fvals.min()) / (span + 1e-9)
        jitter = (rng.random(len(sv)) - 0.5) * 0.6
        fig_beeswarm.add_trace(
            go.Scatter(
                x=sv[:, j],
                y=[i + jt for jt in jitter],
                mode="markers",
                marker=dict(color=norm, colorscale="RdBu", size=6, showscale=(i == 0), colorbar=dict(title="Feature value (norm.)")),
                name=feat,
                showlegend=False,
            )
        )
    fig_beeswarm.update_yaxes(tickvals=list(range(len(order))), ticktext=order, autorange="reversed")
    fig_beeswarm.add_vline(x=0, line_dash="dash", line_color="gray")
    fig_beeswarm.update_layout(title="SHAP value distribution per feature (beeswarm)", xaxis_title="SHAP value")

    direction_note = (
        "Positive SHAP value pushes the prediction toward the positive class; negative pushes toward the negative class."
        if task_type == "Classification"
        else "Positive SHAP value pushes the predicted value higher; negative pushes it lower."
    )

    return ModelResult(
        title=f"SHAP Explanation — {method} ({task_type})",
        summary_text=(
            f"shap.TreeExplainer on a {method} model, explaining {len(X_explain)} test-set observations "
            f"(out of {len(X_test)} in the test split). {direction_note}"
        ),
        coef_table=importance,
        stats={"N observations explained": len(X_explain), "N features": len(indep_vars), "N test set": len(X_test)},
        fitted_model=model,
        plots={"Global importance": fig_bar, "Beeswarm": fig_beeswarm},
    )
