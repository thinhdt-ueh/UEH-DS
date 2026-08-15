"""Supervised machine learning: regression and classification.

Every function trains on a train/test split and reports standard ML
evaluation metrics (not just in-sample fit statistics) plus feature
importance, since that's the point of the ML framing vs. the classical
statistics pages elsewhere in the app.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from core.model_result import ModelResult

CLASSIFIERS = {
    "Logistic Regression": lambda **kw: LogisticRegression(max_iter=1000),
    "Decision Tree": lambda **kw: DecisionTreeClassifier(max_depth=kw.get("max_depth"), random_state=42),
    "Random Forest": lambda **kw: RandomForestClassifier(n_estimators=kw.get("n_estimators", 200), max_depth=kw.get("max_depth"), random_state=42),
    "Gradient Boosting": lambda **kw: GradientBoostingClassifier(
        n_estimators=kw.get("n_estimators", 200), max_depth=kw.get("max_depth", 3), learning_rate=kw.get("learning_rate", 0.1), random_state=42
    ),
    "XGBoost": lambda **kw: XGBClassifier(
        n_estimators=kw.get("n_estimators", 200), max_depth=kw.get("max_depth", 6), learning_rate=kw.get("learning_rate", 0.1),
        random_state=42, verbosity=0,
    ),
    "LightGBM": lambda **kw: LGBMClassifier(
        n_estimators=kw.get("n_estimators", 200), max_depth=kw.get("max_depth") or -1, learning_rate=kw.get("learning_rate", 0.1),
        random_state=42, verbosity=-1,
    ),
    "CatBoost": lambda **kw: CatBoostClassifier(
        iterations=kw.get("n_estimators", 200), depth=kw.get("max_depth") or 6, learning_rate=kw.get("learning_rate", 0.1),
        random_state=42, verbose=False,
    ),
    "SVM": lambda **kw: SVC(kernel=kw.get("kernel", "rbf"), probability=True, random_state=42),
    "KNN": lambda **kw: KNeighborsClassifier(n_neighbors=kw.get("n_neighbors", 5)),
    "Naive Bayes": lambda **kw: GaussianNB(),
    "Neural Network (MLP)": lambda **kw: MLPClassifier(
        hidden_layer_sizes=kw.get("hidden_layer_sizes", (64, 32)), max_iter=kw.get("max_iter", 500), random_state=42
    ),
}

REGRESSORS = {
    "Linear Regression": lambda: LinearRegression(),
    "Ridge": lambda: Ridge(),
    "Lasso": lambda: Lasso(),
    "Gradient Boosting": lambda: GradientBoostingRegressor(random_state=42),
    "XGBoost": lambda: XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, verbosity=0),
    "LightGBM": lambda: LGBMRegressor(n_estimators=200, random_state=42, verbosity=-1),
    "CatBoost": lambda: CatBoostRegressor(iterations=200, random_state=42, verbose=False),
    "Neural Network (MLP)": lambda: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
}


def _reg_scatter(y_true, y_pred, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers", opacity=0.7, name="Predictions"))
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="red"), name="y = x"))
    fig.update_layout(title=title, xaxis_title="Actual", yaxis_title="Predicted")
    return fig


def run_linear_regression(df: pd.DataFrame, dep_var: str, indep_vars: list[str], test_size: float = 0.2, random_state: int = 42) -> ModelResult:
    sub = df[[dep_var] + indep_vars].dropna()
    X = sub[indep_vars].astype(float).values
    y = sub[dep_var].astype(float).values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    importance = pd.DataFrame({"coefficient": model.coef_}, index=indep_vars).sort_values("coefficient", key=abs, ascending=False)

    stats = {
        "Test R2": r2_score(y_test, y_pred),
        "Test MAE": mean_absolute_error(y_test, y_pred),
        "Test RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "Train R2": model.score(X_train, y_train),
        "N train": len(X_train),
        "N test": len(X_test),
    }

    fig_imp = go.Figure(go.Bar(x=importance.index, y=importance["coefficient"]))
    fig_imp.update_layout(title="Feature importance (coefficients)")

    return ModelResult(
        title="Linear Regression (ML)",
        summary_text=f"scikit-learn LinearRegression, {test_size:.0%} held out as test set.",
        coef_table=importance,
        stats=stats,
        fitted_model=model,
        plots={"Actual vs Predicted": _reg_scatter(y_test, y_pred, "Actual vs Predicted (test set)"), "Feature importance": fig_imp},
    )


def run_polynomial_regression(df: pd.DataFrame, dep_var: str, indep_vars: list[str], degree: int = 2, test_size: float = 0.2, random_state: int = 42) -> ModelResult:
    sub = df[[dep_var] + indep_vars].dropna()
    X = sub[indep_vars].astype(float).values
    y = sub[dep_var].astype(float).values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    model = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), StandardScaler(), LinearRegression())
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    poly = model.named_steps["polynomialfeatures"]
    lr = model.named_steps["linearregression"]
    feat_names = poly.get_feature_names_out(indep_vars)
    importance = pd.DataFrame({"coefficient": lr.coef_}, index=feat_names).sort_values("coefficient", key=abs, ascending=False)

    stats = {
        "Test R2": r2_score(y_test, y_pred),
        "Test MAE": mean_absolute_error(y_test, y_pred),
        "Test RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "Degree": degree,
        "N test": len(X_test),
    }

    return ModelResult(
        title=f"Polynomial Regression (degree {degree})",
        summary_text=(
            f"Polynomial features (degree={degree}) + standardization + linear regression. "
            "Coefficients are on standardized polynomial terms — interpret sign/magnitude with care."
        ),
        coef_table=importance,
        stats=stats,
        fitted_model=model,
        plots={"Actual vs Predicted": _reg_scatter(y_test, y_pred, f"Actual vs Predicted — degree {degree} (test set)")},
    )


def run_gradient_boosting_regression(
    df: pd.DataFrame,
    dep_var: str,
    indep_vars: list[str],
    n_estimators: int = 200,
    max_depth: int = 3,
    learning_rate: float = 0.1,
    test_size: float = 0.2,
    random_state: int = 42,
) -> ModelResult:
    sub = df[[dep_var] + indep_vars].dropna()
    X = sub[indep_vars].astype(float).values
    y = sub[dep_var].astype(float).values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    model = GradientBoostingRegressor(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, random_state=random_state)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    importance = pd.DataFrame({"importance": model.feature_importances_}, index=indep_vars).sort_values("importance", ascending=False)
    fig_imp = go.Figure(go.Bar(x=importance.index, y=importance["importance"]))
    fig_imp.update_layout(title="Feature importance")

    stats = {
        "Test R2": r2_score(y_test, y_pred),
        "Test MAE": mean_absolute_error(y_test, y_pred),
        "Test RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "Train R2": model.score(X_train, y_train),
        "N train": len(X_train),
        "N test": len(X_test),
    }

    return ModelResult(
        title="Gradient Boosting Regression",
        summary_text=(
            f"scikit-learn GradientBoostingRegressor (n_estimators={n_estimators}, max_depth={max_depth}, "
            f"learning_rate={learning_rate}), {test_size:.0%} held out as test set."
        ),
        coef_table=importance,
        stats=stats,
        fitted_model=model,
        plots={"Actual vs Predicted": _reg_scatter(y_test, y_pred, "Actual vs Predicted (test set)"), "Feature importance": fig_imp},
    )


def _run_boosted_tree_regressor(df: pd.DataFrame, dep_var: str, indep_vars: list[str], model, title: str, summary_text: str, test_size: float, random_state: int) -> ModelResult:
    sub = df[[dep_var] + indep_vars].dropna()
    X = sub[indep_vars].astype(float).values
    y = sub[dep_var].astype(float).values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    importance = pd.DataFrame({"importance": model.feature_importances_}, index=indep_vars).sort_values("importance", ascending=False)
    fig_imp = go.Figure(go.Bar(x=importance.index, y=importance["importance"]))
    fig_imp.update_layout(title="Feature importance")

    stats = {
        "Test R2": r2_score(y_test, y_pred),
        "Test MAE": mean_absolute_error(y_test, y_pred),
        "Test RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "N train": len(X_train),
        "N test": len(X_test),
    }

    return ModelResult(
        title=title,
        summary_text=summary_text,
        coef_table=importance,
        stats=stats,
        fitted_model=model,
        plots={"Actual vs Predicted": _reg_scatter(y_test, y_pred, "Actual vs Predicted (test set)"), "Feature importance": fig_imp},
    )


def run_xgboost_regression(df: pd.DataFrame, dep_var: str, indep_vars: list[str], n_estimators: int = 200, max_depth: int = 6, learning_rate: float = 0.1, test_size: float = 0.2, random_state: int = 42) -> ModelResult:
    model = XGBRegressor(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, random_state=random_state, verbosity=0)
    return _run_boosted_tree_regressor(
        df, dep_var, indep_vars, model, title="XGBoost Regression",
        summary_text=f"XGBoost (n_estimators={n_estimators}, max_depth={max_depth}, learning_rate={learning_rate}), {test_size:.0%} held out as test set.",
        test_size=test_size, random_state=random_state,
    )


def run_lightgbm_regression(df: pd.DataFrame, dep_var: str, indep_vars: list[str], n_estimators: int = 200, max_depth: int = -1, learning_rate: float = 0.1, test_size: float = 0.2, random_state: int = 42) -> ModelResult:
    model = LGBMRegressor(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, random_state=random_state, verbosity=-1)
    return _run_boosted_tree_regressor(
        df, dep_var, indep_vars, model, title="LightGBM Regression",
        summary_text=f"LightGBM (n_estimators={n_estimators}, max_depth={max_depth}, learning_rate={learning_rate}), {test_size:.0%} held out as test set.",
        test_size=test_size, random_state=random_state,
    )


def run_catboost_regression(df: pd.DataFrame, dep_var: str, indep_vars: list[str], iterations: int = 200, depth: int = 6, learning_rate: float = 0.1, test_size: float = 0.2, random_state: int = 42) -> ModelResult:
    model = CatBoostRegressor(iterations=iterations, depth=depth, learning_rate=learning_rate, random_state=random_state, verbose=False)
    return _run_boosted_tree_regressor(
        df, dep_var, indep_vars, model, title="CatBoost Regression",
        summary_text=f"CatBoost (iterations={iterations}, depth={depth}, learning_rate={learning_rate}), {test_size:.0%} held out as test set.",
        test_size=test_size, random_state=random_state,
    )


def run_mlp_regression(
    df: pd.DataFrame,
    dep_var: str,
    indep_vars: list[str],
    hidden_layer_sizes: tuple[int, ...] = (64, 32),
    max_iter: int = 500,
    test_size: float = 0.2,
    random_state: int = 42,
) -> ModelResult:
    sub = df[[dep_var] + indep_vars].dropna()
    X_raw = sub[indep_vars].astype(float).values
    y = sub[dep_var].astype(float).values

    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    model = MLPRegressor(hidden_layer_sizes=hidden_layer_sizes, max_iter=max_iter, random_state=random_state)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=random_state, n_jobs=1)
    importance = pd.DataFrame({"importance (permutation)": r.importances_mean}, index=indep_vars).sort_values(
        "importance (permutation)", ascending=False
    )
    fig_imp = go.Figure(go.Bar(x=importance.index, y=importance.iloc[:, 0]))
    fig_imp.update_layout(title="Feature importance (permutation)")

    stats = {
        "Test R2": r2_score(y_test, y_pred),
        "Test MAE": mean_absolute_error(y_test, y_pred),
        "Test RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "Train R2": model.score(X_train, y_train),
        "N train": len(X_train),
        "N test": len(X_test),
    }

    return ModelResult(
        title="Neural Network (MLP) Regression",
        summary_text=(
            f"scikit-learn MLPRegressor, hidden layers={hidden_layer_sizes}, max_iter={max_iter}, "
            f"features standardized, {test_size:.0%} held out as test set."
        ),
        coef_table=importance,
        stats=stats,
        fitted_model=model,
        plots={"Actual vs Predicted": _reg_scatter(y_test, y_pred, "Actual vs Predicted (test set)"), "Feature importance": fig_imp},
        warnings=["Feature importance uses permutation importance (MLPs have no native coefficients/feature_importances_)."],
    )


def run_ensemble_regression(
    df: pd.DataFrame,
    dep_var: str,
    indep_vars: list[str],
    base_methods: list[str],
    ensemble_type: str = "Voting",
    test_size: float = 0.2,
    random_state: int = 42,
) -> ModelResult:
    if len(base_methods) < 2:
        raise ValueError("Pick at least 2 base regressors to combine into an ensemble.")

    sub = df[[dep_var] + indep_vars].dropna()
    X_raw = sub[indep_vars].astype(float).values
    y = sub[dep_var].astype(float).values
    X = StandardScaler().fit_transform(X_raw)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    estimators = [(name.replace(" ", "_").replace("(", "").replace(")", ""), REGRESSORS[name]()) for name in base_methods]

    if ensemble_type == "Stacking":
        model = StackingRegressor(estimators=estimators, final_estimator=LinearRegression())
        title = f"Stacking Ensemble ({', '.join(base_methods)})"
        summary = f"scikit-learn StackingRegressor combining [{', '.join(base_methods)}] with a Linear Regression meta-learner."
    else:
        model = VotingRegressor(estimators=estimators)
        title = f"Voting Ensemble ({', '.join(base_methods)})"
        summary = f"scikit-learn VotingRegressor (averaging) combining [{', '.join(base_methods)}]."

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    importance = _feature_importance(model, indep_vars, X_test, y_test)
    plots = {"Actual vs Predicted": _reg_scatter(y_test, y_pred, "Actual vs Predicted (test set)")}
    if importance is not None:
        fig_imp = go.Figure(go.Bar(x=importance.index, y=importance.iloc[:, 0]))
        fig_imp.update_layout(title="Feature importance")
        plots["Feature importance"] = fig_imp

    stats = {
        "Test R2": r2_score(y_test, y_pred),
        "Test MAE": mean_absolute_error(y_test, y_pred),
        "Test RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "N train": len(X_train),
        "N test": len(X_test),
    }

    return ModelResult(
        title=title,
        summary_text=summary,
        coef_table=importance,
        stats=stats,
        fitted_model=model,
        plots=plots,
        warnings=[] if importance is not None else ["Feature importance is not available for this ensemble configuration."],
    )


def _feature_importance(model, feature_names: list[str], X_test, y_test) -> pd.DataFrame | None:
    if hasattr(model, "feature_importances_"):
        return pd.DataFrame({"importance": model.feature_importances_}, index=feature_names).sort_values("importance", ascending=False)
    if hasattr(model, "coef_"):
        coef = np.ravel(model.coef_)
        return pd.DataFrame({"coefficient": coef}, index=feature_names).sort_values("coefficient", key=abs, ascending=False)
    try:
        r = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=1)
        return pd.DataFrame({"importance (permutation)": r.importances_mean}, index=feature_names).sort_values(
            "importance (permutation)", ascending=False
        )
    except Exception:
        return None


def _prepare_classification_data(df: pd.DataFrame, dep_var: str, indep_vars: list[str], test_size: float, random_state: int):
    sub = df[[dep_var] + indep_vars].dropna()
    X_raw = sub[indep_vars].astype(float).values
    y = sub[dep_var]
    classes = sorted(y.unique().tolist())
    is_binary = len(classes) == 2

    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    X_train, X_test, y_train, y_test = train_test_split(X, y.values, test_size=test_size, random_state=random_state, stratify=y.values)
    return X_train, X_test, y_train, y_test, classes, is_binary


def _fit_and_evaluate_classifier(
    model,
    title: str,
    summary_text: str,
    X_train,
    X_test,
    y_train,
    y_test,
    classes: list,
    is_binary: bool,
    feature_names: list[str],
) -> ModelResult:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    average = "binary" if is_binary else "macro"
    pos_label = classes[-1] if is_binary else None
    stats = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average=average, pos_label=pos_label, zero_division=0),
        "Recall": recall_score(y_test, y_pred, average=average, pos_label=pos_label, zero_division=0),
        "F1": f1_score(y_test, y_pred, average=average, pos_label=pos_label, zero_division=0),
        "N train": len(X_train),
        "N test": len(X_test),
    }

    plots = {}
    if is_binary and hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score((y_test == classes[-1]).astype(int), y_proba)
        stats["ROC-AUC"] = auc
        fpr, tpr, _ = roc_curve((y_test == classes[-1]).astype(int), y_proba)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC={auc:.3f})"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Chance"))
        fig_roc.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        plots["ROC Curve"] = fig_roc

    cm = confusion_matrix(y_test, y_pred, labels=classes)
    fig_cm = go.Figure(
        go.Heatmap(z=cm, x=[str(c) for c in classes], y=[str(c) for c in classes], colorscale="Blues", text=cm, texttemplate="%{text}")
    )
    fig_cm.update_layout(title="Confusion Matrix", xaxis_title="Predicted", yaxis_title="Actual")
    plots["Confusion Matrix"] = fig_cm

    importance = _feature_importance(model, feature_names, X_test, y_test)
    if importance is not None:
        fig_imp = go.Figure(go.Bar(x=importance.index, y=importance.iloc[:, 0]))
        fig_imp.update_layout(title="Feature importance")
        plots["Feature importance"] = fig_imp

    warnings = []
    if importance is None:
        warnings.append("Feature importance is not available for this model/configuration.")

    return ModelResult(
        title=title,
        summary_text=summary_text,
        coef_table=importance,
        stats=stats,
        fitted_model=model,
        plots=plots,
        warnings=warnings,
    )


def run_classification(
    df: pd.DataFrame,
    dep_var: str,
    indep_vars: list[str],
    method: str = "Logistic Regression",
    test_size: float = 0.2,
    random_state: int = 42,
    **hyperparams,
) -> ModelResult:
    X_train, X_test, y_train, y_test, classes, is_binary = _prepare_classification_data(df, dep_var, indep_vars, test_size, random_state)
    model = CLASSIFIERS[method](**hyperparams)
    return _fit_and_evaluate_classifier(
        model,
        title=f"{method} (Classification)",
        summary_text=f"scikit-learn {method}, {test_size:.0%} held-out test set, features standardized. Classes: {classes}.",
        X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
        classes=classes, is_binary=is_binary, feature_names=indep_vars,
    )


def run_ensemble_classification(
    df: pd.DataFrame,
    dep_var: str,
    indep_vars: list[str],
    base_methods: list[str],
    ensemble_type: str = "Voting",
    voting: str = "soft",
    test_size: float = 0.2,
    random_state: int = 42,
) -> ModelResult:
    if len(base_methods) < 2:
        raise ValueError("Pick at least 2 base classifiers to combine into an ensemble.")

    X_train, X_test, y_train, y_test, classes, is_binary = _prepare_classification_data(df, dep_var, indep_vars, test_size, random_state)
    estimators = [(name.replace(" ", "_").replace("(", "").replace(")", ""), CLASSIFIERS[name]()) for name in base_methods]

    if ensemble_type == "Stacking":
        model = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(max_iter=1000))
        title = f"Stacking Ensemble ({', '.join(base_methods)})"
        summary = f"scikit-learn StackingClassifier combining [{', '.join(base_methods)}] with a Logistic Regression meta-learner."
    else:
        model = VotingClassifier(estimators=estimators, voting=voting)
        title = f"Voting Ensemble — {voting} ({', '.join(base_methods)})"
        summary = f"scikit-learn VotingClassifier ({voting} voting) combining [{', '.join(base_methods)}]."

    return _fit_and_evaluate_classifier(
        model, title=title, summary_text=summary,
        X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
        classes=classes, is_binary=is_binary, feature_names=indep_vars,
    )
