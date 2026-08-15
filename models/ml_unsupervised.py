"""Unsupervised learning: clustering, dimensionality reduction, topic
modeling, association rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import umap
from mlxtend.frequent_patterns import apriori, association_rules
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA, LatentDirichletAllocation
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from core.model_result import ModelResult


def _pca_2d_scatter(X_scaled: np.ndarray, labels: np.ndarray, title: str) -> go.Figure:
    proj = PCA(n_components=2, random_state=42).fit_transform(X_scaled) if X_scaled.shape[1] > 2 else X_scaled
    fig = go.Figure()
    for lab in sorted(set(labels)):
        mask = labels == lab
        fig.add_trace(go.Scatter(x=proj[mask, 0], y=proj[mask, 1], mode="markers", name=str(lab), opacity=0.75))
    fig.update_layout(title=title, xaxis_title="PC1 (or dim 1)", yaxis_title="PC2 (or dim 2)")
    return fig


def run_kmeans(df: pd.DataFrame, features: list[str], k: int = 3, random_state: int = 42) -> ModelResult:
    sub = df[features].dropna()
    X = StandardScaler().fit_transform(sub.values)
    model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = model.fit_predict(X)

    sil = silhouette_score(X, labels) if k > 1 and len(set(labels)) > 1 else float("nan")
    sizes = pd.Series(labels).value_counts().sort_index()
    sizes_table = pd.DataFrame({"cluster": sizes.index, "n_points": sizes.values}).set_index("cluster")

    centers = pd.DataFrame(model.cluster_centers_, columns=features)
    centers.index.name = "cluster"

    return ModelResult(
        title=f"K-Means (k={k})",
        summary_text="scikit-learn KMeans on standardized features. Cluster centers are in standardized units.",
        coef_table=centers,
        extra_tables={"Cluster sizes": sizes_table},
        stats={"Inertia": float(model.inertia_), "Silhouette score": float(sil), "N points": len(sub)},
        fitted_model=model,
        plots={"Clusters (PCA-projected)": _pca_2d_scatter(X, labels, f"K-Means clusters (k={k})")},
    )


def run_hierarchical(df: pd.DataFrame, features: list[str], k: int = 3, linkage_method: str = "ward") -> ModelResult:
    sub = df[features].dropna()
    X = StandardScaler().fit_transform(sub.values)
    model = AgglomerativeClustering(n_clusters=k, linkage=linkage_method)
    labels = model.fit_predict(X)
    sil = silhouette_score(X, labels) if len(set(labels)) > 1 else float("nan")

    Z = linkage(X, method=linkage_method)
    dendro = dendrogram(Z, no_plot=True, truncate_mode="lastp", p=min(30, len(X)))

    fig_dendro = go.Figure()
    for xs, ys in zip(dendro["icoord"], dendro["dcoord"]):
        fig_dendro.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#0B5FFF"), showlegend=False))
    fig_dendro.update_layout(title="Dendrogram (truncated)", xaxis_title="Sample / cluster index", yaxis_title="Distance")

    sizes = pd.Series(labels).value_counts().sort_index()
    sizes_table = pd.DataFrame({"cluster": sizes.index, "n_points": sizes.values}).set_index("cluster")

    return ModelResult(
        title=f"Hierarchical Clustering (k={k}, linkage={linkage_method})",
        summary_text="scikit-learn AgglomerativeClustering on standardized features.",
        extra_tables={"Cluster sizes": sizes_table},
        stats={"Silhouette score": float(sil), "N points": len(sub)},
        fitted_model=model,
        plots={"Dendrogram": fig_dendro, "Clusters (PCA-projected)": _pca_2d_scatter(X, labels, "Hierarchical clusters")},
    )


def run_dbscan(df: pd.DataFrame, features: list[str], eps: float = 0.5, min_samples: int = 5) -> ModelResult:
    sub = df[features].dropna()
    X = StandardScaler().fit_transform(sub.values)
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)

    n_clusters = len({l for l in labels if l != -1})
    n_noise = int(np.sum(labels == -1))
    sil = silhouette_score(X, labels) if n_clusters > 1 else float("nan")

    sizes = pd.Series(labels).value_counts().sort_index()
    sizes_table = pd.DataFrame({"cluster (-1 = noise)": sizes.index, "n_points": sizes.values}).set_index("cluster (-1 = noise)")

    return ModelResult(
        title=f"DBSCAN (eps={eps}, min_samples={min_samples})",
        summary_text="scikit-learn DBSCAN on standardized features. Label -1 denotes noise/outlier points.",
        extra_tables={"Cluster sizes": sizes_table},
        stats={"N clusters found": n_clusters, "N noise points": n_noise, "Silhouette score": float(sil), "N points": len(sub)},
        fitted_model=model,
        plots={"Clusters (PCA-projected)": _pca_2d_scatter(X, labels, "DBSCAN clusters (noise = -1)")},
    )


def run_gmm(df: pd.DataFrame, features: list[str], k: int = 3, covariance_type: str = "full", random_state: int = 42) -> ModelResult:
    """Gaussian Mixture Model — 'soft' probabilistic clustering: each point
    gets a probability of belonging to each cluster, rather than the hard
    single-cluster assignment K-Means gives."""
    sub = df[features].dropna()
    X = StandardScaler().fit_transform(sub.values)
    model = GaussianMixture(n_components=k, covariance_type=covariance_type, random_state=random_state)
    model.fit(X)
    labels = model.predict(X)
    probs = model.predict_proba(X)

    sil = silhouette_score(X, labels) if k > 1 and len(set(labels)) > 1 else float("nan")
    sizes = pd.Series(labels).value_counts().sort_index()
    sizes_table = pd.DataFrame({"cluster": sizes.index, "n_points": sizes.values}).set_index("cluster")

    means = pd.DataFrame(model.means_, columns=features)
    means.index.name = "cluster"

    avg_confidence = float(probs.max(axis=1).mean())
    prob_table = pd.DataFrame(probs, columns=[f"P(cluster {k})" for k in range(k)]).head(50)

    return ModelResult(
        title=f"Gaussian Mixture Model (k={k}, covariance={covariance_type})",
        summary_text=(
            "scikit-learn GaussianMixture on standardized features — soft/probabilistic clustering. "
            "Cluster means are in standardized units."
        ),
        coef_table=means,
        extra_tables={"Cluster sizes": sizes_table, "Cluster membership probabilities (sample)": prob_table},
        stats={
            "Silhouette score": float(sil),
            "Avg. assignment confidence": avg_confidence,
            "BIC": float(model.bic(X)),
            "AIC": float(model.aic(X)),
            "N points": len(sub),
        },
        fitted_model=model,
        plots={"Clusters (PCA-projected)": _pca_2d_scatter(X, labels, f"GMM clusters (k={k})")},
    )


def run_anomaly_detection(
    df: pd.DataFrame,
    features: list[str],
    method: str = "Isolation Forest",
    contamination: float = 0.05,
    random_state: int = 42,
) -> ModelResult:
    sub = df[features].dropna()
    X = StandardScaler().fit_transform(sub.values)

    if method == "Isolation Forest":
        model = IsolationForest(contamination=contamination, random_state=random_state)
    else:
        model = OneClassSVM(nu=contamination, kernel="rbf")

    labels = model.fit_predict(X)  # 1 = normal, -1 = anomaly
    is_anomaly = labels == -1
    scores = model.decision_function(X)  # higher = more normal

    result_table = sub.copy()
    result_table["anomaly_score"] = scores
    result_table["is_anomaly"] = is_anomaly
    result_table = result_table.sort_values("anomaly_score").head(50)

    fig = go.Figure()
    proj = PCA(n_components=2, random_state=42).fit_transform(X) if X.shape[1] > 2 else X
    fig.add_trace(go.Scatter(x=proj[~is_anomaly, 0], y=proj[~is_anomaly, 1], mode="markers", name="Normal", opacity=0.6))
    fig.add_trace(go.Scatter(x=proj[is_anomaly, 0], y=proj[is_anomaly, 1], mode="markers", name="Anomaly", marker=dict(color="red", size=9, symbol="x")))
    fig.update_layout(title=f"{method} — anomalies flagged (PCA-projected)", xaxis_title="PC1 (or dim 1)", yaxis_title="PC2 (or dim 2)")

    fig_hist = go.Figure(go.Histogram(x=scores, nbinsx=40))
    fig_hist.update_layout(title="Anomaly score distribution (lower = more anomalous)")

    return ModelResult(
        title=f"Anomaly Detection — {method}",
        summary_text=(
            f"scikit-learn {method} on standardized features, contamination (expected anomaly fraction) = {contamination}. "
            "Points flagged as anomalies are the most unusual relative to the rest of the data — investigate before "
            "assuming they are errors."
        ),
        extra_tables={"Most anomalous points (sample)": result_table},
        stats={
            "N anomalies flagged": int(is_anomaly.sum()),
            "N points": len(sub),
            "Anomaly rate": float(is_anomaly.mean()),
        },
        fitted_model=model,
        plots={"Anomalies (PCA-projected)": fig, "Score distribution": fig_hist},
    )


def run_pca(df: pd.DataFrame, features: list[str], n_components: int = 2) -> ModelResult:
    sub = df[features].dropna()
    X = StandardScaler().fit_transform(sub.values)
    n_components = min(n_components, X.shape[1])
    model = PCA(n_components=n_components, random_state=42)
    proj = model.fit_transform(X)

    var_table = pd.DataFrame(
        {
            "explained_variance_ratio": model.explained_variance_ratio_,
            "cumulative": np.cumsum(model.explained_variance_ratio_),
        },
        index=[f"PC{i+1}" for i in range(n_components)],
    )
    loadings = pd.DataFrame(model.components_.T, index=features, columns=[f"PC{i+1}" for i in range(n_components)])

    fig_var = go.Figure(go.Bar(x=var_table.index, y=var_table["explained_variance_ratio"]))
    fig_var.update_layout(title="Explained variance ratio by component")

    plots = {"Explained variance": fig_var}
    if n_components >= 2:
        fig_scatter = go.Figure(go.Scatter(x=proj[:, 0], y=proj[:, 1], mode="markers", opacity=0.7))
        fig_scatter.update_layout(title="PCA projection (PC1 vs PC2)", xaxis_title="PC1", yaxis_title="PC2")
        plots["PCA projection"] = fig_scatter

    return ModelResult(
        title=f"PCA ({n_components} components)",
        summary_text="Principal Component Analysis on standardized features.",
        coef_table=loadings,
        extra_tables={"Explained variance": var_table},
        stats={"Total variance explained": float(var_table["cumulative"].iloc[-1]), "N points": len(sub)},
        fitted_model=model,
        plots=plots,
    )


def run_tsne(df: pd.DataFrame, features: list[str], n_components: int = 2, perplexity: float = 30.0, color_by: str | None = None) -> ModelResult:
    sub_cols = features + ([color_by] if color_by and color_by not in features else [])
    sub = df[sub_cols].dropna()
    X = StandardScaler().fit_transform(sub[features].values)
    perplexity = min(perplexity, max(5, (len(X) - 1) // 3))
    model = TSNE(n_components=n_components, perplexity=perplexity, random_state=42, init="pca")
    proj = model.fit_transform(X)

    fig = go.Figure()
    if color_by:
        groups = sub[color_by]
        for g in sorted(groups.unique(), key=str):
            mask = (groups == g).values
            fig.add_trace(go.Scatter(x=proj[mask, 0], y=proj[mask, 1], mode="markers", name=str(g), opacity=0.75))
    else:
        fig.add_trace(go.Scatter(x=proj[:, 0], y=proj[:, 1], mode="markers", opacity=0.75))
    fig.update_layout(title=f"t-SNE projection (perplexity={perplexity:.0f})", xaxis_title="Dim 1", yaxis_title="Dim 2")

    return ModelResult(
        title="t-SNE",
        summary_text=(
            f"scikit-learn TSNE, perplexity={perplexity:.0f}. t-SNE is for visualization only — "
            "distances between clusters are not directly interpretable."
        ),
        stats={"N points": len(sub), "Perplexity used": float(perplexity)},
        fitted_model=model,
        plots={"t-SNE projection": fig},
    )


def run_umap(
    df: pd.DataFrame,
    features: list[str],
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    color_by: str | None = None,
) -> ModelResult:
    sub_cols = features + ([color_by] if color_by and color_by not in features else [])
    sub = df[sub_cols].dropna()
    X = StandardScaler().fit_transform(sub[features].values)
    n_neighbors = min(n_neighbors, len(X) - 1)

    model = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
    proj = model.fit_transform(X)

    fig = go.Figure()
    if color_by:
        groups = sub[color_by]
        for g in sorted(groups.unique(), key=str):
            mask = (groups == g).values
            fig.add_trace(go.Scatter(x=proj[mask, 0], y=proj[mask, 1], mode="markers", name=str(g), opacity=0.75))
    else:
        fig.add_trace(go.Scatter(x=proj[:, 0], y=proj[:, 1], mode="markers", opacity=0.75))
    fig.update_layout(title=f"UMAP projection (n_neighbors={n_neighbors}, min_dist={min_dist})", xaxis_title="Dim 1", yaxis_title="Dim 2")

    return ModelResult(
        title="UMAP",
        summary_text=(
            f"umap-learn UMAP, n_neighbors={n_neighbors}, min_dist={min_dist}. Unlike PCA, UMAP is a "
            "non-linear projection for visualization — global distances between well-separated clusters "
            "are more meaningful than in t-SNE, but still approximate."
        ),
        stats={"N points": len(sub), "n_neighbors used": n_neighbors},
        fitted_model=model,
        plots={"UMAP projection": fig},
    )


def _umass_coherence_for_topic(dtm_bin, word_indices: np.ndarray, eps: float = 1.0) -> float:
    """UMass coherence for one topic's top words, computed from document
    co-occurrence in the corpus (Mimno et al. 2011). Values are typically
    negative; closer to 0 means the topic's top words co-occur more often
    across documents (more coherent)."""
    sub = dtm_bin[:, word_indices]
    doc_freq = np.asarray(sub.sum(axis=0)).flatten()
    co = (sub.T @ sub).toarray()
    n = len(word_indices)
    total, count = 0.0, 0
    for i in range(1, n):
        for j in range(i):
            total += np.log((co[i, j] + eps) / max(doc_freq[j], 1))
            count += 1
    return total / count if count else float("nan")


def _umass_coherence_per_topic(dtm, components: np.ndarray, top_n: int = 10) -> list[float]:
    dtm_bin = (dtm > 0).astype(np.int32)
    scores = []
    for topic_weights in components:
        top_idx = np.argsort(topic_weights)[::-1][:top_n]
        scores.append(_umass_coherence_for_topic(dtm_bin, top_idx))
    return scores


def run_lda_topics(df: pd.DataFrame, text_col: str, n_topics: int = 4, n_top_words: int = 10, max_features: int = 2000) -> ModelResult:
    docs = df[text_col].dropna().astype(str)
    vectorizer = CountVectorizer(max_features=max_features, stop_words="english", min_df=1)
    try:
        dtm = vectorizer.fit_transform(docs)
    except ValueError as e:
        raise ValueError(
            f"Could not build a vocabulary from column '{text_col}': {e}. "
            "Make sure you picked a column of free-text sentences/paragraphs, not IDs or codes."
        ) from e
    if dtm.shape[1] < n_topics:
        raise ValueError(
            f"Only {dtm.shape[1]} distinct word(s) found in column '{text_col}' — not enough to fit "
            f"{n_topics} topics. Pick a column with longer free-text content, or reduce the number of topics."
        )
    vocab = np.array(vectorizer.get_feature_names_out())

    model = LatentDirichletAllocation(n_components=n_topics, random_state=42, learning_method="batch")
    doc_topic = model.fit_transform(dtm)

    coherence_per_topic = _umass_coherence_per_topic(dtm, model.components_, top_n=n_top_words)

    topic_rows = []
    for k in range(n_topics):
        top_idx = np.argsort(model.components_[k])[::-1][:n_top_words]
        topic_rows.append({"topic": k, "top_words": ", ".join(vocab[top_idx]), "umass_coherence": coherence_per_topic[k]})
    topics_table = pd.DataFrame(topic_rows).set_index("topic")
    avg_coherence = float(np.mean(coherence_per_topic))

    dominant_topic = doc_topic.argmax(axis=1)
    doc_table = pd.DataFrame({"document_index": docs.index, "dominant_topic": dominant_topic}, index=docs.index)
    topic_probs = pd.DataFrame(doc_topic, index=docs.index, columns=[f"topic_{k}_prob" for k in range(n_topics)])
    doc_table = pd.concat([doc_table, topic_probs], axis=1)

    fig = go.Figure(go.Bar(x=[f"Topic {k}" for k in range(n_topics)], y=pd.Series(dominant_topic).value_counts().sort_index().reindex(range(n_topics), fill_value=0).values))
    fig.update_layout(title="Documents per dominant topic")

    return ModelResult(
        title=f"LDA Topic Modeling ({n_topics} topics)",
        summary_text=(
            f"scikit-learn LatentDirichletAllocation on {dtm.shape[0]} documents, vocabulary size {len(vocab)}. "
            f"Perplexity: {model.perplexity(dtm):.1f} (lower is better, only comparable across models fit on the same data). "
            f"Average UMass coherence: {avg_coherence:.4f} (closer to 0 / less negative is better — see the "
            "'Find optimal number of topics' tab to compare across different topic counts)."
        ),
        extra_tables={"Top words per topic": topics_table, "Document-topic assignments (sample)": doc_table.head(50)},
        stats={
            "N documents": dtm.shape[0],
            "Vocabulary size": len(vocab),
            "Perplexity": float(model.perplexity(dtm)),
            "UMass coherence (avg)": avg_coherence,
        },
        fitted_model=model,
        plots={"Documents per topic": fig},
    )


def run_lda_topic_search(
    df: pd.DataFrame,
    text_col: str,
    min_topics: int = 2,
    max_topics: int = 10,
    n_top_words: int = 10,
    max_features: int = 2000,
) -> ModelResult:
    """Fits LDA once per candidate topic count and compares UMass coherence,
    to help pick the number of topics — the LDA equivalent of an elbow-plot
    search, since scikit-learn's LDA has no built-in coherence metric."""
    docs = df[text_col].dropna().astype(str)
    vectorizer = CountVectorizer(max_features=max_features, stop_words="english", min_df=1)
    try:
        dtm = vectorizer.fit_transform(docs)
    except ValueError as e:
        raise ValueError(
            f"Could not build a vocabulary from column '{text_col}': {e}. "
            "Make sure you picked a column of free-text sentences/paragraphs, not IDs or codes."
        ) from e

    max_topics = min(max_topics, dtm.shape[1])
    if min_topics > max_topics:
        raise ValueError(
            f"Only {dtm.shape[1]} distinct word(s) found in column '{text_col}' — not enough vocabulary "
            f"to test topic counts starting at {min_topics}."
        )

    rows = []
    for k in range(min_topics, max_topics + 1):
        model = LatentDirichletAllocation(n_components=k, random_state=42, learning_method="batch")
        model.fit(dtm)
        coherence = float(np.mean(_umass_coherence_per_topic(dtm, model.components_, top_n=n_top_words)))
        rows.append({"n_topics": k, "umass_coherence": coherence, "perplexity": model.perplexity(dtm)})

    table = pd.DataFrame(rows).set_index("n_topics")
    best_k = int(table["umass_coherence"].idxmax())
    best_score = float(table.loc[best_k, "umass_coherence"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=table.index, y=table["umass_coherence"], mode="lines+markers", name="UMass coherence"))
    fig.add_vline(x=best_k, line_dash="dash", line_color="red", annotation_text=f"Best: k={best_k}")
    fig.update_layout(
        title="UMass coherence vs number of topics",
        xaxis_title="Number of topics",
        yaxis_title="UMass coherence (closer to 0 is better)",
    )

    fig_perp = go.Figure(go.Scatter(x=table.index, y=table["perplexity"], mode="lines+markers", line=dict(color="orange")))
    fig_perp.update_layout(title="Perplexity vs number of topics (lower is better)", xaxis_title="Number of topics", yaxis_title="Perplexity")

    return ModelResult(
        title="LDA — Optimal Number of Topics",
        summary_text=(
            f"Tested n_topics from {min_topics} to {max_topics} on {dtm.shape[0]} documents. "
            f"Best by UMass coherence: k={best_k} (coherence={best_score:.4f})."
        ),
        coef_table=table,
        stats={"Best n_topics (by coherence)": best_k, "Best UMass coherence": best_score, "N documents": dtm.shape[0]},
        fitted_model=None,
        plots={"Coherence vs #topics": fig, "Perplexity vs #topics": fig_perp},
    )


def run_apriori(
    df: pd.DataFrame,
    transaction_col: str,
    item_col: str,
    min_support: float = 0.05,
    min_confidence: float = 0.3,
    max_rules: int = 100,
) -> ModelResult:
    sub = df[[transaction_col, item_col]].dropna()
    basket = pd.crosstab(sub[transaction_col], sub[item_col]) > 0

    frequent = apriori(basket, min_support=min_support, use_colnames=True)
    if frequent.empty:
        raise ValueError("No frequent itemsets found at this minimum support — try lowering it.")

    rules = association_rules(frequent, metric="confidence", min_threshold=min_confidence)
    if rules.empty:
        raise ValueError("No association rules found at this minimum confidence — try lowering it.")

    rules = rules.sort_values("lift", ascending=False).head(max_rules)
    rules_display = rules.copy()
    rules_display["antecedents"] = rules_display["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    rules_display["consequents"] = rules_display["consequents"].apply(lambda s: ", ".join(sorted(s)))
    rules_display = rules_display[["antecedents", "consequents", "support", "confidence", "lift"]]

    fig = go.Figure(go.Scatter(x=rules["support"], y=rules["confidence"], mode="markers", marker=dict(size=rules["lift"] * 4, color=rules["lift"], colorscale="Blues", showscale=True)))
    fig.update_layout(title="Rules: support vs confidence (bubble size/color = lift)", xaxis_title="Support", yaxis_title="Confidence")

    return ModelResult(
        title="Apriori — Association Rules",
        summary_text=(
            f"{len(frequent)} frequent itemsets, {len(rules)} rules shown (min_support={min_support}, "
            f"min_confidence={min_confidence}), sorted by lift."
        ),
        coef_table=rules_display.reset_index(drop=True),
        stats={"N frequent itemsets": len(frequent), "N rules": len(rules), "N transactions": basket.shape[0], "N items": basket.shape[1]},
        fitted_model=None,
        plots={"Support vs Confidence": fig},
    )
