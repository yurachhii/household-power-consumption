"""Scaling, K-Means, DBSCAN and their comparison."""
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from data_prep import FEATURES


def sample_and_scale(df, size=20_000, seed=42):
    """Scale all rows, then return the same random sample as raw and scaled data."""
    scaled = StandardScaler().fit_transform(df[FEATURES])
    picked = pd.Series(range(len(df))).sample(min(size, len(df)), random_state=seed).to_numpy()
    return df.iloc[picked].copy(), scaled[picked]


def evaluate_k(X, k_values=range(2, 9)):
    """Inertia and silhouette for each k."""
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        rows.append({"k": k, "inertia": model.inertia_, "silhouette": silhouette_score(X, model.labels_)})
    return pd.DataFrame(rows)


def run_kmeans(X, k):
    return KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)


def run_dbscan(X, eps=3.0, min_samples=30):
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)


def compare_models(X, kmeans_labels, dbscan_labels):
    """Score both models on all points and on the points DBSCAN did not mark as noise."""
    kept = dbscan_labels != -1
    rows = []
    for name, labels in [("K-Means", kmeans_labels), ("DBSCAN", dbscan_labels)]:
        clusters = len(set(labels) - {-1})
        rows.append({
            "model": name,
            "clusters": clusters,
            "noise_%": round(100 * (labels == -1).mean(), 2),
            "silhouette_same_points": round(silhouette_score(X[kept], labels[kept]), 3),
        })
    return pd.DataFrame(rows)


def profile_clusters(sample, labels):
    """Average original (unscaled) values and size of each cluster."""
    profile = sample[FEATURES].groupby(labels).mean()
    profile.insert(0, "size", pd.Series(labels).value_counts().sort_index().to_numpy())
    return profile.rename_axis("cluster")
