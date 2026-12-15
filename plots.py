"""All figures, saved as PNG files."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

OUT = Path("results")


def save(name):
    OUT.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=120)
    plt.close()


def plot_consumption_by_time(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    groups = [("Hour", df.index.hour), ("Month", df.index.month), ("Weekday (0 = Mon)", df.index.dayofweek)]
    for ax, (title, key) in zip(axes, groups):
        df["Global_active_power"].groupby(key).mean().plot(kind="bar", ax=ax, title=title, xlabel="")
    axes[0].set_ylabel("Average kW")
    save("consumption_by_time.png")


def plot_k_selection(scores):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, column in zip(axes, ["inertia", "silhouette"]):
        ax.plot(scores["k"], scores[column], marker="o")
        ax.set(title=column.title(), xlabel="k")
    save("k_selection.png")


def plot_clusters(X, labels, title, filename):
    points = PCA(n_components=2).fit_transform(X)
    plt.figure(figsize=(8, 5))
    scatter = plt.scatter(points[:, 0], points[:, 1], c=labels, cmap="viridis", s=4)
    plt.legend(*scatter.legend_elements(), title="Cluster")
    plt.title(title)
    save(filename)
