import clustering as cl
import plots
from data_prep import add_features, clean_data, load_data

DATA_PATH = "data/household_power_consumption.txt"

def main():
    df = add_features(clean_data(load_data(DATA_PATH)))
    print(f"Clean rows: {len(df):,}")
    plots.plot_consumption_by_time(df)

    sample, X = cl.sample_and_scale(df)
    scores = cl.evaluate_k(X)
    print(scores.round(3).to_string(index=False))
    plots.plot_k_selection(scores)

    best_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
    kmeans_labels = cl.run_kmeans(X, best_k)
    dbscan_labels = cl.run_dbscan(X)

    comparison = cl.compare_models(X, kmeans_labels, dbscan_labels)
    print(comparison.to_string(index=False))
    plots.OUT.mkdir(exist_ok=True)
    comparison.to_csv(plots.OUT / "comparison.csv", index=False)

    for name, labels in [("kmeans", kmeans_labels), ("dbscan", dbscan_labels)]:
        profile = cl.profile_clusters(sample, labels)
        profile.to_csv(plots.OUT / f"{name}_profile.csv")
        print(f"\n{name}\n{profile.round(2).T.to_string()}")
        plots.plot_clusters(X, labels, f"{name} clusters (PCA view)", f"{name}_clusters.png")


if __name__ == "__main__":
    main()
