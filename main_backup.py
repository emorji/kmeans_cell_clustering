
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt


# 1. Define the features for clustering

FEATURES = [
    "Nuclear Volume [fL]",
    "Cellular Volume [fL]",
    "Nuclear Surface Area [um^2]",
    "Cellular Surface Area [um^2]",
    "Radial Proximity [unitless]",
    "Apical Proximity [unitless]"
]


# 2. Load the dataset

def load_data(file_path):
    df = pd.read_csv(file_path)
    return df


# 3. Select features for K-Means clustering

def select_features(df):
    missing_columns = [
        column for column in FEATURES
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}"
        )

    X = df[FEATURES]
    return X


# 4. Standardise the selected features

def scale_features(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled


# 5. Perform K-Means clustering

def perform_clustering(X_scaled, n_clusters=3):
    if len(X_scaled) < n_clusters:
        raise ValueError(
            "Number of clusters cannot exceed the number of records."
        )

    kmeans = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)
    return labels


# 6. Run the complete K-Means application

def main():

    file_path = "Data/aics_cfe_cell-features_v1.8.csv"

    # Load dataset
    df = load_data(file_path)

    print(df.head())

    # Display dataset information
    print("\nDataset Information:")
    print(df.info())

    print("\nDataset Shape:")
    print(df.shape)

    # Check for missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Check for duplicate rows
    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    # Display statistical summary
    print("\nStatistical Summary:")
    print(df.describe())

    # Select features
    X = select_features(df)

    print("\nSelected Features:")
    print(X.head())

    print("\nFeature Shape:")
    print(X.shape)

    # Standardise features
    X_scaled = scale_features(X)

    print("\nScaled Features:")
    print(X_scaled[:5])

    print("\nScaled Data Shape:")
    print(X_scaled.shape)

    # 7. Elbow Method

    wcss = []

    for i in range(1, 11):

        kmeans = KMeans(
            n_clusters=i,
            init="k-means++",
            n_init=10,
            random_state=42
        )

        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)

    # Plot the Elbow Graph
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, 11), wcss, marker="o")

    plt.title("Elbow Method for Optimal Number of Clusters")
    plt.xlabel("Number of Clusters")
    plt.ylabel("WCSS")

    plt.show()

    # 8. Compare Silhouette Scores for K = 3 and K = 4

    for k in [3, 4]:

        kmeans = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=10,
            random_state=42
        )

        labels = kmeans.fit_predict(X_scaled)

        score = silhouette_score(
            X_scaled,
            labels,
            sample_size=3000,
            random_state=42
        )

        print(f"\nSilhouette Score for K = {k}: {score:.4f}")

    # 9. Build the final K-Means model using K = 3

    df["Cluster"] = perform_clustering(X_scaled)

    # Display the first five cluster assignments
    print("\nCluster Assignments:")
    print(df[["CellId", "Cluster"]].head())

    # Count the number of cells in each cluster
    print("\nNumber of Cells in Each Cluster:")
    print(df["Cluster"].value_counts().sort_index())

    # 10. Analyse the average characteristics of each cluster

    cluster_summary = (
        df.groupby("Cluster")[FEATURES].mean().round(2)
    )

    print("\nAverage Feature Values for Each Cluster:")
    print(cluster_summary.to_string())

    # 11. Reduce the six features to two dimensions using PCA

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    # Create a DataFrame for the PCA results
    pca_df = pd.DataFrame(
        X_pca,
        columns=[
            "Principal Component 1",
            "Principal Component 2"
        ]
    )

    pca_df["Cluster"] = df["Cluster"]

    # 12. Plot the three clusters

    plt.figure(figsize=(10, 6))

    for cluster in sorted(pca_df["Cluster"].unique()):

        cluster_data = pca_df[
            pca_df["Cluster"] == cluster
        ]

        plt.scatter(
            cluster_data["Principal Component 1"],
            cluster_data["Principal Component 2"],
            label=f"Cluster {cluster}",
            alpha=0.5,
            s=10
        )

    plt.title("PCA Visualisation of K-Means Clusters")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.grid(True)

    plt.show()

    # 13. Display the percentage of variance explained by PCA

    print("\nPCA Explained Variance Ratio:")
    print(pca.explained_variance_ratio_)

    print(
        "\nTotal Variance Explained:",
        round(sum(pca.explained_variance_ratio_) * 100, 2),
        "%"
    )


# Run the application only when main.py is executed directly

if __name__ == "__main__":
    main()

