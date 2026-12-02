
import unittest
import pandas as pd
import numpy as np

from main_backup import (
    load_data,
    select_features,
    scale_features,
    perform_clustering
)


class TestKMeansApplication(unittest.TestCase):

    # Test 1: Dataset loading
    def test_dataset_loading(self):
        df = load_data("Data/aics_cfe_cell-features_v1.8.csv")

        self.assertIsNotNone(df)
        self.assertEqual(len(df), 39200)

    # Test 2: Feature selection
    def test_feature_selection(self):
        df = load_data("Data/aics_cfe_cell-features_v1.8.csv")
        X = select_features(df)

        self.assertEqual(X.shape, (39200, 6))

    # Test 3: Feature standardisation
    def test_feature_standardisation(self):
        sample = pd.DataFrame({
            "A": [10, 20, 30],
            "B": [100, 200, 300]
        })

        X_scaled = scale_features(sample)

        self.assertEqual(X_scaled.shape, (3, 2))
        self.assertTrue(np.isfinite(X_scaled).all())

    # Test 4: K-Means clustering
    def test_kmeans_clustering(self):
        sample = np.array([
            [1, 2], [2, 3], [1, 3],
            [8, 9], [9, 8], [8, 8]
        ])

        labels = perform_clustering(sample, n_clusters=2)

        self.assertEqual(len(labels), 6)
        self.assertEqual(len(set(labels)), 2)

    # Test 5: Cluster labels are valid
    def test_cluster_assignment(self):
        sample = np.array([
            [1, 2], [2, 3], [1, 3],
            [8, 9], [9, 8], [8, 8]
        ])

        labels = perform_clustering(sample, n_clusters=3)

        self.assertTrue(set(labels).issubset({0, 1, 2}))

    # Test 6: Invalid number of clusters
    def test_invalid_cluster_number(self):
        sample = np.array([[1, 2], [3, 4]])

        with self.assertRaises(ValueError):
            perform_clustering(sample, n_clusters=3)


if __name__ == "__main__":
    unittest.main()

