# kmeans_cell_clustering
A Python application using K-Means clustering to analyse cell features from the Allen Institute for Cell Science dataset.
# K-Means Clustering of Cell Features

## 1. Project Overview
This project uses the K-Means unsupervised machine learning algorithm to group cell data based on selected physical and spatial features. The aim is to identify patterns and similarities within the dataset.

## 2. Dataset
The project uses the Allen Institute for Cell Science cell-feature dataset, obtained through the Registry of Open Data on AWS.

- Total records: 39,200
- Features selected: 6
- Missing values: 0
- Duplicate records: 0

Dataset source: https://registry.opendata.aws/allen-cell-collection/

The CSV file used is `aics_cfe_cell-features_v1.8.csv`.

## 3. Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- PyCharm

## 4. Methodology
The application follows these steps:

1. Load and inspect the dataset.
2. Select six numerical cell features.
3. Standardise the selected features using StandardScaler.
4. Apply K-Means clustering.
5. Compare clustering results using silhouette scores.
6. Use Principal Component Analysis (PCA) to visualise the clusters.

Three clusters were selected for the final model.

## 5. Results
The final model grouped the 39,200 records into three clusters:

- Cluster 0: 19,535 records (49.83%)
- Cluster 1: 12,982 records (33.12%)
- Cluster 2: 6,683 records (17.05%)

The silhouette score for three clusters was 0.3086, compared with 0.2671 for four clusters. This supported selecting three clusters from the options tested.

The results showed differences in cell volume, surface area and spatial proximity measurements. The clusters are exploratory groupings and should not be interpreted as confirmed biological cell types.

## 6. Unit Testing
The application was tested using Python's unittest framework.

Six tests passed, covering:
- Dataset loading
- Feature selection
- Feature standardisation
- K-Means clustering
- Cluster assignment
- Invalid cluster number handling

## 7. Project Files
- `main_backup.py` – Main K-Means application
- `test_main.py` – Unit tests
- `requirements.txt` – Required Python libraries

## 8. How to Run
Install the required libraries:

```bash
pip install -r requirements.txt
```

Place the dataset in a folder named `Data` using the filename `aics_cfe_cell-features_v1.8.csv`.

Run the application:

```bash
python main_backup.py
```

Run the unit tests:

```bash
python -m unittest test_main.py
```

## 9. Conclusion
The project demonstrates how K-Means clustering can be applied to cell-feature data to identify patterns among observations. The results provide an exploratory view of the dataset and demonstrate the practical application of an unsupervised machine learning technique.
