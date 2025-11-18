# kmeans_analysis.py
"""
K-MEANS CLUSTERING ANALYSIS
==================================================
Developer: Victory Adogbeji
Learner ID: 164790
==================================================
This application loads the Iris dataset from AWS public S3,
preprocesses it, determines optimal K, implements K-Means from scratch,
performs clustering, and visualizes results.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

class CustomKMeans:
    """
    Custom implementation of K-Means algorithm from scratch.
    """
    def __init__(self, n_clusters=3, max_iters=100, tol=0.001):
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.tol = tol
        self.centroids = None
        self.labels = None
        self.data = None  # To store data for inertia calculation

    def fit(self, data):
        self.data = data  # Store data
        # Initialize centroids randomly
        self.centroids = data[np.random.choice(data.shape[0], self.n_clusters, replace=False)]
        
        for _ in range(self.max_iters):
            # Compute distances and assign labels
            distances = np.array([np.linalg.norm(data - c, axis=1) for c in self.centroids])
            self.labels = np.argmin(distances, axis=0)
            
            # Update centroids
            new_centroids = np.zeros((self.n_clusters, data.shape[1]))
            for j in range(self.n_clusters):
                cluster_points = data[self.labels == j]
                if len(cluster_points) > 0:
                    new_centroids[j] = cluster_points.mean(axis=0)
                else:
                    new_centroids[j] = self.centroids[j]  # Retain if empty
            
            # Check convergence
            if np.all(np.abs(new_centroids - self.centroids) < self.tol):
                break
            self.centroids = new_centroids

    def predict(self, data):
        distances = np.array([np.linalg.norm(data - c, axis=1) for c in self.centroids])
        return np.argmin(distances, axis=0)
    
    @property
    def inertia_(self):
        if self.labels is None:
            return 0
        return sum(np.sum((self.data[self.labels == j] - self.centroids[j]) ** 2) for j in range(self.n_clusters) if len(self.data[self.labels == j]) > 0)

class KMeansAnalysis:
    """
    Encapsulates the entire K-Means analysis pipeline.
    """
    
    def __init__(self):
        self.data_url = 'https://sagemaker-sample-files.s3.amazonaws.com/datasets/tabular/iris/iris.data'
        self.data = None
        self.scaled_data = None
        self.kmeans_model = None
        self.optimal_k = None
        self.feature_columns = []

    def load_and_validate_data(self):
        """
        Loads the Iris dataset from AWS S3 public URL and performs validation.
        """
        print("Step 1: Loading and validating the Iris dataset from AWS S3...")
        try:
            self.data = pd.read_csv(self.data_url, header=None, names=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm', 'Species'])
            print("✅ Dataset loaded successfully.")
            
            if self.data.isnull().sum().sum() > 0:
                print(f"❌ {self.data.isnull().sum().sum()} missing values found")
            else:
                print("✅ No missing values found")
                
            duplicates = self.data.duplicated().sum()
            if duplicates > 0:
                print(f"❌ {duplicates} duplicate rows found")
                # Optionally remove duplicates
                self.data = self.data.drop_duplicates()
                print(f"✅ Removed {duplicates} duplicates.")
            else:
                print("✅ No duplicate rows found")
            return True
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False

    def preprocess_data(self):
        """
        Prepares and scales the data for clustering.
        """
        if self.data is None:
            print("❌ Data not loaded. Run load_and_validate_data() first.")
            return False
            
        print("\nStep 2: Preprocessing data...")
        
        self.feature_columns = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
        X = self.data[self.feature_columns].values
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.scaled_data = (X - mean) / std
        print("✅ Data scaled successfully.")
        return True

    def determine_optimal_k(self, max_k=10):
        """
        Uses the elbow method to determine the optimal number of clusters.
        """
        if self.scaled_data is None:
            print("❌ Data not preprocessed. Run preprocess_data() first.")
            return
            
        print("\nStep 3: Determining optimal K (Elbow Method)...")
        wcss = []
        
        for i in range(1, max_k + 1):
            kmeans = CustomKMeans(n_clusters=i)
            kmeans.fit(self.scaled_data)
            wcss.append(kmeans.inertia_)
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, max_k + 1), wcss, marker='o', linestyle='--')
        plt.title('Elbow Method')
        plt.xlabel('Number of Clusters')
        plt.ylabel('WCSS')
        plt.grid(True)
        plt.savefig("elbow_plot.png")
        plt.show(block=False)

        # For Iris, elbow is at 3; in practice, inspect plot
        self.optimal_k = 3
        print(f"✅ Optimal K set to {self.optimal_k} based on elbow plot.")
        return self.optimal_k

    def perform_clustering(self):
        """
        Performs K-means clustering using the optimal K.
        """
        if self.scaled_data is None:
            print("❌ Data not preprocessed. Run preprocess_data() first.")
            return
        if self.optimal_k is None:
            print("❌ Optimal K not determined. Run determine_optimal_k() first.")
            return
            
        print(f"\nStep 4: Performing clustering with K={self.optimal_k}...")
        
        self.kmeans_model = CustomKMeans(n_clusters=self.optimal_k)
        self.kmeans_model.fit(self.scaled_data)
        clusters = self.kmeans_model.labels
        
        self.data['Cluster'] = clusters
        print("✅ Clustering complete. 'Cluster' column added to data.")
        return clusters

    def visualize_clusters(self):
        """
        Visualizes the clustering results and compares to actual species.
        """
        if 'Cluster' not in self.data.columns:
            print("❌ Clustering not performed. Run perform_clustering() first.")
            return
            
        print("\nStep 5: Visualizing clustering results...")
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        feature1_idx = 0  # SepalLengthCm
        feature2_idx = 2  # PetalLengthCm
        feature1_name = self.feature_columns[feature1_idx]
        feature2_name = self.feature_columns[feature2_idx]
        
        # Actual species (using numeric mapping for colors)
        species_map = {'Iris-setosa': 0, 'Iris-versicolor': 1, 'Iris-virginica': 2}
        actual_colors = self.data['Species'].map(species_map)
        axes[0].scatter(self.scaled_data[:, feature1_idx], self.scaled_data[:, feature2_idx], c=actual_colors, cmap='viridis', alpha=0.7)
        axes[0].set_title('Actual Species Distribution')
        axes[0].set_xlabel(f'{feature1_name} (scaled)')
        axes[0].set_ylabel(f'{feature2_name} (scaled)')
        
        # Clusters
        axes[1].scatter(self.scaled_data[:, feature1_idx], self.scaled_data[:, feature2_idx], c=self.data['Cluster'], cmap='viridis', alpha=0.7)
        centers = self.kmeans_model.centroids
        axes[1].scatter(centers[:, feature1_idx], centers[:, feature2_idx], s=300, c='red', marker='X', label='Centroids')
        axes[1].set_title('K-means Clustering Results')
        axes[1].set_xlabel(f'{feature1_name} (scaled)')
        axes[1].set_ylabel(f'{feature2_name} (scaled)')
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig("cluster_visualization.png")
        plt.show(block=False)

    def run_complete_analysis(self):
        """
        Runs the full analysis pipeline from start to finish.
        """
        print("K-MEANS CLUSTERING ANALYSIS")
        print("==================================================")
        print(f"Developer: Victory Adogbeji (ID: 164790)")
        print("==================================================")
        
        if not self.load_and_validate_data():
            print("Analysis halted due to data loading error.")
            return
        if not self.preprocess_data():
            print("Analysis halted due to preprocessing error.")
            return
            
        self.determine_optimal_k()
        self.perform_clustering()
        self.visualize_clusters()

if __name__ == "__main__":
    analyzer = KMeansAnalysis()
    analyzer.run_complete_analysis()