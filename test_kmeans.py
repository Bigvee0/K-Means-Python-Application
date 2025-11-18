# test_kmeans.py
"""
Unit Tests for K-Means Clustering Analysis
Author: Victory Adogbeji
Learner ID: 164790
Date: November 17, 2025
"""

import unittest
import pandas as pd
import numpy as np
from unittest.mock import patch
import sys

# Import the classes to be tested (assume in same directory)
try:
    from kmeans_analysis import KMeansAnalysis, CustomKMeans
    IMPORT_SUCCESS = True
except ImportError as e:
    print(f"--- FAILED TO IMPORT ---")
    print(f"Error: {e}")
    IMPORT_SUCCESS = False

class TestKMeansAnalysis(unittest.TestCase):
    """Test cases for the KMeansAnalysis and CustomKMeans classes"""
    
    def setUp(self):
        """Set up test fixtures before each test method"""
        if IMPORT_SUCCESS:
            self.analyzer = KMeansAnalysis()
        
        # Create mock data for testing (synthetic Iris-like)
        np.random.seed(42)
        self.mock_data = pd.DataFrame({
            'SepalLengthCm': np.random.normal(5.8, 0.8, 100),
            'SepalWidthCm': np.random.normal(3.0, 0.4, 100),
            'PetalLengthCm': np.random.normal(3.7, 1.7, 100),
            'PetalWidthCm': np.random.normal(1.2, 0.7, 100),
            'Species': ['Iris-setosa'] * 33 + ['Iris-versicolor'] * 33 + ['Iris-virginica'] * 34
        })

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    def test_00_import_success(self):
        """Test that the main classes can be imported"""
        self.assertTrue(IMPORT_SUCCESS, "Failed to import classes")

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    def test_01_initialization(self):
        """Test that KMeansAnalysis initializes correctly"""
        self.assertIsNone(self.analyzer.data)
        self.assertIsNone(self.analyzer.scaled_data)
        self.assertIsNone(self.analyzer.kmeans_model)
        self.assertIsNone(self.analyzer.optimal_k)

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    @patch('pandas.read_csv')
    def test_02_data_loading_success(self, mock_read_csv):
        """Test data loading functionality with mock"""
        mock_read_csv.return_value = self.mock_data.copy()
        self.analyzer.data_url = 'dummy_url'  # Mock URL
        result = self.analyzer.load_and_validate_data()
        self.assertTrue(result)
        self.assertIsNotNone(self.analyzer.data)
        pd.testing.assert_frame_equal(self.analyzer.data, self.mock_data)
        # Check validation (no missing, no duplicates in mock)
        self.assertEqual(self.mock_data.isnull().sum().sum(), 0)
        self.assertEqual(self.mock_data.duplicated().sum(), 0)

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    def test_03_preprocess_data(self):
        """Test data preprocessing functionality"""
        self.analyzer.data = self.mock_data.copy()
        
        result = self.analyzer.preprocess_data()
        self.assertTrue(result)
        self.assertIsNotNone(self.analyzer.scaled_data)
        self.assertEqual(self.analyzer.scaled_data.shape, (100, 4))
        self.assertEqual(len(self.analyzer.feature_columns), 4)

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    def test_04_custom_kmeans(self):
        """Test CustomKMeans implementation"""
        data = np.array([[1, 2], [1, 4], [1, 0], [10, 2], [10, 4], [10, 0]])
        kmeans = CustomKMeans(n_clusters=2)
        kmeans.fit(data)
        self.assertEqual(kmeans.centroids.shape, (2, 2))
        self.assertEqual(len(kmeans.labels), 6)
        self.assertGreater(kmeans.inertia_, 0)

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    def test_05_optimal_k_determination(self):
        """Test optimal k determination"""
        self.analyzer.data = self.mock_data.copy()
        self.analyzer.preprocess_data()
        
        optimal_k = self.analyzer.determine_optimal_k(max_k=5)
        self.assertEqual(optimal_k, 3)
        self.assertEqual(self.analyzer.optimal_k, 3)

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    def test_06_clustering_execution(self):
        """Test K-Means clustering execution"""
        self.analyzer.data = self.mock_data.copy()
        self.analyzer.preprocess_data()
        self.analyzer.optimal_k = 3
        
        cluster_labels = self.analyzer.perform_clustering()
        
        self.assertIsNotNone(cluster_labels)
        self.assertIsNotNone(self.analyzer.kmeans_model)
        self.assertIn('Cluster', self.analyzer.data.columns)
        self.assertEqual(len(self.analyzer.data['Cluster'].unique()), 3)

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    def test_07_complete_workflow(self):
        """Test complete analysis workflow (smoke test)"""
        self.analyzer.data = self.mock_data.copy()  # Mock data load
        try:
            self.analyzer.preprocess_data()
            self.analyzer.determine_optimal_k()
            self.analyzer.perform_clustering()
            self.analyzer.visualize_clusters()
            self.assertIsNotNone(self.analyzer.data)
            self.assertIsNotNone(self.analyzer.scaled_data)
            self.assertIsNotNone(self.analyzer.kmeans_model)
            self.assertIsNotNone(self.analyzer.optimal_k)
            self.assertIn('Cluster', self.analyzer.data.columns)
        except Exception as e:
            self.fail(f"Complete workflow failed: {e}")

if __name__ == '__main__':
    if not IMPORT_SUCCESS:
        print("\nCannot run tests. Fix import error first.")
        sys.exit(1)
        
    print("Running K-Means Analysis Unit Tests...")
    print("==================================================")
    # Use TestLoader to avoid discovery issues in Jupyter/IPython
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestKMeansAnalysis)
    unittest.TextTestRunner(verbosity=2).run(suite)