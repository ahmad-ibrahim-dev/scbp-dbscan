python"""
Unit tests for SCBP-DBSCAN implementation
"""

import sys
import os
import unittest
import numpy as np
from sklearn.datasets import make_blobs

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.scbp_dbscan import SCBP_DBSCAN
from src.statistical_analysis import StatisticalParameterDetector
from src.partition_merge import PartitionMerger

class TestSCBPDBSCAN(unittest.TestCase):
    """Test cases for SCBP-DBSCAN algorithm"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Generate sample data
        self.X, self.y = make_blobs(
            n_samples=100,
            centers=3,
            n_features=2,
            random_state=42
        )
        
    def test_initialization(self):
        """Test SCBP-DBSCAN initialization"""
        scbp = SCBP_DBSCAN(eps=0.5, min_samples=5, n_partitions=4)
        
        self.assertEqual(scbp.eps, 0.5)
        self.assertEqual(scbp.min_samples, 5)
        self.assertEqual(scbp.n_partitions, 4)
        
    def test_fit_predict(self):
        """Test clustering functionality"""
        scbp = SCBP_DBSCAN(eps=0.5, min_samples=5)
        labels = scbp.fit_predict(self.X)
        
        # Check output shape
        self.assertEqual(len(labels), len(self.X))
        
        # Check that we have clusters
        unique_labels = set(labels)
        self.assertGreater(len(unique_labels), 1)
        
    def test_parameter_detection(self):
        """Test automatic parameter detection"""
        detector = StatisticalParameterDetector()
        eps, min_samples = detector.detect_parameters(self.X)
        
        # Check valid parameters
        self.assertGreater(eps, 0)
        self.assertGreaterEqual(min_samples, 2)
        
    def test_partition_merge(self):
        """Test partition merging"""
        merger = PartitionMerger(eps=0.5)
        
        # Create mock partition labels
        labels1 = np.array([0, 0, 1, 1])
        labels2 = np.array([2, 2, 3, 3])
        
        # Test merging
        merged = merger.merge_partitions(
            [labels1, labels2],
            [np.array([[1,1], [1,2], [5,5], [5,6]]),
             np.array([[10,10], [10,11], [15,15], [15,16]])]
        )
        
        self.assertEqual(len(merged), 8)
        
    def test_empty_data(self):
        """Test with empty data"""
        scbp = SCBP_DBSCAN()
        X_empty = np.array([]).reshape(0, 2)
        
        labels = scbp.fit_predict(X_empty)
        self.assertEqual(len(labels), 0)
        
    def test_single_point(self):
        """Test with single point"""
        scbp = SCBP_DBSCAN(eps=0.5, min_samples=2)
        X_single = np.array([[1, 2]])
        
        labels = scbp.fit_predict(X_single)
        self.assertEqual(labels[0], -1)  # Should be noise
        
    def test_speedup(self):
        """Test that parallel is faster than serial for large data"""
        # Generate larger dataset
        X_large, _ = make_blobs(n_samples=1000, centers=5, random_state=42)
        
        import time
        
        # Serial (1 partition)
        scbp_serial = SCBP_DBSCAN(eps=0.5, min_samples=5, n_partitions=1)
        start = time.time()
        scbp_serial.fit_predict(X_large)
        serial_time = time.time() - start
        
        # Parallel (4 partitions)
        scbp_parallel = SCBP_DBSCAN(eps=0.5, min_samples=5, n_partitions=4)
        start = time.time()
        scbp_parallel.fit_predict(X_large)
        parallel_time = time.time() - start
        
        # Parallel should be faster
        speedup = serial_time / parallel_time
        self.assertGreater(speedup, 1.0)
        print(f"Speedup achieved: {speedup:.2f}x")

if __name__ == '__main__':
    unittest.main()
```

---