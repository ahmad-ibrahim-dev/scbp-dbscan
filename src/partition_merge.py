"""
Partition merging module for SCBP-DBSCAN
"""

import numpy as np
from sklearn.cluster import DBSCAN

class PartitionMerger:
    """Merge cluster labels from different partitions"""
    
    def __init__(self, eps=0.5):
        self.eps = eps
        
    def merge_partitions(self, partition_labels, partition_data):
        """
        Merge cluster labels from multiple partitions
        
        Parameters:
        -----------
        partition_labels : list of arrays
            Cluster labels from each partition
        partition_data : list of arrays
            Data points from each partition
            
        Returns:
        --------
        merged_labels : array
            Final merged cluster labels
        """
        if not partition_labels:
            return np.array([])
            
        # Simple merging strategy
        all_labels = []
        current_max_label = -1
        
        for i, labels in enumerate(partition_labels):
            adjusted_labels = labels.copy()
            
            # Adjust cluster labels to avoid overlap
            mask = labels != -1  # Not noise
            if np.any(mask):
                adjusted_labels[mask] = labels[mask] + current_max_label + 1
                current_max_label = np.max(adjusted_labels[mask])
            
            all_labels.extend(adjusted_labels)
        
        return np.array(all_labels)
    
    def merge_border_points(self, partitions, labels, eps):
        """Handle border points between partitions"""
        # Simplified implementation
        return labels