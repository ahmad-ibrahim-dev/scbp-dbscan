"""
Generate full synthetic datasets for testing
This creates larger versions similar to the original benchmarks
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs, make_moons
import os

def create_d31_full():
    """Create D31-like dataset with 31 Gaussian clusters"""
    print("Creating D31 dataset (3100 points, 31 clusters)...")
    
    # Generate 31 Gaussian clusters
    X, y = make_blobs(
        n_samples=3100,
        centers=31,
        n_features=2,
        cluster_std=0.05,
        random_state=42
    )
    
    # Save to CSV
    data = pd.DataFrame(X, columns=['x', 'y'])
    data['label'] = y
    data.to_csv('data/d31_full.csv', index=False)
    print("✓ D31 dataset saved to d31_full.csv")
    return X, y

def create_jain_full():
    """Create Jain-like dataset with 2 moon shapes"""
    print("Creating Jain dataset (373 points, 2 moons)...")
    
    # Generate two moons
    X, y = make_moons(
        n_samples=373,
        noise=0.05,
        random_state=42
    )
    
    # Scale to match original
    X[:, 0] = X[:, 0] * 2 + 2
    X[:, 1] = X[:, 1] * 0.5 + 0.5
    
    # Save to CSV
    data = pd.DataFrame(X, columns=['x', 'y'])
    data['label'] = y
    data.to_csv('data/jain_full.csv', index=False)
    print("✓ Jain dataset saved to jain_full.csv")
    return X, y

def create_aggregation_full():
    """Create Aggregation-like dataset with 7 varied density clusters"""
    print("Creating Aggregation dataset (788 points, 7 clusters)...")
    
    # Create clusters with different densities
    clusters = []
    labels = []
    
    # Parameters for each cluster (center_x, center_y, std, n_points)
    cluster_params = [
        (1.0, 1.0, 0.1, 120),   # Dense cluster
        (5.0, 5.0, 0.15, 100),  # Medium cluster
        (3.0, 8.0, 0.2, 110),   # Sparse cluster
        (8.0, 3.0, 0.1, 115),   # Dense cluster
        (9.0, 9.0, 0.25, 95),   # Very sparse
        (1.0, 8.0, 0.12, 130),  # Medium-dense
        (8.0, 1.0, 0.18, 118),  # Medium cluster
    ]
    
    for i, (cx, cy, std, n_points) in enumerate(cluster_params):
        # Generate cluster
        cluster_x = np.random.normal(cx, std, n_points)
        cluster_y = np.random.normal(cy, std, n_points)
        cluster = np.column_stack((cluster_x, cluster_y))
        clusters.append(cluster)
        labels.extend([i] * n_points)
    
    # Combine all clusters
    X = np.vstack(clusters)
    y = np.array(labels)
    
    # Save to CSV
    data = pd.DataFrame(X, columns=['x', 'y'])
    data['label'] = y
    data.to_csv('data/aggregation_full.csv', index=False)
    print("✓ Aggregation dataset saved to aggregation_full.csv")
    return X, y

def verify_datasets():
    """Verify that all datasets are created correctly"""
    print("\nVerifying datasets...")
    
    files = ['d31_full.csv', 'jain_full.csv', 'aggregation_full.csv']
    
    for filename in files:
        filepath = f'data/{filename}'
        if os.path.exists(filepath):
            data = pd.read_csv(filepath)
            n_points = len(data)
            n_clusters = data['label'].nunique()
            print(f"✓ {filename}: {n_points} points, {n_clusters} clusters")
        else:
            print(f"✗ {filename}: Not found")

if __name__ == "__main__":
    print("="*60)
    print("CREATING FULL DATASETS FOR SCBP-DBSCAN")
    print("="*60)
    
    # Create all datasets
    create_d31_full()
    create_jain_full()
    create_aggregation_full()
    
    # Verify
    verify_datasets()
    
    print("\n" + "="*60)
    print("✅ All datasets created successfully!")
    print("Ready for experiments!")
    print("="*60)