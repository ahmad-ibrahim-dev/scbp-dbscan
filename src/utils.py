"""
Utility Functions for SCBP-DBSCAN
Helper functions for data loading, saving results, and metrics calculation
"""

import numpy as np
import pandas as pd
import json
import time
import os
from sklearn import metrics
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Utils")


def load_dataset(filename: str, delimiter=' ') -> Tuple[np.ndarray, np.ndarray]:
    """
    Load dataset from file
    
    Supports formats:
    - .txt (space or comma separated)
    - .csv (comma separated)
    - .npy (numpy binary)
    
    Parameters:
    -----------
    filename : str
        Path to dataset file
    delimiter : str
        Delimiter for text files
        
    Returns:
    --------
    X : array-like, shape (n_samples, n_features)
        Feature data
    y : array-like, shape (n_samples,)
        True labels (if available)
    """
    logger.info(f"Loading dataset: {filename}")
    
    if filename.endswith('.npy'):
        # Load numpy binary
        data = np.load(filename)
    elif filename.endswith('.csv'):
        # Load CSV
        data = pd.read_csv(filename).values
    else:
        # Load text file
        data = np.loadtxt(filename, delimiter=delimiter)
    
    # Separate features and labels
    if data.shape[1] > 2:
        # Last column is labels
        X = data[:, :-1]
        y = data[:, -1].astype(int)
    else:
        # No labels
        X = data
        y = None
    
    logger.info(f"Loaded {len(X)} samples with {X.shape[1]} features")
    
    return X, y


def save_results(labels: np.ndarray, filename: str, metadata: Dict = None):
    """
    Save clustering results to file
    
    Parameters:
    -----------
    labels : array-like
        Cluster labels
    filename : str
        Output filename
    metadata : dict
        Additional information to save
    """
    logger.info(f"Saving results to: {filename}")
    
    # Prepare results dictionary
    results = {
        'n_samples': len(labels),
        'n_clusters': len(set(labels)) - (1 if -1 in labels else 0),
        'n_noise': list(labels).count(-1),
        'labels': labels.tolist(),
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # Add metadata if provided
    if metadata:
        results.update(metadata)
    
    # Save based on extension
    if filename.endswith('.json'):
        with open(filename, 'w') as f:
            json.dump(results, f, indent=4)
    elif filename.endswith('.npy'):
        np.save(filename, labels)
    else:
        np.savetxt(filename, labels, fmt='%d')
    
    logger.info(f"Results saved successfully")


def calculate_metrics(X: np.ndarray, labels_true: np.ndarray, labels_pred: np.ndarray) -> Dict:
    """
    Calculate clustering quality metrics
    
    Metrics calculated:
    - Silhouette Coefficient
    - Completeness Score
    - Homogeneity Score
    - V-measure
    - Adjusted Rand Index (ARI)
    - Normalized Mutual Information (NMI)
    
    Parameters:
    -----------
    X : array-like
        Feature data
    labels_true : array-like
        True labels
    labels_pred : array-like
        Predicted labels
        
    Returns:
    --------
    metrics_dict : dict
        Dictionary of metric values
    """
    logger.info("Calculating clustering metrics...")
    
    # Filter out noise points for some metrics
    mask = labels_pred != -1
    
    metrics_dict = {}
    
    # Only calculate if we have valid clusters
    if len(set(labels_pred[mask])) > 1:
        # Silhouette Coefficient
        metrics_dict['silhouette'] = metrics.silhouette_score(
            X[mask], labels_pred[mask])
        
        if labels_true is not None:
            # External metrics (need ground truth)
            metrics_dict['completeness'] = metrics.completeness_score(
                labels_true[mask], labels_pred[mask])
            metrics_dict['homogeneity'] = metrics.homogeneity_score(
                labels_true[mask], labels_pred[mask])
            metrics_dict['v_measure'] = metrics.v_measure_score(
                labels_true[mask], labels_pred[mask])
            metrics_dict['ari'] = metrics.adjusted_rand_score(
                labels_true[mask], labels_pred[mask])
            metrics_dict['nmi'] = metrics.normalized_mutual_info_score(
                labels_true[mask], labels_pred[mask])
    
    # Add basic statistics
    metrics_dict['n_clusters'] = len(set(labels_pred)) - (1 if -1 in labels_pred else 0)
    metrics_dict['n_noise'] = list(labels_pred).count(-1)
    metrics_dict['noise_ratio'] = metrics_dict['n_noise'] / len(labels_pred)
    
    logger.info(f"Metrics calculated: {list(metrics_dict.keys())}")
    
    return metrics_dict


def plot_clusters(X: np.ndarray, labels: np.ndarray, title: str = "DBSCAN Clustering"):
    """
    Visualize clustering results (for 2D data)
    
    Parameters:
    -----------
    X : array-like
        Feature data (2D only)
    labels : array-like
        Cluster labels
    title : str
        Plot title
    """
    if X.shape[1] != 2:
        logger.warning("Plotting only works for 2D data")
        return
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    # Get unique labels
    unique_labels = set(labels)
    colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
    
    # Plot each cluster
    for k, col in zip(unique_labels, colors):
        if k == -1:
            # Black used for noise
            col = 'black'
            marker = 'x'
        else:
            marker = 'o'
        
        class_member_mask = (labels == k)
        xy = X[class_member_mask]
        
        plt.scatter(xy[:, 0], xy[:, 1], c=[col], marker=marker,
                   s=50, edgecolors='black', linewidth=0.5,
                   label=f'Cluster {k}' if k != -1 else 'Noise')
    
    plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def format_time(milliseconds: float) -> str:
    """
    Format time in human-readable format
    
    Parameters:
    -----------
    milliseconds : float
        Time in milliseconds
        
    Returns:
    --------
    formatted : str
        Human-readable time string
    """
    if milliseconds < 1000:
        return f"{milliseconds:.2f} ms"
    elif milliseconds < 60000:
        return f"{milliseconds/1000:.2f} seconds"
    else:
        minutes = int(milliseconds / 60000)
        seconds = (milliseconds % 60000) / 1000
        return f"{minutes} min {seconds:.1f} sec"


def compare_results(results1: Dict, results2: Dict, name1: str = "Method 1", name2: str = "Method 2"):
    """
    Compare two clustering results
    
    Parameters:
    -----------
    results1, results2 : dict
        Results dictionaries to compare
    name1, name2 : str
        Names for the methods
    """
    print("\n" + "="*60)
    print("COMPARISON RESULTS")
    print("="*60)
    
    # Time comparison
    if 'execution_time' in results1 and 'execution_time' in results2:
        time1 = results1['execution_time']
        time2 = results2['execution_time']
        speedup = time1 / time2
        
        print(f"\n⏱️  Execution Time:")
        print(f"  {name1}: {format_time(time1)}")
        print(f"  {name2}: {format_time(time2)}")
        print(f"  Speedup: {speedup:.1f}x")
    
    # Quality comparison
    print(f"\n📊 Quality Metrics:")
    metrics_to_compare = ['silhouette', 'completeness', 'ari', 'n_clusters']
    
    for metric in metrics_to_compare:
        if metric in results1 and metric in results2:
            val1 = results1[metric]
            val2 = results2[metric]
            
            if isinstance(val1, float):
                diff = (val2 - val1) / val1 * 100 if val1 != 0 else 0
                print(f"  {metric}:")
                print(f"    {name1}: {val1:.3f}")
                print(f"    {name2}: {val2:.3f}")
                print(f"    Difference: {diff:+.1f}%")
            else:
                print(f"  {metric}: {val1} vs {val2}")
    
    print("="*60)


def create_summary_report(all_results: List[Dict], output_file: str = "summary_report.txt"):
    """
    Create a summary report of all experiments
    
    Parameters:
    -----------
    all_results : list of dict
        List of all experimental results
    output_file : str
        Output filename for report
    """
    with open(output_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("SCBP-DBSCAN EXPERIMENTAL RESULTS SUMMARY\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total experiments: {len(all_results)}\n\n")
        
        # Summary table
        f.write("Dataset Performance Summary:\n")
        f.write("-"*70 + "\n")
        f.write(f"{'Dataset':<15} {'Time (ms)':<12} {'Speedup':<10} "
                f"{'Silhouette':<12} {'ARI':<10}\n")
        f.write("-"*70 + "\n")
        
        for result in all_results:
            dataset = result.get('dataset', 'Unknown')
            exec_time = result.get('execution_time', 0)
            speedup = result.get('speedup', 1.0)
            silhouette = result.get('silhouette', 0.0)
            ari = result.get('ari', 0.0)
            
            f.write(f"{dataset:<15} {exec_time:<12.2f} {speedup:<10.1f}x "
                    f"{silhouette:<12.3f} {ari:<10.3f}\n")
        
        f.write("-"*70 + "\n")
        
        # Average statistics
        avg_speedup = np.mean([r.get('speedup', 1.0) for r in all_results])
        f.write(f"\nAverage Speedup: {avg_speedup:.1f}x\n")
        
    logger.info(f"Summary report saved to: {output_file}")


def validate_environment():
    """
    Check if all required packages are installed
    """
    required_packages = {
        'numpy': np,
        'pandas': pd,
        'sklearn': 'sklearn',
        'matplotlib': plt
    }
    
    print("\n" + "="*50)
    print("ENVIRONMENT VALIDATION")
    print("="*50)
    
    all_ok = True
    for package_name, package in required_packages.items():
        try:
            if isinstance(package, str):
                __import__(package)
            print(f"✅ {package_name}: OK")
        except ImportError:
            print(f"❌ {package_name}: NOT INSTALLED")
            all_ok = False
    
    if all_ok:
        print("\n✅ All required packages are installed!")
    else:
        print("\n⚠️ Some packages are missing. Run: pip install -r requirements.txt")
    
    print("="*50)
    
    return all_ok


# Demonstration function
if __name__ == "__main__":
    print("\n" + "="*60)
    print("SCBP-DBSCAN UTILITY FUNCTIONS")
    print("="*60)
    
    print("\n📦 Available Functions:")
    print("  • load_dataset() - Load data from files")
    print("  • save_results() - Save clustering results")
    print("  • calculate_metrics() - Compute quality metrics")
    print("  • plot_clusters() - Visualize results")
    print("  • compare_results() - Compare methods")
    print("  • create_summary_report() - Generate reports")
    
    print("\n🔧 Validating environment...")
    validate_environment()
    
    print("\n✅ Utils module ready for use!")