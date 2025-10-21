#!/usr/bin/env python3
"""
run_local.py - Local execution script for SCBP-DBSCAN
Quick testing without cloud infrastructure
"""

import sys
import os
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.scbp_dbscan import SCBP_DBSCAN
from src.statistical_analysis import StatisticalParameterDetector
from src.partition_merge import PartitionMerger
from src.utils import load_dataset, save_results, calculate_metrics, compare_results
from sklearn.cluster import DBSCAN
from sklearn import metrics

def print_header():
    """Print script header"""
    print("="*60)
    print("SCBP-DBSCAN LOCAL EXECUTION")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Run SCBP-DBSCAN locally for testing'
    )
    
    parser.add_argument(
        '--dataset',
        type=str,
        default='d31_sample',
        choices=['d31_sample', 'jain_sample', 'aggregation_sample', 
                'd31_full', 'jain_full', 'aggregation_full', 'all'],
        help='Dataset to use'
    )
    
    parser.add_argument(
        '--partitions',
        type=int,
        default=4,
        help='Number of partitions (default: 4)'
    )
    
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Generate visualizations'
    )
    
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Compare with serial DBSCAN'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='../results/',
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Verbose output'
    )
    
    return parser.parse_args()

def run_serial_dbscan(X, eps, min_samples, verbose=False):
    """Run traditional serial DBSCAN"""
    if verbose:
        print("\n[Serial DBSCAN]")
        print(f"  Parameters: eps={eps:.3f}, min_samples={min_samples}")
    
    start_time = time.time()
    
    # Run serial DBSCAN
    dbscan = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=1)
    labels = dbscan.fit_predict(X)
    
    elapsed_time = (time.time() - start_time) * 1000  # Convert to ms
    
    # Calculate metrics
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    if verbose:
        print(f"  Time: {elapsed_time:.2f} ms")
        print(f"  Clusters: {n_clusters}")
        print(f"  Noise points: {n_noise}")
    
    return labels, elapsed_time, n_clusters, n_noise

def run_scbp_dbscan(X, n_partitions=4, verbose=False):
    """Run SCBP-DBSCAN with automatic parameter detection"""
    if verbose:
        print("\n[SCBP-DBSCAN]")
        print(f"  Partitions: {n_partitions}")
    
    # Step 1: Statistical Parameter Detection
    detector = StatisticalParameterDetector()
    start_param = time.time()
    eps, min_samples = detector.detect_parameters(X)
    param_time = (time.time() - start_param) * 1000
    
    if verbose:
        print(f"  Parameter detection: {param_time:.2f} ms")
        print(f"  Detected: eps={eps:.3f}, min_samples={min_samples}")
    
    # Step 2: Run SCBP-DBSCAN
    start_time = time.time()
    
    scbp = SCBP_DBSCAN(
        eps=eps,
        min_samples=min_samples,
        n_partitions=n_partitions
    )
    
    labels = scbp.fit_predict(X)
    
    elapsed_time = (time.time() - start_time) * 1000
    total_time = elapsed_time + param_time
    
    # Calculate metrics
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    if verbose:
        print(f"  Clustering time: {elapsed_time:.2f} ms")
        print(f"  Total time: {total_time:.2f} ms")
        print(f"  Clusters: {n_clusters}")
        print(f"  Noise points: {n_noise}")
    
    return labels, total_time, n_clusters, n_noise, eps, min_samples

def visualize_results(X, labels_serial, labels_scbp, dataset_name, output_dir):
    """Create visualization comparing results"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Serial DBSCAN
    ax = axes[0]
    scatter = ax.scatter(X[:, 0], X[:, 1], c=labels_serial, 
                        cmap='viridis', s=50, edgecolor='black', linewidth=0.5)
    ax.set_title(f'Serial DBSCAN\n{dataset_name}')
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    plt.colorbar(scatter, ax=ax)
    
    # SCBP-DBSCAN
    ax = axes[1]
    scatter = ax.scatter(X[:, 0], X[:, 1], c=labels_scbp,
                        cmap='viridis', s=50, edgecolor='black', linewidth=0.5)
    ax.set_title(f'SCBP-DBSCAN\n{dataset_name}')
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    plt.colorbar(scatter, ax=ax)
    
    plt.tight_layout()
    
    # Save figure
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'{output_dir}/local_comparison_{dataset_name}_{timestamp}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved: {filename}")
    
    plt.show()

def run_experiment(dataset_name, data_path, n_partitions, args):
    """Run complete experiment on a dataset"""
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*60}")
    
    # Load data
    try:
        X, y_true = load_dataset(data_path)
        print(f"Loaded: {X.shape[0]} points, {X.shape[1]} dimensions")
    except:
        print(f"Error loading {data_path}")
        print("Generating synthetic data instead...")
        from sklearn.datasets import make_blobs
        X, y_true = make_blobs(n_samples=500, centers=5, 
                              cluster_std=0.5, random_state=42)
    
    # Run SCBP-DBSCAN
    labels_scbp, time_scbp, n_clusters_scbp, n_noise_scbp, eps, min_samples = \
        run_scbp_dbscan(X, n_partitions, verbose=args.verbose)
    
    results = {
        'dataset': dataset_name,
        'n_points': X.shape[0],
        'n_partitions': n_partitions,
        'eps': eps,
        'min_samples': min_samples,
        'scbp_time_ms': time_scbp,
        'scbp_clusters': n_clusters_scbp,
        'scbp_noise': n_noise_scbp
    }
    
    # Compare with serial if requested
    if args.compare:
        labels_serial, time_serial, n_clusters_serial, n_noise_serial = \
            run_serial_dbscan(X, eps, min_samples, verbose=args.verbose)
        
        speedup = time_serial / time_scbp
        
        # Calculate quality metrics
        if n_clusters_scbp > 1 and n_clusters_serial > 1:
            mask_scbp = labels_scbp != -1
            mask_serial = labels_serial != -1
            
            if sum(mask_scbp) > 1:
                silhouette_scbp = metrics.silhouette_score(X[mask_scbp], 
                                                           labels_scbp[mask_scbp])
            else:
                silhouette_scbp = 0
                
            if sum(mask_serial) > 1:
                silhouette_serial = metrics.silhouette_score(X[mask_serial], 
                                                             labels_serial[mask_serial])
            else:
                silhouette_serial = 0
                
            quality_retained = (silhouette_scbp / silhouette_serial * 100) \
                              if silhouette_serial > 0 else 100
        else:
            silhouette_scbp = silhouette_serial = 0
            quality_retained = 100
        
        results.update({
            'serial_time_ms': time_serial,
            'serial_clusters': n_clusters_serial,
            'serial_noise': n_noise_serial,
            'speedup': speedup,
            'silhouette_scbp': silhouette_scbp,
            'silhouette_serial': silhouette_serial,
            'quality_retained': quality_retained
        })
        
        print("\n[Comparison Summary]")
        print(f"  Serial Time: {time_serial:.2f} ms")
        print(f"  SCBP Time: {time_scbp:.2f} ms")
        print(f"  Speedup: {speedup:.2f}x")
        print(f"  Quality Retained: {quality_retained:.1f}%")
        
        # Visualize if requested
        if args.visualize:
            visualize_results(X, labels_serial, labels_scbp, 
                            dataset_name, args.output)
    
    return results

def main():
    """Main execution function"""
    args = parse_arguments()
    
    print_header()
    print(f"\nConfiguration:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Partitions: {args.partitions}")
    print(f"  Compare: {args.compare}")
    print(f"  Visualize: {args.visualize}")
    print(f"  Output: {args.output}")
    
    # Create output directory if needed
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(f"{args.output}/figures", exist_ok=True)
    
    # Define datasets
    datasets = {
        'd31_sample': '../data/d31_sample.csv',
        'jain_sample': '../data/jain_sample.csv',
        'aggregation_sample': '../data/aggregation_sample.csv',
        'd31_full': '../data/d31_full.csv',
        'jain_full': '../data/jain_full.csv',
        'aggregation_full': '../data/aggregation_full.csv'
    }
    
    # Run experiments
    all_results = []
    
    if args.dataset == 'all':
        # Run all sample datasets
        for name in ['d31_sample', 'jain_sample', 'aggregation_sample']:
            results = run_experiment(name, datasets[name], 
                                    args.partitions, args)
            all_results.append(results)
    else:
        # Run single dataset
        results = run_experiment(args.dataset, datasets[args.dataset],
                               args.partitions, args)
        all_results.append(results)
    
    # Save results
    if all_results:
        df_results = pd.DataFrame(all_results)
        
        # Save to CSV
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        csv_file = f"{args.output}/local_results_{timestamp}.csv"
        df_results.to_csv(csv_file, index=False)
        print(f"\nResults saved: {csv_file}")
        
        # Print summary table
        print("\n" + "="*60)
        print("FINAL RESULTS SUMMARY")
        print("="*60)
        
        if args.compare:
            print(df_results[['dataset', 'n_points', 'scbp_time_ms', 
                            'serial_time_ms', 'speedup', 'quality_retained']].to_string(index=False))
        else:
            print(df_results[['dataset', 'n_points', 'scbp_time_ms', 
                            'scbp_clusters', 'scbp_noise']].to_string(index=False))
    
    print("\n" + "="*60)
    print("LOCAL EXECUTION COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())