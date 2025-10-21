python#!/usr/bin/env python3
"""
run_experiments.py - Complete experimental suite for SCBP-DBSCAN
Runs all experiments and generates comprehensive results
"""

import sys
import os
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.scbp_dbscan import SCBP_DBSCAN
from src.statistical_analysis import StatisticalParameterDetector
from src.utils import load_dataset, save_results, calculate_metrics
from sklearn.cluster import DBSCAN
from sklearn import metrics
from sklearn.preprocessing import StandardScaler

class ExperimentRunner:
    """Main experiment runner class"""
    
    def __init__(self, output_dir='../results'):
        """Initialize experiment runner"""
        self.output_dir = Path(output_dir)
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Create output directories
        self.output_dir.mkdir(exist_ok=True)
        (self.output_dir / 'figures').mkdir(exist_ok=True)
        (self.output_dir / 'data').mkdir(exist_ok=True)
        (self.output_dir / 'logs').mkdir(exist_ok=True)
        
        # Results storage
        self.all_results = []
        self.performance_data = []
        self.quality_metrics = []
        
        # Configure plotting
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def log(self, message, level='INFO'):
        """Log message with timestamp"""
        timestamp = datetime.now().strftime('%H:%M:%S')
        print(f"[{timestamp}] {level}: {message}")
        
        # Also write to log file
        log_file = self.output_dir / 'logs' / f'experiment_{self.timestamp}.log'
        with open(log_file, 'a') as f:
            f.write(f"[{timestamp}] {level}: {message}\n")
    
    def run_dataset_experiment(self, dataset_name, data_path, 
                               partitions_list=[2, 4, 8]):
        """Run complete experiment on a single dataset"""
        self.log(f"Starting experiment on {dataset_name}")
        self.log("="*50)
        
        # Load dataset
        try:
            X, y_true = load_dataset(data_path)
            self.log(f"Loaded {dataset_name}: {X.shape[0]} points, {X.shape[1]} dimensions")
        except FileNotFoundError:
            self.log(f"File not found: {data_path}, generating synthetic data", 'WARNING')
            X, y_true = self.generate_synthetic_data(dataset_name)
        
        # Statistical parameter detection
        self.log("Detecting optimal parameters...")
        detector = StatisticalParameterDetector()
        start_detect = time.time()
        eps_optimal, min_samples_optimal = detector.detect_parameters(X)
        detect_time = (time.time() - start_detect) * 1000
        
        self.log(f"Parameters detected in {detect_time:.2f}ms")
        self.log(f"  eps = {eps_optimal:.4f}")
        self.log(f"  min_samples = {min_samples_optimal}")
        
        # Run Serial DBSCAN (baseline)
        self.log("Running Serial DBSCAN...")
        serial_results = self.run_serial_dbscan(
            X, eps_optimal, min_samples_optimal, y_true
        )
        
        # Run SCBP-DBSCAN with different partition numbers
        scbp_results = {}
        for n_partitions in partitions_list:
            self.log(f"Running SCBP-DBSCAN with {n_partitions} partitions...")
            results = self.run_scbp_dbscan(
                X, eps_optimal, min_samples_optimal, 
                n_partitions, y_true
            )
            scbp_results[n_partitions] = results
        
        # Find best partition number
        best_partitions = min(scbp_results.keys(), 
                             key=lambda k: scbp_results[k]['time'])
        best_scbp = scbp_results[best_partitions]
        
        # Calculate speedup
        speedup = serial_results['time'] / best_scbp['time']
        
        # Quality comparison
        quality_retained = (best_scbp['silhouette'] / serial_results['silhouette'] * 100) \
                          if serial_results['silhouette'] > 0 else 100
        
        # Store results
        experiment_result = {
            'dataset': dataset_name,
            'n_points': X.shape[0],
            'n_dimensions': X.shape[1],
            'eps': eps_optimal,
            'min_samples': min_samples_optimal,
            'param_detect_time': detect_time,
            'serial_time': serial_results['time'],
            'serial_clusters': serial_results['n_clusters'],
            'serial_noise': serial_results['n_noise'],
            'serial_silhouette': serial_results['silhouette'],
            'serial_ari': serial_results['ari'],
            'best_partitions': best_partitions,
            'scbp_time': best_scbp['time'],
            'scbp_clusters': best_scbp['n_clusters'],
            'scbp_noise': best_scbp['n_noise'],
            'scbp_silhouette': best_scbp['silhouette'],
            'scbp_ari': best_scbp['ari'],
            'speedup': speedup,
            'quality_retained': quality_retained
        }
        
        self.all_results.append(experiment_result)
        
        # Log summary
        self.log("\n" + "="*50)
        self.log(f"RESULTS SUMMARY - {dataset_name}")
        self.log(f"  Serial Time: {serial_results['time']:.2f} ms")
        self.log(f"  SCBP Time: {best_scbp['time']:.2f} ms")
        self.log(f"  Speedup: {speedup:.2f}x")
        self.log(f"  Quality Retained: {quality_retained:.1f}%")
        self.log(f"  Best Partitions: {best_partitions}")
        self.log("="*50 + "\n")
        
        # Generate visualizations
        self.visualize_clustering(X, serial_results['labels'], 
                                 best_scbp['labels'], dataset_name)
        self.plot_partition_performance(scbp_results, serial_results['time'], 
                                       dataset_name)
        
        return experiment_result
    
    def run_serial_dbscan(self, X, eps, min_samples, y_true=None):
        """Run serial DBSCAN and collect metrics"""
        start_time = time.time()
        
        dbscan = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=1)
        labels = dbscan.fit_predict(X)
        
        elapsed_time = (time.time() - start_time) * 1000
        
        # Calculate metrics
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        
        # Quality metrics
        metrics_dict = self.calculate_quality_metrics(X, labels, y_true)
        
        return {
            'time': elapsed_time,
            'labels': labels,
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            **metrics_dict
        }
    
    def run_scbp_dbscan(self, X, eps, min_samples, n_partitions, y_true=None):
        """Run SCBP-DBSCAN and collect metrics"""
        start_time = time.time()
        
        scbp = SCBP_DBSCAN(
            eps=eps,
            min_samples=min_samples,
            n_partitions=n_partitions
        )
        
        labels = scbp.fit_predict(X)
        
        elapsed_time = (time.time() - start_time) * 1000
        
        # Calculate metrics
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        
        # Quality metrics
        metrics_dict = self.calculate_quality_metrics(X, labels, y_true)
        
        return {
            'time': elapsed_time,
            'labels': labels,
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            **metrics_dict
        }
    
    def calculate_quality_metrics(self, X, labels, y_true=None):
        """Calculate clustering quality metrics"""
        metrics_dict = {}
        
        # Remove noise for metrics calculation
        mask = labels != -1
        if sum(mask) > 1 and len(set(labels[mask])) > 1:
            # Silhouette Score
            metrics_dict['silhouette'] = metrics.silhouette_score(
                X[mask], labels[mask]
            )
            
            # If ground truth available
            if y_true is not None and len(y_true) == len(labels):
                # Adjusted Rand Index
                metrics_dict['ari'] = metrics.adjusted_rand_score(
                    y_true[mask], labels[mask]
                )
                # Completeness
                metrics_dict['completeness'] = metrics.completeness_score(
                    y_true[mask], labels[mask]
                )
                # Homogeneity
                metrics_dict['homogeneity'] = metrics.homogeneity_score(
                    y_true[mask], labels[mask]
                )
            else:
                metrics_dict['ari'] = 0
                metrics_dict['completeness'] = 0
                metrics_dict['homogeneity'] = 0
        else:
            metrics_dict['silhouette'] = 0
            metrics_dict['ari'] = 0
            metrics_dict['completeness'] = 0
            metrics_dict['homogeneity'] = 0
        
        return metrics_dict
    
    def generate_synthetic_data(self, dataset_name):
        """Generate synthetic data for testing"""
        from sklearn.datasets import make_blobs, make_moons
        
        if 'd31' in dataset_name.lower():
            X, y = make_blobs(n_samples=500, centers=5, 
                            cluster_std=0.5, random_state=42)
        elif 'jain' in dataset_name.lower():
            X, y = make_moons(n_samples=300, noise=0.05, random_state=42)
        else:  # aggregation
            X, y = make_blobs(n_samples=400, centers=3,
                            cluster_std=[0.5, 1.0, 0.8], random_state=42)
        
        return X, y
    
    def visualize_clustering(self, X, labels_serial, labels_scbp, dataset_name):
        """Create clustering visualization"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Serial DBSCAN
        ax = axes[0]
        scatter = ax.scatter(X[:, 0], X[:, 1], c=labels_serial,
                           cmap='viridis', s=50, alpha=0.7,
                           edgecolor='black', linewidth=0.5)
        ax.set_title(f'Serial DBSCAN - {dataset_name}', fontsize=14)
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
        plt.colorbar(scatter, ax=ax)
        
        # SCBP-DBSCAN
        ax = axes[1]
        scatter = ax.scatter(X[:, 0], X[:, 1], c=labels_scbp,
                           cmap='viridis', s=50, alpha=0.7,
                           edgecolor='black', linewidth=0.5)
        ax.set_title(f'SCBP-DBSCAN - {dataset_name}', fontsize=14)
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
        plt.colorbar(scatter, ax=ax)
        
        plt.suptitle(f'Clustering Comparison - {dataset_name}', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save figure
        fig_path = self.output_dir / 'figures' / f'clustering_{dataset_name}_{self.timestamp}.png'
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        self.log(f"Saved visualization: {fig_path}")
    
    def plot_partition_performance(self, scbp_results, serial_time, dataset_name):
        """Plot performance vs partition number"""
        partitions = list(scbp_results.keys())
        times = [scbp_results[p]['time'] for p in partitions]
        speedups = [serial_time / t for t in times]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Time vs Partitions
        ax1.plot(partitions, times, 'o-', linewidth=2, markersize=8, color='coral')
        ax1.axhline(y=serial_time, color='gray', linestyle='--', 
                   label=f'Serial: {serial_time:.1f}ms')
        ax1.set_xlabel('Number of Partitions')
        ax1.set_ylabel('Execution Time (ms)')
        ax1.set_title(f'Time vs Partitions - {dataset_name}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Speedup vs Partitions
        ax2.plot(partitions, speedups, 'o-', linewidth=2, markersize=8, color='green')
        ax2.axhline(y=1, color='gray', linestyle='--', label='No speedup')
        ax2.set_xlabel('Number of Partitions')
        ax2.set_ylabel('Speedup Factor')
        ax2.set_title(f'Speedup vs Partitions - {dataset_name}')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Mark best
        best_idx = times.index(min(times))
        ax1.plot(partitions[best_idx], times[best_idx], 'r*', markersize=15)
        ax2.plot(partitions[best_idx], speedups[best_idx], 'r*', markersize=15)
        
        plt.tight_layout()
        
        # Save figure
        fig_path = self.output_dir / 'figures' / f'partition_analysis_{dataset_name}_{self.timestamp}.png'
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        self.log(f"Saved partition analysis: {fig_path}")
    
    def generate_summary_report(self):
        """Generate comprehensive summary report"""
        self.log("\n" + "="*70)
        self.log("GENERATING SUMMARY REPORT")
        self.log("="*70)
        
        # Convert results to DataFrame
        df = pd.DataFrame(self.all_results)
        
        # Save detailed results to CSV
        csv_path = self.output_dir / 'data' / f'experiment_results_{self.timestamp}.csv'
        df.to_csv(csv_path, index=False)
        self.log(f"Saved results to: {csv_path}")
        
        # Create summary statistics
        summary = {
            'Total Experiments': len(df),
            'Average Speedup': df['speedup'].mean(),
            'Max Speedup': df['speedup'].max(),
            'Min Speedup': df['speedup'].min(),
            'Average Quality Retained': df['quality_retained'].mean(),
            'Average Parameter Detection Time': df['param_detect_time'].mean(),
            'Best Configuration': {
                'Dataset': df.loc[df['speedup'].idxmax(), 'dataset'],
                'Speedup': df['speedup'].max(),
                'Partitions': df.loc[df['speedup'].idxmax(), 'best_partitions']
            }
        }
        
        # Save summary to JSON
        json_path = self.output_dir / 'data' / f'summary_{self.timestamp}.json'
        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Create summary plots
        self.create_summary_plots(df)
        
        # Print summary
        self.log("\n" + "="*70)
        self.log("EXPERIMENT SUMMARY")
        self.log("="*70)
        self.log(f"Total Experiments: {summary['Total Experiments']}")
        self.log(f"Average Speedup: {summary['Average Speedup']:.2f}x")
        self.log(f"Max Speedup: {summary['Max Speedup']:.2f}x")
        self.log(f"Quality Retained: {summary['Average Quality Retained']:.1f}%")
        self.log(f"Param Detection: {summary['Average Parameter Detection Time']:.2f}ms")
        self.log("="*70)
        
        return summary
    
    def create_summary_plots(self, df):
        """Create summary visualization plots"""
        fig = plt.figure(figsize=(16, 10))
        
        # Speedup comparison
        ax1 = plt.subplot(2, 3, 1)
        datasets = df['dataset'].values
        speedups = df['speedup'].values
        bars = ax1.bar(datasets, speedups, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        ax1.set_ylabel('Speedup Factor')
        ax1.set_title('Speedup by Dataset')
        ax1.axhline(y=10, color='red', linestyle='--', alpha=0.5, label='Target: 10x')
        for bar, val in zip(bars, speedups):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{val:.1f}x', ha='center', va='bottom', fontweight='bold')
        ax1.legend()
        
        # Time comparison
        ax2 = plt.subplot(2, 3, 2)
        x = np.arange(len(datasets))
        width = 0.35
        bars1 = ax2.bar(x - width/2, df['serial_time'], width, 
                       label='Serial', color='coral')
        bars2 = ax2.bar(x + width/2, df['scbp_time'], width, 
                       label='SCBP', color='lightgreen')
        ax2.set_ylabel('Time (ms)')
        ax2.set_title('Execution Time Comparison')
        ax2.set_xticks(x)
        ax2.set_xticklabels(datasets)
        ax2.legend()
        ax2.set_yscale('log')
        
        # Quality metrics
        ax3 = plt.subplot(2, 3, 3)
        quality = df['quality_retained'].values
        bars = ax3.bar(datasets, quality, color=['#95E77E', '#95E77E', '#95E77E'])
        ax3.set_ylabel('Quality Retained (%)')
        ax3.set_title('Clustering Quality Preservation')
        ax3.axhline(y=90, color='red', linestyle='--', alpha=0.5, label='Target: 90%')
        for bar, val in zip(bars, quality):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{val:.1f}%', ha='center', va='bottom')
        ax3.legend()
        
        # Parameter detection time
        ax4 = plt.subplot(2, 3, 4)
        param_times = df['param_detect_time'].values
        ax4.bar(datasets, param_times, color='skyblue')
        ax4.set_ylabel('Time (ms)')
        ax4.set_title('Parameter Detection Time')
        ax4.set_ylim(0, max(param_times) * 1.2)
        
        # Clusters comparison
        ax5 = plt.subplot(2, 3, 5)
        x = np.arange(len(datasets))
        bars1 = ax5.bar(x - width/2, df['serial_clusters'], width, 
                       label='Serial', color='purple', alpha=0.7)
        bars2 = ax5.bar(x + width/2, df['scbp_clusters'], width, 
                       label='SCBP', color='orange', alpha=0.7)
        ax5.set_ylabel('Number of Clusters')
        ax5.set_title('Clusters Detected')
        ax5.set_xticks(x)
        ax5.set_xticklabels(datasets)
        ax5.legend()
        
        # Best partitions
        ax6 = plt.subplot(2, 3, 6)
        best_parts = df['best_partitions'].values
        bars = ax6.bar(datasets, best_parts, color='teal')
        ax6.set_ylabel('Optimal Partitions')
        ax6.set_title('Best Partition Configuration')
        for bar, val in zip(bars, best_parts):
            ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    str(val), ha='center', va='bottom', fontweight='bold')
        
        plt.suptitle('SCBP-DBSCAN Comprehensive Performance Analysis', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save figure
        fig_path = self.output_dir / 'figures' / f'summary_analysis_{self.timestamp}.png'
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        self.log(f"Saved summary plots: {fig_path}")
    
    def run_all_experiments(self):
        """Run all experiments"""
        self.log("="*70)
        self.log("STARTING SCBP-DBSCAN EXPERIMENT SUITE")
        self.log(f"Output Directory: {self.output_dir}")
        self.log(f"Timestamp: {self.timestamp}")
        self.log("="*70)
        
        # Define datasets
        datasets = {
            'd31_sample': '../data/d31_sample.csv',
            'jain_sample': '../data/jain_sample.csv',
            'aggregation_sample': '../data/aggregation_sample.csv'
        }
        
        # Run experiments on each dataset
        for dataset_name, data_path in datasets.items():
            self.run_dataset_experiment(dataset_name, data_path)
        
        # Generate final report
        summary = self.generate_summary_report()
        
        self.log("\n" + "="*70)
        self.log("ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
        self.log("="*70)
        
        return summary

def main():
    """Main execution function"""
    print("\n" + "="*70)
    print("SCBP-DBSCAN COMPREHENSIVE EXPERIMENT SUITE")
    print("="*70)
    
    # Create experiment runner
    runner = ExperimentRunner(output_dir='../results')
    
    # Run all experiments
    start_time = time.time()
    summary = runner.run_all_experiments()
    total_time = time.time() - start_time
    
    print(f"\nTotal execution time: {total_time:.2f} seconds")
    print(f"Results saved to: {runner.output_dir}")
    
    # Final message
    print("\n" + "="*70)
    print("SUCCESS! All experiments completed.")
    print(f"Check {runner.output_dir} for detailed results.")
    print("="*70)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())