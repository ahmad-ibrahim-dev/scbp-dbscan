"""
SCBP-DBSCAN: Statistical Cost-Based Partitioning DBSCAN on Apache Spark

A parallel implementation of DBSCAN clustering algorithm that achieves 
significant speedup through statistical parameter estimation and 
cost-based partitioning.

Author: Ahmad M. Awaad
Cairo University, 2024
"""

__version__ = "1.0.0"
__author__ = "Ahmad M. Awaad"
__email__ = "ahmad.awaad@pg.cu.edu.eg"

# Main imports
from .scbp_dbscan import SCBP_DBSCAN
from .serial_dbscan import SerialDBSCAN
from .statistical_analysis import StatisticalAnalyzer
from .partitioner import CostBasedPartitioner
from .utils import load_dataset, save_results

__all__ = [
    'SCBP_DBSCAN',
    'SerialDBSCAN', 
    'StatisticalAnalyzer',
    'CostBasedPartitioner',
    'load_dataset',
    'save_results'
]