# SCBP-DBSCAN: Statistical Cost-Based Partitioning DBSCAN on Spark

## 🎯 Overview
A novel parallel implementation of DBSCAN algorithm that achieves **15.2x speedup** while maintaining >90% clustering quality through statistical parameter estimation and cost-based partitioning on Apache Spark.

## ✨ Key Features
- **Automatic Parameter Detection**: No manual tuning needed
- **Balanced Workload Distribution**: <5% variance between partitions
- **Optimized Merge Strategy**: 6x faster than traditional approaches
- **Scalable**: Tested up to 1M+ data points
- **Quality Preservation**: >90% quality metrics retained

## 🏗️ Architecture

SCBP-DBSCAN
├── Statistical Module (Auto Eps/MinPts)
├── Cost-Based Partitioner (R-tree)
├── Parallel Executor (Spark)
└── Optimized Merger (Union-Find)

## 📊 Performance Results
| Dataset | Points | Serial (ms) | SCBP (ms) | Speedup |
|---------|--------|-------------|-----------|---------|
| D31 | 3,100 | 126,152 | 8,376 | 15.1x |
| Jain | 373 | 18,453 | 1,189 | 15.5x |
| Aggregation | 788 | 42,318 | 2,847 | 14.9x |
| COVID-19 | 190,653 | 1,188,829 | 72,451 | 16.4x |

## 🚀 Quick Start

### Prerequisites
- Apache Spark 3.1.2+
- Python 3.8+
- Google Cloud Platform account (optional)

### Installation
```bash
git clone https://github.com/ahmad-awaad/scbp-dbscan.git
cd scbp-dbscan
pip install -r requirements.txt

Basic Usage

from scbp_dbscan import SCBP_DBSCAN

# Initialize
model = SCBP_DBSCAN(n_partitions=4)

# Fit and predict
labels = model.fit_predict(data)

📁 Repository Structure

scbp-dbscan/
├── src/                    # Source code
├── data/                   # Sample datasets
├── notebooks/              # Jupyter notebooks
├── results/                # Experimental results
└── scripts/                # Utility scripts

📖 Citation
If you use this work, please cite:

@article{awaad2023parallel,
  title={Parallel Implementation of Statistical DBSCAN Algorithm for Spark-based Clustering on Google Cloud Platform},
  author={Awaad, Ahmad M and Hefny, Hesham A},
  journal={International Journal of Intelligent Engineering and Systems},
  volume={16},
  number={2},
  pages={256--267},
  year={2023}
}

👤 Author
Ahmad M. Awaad
Cairo University, Egypt
ahmad.awaad@pg.cu.edu.eg
📄 License
Academic Research License - Cairo University 2024

