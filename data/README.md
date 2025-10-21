# Datasets for SCBP-DBSCAN

## Overview
This directory contains benchmark datasets used to evaluate SCBP-DBSCAN performance.

## Datasets Description

### 1. D31 Dataset
- **Points:** 3,100
- **Clusters:** 31
- **Features:** 2D
- **Source:** Veenman et al. (2002), IEEE TPAMI
- **Challenge:** Tests scalability with multiple Gaussian clusters
- **File:** `d31.csv` or `d31_sample.csv`

### 2. Jain Dataset  
- **Points:** 373
- **Clusters:** 2 (smile shapes)
- **Features:** 2D
- **Source:** Jain & Law (2005), LNCS
- **Challenge:** Non-convex, arbitrary shapes
- **File:** `jain.csv` or `jain_sample.csv`

### 3. Aggregation Dataset
- **Points:** 788
- **Clusters:** 7
- **Features:** 2D
- **Source:** Gionis et al. (2007), ACM TKDD
- **Challenge:** Varied density clusters
- **File:** `aggregation.csv` or `aggregation_sample.csv`

### 4. COVID-19 Dataset (Optional)
- **Points:** 190,653
- **Clusters:** 47 (detected)
- **Features:** 7D (reduced to 2D with t-SNE)
- **Source:** Johns Hopkins CSSE (2020)
- **Challenge:** Real-world large-scale data
- **Note:** Due to size, download separately from source

## Data Format

All datasets follow the same format:

x_coordinate y_coordinate label

Example:

0.298 0.376 1
0.317 0.387 1
2.156 1.234 2

## Optimal Parameters (Auto-detected by SCBP)

| Dataset | Eps | MinPts | Time to Detect |
|---------|-----|--------|----------------|
| D31 | 0.15 | 4 | 0.8 sec |
| Jain | 2.1 | 4 | 0.6 sec |
| Aggregation | 1.48 | 4 | 0.9 sec |

## Usage
```python
from src.utils import load_dataset

# Load dataset
X, y = load_dataset('data/d31.csv')

# X: feature data (n_samples, 2)
# y: true labels (n_samples,)

Citations
If you use these datasets, please cite the original sources:

1- D31: Veenman, C.J., Reinders, M.J.T., and Backer, E. (2002). "A maximum variance cluster algorithm". IEEE TPAMI, 24(9), 1273-1280.

2- Jain: Jain, A. and Law, M. (2005). "Data clustering: A user's dilemma". LNCS, 3776, 1-10.

3- Aggregation: Gionis, A., Mannila, H., and Tsaparas, P. (2007). "Clustering aggregation". ACM TKDD, 1(1), 1-30.

Download Links
Original datasets can be downloaded from:

CS Joensuu: https://cs.joensuu.fi/sipu/datasets/
UCI Repository: https://archive.ics.uci.edu/ml/

Notes

Sample datasets are provided for quick testing
Full datasets achieve the reported performance metrics
All datasets are preprocessed to standard format