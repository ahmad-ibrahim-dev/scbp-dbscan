# Results Directory

This directory contains experiment results, figures, and logs.

## Directory Structure

- `figures/` - Visualization outputs (PNG files)
- `data/` - Experiment results (CSV, JSON files)  
- `logs/` - Execution logs

## Note

Results are generated automatically when running:
- `scripts/run_local.py`
- `scripts/run_experiments.py`
- `scripts/run_gcp.sh`

Initial directory is empty. Files will be created after running experiments.
```

**3. أنشئ `.gitkeep` في كل مجلد فرعي:**

في `results/figures/` أنشئ ملف `.gitkeep`:
```
# This file ensures the directory is tracked by Git
```

في `results/data/` أنشئ ملف `.gitkeep`:
```
# This file ensures the directory is tracked by Git
```

في `results/logs/` أنشئ ملف `.gitkeep`:
```
# This file ensures the directory is tracked by Git
```

---

## **📊 الهيكل النهائي الصحيح:**
```
scbp-dbscan/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── scbp_dbscan.py
│   ├── statistical_analysis.py
│   ├── partition_merge.py
│   └── utils.py
├── data/
│   ├── README.md
│   ├── d31_sample.csv
│   ├── jain_sample.csv
│   └── aggregation_sample.csv
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_parameter_analysis.ipynb
│   ├── 03_performance_comparison.ipynb
│   └── 04_covid19_analysis.ipynb
├── scripts/
│   ├── README.md
│   ├── run_local.py
│   ├── run_experiments.py
│   ├── run_gcp.sh
│   └── setup_cluster.sh
├── tests/
│   ├── __init__.py
│   └── test_scbp_dbscan.py
└── results/
    ├── README.md
    ├── figures/
    │   └── .gitkeep
    ├── data/
    │   └── .gitkeep
    └── logs/
        └── .gitkeep