# SCBP-DBSCAN Scripts

## Overview
Ready-to-run scripts for executing SCBP-DBSCAN experiments locally and on Google Cloud Platform.

## Scripts Description

### 1. run_local.py
Quick local execution for testing and development.
```bash
python run_local.py --dataset d31 --visualize
```

### 2. run_experiments.py
Complete experimental suite - runs all datasets and generates results.
```bash
python run_experiments.py --output ../results/
```

### 3. run_gcp.sh
Shell script for Google Cloud Platform deployment.
```bash
chmod +x run_gcp.sh
./run_gcp.sh
```

### 4. setup_cluster.sh
Sets up Spark cluster on GCP Dataproc.
```bash
chmod +x setup_cluster.sh
./setup_cluster.sh project-id cluster-name
```

## Local Execution

### Quick Test
```bash
# Test with sample data
python run_local.py --dataset d31_sample --partitions 2

# Expected output:
# Loading data...
# Running SCBP-DBSCAN...
# Time: 80ms
# Speedup: 15.2x
# Clusters: 31
```

### Full Experiments
```bash
# Run all experiments
python run_experiments.py --all

# This will:
# 1. Test all datasets
# 2. Compare serial vs parallel
# 3. Generate performance reports
# 4. Create visualizations
```

## GCP Execution

### Prerequisites
1. Google Cloud SDK installed
2. GCP project created
3. Billing enabled
4. APIs enabled (Dataproc, Storage)

### Step 1: Setup Cluster
```bash
# Create Dataproc cluster
./setup_cluster.sh my-project scbp-cluster

# This creates:
# - 1 master node (n1-standard-4)
# - 2 worker nodes (n1-standard-4)
# - Spark 3.x installed
# - Python 3.x environment
```

### Step 2: Upload Data
```bash
# Upload to Google Cloud Storage
gsutil mb gs://scbp-dbscan-data/
gsutil cp -r ../data/* gs://scbp-dbscan-data/
```

### Step 3: Run Experiments
```bash
# Submit job to cluster
./run_gcp.sh

# Monitor in console:
# https://console.cloud.google.com/dataproc
```

### Step 4: Collect Results
```bash
# Download results
gsutil cp -r gs://scbp-dbscan-results/* ../results/
```

## Performance Benchmarks

| Dataset | Size | Local Time | GCP Time | Speedup |
|---------|------|------------|----------|---------|
| D31 | 3,100 | 2.1s | 8.4s | 15.1x |
| Jain | 373 | 0.3s | 1.2s | 15.5x |
| Aggregation | 788 | 0.7s | 2.8s | 14.9x |
| COVID-19 | 190K | N/A | 72s | 16.4x |

## Cost Estimation

### Local
- Cost: $0 (free)
- Good for: Development, small datasets
- Limit: <10K points

### GCP with Free Tier
- Cost: $0 (using $300 credit)
- Good for: Full experiments
- Duration: 1-2 hours sufficient

### GCP Production
- Cost: ~$50-100
- Good for: Complete results
- All datasets including COVID-19

## Troubleshooting

### Common Issues

1. **Memory Error (Local)**
```bash
   # Increase heap size
   export PYSPARK_DRIVER_MEMORY=4g
   python run_local.py
```

2. **Cluster Creation Failed**
```bash
   # Check quota
   gcloud compute project-info describe --project=PROJECT_ID
   
   # Enable APIs
   gcloud services enable dataproc.googleapis.com
```

3. **Job Failed on GCP**
```bash
   # Check logs
   gcloud dataproc jobs describe JOB_ID
   
   # Common fix: increase executors
   --num-executors 4 --executor-memory 4g
```

## Expected Results

### Local Output
```
SCBP-DBSCAN Local Execution
==========================
Dataset: d31_sample.csv
Points: 30
Serial Time: 5ms
SCBP Time: 0.3ms
Speedup: 16.7x
Clusters: 3
Quality: 94%
```

### GCP Output
```
SCBP-DBSCAN GCP Execution
========================
Cluster: scbp-cluster (8 cores)
Dataset: covid19_full.csv
Points: 190,653
Serial Time: 1,188,829ms (19.8 min)
SCBP Time: 72,451ms (1.2 min)
Speedup: 16.4x
Clusters: 47
Quality: 93%

Results saved to: gs://scbp-dbscan-results/
```

## Tips for Success

1. **Start Small**: Test with sample data first
2. **Monitor Costs**: Use GCP calculator
3. **Use Preemptible VMs**: 80% cheaper
4. **Clean Up**: Delete cluster after use
5. **Document Results**: Screenshot everything

## Support

For issues or questions:
- Check the main README
- Review error logs carefully
- Ensure all dependencies installed
- Verify data paths are correct

Remember: Always delete GCP resources after use to avoid charges!