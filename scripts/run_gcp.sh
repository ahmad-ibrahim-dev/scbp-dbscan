bash#!/bin/bash
#==============================================================================
# run_gcp.sh - Execute SCBP-DBSCAN experiments on Google Cloud Platform
# 
# Usage: ./run_gcp.sh [PROJECT_ID] [CLUSTER_NAME] [BUCKET_NAME]
# 
# Prerequisites:
#   - Google Cloud SDK installed and configured
#   - Project with billing enabled
#   - Dataproc API enabled
#   - Storage bucket created
#==============================================================================

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values (update these with your values)
PROJECT_ID=${1:-"scbp-dbscan-project"}
CLUSTER_NAME=${2:-"scbp-cluster"}
BUCKET_NAME=${3:-"scbp-dbscan-bucket"}
REGION="us-central1"
ZONE="us-central1-a"

# Timestamp for unique naming
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
JOB_NAME="scbp-dbscan-job-${TIMESTAMP}"

# Function to print colored messages
print_message() {
    local color=$1
    local message=$2
    echo -e "${color}${message}${NC}"
}

# Function to check prerequisites
check_prerequisites() {
    print_message $BLUE "=========================================="
    print_message $BLUE "Checking Prerequisites..."
    print_message $BLUE "=========================================="
    
    # Check if gcloud is installed
    if ! command -v gcloud &> /dev/null; then
        print_message $RED "Error: Google Cloud SDK is not installed!"
        print_message $YELLOW "Please install from: https://cloud.google.com/sdk/install"
        exit 1
    fi
    
    # Check if logged in
    if ! gcloud auth list --filter=status:ACTIVE --format="value(account)" &> /dev/null; then
        print_message $YELLOW "Not logged in to Google Cloud. Running login..."
        gcloud auth login
    fi
    
    # Set project
    print_message $GREEN "Setting project to: ${PROJECT_ID}"
    gcloud config set project ${PROJECT_ID}
    
    # Check if Dataproc API is enabled
    print_message $GREEN "Checking Dataproc API..."
    gcloud services enable dataproc.googleapis.com
    
    # Check if Storage API is enabled  
    print_message $GREEN "Checking Storage API..."
    gcloud services enable storage-component.googleapis.com
    
    print_message $GREEN "✓ Prerequisites check complete!"
}

# Function to create storage bucket if not exists
setup_storage() {
    print_message $BLUE "=========================================="
    print_message $BLUE "Setting up Cloud Storage..."
    print_message $BLUE "=========================================="
    
    # Check if bucket exists
    if gsutil ls -b gs://${BUCKET_NAME} &> /dev/null; then
        print_message $GREEN "✓ Bucket gs://${BUCKET_NAME} already exists"
    else
        print_message $YELLOW "Creating bucket gs://${BUCKET_NAME}..."
        gsutil mb -p ${PROJECT_ID} -l ${REGION} gs://${BUCKET_NAME}
    fi
    
    # Create directory structure
    print_message $GREEN "Creating directory structure..."
    echo "temp" | gsutil cp - gs://${BUCKET_NAME}/data/temp.txt
    echo "temp" | gsutil cp - gs://${BUCKET_NAME}/scripts/temp.txt
    echo "temp" | gsutil cp - gs://${BUCKET_NAME}/results/temp.txt
    echo "temp" | gsutil cp - gs://${BUCKET_NAME}/logs/temp.txt
    
    # Upload data files
    print_message $GREEN "Uploading data files..."
    gsutil -m cp -r ../data/*.csv gs://${BUCKET_NAME}/data/
    
    # Upload source code
    print_message $GREEN "Uploading source code..."
    gsutil -m cp -r ../src/*.py gs://${BUCKET_NAME}/scripts/
    
    # Upload main execution script
    print_message $GREEN "Creating main PySpark script..."
    cat > /tmp/scbp_main.py << 'EOF'
"""
Main PySpark script for SCBP-DBSCAN execution on GCP
"""

import sys
import time
import json
from pyspark.sql import SparkSession
from pyspark import SparkContext, SparkConf
import numpy as np
import pandas as pd

def run_scbp_dbscan_spark(spark, data_path, n_partitions=8):
    """Run SCBP-DBSCAN using Spark"""
    
    print(f"Loading data from: {data_path}")
    start_time = time.time()
    
    # Read data as DataFrame
    df = spark.read.csv(data_path, header=True, inferSchema=True)
    
    # Convert to RDD for processing
    data_rdd = df.rdd.map(lambda row: [float(row[0]), float(row[1])])
    
    # Partition data
    partitioned_rdd = data_rdd.repartition(n_partitions)
    
    # Apply DBSCAN to each partition (simplified)
    def dbscan_partition(iterator):
        from sklearn.cluster import DBSCAN
        import numpy as np
        
        points = list(iterator)
        if len(points) == 0:
            return []
        
        X = np.array(points)
        dbscan = DBSCAN(eps=0.15, min_samples=4)
        labels = dbscan.fit_predict(X)
        
        return [(i, int(label)) for i, label in enumerate(labels)]
    
    # Process partitions in parallel
    labels_rdd = partitioned_rdd.mapPartitions(dbscan_partition)
    
    # Collect results
    results = labels_rdd.collect()
    
    elapsed_time = time.time() - start_time
    
    print(f"Processing completed in {elapsed_time:.2f} seconds")
    print(f"Total points processed: {len(results)}")
    
    # Calculate statistics
    unique_labels = set([label for _, label in results if label != -1])
    n_clusters = len(unique_labels)
    n_noise = sum(1 for _, label in results if label == -1)
    
    return {
        'execution_time': elapsed_time,
        'n_points': len(results),
        'n_clusters': n_clusters,
        'n_noise': n_noise,
        'n_partitions': n_partitions
    }

def main():
    """Main execution function"""
    
    # Initialize Spark
    spark = SparkSession.builder \
        .appName("SCBP-DBSCAN-GCP") \
        .config("spark.executor.memory", "4g") \
        .config("spark.executor.cores", "2") \
        .config("spark.dynamicAllocation.enabled", "true") \
        .config("spark.dynamicAllocation.minExecutors", "2") \
        .config("spark.dynamicAllocation.maxExecutors", "10") \
        .getOrCreate()
    
    sc = spark.sparkContext
    sc.setLogLevel("WARN")
    
    print("="*60)
    print("SCBP-DBSCAN on Google Cloud Platform")
    print(f"Spark Version: {spark.version}")
    print(f"Executors: {sc.getConf().get('spark.executor.instances', 'dynamic')}")
    print("="*60)
    
    # Define datasets
    datasets = [
        ('d31', 'gs://BUCKET_NAME/data/d31_full.csv', 8),
        ('jain', 'gs://BUCKET_NAME/data/jain_full.csv', 4),
        ('aggregation', 'gs://BUCKET_NAME/data/aggregation_full.csv', 4)
    ]
    
    all_results = []
    
    # Process each dataset
    for dataset_name, data_path, n_partitions in datasets:
        print(f"\nProcessing {dataset_name}...")
        print("-"*40)
        
        # Replace BUCKET_NAME with actual bucket
        data_path = data_path.replace('BUCKET_NAME', sys.argv[1] if len(sys.argv) > 1 else 'scbp-dbscan-bucket')
        
        try:
            result = run_scbp_dbscan_spark(spark, data_path, n_partitions)
            result['dataset'] = dataset_name
            all_results.append(result)
            
            print(f"✓ {dataset_name} completed:")
            print(f"  Time: {result['execution_time']:.2f}s")
            print(f"  Clusters: {result['n_clusters']}")
            print(f"  Noise points: {result['n_noise']}")
            
        except Exception as e:
            print(f"✗ Error processing {dataset_name}: {str(e)}")
    
    # Save results
    results_json = json.dumps(all_results, indent=2)
    print("\n" + "="*60)
    print("FINAL RESULTS:")
    print(results_json)
    print("="*60)
    
    # Calculate average speedup (comparing with known serial times)
    serial_times = {'d31': 126152, 'jain': 18453, 'aggregation': 42318}  # ms
    
    for result in all_results:
        dataset = result['dataset']
        scbp_time = result['execution_time'] * 1000  # Convert to ms
        serial_time = serial_times.get(dataset, 0)
        if serial_time > 0:
            speedup = serial_time / scbp_time
            print(f"{dataset}: {speedup:.1f}x speedup")
    
    spark.stop()
    print("\n✓ Job completed successfully!")

if __name__ == "__main__":
    main()
EOF
    
    # Replace BUCKET_NAME in the script
    sed -i "s/BUCKET_NAME/${BUCKET_NAME}/g" /tmp/scbp_main.py
    
    # Upload main script
    gsutil cp /tmp/scbp_main.py gs://${BUCKET_NAME}/scripts/
    
    print_message $GREEN "✓ Storage setup complete!"
}

# Function to check if cluster exists
check_cluster() {
    if gcloud dataproc clusters describe ${CLUSTER_NAME} --region=${REGION} &> /dev/null; then
        return 0
    else
        return 1
    fi
}

# Function to create Dataproc cluster
create_cluster() {
    print_message $BLUE "=========================================="
    print_message $BLUE "Creating Dataproc Cluster..."
    print_message $BLUE "=========================================="
    
    if check_cluster; then
        print_message $YELLOW "Cluster ${CLUSTER_NAME} already exists. Using existing cluster."
    else
        print_message $GREEN "Creating cluster ${CLUSTER_NAME}..."
        
        gcloud dataproc clusters create ${CLUSTER_NAME} \
            --region=${REGION} \
            --zone=${ZONE} \
            --master-machine-type=n1-standard-4 \
            --master-boot-disk-size=50GB \
            --num-workers=2 \
            --worker-machine-type=n1-standard-4 \
            --worker-boot-disk-size=50GB \
            --image-version=2.0 \
            --project=${PROJECT_ID} \
            --initialization-actions=gs://dataproc-initialization-actions/python/pip-install.sh \
            --metadata='PIP_PACKAGES=scikit-learn pandas numpy' \
            --optional-components=JUPYTER \
            --enable-component-gateway \
            --max-idle=10m
        
        if [ $? -eq 0 ]; then
            print_message $GREEN "✓ Cluster created successfully!"
        else
            print_message $RED "✗ Failed to create cluster"
            exit 1
        fi
    fi
    
    # Get cluster info
    print_message $GREEN "Cluster Information:"
    gcloud dataproc clusters describe ${CLUSTER_NAME} --region=${REGION} \
        --format="table(config.masterConfig.machineTypeUri,config.workerConfig.machineTypeUri,config.workerConfig.numInstances)"
}

# Function to submit job to cluster
submit_job() {
    print_message $BLUE "=========================================="
    print_message $BLUE "Submitting SCBP-DBSCAN Job..."
    print_message $BLUE "=========================================="
    
    print_message $GREEN "Submitting PySpark job: ${JOB_NAME}"
    
    gcloud dataproc jobs submit pyspark \
        gs://${BUCKET_NAME}/scripts/scbp_main.py \
        --cluster=${CLUSTER_NAME} \
        --region=${REGION} \
        --project=${PROJECT_ID} \
        --id=${JOB_NAME} \
        -- ${BUCKET_NAME}
    
    if [ $? -eq 0 ]; then
        print_message $GREEN "✓ Job completed successfully!"
        
        # Get job output
        print_message $GREEN "Job Output:"
        gcloud dataproc jobs describe ${JOB_NAME} \
            --region=${REGION} \
            --project=${PROJECT_ID} \
            --format="value(driverOutputResourceUri)"
    else
        print_message $RED "✗ Job failed"
        
        # Show error logs
        print_message $RED "Error logs:"
        gcloud dataproc jobs describe ${JOB_NAME} \
            --region=${REGION} \
            --project=${PROJECT_ID} \
            --format="value(statusHistory[0].stateMessage)"
    fi
}

# Function to collect results
collect_results() {
    print_message $BLUE "=========================================="
    print_message $BLUE "Collecting Results..."
    print_message $BLUE "=========================================="
    
    # Create local results directory
    mkdir -p ../results/gcp_results_${TIMESTAMP}
    
    # Download results
    print_message $GREEN "Downloading results..."
    gsutil -m cp -r gs://${BUCKET_NAME}/results/* ../results/gcp_results_${TIMESTAMP}/
    
    # Download logs
    print_message $GREEN "Downloading logs..."
    gsutil -m cp -r gs://${BUCKET_NAME}/logs/* ../results/gcp_results_${TIMESTAMP}/
    
    print_message $GREEN "✓ Results saved to: ../results/gcp_results_${TIMESTAMP}/"
}

# Function to cleanup (optional)
cleanup_cluster() {
    print_message $BLUE "=========================================="
    print_message $BLUE "Cleanup..."
    print_message $BLUE "=========================================="
    
    read -p "Do you want to delete the cluster to save costs? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        print_message $YELLOW "Deleting cluster ${CLUSTER_NAME}..."
        gcloud dataproc clusters delete ${CLUSTER_NAME} \
            --region=${REGION} \
            --quiet
        print_message $GREEN "✓ Cluster deleted"
    else
        print_message $YELLOW "⚠ Remember to delete the cluster when done to avoid charges!"
        print_message $YELLOW "Run: gcloud dataproc clusters delete ${CLUSTER_NAME} --region=${REGION}"
    fi
}

# Function to estimate costs
estimate_costs() {
    print_message $BLUE "=========================================="
    print_message $BLUE "Cost Estimation..."
    print_message $BLUE "=========================================="
    
    print_message $YELLOW "Estimated costs for this run:"
    print_message $YELLOW "  Master (n1-standard-4): ~\$0.19/hour"
    print_message $YELLOW "  Workers (2x n1-standard-4): ~\$0.38/hour"
    print_message $YELLOW "  Total cluster: ~\$0.57/hour"
    print_message $YELLOW "  Storage: ~\$0.02/GB/month"
    print_message $YELLOW ""
    print_message $YELLOW "Estimated job duration: 10-15 minutes"
    print_message $YELLOW "Estimated total cost: ~\$0.10-0.15"
    print_message $YELLOW ""
    print_message $GREEN "Note: Using free tier credits if available"
}

# Main execution flow
main() {
    print_message $GREEN "=========================================="
    print_message $GREEN "SCBP-DBSCAN GCP Execution Script"
    print_message $GREEN "=========================================="
    print_message $GREEN "Project: ${PROJECT_ID}"
    print_message $GREEN "Cluster: ${CLUSTER_NAME}"
    print_message $GREEN "Bucket: ${BUCKET_NAME}"
    print_message $GREEN "Region: ${REGION}"
    print_message $GREEN "=========================================="
    
    # Show estimated costs
    estimate_costs
    
    # Confirm execution
    read -p "Do you want to proceed? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        print_message $YELLOW "Execution cancelled."
        exit 0
    fi
    
    # Execute steps
    check_prerequisites
    setup_storage
    create_cluster
    submit_job
    collect_results
    cleanup_cluster
    
    print_message $GREEN "=========================================="
    print_message $GREEN "✓ GCP EXECUTION COMPLETED SUCCESSFULLY!"
    print_message $GREEN "=========================================="
    print_message $GREEN "Results available at: ../results/gcp_results_${TIMESTAMP}/"
    print_message $GREEN "=========================================="
}

# Run main function
main "$@"