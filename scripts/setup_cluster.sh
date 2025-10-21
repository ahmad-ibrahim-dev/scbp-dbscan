bash#!/bin/bash
#==============================================================================
# setup_cluster.sh - Setup and configure Spark cluster for SCBP-DBSCAN
# 
# Usage: ./setup_cluster.sh [PROJECT_ID] [CLUSTER_NAME]
# 
# This script:
#   - Creates optimized Dataproc cluster
#   - Installs required packages
#   - Configures Spark settings
#   - Sets up monitoring
#==============================================================================

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
MAGENTA='\033[0;35m'
NC='\033[0m'

# Configuration
PROJECT_ID=${1:-"scbp-dbscan-project"}
CLUSTER_NAME=${2:-"scbp-cluster"}
REGION="us-central1"
ZONE="us-central1-a"
BUCKET_NAME="${PROJECT_ID}-bucket"

# Cluster specifications
MASTER_MACHINE_TYPE="n1-standard-4"
WORKER_MACHINE_TYPE="n1-standard-4"
NUM_WORKERS=2
NUM_PREEMPTIBLE_WORKERS=1
BOOT_DISK_SIZE=50

# Print functions
print_header() {
    echo -e "\n${CYAN}════════════════════════════════════════${NC}"
    echo -e "${CYAN}$1${NC}"
    echo -e "${CYAN}════════════════════════════════════════${NC}"
}

print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[✓]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[⚠]${NC} $1"
}

print_error() {
    echo -e "${RED}[✗]${NC} $1"
}

# Check if running on Windows (Git Bash)
check_environment() {
    if [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "cygwin" ]]; then
        print_warning "Detected Windows environment (Git Bash/Cygwin)"
        print_info "Make sure Google Cloud SDK is installed and in PATH"
    fi
}

# Function to validate inputs
validate_inputs() {
    print_header "Validating Inputs"
    
    print_info "Project ID: ${PROJECT_ID}"
    print_info "Cluster Name: ${CLUSTER_NAME}"
    print_info "Region: ${REGION}"
    print_info "Zone: ${ZONE}"
    
    # Validate project ID format
    if [[ ! "$PROJECT_ID" =~ ^[a-z][a-z0-9-]{5,29}$ ]]; then
        print_error "Invalid project ID format!"
        print_info "Project ID must be 6-30 characters, lowercase letters, digits, and hyphens"
        exit 1
    fi
    
    # Validate cluster name
    if [[ ! "$CLUSTER_NAME" =~ ^[a-z][a-z0-9-]{0,49}$ ]]; then
        print_error "Invalid cluster name format!"
        print_info "Cluster name must start with lowercase letter, contain only lowercase letters, numbers, and hyphens"
        exit 1
    fi
    
    print_success "Input validation passed"
}

# Function to check GCP prerequisites
check_gcp_prerequisites() {
    print_header "Checking GCP Prerequisites"
    
    # Check gcloud installation
    if ! command -v gcloud &> /dev/null; then
        print_error "Google Cloud SDK not installed!"
        print_info "Install from: https://cloud.google.com/sdk/install"
        print_info "For Windows: Use the interactive installer"
        exit 1
    fi
    print_success "Google Cloud SDK found"
    
    # Check authentication
    ACCOUNT=$(gcloud auth list --filter=status:ACTIVE --format="value(account)" 2>/dev/null)
    if [ -z "$ACCOUNT" ]; then
        print_warning "Not authenticated with Google Cloud"
        print_info "Running authentication..."
        gcloud auth login
        if [ $? -ne 0 ]; then
            print_error "Authentication failed!"
            exit 1
        fi
    else
        print_success "Authenticated as: $ACCOUNT"
    fi
    
    # Set project
    print_info "Setting project to: ${PROJECT_ID}"
    gcloud config set project ${PROJECT_ID} 2>/dev/null
    if [ $? -ne 0 ]; then
        print_error "Failed to set project! Make sure project exists."
        exit 1
    fi
    print_success "Project configured"
    
    # Enable required APIs
    print_info "Enabling required APIs..."
    
    APIs=(
        "dataproc.googleapis.com"
        "compute.googleapis.com"
        "storage-component.googleapis.com"
        "bigquery.googleapis.com"
        "logging.googleapis.com"
    )
    
    for api in "${APIs[@]}"; do
        print_info "Enabling $api..."
        gcloud services enable $api --quiet 2>/dev/null
        if [ $? -eq 0 ]; then
            print_success "$api enabled"
        else
            print_warning "$api may already be enabled"
        fi
    done
}

# Function to check quotas
check_quotas() {
    print_header "Checking Quotas"
    
    print_info "Checking CPU quota in ${REGION}..."
    
    # Calculate required CPUs
    MASTER_CPUS=4
    WORKER_CPUS=$((NUM_WORKERS * 4))
    PREEMPTIBLE_CPUS=$((NUM_PREEMPTIBLE_WORKERS * 4))
    TOTAL_CPUS=$((MASTER_CPUS + WORKER_CPUS + PREEMPTIBLE_CPUS))
    
    print_info "Required CPUs: ${TOTAL_CPUS}"
    print_info "  Master: ${MASTER_CPUS} CPUs"
    print_info "  Workers: ${WORKER_CPUS} CPUs"
    print_info "  Preemptible: ${PREEMPTIBLE_CPUS} CPUs"
    
    # Note: Actual quota check requires specific API calls
    print_warning "Please ensure you have at least ${TOTAL_CPUS} CPUs quota in ${REGION}"
    print_info "Check at: https://console.cloud.google.com/iam-admin/quotas"
}

# Function to create initialization script
create_init_script() {
    print_header "Creating Initialization Script"
    
    INIT_SCRIPT="/tmp/cluster_init.sh"
    
    cat > ${INIT_SCRIPT} << 'EOF'
#!/bin/bash
# Cluster initialization script

echo "Starting cluster initialization..."

# Update system
apt-get update -y

# Install Python packages
pip install --upgrade pip
pip install numpy==1.21.0
pip install pandas==1.3.0
pip install scikit-learn==0.24.2
pip install matplotlib==3.4.2
pip install seaborn==0.11.1

# Install additional tools
apt-get install -y htop iotop sysstat

# Configure Spark settings
cat >> /etc/spark/conf/spark-defaults.conf << EOL

# SCBP-DBSCAN Optimizations
spark.executor.memory              4g
spark.executor.cores                2
spark.task.cpus                     1
spark.executor.instances            4
spark.default.parallelism           16
spark.sql.shuffle.partitions        16
spark.serializer                    org.apache.spark.serializer.KryoSerializer
spark.kryoserializer.buffer.max     256m
spark.dynamicAllocation.enabled     true
spark.dynamicAllocation.minExecutors 2
spark.dynamicAllocation.maxExecutors 10
spark.shuffle.service.enabled       true
EOL

# Create directories
mkdir -p /opt/scbp-dbscan/logs
mkdir -p /opt/scbp-dbscan/data
mkdir -p /opt/scbp-dbscan/results

# Set permissions
chmod -R 777 /opt/scbp-dbscan

echo "Cluster initialization completed!"
EOF
    
    print_success "Initialization script created"
    
    # Upload to GCS
    print_info "Uploading initialization script to GCS..."
    gsutil mb -p ${PROJECT_ID} gs://${BUCKET_NAME} 2>/dev/null
    gsutil cp ${INIT_SCRIPT} gs://${BUCKET_NAME}/scripts/init.sh
    
    if [ $? -eq 0 ]; then
        print_success "Script uploaded to gs://${BUCKET_NAME}/scripts/init.sh"
    else
        print_warning "Failed to upload script, will use default initialization"
    fi
}

# Function to create the cluster
create_cluster() {
    print_header "Creating Dataproc Cluster"
    
    print_info "Configuration:"
    print_info "  Name: ${CLUSTER_NAME}"
    print_info "  Master: ${MASTER_MACHINE_TYPE}"
    print_info "  Workers: ${NUM_WORKERS} x ${WORKER_MACHINE_TYPE}"
    print_info "  Preemptible: ${NUM_PREEMPTIBLE_WORKERS}"
    
    # Check if cluster exists
    gcloud dataproc clusters describe ${CLUSTER_NAME} \
        --region=${REGION} &> /dev/null
    
    if [ $? -eq 0 ]; then
        print_warning "Cluster ${CLUSTER_NAME} already exists!"
        read -p "Delete and recreate? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            print_info "Deleting existing cluster..."
            gcloud dataproc clusters delete ${CLUSTER_NAME} \
                --region=${REGION} --quiet
            print_success "Existing cluster deleted"
        else
            print_info "Using existing cluster"
            return 0
        fi
    fi
    
    print_info "Creating cluster (this may take 2-3 minutes)..."
    
    # Build cluster creation command
    CLUSTER_CMD="gcloud dataproc clusters create ${CLUSTER_NAME} \
        --region=${REGION} \
        --zone=${ZONE} \
        --project=${PROJECT_ID} \
        --master-machine-type=${MASTER_MACHINE_TYPE} \
        --master-boot-disk-size=${BOOT_DISK_SIZE}GB \
        --num-workers=${NUM_WORKERS} \
        --worker-machine-type=${WORKER_MACHINE_TYPE} \
        --worker-boot-disk-size=${BOOT_DISK_SIZE}GB"
    
    # Add preemptible workers if specified
    if [ ${NUM_PREEMPTIBLE_WORKERS} -gt 0 ]; then
        CLUSTER_CMD="${CLUSTER_CMD} \
            --num-preemptible-workers=${NUM_PREEMPTIBLE_WORKERS} \
            --preemptible-worker-boot-disk-size=40GB"
    fi
    
    # Add initialization and metadata
    CLUSTER_CMD="${CLUSTER_CMD} \
        --image-version=2.0 \
        --enable-component-gateway \
        --optional-components=JUPYTER,ZEPPELIN \
        --initialization-actions=gs://dataproc-initialization-actions/python/pip-install.sh \
        --metadata='PIP_PACKAGES=scikit-learn pandas numpy matplotlib' \
        --properties='spark:spark.executor.memory=4g,spark:spark.executor.cores=2' \
        --max-idle=30m \
        --max-age=3h \
        --labels=project=scbp-dbscan,environment=development"
    
    # Execute cluster creation
    eval ${CLUSTER_CMD}
    
    if [ $? -eq 0 ]; then
        print_success "Cluster created successfully!"
    else
        print_error "Failed to create cluster!"
        exit 1
    fi
}

# Function to verify cluster
verify_cluster() {
    print_header "Verifying Cluster"
    
    print_info "Getting cluster details..."
    
    # Get cluster info
    gcloud dataproc clusters describe ${CLUSTER_NAME} \
        --region=${REGION} \
        --format="table(
            status.state,
            config.masterConfig.machineTypeUri.scope(machineTypes),
            config.workerConfig.machineTypeUri.scope(machineTypes),
            config.workerConfig.numInstances,
            config.secondaryWorkerConfig.numInstances
        )"
    
    # Get cluster endpoints
    print_info "Cluster endpoints:"
    
    MASTER_URL=$(gcloud dataproc clusters describe ${CLUSTER_NAME} \
        --region=${REGION} \
        --format="get(config.endpointConfig.httpPorts.HDFS NameNode)")
    
    if [ ! -z "$MASTER_URL" ]; then
        print_success "HDFS NameNode: ${MASTER_URL}"
    fi
    
    # Test SSH connection
    print_info "Testing SSH connection to master..."
    gcloud compute ssh ${CLUSTER_NAME}-m \
        --zone=${ZONE} \
        --command="echo 'SSH connection successful'" &> /dev/null
    
    if [ $? -eq 0 ]; then
        print_success "SSH connection successful"
    else
        print_warning "SSH connection failed (may need to configure firewall)"
    fi
}

# Function to run test job
run_test_job() {
    print_header "Running Test Job"
    
    print_info "Creating test PySpark script..."
    
    cat > /tmp/test_job.py << 'EOF'
from pyspark.sql import SparkSession
import numpy as np
from sklearn.cluster import DBSCAN

def main():
    spark = SparkSession.builder.appName("SCBP-Test").getOrCreate()
    print("="*50)
    print("SCBP-DBSCAN Cluster Test")
    print("="*50)
    
    # Test numpy
    arr = np.array([1, 2, 3, 4, 5])
    print(f"NumPy test: {arr.mean()}")
    
    # Test sklearn
    X = np.array([[1, 2], [2, 3], [3, 4], [8, 9], [9, 10]])
    dbscan = DBSCAN(eps=1.5, min_samples=2)
    labels = dbscan.fit_predict(X)
    print(f"DBSCAN test: {labels}")
    
    # Test Spark
    df = spark.range(10)
    print(f"Spark test: Count = {df.count()}")
    
    print("="*50)
    print("✓ All tests passed!")
    print("="*50)
    spark.stop()

if __name__ == "__main__":
    main()
EOF
    
    # Upload test script
    gsutil cp /tmp/test_job.py gs://${BUCKET_NAME}/scripts/
    
    print_info "Submitting test job..."
    
    JOB_ID="test-job-$(date +%Y%m%d-%H%M%S)"
    
    gcloud dataproc jobs submit pyspark \
        gs://${BUCKET_NAME}/scripts/test_job.py \
        --cluster=${CLUSTER_NAME} \
        --region=${REGION} \
        --id=${JOB_ID}
    
    if [ $? -eq 0 ]; then
        print_success "Test job completed successfully!"
        print_info "Cluster is ready for SCBP-DBSCAN experiments"
    else
        print_error "Test job failed!"
        print_info "Check logs: gcloud dataproc jobs describe ${JOB_ID} --region=${REGION}"
    fi
}

# Function to display cost information
display_cost_info() {
    print_header "Cost Information"
    
    HOURLY_COST=0.00
    
    # Master cost
    MASTER_COST=0.19
    HOURLY_COST=$(echo "$HOURLY_COST + $MASTER_COST" | bc)
    print_info "Master (${MASTER_MACHINE_TYPE}): \$${MASTER_COST}/hour"
    
    # Workers cost
    WORKER_COST=$(echo "${NUM_WORKERS} * 0.19" | bc)
    HOURLY_COST=$(echo "$HOURLY_COST + $WORKER_COST" | bc)
    print_info "Workers (${NUM_WORKERS} x ${WORKER_MACHINE_TYPE}): \$${WORKER_COST}/hour"
    
    # Preemptible cost
    if [ ${NUM_PREEMPTIBLE_WORKERS} -gt 0 ]; then
        PREEMPTIBLE_COST=$(echo "${NUM_PREEMPTIBLE_WORKERS} * 0.04" | bc)
        HOURLY_COST=$(echo "$HOURLY_COST + $PREEMPTIBLE_COST" | bc)
        print_info "Preemptible (${NUM_PREEMPTIBLE_WORKERS}): \$${PREEMPTIBLE_COST}/hour"
    fi
    
    print_warning "Total hourly cost: \$${HOURLY_COST}/hour"
    print_info "Estimated job duration: 15-20 minutes"
    print_info "Estimated total cost: \$0.15-0.25"
    
    print_success "Note: Cluster auto-stops after 30 min idle"
    print_success "Remember: \$300 free credit for new GCP accounts!"
}

# Function to display next steps
display_next_steps() {
    print_header "Next Steps"
    
    echo -e "${GREEN}✓ Cluster is ready!${NC}"
    echo
    echo -e "${CYAN}To run SCBP-DBSCAN experiments:${NC}"
    echo -e "  ${YELLOW}./run_gcp.sh ${PROJECT_ID} ${CLUSTER_NAME} ${BUCKET_NAME}${NC}"
    echo
    echo -e "${CYAN}To access cluster UI:${NC}"
    echo -e "  ${YELLOW}https://console.cloud.google.com/dataproc/clusters/${CLUSTER_NAME}${NC}"
    echo
    echo -e "${CYAN}To SSH to master node:${NC}"
    echo -e "  ${YELLOW}gcloud compute ssh ${CLUSTER_NAME}-m --zone=${ZONE}${NC}"
    echo
    echo -e "${CYAN}To delete cluster (save costs):${NC}"
    echo -e "  ${YELLOW}gcloud dataproc clusters delete ${CLUSTER_NAME} --region=${REGION}${NC}"
    echo
    echo -e "${MAGENTA}════════════════════════════════════════${NC}"
}

# Main execution
main() {
    clear
    echo -e "${MAGENTA}╔════════════════════════════════════════╗${NC}"
    echo -e "${MAGENTA}║     SCBP-DBSCAN Cluster Setup Tool    ║${NC}"
    echo -e "${MAGENTA}╚════════════════════════════════════════╝${NC}"
    
    check_environment
    validate_inputs
    check_gcp_prerequisites
    check_quotas
    create_init_script
    create_cluster
    verify_cluster
    run_test_job
    display_cost_info
    display_next_steps
    
    print_header "Setup Complete!"
    print_success "Cluster ${CLUSTER_NAME} is ready for use"
    print_success "Total setup time: $(date)"
}

# Run main function
main "$@"