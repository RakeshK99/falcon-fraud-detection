# Falcon Fraud Detection - Deployment Guide

This guide walks you through deploying the Falcon fraud detection system on AWS.

## Prerequisites

- AWS CLI installed and configured
- Terraform >= 1.0 installed
- Docker installed
- Python 3.11+
- Kaggle CLI configured (for dataset download)

## Quick Start

### 1. Clone and Setup

```bash
git clone <repository-url>
cd falconguard
```

### 2. Bootstrap AWS Resources

```bash
# Run the bootstrap script to create initial AWS resources
./scripts/bootstrap_aws.sh
```

This script will:
- Create S3 buckets for data storage
- Set up IAM roles and policies
- Create ECR repository
- Configure CloudWatch log groups
- Generate environment configuration

### 3. Download Dataset

```bash
# Download the credit card fraud dataset
./scripts/download_dataset.sh
```

### 4. Deploy Infrastructure

```bash
cd infra/terraform
terraform init
terraform plan -var-file=../../.env
terraform apply -var-file=../../.env
```

### 5. Train and Deploy Model

```bash
cd ../../pipelines/sagemaker
python pipeline.py
```

### 6. Deploy API Service

```bash
cd ../../services/api
docker build -t falconguard-api .
docker tag falconguard-api:latest <ecr-repo-url>:latest
docker push <ecr-repo-url>:latest
```

## Architecture Overview

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Sources  │───▶│   S3 Storage    │───▶│  SageMaker      │
│   (Kaggle,      │    │   (Raw/Proc)    │    │  Training       │
│    Synthetic)   │    │                 │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │                       │
                                ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   FastAPI       │◀───│   SageMaker     │◀───│  Model Registry │
│   Service       │    │   Endpoint      │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │
                                ▼
                       ┌─────────────────┐
                       │   Monitoring    │
                       │   (CloudWatch)  │
                       └─────────────────┘
```

## Components

### 1. Data Pipeline
- **S3 Buckets**: Raw and processed data storage
- **Synthetic Generator**: Real-time transaction simulation
- **Data Schema**: JSON schema for validation

### 2. ML Pipeline
- **SageMaker Pipeline**: Automated training workflow
- **Preprocessing**: Data cleaning and feature engineering
- **Training**: XGBoost model with class imbalance handling
- **Evaluation**: Comprehensive model metrics
- **Inference**: Real-time prediction endpoint

### 3. API Service
- **FastAPI**: High-performance web framework
- **Docker**: Containerized deployment
- **ECS Fargate**: Serverless container orchestration
- **API Gateway**: Managed API service

### 4. Infrastructure
- **Terraform**: Infrastructure as Code
- **VPC**: Network isolation
- **IAM**: Least privilege access
- **CloudWatch**: Monitoring and logging

## Configuration

### Environment Variables

Create a `.env` file with the following variables:

```bash
AWS_REGION=us-east-2
S3_BUCKET_RAW=falconguard-raw-<uid>
S3_BUCKET_PROC=falconguard-processed-<uid>
SM_EXECUTION_ROLE=arn:aws:iam::<acct>:role/FalconGuardSageMakerRole
ECR_REPO=falconguard-api
SM_ENDPOINT_NAME=falconguard-xgb-realtime
```

### AWS Credentials

Ensure your AWS credentials are configured:

```bash
aws configure
```

## API Usage

### Single Transaction Prediction

```bash
curl -X POST "https://<api-gateway-url>/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Time": 0,
    "V1": -1.3598071336738,
    "V2": -0.0727811733098497,
    "V3": 2.53634673796914,
    "V4": 1.37815522427443,
    "V5": -0.338320769942518,
    "V6": 0.462387777762292,
    "V7": 0.239598554061257,
    "V8": 0.0986979012610507,
    "V9": 0.363786969611213,
    "V10": 0.0907941719789316,
    "V11": -0.551599533260813,
    "V12": -0.617800855762348,
    "V13": -0.991389847235408,
    "V14": -0.311169353699879,
    "V15": 1.46817697209427,
    "V16": -0.470400525259478,
    "V17": 0.207971241929242,
    "V18": 0.0257905801985591,
    "V19": 0.403992960255733,
    "V20": 0.251412098239705,
    "V21": -0.018306777944153,
    "V22": 0.277837575020899,
    "V23": -0.110473910188767,
    "V24": 0.0669280749146731,
    "V25": 0.128539358273528,
    "V26": -0.189114843888824,
    "V27": 0.133558376740387,
    "V28": -0.0210530534538215,
    "Amount": 149.62,
    "transaction_id": "txn_12345"
  }'
```

### Batch Prediction

```bash
curl -X POST "https://<api-gateway-url>/api/v1/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "transactions": [
      {
        "Time": 0,
        "V1": -1.3598071336738,
        "V2": -0.0727811733098497,
        "V3": 2.53634673796914,
        "V4": 1.37815522427443,
        "V5": -0.338320769942518,
        "V6": 0.462387777762292,
        "V7": 0.239598554061257,
        "V8": 0.0986979012610507,
        "V9": 0.363786969611213,
        "V10": 0.0907941719789316,
        "V11": -0.551599533260813,
        "V12": -0.617800855762348,
        "V13": -0.991389847235408,
        "V14": -0.311169353699879,
        "V15": 1.46817697209427,
        "V16": -0.470400525259478,
        "V17": 0.207971241929242,
        "V18": 0.0257905801985591,
        "V19": 0.403992960255733,
        "V20": 0.251412098239705,
        "V21": -0.018306777944153,
        "V22": 0.277837575020899,
        "V23": -0.110473910188767,
        "V24": 0.0669280749146731,
        "V25": 0.128539358273528,
        "V26": -0.189114843888824,
        "V27": 0.133558376740387,
        "V28": -0.0210530534538215,
        "Amount": 149.62,
        "transaction_id": "txn_12345"
      }
    ],
    "batch_id": "batch_001"
  }'
```

### Health Check

```bash
curl "https://<api-gateway-url>/api/v1/health"
```

## Monitoring

### CloudWatch Dashboards

- **API Metrics**: Request count, latency, error rates
- **SageMaker Metrics**: Endpoint performance, model accuracy
- **Infrastructure**: CPU, memory, network usage

### Model Monitoring

- **Data Drift**: Automatic detection of feature distribution changes
- **Model Performance**: Accuracy, precision, recall tracking
- **Prediction Drift**: Monitoring prediction distribution changes

### Logs

- **Application Logs**: `/aws/falcon/api-logs`
- **SageMaker Logs**: `/aws/falcon/sagemaker-logs`
- **ECS Logs**: `/aws/falcon/ecs-logs`

## Cost Optimization

### SageMaker
- Use Spot instances for training
- Auto-scaling for endpoints
- Data capture sampling (configurable)

### ECS
- Fargate for serverless containers
- Auto-scaling based on CPU/memory
- Spot capacity for cost savings

### S3
- Lifecycle policies for data retention
- Intelligent tiering for cost optimization
- Compression for storage efficiency

## Security

### Network Security
- VPC with private subnets
- Security groups with least privilege
- VPC endpoints for AWS services

### Data Security
- S3 bucket encryption (SSE-S3)
- IAM roles with minimal permissions
- CloudTrail for audit logging

### Application Security
- Input validation with Pydantic
- Rate limiting on API Gateway
- HTTPS/TLS encryption

## Troubleshooting

### Common Issues

1. **SageMaker Endpoint Not Responding**
   - Check endpoint status in SageMaker console
   - Verify IAM permissions
   - Check CloudWatch logs

2. **API Gateway Timeout**
   - Increase timeout settings
   - Check ECS service health
   - Verify VPC connectivity

3. **Data Pipeline Issues**
   - Check S3 bucket permissions
   - Verify IAM roles
   - Review CloudWatch logs

### Debug Commands

```bash
# Check SageMaker endpoint status
aws sagemaker describe-endpoint --endpoint-name falconguard-xgb-realtime

# Check ECS service status
aws ecs describe-services --cluster falcon-cluster --services falcon-api-service

# Check CloudWatch logs
aws logs tail /aws/falcon/api-logs --follow

# Test API locally
cd services/api
uvicorn app.main:app --reload
```

## Scaling

### Horizontal Scaling
- ECS auto-scaling based on CPU/memory
- SageMaker endpoint auto-scaling
- API Gateway throttling

### Vertical Scaling
- Increase ECS task CPU/memory
- Upgrade SageMaker instance types
- Optimize model performance

## Backup and Recovery

### Data Backup
- S3 versioning enabled
- Cross-region replication (optional)
- Regular data snapshots

### Infrastructure Recovery
- Terraform state in S3
- Infrastructure as Code
- Automated deployment pipelines

## Support

For issues and questions:
1. Check CloudWatch logs
2. Review this documentation
3. Open an issue in the repository
4. Contact the development team

## License

This project is licensed under the MIT License - see the LICENSE file for details.
