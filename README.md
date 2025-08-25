# Falcon - Real-Time Fraud Detection on AWS

A production-ready fraud detection system that ingests transactions, engineers features, trains models, and provides real-time inference with comprehensive monitoring.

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

## Features

- **Real-time Inference**: FastAPI service with SageMaker endpoints
- **Batch Processing**: Daily batch inference for historical data
- **Feature Engineering**: Automated feature creation and validation
- **Model Monitoring**: Data drift detection and model performance tracking
- **Scalable Architecture**: AWS-native services with cost optimization
- **Security**: IAM roles, VPC endpoints, encrypted storage

## Quick Start

1. **Setup AWS Environment**
   ```bash
   cp .env.template .env
   # Edit .env with your AWS account details
   ```

2. **Bootstrap Infrastructure**
   ```bash
   chmod +x scripts/bootstrap_aws.sh
   ./scripts/bootstrap_aws.sh
   ```

3. **Download Dataset**
   ```bash
   chmod +x scripts/download_dataset.sh
   ./scripts/download_dataset.sh
   ```

4. **Deploy Infrastructure**
   ```bash
   cd infra/terraform
   terraform init
   terraform plan
   terraform apply
   ```

5. **Train and Deploy Model**
   ```bash
   python pipelines/sagemaker/pipeline.py
   ```

6. **Deploy API Service**
   ```bash
   cd services/api
   docker build -t falcon-api .
   docker push <ecr-repo>
   ```

## Project Structure

```
falcon/
├── infra/terraform/          # Infrastructure as Code
├── services/api/             # FastAPI service
├── pipelines/sagemaker/      # ML training pipeline
├── data/                     # Data generators and schemas
├── notebooks/                # EDA and analysis
├── scripts/                  # Utility scripts
└── .github/workflows/        # CI/CD pipelines
```

## API Endpoints

- `POST /v1/predict` - Real-time fraud prediction
- `GET /health` - Service health check
- `GET /v1/metrics/daily` - Model performance metrics

## Monitoring

- **Model Performance**: SageMaker Model Monitor
- **Data Drift**: Automated drift detection
- **Infrastructure**: CloudWatch dashboards
- **Security**: CloudTrail logging

## Cost Optimization

- S3 lifecycle policies for data retention
- SageMaker endpoint auto-scaling
- Spot instances for training
- VPC endpoints to reduce NAT gateway costs

## Security

- IAM roles with least privilege
- S3 bucket encryption (SSE-S3/KMS)
- VPC-only SageMaker endpoints
- API Gateway authentication

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License - see LICENSE file for details
