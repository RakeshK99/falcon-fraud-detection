#!/bin/bash

# Falcon Fraud Detection - AWS Bootstrap Script
# This script sets up initial AWS resources needed for the project

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
AWS_REGION=${AWS_REGION:-"us-east-2"}
PROJECT_NAME="falconguard"
ENVIRONMENT=${ENVIRONMENT:-"dev"}

# Generate unique identifier
UNIQUE_ID=$(date +%s | sha256sum | head -c 8)

echo -e "${BLUE}🚀 Falcon Fraud Detection - AWS Bootstrap${NC}"
echo -e "${BLUE}==========================================${NC}"
echo "Region: $AWS_REGION"
echo "Environment: $ENVIRONMENT"
echo "Unique ID: $UNIQUE_ID"
echo ""

# Check AWS CLI
if ! command -v aws &> /dev/null; then
    echo -e "${RED}❌ AWS CLI is not installed. Please install it first.${NC}"
    exit 1
fi

# Check AWS credentials
if ! aws sts get-caller-identity &> /dev/null; then
    echo -e "${RED}❌ AWS credentials not configured. Please run 'aws configure' first.${NC}"
    exit 1
fi

echo -e "${GREEN}✅ AWS credentials verified${NC}"

# Create S3 buckets
echo -e "${YELLOW}📦 Creating S3 buckets...${NC}"

RAW_BUCKET="${PROJECT_NAME}-raw-${UNIQUE_ID}"
PROC_BUCKET="${PROJECT_NAME}-processed-${UNIQUE_ID}"
TERRAFORM_BUCKET="${PROJECT_NAME}-terraform-${UNIQUE_ID}"

aws s3 mb s3://$RAW_BUCKET --region $AWS_REGION
aws s3 mb s3://$PROC_BUCKET --region $AWS_REGION
aws s3 mb s3://$TERRAFORM_BUCKET --region $AWS_REGION

# Enable versioning
aws s3api put-bucket-versioning --bucket $RAW_BUCKET --versioning-configuration Status=Enabled
aws s3api put-bucket-versioning --bucket $PROC_BUCKET --versioning-configuration Status=Enabled
aws s3api put-bucket-versioning --bucket $TERRAFORM_BUCKET --versioning-configuration Status=Enabled

# Enable encryption
aws s3api put-bucket-encryption --bucket $RAW_BUCKET --server-side-encryption-configuration '{
    "Rules": [
        {
            "ApplyServerSideEncryptionByDefault": {
                "SSEAlgorithm": "AES256"
            }
        }
    ]
}'

aws s3api put-bucket-encryption --bucket $PROC_BUCKET --server-side-encryption-configuration '{
    "Rules": [
        {
            "ApplyServerSideEncryptionByDefault": {
                "SSEAlgorithm": "AES256"
            }
        }
    ]
}'

aws s3api put-bucket-encryption --bucket $TERRAFORM_BUCKET --server-side-encryption-configuration '{
    "Rules": [
        {
            "ApplyServerSideEncryptionByDefault": {
                "SSEAlgorithm": "AES256"
            }
        }
    ]
}'

echo -e "${GREEN}✅ S3 buckets created and configured${NC}"

# Create IAM roles
echo -e "${YELLOW}🔐 Creating IAM roles...${NC}"

# SageMaker execution role
SAGEMAKER_ROLE_NAME="${PROJECT_NAME}-sagemaker-role-${ENVIRONMENT}"
SAGEMAKER_POLICY_NAME="${PROJECT_NAME}-sagemaker-policy-${ENVIRONMENT}"

# Create SageMaker execution role
aws iam create-role \
    --role-name $SAGEMAKER_ROLE_NAME \
    --assume-role-policy-document '{
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {
                    "Service": "sagemaker.amazonaws.com"
                },
                "Action": "sts:AssumeRole"
            }
        ]
    }'

# Create SageMaker policy
aws iam create-policy \
    --policy-name $SAGEMAKER_POLICY_NAME \
    --policy-document '{
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": [
                    "s3:GetObject",
                    "s3:PutObject",
                    "s3:DeleteObject",
                    "s3:ListBucket"
                ],
                "Resource": [
                    "arn:aws:s3:::'$RAW_BUCKET'",
                    "arn:aws:s3:::'$RAW_BUCKET'/*",
                    "arn:aws:s3:::'$PROC_BUCKET'",
                    "arn:aws:s3:::'$PROC_BUCKET'/*"
                ]
            },
            {
                "Effect": "Allow",
                "Action": [
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents"
                ],
                "Resource": "*"
            },
            {
                "Effect": "Allow",
                "Action": [
                    "ecr:GetAuthorizationToken",
                    "ecr:BatchCheckLayerAvailability",
                    "ecr:GetDownloadUrlForLayer",
                    "ecr:BatchGetImage"
                ],
                "Resource": "*"
            }
        ]
    }'

# Attach policy to role
aws iam attach-role-policy \
    --role-name $SAGEMAKER_ROLE_NAME \
    --policy-arn arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):policy/$SAGEMAKER_POLICY_NAME

# ECS task execution role
ECS_TASK_EXEC_ROLE_NAME="${PROJECT_NAME}-ecs-task-exec-role-${ENVIRONMENT}"
ECS_TASK_EXEC_POLICY_NAME="${PROJECT_NAME}-ecs-task-exec-policy-${ENVIRONMENT}"

aws iam create-role \
    --role-name $ECS_TASK_EXEC_ROLE_NAME \
    --assume-role-policy-document '{
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {
                    "Service": "ecs-tasks.amazonaws.com"
                },
                "Action": "sts:AssumeRole"
            }
        ]
    }'

aws iam create-policy \
    --policy-name $ECS_TASK_EXEC_POLICY_NAME \
    --policy-document '{
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": [
                    "ecr:GetAuthorizationToken",
                    "ecr:BatchCheckLayerAvailability",
                    "ecr:GetDownloadUrlForLayer",
                    "ecr:BatchGetImage"
                ],
                "Resource": "*"
            },
            {
                "Effect": "Allow",
                "Action": [
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents"
                ],
                "Resource": "*"
            }
        ]
    }'

aws iam attach-role-policy \
    --role-name $ECS_TASK_EXEC_ROLE_NAME \
    --policy-arn arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):policy/$ECS_TASK_EXEC_POLICY_NAME

# ECS task role
ECS_TASK_ROLE_NAME="${PROJECT_NAME}-ecs-task-role-${ENVIRONMENT}"
ECS_TASK_POLICY_NAME="${PROJECT_NAME}-ecs-task-policy-${ENVIRONMENT}"

aws iam create-role \
    --role-name $ECS_TASK_ROLE_NAME \
    --assume-role-policy-document '{
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {
                    "Service": "ecs-tasks.amazonaws.com"
                },
                "Action": "sts:AssumeRole"
            }
        ]
    }'

aws iam create-policy \
    --policy-name $ECS_TASK_POLICY_NAME \
    --policy-document '{
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": [
                    "sagemaker:InvokeEndpoint"
                ],
                "Resource": "*"
            },
            {
                "Effect": "Allow",
                "Action": [
                    "s3:GetObject",
                    "s3:PutObject"
                ],
                "Resource": [
                    "arn:aws:s3:::'$PROC_BUCKET'/*"
                ]
            }
        ]
    }'

aws iam attach-role-policy \
    --role-name $ECS_TASK_ROLE_NAME \
    --policy-arn arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):policy/$ECS_TASK_POLICY_NAME

echo -e "${GREEN}✅ IAM roles created${NC}"

# Create ECR repository
echo -e "${YELLOW}🐳 Creating ECR repository...${NC}"

ECR_REPO_NAME="${PROJECT_NAME}-api-${ENVIRONMENT}"

aws ecr create-repository \
    --repository-name $ECR_REPO_NAME \
    --region $AWS_REGION

echo -e "${GREEN}✅ ECR repository created${NC}"

# Create CloudWatch log groups
echo -e "${YELLOW}📊 Creating CloudWatch log groups...${NC}"

aws logs create-log-group --log-group-name "/aws/falcon/api-logs" --region $AWS_REGION
aws logs create-log-group --log-group-name "/aws/falcon/sagemaker-logs" --region $AWS_REGION
aws logs create-log-group --log-group-name "/aws/falcon/ecs-logs" --region $AWS_REGION

echo -e "${GREEN}✅ CloudWatch log groups created${NC}"

# Generate environment file
echo -e "${YELLOW}📝 Generating environment file...${NC}"

cat > .env << EOF
AWS_REGION=$AWS_REGION
S3_BUCKET_RAW=$RAW_BUCKET
S3_BUCKET_PROC=$PROC_BUCKET
SM_EXECUTION_ROLE=arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):role/$SAGEMAKER_ROLE_NAME
ECR_REPO=$ECR_REPO_NAME
SM_ENDPOINT_NAME=${PROJECT_NAME}-xgb-realtime-${ENVIRONMENT}
TERRAFORM_BUCKET=$TERRAFORM_BUCKET
ECS_TASK_EXEC_ROLE_ARN=arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):role/$ECS_TASK_EXEC_ROLE_NAME
ECS_TASK_ROLE_ARN=arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):role/$ECS_TASK_ROLE_NAME
EOF

echo -e "${GREEN}✅ Environment file created${NC}"

# Summary
echo -e "${BLUE}🎉 Bootstrap completed successfully!${NC}"
echo ""
echo -e "${BLUE}📋 Summary:${NC}"
echo "S3 Buckets:"
echo "  - Raw data: $RAW_BUCKET"
echo "  - Processed data: $PROC_BUCKET"
echo "  - Terraform state: $TERRAFORM_BUCKET"
echo ""
echo "IAM Roles:"
echo "  - SageMaker: $SAGEMAKER_ROLE_NAME"
echo "  - ECS Task Execution: $ECS_TASK_EXEC_ROLE_NAME"
echo "  - ECS Task: $ECS_TASK_ROLE_NAME"
echo ""
echo "ECR Repository: $ECR_REPO_NAME"
echo ""
echo -e "${YELLOW}⚠️  Next steps:${NC}"
echo "1. Review the generated .env file"
echo "2. Run: cd infra/terraform && terraform init"
echo "3. Run: terraform plan -var-file=../../.env"
echo "4. Run: terraform apply -var-file=../../.env"
echo ""
echo -e "${GREEN}✅ Bootstrap script completed!${NC}"
