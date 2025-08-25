# Main Terraform configuration for Falcon Fraud Detection System
# This file sets up the core infrastructure components

terraform {
  required_version = ">= 1.0"
  
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
  
  backend "s3" {
    bucket = "falcon-terraform-state"
    key    = "falcon/terraform.tfstate"
    region = "us-east-2"
  }
}

# Configure AWS Provider
provider "aws" {
  region = var.aws_region
  
  default_tags {
    tags = {
      Project     = "Falcon"
      Environment = var.environment
      ManagedBy   = "Terraform"
    }
  }
}

# Data sources
data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

# VPC and Networking
module "vpc" {
  source = "./modules/vpc"
  
  environment = var.environment
  vpc_cidr    = var.vpc_cidr
  azs         = var.availability_zones
}

# S3 Buckets
module "s3" {
  source = "./modules/s3"
  
  environment     = var.environment
  raw_bucket_name = var.raw_bucket_name
  proc_bucket_name = var.proc_bucket_name
}

# IAM Roles and Policies
module "iam" {
  source = "./modules/iam"
  
  environment = var.environment
  account_id  = data.aws_caller_identity.current.account_id
}

# SageMaker
module "sagemaker" {
  source = "./modules/sagemaker"
  
  environment        = var.environment
  execution_role_arn = module.iam.sagemaker_execution_role_arn
  subnet_ids         = module.vpc.private_subnet_ids
  security_group_ids = [module.vpc.sagemaker_security_group_id]
}

# ECR Repository
module "ecr" {
  source = "./modules/ecr"
  
  environment = var.environment
  repository_name = var.ecr_repository_name
}

# ECS Cluster and Service
module "ecs" {
  source = "./modules/ecs"
  
  environment           = var.environment
  vpc_id               = module.vpc.vpc_id
  public_subnet_ids    = module.vpc.public_subnet_ids
  private_subnet_ids   = module.vpc.private_subnet_ids
  ecr_repository_url   = module.ecr.repository_url
  task_execution_role_arn = module.iam.ecs_task_execution_role_arn
  task_role_arn        = module.iam.ecs_task_role_arn
  sagemaker_endpoint_name = module.sagemaker.endpoint_name
}

# API Gateway
module "api_gateway" {
  source = "./modules/api_gateway"
  
  environment = var.environment
  vpc_id      = module.vpc.vpc_id
  subnet_ids  = module.vpc.private_subnet_ids
}

# CloudWatch
module "cloudwatch" {
  source = "./modules/cloudwatch"
  
  environment = var.environment
  log_group_names = [
    "falcon-api-logs",
    "falcon-sagemaker-logs",
    "falcon-ecs-logs"
  ]
}

# EventBridge
module "eventbridge" {
  source = "./modules/eventbridge"
  
  environment = var.environment
  s3_bucket_arn = module.s3.raw_bucket_arn
}

# Glue Data Catalog
module "glue" {
  source = "./modules/glue"
  
  environment = var.environment
  raw_bucket_name = module.s3.raw_bucket_name
  proc_bucket_name = module.s3.proc_bucket_name
}

# Athena
module "athena" {
  source = "./modules/athena"
  
  environment = var.environment
  raw_bucket_name = module.s3.raw_bucket_name
  proc_bucket_name = module.s3.proc_bucket_name
}

# Outputs
output "vpc_id" {
  description = "VPC ID"
  value       = module.vpc.vpc_id
}

output "s3_raw_bucket" {
  description = "Raw data S3 bucket"
  value       = module.s3.raw_bucket_name
}

output "s3_processed_bucket" {
  description = "Processed data S3 bucket"
  value       = module.s3.proc_bucket_name
}

output "sagemaker_endpoint_name" {
  description = "SageMaker endpoint name"
  value       = module.sagemaker.endpoint_name
}

output "ecr_repository_url" {
  description = "ECR repository URL"
  value       = module.ecr.repository_url
}

output "api_gateway_url" {
  description = "API Gateway URL"
  value       = module.api_gateway.api_url
}

output "ecs_cluster_name" {
  description = "ECS cluster name"
  value       = module.ecs.cluster_name
}

output "ecs_service_name" {
  description = "ECS service name"
  value       = module.ecs.service_name
}

output "glue_database_name" {
  description = "Glue database name"
  value       = module.glue.database_name
}

output "athena_workgroup_name" {
  description = "Athena workgroup name"
  value       = module.athena.workgroup_name
}
