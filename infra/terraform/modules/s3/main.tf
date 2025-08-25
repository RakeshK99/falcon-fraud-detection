# S3 Module for Falcon Fraud Detection

# Raw data bucket
resource "aws_s3_bucket" "raw" {
  bucket = var.raw_bucket_name

  tags = {
    Name        = "${var.environment}-falcon-raw-bucket"
    Environment = var.environment
  }
}

# Processed data bucket
resource "aws_s3_bucket" "processed" {
  bucket = var.proc_bucket_name

  tags = {
    Name        = "${var.environment}-falcon-processed-bucket"
    Environment = var.environment
  }
}

# Bucket versioning
resource "aws_s3_bucket_versioning" "raw" {
  bucket = aws_s3_bucket.raw.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_versioning" "processed" {
  bucket = aws_s3_bucket.processed.id
  versioning_configuration {
    status = "Enabled"
  }
}

# Bucket encryption
resource "aws_s3_bucket_server_side_encryption_configuration" "raw" {
  bucket = aws_s3_bucket.raw.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "processed" {
  bucket = aws_s3_bucket.processed.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# Bucket lifecycle policies
resource "aws_s3_bucket_lifecycle_configuration" "raw" {
  bucket = aws_s3_bucket.raw.id

  rule {
    id     = "raw_data_lifecycle"
    status = "Enabled"

    transition {
      days          = 30
      storage_class = "STANDARD_IA"
    }

    transition {
      days          = 90
      storage_class = "GLACIER"
    }

    expiration {
      days = 2555  # 7 years
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "processed" {
  bucket = aws_s3_bucket.processed.id

  rule {
    id     = "processed_data_lifecycle"
    status = "Enabled"

    transition {
      days          = 30
      storage_class = "STANDARD_IA"
    }

    transition {
      days          = 90
      storage_class = "GLACIER"
    }

    expiration {
      days = 2555  # 7 years
    }
  }
}

# Bucket public access block
resource "aws_s3_bucket_public_access_block" "raw" {
  bucket = aws_s3_bucket.raw.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_public_access_block" "processed" {
  bucket = aws_s3_bucket.processed.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# Create folders for data organization
resource "aws_s3_object" "raw_transactions" {
  bucket = aws_s3_bucket.raw.id
  key    = "transactions/"
}

resource "aws_s3_object" "processed_features" {
  bucket = aws_s3_bucket.processed.id
  key    = "features/"
}

resource "aws_s3_object" "processed_batch" {
  bucket = aws_s3_bucket.processed.id
  key    = "batch/"
}

resource "aws_s3_object" "processed_models" {
  bucket = aws_s3_bucket.processed.id
  key    = "models/"
}
