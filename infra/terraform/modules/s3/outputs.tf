output "raw_bucket_name" {
  description = "Raw data bucket name"
  value       = aws_s3_bucket.raw.bucket
}

output "raw_bucket_arn" {
  description = "Raw data bucket ARN"
  value       = aws_s3_bucket.raw.arn
}

output "proc_bucket_name" {
  description = "Processed data bucket name"
  value       = aws_s3_bucket.processed.bucket
}

output "proc_bucket_arn" {
  description = "Processed data bucket ARN"
  value       = aws_s3_bucket.processed.arn
}
