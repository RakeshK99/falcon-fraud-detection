variable "environment" {
  description = "Environment name"
  type        = string
}

variable "raw_bucket_name" {
  description = "Name for raw data bucket"
  type        = string
}

variable "proc_bucket_name" {
  description = "Name for processed data bucket"
  type        = string
}
