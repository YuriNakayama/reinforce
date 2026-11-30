variable "bucket_name" {
  description = "Name of the S3 bucket used as DVC remote."
  type        = string
}

variable "prefix" {
  description = "Resource name prefix (e.g. reinforce-dev) applied to IAM resources."
  type        = string
}

variable "progress_retention_days" {
  description = "Days to keep pod progress markers under remote/runpod_progress/."
  type        = number
  default     = 30
}

variable "noncurrent_retention_days" {
  description = "Days to keep overwritten (noncurrent) object versions under remote/."
  type        = number
  default     = 30
}
