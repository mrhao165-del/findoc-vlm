variable "project_name" {
  type        = string
  description = "Canonical project tag applied to all artifact storage resources."
  default     = "findoc-vlm"
}

variable "environment" {
  type        = string
  description = "Deployment environment label (e.g., dev, staging, prod)."
  default     = "prod"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be one of: dev, staging, prod."
  }
}

variable "aws_region" {
  type        = string
  description = "AWS region (or 'us-east-1' placeholder when targeting Cloudflare R2 S3 API)."
  default     = "us-east-1"
}

variable "bucket_name" {
  type        = string
  description = "Globally unique object storage bucket name for DVC cache and MLflow artifacts."
  default     = "findoc-vlm-artifacts-bucket"
}

variable "s3_endpoint_url" {
  type        = string
  description = "Optional S3-compatible endpoint URL (e.g., Cloudflare R2 https://<account_id>.r2.cloudflarestorage.com)."
  default     = ""
}

variable "offline_validation" {
  type        = bool
  description = "Skip live cloud credential/STS probes when running offline terraform validate or CI checks."
  default     = true
}

variable "artifact_retention_days" {
  type        = number
  description = "Days to retain temporary smoke/staging artifacts under prefix 'smoke/' before automatic expiration."
  default     = 90

  validation {
    condition     = var.artifact_retention_days >= 7 && var.artifact_retention_days <= 3650
    error_message = "artifact_retention_days must be between 7 and 3650."
  }
}

variable "noncurrent_version_expiration_days" {
  type        = number
  description = "Days to retain noncurrent bucket object versions before cleanup."
  default     = 30

  validation {
    condition     = var.noncurrent_version_expiration_days >= 7 && var.noncurrent_version_expiration_days <= 365
    error_message = "noncurrent_version_expiration_days must be between 7 and 365."
  }
}

variable "create_iam_policy" {
  type        = bool
  description = "Whether to create a least-privilege AWS IAM policy scoped strictly to the artifact bucket."
  default     = true
}
