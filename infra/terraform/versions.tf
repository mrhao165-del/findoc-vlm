terraform {
  required_version = ">= 1.6.0, < 2.0.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.80"
    }
  }
}

# Compatible with both AWS S3 and Cloudflare R2 (via S3-compatible endpoint URL).
# Scope-locked strictly to artifact object storage + least-privilege IAM policy;
# NEVER provisions paid managed Kubernetes (GKE/EKS/AKS) or GPU node pools.
provider "aws" {
  region                      = var.aws_region
  skip_credentials_validation = var.offline_validation
  skip_metadata_api_check     = var.offline_validation
  skip_requesting_account_id  = var.offline_validation
  s3_use_path_style           = var.s3_endpoint_url != ""

  endpoints {
    s3 = var.s3_endpoint_url != "" ? var.s3_endpoint_url : null
  }
}
