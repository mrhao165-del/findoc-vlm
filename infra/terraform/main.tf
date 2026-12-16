# Scope-Locked Terraform IaC for FinDoc-VLM (docs/03-infra-topology.md#4)
# IN SCOPE:  Artifact storage bucket (DVC cache + MLflow artifacts), encryption,
#            versioning, lifecycle rules, public-access block, least-privilege IAM policy.
# OUT OF SCOPE: Paid managed Kubernetes / GPU clusters (GKE/EKS/AKS/EC2 GPU).

locals {
  common_tags = {
    Project     = var.project_name
    Environment = var.environment
    ManagedBy   = "terraform"
    ScopeLock   = "artifact-storage-only"
  }
}

resource "aws_s3_bucket" "artifacts" {
  bucket = var.bucket_name
  tags   = local.common_tags
}

resource "aws_s3_bucket_public_access_block" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  rule {
    id     = "abort-incomplete-multipart-uploads"
    status = "Enabled"

    filter {}

    abort_incomplete_multipart_upload {
      days_after_initiation = 7
    }
  }

  rule {
    id     = "expire-smoke-artifacts"
    status = "Enabled"

    filter {
      prefix = "smoke/"
    }

    expiration {
      days = var.artifact_retention_days
    }
  }

  rule {
    id     = "expire-noncurrent-versions"
    status = "Enabled"

    filter {}

    noncurrent_version_expiration {
      noncurrent_days = var.noncurrent_version_expiration_days
    }
  }
}

data "aws_iam_policy_document" "artifact_rw" {
  statement {
    sid    = "ListArtifactBucket"
    effect = "Allow"
    actions = [
      "s3:ListBucket",
      "s3:GetBucketLocation",
    ]
    resources = [aws_s3_bucket.artifacts.arn]
  }

  statement {
    sid    = "ReadWriteDvcAndMlflowObjects"
    effect = "Allow"
    actions = [
      "s3:GetObject",
      "s3:PutObject",
      "s3:DeleteObject",
      "s3:AbortMultipartUpload",
    ]
    resources = [
      "${aws_s3_bucket.artifacts.arn}/dvc/*",
      "${aws_s3_bucket.artifacts.arn}/mlflow/*",
      "${aws_s3_bucket.artifacts.arn}/reports/*",
    ]
  }
}

resource "aws_iam_policy" "artifact_rw" {
  count = var.create_iam_policy ? 1 : 0

  name        = "${var.project_name}-${var.environment}-artifact-rw"
  description = "Least-privilege read/write access strictly scoped to FinDoc-VLM DVC/MLflow artifact prefixes."
  policy      = data.aws_iam_policy_document.artifact_rw.json
  tags        = local.common_tags
}
