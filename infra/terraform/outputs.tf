output "artifact_bucket_name" {
  description = "Provisioned object storage bucket name for DVC and MLflow artifacts."
  value       = aws_s3_bucket.artifacts.bucket
}

output "artifact_bucket_arn" {
  description = "ARN of the provisioned FinDoc-VLM artifact bucket."
  value       = aws_s3_bucket.artifacts.arn
}

output "artifact_rw_policy_arn" {
  description = "ARN of the least-privilege IAM policy scoped to DVC/MLflow prefixes (null if disabled)."
  value       = var.create_iam_policy ? aws_iam_policy.artifact_rw[0].arn : null
}
