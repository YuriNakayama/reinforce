output "dvc_bucket_name" {
  description = "Set as REINFORCE_DVC_BUCKET in .env; DVC remote url is s3://<bucket>/remote."
  value       = module.dvc_remote.bucket_name
}

output "dvc_iam_user_name" {
  description = "IAM user for DVC and GPU pods."
  value       = module.dvc_remote.iam_user_name
}

output "dvc_iam_access_key_id" {
  description = "Access key id of the DVC user; store under the `reinforce` AWS profile."
  value       = module.dvc_remote.iam_access_key_id
  sensitive   = true
}

output "dvc_iam_secret_access_key" {
  description = "Secret access key of the DVC user; store under the `reinforce` AWS profile."
  value       = module.dvc_remote.iam_secret_access_key
  sensitive   = true
}

output "github_actions_role_arn" {
  description = "Set as the repository secret AWS_ROLE_ARN."
  value       = module.github_actions_oidc.role_arn
}
