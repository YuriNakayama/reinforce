variable "aws_region" {
  description = "AWS region for dev resources."
  type        = string
  default     = "ap-northeast-1"
}

variable "dvc_bucket_name" {
  description = "Globally-unique S3 bucket name for the DVC remote (e.g. reinforce-dvc-<account_id>)."
  type        = string
}

variable "resource_prefix" {
  description = "Prefix applied to IAM resources."
  type        = string
  default     = "reinforce-dev"
}

variable "github_repo" {
  description = "owner/repo allowed to assume the GitHub Actions OIDC role."
  type        = string
}

variable "github_owner_id" {
  description = "Numeric GitHub owner id. `gh api users/<owner> --jq .id`"
  type        = string
}

variable "github_repo_id" {
  description = "Numeric GitHub repository id. `gh api repos/<owner>/<repo> --jq .id`"
  type        = string
}

variable "create_github_oidc_provider" {
  description = "Create the account-wide GitHub OIDC provider. Set true only if the account has none (`aws iam list-open-id-connect-providers`)."
  type        = bool
  default     = false
}
