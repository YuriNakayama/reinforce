variable "prefix" {
  description = "Resource name prefix applied to the IAM role (e.g. reinforce-dev)."
  type        = string
}

variable "github_repo" {
  description = "GitHub repository allowed to assume this role, in `owner/repo` form."
  type        = string
}

variable "github_owner_id" {
  description = "Numeric GitHub owner id (immutable subject claim). `gh api users/<owner> --jq .id`"
  type        = string
}

variable "github_repo_id" {
  description = "Numeric GitHub repository id (immutable subject claim). `gh api repos/<owner>/<repo> --jq .id`"
  type        = string
}

variable "dvc_bucket_arn" {
  description = "DVC remote S3 bucket ARN; the role gets read / write on its remote/ prefix."
  type        = string
}

variable "create_oidc_provider" {
  description = "Create the account-wide GitHub OIDC provider (true only if the AWS account has none yet)."
  type        = bool
  default     = false
}
