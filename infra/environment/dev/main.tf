# Root module for the dev AWS resources. Run terraform only from here.
#   terraform init / fmt / validate / plan   (Claude)
#   terraform apply                          (human only; denied for Claude)

provider "aws" {
  region = var.aws_region

  default_tags {
    tags = {
      Project     = "Reinforce"
      Environment = "dev"
      ManagedBy   = "Terraform"
    }
  }
}

# S3 bucket backing the DVC remote and the GPU pods' markers / artifacts, plus
# the IAM user whose key the `reinforce` AWS profile and the pods use.
module "dvc_remote" {
  source      = "../../module/application/dvc_remote"
  bucket_name = var.dvc_bucket_name
  prefix      = var.resource_prefix
}

# OIDC role for GitHub Actions workflows that read / write the DVC remote.
module "github_actions_oidc" {
  source               = "../../module/application/github_actions_oidc"
  prefix               = var.resource_prefix
  github_repo          = var.github_repo
  github_owner_id      = var.github_owner_id
  github_repo_id       = var.github_repo_id
  create_oidc_provider = var.create_github_oidc_provider

  # Built from the variable rather than module.dvc_remote so this module can be
  # applied with -target without dragging the bucket resources along.
  dvc_bucket_arn = "arn:aws:s3:::${var.dvc_bucket_name}"
}
