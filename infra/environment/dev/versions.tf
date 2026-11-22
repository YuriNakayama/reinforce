terraform {
  required_version = ">= 1.7"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }

  # Local state (terraform.tfstate here, gitignored). It holds the DVC IAM
  # user's secret access key, so keep it off shared storage.
}
