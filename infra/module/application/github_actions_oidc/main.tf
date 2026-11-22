# GitHub Actions OIDC role for `${var.github_repo}`.
#
# A workflow assumes this role via aws-actions/configure-aws-credentials@v4
# (`role-to-assume: secrets.AWS_ROLE_ARN`) to read and write the DVC remote.
# The trust policy is scoped to this repository, so no long-lived AWS keys are
# stored in the (public) repository.
#
# The GitHub OIDC provider is one per AWS account: create it here only when the
# account does not have it yet (`create_oidc_provider`), otherwise look it up.

resource "aws_iam_openid_connect_provider" "github" {
  count          = var.create_oidc_provider ? 1 : 0
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
  # AWS no longer checks the thumbprint for this provider; any value is accepted.
  thumbprint_list = ["6938fd4d98bab03faadb97b34396831e3780aea1"]
}

data "aws_iam_openid_connect_provider" "github" {
  count = var.create_oidc_provider ? 0 : 1
  url   = "https://token.actions.githubusercontent.com"
}

locals {
  oidc_provider_arn = (
    var.create_oidc_provider
    ? aws_iam_openid_connect_provider.github[0].arn
    : data.aws_iam_openid_connect_provider.github[0].arn
  )
  github_owner     = split("/", var.github_repo)[0]
  github_repo_name = split("/", var.github_repo)[1]
}

data "aws_iam_policy_document" "trust" {
  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRoleWithWebIdentity"]

    principals {
      type        = "Federated"
      identifiers = [local.oidc_provider_arn]
    }

    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }

    # GitHub issues both the legacy subject (repo:owner/name:...) and the
    # immutable one with numeric ids (repo:owner@<id>/name@<id>:...). Match
    # both; the ids are this repository's, so no other repo can assume it.
    condition {
      test     = "StringLike"
      variable = "token.actions.githubusercontent.com:sub"
      values = [
        "repo:${var.github_repo}:*",
        "repo:${local.github_owner}@${var.github_owner_id}/${local.github_repo_name}@${var.github_repo_id}:*",
      ]
    }
  }
}

resource "aws_iam_role" "github_actions" {
  name               = "${var.prefix}-github-actions"
  description        = "Assumed by GitHub Actions in ${var.github_repo} via OIDC."
  assume_role_policy = data.aws_iam_policy_document.trust.json
}

# dvc pull / dvc push on the append-only remote/ area.
data "aws_iam_policy_document" "dvc_rw" {
  statement {
    sid       = "ListDvcBucket"
    effect    = "Allow"
    actions   = ["s3:ListBucket"]
    resources = [var.dvc_bucket_arn]
  }

  statement {
    sid    = "ReadWriteDvcObjects"
    effect = "Allow"
    actions = [
      "s3:GetObject",
      "s3:PutObject",
    ]
    resources = ["${var.dvc_bucket_arn}/remote/*"]
  }
}

resource "aws_iam_role_policy" "dvc_rw" {
  name   = "dvc-rw"
  role   = aws_iam_role.github_actions.id
  policy = data.aws_iam_policy_document.dvc_rw.json
}
