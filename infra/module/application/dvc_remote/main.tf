# S3 bucket backing the DVC remote (checkpoints, metrics, replays, benchmark
# results) and the GPU pods' progress markers / artifacts:
#
#   remote/                     DVC cache (dvc push / pull)
#   remote/runpod_progress/     onstart markers and logs (dev/runpod status)
#   remote/runpod_artifacts/    run-directory snapshots (dev/runpod pull --from s3)
#   remote/vast_artifacts/      the same for Vast.ai
#   kaggle_interactive/         Kaggle Notebook command channel (ephemeral)

resource "aws_s3_bucket" "dvc_remote" {
  bucket = var.bucket_name
}

resource "aws_s3_bucket_versioning" "dvc_remote" {
  bucket = aws_s3_bucket.dvc_remote.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "dvc_remote" {
  bucket = aws_s3_bucket.dvc_remote.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "dvc_remote" {
  bucket                  = aws_s3_bucket.dvc_remote.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_lifecycle_configuration" "dvc_remote" {
  bucket = aws_s3_bucket.dvc_remote.id

  # The Kaggle interactive channel's objects are ephemeral.
  rule {
    id     = "kaggle_interactive_expiration"
    status = "Enabled"

    filter {
      prefix = "kaggle_interactive/"
    }

    expiration {
      days = 7
    }

    noncurrent_version_expiration {
      noncurrent_days = 7
    }
  }

  # Pod progress markers are only useful while a run is being watched.
  rule {
    id     = "runpod_progress_expiration"
    status = "Enabled"

    filter {
      prefix = "remote/runpod_progress/"
    }

    expiration {
      days = var.progress_retention_days
    }

    noncurrent_version_expiration {
      noncurrent_days = 7
    }
  }

  # Overwritten objects (artifact snapshots are re-uploaded every minute)
  # keep old versions; drop them after a while.
  rule {
    id     = "noncurrent_cleanup"
    status = "Enabled"

    filter {
      prefix = "remote/"
    }

    noncurrent_version_expiration {
      noncurrent_days = var.noncurrent_retention_days
    }
  }
}

# IAM user for DVC and the GPU pods: local `dev/dvc` uses its key through the
# `reinforce` AWS profile, and `dev/runpod` / `dev/vast` pass the same key to
# pods. It can only read and write this bucket's prefixes, never delete DVC
# data (remote/ is append-only).
resource "aws_iam_user" "dvc_user" {
  name = "${var.prefix}-dvc-user"
}

resource "aws_iam_access_key" "dvc_user" {
  user = aws_iam_user.dvc_user.name
}

data "aws_iam_policy_document" "dvc_remote_rw" {
  statement {
    sid       = "ListBucket"
    effect    = "Allow"
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.dvc_remote.arn]
  }

  statement {
    sid    = "ReadWriteObjects"
    effect = "Allow"
    actions = [
      "s3:GetObject",
      "s3:PutObject",
    ]
    resources = ["${aws_s3_bucket.dvc_remote.arn}/remote/*"]
  }

  # The Kaggle Notebook channel consumes and deletes its inbox objects.
  statement {
    sid    = "KaggleInteractiveChannel"
    effect = "Allow"
    actions = [
      "s3:GetObject",
      "s3:PutObject",
      "s3:DeleteObject",
    ]
    resources = ["${aws_s3_bucket.dvc_remote.arn}/kaggle_interactive/*"]
  }
}

resource "aws_iam_user_policy" "dvc_remote_rw" {
  name   = "${var.prefix}-dvc-remote-rw"
  user   = aws_iam_user.dvc_user.name
  policy = data.aws_iam_policy_document.dvc_remote_rw.json
}
