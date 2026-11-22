---
paths:
  - "infra/**"
---

# Infrastructure Rules (`infra/**`)

Terraform-managed AWS resources. Kept deliberately small: an S3 bucket for the DVC remote (checkpoints, metrics), an OIDC role so GitHub Actions can read it without long-lived credentials, and optionally an ECR repository for the Vast.ai runtime image built by `infra/runtime/`.

```
infra/
  runtime/                  Dockerfile + build scripts for the Vast.ai GPU image (present)
  environment/dev/          Root module — the only place you run terraform (local state)
  module/application/
    dvc_remote/             S3 bucket (versioning + SSE + public-access block + lifecycle)
                            + IAM user for DVC / GPU pods (`reinforce` AWS profile)
    github_actions_oidc/    IAM role for GitHub Actions (OIDC provider optional)
    ecr_runtime/            (optional) ECR repo for the GPU runtime image   (NOT YET CREATED)
```

> **Status:** `dvc_remote` and `github_actions_oidc` are ported from kaggriculture (`reinforce-*` names). `ecr_runtime` (from ptcg) is not, so `infra/runtime/build_and_push.sh` still fails on its `terraform output`.

## Bootstrap (once, by a human)

1. Apply with an admin profile: `cd infra/environment/dev && cp terraform.tfvars.example terraform.tfvars` (fill in), `terraform init`, `AWS_PROFILE=<admin> terraform apply`.
2. Store the DVC user's key as the `reinforce` profile (`terraform output -raw dvc_iam_access_key_id` / `dvc_iam_secret_access_key` → `aws configure --profile reinforce`, region `ap-northeast-1`).
3. `dvc init` + `dvc remote add --local -d s3 s3://<bucket>/remote` (`<bucket>` = `terraform output -raw dvc_bucket_name`), then `dev/dvc setup`. The URL goes to `.dvc/config.local` (gitignored) because the bucket name embeds the account id; the GPU CLIs read `REINFORCE_DVC_BUCKET` from it, so `.env` needs no entry.
4. Put `github_actions_role_arn` into the repository secret `AWS_ROLE_ARN` when a workflow needs it.

## Hard rules

> **`terraform destroy` is denied in `.claude/settings.json`; `terraform apply` is not, but needs the user's explicit approval.**
> Claude runs `fmt`, `validate`, and `plan` on its own. It applies only a reviewed saved plan (`terraform apply tfplan.out`) after the user approves that plan in chat. Applying infrastructure is a human decision.

> Never commit `terraform.tfstate` (it contains resource attributes and sometimes secrets), `terraform.tfvars` (account IDs, bucket names), or `.terraform/`. All three are gitignored — verify before every commit.

## Conventions

- **No hardcoded account IDs, ARNs, or bucket names in `.tf` bodies.** Everything parameterised through `variables.tf`; real values live in `terraform.tfvars`, which is gitignored. `terraform.tfvars.example` documents the shape with placeholders.
- Region is `ap-northeast-1`.
- Run terraform from `infra/environment/dev/` — that is the root module.
- After editing, always `terraform fmt` then `terraform validate`.

## OIDC, not access keys

GitHub Actions authenticates by assuming an IAM role via OIDC. The workflow declares:

```yaml
permissions:
  contents: read
  id-token: write        # required for OIDC
```

and uses `aws-actions/configure-aws-credentials@v4` with `role-to-assume: ${{ secrets.AWS_ROLE_ARN }}`. There are **no** `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` secrets in this repo, and none should be added — the OIDC trust policy scopes access to this specific repository.

## Environment variables

| Variable | Used by | Purpose |
|---|---|---|
| `REINFORCE_DVC_BUCKET` | `gpu/runpod`, `gpu/vast`, `gpu/kaggle` | DVC/S3 bucket name. **Never hardcoded** — the bucket name embeds the AWS account id. Read from `.env` → the environment → DVC's default remote in `.dvc/config.local` (`gpu.common.auth.load_dvc_bucket`); normally only the last is set. |
| `REINFORCE_RUNPOD_IMAGE` | `gpu/runpod` | Override the pod base image (default: a CUDA 12.4 PyTorch image) |
| `REINFORCE_RUNTIME_IMAGE` | `gpu/vast` | ECR image built by `infra/runtime/build_and_push.sh` |

## Repository secrets required

| Secret | Used by | Purpose |
|---|---|---|
| `AWS_ROLE_ARN` | future workflows that touch the DVC remote | Role to assume for DVC S3 access |

Provider API keys (`RUNPOD_KEY`, `VAST_API_KEY`, `KAGGLE_USERNAME` / `KAGGLE_KEY`) live in `.env` on the developer machine only; no workflow needs them.

## Workflow-side conventions

Any scheduled workflow that writes to the DVC remote must serialise:

```yaml
concurrency:
  group: dvc-remote-write
  cancel-in-progress: false   # never cancel mid-write; queue instead
```

`cancel-in-progress: false` is deliberate — cancelling a job partway through a DVC push can leave the remote and the `.dvc` files inconsistent.
