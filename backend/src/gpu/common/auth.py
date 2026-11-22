"""AWS credentials / DVC bucket のローカル読み込みヘルパ。

AWS は `~/.aws/credentials` の `reinforce` profile を `aws configure get` 経由で読む。
DVC/S3 bucket 名 (`REINFORCE_DVC_BUCKET`) は `.env` → 環境変数 → DVC の default
remote (`.dvc/config.local` / `.dvc/config` の `s3://<bucket>/...`) の順に読む。
bucket 名は AWS account id を含むので hardcode しない (.claude/rules/infra.md)。
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

DEFAULT_AWS_PROFILE = "reinforce"
DEFAULT_AWS_REGION = "ap-northeast-1"


class CredentialsError(RuntimeError):
    """credentials の取得に失敗した場合に投げる。actionable なメッセージを保持する。"""


@dataclass(frozen=True)
class AwsCreds:
    access_key_id: str
    secret_access_key: str
    region: str = DEFAULT_AWS_REGION


def _aws_get(profile: str, key: str) -> str:
    """`aws configure get <key> --profile <profile>` の出力を返す。"""
    aws_bin = shutil.which("aws")
    if aws_bin is None:
        raise CredentialsError(
            "aws CLI not found in PATH. Install AWS CLI v2 to read credentials."
        )
    try:
        result = subprocess.run(
            [aws_bin, "configure", "get", key, "--profile", profile],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise CredentialsError(
            f"aws configure get {key} --profile {profile} failed. "
            "Run `dev/dvc setup` and confirm `~/.aws/credentials` has "
            f"a [{profile}] entry."
        ) from exc
    value = result.stdout.strip()
    if not value:
        raise CredentialsError(
            f"aws profile {profile!r} has no value for {key!r}. "
            f"Add it to ~/.aws/credentials under [{profile}]."
        )
    return value


def load_aws_creds(
    *,
    profile: str = DEFAULT_AWS_PROFILE,
    region: str | None = None,
) -> AwsCreds:
    """`aws configure get` で access_key_id / secret_access_key を取得する。"""
    access_key = _aws_get(profile, "aws_access_key_id")
    secret_key = _aws_get(profile, "aws_secret_access_key")
    resolved_region = region or _try_aws_get_region(profile) or DEFAULT_AWS_REGION
    return AwsCreds(
        access_key_id=access_key,
        secret_access_key=secret_key,
        region=resolved_region,
    )


def _try_aws_get_region(profile: str) -> str | None:
    """region は無くてもデフォルトでよいので、失敗を握り潰す。"""
    try:
        return _aws_get(profile, "region")
    except CredentialsError:
        return None


def _default_env_path() -> Path:
    """リポジトリ直下 (`.env.example` と同じ階層) の .env を返す。"""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():  # backend/
            return parent.parent / ".env"
    return Path(".env").resolve()


_SECTION = re.compile(r"^\s*\[(.+)\]\s*$")
_KEY_VALUE = re.compile(r"^\s*([A-Za-z_]+)\s*=\s*(.*?)\s*$")
_REMOTE_NAME = re.compile(r"""^'?remote\s+"(.+)"'?$""")


def _read_dvc_config(path: Path) -> dict[str, dict[str, str]]:
    """DVC の config (INI 風) を {section: {key: value}} に読む。無ければ {}。"""
    sections: dict[str, dict[str, str]] = {}
    if not path.is_file():
        return sections
    current: dict[str, str] | None = None
    for line in path.read_text().splitlines():
        if m := _SECTION.match(line):
            current = sections.setdefault(m.group(1).strip(), {})
        elif (m := _KEY_VALUE.match(line)) and current is not None:
            current[m.group(1)] = m.group(2)
    return sections


def bucket_from_dvc_config(dvc_dir: Path) -> str:
    """DVC の default remote が `s3://<bucket>/...` ならその bucket 名、無ければ ""。

    `.dvc/config.local` (gitignored。bucket 名を含む URL はこちらに置く) が
    `.dvc/config` より優先される。
    """
    merged: dict[str, dict[str, str]] = {}
    for name in ("config", "config.local"):
        for section, values in _read_dvc_config(dvc_dir / name).items():
            merged.setdefault(section, {}).update(values)
    default = merged.get("core", {}).get("remote", "")
    for section, values in merged.items():
        m = _REMOTE_NAME.match(section)
        if m and m.group(1) == default:
            url = values.get("url", "")
            if url.startswith("s3://"):
                return url[len("s3://") :].split("/", 1)[0]
    return ""


def load_dvc_bucket(
    *,
    env_path: Path | None = None,
    dvc_dir: Path | None = None,
    required: bool = True,
) -> str:
    """`REINFORCE_DVC_BUCKET` を `.env` → 環境変数 → DVC の default remote の順に読む。

    pod の onstart は S3 marker / artifacts / DVC remote をこの bucket 配下に
    書くので、launch 時に必ず pod env へ渡す。`required=False` なら未設定時に
    "" を返す (ローカルの status 表示など、無くても致命的でない経路用)。
    """
    if env_path is None:
        env_path = _default_env_path()
    if env_path.is_file():
        value = dotenv_values(env_path).get("REINFORCE_DVC_BUCKET")
        if value and value.strip():
            return value.strip()
    fallback = os.environ.get("REINFORCE_DVC_BUCKET", "").strip()
    if fallback:
        return fallback
    from_dvc = bucket_from_dvc_config(dvc_dir or env_path.parent / ".dvc")
    if from_dvc or not required:
        return from_dvc
    raise CredentialsError(
        "REINFORCE_DVC_BUCKET not set and no s3:// DVC remote found. Run "
        "`dvc remote add --local -d s3 s3://$(terraform -chdir=infra/environment/dev "
        "output -raw dvc_bucket_name)/remote`, or set it in "
        f"{env_path} / the environment."
    )
