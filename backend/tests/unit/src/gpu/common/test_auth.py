from __future__ import annotations

from pathlib import Path

import pytest

from gpu.common.auth import CredentialsError, bucket_from_dvc_config, load_dvc_bucket

CONFIG = """[core]
    remote = s3
"""
LOCAL = """['remote "s3"']
    url = s3://my-bucket/remote
    profile = reinforce
"""


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("REINFORCE_DVC_BUCKET", raising=False)
    (tmp_path / ".dvc").mkdir()
    return tmp_path


def test_bucket_comes_from_the_default_remote(repo: Path) -> None:
    (repo / ".dvc/config").write_text(CONFIG)
    (repo / ".dvc/config.local").write_text(LOCAL)

    assert bucket_from_dvc_config(repo / ".dvc") == "my-bucket"
    assert load_dvc_bucket(env_path=repo / ".env") == "my-bucket"


def test_local_config_overrides_and_other_remotes_are_ignored(repo: Path) -> None:
    (repo / ".dvc/config").write_text(
        CONFIG + "['remote \"s3\"']\n    url = s3://old/remote\n"
        "['remote \"other\"']\n    url = s3://other/remote\n"
    )
    (repo / ".dvc/config.local").write_text(LOCAL)

    assert bucket_from_dvc_config(repo / ".dvc") == "my-bucket"


def test_env_file_and_variable_win_over_dvc(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (repo / ".dvc/config").write_text(CONFIG)
    (repo / ".dvc/config.local").write_text(LOCAL)
    monkeypatch.setenv("REINFORCE_DVC_BUCKET", "from-env")
    assert load_dvc_bucket(env_path=repo / ".env") == "from-env"

    (repo / ".env").write_text("REINFORCE_DVC_BUCKET=from-file\n")
    assert load_dvc_bucket(env_path=repo / ".env") == "from-file"


def test_missing_everywhere(repo: Path) -> None:
    assert load_dvc_bucket(env_path=repo / ".env", required=False) == ""
    with pytest.raises(CredentialsError, match="dvc remote add"):
        load_dvc_bucket(env_path=repo / ".env")


def test_non_s3_remote_is_not_a_bucket(repo: Path) -> None:
    (repo / ".dvc/config").write_text(CONFIG + "['remote \"s3\"']\n    url = /tmp/x\n")
    assert bucket_from_dvc_config(repo / ".dvc") == ""
