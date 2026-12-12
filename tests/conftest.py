import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from offline_agent_pod.config import parse_config
from offline_agent_pod.podman import Runner


def completed(rc: int = 0, out: str = "", err: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=rc, stdout=out, stderr=err)


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home" / "user"
    path.mkdir(parents=True)
    return path


@pytest.fixture
def repo_base(home: Path) -> Path:
    path = home / "repos"
    path.mkdir()
    return path


@pytest.fixture
def repo(repo_base: Path) -> Path:
    path = repo_base / "project"
    (path / ".git").mkdir(parents=True)
    (path / "main.py").write_text("print('hi')\n")
    return path


@pytest.fixture
def model_file(tmp_path: Path) -> Path:
    path = tmp_path / "models" / "model.gguf"
    path.parent.mkdir()
    path.write_bytes(b"GGUF")
    return path


@pytest.fixture
def cfg(repo_base: Path, model_file: Path):
    return parse_config({
        "general": {"repo_base": str(repo_base), "model": "m1"},
        "models": {"m1": {"file": str(model_file), "alias": "model-one", "ctx": 4096}},
    })


@pytest.fixture
def runner() -> MagicMock:
    mock = MagicMock(spec=Runner)
    mock.binary = "podman"
    mock.run.return_value = completed()
    mock.interactive.return_value = 0
    return mock
