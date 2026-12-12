"""Snapshot of host-relevant files before a session and report afterwards.

The container keeps the agent away from the host, but files written into the
repository run on the host as soon as they are used there (tests, make,
editor tasks, git hooks). The comparison uses content hashes, so modification
times set by the agent do not hide a change. Nothing from the repository is
executed, git is not called.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

# Paths relative to the repository root, matched with fnmatch.
WATCH_PATTERNS = (
    ".vscode/*", ".idea/*", ".devcontainer/*",
    ".envrc", ".env", ".env.*",
    "Makefile", "makefile", "GNUmakefile", "*.mk",
    "conftest.py", "*/conftest.py", "pytest.ini", "tox.ini", "noxfile.py",
    "setup.py", "setup.cfg", "pyproject.toml",
    "package.json", ".npmrc",
    ".pre-commit-config.yaml", ".githooks/*", ".husky/*",
    ".gitattributes", ".gitmodules", ".gitconfig",
    "Containerfile", "Dockerfile", "compose.yaml", "docker-compose.yml",
)

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache", ".tox"}


@dataclass
class Snapshot:
    nested_git: set[Path] = field(default_factory=set)
    watched: dict[Path, str] = field(default_factory=dict)


@dataclass
class Report:
    new_nested_git: list[Path] = field(default_factory=list)
    changed: list[Path] = field(default_factory=list)
    added: list[Path] = field(default_factory=list)
    removed: list[Path] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.new_nested_git or self.changed or self.added or self.removed)


def is_watched(rel: str) -> bool:
    return any(fnmatch.fnmatch(rel, pattern) for pattern in WATCH_PATTERNS)


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    try:
        if path.is_symlink():
            h.update(b"symlink:" + os.readlink(path).encode())
        else:
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
    except OSError:
        return "unreadable"
    return h.hexdigest()


def snapshot(repo: Path) -> Snapshot:
    """Collect nested .git entries (submodules, embedded repos) and watched files."""
    snap = Snapshot()
    for root, dirs, files in os.walk(repo):
        root_path = Path(root)
        if root_path != repo and (".git" in dirs or ".git" in files):
            snap.nested_git.add(root_path / ".git")
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in files:
            path = root_path / name
            if is_watched(path.relative_to(repo).as_posix()):
                snap.watched[path] = _digest(path)
    return snap


def compare(before: Snapshot, after: Snapshot) -> Report:
    report = Report()
    report.new_nested_git = sorted(after.nested_git - before.nested_git)
    for path, digest in after.watched.items():
        if path not in before.watched:
            report.added.append(path)
        elif before.watched[path] != digest:
            report.changed.append(path)
    report.removed = sorted(set(before.watched) - set(after.watched))
    report.added.sort()
    report.changed.sort()
    return report
