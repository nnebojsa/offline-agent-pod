"""Selection and validation of the repository that is mounted into the agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .constants import INCLUDE_DIR


class RepoError(Exception):
    pass


@dataclass
class RepoInfo:
    path: Path
    # Mounted read-only at the identical path: .git and, for worktrees, the main .git
    git_ro_paths: list[Path] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.path.name


def resolve_repo_path(arg: str | None, repo_base: Path | None, cwd: Path) -> Path:
    """Turn the command line argument into an absolute path (not yet validated)."""
    if not arg:
        return cwd
    if os.sep in arg or arg.startswith((".", "~")):
        path = Path(os.path.expanduser(arg))
        return path if path.is_absolute() else cwd / path
    if repo_base is None:
        raise RepoError(f"'{arg}' is a name, but general.repo_base is not set; give a path instead")
    return repo_base / arg


def _read_gitdir(git_file: Path, repo: Path) -> Path:
    try:
        content = git_file.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise RepoError(f"cannot read {git_file}: {exc}") from exc
    if not content.startswith("gitdir:"):
        raise RepoError(f"{git_file} is not a valid gitdir reference")
    target = Path(content[len("gitdir:"):].strip())
    return (target if target.is_absolute() else repo / target).resolve()


def _common_dir(gitdir: Path) -> Path:
    marker = gitdir / "commondir"
    if not marker.is_file():
        return gitdir
    target = Path(marker.read_text(encoding="utf-8").strip())
    return (target if target.is_absolute() else gitdir / target).resolve()


def _check_mountable(path: Path) -> None:
    if ":" in str(path):
        raise RepoError(f"path contains ':' and cannot be mounted: {path}")


def inspect_repo(path: Path, home: Path, repo_base: Path | None) -> RepoInfo:
    """Validate the repository and collect the git paths to protect."""
    path = path.resolve()
    if not path.is_dir():
        raise RepoError(f"repository directory not found: {path}")
    home = home.resolve()
    if repo_base is not None and path == repo_base.resolve():
        raise RepoError(
            f"refusing to mount {path}: it is general.repo_base itself; "
            "repo_base is the directory that contains the repositories, "
            "e.g. repo_base = \"" + str(path.parent) + "\" and then: oap run " + path.name
        )
    if path in (Path("/"), home) or path in home.parents or len(path.parts) < 3:
        raise RepoError(f"refusing to mount {path}: choose a single repository directory, "
                        "not the home directory or a directory above it")
    _check_mountable(path)

    git = path / ".git"
    info = RepoInfo(path=path)
    if git.is_dir() and not git.is_symlink():
        info.git_ro_paths.append(git)
    elif git.is_file():
        gitdir = _read_gitdir(git, path)
        common = _common_dir(gitdir)
        info.git_ro_paths.append(git)
        info.git_ro_paths.append(common)
        if common not in gitdir.parents and gitdir != common:
            info.git_ro_paths.append(gitdir)
        for p in info.git_ro_paths:
            if not p.exists():
                raise RepoError(f"git directory of the worktree not found: {p}")
    else:
        # Without a protected .git the agent could create one that the host's git would trust.
        raise RepoError(f"{path} is not a git repository (no .git directory or file)")
    for p in info.git_ro_paths:
        _check_mountable(p)
    return info


@dataclass
class Include:
    """Host file or directory mounted read-only at INCLUDE_DIR/<name>."""
    source: Path
    target: str


# Directories below $HOME that usually hold credentials
SENSITIVE_HOME_DIRS = (".ssh", ".gnupg", ".kube", ".aws", ".docker", ".password-store",
                       ".config/gcloud", ".config/containers", ".local/share/keyrings")


def is_sensitive(path: Path, home: Path) -> bool:
    home = home.resolve()
    return any(path == home / d or home / d in path.parents for d in SENSITIVE_HOME_DIRS)


def resolve_includes(args: list[str], cwd: Path, home: Path, repo: RepoInfo) -> list[Include]:
    """Validate --include arguments; raises RepoError on the first problem."""
    includes: list[Include] = []
    names: set[str] = set()
    home = home.resolve()
    for arg in args:
        raw = Path(os.path.expanduser(arg))
        path = (raw if raw.is_absolute() else cwd / raw).resolve()
        if not path.exists():
            raise RepoError(f"--include: not found: {path}")
        if path in (Path("/"), home) or path in home.parents or len(path.parts) < 3:
            raise RepoError(f"--include: refusing to mount {path}: choose a file or a specific directory")
        if path == repo.path or repo.path in path.parents:
            raise RepoError(f"--include: {path} is inside the repository and already visible")
        if path in repo.path.parents:
            raise RepoError(f"--include: {path} contains the repository")
        _check_mountable(path)
        if path.name in names:
            raise RepoError(f"--include: two entries named '{path.name}'; rename or copy one of them")
        names.add(path.name)
        includes.append(Include(source=path, target=f"{INCLUDE_DIR}/{path.name}"))
    return includes
