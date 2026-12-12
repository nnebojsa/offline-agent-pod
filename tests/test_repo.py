from pathlib import Path

import pytest

from offline_agent_pod.repo import RepoError, inspect_repo, resolve_repo_path


def test_resolve_without_argument_uses_cwd(tmp_path):
    assert resolve_repo_path(None, None, tmp_path) == tmp_path


def test_resolve_name_below_repo_base(tmp_path):
    assert resolve_repo_path("proj", tmp_path / "base", tmp_path) == tmp_path / "base" / "proj"


def test_resolve_name_without_repo_base_fails(tmp_path):
    with pytest.raises(RepoError, match="repo_base is not set"):
        resolve_repo_path("proj", None, tmp_path)


@pytest.mark.parametrize("arg", ["./proj", "sub/proj"])
def test_resolve_relative_paths(tmp_path, arg):
    assert resolve_repo_path(arg, tmp_path / "base", tmp_path) == tmp_path / arg


def test_resolve_home_and_absolute(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert resolve_repo_path("~/proj", None, Path("/")) == tmp_path / "proj"
    assert resolve_repo_path(str(tmp_path / "x"), None, Path("/")) == tmp_path / "x"


def test_inspect_plain_repository(repo, home, repo_base):
    info = inspect_repo(repo, home, repo_base)
    assert info.path == repo.resolve()
    assert info.git_ro_paths == [repo.resolve() / ".git"]
    assert info.name == "project"


def test_inspect_missing_directory(home, repo_base):
    with pytest.raises(RepoError, match="not found"):
        inspect_repo(repo_base / "missing", home, repo_base)


@pytest.mark.parametrize("which", ["home", "repo_base", "root", "home_parent"])
def test_inspect_refuses_broad_directories(home, repo_base, which):
    target = {"home": home, "repo_base": repo_base, "root": Path("/"), "home_parent": home.parent}[which]
    if which != "root":
        (target / ".git").mkdir(exist_ok=True)
    with pytest.raises(RepoError, match="refusing to mount"):
        inspect_repo(target, home, repo_base)


def test_inspect_explains_repo_base_mistake(home, repo):
    with pytest.raises(RepoError, match="it is general.repo_base itself") as exc:
        inspect_repo(repo, home, repo)
    assert f'repo_base = "{repo.parent}"' in str(exc.value)
    assert "oap run project" in str(exc.value)


def test_inspect_requires_git(repo_base, home):
    plain = repo_base / "plain"
    plain.mkdir()
    with pytest.raises(RepoError, match="not a git repository"):
        inspect_repo(plain, home, repo_base)


def test_inspect_rejects_colon(repo_base, home):
    odd = repo_base / "a:b"
    (odd / ".git").mkdir(parents=True)
    with pytest.raises(RepoError, match="contains ':'"):
        inspect_repo(odd, home, repo_base)


def _make_worktree(main: Path, wt: Path, relative: bool) -> Path:
    gitdir = main / ".git" / "worktrees" / wt.name
    gitdir.mkdir(parents=True)
    (gitdir / "commondir").write_text("../..\n")
    wt.mkdir()
    target = Path("..") / main.name / ".git" / "worktrees" / wt.name if relative else gitdir
    (wt / ".git").write_text(f"gitdir: {target}\n")
    return gitdir


@pytest.mark.parametrize("relative", [False, True])
def test_inspect_worktree_protects_main_git(repo, repo_base, home, relative):
    wt = repo_base / "project-ticket"
    _make_worktree(repo, wt, relative)
    info = inspect_repo(wt, home, repo_base)
    assert info.git_ro_paths == [wt.resolve() / ".git", (repo / ".git").resolve()]


def test_inspect_worktree_with_gitdir_outside_common_dir(repo_base, home, tmp_path):
    common = tmp_path / "common.git"
    common.mkdir()
    gitdir = tmp_path / "wt-gitdir"
    gitdir.mkdir()
    (gitdir / "commondir").write_text(str(common))
    wt = repo_base / "wt"
    wt.mkdir()
    (wt / ".git").write_text(f"gitdir: {gitdir}\n")
    info = inspect_repo(wt, home, repo_base)
    assert info.git_ro_paths == [p.resolve() for p in (wt / ".git", common, gitdir)]


def test_inspect_worktree_missing_gitdir(repo_base, home):
    wt = repo_base / "wt"
    wt.mkdir()
    (wt / ".git").write_text("gitdir: /does/not/exist\n")
    with pytest.raises(RepoError, match="not found"):
        inspect_repo(wt, home, repo_base)


def test_inspect_invalid_git_file(repo_base, home):
    wt = repo_base / "wt"
    wt.mkdir()
    (wt / ".git").write_text("garbage\n")
    with pytest.raises(RepoError, match="not a valid gitdir"):
        inspect_repo(wt, home, repo_base)
