from pathlib import Path
from unittest.mock import MagicMock

import pytest

from offline_agent_pod import session
from offline_agent_pod.agents import LittleCoder
from offline_agent_pod.postcheck import Snapshot
from offline_agent_pod.repo import RepoInfo, inspect_repo
from offline_agent_pod.session import AgentSession, SessionError

from conftest import completed


class FakePodman:
    """Answers podman calls by command; records the order."""

    def __init__(self, health=(0,), status="running", running_pods="", fail=None):
        self.health = list(health)
        self.status = status
        self.running_pods = running_pods
        self.fail = fail or set()
        self.calls: list[list[str]] = []

    def __call__(self, args, **_):
        self.calls.append(args)
        key = " ".join(args[:2])
        if key in self.fail:
            return completed(rc=1, err="boom\ndetail")
        if key == "pod ps":
            return completed(out=self.running_pods)
        if key == "container inspect":
            return completed(out=self.status + "\n")
        if args[0] == "exec":
            return completed(rc=self.health.pop(0) if self.health else 0)
        if args[0] == "logs":
            return completed(out="selected slot by lcp\nselected slot by LRU\n", err="forcing full prompt\n")
        return completed()

    def keys(self):
        return [" ".join(c[:2]) for c in self.calls]


@pytest.fixture
def info(repo, home, repo_base):
    return inspect_repo(repo, home, repo_base)


def make_session(cfg, info, runner, tmp_path, **kw):
    return AgentSession(cfg=cfg, repo=info, agent=LittleCoder(), settings=cfg.agents["little-coder"],
                        model=cfg.models["m1"], backend="cpu", mode="auto", runner=runner, relabel=False,
                        extra_args=["--x"], sleep=lambda _: None, root=tmp_path / "run", **kw)


def test_slug_and_names(cfg, info, runner, tmp_path):
    assert session.slug("My Repo_1!") == "my-repo-1"
    assert session.slug("!!!") == "repo"
    s = make_session(cfg, info, runner, tmp_path)
    assert s.pod.startswith("oap-project-")
    assert s.llm_name == s.pod + "-llm" and s.agent_name == s.pod + "-agent"


def test_cache_stats():
    stats = session.cache_stats("selected slot by LCP\nselected slot by lcs\nselected slot by lru\nforcing full prompt")
    assert (stats.lcp, stats.lru, stats.full) == (2, 1, 1)


def test_terminal_env(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("COLORTERM", raising=False)
    assert session.terminal_env() == {"HOME": "/home/agent", "TERM": "xterm-256color"}


def test_protect_nested_git(tmp_path):
    info = RepoInfo(path=tmp_path, git_ro_paths=[tmp_path / ".git"])
    session.protect_nested_git(info, Snapshot(nested_git={tmp_path / "b" / ".git", tmp_path / "a" / ".git"}))
    assert info.git_ro_paths == [tmp_path / ".git", tmp_path / "a" / ".git", tmp_path / "b" / ".git"]
    with pytest.raises(SessionError, match="contains ':'"):
        session.protect_nested_git(info, Snapshot(nested_git={tmp_path / "x:y" / ".git"}))


def test_run_happy_path(cfg, info, runner, tmp_path, capsys):
    fake = FakePodman(health=(1, 1, 0))
    runner.run.side_effect = fake
    seen = {}

    def agent_runs(args):
        seen["args"] = args
        cfg_mount = [a for a in args if a.endswith(":/opt/oap:ro")][0]
        seen["models"] = (Path(cfg_mount.split(":")[0]) / "models.json").read_text()
        return 3

    runner.interactive.side_effect = agent_runs
    s = make_session(cfg, info, runner, tmp_path)
    assert s.run() == 3

    assert fake.keys() == ["pod ps", "pod create", "run -d", "container inspect", "exec " + s.llm_name,
                           "container inspect", "exec " + s.llm_name, "container inspect",
                           "exec " + s.llm_name, "logs " + s.llm_name, "pod rm"]
    args = seen["args"]
    assert args[args.index("--pod") + 1] == s.pod
    assert args[-4:] == ["little-coder", "--model", "llamacpp/model-one", "--x"]
    assert '"contextWindow": 4096' in seen["models"]
    assert not any((tmp_path / "run").iterdir())
    out = capsys.readouterr().out
    assert "LCP=1 LRU=1, full prompt reprocessing: 1" in out
    assert "no changes to files that the host may execute" in out


def test_run_refuses_second_agent(cfg, info, runner, tmp_path):
    runner.run.side_effect = FakePodman(running_pods="oap-project-abc\n")
    with pytest.raises(SessionError, match="already running") as exc:
        make_session(cfg, info, runner, tmp_path).run()
    assert "oap-project-abc" in exc.value.hints[0]
    runner.interactive.assert_not_called()


def test_llm_stops_while_loading(cfg, info, runner, tmp_path):
    fake = FakePodman(status="exited")
    runner.run.side_effect = fake
    with pytest.raises(SessionError, match="stopped"):
        make_session(cfg, info, runner, tmp_path).run()
    assert fake.keys()[-1] == "pod rm"
    runner.interactive.assert_not_called()


def test_llm_timeout(cfg, info, runner, tmp_path):
    fake = FakePodman(health=[1] * 100)
    runner.run.side_effect = fake
    ticks = iter(range(0, 10000, 100))
    s = make_session(cfg, info, runner, tmp_path, clock=lambda: next(ticks))
    with pytest.raises(SessionError, match="not ready after 300 s"):
        s.run()
    assert fake.keys()[-1] == "pod rm"


def test_pod_create_failure_skips_pod_removal(cfg, info, runner, tmp_path):
    fake = FakePodman(fail={"pod create"})
    runner.run.side_effect = fake
    with pytest.raises(SessionError, match="creating the pod failed") as exc:
        make_session(cfg, info, runner, tmp_path).run()
    assert exc.value.hints == ["boom", "detail"]
    assert "pod rm" not in fake.keys()


def test_report_after_agent_changed_files(cfg, info, runner, tmp_path, capsys):
    runner.run.side_effect = FakePodman()

    def agent_writes(_args):
        (info.path / "Makefile").write_text("all:\n")
        (info.path / "nested" / ".git").mkdir(parents=True)
        return 0

    runner.interactive.side_effect = agent_writes
    make_session(cfg, info, runner, tmp_path).run()
    out = capsys.readouterr().out
    assert "new nested git entries" in out
    assert f"added: {info.path / 'Makefile'}" in out


def test_existing_submodule_git_is_mounted_read_only(cfg, info, runner, tmp_path):
    (info.path / "sub").mkdir()
    (info.path / "sub" / ".git").write_text("gitdir: ../.git/modules/sub\n")
    runner.run.side_effect = FakePodman()
    make_session(cfg, info, runner, tmp_path).run()
    args = runner.interactive.call_args.args[0]
    sub = info.path / "sub" / ".git"
    assert f"{sub}:{sub}:ro" in args


def test_pod_removal_failure_is_reported(cfg, info, runner, tmp_path, capsys):
    runner.run.side_effect = FakePodman(fail={"pod rm"})
    make_session(cfg, info, runner, tmp_path).run()
    assert "could not be removed" in capsys.readouterr().out


def test_run_shell(cfg, info, runner):
    runner.interactive.return_value = 5
    assert session.run_shell(cfg, info, runner, relabel=True) == 5
    args = runner.interactive.call_args.args[0]
    assert args[-2:] == [cfg.container.base_image, "bash"]
    assert f"{info.path}:{info.path}:rw,z" in args


def test_build_images_order(cfg, runner, tmp_path):
    session.build_images(cfg, runner, tmp_path, [(LittleCoder(), cfg.agents["little-coder"])], ["cpu", "vulkan"])
    calls = [c.args[0] for c in runner.run.call_args_list]
    assert [c[0] for c in calls] == ["build", "build", "pull", "pull"]
    assert calls[0][-1] == str(tmp_path / "containers" / "base")
    assert "PYTHON_VERSION=3.12" in calls[0]
    assert f"BASE_IMAGE={cfg.container.base_image}" in calls[1]
    assert "LITTLE_CODER_VERSION=latest" in calls[1]
    assert calls[2] == ["pull", cfg.llm.image_cpu] and calls[3] == ["pull", cfg.llm.image_vulkan]
    assert all(c.kwargs == {"capture": False} for c in runner.run.call_args_list)


def test_build_images_stops_on_failure(cfg, runner, tmp_path):
    runner.run.return_value = completed(rc=1)
    with pytest.raises(SessionError, match="base image"):
        session.build_images(cfg, runner, tmp_path, [], ["cpu"], pull=False)
    assert runner.run.call_count == 1


def test_runner_mock_shape(runner):
    assert isinstance(runner, MagicMock)


def test_includes_are_mounted_and_announced(cfg, info, runner, tmp_path, capsys):
    from offline_agent_pod.repo import Include
    runner.run.side_effect = FakePodman()
    inc = Include(tmp_path / "skeleton.txt", "/mnt/include/skeleton.txt")
    make_session(cfg, info, runner, tmp_path, includes=[inc]).run()
    assert f"{inc.source}:{inc.target}:ro" in runner.interactive.call_args.args[0]
    assert f"read-only: {inc.source} -> {inc.target}" in capsys.readouterr().out


def test_run_shell_with_includes(cfg, info, runner, tmp_path):
    from offline_agent_pod.repo import Include
    inc = Include(tmp_path / "x", "/mnt/include/x")
    session.run_shell(cfg, info, runner, relabel=False, includes=[inc])
    assert f"{inc.source}:{inc.target}:ro" in runner.interactive.call_args.args[0]


def test_find_llm_containers(runner, tmp_path):
    runner.run.return_value = completed(out="b-llm\n\na-llm\n")
    assert session.find_llm_containers(runner, tmp_path) == ["a-llm", "b-llm"]
    args = runner.run.call_args.args[0]
    assert args[-2:] == ["--format", "{{.Names}}"]
    assert f"label=io.offline-agent-pod.repo={tmp_path}" in args


def test_metadata_labels_on_pod_llm_and_agent(cfg, info, runner, tmp_path):
    fake = FakePodman()
    runner.run.side_effect = fake
    make_session(cfg, info, runner, tmp_path).run()
    expected = {"io.offline-agent-pod.agent=little-coder", "io.offline-agent-pod.model=m1",
                "io.offline-agent-pod.backend=cpu", "io.offline-agent-pod.mode=auto"}
    pod_create = next(c for c in fake.calls if c[:2] == ["pod", "create"])
    llm_run = next(c for c in fake.calls if c[:2] == ["run", "-d"])
    agent_run = runner.interactive.call_args.args[0]
    for cmd in (pod_create, llm_run, agent_run):
        assert expected <= {cmd[i + 1] for i, v in enumerate(cmd) if v == "--label"}
