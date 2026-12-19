from pathlib import Path
from unittest.mock import patch

import pytest

from offline_agent_pod import cli
from offline_agent_pod.cli import App
from offline_agent_pod.preflight import HostPaths, Identity

from conftest import completed

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def conf(tmp_path, repo_base, model_file):
    path = tmp_path / "config.toml"
    path.write_text(
        f'[general]\nrepo_base = "{repo_base}"\nmodel = "m1"\n'
        f'[models.m1]\nfile = "{model_file}"\nalias = "model-one"\nctx = 4096\n'
    )
    return path


@pytest.fixture
def paths(tmp_path):
    root = tmp_path / "host"
    root.mkdir()
    (root / "subuid").write_text("alice:1:2\n")
    (root / "subgid").write_text("alice:1:2\n")
    return HostPaths(meminfo=root / "meminfo", selinux=root / "selinux", dri=root / "dri",
                     cgroup=root / "cgroup", subuid=root / "subuid", subgid=root / "subgid")


@pytest.fixture
def app(runner, repo, home, paths):
    def run(args, **_):
        return completed(out="4.9.3\n") if args[0] == "version" else completed()
    runner.run.side_effect = run
    with patch("offline_agent_pod.preflight.shutil.which", return_value="/usr/bin/podman"):
        yield App(runner=runner, cwd=repo, home=home, identity=Identity("alice", 1000, 1000),
                  paths=paths, isatty=lambda: True, project_root=PROJECT_ROOT)


def test_split_agent_args():
    assert cli.split_agent_args(["run", "p", "--", "-x", "--", "y"]) == (["run", "p"], ["-x", "--", "y"])
    assert cli.split_agent_args(["run"]) == (["run"], [])


def test_version(app, capsys):
    assert app.main(["version"]) == 0
    assert capsys.readouterr().out.startswith("offline-agent-pod ")


def test_init_creates_and_protects_file(app, tmp_path, capsys):
    target = tmp_path / "new" / "config.toml"
    assert app.main(["--config", str(target), "init"]) == 0
    assert target.read_text() == (PROJECT_ROOT / "config.example.toml").read_text()
    assert app.main(["--config", str(target), "init"]) == 1
    assert "already exists" in capsys.readouterr().err
    assert app.main(["--config", str(target), "init", "--force"]) == 0


def test_list(app, conf, capsys):
    assert app.main(["--config", str(conf), "list"]) == 0
    out = capsys.readouterr().out
    assert "*m1" in out and "alias=model-one" in out
    assert "*little-coder" in out and "mode=auto" in out


def test_check_passes(app, conf, capsys):
    assert app.main(["--config", str(conf), "check"]) == 0
    out = capsys.readouterr().out
    assert "all checks passed" in out
    assert "repository" in out and "project" in out


def test_check_reports_missing_model(app, conf, model_file, capsys):
    model_file.unlink()
    assert app.main(["--config", str(conf), "check"]) == 1
    assert "model file not found" in capsys.readouterr().err


def test_config_error_is_reported(app, tmp_path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text('[general]\nbackend = "cuda"\n')
    assert app.main(["--config", str(bad), "list"]) == 1
    assert "general.backend" in capsys.readouterr().err


def test_repo_error_is_reported(app, conf, capsys):
    assert app.main(["--config", str(conf), "check", "missing"]) == 1
    assert "not found" in capsys.readouterr().err


def test_run_requires_terminal(app, conf, capsys):
    app.isatty = lambda: False
    assert app.main(["--config", str(conf), "run"]) == 1
    assert "interactive terminal" in capsys.readouterr().err


def test_run_rejects_unknown_mode(app, conf, capsys):
    assert app.main(["--config", str(conf), "run", "--mode", "yolo"]) == 1
    assert "mode 'yolo' is not supported" in capsys.readouterr().err


def test_run_starts_session_with_agent_args(app, conf, repo):
    with patch("offline_agent_pod.cli.AgentSession") as session_cls, \
         patch("offline_agent_pod.cli.signal.signal") as sig:
        session_cls.return_value.run.return_value = 0
        assert app.main(["--config", str(conf), "run", "project", "--mode", "manual", "--", "--foo"]) == 0
    kwargs = session_cls.call_args.kwargs
    assert kwargs["mode"] == "manual"
    assert kwargs["extra_args"] == ["--foo"]
    assert kwargs["repo"].path == repo.resolve()
    assert kwargs["backend"] == "cpu"
    assert sig.call_count == 2


def test_run_aborts_on_failed_checks(app, conf, model_file, capsys):
    model_file.unlink()
    with patch("offline_agent_pod.cli.AgentSession") as session_cls:
        assert app.main(["--config", str(conf), "run"]) == 1
    session_cls.assert_not_called()


def test_session_error_is_reported(app, conf, capsys):
    from offline_agent_pod.session import SessionError
    with patch("offline_agent_pod.cli.AgentSession") as session_cls, patch("offline_agent_pod.cli.signal.signal"):
        session_cls.return_value.run.side_effect = SessionError("broken", ["hint one"])
        assert app.main(["--config", str(conf), "run"]) == 1
    captured = capsys.readouterr()
    assert "broken" in captured.err and "hint one" in captured.out


def test_agent_args_only_for_run(app, conf, capsys):
    assert app.main(["--config", str(conf), "check", "--", "-x"]) == 2


def test_shell(app, conf):
    with patch("offline_agent_pod.cli.run_shell", return_value=0) as shell:
        assert app.main(["--config", str(conf), "shell"]) == 0
    assert shell.call_args.args[1].name == "project"


def test_shell_requires_terminal(app, conf):
    app.isatty = lambda: False
    assert app.main(["--config", str(conf), "shell"]) == 1


def test_build_selects_agents_and_backends(app, conf):
    with patch("offline_agent_pod.cli.build_images") as build:
        assert app.main(["--config", str(conf), "build", "--backend", "all"]) == 0
    _, _, root, agents, backends = build.call_args.args
    assert root == PROJECT_ROOT
    assert [a.name for a, _ in agents] == ["little-coder"]
    assert backends == ["cpu", "vulkan"]
    assert build.call_args.kwargs == {"pull": True}


def test_main_uses_sys_argv(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["oap", "version"])
    assert cli.main() == 0


def test_run_passes_includes(app, conf, tmp_path):
    (tmp_path / "skeleton.txt").write_text("x")
    with patch("offline_agent_pod.cli.AgentSession") as session_cls, patch("offline_agent_pod.cli.signal.signal"):
        session_cls.return_value.run.return_value = 0
        assert app.main(["--config", str(conf), "run", "--include", str(tmp_path / "skeleton.txt")]) == 0
    includes = session_cls.call_args.kwargs["includes"]
    assert [i.target for i in includes] == ["/mnt/include/skeleton.txt"]


def test_check_lists_includes_and_warns_on_credentials(app, conf, home, capsys):
    (home / ".ssh").mkdir()
    (home / "docs").mkdir()
    assert app.main(["--config", str(conf), "check", "--include", str(home / "docs"),
                     "--include", str(home / ".ssh")]) == 0
    out = capsys.readouterr().out
    assert f"include {home / 'docs'} -> /mnt/include/docs" in out
    assert "looks like a credential directory" in out


def test_include_error_is_reported(app, conf, capsys):
    assert app.main(["--config", str(conf), "run", "--include", "/nope/missing"]) == 1
    assert "--include: not found" in capsys.readouterr().err


def test_shell_passes_includes(app, conf, tmp_path):
    (tmp_path / "spec.md").write_text("x")
    with patch("offline_agent_pod.cli.run_shell", return_value=0) as shell:
        assert app.main(["--config", str(conf), "shell", "--include", str(tmp_path / "spec.md")]) == 0
    assert shell.call_args.args[4][0].target == "/mnt/include/spec.md"


def logs_app(app, names: str):
    def run(args, **_):
        if args[0] == "ps":
            return completed(out=names)
        return completed()
    app.runner.run.side_effect = run
    return app


def test_logs_follows_the_only_session(app, conf):
    logs_app(app, "oap-project-abc-llm\n")
    app.runner.interactive.return_value = 0
    assert app.main(["--config", str(conf), "logs"]) == 0
    app.runner.interactive.assert_called_once_with(["logs", "-f", "oap-project-abc-llm"])
    ps_args = app.runner.run.call_args.args[0]
    assert "label=io.offline-agent-pod.role=llm" in ps_args
    assert not any(a.startswith("label=io.offline-agent-pod.repo=") for a in ps_args)


def test_logs_for_repository_without_follow(app, conf, repo):
    logs_app(app, "oap-project-abc-llm\n")
    assert app.main(["--config", str(conf), "logs", "project", "--no-follow", "--tail", "50"]) == 0
    app.runner.interactive.assert_called_once_with(["logs", "--tail", "50", "oap-project-abc-llm"])
    assert f"label=io.offline-agent-pod.repo={repo.resolve()}" in app.runner.run.call_args.args[0]


def test_logs_without_session(app, conf, capsys):
    logs_app(app, "")
    assert app.main(["--config", str(conf), "logs"]) == 1
    assert "no running session" in capsys.readouterr().err
    app.runner.interactive.assert_not_called()


def test_logs_with_several_sessions(app, conf, capsys):
    logs_app(app, "oap-a-1-llm\noap-b-2-llm\n")
    assert app.main(["--config", str(conf), "logs"]) == 1
    captured = capsys.readouterr()
    assert "several sessions" in captured.err
    assert "oap-a-1-llm" in captured.out and "oap-b-2-llm" in captured.out


@pytest.mark.parametrize("rc, expected", [(130, 0), (-2, 0), (125, 125)])
def test_logs_ctrl_c_is_not_an_error(app, conf, rc, expected):
    logs_app(app, "oap-project-abc-llm\n")
    app.runner.interactive.return_value = rc
    assert app.main(["--config", str(conf), "logs"]) == expected


def test_build_all_agents(app, conf):
    with patch("offline_agent_pod.cli.build_images") as build:
        assert app.main(["--config", str(conf), "build", "--all", "--no-pull"]) == 0
    assert [a.name for a, _ in build.call_args.args[3]] == ["aider", "cline", "little-coder", "opencode"]
    assert build.call_args.kwargs == {"pull": False}


def test_run_with_opencode(app, conf):
    with patch("offline_agent_pod.cli.AgentSession") as session_cls, patch("offline_agent_pod.cli.signal.signal"):
        session_cls.return_value.run.return_value = 0
        assert app.main(["--config", str(conf), "run", "--agent", "opencode"]) == 0
    kwargs = session_cls.call_args.kwargs
    assert kwargs["agent"].name == "opencode"
    assert kwargs["mode"] == "auto"


def test_run_with_opencode_rejects_little_coder_mode(app, conf, capsys):
    assert app.main(["--config", str(conf), "run", "--agent", "opencode", "--mode", "accept-all"]) == 1
    assert "not supported by opencode" in capsys.readouterr().err


def test_run_with_aider(app, conf):
    with patch("offline_agent_pod.cli.AgentSession") as session_cls, patch("offline_agent_pod.cli.signal.signal"):
        session_cls.return_value.run.return_value = 0
        assert app.main(["--config", str(conf), "run", "--agent", "aider", "--mode", "manual"]) == 0
    kwargs = session_cls.call_args.kwargs
    assert kwargs["agent"].name == "aider"
    assert kwargs["mode"] == "manual"


def test_run_with_aider_rejects_little_coder_mode(app, conf, capsys):
    assert app.main(["--config", str(conf), "run", "--agent", "aider", "--mode", "accept-all"]) == 1
    assert "not supported by aider" in capsys.readouterr().err


def test_run_with_cline(app, conf):
    with patch("offline_agent_pod.cli.AgentSession") as session_cls, patch("offline_agent_pod.cli.signal.signal"):
        session_cls.return_value.run.return_value = 0
        assert app.main(["--config", str(conf), "run", "--agent", "cline"]) == 0
    kwargs = session_cls.call_args.kwargs
    assert kwargs["agent"].name == "cline"
    assert kwargs["mode"] == "auto"


def test_status_lists_sessions(app, conf, capsys):
    from test_status import fake_podman
    app.runner.run.side_effect = fake_podman()
    assert app.main(["--config", str(conf), "status"]) == 0
    assert "served as qwen3.5-9b" in capsys.readouterr().out


def test_status_without_sessions(app, conf, capsys):
    app.runner.run.side_effect = lambda args, **_: completed(out="[]")
    assert app.main(["--config", str(conf), "status", "project"]) == 0
    assert "no running session for" in capsys.readouterr().out
