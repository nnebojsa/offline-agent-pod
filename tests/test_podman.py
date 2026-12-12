import signal
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from offline_agent_pod import podman
from offline_agent_pod.config import ContainerSettings, LlmSettings, ModelProfile
from offline_agent_pod.constants import AGENT_CONFIG_DIR, AGENT_HOME, MODEL_PATH, TEMPLATE_PATH
from offline_agent_pod.repo import RepoInfo


@pytest.fixture
def model():
    return ModelProfile(name="m", file=Path("/models/q.gguf"), alias="q", ctx=8192, args=["--temp", "0.6"])


@pytest.fixture
def repo_info():
    return RepoInfo(path=Path("/home/u/repos/p"), git_ro_paths=[Path("/home/u/repos/p/.git")])


def after(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def values(cmd: list[str], flag: str) -> list[str]:
    return [cmd[i + 1] for i, v in enumerate(cmd) if v == flag]


def test_volume_arg():
    assert podman.volume_arg("/a", "/b", ["ro"], False) == ["-v", "/a:/b:ro"]
    assert podman.volume_arg("/a", "/b", ["ro"], True) == ["-v", "/a:/b:ro,z"]
    assert podman.volume_arg("/a", "/b", [], False) == ["-v", "/a:/b"]


def test_pod_create_without_network():
    cmd = podman.pod_create_cmd("oap-p-1", Path("/r"), "s1")
    assert cmd[:4] == ["pod", "create", "--name", "oap-p-1"]
    assert after(cmd, "--network") == "none"
    assert after(cmd, "--userns") == "keep-id"
    assert "io.offline-agent-pod.repo=/r" in values(cmd, "--label")


def test_llm_server_args_defaults(model):
    args = podman.llm_server_args(model, LlmSettings(), "cpu")
    assert args[:6] == ["-m", MODEL_PATH, "-c", "8192", "-np", "2"]
    assert "--kv-unified" in args
    assert "-t" not in args and "-tb" not in args and "-ngl" not in args
    for flag in ("--no-webui", "--offline", "--jinja"):
        assert flag in args
    assert after(args, "-fa") == "on"
    assert after(args, "--alias") == "q"
    assert args[-2:] == ["--temp", "0.6"]


def test_llm_server_args_options(model):
    model.chat_template = Path("/t.jinja")
    llm = LlmSettings(threads=4, threads_batch=6, kv_unified=False, gpu_layers=0, extra_args=["--x"])
    args = podman.llm_server_args(model, llm, "vulkan")
    assert (after(args, "-t"), after(args, "-tb"), after(args, "-ngl")) == ("4", "6", "0")
    assert "--kv-unified" not in args
    assert after(args, "--chat-template-file") == TEMPLATE_PATH
    assert args[-3:] == ["--temp", "0.6", "--x"]


def test_llm_run_cmd_cpu(model):
    cmd = podman.llm_run_cmd(pod="p", name="p-llm", image="img", model=model, llm=LlmSettings(),
                             backend="cpu", repo=Path("/r"), session="s", relabel=False)
    assert cmd[:6] == ["run", "-d", "--pod", "p", "--name", "p-llm"]
    for flag in podman.HARDENING:
        assert flag in cmd
    assert f"/models/q.gguf:{MODEL_PATH}:ro" in values(cmd, "-v")
    assert "LLAMA_ARG_HOST=127.0.0.1" in values(cmd, "-e")
    assert "--device" not in cmd
    image_at = cmd.index("img")
    assert cmd[image_at + 1:image_at + 3] == ["-m", MODEL_PATH]


def test_llm_run_cmd_vulkan_with_template_and_relabel(model):
    model.chat_template = Path("/t.jinja")
    cmd = podman.llm_run_cmd(pod="p", name="p-llm", image="img", model=model, llm=LlmSettings(),
                             backend="vulkan", repo=Path("/r"), session="s", relabel=True)
    assert values(cmd, "-v") == [f"/models/q.gguf:{MODEL_PATH}:ro,z", f"/t.jinja:{TEMPLATE_PATH}:ro,z"]
    assert after(cmd, "--device") == "/dev/dri"
    assert after(cmd, "--group-add") == "keep-groups"
    assert cmd.index("--device") < cmd.index("img")


def test_agent_run_cmd(repo_info):
    container = ContainerSettings(pids_limit=100, memory="8g", cpus="3")
    cmd = podman.agent_run_cmd(
        pod="p", name="p-agent", image="agent-img", repo=repo_info, config_dir=Path("/run/cfg"),
        volume="vol", env={"A": "1"}, command=["little-coder", "--model", "x"],
        container=container, session="s", relabel=False)
    assert cmd[:4] == ["run", "--rm", "-it", "--init"]
    assert after(cmd, "--pod") == "p"
    assert "--network" not in cmd
    assert (after(cmd, "--pids-limit"), after(cmd, "--memory"), after(cmd, "--cpus")) == ("100", "8g", "3")
    assert values(cmd, "-v") == [
        f"vol:{AGENT_HOME}:U",
        "/home/u/repos/p:/home/u/repos/p:rw",
        "/home/u/repos/p/.git:/home/u/repos/p/.git:ro",
        f"/run/cfg:{AGENT_CONFIG_DIR}:ro",
    ]
    assert after(cmd, "-w") == "/home/u/repos/p"
    assert values(cmd, "-e") == ["A=1"]
    assert cmd[-4:] == ["agent-img", "little-coder", "--model", "x"]


def test_agent_run_cmd_without_limits(repo_info):
    cmd = podman.agent_run_cmd(
        pod="p", name="n", image="i", repo=repo_info, config_dir=Path("/c"), volume="v", env={},
        command=["a"], container=ContainerSettings(pids_limit=0), session="s", relabel=True)
    assert "--pids-limit" not in cmd and "--memory" not in cmd and "--cpus" not in cmd
    assert "/home/u/repos/p:/home/u/repos/p:rw,z" in values(cmd, "-v")


def test_shell_run_cmd(repo_info):
    cmd = podman.shell_run_cmd(name="sh", image="base", repo=repo_info, container=ContainerSettings(),
                               env={"HOME": AGENT_HOME}, relabel=False)
    assert after(cmd, "--network") == "none"
    assert after(cmd, "--userns") == "keep-id"
    assert after(cmd, "--tmpfs").startswith(AGENT_HOME)
    assert "/home/u/repos/p/.git:/home/u/repos/p/.git:ro" in values(cmd, "-v")
    assert cmd[-2:] == ["base", "bash"]


def test_build_and_pull():
    assert podman.build_cmd("tag", Path("/ctx"), {"A": "1", "B": "2"}) == [
        "build", "-t", "tag", "--build-arg", "A=1", "--build-arg", "B=2", "/ctx"]
    assert podman.pull_cmd("img") == ["pull", "img"]


def test_runner_run_uses_binary():
    with patch("offline_agent_pod.podman.subprocess.run") as run:
        podman.Runner("podman-x").run(["ps"], capture=False, timeout=3)
    run.assert_called_once_with(["podman-x", "ps"], capture_output=False, text=True, check=False, timeout=3)


def test_runner_interactive_ignores_sigint_meanwhile():
    seen = {}

    def fake_call(args, preexec_fn):
        seen["handler"] = signal.getsignal(signal.SIGINT)
        seen["args"] = args
        return 7

    before = signal.getsignal(signal.SIGINT)
    with patch("offline_agent_pod.podman.subprocess.call", side_effect=fake_call):
        assert podman.Runner().interactive(["run", "x"]) == 7
    assert seen["handler"] is signal.SIG_IGN
    assert seen["args"] == ["podman", "run", "x"]
    assert signal.getsignal(signal.SIGINT) is before


def test_default_sigint_restores_default():
    with patch("offline_agent_pod.podman.signal.signal") as sig:
        podman._default_sigint()
    sig.assert_called_once_with(signal.SIGINT, signal.SIG_DFL)


def test_runner_is_mockable():
    mock = MagicMock(spec=podman.Runner)
    mock.run(["x"])
    mock.run.assert_called_once_with(["x"])


def test_include_mounts_for_agent_and_shell(repo_info):
    from offline_agent_pod.repo import Include
    includes = [Include(Path("/tmp/s.txt"), "/mnt/include/s.txt")]
    agent = podman.agent_run_cmd(
        pod="p", name="n", image="i", repo=repo_info, config_dir=Path("/c"), volume="v", env={},
        command=["a"], container=ContainerSettings(), session="s", relabel=True, includes=includes)
    shell = podman.shell_run_cmd(name="sh", image="b", repo=repo_info, container=ContainerSettings(),
                                 env={}, relabel=False, includes=includes)
    assert "/tmp/s.txt:/mnt/include/s.txt:ro,z" in values(agent, "-v")
    assert "/tmp/s.txt:/mnt/include/s.txt:ro" in values(shell, "-v")
    assert agent.index("/tmp/s.txt:/mnt/include/s.txt:ro,z") < agent.index("i")
