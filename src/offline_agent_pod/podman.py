"""Podman command lines and a thin runner around subprocess.

The builders only return argument lists; nothing is executed here except in
Runner, which keeps the commands testable without Podman.
"""

from __future__ import annotations

import signal
import subprocess
from pathlib import Path

from .config import ContainerSettings, LlmSettings, ModelProfile
from .constants import (
    AGENT_CONFIG_DIR, AGENT_HOME, LABEL_REPO, LABEL_ROLE, LABEL_SESSION,
    LLM_HOST, LLM_PORT, MODEL_PATH, TEMPLATE_PATH,
)
from .repo import Include, RepoInfo

HARDENING = ["--read-only", "--cap-drop", "all", "--security-opt", "no-new-privileges"]


class Runner:
    """Executes podman; replaced by a MagicMock in tests."""

    def __init__(self, binary: str = "podman"):
        self.binary = binary

    def run(self, args: list[str], *, capture: bool = True, check: bool = False,
            timeout: float | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [self.binary, *args],
            capture_output=capture,
            text=True,
            check=check,
            timeout=timeout,
        )

    def interactive(self, args: list[str]) -> int:
        """Run attached to the terminal (agent UI, shell).

        Ctrl-C belongs to the agent; this process ignores it meanwhile, so
        cleanup only starts once podman has returned.
        """
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            return subprocess.call([self.binary, *args], preexec_fn=_default_sigint)
        finally:
            signal.signal(signal.SIGINT, previous)


def _default_sigint() -> None:
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def volume_arg(src: str | Path, dst: str | Path, options: list[str], relabel: bool) -> list[str]:
    opts = list(options)
    if relabel:
        opts.append("z")
    spec = f"{src}:{dst}"
    if opts:
        spec += ":" + ",".join(opts)
    return ["-v", spec]


def labels(repo: Path, session: str, role: str, meta: dict[str, str] | None = None) -> list[str]:
    args = [
        "--label", f"{LABEL_REPO}={repo}",
        "--label", f"{LABEL_SESSION}={session}",
        "--label", f"{LABEL_ROLE}={role}",
    ]
    for key, value in (meta or {}).items():
        args += ["--label", f"{key}={value}"]
    return args


def pod_create_cmd(pod: str, repo: Path, session: str, meta: dict[str, str] | None = None) -> list[str]:
    # No network at all: the containers of the pod only share the loopback interface.
    return [
        "pod", "create", "--name", pod,
        "--network", "none",
        "--userns", "keep-id",
        *labels(repo, session, "pod", meta),
    ]


def llm_server_args(model: ModelProfile, llm: LlmSettings, backend: str) -> list[str]:
    args = ["-m", MODEL_PATH, "-c", str(model.ctx), "-np", str(llm.parallel)]
    if llm.kv_unified:
        args.append("--kv-unified")
    if llm.threads != "auto":
        args += ["-t", str(llm.threads)]
    if llm.threads_batch != "auto":
        args += ["-tb", str(llm.threads_batch)]
    args += [
        "-fa", llm.flash_attn,
        "--jinja",
        "--alias", model.alias,
        "--timeout", str(llm.request_timeout),
        "--no-webui",
        "--offline",
    ]
    if backend == "vulkan":
        args += ["-ngl", str(llm.gpu_layers)]
    if model.chat_template is not None:
        args += ["--chat-template-file", TEMPLATE_PATH]
    return args + list(model.args) + list(llm.extra_args)


def llm_run_cmd(*, pod: str, name: str, image: str, model: ModelProfile, llm: LlmSettings,
                backend: str, repo: Path, session: str, relabel: bool,
                meta: dict[str, str] | None = None) -> list[str]:
    cmd = [
        "run", "-d", "--pod", pod, "--name", name,
        *labels(repo, session, "llm", meta),
        *HARDENING,
        "-e", f"LLAMA_ARG_HOST={LLM_HOST}",
        "-e", f"LLAMA_ARG_PORT={LLM_PORT}",
        *volume_arg(model.file, MODEL_PATH, ["ro"], relabel),
    ]
    if model.chat_template is not None:
        cmd += volume_arg(model.chat_template, TEMPLATE_PATH, ["ro"], relabel)
    if backend == "vulkan":
        cmd += ["--device", "/dev/dri", "--group-add", "keep-groups"]
    return cmd + [image, *llm_server_args(model, llm, backend)]


def _limits(container: ContainerSettings) -> list[str]:
    args: list[str] = []
    if container.pids_limit > 0:
        args += ["--pids-limit", str(container.pids_limit)]
    if container.memory:
        args += ["--memory", container.memory]
    if container.cpus:
        args += ["--cpus", container.cpus]
    return args


def _repo_mounts(repo: RepoInfo, relabel: bool) -> list[str]:
    # Same path as on the host, so absolute gitdir references of worktrees stay valid.
    args = volume_arg(repo.path, repo.path, ["rw"], relabel)
    for path in repo.git_ro_paths:
        args += volume_arg(path, path, ["ro"], relabel)
    return args


def _include_mounts(includes: list[Include], relabel: bool) -> list[str]:
    args: list[str] = []
    for inc in includes:
        args += volume_arg(inc.source, inc.target, ["ro"], relabel)
    return args


def _env_args(env: dict[str, str]) -> list[str]:
    args: list[str] = []
    for key, value in env.items():
        args += ["-e", f"{key}={value}"]
    return args


def agent_run_cmd(*, pod: str, name: str, image: str, repo: RepoInfo, config_dir: Path,
                  volume: str, env: dict[str, str], command: list[str],
                  container: ContainerSettings, session: str, relabel: bool,
                  includes: list[Include] | None = None, meta: dict[str, str] | None = None) -> list[str]:
    return [
        "run", "--rm", "-it", "--init", "--pod", pod, "--name", name, "--tz", "local",
        *labels(repo.path, session, "agent", meta),
        *HARDENING,
        *_limits(container),
        "-v", f"{volume}:{AGENT_HOME}:U",
        *_repo_mounts(repo, relabel),
        *volume_arg(config_dir, AGENT_CONFIG_DIR, ["ro"], relabel),
        *_include_mounts(includes or [], relabel),
        "-w", str(repo.path),
        *_env_args(env),
        image, *command,
    ]


def shell_run_cmd(*, name: str, image: str, repo: RepoInfo, container: ContainerSettings,
                  env: dict[str, str], relabel: bool, includes: list[Include] | None = None) -> list[str]:
    # Plain container without LLM: for running tests by hand.
    return [
        "run", "--rm", "-it", "--init", "--name", name, "--tz", "local",
        "--network", "none", "--userns", "keep-id",
        "--label", f"{LABEL_REPO}={repo.path}", "--label", f"{LABEL_ROLE}=shell",
        *HARDENING,
        *_limits(container),
        "--tmpfs", f"{AGENT_HOME}:rw,mode=1777",
        *_repo_mounts(repo, relabel),
        *_include_mounts(includes or [], relabel),
        "-w", str(repo.path),
        *_env_args(env),
        image, "bash",
    ]


def build_cmd(tag: str, context_dir: Path, build_args: dict[str, str]) -> list[str]:
    cmd = ["build", "-t", tag]
    for key, value in build_args.items():
        cmd += ["--build-arg", f"{key}={value}"]
    return cmd + [str(context_dir)]


def pull_cmd(image: str) -> list[str]:
    return ["pull", image]
