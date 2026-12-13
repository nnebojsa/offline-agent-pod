"""Lifecycle of one agent session: pod, LLM, agent, cleanup, report."""

from __future__ import annotations

import os
import re
import secrets
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import output, postcheck
from .agents import Agent
from .config import AgentSettings, Config, ModelProfile
from .constants import (
    AGENT_HOME, LABEL_AGENT, LABEL_BACKEND, LABEL_MODE, LABEL_MODEL, LABEL_REPO, LABEL_ROLE,
    LLM_URL, NAME_PREFIX,
)
from .podman import Runner, agent_run_cmd, build_cmd, llm_run_cmd, pod_create_cmd, pull_cmd, shell_run_cmd
from .repo import Include, RepoInfo


class SessionError(Exception):
    def __init__(self, message: str, hints: list[str] | None = None):
        super().__init__(message)
        self.hints = hints or []


@dataclass
class CacheStats:
    lcp: int = 0
    lru: int = 0
    full: int = 0


def slug(name: str) -> str:
    value = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")
    return value[:30] or "repo"


def runtime_root() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
    return Path(base) / "offline-agent-pod"


def terminal_env() -> dict[str, str]:
    env = {"HOME": AGENT_HOME}
    for key in ("TERM", "COLORTERM"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def cache_stats(log_text: str) -> CacheStats:
    text = log_text.lower()
    return CacheStats(
        lcp=len(re.findall(r"selected slot by (?:lcp|lcs)", text)),
        lru=len(re.findall(r"selected slot by lru", text)),
        full=len(re.findall(r"forcing full prompt", text)),
    )


def protect_nested_git(repo: RepoInfo, snap: postcheck.Snapshot) -> None:
    """Mount existing submodule/embedded .git entries read-only as well."""
    for path in sorted(snap.nested_git):
        if ":" in str(path):
            raise SessionError(f"path contains ':' and cannot be mounted: {path}")
        if path not in repo.git_ro_paths:
            repo.git_ro_paths.append(path)


def print_report(report: postcheck.Report) -> None:
    if report.empty:
        output.ok("no changes to files that the host may execute")
        return
    if report.new_nested_git:
        output.warn("new nested git entries were created:")
        for path in report.new_nested_git:
            output.hint(str(path))
        output.hint("remove them before running git there or opening the folder in an editor")
    changes = [("changed", report.changed), ("added", report.added), ("removed", report.removed)]
    if any(paths for _, paths in changes):
        output.warn("files that can run code on the host were modified:")
        for label, paths in changes:
            for path in paths:
                output.hint(f"{label}: {path}")
        output.hint("review them (git diff) before running tests, make or editor tasks on the host")


def announce_includes(includes: list[Include]) -> None:
    for inc in includes:
        output.info(f"read-only: {inc.source} -> {inc.target}")


def find_running(runner: Runner, repo: Path) -> list[str]:
    result = runner.run(["pod", "ps", "--filter", f"label={LABEL_REPO}={repo}", "--format", "{{.Name}}"])
    return [line for line in (result.stdout or "").splitlines() if line.strip()]


def find_llm_containers(runner: Runner, repo: Path | None = None) -> list[str]:
    """Names of running llama-server containers, optionally for one repository."""
    args = ["ps", "--filter", f"label={LABEL_ROLE}=llm"]
    if repo is not None:
        args += ["--filter", f"label={LABEL_REPO}={repo}"]
    result = runner.run(args + ["--format", "{{.Names}}"])
    return sorted(line.strip() for line in (result.stdout or "").splitlines() if line.strip())


@dataclass
class AgentSession:
    cfg: Config
    repo: RepoInfo
    agent: Agent
    settings: AgentSettings
    model: ModelProfile
    backend: str
    mode: str
    runner: Runner
    relabel: bool
    extra_args: list[str] = field(default_factory=list)
    includes: list[Include] = field(default_factory=list)
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    root: Path = field(default_factory=runtime_root)

    def __post_init__(self) -> None:
        self.session_id = secrets.token_hex(3)
        self.pod = f"{NAME_PREFIX}-{slug(self.repo.name)}-{self.session_id}"
        self.llm_name = f"{self.pod}-llm"
        self.agent_name = f"{self.pod}-agent"
        self.config_dir: Path | None = None
        self.pod_created = False
        self.meta = {
            LABEL_AGENT: self.agent.name,
            LABEL_MODEL: self.model.name,
            LABEL_BACKEND: self.backend,
            LABEL_MODE: self.mode,
        }

    def _check(self, args: list[str], what: str) -> None:
        result = self.runner.run(args)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip().splitlines()
            raise SessionError(f"{what} failed", detail[-5:])

    def _write_config(self, files: dict[str, str]) -> Path:
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = Path(tempfile.mkdtemp(prefix=f"{self.session_id}-", dir=self.root))
        for name, content in files.items():
            (path / name).write_text(content, encoding="utf-8")
        return path

    def _llm_logs(self, tail: int | None = None) -> str:
        args = ["logs"] + (["--tail", str(tail)] if tail else []) + [self.llm_name]
        result = self.runner.run(args)
        return (result.stdout or "") + (result.stderr or "")

    def wait_ready(self) -> None:
        timeout = self.cfg.llm.startup_timeout
        deadline = self.clock() + timeout
        output.info(f"loading model {self.model.alias} (backend {self.backend}, context {self.model.ctx})")
        while True:
            state = self.runner.run(["container", "inspect", "--format", "{{.State.Status}}", self.llm_name])
            status = (state.stdout or "").strip()
            if state.returncode != 0 or status not in ("running", "created", "initialized"):
                lines = self._llm_logs(tail=20).strip().splitlines()
                raise SessionError(f"llama-server stopped (status: {status or 'unknown'})", lines[-20:])
            health = self.runner.run(["exec", self.llm_name, "curl", "-sf", f"{LLM_URL}/health"])
            if health.returncode == 0:
                output.ok("llama-server ready")
                return
            if self.clock() >= deadline:
                raise SessionError(f"llama-server not ready after {timeout} s",
                                   [f"podman logs {self.llm_name}", "raise llm.startup_timeout for large models"])
            self.sleep(2)

    def start(self) -> None:
        self._check(pod_create_cmd(self.pod, self.repo.path, self.session_id, self.meta), "creating the pod")
        self.pod_created = True
        self._check(llm_run_cmd(
            pod=self.pod, name=self.llm_name, image=self.cfg.llm.image_for(self.backend),
            model=self.model, llm=self.cfg.llm, backend=self.backend,
            repo=self.repo.path, session=self.session_id, relabel=self.relabel, meta=self.meta,
        ), "starting llama-server")
        self.wait_ready()

    def cleanup(self) -> None:
        if self.pod_created:
            stats = cache_stats(self._llm_logs())
            output.info(f"slot selection: LCP={stats.lcp} LRU={stats.lru}, full prompt reprocessing: {stats.full}")
            result = self.runner.run(["pod", "rm", "-f", "-t", "5", self.pod])
            if result.returncode != 0:
                output.warn(f"pod {self.pod} could not be removed: podman pod rm -f {self.pod}")
            self.pod_created = False
        if self.config_dir is not None:
            shutil.rmtree(self.config_dir, ignore_errors=True)
            self.config_dir = None

    def run(self) -> int:
        running = find_running(self.runner, self.repo.path)
        if running:
            raise SessionError(f"an agent is already running for {self.repo.path}",
                               [f"stale pod: podman pod rm -f {running[0]}"])
        before = postcheck.snapshot(self.repo.path)
        protect_nested_git(self.repo, before)
        launch = self.agent.launch(self.model, self.settings, self.mode, self.extra_args)
        env = {**terminal_env(), **launch.env}
        rc = 1
        try:
            self.config_dir = self._write_config(launch.files)
            self.start()
            announce_includes(self.includes)
            output.info(f"starting {self.agent.name} in {self.repo.path} (mode {self.mode})")
            rc = self.runner.interactive(agent_run_cmd(
                pod=self.pod, name=self.agent_name, image=self.settings.image, repo=self.repo,
                config_dir=self.config_dir, volume=self.agent.volume_name(), env=env,
                command=launch.command, container=self.cfg.container,
                session=self.session_id, relabel=self.relabel, includes=self.includes, meta=self.meta,
            ))
        finally:
            self.cleanup()
            print_report(postcheck.compare(before, postcheck.snapshot(self.repo.path)))
        return rc


def run_shell(cfg: Config, repo: RepoInfo, runner: Runner, relabel: bool,
              includes: list[Include] | None = None) -> int:
    includes = includes or []
    before = postcheck.snapshot(repo.path)
    protect_nested_git(repo, before)
    name = f"{NAME_PREFIX}-{slug(repo.name)}-{secrets.token_hex(3)}-shell"
    announce_includes(includes)
    try:
        return runner.interactive(shell_run_cmd(
            name=name, image=cfg.container.base_image, repo=repo,
            container=cfg.container, env=terminal_env(), relabel=relabel, includes=includes,
        ))
    finally:
        print_report(postcheck.compare(before, postcheck.snapshot(repo.path)))


def build_images(cfg: Config, runner: Runner, project_root: Path, agents: list[tuple[Agent, AgentSettings]],
                 backends: list[str], pull: bool = True) -> None:
    containers = project_root / "containers"
    steps: list[tuple[str, list[str]]] = [(
        f"base image {cfg.container.base_image}",
        build_cmd(cfg.container.base_image, containers / "base", {
            "PYTHON_VERSION": cfg.container.python_version,
            "NODE_IMAGE": cfg.container.node_image,
        }),
    )]
    for agent, settings in agents:
        steps.append((f"agent image {settings.image}", build_cmd(
            settings.image, containers / agent.context_dir,
            {"BASE_IMAGE": cfg.container.base_image, **agent.build_args(settings)},
        )))
    if pull:
        for backend in backends:
            image = cfg.llm.image_for(backend)
            steps.append((f"llama.cpp image {image}", pull_cmd(image)))
    for label, args in steps:
        output.info(f"building {label}" if args[0] == "build" else f"pulling {label}")
        if runner.run(args, capture=False).returncode != 0:
            raise SessionError(f"{label} failed")
        output.ok(label)
