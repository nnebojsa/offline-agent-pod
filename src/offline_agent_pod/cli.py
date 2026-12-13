"""Command line interface: oap init | build | run | shell | check | logs | status | list | version."""

from __future__ import annotations

import argparse
import getpass
import os
import shutil
import signal
import sys
from pathlib import Path
from typing import Callable

from . import __version__, host, output, status
from .agents import get_agent
from .config import BACKENDS, BUILTIN_AGENTS, Config, ConfigError, default_config_path, load_config, select_agent, select_model
from .podman import Runner
from .preflight import Check, HostPaths, Identity, checks_for_run, checks_for_shell, has_errors
from .repo import Include, RepoError, RepoInfo, inspect_repo, is_sensitive, resolve_includes, resolve_repo_path
from .session import AgentSession, SessionError, build_images, find_llm_containers, run_shell

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INCLUDE_HELP = "host file or directory to mount read-only at /mnt/include/NAME (repeatable)"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oap",
        description="Run coding agents with a local LLM in a Podman pod without network access.",
        epilog="Arguments after '--' are passed to the agent (oap run REPO -- ARGS).",
    )
    parser.add_argument("--config", type=Path, help="configuration file (default: %(default)s)",
                        default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="create the configuration file from the example")
    p.add_argument("--force", action="store_true", help="overwrite an existing file")

    p = sub.add_parser("build", help="build the agent images and pull the llama.cpp image")
    p.add_argument("--agent", help="agent to build (default: general.agent)")
    p.add_argument("--all", action="store_true", help="build all supported agents")
    p.add_argument("--backend", choices=[*BACKENDS, "all"], help="llama.cpp image to pull (default: general.backend)")
    p.add_argument("--no-pull", action="store_true", help="do not pull the llama.cpp image")

    for name, text in (("run", "start the LLM and an agent for a repository"),
                       ("check", "check the prerequisites without starting anything")):
        p = sub.add_parser(name, help=text)
        p.add_argument("repo", nargs="?", help="repository name below repo_base or a path (default: current directory)")
        p.add_argument("--agent", help="agent profile (default: general.agent)")
        p.add_argument("--model", help="model profile (default: general.model)")
        p.add_argument("--backend", choices=BACKENDS, help="LLM backend (default: general.backend)")
        p.add_argument("--include", action="append", default=[], metavar="PATH", help=INCLUDE_HELP)
        if name == "run":
            p.add_argument("--mode", help="permission mode of the agent (default: from the agent profile)")

    p = sub.add_parser("shell", help="bash in the base image with the repository, no LLM, no network")
    p.add_argument("repo", nargs="?", help="repository name below repo_base or a path (default: current directory)")
    p.add_argument("--include", action="append", default=[], metavar="PATH", help=INCLUDE_HELP)

    p = sub.add_parser("logs", help="follow the llama-server log of a running session")
    p.add_argument("repo", nargs="?", help="repository of the session (default: the only running session)")
    p.add_argument("--no-follow", action="store_true", help="print the log and exit")
    p.add_argument("--tail", type=int, metavar="N", help="show only the last N lines")

    p = sub.add_parser("status", help="show running sessions: model, model file, backend, resource usage")
    p.add_argument("repo", nargs="?", help="only the session of this repository")

    sub.add_parser("list", help="show model and agent profiles")
    sub.add_parser("version", help="show the version")
    return parser


def split_agent_args(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" in argv:
        idx = argv.index("--")
        return argv[:idx], argv[idx + 1:]
    return argv, []


def print_checks(checks: list[Check], verbose: bool) -> None:
    for check in checks:
        if check.level == "ok":
            if verbose:
                output.ok(check.message)
            continue
        {"info": output.info, "warn": output.warn, "error": output.error}[check.level](check.message)
        for hint in check.hints:
            output.hint(hint)


def _identity() -> Identity:
    return Identity(user=getpass.getuser(), uid=os.getuid(), euid=os.geteuid())


def _repo(cfg: Config, arg: str | None, cwd: Path, home: Path) -> RepoInfo:
    return inspect_repo(resolve_repo_path(arg, cfg.repo_base, cwd), home, cfg.repo_base)


def include_checks(includes: list[Include], home: Path) -> list[Check]:
    checks = []
    for inc in includes:
        if is_sensitive(inc.source, home):
            checks.append(Check("warn", f"--include {inc.source} looks like a credential directory",
                                ["the agent can read it; include only what the task needs"]))
        else:
            checks.append(Check("ok", f"include {inc.source} -> {inc.target}"))
    return checks


def _exit_on_signal(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


class App:
    def __init__(self, runner: Runner | None = None, cwd: Path | None = None, home: Path | None = None,
                 identity: Identity | None = None, paths: HostPaths | None = None,
                 isatty: Callable[[], bool] | None = None, project_root: Path = PROJECT_ROOT):
        self.runner = runner or Runner()
        self.cwd = cwd or Path.cwd()
        self.home = home or Path.home()
        self.identity = identity or _identity()
        self.paths = paths or HostPaths()
        self.isatty = isatty or sys.stdin.isatty
        self.project_root = project_root

    def cmd_init(self, args: argparse.Namespace) -> int:
        target = args.config or default_config_path()
        if target.exists() and not args.force:
            output.error(f"{target} already exists (use --force to overwrite)")
            return 1
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.project_root / "config.example.toml", target)
        output.ok(f"created {target}")
        output.hint("adjust repo_base and the [models.*] profiles, then: oap build")
        return 0

    def cmd_build(self, args: argparse.Namespace, cfg: Config) -> int:
        names = sorted(BUILTIN_AGENTS) if args.all else [select_agent(cfg, args.agent).name]
        agents = [(get_agent(n), cfg.agents[n]) for n in names]
        backend = args.backend or cfg.backend
        backends = list(BACKENDS) if backend == "all" else [backend]
        build_images(cfg, self.runner, self.project_root, agents, backends, pull=not args.no_pull)
        return 0

    def _prepare(self, args: argparse.Namespace, cfg: Config):
        settings = select_agent(cfg, args.agent)
        model = select_model(cfg, args.model)
        backend = args.backend or cfg.backend
        repo = _repo(cfg, args.repo, self.cwd, self.home)
        includes = resolve_includes(args.include, self.cwd, self.home, repo)
        checks = checks_for_run(cfg, self.runner, self.identity, settings, model, backend, self.paths)
        checks += include_checks(includes, self.home)
        return settings, model, backend, repo, includes, checks

    def cmd_check(self, args: argparse.Namespace, cfg: Config) -> int:
        settings, model, backend, repo, _includes, checks = self._prepare(args, cfg)
        output.info(f"repository {repo.path}, agent {settings.name}, model {model.name}, backend {backend}")
        print_checks(checks, verbose=True)
        if has_errors(checks):
            return 1
        output.ok("all checks passed")
        return 0

    def cmd_run(self, args: argparse.Namespace, cfg: Config, agent_args: list[str]) -> int:
        settings, model, backend, repo, includes, checks = self._prepare(args, cfg)
        modes = BUILTIN_AGENTS[settings.name]["modes"]
        mode = args.mode or settings.permission_mode
        if mode not in modes:
            output.error(f"mode '{mode}' is not supported by {settings.name} ({', '.join(modes)})")
            return 1
        if not self.isatty():
            output.error("oap run needs an interactive terminal")
            return 1
        print_checks(checks, verbose=False)
        if has_errors(checks):
            return 1
        session = AgentSession(
            cfg=cfg, repo=repo, agent=get_agent(settings.name), settings=settings, model=model,
            backend=backend, mode=mode, runner=self.runner,
            relabel=host.relabel_mounts(cfg.selinux_relabel, self.paths.selinux),
            extra_args=agent_args, includes=includes,
        )
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, _exit_on_signal)
        return session.run()

    def cmd_shell(self, args: argparse.Namespace, cfg: Config) -> int:
        repo = _repo(cfg, args.repo, self.cwd, self.home)
        includes = resolve_includes(args.include, self.cwd, self.home, repo)
        if not self.isatty():
            output.error("oap shell needs an interactive terminal")
            return 1
        checks = checks_for_shell(cfg, self.runner, self.identity, self.paths) + include_checks(includes, self.home)
        print_checks(checks, verbose=False)
        if has_errors(checks):
            return 1
        return run_shell(cfg, repo, self.runner, host.relabel_mounts(cfg.selinux_relabel, self.paths.selinux),
                         includes)

    def cmd_logs(self, args: argparse.Namespace, cfg: Config) -> int:
        repo = resolve_repo_path(args.repo, cfg.repo_base, self.cwd).resolve() if args.repo else None
        names = find_llm_containers(self.runner, repo)
        if not names:
            output.error(f"no running session{f' for {repo}' if repo else ''}")
            return 1
        if len(names) > 1:
            output.error("several sessions are running, name the repository: oap logs REPO")
            for name in names:
                output.hint(name)
            return 1
        cmd = ["logs"] + ([] if args.no_follow else ["-f"])
        if args.tail is not None:
            cmd += ["--tail", str(args.tail)]
        rc = self.runner.interactive(cmd + [names[0]])
        # Ctrl-C ends "podman logs -f" on purpose
        return 0 if rc in (130, -signal.SIGINT) else rc

    def cmd_status(self, args: argparse.Namespace, cfg: Config) -> int:
        repo = resolve_repo_path(args.repo, cfg.repo_base, self.cwd).resolve() if args.repo else None
        sessions = status.collect(self.runner, repo)
        if not sessions:
            output.info(f"no running session{f' for {repo}' if repo else ''}")
            return 0
        for i, session in enumerate(sessions):
            if i:
                print()
            print("\n".join(status.render(session)))
        return 0

    def cmd_list(self, cfg: Config) -> int:
        print(f"configuration: {cfg.source or 'built-in defaults (no file)'}")
        print("models:")
        if not cfg.models:
            print("  (none, add [models.NAME] to the configuration)")
        for name, m in sorted(cfg.models.items()):
            mark = "*" if name == cfg.model else " "
            state = "" if m.file.is_file() else "  [file missing]"
            print(f" {mark}{name:<14} alias={m.alias} ctx={m.ctx} file={m.file}{state}")
        print("agents:")
        for name, a in sorted(cfg.agents.items()):
            mark = "*" if name == cfg.agent else " "
            print(f" {mark}{name:<14} image={a.image} mode={a.permission_mode}")
        print(f"backend: {cfg.backend}")
        return 0

    def main(self, argv: list[str]) -> int:
        main_argv, agent_args = split_agent_args(argv)
        args = build_parser().parse_args(main_argv)
        if agent_args and args.command != "run":
            output.error("arguments after '--' are only accepted by 'oap run'")
            return 2
        try:
            if args.command == "version":
                print(f"offline-agent-pod {__version__}")
                return 0
            if args.command == "init":
                return self.cmd_init(args)
            cfg = load_config(args.config)
            if args.command == "list":
                return self.cmd_list(cfg)
            if args.command == "logs":
                return self.cmd_logs(args, cfg)
            if args.command == "status":
                return self.cmd_status(args, cfg)
            if args.command == "build":
                return self.cmd_build(args, cfg)
            if args.command == "check":
                return self.cmd_check(args, cfg)
            if args.command == "shell":
                return self.cmd_shell(args, cfg)
            return self.cmd_run(args, cfg, agent_args)
        except ConfigError as exc:
            for message in exc.messages:
                output.error(message)
            return 1
        except RepoError as exc:
            output.error(str(exc))
            return 1
        except SessionError as exc:
            output.error(str(exc))
            for line in exc.hints:
                output.hint(line)
            return 1


def main(argv: list[str] | None = None) -> int:
    return App().main(sys.argv[1:] if argv is None else argv)
