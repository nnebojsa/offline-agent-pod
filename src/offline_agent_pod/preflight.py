"""Checks before anything is started. Errors abort, warnings are shown."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import host
from .config import AgentSettings, Config, ModelProfile
from .constants import MIN_PODMAN_VERSION
from .podman import Runner


@dataclass
class Check:
    level: str  # "ok", "info", "warn" or "error"
    message: str
    hints: list[str] = field(default_factory=list)


@dataclass
class HostPaths:
    meminfo: Path = Path("/proc/meminfo")
    selinux: Path = Path("/sys/fs/selinux")
    dri: Path = Path("/dev/dri")
    cgroup: Path = Path("/sys/fs/cgroup")
    subuid: Path = Path("/etc/subuid")
    subgid: Path = Path("/etc/subgid")


@dataclass
class Identity:
    user: str
    uid: int
    euid: int


def has_errors(checks: list[Check]) -> bool:
    return any(c.level == "error" for c in checks)


def _image_exists(runner: Runner, image: str) -> bool:
    return runner.run(["image", "exists", image]).returncode == 0


def check_podman(runner: Runner, ident: Identity, paths: HostPaths,
                 which: Callable[[str], str | None] | None = None) -> list[Check]:
    which = which or shutil.which
    checks: list[Check] = []
    if ident.euid == 0:
        checks.append(Check("error", "running as root is not supported",
                            ["run as a normal user with rootless Podman"]))
    if which(runner.binary) is None:
        checks.append(Check("error", "podman not found",
                            ["Debian/Ubuntu/Mint: sudo apt install podman", "Fedora: sudo dnf install podman"]))
        return checks
    result = runner.run(["version", "--format", "{{.Client.Version}}"])
    version = host.parse_version(result.stdout or "")
    wanted = ".".join(map(str, MIN_PODMAN_VERSION))
    if result.returncode != 0 or version < MIN_PODMAN_VERSION:
        checks.append(Check("error", f"podman {result.stdout.strip() or 'unknown'} found, {wanted} or newer required"))
    else:
        checks.append(Check("ok", f"podman {version[0]}.{version[1]}"))
    if host.has_subid(ident.user, ident.uid, paths.subuid) and host.has_subid(ident.user, ident.uid, paths.subgid):
        checks.append(Check("ok", f"subuid/subgid entries for {ident.user}"))
    else:
        checks.append(Check("error", f"no entry for {ident.user} in {paths.subuid} or {paths.subgid}", [
            f"sudo usermod --add-subuids 100000-165535 --add-subgids 100000-165535 {ident.user}",
            "then: podman system migrate",
        ]))
    return checks


def check_images(runner: Runner, images: list[str]) -> list[Check]:
    checks: list[Check] = []
    for image in images:
        if _image_exists(runner, image):
            checks.append(Check("ok", f"image {image}"))
        else:
            checks.append(Check("error", f"image {image} not found", ["oap build"]))
    return checks


def check_model(model: ModelProfile, paths: HostPaths) -> list[Check]:
    checks: list[Check] = []
    for label, path in (("model file", model.file), ("chat template", model.chat_template)):
        if path is None:
            continue
        if ":" in str(path):
            checks.append(Check("error", f"{label} path contains ':' and cannot be mounted: {path}"))
        elif path.is_file():
            checks.append(Check("ok", f"{label} {path}"))
        else:
            checks.append(Check("error", f"{label} not found: {path}", [f"set models.{model.name} in the configuration"]))
    total = host.mem_total_gib(paths.meminfo)
    if model.min_ram_gib and total and total < model.min_ram_gib * 0.95:
        checks.append(Check("warn", f"{total:.1f} GiB RAM, profile {model.name} needs about {model.min_ram_gib} GiB",
                            ["the model will be paged from disk and answers get slow"]))
    return checks


def check_backend(backend: str, paths: HostPaths) -> list[Check]:
    if backend != "vulkan":
        return [Check("ok", "backend cpu")]
    devices = host.render_devices(paths.dri)
    if not devices:
        return [Check("error", f"backend vulkan: no render device in {paths.dri}",
                      ["use backend = \"cpu\" or install the GPU driver"])]
    if not any(host.device_accessible(d) for d in devices):
        return [Check("error", f"backend vulkan: no access to {', '.join(map(str, devices))}", [
            "add the user to the group of the device (usually 'render'):",
            "sudo usermod -aG render $USER, then log out and in again",
        ])]
    return [Check("ok", f"backend vulkan ({devices[0]})")]


def check_limits(cfg: Config, ident: Identity, paths: HostPaths) -> list[Check]:
    needed = set()
    if cfg.container.memory:
        needed.add("memory")
    if cfg.container.cpus:
        needed.add("cpu")
    if not needed:
        return []
    missing = needed - host.delegated_controllers(ident.uid, paths.cgroup)
    if missing:
        return [Check("warn", f"cgroup controllers not delegated to the user: {', '.join(sorted(missing))}",
                      ["the limits container.memory / container.cpus will fail;",
                       "see 'systemd cgroup delegation' for the distribution or remove the limits"])]
    return [Check("ok", "cgroup limits available")]


def check_selinux(cfg: Config, paths: HostPaths) -> list[Check]:
    enabled = host.selinux_enabled(paths.selinux)
    relabel = host.relabel_mounts(cfg.selinux_relabel, paths.selinux)
    if enabled and not relabel:
        return [Check("warn", "SELinux is enabled but selinux_relabel = \"never\"",
                      ["the containers will probably be denied access to the mounts"])]
    if enabled:
        return [Check("info", "SELinux enabled, mounts are relabeled (:z)")]
    return []


def checks_for_run(cfg: Config, runner: Runner, ident: Identity, agent: AgentSettings,
                   model: ModelProfile, backend: str, paths: HostPaths | None = None,
                   which: Callable[[str], str | None] | None = None) -> list[Check]:
    paths = paths or HostPaths()
    checks = check_podman(runner, ident, paths, which)
    if has_errors(checks):
        return checks
    checks += check_images(runner, [agent.image, cfg.llm.image_for(backend)])
    checks += check_model(model, paths)
    checks += check_backend(backend, paths)
    checks += check_limits(cfg, ident, paths)
    checks += check_selinux(cfg, paths)
    return checks


def checks_for_shell(cfg: Config, runner: Runner, ident: Identity, paths: HostPaths | None = None,
                     which: Callable[[str], str | None] | None = None) -> list[Check]:
    paths = paths or HostPaths()
    checks = check_podman(runner, ident, paths, which)
    if has_errors(checks):
        return checks
    checks += check_images(runner, [cfg.container.base_image])
    checks += check_limits(cfg, ident, paths)
    checks += check_selinux(cfg, paths)
    return checks
