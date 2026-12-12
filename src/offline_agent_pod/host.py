"""Read-only probes of the host system. Paths are parameters for testing."""

from __future__ import annotations

import os
import re
from pathlib import Path


def selinux_enabled(root: Path = Path("/sys/fs/selinux")) -> bool:
    return (root / "enforce").exists()


def relabel_mounts(mode: str, root: Path = Path("/sys/fs/selinux")) -> bool:
    if mode == "always":
        return True
    if mode == "never":
        return False
    return selinux_enabled(root)


def mem_total_gib(meminfo: Path = Path("/proc/meminfo")) -> float:
    try:
        text = meminfo.read_text(encoding="ascii")
    except OSError:
        return 0.0
    match = re.search(r"^MemTotal:\s+(\d+)\s+kB", text, re.MULTILINE)
    return int(match.group(1)) / 1024 / 1024 if match else 0.0


def has_subid(user: str, uid: int, path: Path) -> bool:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return False
    return any(line.split(":", 1)[0] in (user, str(uid)) for line in lines if ":" in line)


def render_devices(dri: Path = Path("/dev/dri")) -> list[Path]:
    if not dri.is_dir():
        return []
    return sorted(p for p in dri.iterdir() if p.name.startswith("renderD"))


def device_accessible(path: Path) -> bool:
    return os.access(path, os.R_OK | os.W_OK)


def delegated_controllers(uid: int, root: Path = Path("/sys/fs/cgroup")) -> set[str]:
    path = root / "user.slice" / f"user-{uid}.slice" / f"user@{uid}.service" / "cgroup.controllers"
    try:
        return set(path.read_text(encoding="ascii").split())
    except OSError:
        return set()


def parse_version(text: str) -> tuple[int, int]:
    match = re.search(r"(\d+)\.(\d+)", text)
    return (int(match.group(1)), int(match.group(2))) if match else (0, 0)
