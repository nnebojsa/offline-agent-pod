"""Configuration: built-in defaults, user TOML file, validation.

All keys are documented in config.example.toml. Unknown keys are rejected so
that typos do not silently fall back to defaults.
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .constants import CONFIG_DIR_NAME, CONFIG_FILE_NAME

BACKENDS = ("cpu", "vulkan")
SELINUX_MODES = ("auto", "always", "never")
FLASH_ATTN = ("on", "off", "auto")

# Agents known to the tool; their Containerfiles live in containers/<name>.
BUILTIN_AGENTS: dict[str, dict[str, Any]] = {
    "little-coder": {
        "modes": ("auto", "manual", "accept-all"),
        "default_mode": "auto",
    },
    "opencode": {
        "modes": ("auto", "manual"),
        "default_mode": "auto",
    },
    "aider": {
        "modes": ("auto", "manual"),
        "default_mode": "auto",
    },
    "cline": {
        "modes": ("auto", "manual"),
        "default_mode": "auto",
    },
}

_ALIAS_RE = re.compile(r"^[A-Za-z0-9._:-]+$")
_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MEMORY_RE = re.compile(r"^[0-9]+[bkmgBKMG]?$")
_CPUS_RE = re.compile(r"^[0-9]+(\.[0-9]+)?$")


class ConfigError(Exception):
    """Raised with one or more validation messages."""

    def __init__(self, messages: list[str]):
        super().__init__("\n".join(messages))
        self.messages = messages


@dataclass
class LlmSettings:
    image_cpu: str = "ghcr.io/ggml-org/llama.cpp:server"
    image_vulkan: str = "ghcr.io/ggml-org/llama.cpp:server-vulkan"
    threads: str | int = "auto"
    threads_batch: str | int = "auto"
    parallel: int = 2
    kv_unified: bool = True
    flash_attn: str = "on"
    request_timeout: int = 7200
    gpu_layers: int = 0
    startup_timeout: int = 300
    extra_args: list[str] = field(default_factory=list)

    def image_for(self, backend: str) -> str:
        return self.image_vulkan if backend == "vulkan" else self.image_cpu


@dataclass
class ContainerSettings:
    base_image: str = "localhost/offline-agent-pod/base:latest"
    python_version: str = "3.12"
    node_image: str = "docker.io/library/node:22-bookworm-slim"
    pids_limit: int = 1024
    memory: str = ""
    cpus: str = ""


@dataclass
class ModelProfile:
    name: str
    file: Path
    alias: str
    ctx: int = 16384
    min_ram_gib: int = 0
    reasoning: bool = False
    max_tokens: int = 8192
    chat_template: Path | None = None
    args: list[str] = field(default_factory=list)


@dataclass
class AgentSettings:
    name: str
    image: str
    version: str = "latest"
    permission_mode: str = "auto"
    bash_allow: str = ""
    extra_args: list[str] = field(default_factory=list)


@dataclass
class Config:
    repo_base: Path | None = None
    agent: str = "little-coder"
    model: str = ""
    backend: str = "cpu"
    selinux_relabel: str = "auto"
    llm: LlmSettings = field(default_factory=LlmSettings)
    container: ContainerSettings = field(default_factory=ContainerSettings)
    models: dict[str, ModelProfile] = field(default_factory=dict)
    agents: dict[str, AgentSettings] = field(default_factory=dict)
    source: Path | None = None


def default_config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / CONFIG_DIR_NAME / CONFIG_FILE_NAME


def default_agent_image(name: str) -> str:
    return f"localhost/offline-agent-pod/{name}:latest"


def _expand(value: str, base_dir: Path | None) -> Path:
    path = Path(os.path.expanduser(value))
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path


class _Reader:
    """Typed access to one TOML table with collected error messages."""

    def __init__(self, table: dict[str, Any], where: str, errors: list[str]):
        self.table = table
        self.where = where
        self.errors = errors
        self.used: set[str] = set()

    def get(self, key: str, kind: type | tuple[type, ...], default: Any) -> Any:
        self.used.add(key)
        if key not in self.table:
            return default
        value = self.table[key]
        # bool is a subclass of int; reject it where a number is expected
        if isinstance(value, bool) and bool not in _as_tuple(kind):
            self._bad(key, kind, value)
            return default
        if not isinstance(value, kind):
            self._bad(key, kind, value)
            return default
        return value

    def str_list(self, key: str) -> list[str]:
        value = self.get(key, list, [])
        if not all(isinstance(v, str) for v in value):
            self.errors.append(f"{self.where}.{key}: all entries must be strings")
            return []
        return list(value)

    def finish(self) -> None:
        for key in sorted(set(self.table) - self.used):
            self.errors.append(f"{self.where}: unknown key '{key}'")

    def _bad(self, key: str, kind: Any, value: Any) -> None:
        names = "/".join(t.__name__ for t in _as_tuple(kind))
        self.errors.append(f"{self.where}.{key}: expected {names}, got {value!r}")


def _as_tuple(kind: type | tuple[type, ...]) -> tuple[type, ...]:
    return kind if isinstance(kind, tuple) else (kind,)


def _threads(r: _Reader, key: str, default: str | int) -> str | int:
    value = r.get(key, (str, int), default)
    if value == "auto":
        return value
    if isinstance(value, int) and value >= 1:
        return value
    r.errors.append(f"{r.where}.{key}: must be 'auto' or an integer >= 1")
    return default


def _min_int(r: _Reader, key: str, default: int, minimum: int) -> int:
    value = r.get(key, int, default)
    if value < minimum:
        r.errors.append(f"{r.where}.{key}: must be >= {minimum}")
        return default
    return value


def _choice(r: _Reader, key: str, default: str, choices: tuple[str, ...]) -> str:
    value = r.get(key, str, default)
    if value not in choices:
        r.errors.append(f"{r.where}.{key}: must be one of {', '.join(choices)}")
        return default
    return value


def _load_llm(table: dict[str, Any], errors: list[str]) -> LlmSettings:
    d = LlmSettings()
    r = _Reader(table, "llm", errors)
    s = LlmSettings(
        image_cpu=r.get("image_cpu", str, d.image_cpu),
        image_vulkan=r.get("image_vulkan", str, d.image_vulkan),
        threads=_threads(r, "threads", d.threads),
        threads_batch=_threads(r, "threads_batch", d.threads_batch),
        parallel=_min_int(r, "parallel", d.parallel, 1),
        kv_unified=r.get("kv_unified", bool, d.kv_unified),
        flash_attn=_choice(r, "flash_attn", d.flash_attn, FLASH_ATTN),
        request_timeout=_min_int(r, "request_timeout", d.request_timeout, 1),
        gpu_layers=_min_int(r, "gpu_layers", d.gpu_layers, 0),
        startup_timeout=_min_int(r, "startup_timeout", d.startup_timeout, 10),
        extra_args=r.str_list("extra_args"),
    )
    r.finish()
    return s


def _load_container(table: dict[str, Any], errors: list[str]) -> ContainerSettings:
    d = ContainerSettings()
    r = _Reader(table, "container", errors)
    s = ContainerSettings(
        base_image=r.get("base_image", str, d.base_image),
        python_version=r.get("python_version", str, d.python_version),
        node_image=r.get("node_image", str, d.node_image),
        pids_limit=_min_int(r, "pids_limit", d.pids_limit, 0),
        memory=r.get("memory", str, d.memory),
        cpus=r.get("cpus", str, d.cpus),
    )
    r.finish()
    if not re.fullmatch(r"3\.[0-9]+", s.python_version):
        errors.append("container.python_version: expected a version like '3.12'")
    if s.memory and not _MEMORY_RE.match(s.memory):
        errors.append("container.memory: expected a size like '8g' or ''")
    if s.cpus and not _CPUS_RE.match(s.cpus):
        errors.append("container.cpus: expected a number like '3' or '2.5' or ''")
    return s


def _load_model(name: str, table: Any, base_dir: Path | None, errors: list[str]) -> ModelProfile | None:
    where = f"models.{name}"
    if not isinstance(table, dict):
        errors.append(f"{where}: must be a table")
        return None
    if not _NAME_RE.match(name):
        errors.append(f"{where}: profile name may only contain letters, digits, '.', '_' and '-'")
    r = _Reader(table, where, errors)
    file_value = r.get("file", str, "")
    alias = r.get("alias", str, name)
    template = r.get("chat_template", str, "")
    profile = ModelProfile(
        name=name,
        file=_expand(file_value, base_dir) if file_value else Path(""),
        alias=alias,
        ctx=_min_int(r, "ctx", 16384, 512),
        min_ram_gib=_min_int(r, "min_ram_gib", 0, 0),
        reasoning=r.get("reasoning", bool, False),
        max_tokens=_min_int(r, "max_tokens", 8192, 1),
        chat_template=_expand(template, base_dir) if template else None,
        args=r.str_list("args"),
    )
    r.finish()
    if not file_value:
        errors.append(f"{where}.file: path to the model file is required")
    if not _ALIAS_RE.match(alias):
        errors.append(f"{where}.alias: only letters, digits and . _ : - are allowed")
    return profile


def _load_agent(name: str, table: Any, errors: list[str]) -> AgentSettings | None:
    where = f"agents.{name}"
    if name not in BUILTIN_AGENTS:
        errors.append(f"{where}: unknown agent, supported: {', '.join(sorted(BUILTIN_AGENTS))}")
        return None
    if not isinstance(table, dict):
        errors.append(f"{where}: must be a table")
        return None
    spec = BUILTIN_AGENTS[name]
    r = _Reader(table, where, errors)
    settings = AgentSettings(
        name=name,
        image=r.get("image", str, default_agent_image(name)),
        version=r.get("version", str, "latest"),
        permission_mode=_choice(r, "permission_mode", spec["default_mode"], spec["modes"]),
        bash_allow=r.get("bash_allow", str, ""),
        extra_args=r.str_list("extra_args"),
    )
    r.finish()
    return settings


def parse_config(data: dict[str, Any], source: Path | None = None) -> Config:
    """Build a Config from parsed TOML; raises ConfigError on any problem."""
    errors: list[str] = []
    base_dir = source.parent if source else None
    top = _Reader(data, "config", errors)
    general = top.get("general", dict, {})
    llm_table = top.get("llm", dict, {})
    container_table = top.get("container", dict, {})
    models_table = top.get("models", dict, {})
    agents_table = top.get("agents", dict, {})
    top.finish()

    g = _Reader(general, "general", errors)
    repo_base = g.get("repo_base", str, "")
    cfg = Config(
        repo_base=_expand(repo_base, base_dir) if repo_base else None,
        agent=g.get("agent", str, "little-coder"),
        model=g.get("model", str, ""),
        backend=_choice(g, "backend", "cpu", BACKENDS),
        selinux_relabel=_choice(g, "selinux_relabel", "auto", SELINUX_MODES),
        source=source,
    )
    g.finish()

    cfg.llm = _load_llm(llm_table, errors)
    cfg.container = _load_container(container_table, errors)

    for name, table in models_table.items():
        profile = _load_model(name, table, base_dir, errors)
        if profile is not None:
            cfg.models[name] = profile

    for name in BUILTIN_AGENTS:
        cfg.agents[name] = AgentSettings(
            name=name,
            image=default_agent_image(name),
            permission_mode=BUILTIN_AGENTS[name]["default_mode"],
        )
    for name, table in agents_table.items():
        settings = _load_agent(name, table, errors)
        if settings is not None:
            cfg.agents[name] = settings

    if cfg.agent not in cfg.agents:
        errors.append(f"general.agent: unknown agent '{cfg.agent}'")
    if cfg.model and cfg.model not in cfg.models:
        errors.append(f"general.model: no profile [models.{cfg.model}]")

    if errors:
        raise ConfigError(errors)
    return cfg


def load_config(path: Path | None = None) -> Config:
    """Load the user configuration; a missing default file yields built-in defaults."""
    explicit = path is not None
    path = path or default_config_path()
    if not path.exists():
        if explicit:
            raise ConfigError([f"configuration file not found: {path}"])
        return parse_config({})
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError([f"{path}: {exc}"]) from exc
    return parse_config(data, source=path)


def select_model(cfg: Config, name: str | None) -> ModelProfile:
    name = name or cfg.model
    if not name:
        if len(cfg.models) == 1:
            return next(iter(cfg.models.values()))
        raise ConfigError(["no model selected: set general.model or use --model"])
    if name not in cfg.models:
        known = ", ".join(sorted(cfg.models)) or "none"
        raise ConfigError([f"unknown model profile '{name}' (configured: {known})"])
    return cfg.models[name]


def select_agent(cfg: Config, name: str | None) -> AgentSettings:
    name = name or cfg.agent
    if name not in cfg.agents:
        raise ConfigError([f"unknown agent '{name}' (supported: {', '.join(sorted(cfg.agents))})"])
    return cfg.agents[name]
