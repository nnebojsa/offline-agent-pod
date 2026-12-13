"""State of running sessions: served model, model file on the host, resource usage.

Everything is read from podman; sessions started by older versions without
the metadata labels are shown with "-" for the missing fields.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .constants import (
    LABEL_AGENT, LABEL_BACKEND, LABEL_MODE, LABEL_MODEL, LABEL_REPO, LABEL_ROLE, LABEL_SESSION,
    LLM_URL, MODEL_PATH, TEMPLATE_PATH,
)
from .podman import Runner


@dataclass
class Usage:
    cpu: str
    memory: str


@dataclass
class SessionStatus:
    session: str
    llm: str
    agent: str | None
    labels: dict[str, str]
    served_model: str | None = None
    model_file: str | None = None
    template: str | None = None
    usage: dict[str, Usage] = field(default_factory=dict)

    def label(self, key: str) -> str:
        return self.labels.get(key) or "-"


def _json(text: str) -> object:
    try:
        return json.loads(text or "null")
    except json.JSONDecodeError:
        return None


def _containers(runner: Runner, filters: list[str]) -> list[dict]:
    args = ["ps"]
    for flt in filters:
        args += ["--filter", flt]
    data = _json(runner.run(args + ["--format", "json"]).stdout)
    return data if isinstance(data, list) else []


def _name(entry: dict) -> str:
    names = entry.get("Names") or []
    return names[0] if isinstance(names, list) and names else str(names)


def served_model(runner: Runner, llm: str) -> str | None:
    result = runner.run(["exec", llm, "curl", "-sf", f"{LLM_URL}/v1/models"])
    data = _json(result.stdout) if result.returncode == 0 else None
    if isinstance(data, dict) and data.get("data"):
        return ", ".join(str(m.get("id")) for m in data["data"])
    return None


def mounts(runner: Runner, llm: str) -> dict[str, str]:
    data = _json(runner.run(["container", "inspect", llm]).stdout)
    if not isinstance(data, list) or not data:
        return {}
    return {m.get("Destination"): m.get("Source") for m in data[0].get("Mounts") or []}


def usage(runner: Runner, names: list[str]) -> dict[str, Usage]:
    result = runner.run(["stats", "--no-stream", "--format", "{{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}", *names])
    stats: dict[str, Usage] = {}
    for line in (result.stdout or "").splitlines():
        parts = line.split("\t")
        if len(parts) == 3:
            stats[parts[0]] = Usage(cpu=parts[1].strip(), memory=parts[2].strip())
    return stats


def collect(runner: Runner, repo: Path | None = None) -> list[SessionStatus]:
    filters = [f"label={LABEL_ROLE}=llm"]
    if repo is not None:
        filters.append(f"label={LABEL_REPO}={repo}")
    sessions = []
    for entry in _containers(runner, filters):
        labels = entry.get("Labels") or {}
        session_id = labels.get(LABEL_SESSION, "")
        agents = _containers(runner, [f"label={LABEL_SESSION}={session_id}", f"label={LABEL_ROLE}=agent"])
        status = SessionStatus(session=session_id, llm=_name(entry),
                               agent=_name(agents[0]) if agents else None, labels=labels)
        status.served_model = served_model(runner, status.llm)
        found = mounts(runner, status.llm)
        status.model_file = found.get(MODEL_PATH)
        status.template = found.get(TEMPLATE_PATH)
        status.usage = usage(runner, [n for n in (status.llm, status.agent) if n])
        sessions.append(status)
    return sorted(sessions, key=lambda s: s.label(LABEL_REPO))


def render(status: SessionStatus) -> list[str]:
    def use(name: str | None) -> str:
        u = status.usage.get(name or "")
        return f"CPU {u.cpu}, memory {u.memory}" if u else "-"

    pod = status.llm.removesuffix("-llm")
    lines = [
        f"{pod}",
        f"  repository   {status.label(LABEL_REPO)}",
        f"  agent        {status.label(LABEL_AGENT)} (mode {status.label(LABEL_MODE)})"
        + ("" if status.agent else "  [not running]"),
        f"  model        profile {status.label(LABEL_MODEL)}, served as {status.served_model or '- (loading or stopped)'}",
        f"  model file   {status.model_file or '-'}",
    ]
    if status.template:
        lines.append(f"  template     {status.template}")
    lines += [
        f"  backend      {status.label(LABEL_BACKEND)}",
        f"  usage llm    {use(status.llm)}",
        f"  usage agent  {use(status.agent)}",
    ]
    return lines
