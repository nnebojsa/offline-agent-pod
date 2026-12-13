import json

from offline_agent_pod import status
from offline_agent_pod.constants import (
    LABEL_AGENT, LABEL_BACKEND, LABEL_MODE, LABEL_MODEL, LABEL_REPO, LABEL_ROLE, LABEL_SESSION,
    MODEL_PATH, TEMPLATE_PATH,
)

from conftest import completed

LABELS = {LABEL_REPO: "/r/installer", LABEL_SESSION: "abc", LABEL_ROLE: "llm", LABEL_AGENT: "little-coder",
          LABEL_MODEL: "qwen35", LABEL_BACKEND: "vulkan", LABEL_MODE: "auto"}


def fake_podman(llm_labels=LABELS, agent=True, served=True):
    def run(args, **_):
        if args[0] == "ps":
            if f"label={LABEL_ROLE}=agent" in args:
                return completed(out=json.dumps([{"Names": ["oap-installer-abc-agent"]}] if agent else []))
            return completed(out=json.dumps([{"Names": ["oap-installer-abc-llm"], "Labels": llm_labels}]))
        if args[0] == "exec":
            body = {"data": [{"id": "qwen3.5-9b"}]}
            return completed(out=json.dumps(body)) if served else completed(rc=22)
        if args[:2] == ["container", "inspect"]:
            mounts = [{"Source": "/DATA/blob", "Destination": MODEL_PATH},
                      {"Source": "/h/qwen35.jinja", "Destination": TEMPLATE_PATH}]
            return completed(out=json.dumps([{"Mounts": mounts}]))
        if args[0] == "stats":
            return completed(out="oap-installer-abc-llm\t312.5%\t6.1GB / 16.5GB\n"
                                 "oap-installer-abc-agent\t1.2%\t180MB / 16.5GB\n")
        return completed()
    return run


def test_collect_and_render(runner):
    runner.run.side_effect = fake_podman()
    sessions = status.collect(runner)
    assert len(sessions) == 1
    s = sessions[0]
    assert (s.llm, s.agent, s.served_model) == ("oap-installer-abc-llm", "oap-installer-abc-agent", "qwen3.5-9b")
    assert (s.model_file, s.template) == ("/DATA/blob", "/h/qwen35.jinja")
    text = "\n".join(status.render(s))
    for expected in ("oap-installer-abc", "repository   /r/installer", "little-coder (mode auto)",
                     "profile qwen35, served as qwen3.5-9b", "model file   /DATA/blob",
                     "template     /h/qwen35.jinja", "backend      vulkan",
                     "usage llm    CPU 312.5%, memory 6.1GB / 16.5GB", "usage agent  CPU 1.2%"):
        assert expected in text, expected


def test_collect_filters_by_repository(runner, tmp_path):
    runner.run.side_effect = fake_podman()
    status.collect(runner, tmp_path)
    first = runner.run.call_args_list[0].args[0]
    assert f"label={LABEL_REPO}={tmp_path}" in first
    assert first[-2:] == ["--format", "json"]


def test_session_without_agent_and_not_ready(runner):
    runner.run.side_effect = fake_podman(agent=False, served=False)
    s = status.collect(runner)[0]
    text = "\n".join(status.render(s))
    assert "[not running]" in text
    assert "served as - (loading or stopped)" in text
    assert "usage agent  -" in text


def test_old_session_without_metadata_labels(runner):
    runner.run.side_effect = fake_podman(llm_labels={LABEL_REPO: "/r/x", LABEL_SESSION: "s"})
    text = "\n".join(status.render(status.collect(runner)[0]))
    assert "agent        - (mode -)" in text
    assert "backend      -" in text


def test_no_sessions_and_bad_output(runner):
    runner.run.return_value = completed(out="not json")
    assert status.collect(runner) == []
    runner.run.return_value = completed(out="")
    assert status.mounts(runner, "x") == {}
    assert status.usage(runner, ["x"]) == {}
