import json
from pathlib import Path

import pytest

from offline_agent_pod.agents import AGENTS, LittleCoder, OpenCode, get_agent
from offline_agent_pod.config import AgentSettings, ModelProfile
from offline_agent_pod.constants import AGENT_CONFIG_DIR, LLM_URL


@pytest.fixture
def model(tmp_path):
    return ModelProfile(name="q", file=tmp_path / "m", alias="qwen-x", ctx=32768,
                        reasoning=True, max_tokens=4096)


@pytest.fixture
def settings():
    return AgentSettings(name="little-coder", image="img", version="1.0.0")


def test_registry():
    assert set(AGENTS) == {"little-coder", "opencode"}
    assert isinstance(get_agent("opencode"), OpenCode)
    assert isinstance(get_agent("little-coder"), LittleCoder)
    with pytest.raises(KeyError, match="no agent profile"):
        get_agent("other")


def test_models_json_matches_model_profile(model):
    data = json.loads(LittleCoder().models_json(model))
    assert data["default"] == "llamacpp/qwen-x"
    provider = data["providers"]["llamacpp"]
    assert provider["baseUrl"] == f"{LLM_URL}/v1"
    assert provider["api"] == "openai-completions"
    entry = provider["models"][0]
    assert (entry["id"], entry["contextWindow"], entry["maxTokens"], entry["reasoning"]) == (
        "qwen-x", 32768, 4096, True)


def test_launch_environment_and_command(model, settings):
    launch = LittleCoder().launch(model, settings, "manual", ["--print", "hi"])
    assert set(launch.files) == {"models.json"}
    assert launch.env["LITTLE_CODER_MODELS_FILE"] == f"{AGENT_CONFIG_DIR}/models.json"
    assert launch.env["LITTLE_CODER_PERMISSION_MODE"] == "manual"
    assert launch.env["LLAMACPP_BASE_URL"] == f"{LLM_URL}/v1"
    assert "LITTLE_CODER_BASH_ALLOW" not in launch.env
    assert launch.command == ["little-coder", "--model", "llamacpp/qwen-x", "--print", "hi"]


def test_launch_bash_allow_and_profile_args(model, settings):
    settings.bash_allow = "pytest ,python -m pytest "
    settings.extra_args = ["--verbose"]
    launch = LittleCoder().launch(model, settings, "auto", ["x"])
    assert launch.env["LITTLE_CODER_BASH_ALLOW"] == "pytest ,python -m pytest "
    assert launch.command[-2:] == ["--verbose", "x"]


def test_build_args_and_volume(settings):
    agent = LittleCoder()
    assert agent.build_args(settings) == {"LITTLE_CODER_VERSION": "1.0.0"}
    assert agent.volume_name() == "oap-little-coder-home"


# OpenCode


def test_opencode_config_matches_model(model):
    data = json.loads(OpenCode().config_json(model, "auto"))
    assert data["model"] == "llamacpp/qwen-x"
    assert data["update"] == "disable"
    provider = data["providers"]["llamacpp"]
    assert provider["package"] == "@opencode/ai/providers/openai-compatible"
    assert provider["settings"] == {"baseURL": f"{LLM_URL}/v1", "apiKey": "noop"}
    assert provider["models"]["qwen-x"]["limit"] == {"context": 32768, "output": 4096}


@pytest.mark.parametrize("mode, effects", [
    ("auto", [("*", "allow")]),
    ("manual", [("edit", "ask"), ("shell", "ask")]),
])
def test_opencode_permissions(model, mode, effects):
    rules = json.loads(OpenCode().config_json(model, mode))["permissions"]
    assert [(r["action"], r["effect"]) for r in rules] == effects


def test_opencode_launch(model):
    settings = AgentSettings(name="opencode", image="img", version="2.0.0", extra_args=["--x"])
    launch = OpenCode().launch(model, settings, "manual", ["--y"])
    assert set(launch.files) == {"opencode.json"}
    assert launch.command == ["oap-opencode", "--standalone", "--x", "--y"]
    for key in ("OPENCODE_DISABLE_MODELS_FETCH", "OPENCODE_DISABLE_AUTOUPDATE",
                "OPENCODE_DISABLE_LSP_DOWNLOAD", "OPENCODE_DISABLE_DEFAULT_PLUGINS"):
        assert launch.env[key] == "1"
    assert launch.env["OPENCODE_MODELS_PATH"] == "/home/agent/.cache/opencode/models.json"
    assert OpenCode().build_args(settings) == {"OPENCODE_VERSION": "2.0.0"}
    assert OpenCode().volume_name() == "oap-opencode-home"


def test_every_agent_has_a_containerfile():
    root = Path(__file__).resolve().parents[1] / "containers"
    for agent in AGENTS.values():
        assert (root / agent.context_dir / "Containerfile").is_file(), agent.name
