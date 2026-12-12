import json

import pytest

from offline_agent_pod.agents import AGENTS, LittleCoder, get_agent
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
    assert set(AGENTS) == {"little-coder"}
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
