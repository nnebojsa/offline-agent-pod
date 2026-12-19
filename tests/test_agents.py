import json
from pathlib import Path

import pytest

from offline_agent_pod.agents import AGENTS, Aider, LittleCoder, OpenCode, get_agent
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
    assert set(AGENTS) == {"little-coder", "opencode", "aider"}
    assert isinstance(get_agent("opencode"), OpenCode)
    assert isinstance(get_agent("aider"), Aider)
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


# aider


def test_aider_settings_match_model(model):
    entries = json.loads(Aider().settings_yaml(model))
    assert entries == [{
        "name": "openai/qwen-x",
        "use_repo_map": True,
        "use_temperature": False,
        "extra_params": {"max_tokens": 4096},
        "reasoning_tag": "think",
    }]


def test_aider_settings_without_reasoning(model):
    model.reasoning = False
    assert "reasoning_tag" not in json.loads(Aider().settings_yaml(model))[0]


def test_aider_metadata_matches_model(model):
    data = json.loads(Aider().metadata_json(model))
    entry = data["openai/qwen-x"]
    assert (entry["max_input_tokens"], entry["max_output_tokens"], entry["max_tokens"]) == (32768, 4096, 4096)
    assert (entry["input_cost_per_token"], entry["output_cost_per_token"]) == (0, 0)
    assert (entry["litellm_provider"], entry["mode"]) == ("openai", "chat")


def _option(command, flag):
    return command[command.index(flag) + 1]


def test_aider_launch(model):
    settings = AgentSettings(name="aider", image="img", version="0.86.2", extra_args=["--edit-format", "diff"])
    launch = Aider().launch(model, settings, "auto", ["--y"])
    cmd = launch.command
    assert set(launch.files) == {Aider.SETTINGS_FILE, Aider.METADATA_FILE}
    assert cmd[0] == "aider"
    assert _option(cmd, "--model") == "openai/qwen-x"
    assert _option(cmd, "--openai-api-base") == f"{LLM_URL}/v1"
    assert _option(cmd, "--model-settings-file") == f"{AGENT_CONFIG_DIR}/{Aider.SETTINGS_FILE}"
    assert _option(cmd, "--model-metadata-file") == f"{AGENT_CONFIG_DIR}/{Aider.METADATA_FILE}"
    assert _option(cmd, "--chat-history-file").startswith("/tmp/")
    assert _option(cmd, "--input-history-file").startswith("/tmp/")
    for flag in ("--no-auto-commits", "--no-dirty-commits", "--no-gitignore", "--no-check-update",
                 "--no-show-release-notes", "--no-analytics", "--no-detect-urls", "--yes-always"):
        assert flag in cmd, flag
    assert cmd[-3:] == ["--edit-format", "diff", "--y"]
    assert launch.env["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"
    assert launch.env["HOME"] == "/home/agent"


def test_aider_manual_mode_keeps_confirmations(model):
    settings = AgentSettings(name="aider", image="img")
    assert "--yes-always" not in Aider().launch(model, settings, "manual", []).command


def test_aider_build_args_and_volume():
    settings = AgentSettings(name="aider", image="img", version="0.86.2")
    assert Aider().build_args(settings) == {"AIDER_VERSION": "0.86.2"}
    assert Aider().volume_name() == "oap-aider-home"


def test_every_agent_has_a_containerfile():
    root = Path(__file__).resolve().parents[1] / "containers"
    for agent in AGENTS.values():
        assert (root / agent.context_dir / "Containerfile").is_file(), agent.name
