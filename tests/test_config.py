from pathlib import Path

import pytest

from offline_agent_pod.config import (
    ConfigError, default_agent_image, load_config, parse_config, select_agent, select_model,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def errors_of(data: dict) -> list[str]:
    with pytest.raises(ConfigError) as exc:
        parse_config(data)
    return exc.value.messages


def test_defaults_without_file(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "none"))
    cfg = load_config()
    assert cfg.backend == "cpu"
    assert cfg.agent == "little-coder"
    assert cfg.models == {}
    assert cfg.agents["little-coder"].image == default_agent_image("little-coder")
    assert cfg.agents["little-coder"].permission_mode == "auto"
    assert cfg.llm.threads == "auto"
    assert cfg.container.python_version == "3.12"
    assert cfg.source is None


def test_explicit_missing_file_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.toml")


def test_example_file_is_valid():
    cfg = load_config(PROJECT_ROOT / "config.example.toml")
    assert set(cfg.models) == {"qwen35", "coder30b"}
    assert set(cfg.agents) == {"little-coder", "opencode", "aider", "cline"}
    assert cfg.model == "qwen35"
    assert cfg.models["qwen35"].file == Path.home() / "models" / "Qwen3.5-9B-UD-Q4_K_XL.gguf"
    assert cfg.models["coder30b"].args[:4] == ["-ctk", "q8_0", "-ctv", "q8_0"]
    assert cfg.repo_base == Path.home() / "repos"


def test_relative_paths_resolve_against_config_dir(tmp_path):
    conf = tmp_path / "conf" / "config.toml"
    conf.parent.mkdir()
    conf.write_text(
        '[general]\nrepo_base = "repos"\n'
        '[models.a]\nfile = "m/a.gguf"\nchat_template = "t.jinja"\n'
    )
    cfg = load_config(conf)
    assert cfg.repo_base == conf.parent / "repos"
    assert cfg.models["a"].file == conf.parent / "m" / "a.gguf"
    assert cfg.models["a"].chat_template == conf.parent / "t.jinja"
    assert cfg.models["a"].alias == "a"


def test_toml_syntax_error(tmp_path):
    conf = tmp_path / "config.toml"
    conf.write_text("[general\n")
    with pytest.raises(ConfigError) as exc:
        load_config(conf)
    assert str(conf) in exc.value.messages[0]


@pytest.mark.parametrize("data, expected", [
    ({"general": {"typo": 1}}, "general: unknown key 'typo'"),
    ({"unknown": {}}, "config: unknown key 'unknown'"),
    ({"llm": {"parallel": True}}, "llm.parallel: expected int"),
    ({"llm": {"parallel": "2"}}, "llm.parallel: expected int"),
    ({"llm": {"parallel": 0}}, "llm.parallel: must be >= 1"),
    ({"llm": {"threads": "many"}}, "llm.threads: must be 'auto'"),
    ({"llm": {"threads": 0}}, "llm.threads: must be 'auto'"),
    ({"llm": {"flash_attn": "yes"}}, "llm.flash_attn: must be one of"),
    ({"llm": {"extra_args": ["-x", 1]}}, "llm.extra_args: all entries must be strings"),
    ({"general": {"backend": "cuda"}}, "general.backend: must be one of cpu, vulkan"),
    ({"general": {"selinux_relabel": "yes"}}, "general.selinux_relabel"),
    ({"container": {"memory": "lots"}}, "container.memory"),
    ({"container": {"cpus": "two"}}, "container.cpus"),
    ({"container": {"python_version": "2.7.1"}}, "container.python_version"),
    ({"models": {"m": {"alias": "x"}}}, "models.m.file: path to the model file is required"),
    ({"models": {"m": {"file": "/m", "alias": "bad alias"}}}, "models.m.alias"),
    ({"models": {"m": {"file": "/m", "ctx": 100}}}, "models.m.ctx: must be >= 512"),
    ({"models": {"bad name": {"file": "/m"}}}, "profile name may only contain"),
    ({"models": {"m": "x"}}, "models.m: must be a table"),
    ({"agents": {"nope": {}}}, "agents.nope: unknown agent"),
    ({"agents": {"little-coder": {"permission_mode": "yolo"}}}, "agents.little-coder.permission_mode"),
    ({"general": {"model": "missing"}}, "general.model: no profile [models.missing]"),
    ({"general": {"agent": "nope"}}, "general.agent: unknown agent 'nope'"),
])
def test_validation_errors(data, expected):
    assert any(expected in m for m in errors_of(data))


def test_all_errors_are_collected():
    messages = errors_of({"general": {"backend": "x", "typo": 1}, "llm": {"parallel": 0}})
    assert len(messages) == 3


def test_threads_accept_auto_and_integer():
    cfg = parse_config({"llm": {"threads": 4, "threads_batch": "auto"}})
    assert cfg.llm.threads == 4
    assert cfg.llm.threads_batch == "auto"


def test_agent_settings_override_defaults():
    cfg = parse_config({"agents": {"little-coder": {
        "version": "1.2.3", "permission_mode": "manual", "bash_allow": "pytest ", "extra_args": ["-v"]}}})
    agent = cfg.agents["little-coder"]
    assert (agent.version, agent.permission_mode, agent.bash_allow, agent.extra_args) == (
        "1.2.3", "manual", "pytest ", ["-v"])
    assert agent.image == default_agent_image("little-coder")


def test_image_for_backend():
    cfg = parse_config({})
    assert cfg.llm.image_for("cpu").endswith(":server")
    assert cfg.llm.image_for("vulkan").endswith(":server-vulkan")


def test_select_model():
    cfg = parse_config({"models": {"a": {"file": "/a"}}})
    assert select_model(cfg, None).name == "a"
    assert select_model(cfg, "a").name == "a"
    with pytest.raises(ConfigError, match="unknown model profile 'b'"):
        select_model(cfg, "b")


def test_select_model_requires_choice_with_several_profiles():
    cfg = parse_config({"models": {"a": {"file": "/a"}, "b": {"file": "/b"}}})
    with pytest.raises(ConfigError, match="no model selected"):
        select_model(cfg, None)
    with pytest.raises(ConfigError, match="configured: none"):
        select_model(parse_config({}), "x")


def test_select_agent():
    cfg = parse_config({})
    assert select_agent(cfg, None).name == "little-coder"
    with pytest.raises(ConfigError, match="unknown agent 'x'"):
        select_agent(cfg, "x")


def test_aider_modes():
    assert parse_config({}).agents["aider"].permission_mode == "auto"
    cfg = parse_config({"agents": {"aider": {"permission_mode": "manual", "version": "0.86.2"}}})
    assert (cfg.agents["aider"].permission_mode, cfg.agents["aider"].version) == ("manual", "0.86.2")
    assert any("agents.aider.permission_mode" in m
               for m in errors_of({"agents": {"aider": {"permission_mode": "accept-all"}}}))


def test_cline_modes():
    assert parse_config({}).agents["cline"].permission_mode == "auto"
    cfg = parse_config({"agents": {"cline": {"permission_mode": "manual", "version": "3.0.46"}}})
    assert (cfg.agents["cline"].permission_mode, cfg.agents["cline"].version) == ("manual", "3.0.46")
    assert any("agents.cline.permission_mode" in m
               for m in errors_of({"agents": {"cline": {"permission_mode": "accept-all"}}}))


def test_opencode_modes():
    cfg = parse_config({"agents": {"opencode": {"permission_mode": "manual"}}})
    assert cfg.agents["opencode"].permission_mode == "manual"
    assert any("agents.opencode.permission_mode" in m
               for m in errors_of({"agents": {"opencode": {"permission_mode": "accept-all"}}}))
