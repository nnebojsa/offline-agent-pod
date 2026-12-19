"""Agent profiles: what each agent needs inside its container.

An agent profile turns one model profile into the agent's own configuration
(files, environment, command), so model name and context size always match
the running llama-server.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .config import AgentSettings, ModelProfile
from .constants import AGENT_CONFIG_DIR, AGENT_HOME, LLM_URL


@dataclass
class AgentLaunch:
    files: dict[str, str]  # file name -> content, mounted read-only at AGENT_CONFIG_DIR
    env: dict[str, str]
    command: list[str]


class Agent:
    name = ""
    # Directory below containers/ with the Containerfile of the agent image
    context_dir = ""
    version_build_arg = ""

    def launch(self, model: ModelProfile, settings: AgentSettings, mode: str,
               extra_args: list[str]) -> AgentLaunch:
        raise NotImplementedError

    def build_args(self, settings: AgentSettings) -> dict[str, str]:
        return {self.version_build_arg: settings.version} if self.version_build_arg else {}

    def volume_name(self) -> str:
        return f"oap-{self.name}-home"


class LittleCoder(Agent):
    name = "little-coder"
    context_dir = "little-coder"
    version_build_arg = "LITTLE_CODER_VERSION"

    def models_json(self, model: ModelProfile) -> str:
        data = {
            "default": f"llamacpp/{model.alias}",
            "providers": {
                "llamacpp": {
                    "api": "openai-completions",
                    "baseUrl": f"{LLM_URL}/v1",
                    "apiKey": "LLAMACPP_API_KEY",
                    "models": [
                        {
                            "id": model.alias,
                            "name": f"{model.alias} (local, llama.cpp)",
                            "reasoning": model.reasoning,
                            "input": ["text"],
                            "contextWindow": model.ctx,
                            "maxTokens": model.max_tokens,
                            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        }
                    ],
                }
            },
        }
        return json.dumps(data, indent=2) + "\n"

    def launch(self, model: ModelProfile, settings: AgentSettings, mode: str,
               extra_args: list[str]) -> AgentLaunch:
        env = {
            "HOME": AGENT_HOME,
            "LITTLE_CODER_MODELS_FILE": f"{AGENT_CONFIG_DIR}/models.json",
            "LITTLE_CODER_PERMISSION_MODE": mode,
            "LLAMACPP_BASE_URL": f"{LLM_URL}/v1",
            "LLAMACPP_API_KEY": "noop",
            "PI_SKIP_VERSION_CHECK": "1",
        }
        if settings.bash_allow:
            env["LITTLE_CODER_BASH_ALLOW"] = settings.bash_allow
        command = ["little-coder", "--model", f"llamacpp/{model.alias}",
                   *settings.extra_args, *extra_args]
        return AgentLaunch(files={"models.json": self.models_json(model)}, env=env, command=command)


class OpenCode(Agent):
    """OpenCode v2 (npm package @opencode/cli).

    The generated file is installed as global configuration by the image's
    wrapper (oap-opencode); --standalone keeps the server in this process
    tree so it sees the environment below.
    """

    name = "opencode"
    context_dir = "opencode"
    version_build_arg = "OPENCODE_VERSION"

    PERMISSIONS = {
        "auto": [{"action": "*", "resource": "*", "effect": "allow"}],
        "manual": [
            {"action": "edit", "resource": "*", "effect": "ask"},
            {"action": "shell", "resource": "*", "effect": "ask"},
        ],
    }

    def config_json(self, model: ModelProfile, mode: str) -> str:
        data = {
            "$schema": "https://opencode.ai/config.json",
            "model": f"llamacpp/{model.alias}",
            "update": "disable",
            "providers": {
                "llamacpp": {
                    "name": "llama.cpp (local)",
                    "package": "@opencode/ai/providers/openai-compatible",
                    "settings": {"baseURL": f"{LLM_URL}/v1", "apiKey": "noop"},
                    "models": {
                        model.alias: {
                            "name": f"{model.alias} (local, llama.cpp)",
                            "limit": {"context": model.ctx, "output": model.max_tokens},
                        }
                    },
                }
            },
            "permissions": self.PERMISSIONS[mode],
        }
        return json.dumps(data, indent=2) + "\n"

    def launch(self, model: ModelProfile, settings: AgentSettings, mode: str,
               extra_args: list[str]) -> AgentLaunch:
        env = {
            "HOME": AGENT_HOME,
            "OPENCODE_DISABLE_MODELS_FETCH": "1",
            "OPENCODE_MODELS_PATH": f"{AGENT_HOME}/.cache/opencode/models.json",
            "OPENCODE_DISABLE_AUTOUPDATE": "1",
            "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
            "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
            "OPENCODE_DISABLE_SHARE": "1",
        }
        command = ["oap-opencode", "--standalone", *settings.extra_args, *extra_args]
        return AgentLaunch(files={"opencode.json": self.config_json(model, mode)}, env=env, command=command)


class Aider(Agent):
    """aider (PyPI package aider-chat) with llama-server as OpenAI-compatible provider.

    Every setting is passed as a command line switch, which takes precedence
    over .aider.conf.yml and .env files found in the repository.
    """

    name = "aider"
    context_dir = "aider"
    version_build_arg = "AIDER_VERSION"

    SETTINGS_FILE = "aider.model.settings.yml"
    METADATA_FILE = "aider.model.metadata.json"
    # At least the default llm.request_timeout: long answers on the CPU
    REQUEST_TIMEOUT = 7200

    @staticmethod
    def model_name(model: ModelProfile) -> str:
        return f"openai/{model.alias}"

    def settings_yaml(self, model: ModelProfile) -> str:
        # JSON is valid YAML, so no YAML library is needed.
        # Without use_temperature aider sends no temperature and the sampling
        # arguments of the model profile apply.
        entry: dict[str, object] = {
            "name": self.model_name(model),
            "use_repo_map": True,
            "use_temperature": False,
            "extra_params": {"max_tokens": model.max_tokens},
        }
        if model.reasoning:
            entry["reasoning_tag"] = "think"
        return json.dumps([entry], indent=2) + "\n"

    def metadata_json(self, model: ModelProfile) -> str:
        data = {
            self.model_name(model): {
                "max_tokens": model.max_tokens,
                "max_input_tokens": model.ctx,
                "max_output_tokens": model.max_tokens,
                "input_cost_per_token": 0,
                "output_cost_per_token": 0,
                "litellm_provider": "openai",
                "mode": "chat",
            }
        }
        return json.dumps(data, indent=2) + "\n"

    def launch(self, model: ModelProfile, settings: AgentSettings, mode: str,
               extra_args: list[str]) -> AgentLaunch:
        env = {
            "HOME": AGENT_HOME,
            # litellm would otherwise try to download its model price list
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        }
        command = [
            "aider",
            "--model", self.model_name(model),
            "--openai-api-base", f"{LLM_URL}/v1",
            "--openai-api-key", "noop",
            "--model-settings-file", f"{AGENT_CONFIG_DIR}/{self.SETTINGS_FILE}",
            "--model-metadata-file", f"{AGENT_CONFIG_DIR}/{self.METADATA_FILE}",
            "--timeout", str(self.REQUEST_TIMEOUT),
            # .git is read-only: no commits and no changes to .gitignore
            "--no-auto-commits", "--no-dirty-commits", "--no-gitignore",
            "--no-check-update", "--no-show-release-notes", "--no-analytics", "--no-detect-urls",
            # Histories in the tmpfs, neither in the repository nor in the shared home volume
            "--input-history-file", "/tmp/aider.input.history",
            "--chat-history-file", "/tmp/aider.chat.history.md",
        ]
        if mode == "auto":
            command.append("--yes-always")
        command += [*settings.extra_args, *extra_args]
        files = {
            self.SETTINGS_FILE: self.settings_yaml(model),
            self.METADATA_FILE: self.metadata_json(model),
        }
        return AgentLaunch(files=files, env=env, command=command)


class Cline(Agent):
    """Cline CLI (npm package cline).

    The image's wrapper (oap-cline) registers llama-server as OpenAI-compatible
    provider with "cline auth" in a fresh configuration directory per session.
    """

    name = "cline"
    context_dir = "cline"
    version_build_arg = "CLINE_VERSION"

    # Configuration, sessions and trust list in the tmpfs, not in the shared home volume
    CONFIG_DIR = "/tmp/cline"

    def launch(self, model: ModelProfile, settings: AgentSettings, mode: str,
               extra_args: list[str]) -> AgentLaunch:
        env = {
            "HOME": AGENT_HOME,
            "CLINE_DIR": self.CONFIG_DIR,
            # The pod is the trust boundary; the trust list starts empty every session
            "CLINE_TRUST_WORKSPACE": "1",
            "CLINE_TELEMETRY_DISABLED": "1",
            "DO_NOT_TRACK": "1",
            "OAP_CLINE_BASE_URL": f"{LLM_URL}/v1",
            "OAP_CLINE_MODEL": model.alias,
        }
        approve = "true" if mode == "auto" else "false"
        command = ["oap-cline", "--auto-approve", approve, *settings.extra_args, *extra_args]
        return AgentLaunch(files={}, env=env, command=command)


AGENTS: dict[str, Agent] = {a.name: a for a in (LittleCoder(), OpenCode(), Aider(), Cline())}


def get_agent(name: str) -> Agent:
    try:
        return AGENTS[name]
    except KeyError:
        raise KeyError(f"no agent profile for '{name}'") from None
