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


AGENTS: dict[str, Agent] = {a.name: a for a in (LittleCoder(),)}


def get_agent(name: str) -> Agent:
    try:
        return AGENTS[name]
    except KeyError:
        raise KeyError(f"no agent profile for '{name}'") from None
