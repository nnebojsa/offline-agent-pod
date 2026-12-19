# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Agent profile `cline` (Cline CLI, npm package `cline`): the wrapper
  `oap-cline` registers llama-server as OpenAI-compatible provider with
  `cline auth` in a configuration directory in the container's tmpfs,
  telemetry disabled; permission modes `auto` (`--auto-approve true`) and
  `manual` (`--auto-approve false`).
- Agent profile `aider` (PyPI package `aider-chat`, own virtual environment
  in the image): llama-server as OpenAI-compatible provider, model settings
  and context size generated from the model profile, no commits and no
  `.gitignore` changes, update check and analytics disabled, histories in
  the container's tmpfs; permission modes `auto` (`--yes-always`) and
  `manual`.
- `oap status [REPO]` shows each running session: repository, agent and
  mode, model profile and the model name served by llama-server, model file
  and chat template on the host, backend, CPU and memory of both containers.
  Sessions carry agent, model, backend and mode as labels for this.
- Agent profile `opencode` (OpenCode v2, `@opencode/cli`): generated
  configuration with the local llama.cpp provider, model catalog stored in
  the image, network features disabled, permission modes `auto` and `manual`.
- `oap logs [REPO]` follows the llama-server log of a running session
  (`--no-follow`, `--tail N`).
- `--include PATH` for `run`, `check` and `shell`: host files or directories
  outside the repository, mounted read-only at `/mnt/include/NAME`. Paths
  like `$HOME`, `/` or the repository itself are rejected, credential
  directories (`~/.ssh`, `~/.gnupg`, ...) produce a warning.

### Changed

- Clearer error when the selected repository is `general.repo_base` itself;
  the message shows the corrected setting.

### Fixed

- OpenCode image: the models.dev catalog was rejected with HTTP 403 because
  of the default Python User-Agent. The download (`fetch_catalog.py`) now
  sends its own User-Agent, checks that the answer is JSON and prints a
  one-line warning instead of a traceback before falling back to an empty
  catalog.

## [0.1.0] - 2026-12-12

### Added

- `oap` command line tool (Python 3.12+, standard library only) with the
  commands `init`, `build`, `run`, `shell`, `check`, `list` and `version`.
- One Podman pod per session without network: llama-server container and
  agent container share only the loopback interface.
- Repository mounted writable at its host path, `.git` read-only, including
  worktree git directories and existing submodule/embedded `.git` entries.
- Model profiles in TOML (model file, alias, context, RAM, template, server
  arguments); the agent configuration is generated from the profile.
- Backends `cpu` and `vulkan` (`/dev/dri` for the LLM container only).
- SELinux relabeling of mounts (`selinux_relabel`).
- Agent profile `little-coder` with permission modes `auto`, `manual` and
  `accept-all`.
- Report after each session of changed files that the host may execute.
- Container images: base (Python, pytest, git, Node.js) and little-coder.
