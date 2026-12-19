# offline-agent-pod

Run open-source coding agents with a local LLM in a rootless Podman pod that
has no network access. The agent can change the code of one selected
repository and nothing else on the host.

A German version of this description is available in [README_de.md](README_de.md).

## How it works

`oap run` creates one Podman pod per session with two containers:

```
pod (--network none, loopback only)
+------------------------------+    +--------------------------------+
| llm                          |<---| agent                          |
| llama-server on 127.0.0.1    |    | e.g. little-coder              |
| model file mounted read-only |    | only the selected repository   |
| no repository                |    | no model files, no devices     |
+------------------------------+    +--------------------------------+
```

- The pod has no network: no internet, no LAN, no host services.
- The repository is mounted writable, its `.git` read-only (no hooks, no git
  config, no commits by the agent). Worktrees and submodules are covered.
- Files or directories outside the repository can be added read-only with
  `--include PATH`; they appear at `/mnt/include/NAME` in the container.
- No environment variables, credentials or home directory of the host are
  passed in. Both containers run with a read-only root file system, without
  capabilities and as the host user (rootless, `keep-id`).
- When the agent exits, the pod is removed and the LLM stops.
- Afterwards `oap` lists changed files that the host may execute later
  (Makefile, conftest.py, `.vscode/`, git hooks, new nested `.git`, ...).

What it does not protect against: code written by the agent runs on the host
as soon as it is used there (tests, make, editor tasks). Review the changes
(`git diff`) before running anything on the host, or run tests with
`oap shell`. Containers share the kernel with the host.

## Requirements

- Linux with rootless Podman 4.4 or newer (target systems: Linux Mint 22.3,
  Fedora 44/45 with SELinux)
- Python 3.12 or newer (standard library only)
- A GGUF model file and enough RAM for it
- Optional, backend `vulkan`: a GPU with Vulkan driver and access to
  `/dev/dri/renderD*` (group `render`)

## Installation

```
git clone https://github.com/nnebojsa/offline-agent-pod.git
ln -s "$PWD/offline-agent-pod/oap" ~/.local/bin/oap
oap init        # creates ~/.config/offline-agent-pod/config.toml
vim ~/.config/offline-agent-pod/config.toml   # repo_base and [models.*]
oap build       # builds the agent images, pulls the llama.cpp image
oap check
```

`oap build` is the only step that needs network access.

## Usage

```
oap run                      # agent for the repository in the current directory
oap run my-repo              # repository below repo_base
oap run ~/src/other          # any path
oap run my-repo --model coder30b --backend vulkan --mode manual
oap run my-repo -- --some-agent-option
oap run my-repo --include /tmp/skeleton.txt   # read-only at /mnt/include/skeleton.txt
oap shell my-repo            # bash with Python and pytest, no LLM, no network
oap logs                     # follow the llama-server log of the running session
oap status                   # running sessions: model, model file, backend, CPU and memory
oap check my-repo            # prerequisites only, starts nothing
oap list                     # model and agent profiles
```

Agents (`--agent NAME`, build with `oap build --agent NAME` or `--all`):

| Agent | Permission modes (`--mode`) |
|---|---|
| `little-coder` | `auto` (default), `manual`, `accept-all` |
| `opencode` | `auto` (default, everything allowed), `manual` (asks before edits and shell commands) |
| `aider` | `auto` (default, confirms everything), `manual` (aider asks as usual) |
| `cline` | `auto` (default, tools auto-approved), `manual` (asks before each tool call) |

## Configuration

All options are described in [config.example.toml](config.example.toml),
the build arguments in the Containerfiles below [containers/](containers/).

## License

Apache License 2.0, see [LICENSE](LICENSE).
