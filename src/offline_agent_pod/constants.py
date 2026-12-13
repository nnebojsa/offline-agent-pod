"""Fixed names and paths shared by all modules."""

PROJECT = "offline-agent-pod"
CONFIG_DIR_NAME = PROJECT
CONFIG_FILE_NAME = "config.toml"

# Inside the pod the LLM listens on loopback only; the pod has no other network.
LLM_HOST = "127.0.0.1"
LLM_PORT = 8080
LLM_URL = f"http://{LLM_HOST}:{LLM_PORT}"

MODEL_PATH = "/models/model.gguf"
TEMPLATE_PATH = "/models/template.jinja"
AGENT_CONFIG_DIR = "/opt/oap"
AGENT_HOME = "/home/agent"
INCLUDE_DIR = "/mnt/include"

LABEL_REPO = "io.offline-agent-pod.repo"
LABEL_SESSION = "io.offline-agent-pod.session"
LABEL_ROLE = "io.offline-agent-pod.role"
LABEL_AGENT = "io.offline-agent-pod.agent"
LABEL_MODEL = "io.offline-agent-pod.model"
LABEL_BACKEND = "io.offline-agent-pod.backend"
LABEL_MODE = "io.offline-agent-pod.mode"

NAME_PREFIX = "oap"
MIN_PODMAN_VERSION = (4, 4)
