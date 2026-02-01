"""Configuration for the LLM Council."""

import os
from dotenv import load_dotenv

load_dotenv()


MODEL_CONFIG = {
    # ---- OLLAMA (locale) ----
    "gemma3-12b": {
        "provider": "ollama",
        "model": "gemma3:12b",
    },
    "llama31-8b": {
        "provider": "ollama",
        "model": "llama3.1:8b",
    },
    "ministral3-8b": {
        "provider": "ollama",
        "model": "ministral-3:8b",
    },
    "phi4-14b": {
        "provider": "ollama",
        "model": "phi4:14b",
    },
    "deepseek-r1-8b": {
        "provider": "ollama",
        "model": "deepseek-r1:8b",
    },
    "gpt-oss-20b": {
        "provider": "ollama",
        "model": "gpt-oss:20b",
    },
    "qwen3-8b": {
        "provider": "ollama",
        "model": "qwen3:8b",
    },

    # "openrouter-gpt-mini": {
    #     "provider": "openrouter",
    #     "model": "openai/gpt-4.1-mini",
    # },
    # "openrouter-gemini": {
    #     "provider": "openrouter",
    #     "model": "google/gemini-3-pro-preview",
    # },
}


COUNCIL_MODELS = [
    "qwen3-8b",
    "gpt-oss-20b",
    "deepseek-r1-8b",
    "phi4-14b"
]

CHAIRMAN_MODEL = "gpt-oss-20b"

TITLE_MODEL = "deepseek-r1-8b"

# Ollama configuration
OLLAMA_HOST = "localhost"
OLLAMA_PORT = "11434"
# Remove port from host if it's already included (e.g., "localhost:11434" -> "localhost")
if ":" in OLLAMA_HOST:
    OLLAMA_HOST = OLLAMA_HOST.split(":")[0]
OLLAMA_API_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/chat"

# OpenRouter config
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", None)
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

# Timeout configuration (in seconds)
# Per-request timeout - requests will be retried if they fail
DEFAULT_TIMEOUT = 240