# llm_router.py
#
# This module implements a *routing layer* between the council logic
# and multiple Large Language Model providers (Ollama, OpenRouter, etc.).
#
# The idea:
#   - elsewhere in the project, models are referred to by simple labels
#     such as "local-llama-8b" or "openrouter-gpt-mini"
#
#   - these labels are defined in MODEL_CONFIG inside config.py,
#     where each label specifies:
#         - which provider it belongs to
#         - the real model name used by that provider
#
#   - this router looks up the provider + model mapping
#     and forwards the request to the appropriate backend.
#
# This allows:
#   - mixing local Ollama + remote OpenRouter models
#   - keeping the rest of the code provider-agnostic
#   - swapping models without editing council logic
#

from typing import List, Dict, Any, Optional
import asyncio

# Configuration dictionary that maps label → provider + model mapping
from config import MODEL_CONFIG, DEFAULT_TIMEOUT

# Backends — each exposes query_model(...)
import openrouter
import ollama_client as ollama


def _get_backend_for_label(label: str) -> Optional[Dict[str, str]]:
    """
    Internal helper that looks up configuration for a model label.

    Args:
        label:
            Logical model name used by the council, e.g. "local-llama-8b".

    Returns:
        A dictionary in the form:
            {
              "provider": "ollama" or "openrouter",
              "model": "<actual model name>"
            }

        Or:
            None
        if the label is unknown.
    """
    cfg = MODEL_CONFIG.get(label)

    if cfg is None:
        print(f"[llm_router] Unknown model label: {label}")

    return cfg


async def query_model(
    label: str,
    messages: List[Dict[str, str]],
    timeout: float = None,
    debug: bool = False
) -> Optional[Dict[str, Any]]:
    # Use config default if not specified
    if timeout is None:
        timeout = DEFAULT_TIMEOUT
    """
    Query a model selected by label rather than provider-specific name.

    This function:
        - identifies the provider for the given label
        - calls the correct backend client
        - forwards arguments unchanged
        - normalizes the result

    Args:
        label:
            Logical model name used by the council.

        messages:
            Chat messages in OpenAI-style list format.

        timeout:
            Max allowed execution time in seconds.

    Returns:
        A normalized response dict such as:
            { "content": "...", "reasoning_details": None }
        OR
            None
        on failure
    """

    # Resolve label into provider + real model name
    cfg = _get_backend_for_label(label)

    if cfg is None:
        # Label not configured
        return None

    provider = cfg.get("provider")
    model_name = cfg.get("model")

    # Dispatch based on provider type
    if provider == "ollama":
        # Local inference via Ollama
        return await ollama.query_model(model_name, messages, timeout=timeout, debug=debug)

    elif provider == "openrouter":
        # Remote inference via OpenRouter API
        return await openrouter.query_model(model_name, messages, timeout=timeout, debug=debug)

    else:
        # Unknown provider (config error)
        print(f"[llm_router] Unsupported provider '{provider}' for label '{label}'")
        return None


async def query_models_parallel(
    labels: List[str],
    messages: List[Dict[str, str]],
    timeout: float = None
) -> Dict[str, Optional[Dict[str, Any]]]:
    # Use config default if not specified
    if timeout is None:
        timeout = DEFAULT_TIMEOUT
    """
    Query multiple labeled models concurrently.

    This function launches each model request as a separate async task,
    allowing responses to be processed in parallel.

    Args:
        labels:
            List of model labels (as used by the council).

        messages:
            Chat message history shared by all models.

        timeout:
            Maximum timeout for each model request.

    Returns:
        Dictionary of:
            {
              "<label>": <response_or_None>,
              ...
            }

        The key is the label — so callers do not need to worry
        about backend model names or providers.
    """

    # Create async tasks — one per model label
    tasks = [
        query_model(label, messages, timeout=timeout)
        for label in labels
    ]

    # Execute all tasks concurrently
    results = await asyncio.gather(*tasks)

    # Zip labels to results into a dictionary
    return {
        label: result
        for label, result in zip(labels, results)
    }
