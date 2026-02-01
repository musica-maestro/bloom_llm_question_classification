"""OpenRouter API client for making LLM requests."""

import httpx
from typing import List, Dict, Any, Optional
from config import OPENROUTER_API_KEY, OPENROUTER_API_URL, DEFAULT_TIMEOUT


async def query_model(
    model: str,
    messages: List[Dict[str, str]],
    timeout: float = None,
    debug: bool = False
) -> Optional[Dict[str, Any]]:
    # Use config default if not specified
    if timeout is None:
        timeout = DEFAULT_TIMEOUT
    
    # Always print the full prompt (not just in debug mode)
    print(f"\n{'='*80}")
    print(f"Querying OpenRouter model: {model}")
    print(f"Timeout: {timeout}s")
    print(f"Prompt length: {len(messages[-1]['content'])} chars ({len(messages[-1]['content'])//1024}KB)")
    print(f"Full prompt (NO TRUNCATION):")
    print(f"{'-'*80}")
    print(messages[-1]['content'])  # Full prompt, no truncation
    print(f"{'-'*80}")
    print(f"End of prompt")
    print(f"{'='*80}\n")
    """
    Query a single model via OpenRouter API.
    Retries automatically on failure until successful.

    Args:
        model: OpenRouter model identifier (e.g., "openai/gpt-4o")
        messages: List of message dicts with 'role' and 'content'
        timeout: Request timeout in seconds per attempt

    Returns:
        Response dict with 'content' and optional 'reasoning_details', or None if failed
    """
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": messages,
    }

    import asyncio
    retry_count = 0
    
    while True:  # Retry until successful
        try:
            # Create httpx timeout with proper configuration
            httpx_timeout = httpx.Timeout(
                connect=30.0,  # Connection timeout: 30 seconds
                read=timeout,   # Read timeout: use the full timeout value
                write=30.0,     # Write timeout: 30 seconds
                pool=30.0       # Pool timeout: 30 seconds
            )
            async with httpx.AsyncClient(timeout=httpx_timeout) as client:
                response = await client.post(
                    OPENROUTER_API_URL,
                    headers=headers,
                    json=payload
                )
                response.raise_for_status()

                data = response.json()
                message = data['choices'][0]['message']

                if retry_count > 0:
                    print(f"  [OpenRouter {model}] Success after {retry_count} retry(ies)")
                return {
                    'content': message.get('content'),
                    'reasoning_details': message.get('reasoning_details')
                }

        except (httpx.TimeoutException, httpx.ReadTimeout) as e:
            retry_count += 1
            print(f"  [OpenRouter {model}] Timeout after {timeout}s (attempt {retry_count}), retrying...")
            await asyncio.sleep(1)
            continue
            
        except httpx.HTTPStatusError as e:
            # For HTTP errors, retry as they might be transient
            retry_count += 1
            error_msg = f"HTTP {e.response.status_code} error querying OpenRouter model '{model}'"
            try:
                error_body = e.response.text[:200]
                print(f"  [{model}] {error_msg} (attempt {retry_count}): {error_body}")
            except:
                print(f"  [{model}] {error_msg} (attempt {retry_count}): {e}")
            await asyncio.sleep(2)
            continue
            
        except (httpx.RequestError, httpx.NetworkError) as e:
            # Network errors - retry
            retry_count += 1
            print(f"  [OpenRouter {model}] Network error (attempt {retry_count}): {e}, retrying...")
            await asyncio.sleep(2)
            continue
            
        except Exception as e:
            # For other unexpected errors, also retry
            retry_count += 1
            print(f"  [OpenRouter {model}] Unexpected error (attempt {retry_count}): {type(e).__name__}: {e}, retrying...")
            await asyncio.sleep(2)
            continue


async def query_models_parallel(
    models: List[str],
    messages: List[Dict[str, str]]
) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    Query multiple models in parallel.

    Args:
        models: List of OpenRouter model identifiers
        messages: List of message dicts to send to each model

    Returns:
        Dict mapping model identifier to response dict (or None if failed)
    """
    import asyncio

    # Create tasks for all models
    tasks = [query_model(model, messages) for model in models]

    # Wait for all to complete
    responses = await asyncio.gather(*tasks)

    # Map models to their responses
    return {model: response for model, response in zip(models, responses)}
