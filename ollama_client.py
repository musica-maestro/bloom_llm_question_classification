# ollama_client.py - Fixed version

from typing import List, Dict, Any, Optional
import asyncio
from ollama import AsyncClient, Options, ResponseError

from config import OLLAMA_API_URL, DEFAULT_TIMEOUT

# Module-level client cache
_clients: Dict[str, AsyncClient] = {}


def _get_client(host: str, timeout: float) -> AsyncClient:
    """Get or create a cached AsyncClient for the given host."""
    cache_key = f"{host}:{timeout}"
    if cache_key not in _clients:
        _clients[cache_key] = AsyncClient(host=host, timeout=timeout)
    return _clients[cache_key]


async def query_model(
    model: str,
    messages: List[Dict[str, str]],
    timeout: float = None,
    debug: bool = False
) -> Optional[Dict[str, Any]]:
    """Send a chat request to an Ollama model using the official SDK."""
    
    if timeout is None:
        timeout = DEFAULT_TIMEOUT
    
    retry_count = 0
    
    # Extract host from URL
    host = OLLAMA_API_URL.rsplit('/api/', 1)[0] if '/api/' in OLLAMA_API_URL else 'http://localhost:11434'
    
    # Reuse client instead of creating new one each time
    client = _get_client(host, timeout)
    
    options = Options(
    )
    
    while True:
        try:
            if debug:
                # Streaming mode
                full_content = ""
                stream = await client.chat(
                    model=model,
                    messages=messages,
                    options=options
                )
                async for chunk in stream:
                    content = chunk.message.content
                    full_content += content
                    print(content, end="", flush=True)
                print()
                
                return {"content": full_content, "reasoning_details": None}
            else:
                response = await client.chat(
                    model=model,
                    messages=messages,
                    options=options,
                    stream=False
                )
                return {"content": response.message.content, "reasoning_details": None}
        
        except TimeoutError:
            retry_count += 1
            print(f"  [Ollama {model}] Timeout (attempt {retry_count}), retrying...")
            await asyncio.sleep(1)
        
        except ResponseError as e:
            retry_count += 1
            print(f"  [Ollama {model}] ResponseError (attempt {retry_count}): {e.error}")
            await asyncio.sleep(2)
        
        except Exception as e:
            retry_count += 1
            print(f"  [Ollama {model}] Error (attempt {retry_count}): {type(e).__name__}: {e}")
            await asyncio.sleep(2)