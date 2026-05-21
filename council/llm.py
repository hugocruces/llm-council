"""Provider-agnostic model access via LiteLLM."""

import asyncio
import sys
from typing import Any, Optional

import litellm

from .config import REQUEST_TIMEOUT

# Silently ignore provider-specific params a given model doesn't support, and
# don't let LiteLLM print its own noisy logs.
litellm.drop_params = True
litellm.suppress_debug_info = True


async def query_model(
    model: str,
    messages: list[dict[str, str]],
    timeout: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Query a single model. Returns {'content', 'reasoning'} or None on failure."""
    try:
        response = await litellm.acompletion(
            model=model,
            messages=messages,
            timeout=timeout or REQUEST_TIMEOUT,
        )
        message = response.choices[0].message
        content = getattr(message, "content", None) or ""
        if not content.strip():
            return None
        return {
            "content": content,
            "reasoning": getattr(message, "reasoning_content", None),
        }
    except Exception as exc:  # noqa: BLE001 - graceful degradation by design
        # Must be stderr: the MCP server speaks JSON-RPC over stdout.
        print(f"[council] error querying {model}: {exc}", file=sys.stderr)
        return None


async def query_models_parallel(
    models: list[str],
    messages: list[dict[str, str]],
) -> dict[str, Optional[dict[str, Any]]]:
    """Query several models concurrently. Maps model -> response (or None)."""
    results = await asyncio.gather(*(query_model(m, messages) for m in models))
    return dict(zip(models, results))


async def aclose() -> None:
    """Close LiteLLM's pooled async clients.

    Call once before a one-shot process exits so connections are torn down
    inside the running loop (avoids noisy SSL/transport teardown afterwards).
    A long-lived server should not call this between requests.
    """
    try:
        await litellm.close_litellm_async_clients()
    except Exception:  # noqa: BLE001 - best-effort cleanup
        pass
