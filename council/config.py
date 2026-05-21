"""Configuration for the LLM Council.

Models are LiteLLM model strings. LiteLLM routes by prefix, so the same code
talks to any provider:

    openrouter/openai/gpt-5.1      -> via OpenRouter (needs OPENROUTER_API_KEY)
    anthropic/claude-sonnet-4.5    -> Anthropic directly (needs ANTHROPIC_API_KEY)
    gemini/gemini-3-pro-preview    -> Google directly (needs GEMINI_API_KEY)

The default roster routes everything through OpenRouter (one key for every
provider). To call a provider directly, change that one string and set the
provider's key in the environment -- no code change required.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def _list_from_env(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if not raw:
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


# Council members. Override at runtime with COUNCIL_MODELS (comma-separated).
COUNCIL_MODELS = _list_from_env(
    "COUNCIL_MODELS",
    [
        "openrouter/openai/gpt-5.1",
        "openrouter/google/gemini-3-pro-preview",
        "openrouter/anthropic/claude-sonnet-4.5",
        "openrouter/x-ai/grok-4",
    ],
)

# Chairman synthesizes the final answer. Override with CHAIRMAN_MODEL.
CHAIRMAN_MODEL = os.getenv(
    "CHAIRMAN_MODEL", "openrouter/google/gemini-3-pro-preview"
)

# Per-request timeout, seconds.
REQUEST_TIMEOUT = float(os.getenv("COUNCIL_TIMEOUT", "120"))
