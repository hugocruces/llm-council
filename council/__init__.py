"""LLM Council: a stateless, multi-model deliberation engine.

The public entry point is `deliberate()`; `result_to_markdown()` renders its
output for an agent or a human.
"""

from .core import deliberate, result_to_markdown

__all__ = ["deliberate", "result_to_markdown"]
