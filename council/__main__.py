"""CLI entry point: `python -m council "your question"`.

A convenience/fallback for shelling out; the primary integration is the MCP
server (`python -m council.server`).
"""

import argparse
import asyncio

from .core import deliberate, result_to_markdown
from .llm import aclose


async def _run(question: str, context: str, verbose: bool) -> str:
    try:
        result = await deliberate(question, context=context or None)
    finally:
        await aclose()
    return result_to_markdown(result, verbose=verbose)


def cli() -> None:
    parser = argparse.ArgumentParser(
        prog="council", description="Ask the LLM Council a question."
    )
    parser.add_argument("question", help="The question to deliberate on.")
    parser.add_argument(
        "-c", "--context", default="", help="Optional background/context."
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show the full deliberation, not just the final answer.",
    )
    args = parser.parse_args()

    print(asyncio.run(_run(args.question, args.context, args.verbose)))


if __name__ == "__main__":
    cli()
