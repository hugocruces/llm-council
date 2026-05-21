"""MCP server exposing the LLM Council as a tool for agents (e.g. OpenClaw).

Run as a local stdio server:

    uv run python -m council.server

Register it with OpenClaw in `.mcp.json` / `openclaw.json`; see README.
"""

from mcp.server.fastmcp import FastMCP

from .config import CHAIRMAN_MODEL, COUNCIL_MODELS
from .core import deliberate, result_to_markdown

mcp = FastMCP("llm-council")


@mcp.tool()
async def council_deliberate(
    question: str, context: str = "", verbose: bool = False
) -> str:
    """Convene a council of several LLMs to deliberate on a question.

    Three stages: (1) each model answers independently, (2) models anonymously
    critique and rank each other's answers, (3) a chairman synthesizes one final
    answer. Use for high-stakes, ambiguous, or multi-perspective questions where
    a single model's answer isn't enough.

    Args:
        question: The question for the council to answer.
        context: Optional background or relevant prior conversation. The council
            has no memory of its own, so pass anything it should consider.
        verbose: If true, also return each model's individual answer and the
            peer ranking, not just the final synthesized answer.
    """
    result = await deliberate(question, context=context or None)
    return result_to_markdown(result, verbose=verbose)


@mcp.tool()
def council_info() -> str:
    """Return the current council roster and chairman model."""
    roster = "\n".join(f"- {model}" for model in COUNCIL_MODELS)
    return f"Council members:\n{roster}\n\nChairman: {CHAIRMAN_MODEL}"


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
