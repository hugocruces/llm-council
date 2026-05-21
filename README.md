# LLM Council

![llmcouncil](header.jpg)

A council of several LLMs that **deliberate** to answer a question, exposed as an
**MCP tool** so an agent (e.g. [OpenClaw](https://en.wikipedia.org/wiki/OpenClaw))
can convene it. Instead of trusting one model, you get a cross-examined,
synthesized answer.

Three stages:

1. **First opinions** — every council model answers the question independently.
2. **Review** — each model is shown the others' answers (anonymized, so it can't
   play favorites) and ranks them best-to-worst.
3. **Final answer** — a *chairman* model synthesizes everything into one answer,
   weighing the peer ranking and critiques.

> Adapted from Andrej Karpathy's original [llm-council](https://github.com/karpathy/llm-council)
> (a web app over OpenRouter). This fork is headless: no web UI, provider-agnostic
> via LiteLLM, and driven by an agent through MCP.

## How it differs from the original

- **No frontend, no server, no database.** It's a library + an MCP server.
- **Provider-agnostic via [LiteLLM](https://docs.litellm.ai/).** Route everything
  through OpenRouter with one key, or point any single model at a provider's API
  directly — by changing one config string, no code change.
- **Stateless.** The council has no memory; the calling agent owns context and
  passes in whatever is relevant.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # then add your key(s)
```

By default every model is routed through OpenRouter, so you only need one key in
`.env`:

```bash
OPENROUTER_API_KEY=sk-or-v1-...
```

### Choosing models / providers

Models are LiteLLM strings in `council/config.py` (or override via env). The
prefix decides the provider and which key is used:

| Model string | Provider | Key needed |
|---|---|---|
| `openrouter/anthropic/claude-sonnet-4.5` | via OpenRouter | `OPENROUTER_API_KEY` |
| `anthropic/claude-sonnet-4.5` | Anthropic directly | `ANTHROPIC_API_KEY` |
| `gemini/gemini-3-pro-preview` | Google directly | `GEMINI_API_KEY` |

So you can start fully on OpenRouter and later move just the models where direct
billing or native features (e.g. prompt caching) are worth it — one string at a
time. Override without editing code:

```bash
COUNCIL_MODELS=openrouter/openai/gpt-5.1,anthropic/claude-sonnet-4.5
CHAIRMAN_MODEL=openrouter/google/gemini-3-pro-preview
```

## Use it from an agent (MCP)

Run the server (stdio transport):

```bash
uv run python -m council.server
```

Register it with your agent. For OpenClaw, add to `.mcp.json` /
`openclaw.json`:

```json
{
  "mcpServers": {
    "llm-council": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/llm-council", "python", "-m", "council.server"]
    }
  }
}
```

Keys are read from the project's `.env` (since `uv run --directory` runs there),
or you can pass them in an `"env"` block.

The server exposes two tools:

- **`council_deliberate(question, context="", verbose=False)`** — convene the
  council. Pass relevant background as `context` (the council has no memory).
  Set `verbose=true` to also get each model's answer and the peer ranking.
- **`council_info()`** — show the current roster and chairman.

To teach the agent *when* to use it, copy `SKILL.md` into your OpenClaw skills
directory, e.g. `~/.openclaw/workspace/skills/llm-council/SKILL.md`.

## Use it from the shell (CLI)

A convenience/fallback wrapper:

```bash
uv run python -m council "Should I rewrite this service in Rust?"
uv run python -m council "..." --context "It's a 5k-line Python API." --verbose
```

## Use it as a library

```python
from council import deliberate, result_to_markdown

result = await deliberate("your question", context="optional background")
print(result["answer"])              # the synthesized final answer
print(result["aggregate_rankings"])  # how the models ranked each other
print(result_to_markdown(result, verbose=True))
```

## Testing

```bash
uv run pytest
```

Tests mock the network and run realistic, deliberately-messy model outputs
through the real parsing, aggregation, and synthesis code.

## Notes

- **Graceful degradation:** if some models fail, the council proceeds with the
  rest and reports which ones didn't respond. If the chairman fails, it falls
  back to the top-ranked individual answer.
- **Cost:** a run makes ~`2 × (council size) + 1` model calls. Use it for
  high-stakes questions, not quick lookups.
