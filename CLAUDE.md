# CLAUDE.md - Technical Notes for LLM Council

Technical notes for future development sessions.

## What this is

A headless, multi-LLM deliberation engine exposed as an **MCP tool** for an
agent (built for [OpenClaw](https://en.wikipedia.org/wiki/OpenClaw), works with
any MCP client). It is a fork of Karpathy's `llm-council` web app, rearchitected:
the web frontend, FastAPI server, and JSON storage were removed; the OpenRouter
HTTP client was replaced with provider-agnostic LiteLLM; and the core was made
stateless and wrapped in MCP/CLI entry points.

The core idea is unchanged: a 3-stage deliberation with **anonymized peer
review** in Stage 2 so models can't play favorites.

## Architecture

Everything lives in the `council/` package.

**`config.py`**
- `COUNCIL_MODELS`, `CHAIRMAN_MODEL` — LiteLLM model strings. Overridable via the
  `COUNCIL_MODELS` (comma-separated) and `CHAIRMAN_MODEL` env vars.
- `REQUEST_TIMEOUT` — per-request timeout (`COUNCIL_TIMEOUT` env, default 120s).
- Loads `.env` via `python-dotenv`.

**`llm.py`** — provider-agnostic model access via LiteLLM.
- `query_model()` / `query_models_parallel()` — same interface the core expects;
  return `{'content', 'reasoning'}` or `None` on failure (graceful degradation).
- `aclose()` — closes LiteLLM's pooled async clients; call once before a one-shot
  process exits (the CLI does). A long-lived server must NOT call it per request.
- `litellm.drop_params = True` so unsupported per-model params are ignored.
- **All diagnostics go to `stderr`** — the MCP server speaks JSON-RPC over
  stdout, so a stray `print()` to stdout would corrupt the protocol.

**`core.py`** — the deliberation logic.
- `deliberate(question, context=None)` — the public entry point. Stateless;
  `context` is an optional string the caller injects (as a system message).
  Returns a dict: `question, answer, chairman, aggregate_rankings, stage1,
  stage2, label_to_model, errors, error`.
- `stage1_collect_responses()` — parallel queries; returns survivors + errors.
- `stage2_collect_rankings()` — anonymizes answers as "Response A/B/C…", prompts
  for a strict `FINAL RANKING:` block, returns rankings + `label_to_model`.
- `stage3_synthesize_final()` — chairman synthesis. Critiques are
  **de-anonymized** (labels → model names) and the aggregate ranking is
  summarized for the chairman. Falls back to the top-ranked individual answer if
  the chairman call fails.
- `parse_ranking_from_text()` — robust: case-insensitive header, markdown-
  tolerant, dedupes, and filters to known labels.
- `calculate_aggregate_rankings()` — average rank position + first-place votes,
  sorted best-to-worst.
- `result_to_markdown(result, verbose=False)` — renders the result for an agent;
  concise = just the answer, verbose = + ranking + per-model answers/critiques.

**`server.py`** — the MCP server (`FastMCP`).
- Tools: `council_deliberate(question, context="", verbose=False)` and
  `council_info()`. Run with `python -m council.server` (stdio transport).

**`__main__.py`** — CLI: `python -m council "question" [-c CONTEXT] [-v]`. Wraps
`deliberate()` and calls `aclose()` in a `finally` for clean shutdown.

## Key design decisions

- **Stateless by design.** OpenClaw owns memory; the council takes a `context`
  string. There is no conversation storage.
- **LiteLLM, not direct SDKs.** Decouples the routing decision: default routes
  through OpenRouter (one key), but any model can switch to a direct provider by
  changing its string and setting that provider's key — no code change.
- **Single-response shortcut.** With <2 successful Stage-1 answers, Stage 2 is
  skipped (ranking one answer is meaningless).
- **Stage 2 prompt is strict** (the `FINAL RANKING:` numbered block) so output is
  parseable; the parser is lenient as a backstop.

## Common gotchas

1. **stdout is sacred for the MCP server.** Never `print()` to stdout in code the
   server imports — use `stderr`. This is why `llm.py` logs to stderr.
2. **`council` import in tests.** `pyproject.toml` sets
   `[tool.pytest.ini_options] pythonpath = ["."]`. At runtime `python -m
   council.server` works because CWD is on `sys.path`.
3. **Running the server elsewhere.** Use `uv run --directory <path>` so `.env`
   (loaded from CWD) is found.
4. **Async teardown noise.** Without `aclose()`, a one-shot process can dump SSL
   transport tracebacks after the loop closes. The CLI handles this.

## Testing

`uv run pytest`. The suite (`tests/`) mocks the network at the
`query_models_parallel` / `query_model` boundary and feeds realistic, varied,
and intentionally malformed model outputs through the real parse/aggregate/
synthesis path. `tests/test_server.py` covers the MCP tool wrappers.

## Data flow

```
deliberate(question, context)
  Stage 1: parallel answers ─────────────► [survivors] (+ errors)
  Stage 2: anonymize → parallel rankings ► [evals + parsed rankings]
           calculate_aggregate_rankings ─► [sorted by avg position]
  Stage 3: chairman synthesis (de-anon)  ─► final answer (or fallback)
  ► {answer, aggregate_rankings, stage1, stage2, label_to_model, errors}
```

## Future enhancement ideas

- Streaming progress events through MCP as each stage completes.
- Per-model concurrency limits / retries.
- Configurable ranking criteria.
- Optional caching of identical questions.
