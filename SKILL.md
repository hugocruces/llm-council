---
name: llm-council
description: >-
  Convene a council of multiple LLMs to deliberate on a question and return one
  synthesized answer. Use for high-stakes, ambiguous, contested, or
  multi-perspective questions where a single model's answer isn't trustworthy
  enough on its own (e.g. important decisions, careful analysis, fact-checking,
  reviewing reasoning). Not for quick lookups or simple tasks.
---

# LLM Council

This skill convenes a council of several frontier LLMs that deliberate in three
stages — each answers independently, then they anonymously critique and rank
each other, then a chairman synthesizes one final answer — and returns the
result.

## When to use it

Reach for the council when the cost of a wrong or shallow answer is high and a
single model isn't enough:

- important or irreversible decisions
- ambiguous or contested questions where reasonable models may disagree
- careful analysis, fact-checking, or sanity-checking a chain of reasoning
- "get a second (and third) opinion" requests

Do **not** use it for quick lookups, simple edits, or anything where one model
is obviously sufficient — it is slower and more expensive (it calls several
models multiple times).

## How to use it

Call the `council_deliberate` tool (provided by the `llm-council` MCP server):

- `question` (required): the question to deliberate on.
- `context` (optional): relevant background or prior conversation. The council
  has **no memory of its own**, so include anything it needs — facts from the
  current conversation, constraints, the user's situation, prior turns.
- `verbose` (optional): set true to also see each model's individual answer and
  the peer ranking. Default false returns only the synthesized answer.

Use `council_info` to see the current roster and chairman.

## Notes

- The council is stateless. You are responsible for memory — pass relevant
  history via `context`.
- It degrades gracefully: if some models fail, it proceeds with the rest and
  notes which ones did not respond.
