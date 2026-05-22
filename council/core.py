"""The 3-stage council deliberation.

Stage 1: every council model answers the question independently.
Stage 2: each model critiques and ranks the (anonymized) answers.
Stage 3: a chairman model synthesizes one final answer.

`deliberate()` is stateless: the caller (e.g. an agent with its own memory)
passes any relevant prior context as a string.
"""

import re
from collections import defaultdict
from typing import Any, Optional

from .config import CHAIRMAN_MODEL, COUNCIL_MODELS
from .llm import query_model, query_models_parallel

_LABEL_RE = re.compile(r"Response\s+([A-Z])\b", re.IGNORECASE)
_HEADER_RE = re.compile(r"final\s+ranking\s*:?", re.IGNORECASE)


def _label(index: int) -> str:
    return f"Response {chr(65 + index)}"


def parse_ranking_from_text(
    text: str, valid_labels: Optional[set[str]] = None
) -> list[str]:
    """Extract an ordered list of 'Response X' labels from an evaluation.

    Tolerant of markdown, casing, missing/duplicated headers, and plain (non-
    numbered) lists. Dedupes, and (if given) filters to known labels.
    """
    if not text:
        return []

    header = _HEADER_RE.search(text)
    section = text[header.end():] if header else text
    matches = [f"Response {m.group(1).upper()}" for m in _LABEL_RE.finditer(section)]
    if not matches and header:
        # Header present but nothing after it parsed; fall back to whole text.
        matches = [f"Response {m.group(1).upper()}" for m in _LABEL_RE.finditer(text)]

    ordered: list[str] = []
    seen: set[str] = set()
    for label in matches:
        if label in seen:
            continue
        if valid_labels is not None and label not in valid_labels:
            continue
        seen.add(label)
        ordered.append(label)
    return ordered


def calculate_aggregate_rankings(
    stage2_results: list[dict[str, Any]], label_to_model: dict[str, str]
) -> list[dict[str, Any]]:
    """Average each model's rank position across all peer evaluations."""
    valid_labels = set(label_to_model)
    positions: dict[str, list[int]] = defaultdict(list)
    first_place: dict[str, int] = defaultdict(int)

    for ranking in stage2_results:
        parsed = parse_ranking_from_text(ranking["ranking"], valid_labels)
        for position, label in enumerate(parsed, start=1):
            model = label_to_model[label]
            positions[model].append(position)
            if position == 1:
                first_place[model] += 1

    aggregate = [
        {
            "model": model,
            "average_rank": round(sum(ranks) / len(ranks), 2),
            "rankings_count": len(ranks),
            "first_place_votes": first_place[model],
        }
        for model, ranks in positions.items()
        if ranks
    ]
    aggregate.sort(key=lambda row: row["average_rank"])
    return aggregate


def _deanonymize(text: str, label_to_model: dict[str, str]) -> str:
    """Replace 'Response X' labels with real model names (for the chairman)."""
    result = text
    for label, model in label_to_model.items():
        result = re.sub(rf"\b{re.escape(label)}\b", model, result)
    return result


def _base_messages(context: Optional[str]) -> list[dict[str, str]]:
    if context:
        return [{"role": "system", "content": f"Relevant context:\n{context}"}]
    return []


async def stage1_collect_responses(
    question: str, context: Optional[str] = None
) -> tuple[list[dict[str, Any]], list[str]]:
    messages = _base_messages(context) + [{"role": "user", "content": question}]
    responses = await query_models_parallel(COUNCIL_MODELS, messages)

    results, errors = [], []
    for model, response in responses.items():
        if response and response.get("content"):
            results.append({"model": model, "response": response["content"]})
        else:
            errors.append(model)
    return results, errors


async def stage2_collect_rankings(
    question: str, stage1_results: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
    label_to_model = {
        _label(i): result["model"] for i, result in enumerate(stage1_results)
    }
    responses_text = "\n\n".join(
        f"{_label(i)}:\n{result['response']}"
        for i, result in enumerate(stage1_results)
    )

    ranking_prompt = f"""You are evaluating different responses to the following question:

Question: {question}

Here are the responses from different models (anonymized):

{responses_text}

Your task:
1. First, evaluate each response individually. For each response, explain what it does well and what it does poorly.
2. Then, at the very end of your response, provide a final ranking.

IMPORTANT: Your final ranking MUST be formatted EXACTLY as follows:
- Start with the line "FINAL RANKING:" (all caps, with colon)
- Then list the responses from best to worst as a numbered list
- Each line should be: number, period, space, then ONLY the response label (e.g., "1. Response A")
- Do not add any other text or explanations in the ranking section

Example of the correct format for your ENTIRE response:

Response A provides good detail on X but misses Y...
Response B is accurate but lacks depth on Z...
Response C offers the most comprehensive answer...

FINAL RANKING:
1. Response C
2. Response A
3. Response B

Now provide your evaluation and ranking:"""

    messages = [{"role": "user", "content": ranking_prompt}]
    responses = await query_models_parallel(COUNCIL_MODELS, messages)

    results, errors = [], []
    valid_labels = set(label_to_model)
    for model, response in responses.items():
        if response and response.get("content"):
            text = response["content"]
            results.append(
                {
                    "model": model,
                    "ranking": text,
                    "parsed_ranking": parse_ranking_from_text(text, valid_labels),
                }
            )
        else:
            errors.append(model)
    return results, label_to_model, errors


async def stage3_synthesize_final(
    question: str,
    stage1_results: list[dict[str, Any]],
    stage2_results: list[dict[str, Any]],
    label_to_model: dict[str, str],
    aggregate: list[dict[str, Any]],
    context: Optional[str] = None,
) -> dict[str, Any]:
    stage1_text = "\n\n".join(
        f"Model: {result['model']}\nResponse: {result['response']}"
        for result in stage1_results
    )

    if aggregate:
        ranking_summary = "\n".join(
            f"{i}. {row['model']} "
            f"(avg rank {row['average_rank']}, "
            f"{row['first_place_votes']} first-place vote(s))"
            for i, row in enumerate(aggregate, start=1)
        )
    else:
        ranking_summary = "No peer ranking available."

    critiques = (
        "\n\n".join(
            f"From {result['model']}:\n"
            f"{_deanonymize(result['ranking'], label_to_model)}"
            for result in stage2_results
        )
        or "No peer critiques available."
    )

    chairman_prompt = f"""You are the Chairman of an LLM Council. Several AI models answered a question, then anonymously critiqued and ranked each other's answers. Identities below have been de-anonymized for you.

Original question: {question}

STAGE 1 - Individual answers:
{stage1_text}

STAGE 2 - Peer ranking (best to worst, by average position):
{ranking_summary}

STAGE 2 - Peer critiques:
{critiques}

Synthesize all of this into a single, comprehensive, accurate answer to the original question. Weigh the peer ranking and critiques as signal about quality, but rely on your own judgment about what is correct. Do not mention the council, the ranking, or this process -- just give the best possible final answer."""

    messages = _base_messages(context) + [
        {"role": "user", "content": chairman_prompt}
    ]
    response = await query_model(CHAIRMAN_MODEL, messages)

    if response is None:
        # Chairman failed: fall back to the top-ranked individual answer.
        if aggregate and stage1_results:
            best_model = aggregate[0]["model"]
            best = next(
                (r["response"] for r in stage1_results if r["model"] == best_model),
                stage1_results[0]["response"],
            )
            return {"model": f"{best_model} (chairman fallback)", "response": best}
        if stage1_results:
            return {
                "model": f"{stage1_results[0]['model']} (chairman fallback)",
                "response": stage1_results[0]["response"],
            }
        return {"model": CHAIRMAN_MODEL, "response": "Unable to generate a final answer."}

    return {"model": CHAIRMAN_MODEL, "response": response["content"]}


async def deliberate(
    question: str, context: Optional[str] = None
) -> dict[str, Any]:
    """Run the full council and return the final answer plus the deliberation.

    Args:
        question: The question to answer.
        context: Optional background/prior conversation the council should
            consider. The caller owns memory; pass in whatever is relevant.

    Returns:
        A dict with keys: question, answer, chairman, aggregate_rankings,
        stage1, stage2, label_to_model, errors, error.
    """
    stage1, stage1_errors = await stage1_collect_responses(question, context)

    if not stage1:
        return {
            "question": question,
            "answer": "All council models failed to respond.",
            "chairman": CHAIRMAN_MODEL,
            "aggregate_rankings": [],
            "stage1": [],
            "stage2": [],
            "label_to_model": {},
            "errors": {"stage1": stage1_errors, "stage2": []},
            "error": True,
        }

    if len(stage1) == 1:
        # Ranking a single answer is meaningless; skip Stage 2.
        stage2: list[dict[str, Any]] = []
        label_to_model = {_label(0): stage1[0]["model"]}
        stage2_errors: list[str] = []
        aggregate = [
            {
                "model": stage1[0]["model"],
                "average_rank": 1.0,
                "rankings_count": 0,
                "first_place_votes": 0,
            }
        ]
    else:
        stage2, label_to_model, stage2_errors = await stage2_collect_rankings(
            question, stage1
        )
        aggregate = calculate_aggregate_rankings(stage2, label_to_model)

    stage3 = await stage3_synthesize_final(
        question, stage1, stage2, label_to_model, aggregate, context
    )

    return {
        "question": question,
        "answer": stage3["response"],
        "chairman": stage3["model"],
        "aggregate_rankings": aggregate,
        "stage1": stage1,
        "stage2": stage2,
        "label_to_model": label_to_model,
        "errors": {"stage1": stage1_errors, "stage2": stage2_errors},
        "error": False,
    }


def result_to_markdown(result: dict[str, Any], verbose: bool = False) -> str:
    """Render a `deliberate()` result as markdown for an agent or human."""
    parts = [result["answer"].strip()]

    if verbose and not result.get("error"):
        parts.append("\n---\n\n## Council deliberation")

        if result["aggregate_rankings"]:
            parts.append("**Peer ranking (best to worst):**")
            for i, row in enumerate(result["aggregate_rankings"], start=1):
                parts.append(
                    f"{i}. `{row['model']}` — avg rank {row['average_rank']}, "
                    f"{row['first_place_votes']} first-place vote(s)"
                )

        parts.append(f"\n_Chairman: `{result['chairman']}`_")

        parts.append("\n### Stage 1 — individual answers")
        for entry in result["stage1"]:
            parts.append(f"#### `{entry['model']}`\n\n{entry['response'].strip()}")

        if result["stage2"]:
            parts.append("\n### Stage 2 — peer critiques")
            for entry in result["stage2"]:
                parts.append(f"#### `{entry['model']}`\n\n{entry['ranking'].strip()}")

    failed = sorted(
        set(result.get("errors", {}).get("stage1", []))
        | set(result.get("errors", {}).get("stage2", []))
    )
    if failed:
        parts.append(f"\n> Note: these models did not respond: {', '.join(failed)}.")

    return "\n\n".join(parts)
