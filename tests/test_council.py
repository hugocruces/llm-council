"""Tests for the council pipeline.

Network is mocked: the test author plays the four council members and the
chairman, feeding realistic (and deliberately messy) outputs through the real
parsing, aggregation, and synthesis code.

Scenario question: "Should a personal multi-model app call models through
OpenRouter or each provider's API directly?"
"""

import pytest

from council import core
from council.config import COUNCIL_MODELS
from council.core import (
    calculate_aggregate_rankings,
    deliberate,
    parse_ranking_from_text,
    result_to_markdown,
)

# Labels map to position: A=models[0], B=models[1], C=models[2], D=models[3].
ANSWERS = [
    # models[0] — leans OpenRouter for simplicity
    "Use OpenRouter. One key and one schema for every provider means you swap "
    "models by editing a string. For a personal app the small fee is worth not "
    "maintaining four SDKs.",
    # models[1] — balanced, mentions abstraction layers
    "It depends on your priorities. OpenRouter minimizes integration work; "
    "direct APIs give you native features and no markup. A library like LiteLLM "
    "lets you keep one interface while billing each provider directly.",
    # models[2] — most complete: recommends LiteLLM, explains the tradeoff fully
    "Don't hard-code the choice. Use an abstraction (e.g. LiteLLM) so the same "
    "code can route through OpenRouter today and switch any single model to a "
    "direct provider key later with no code change. Default to OpenRouter for "
    "simplicity; go direct per-model only when cost or native features (like "
    "prompt caching) justify it.",
    # models[3] — terse, less useful
    "Just use OpenRouter, it's easier.",
]

# Stage-2 rankings in deliberately varied formats to stress the parser.
RANKINGS = [
    # models[0]: clean numbered list
    "Response A is solid but brief. Response B is balanced. Response C is the "
    "most complete. Response D is too shallow.\n\n"
    "FINAL RANKING:\n1. Response C\n2. Response A\n3. Response B\n4. Response D",
    # models[1]: markdown-bold header and bold labels
    "Evaluations omitted for brevity.\n\n"
    "**FINAL RANKING:**\n1. **Response C**\n2. **Response B**\n"
    "3. **Response A**\n4. **Response D**",
    # models[2]: lowercase header, plain comma-separated, no numbers
    "Each response has merits.\n\n"
    "final ranking:\nResponse A, Response C, Response B, Response D",
    # models[3]: messy — duplicate label and a hallucinated label
    "Here is my take.\n\n"
    "FINAL RANKING:\n1. Response C\n2. Response C\n3. Response A\n"
    "4. Response B\n5. Response Z\n6. Response D",
]

CHAIRMAN_SYNTHESIS = (
    "Default to OpenRouter for its single-key simplicity, but put a thin "
    "abstraction (LiteLLM) in front so you can switch any model to a direct "
    "provider key later without code changes — go direct only when cost or "
    "native features justify it."
)


def _is_stage2(messages):
    blob = " ".join(m["content"] for m in messages)
    return "anonymized" in blob or "FINAL RANKING" in blob


async def fake_parallel(models, messages):
    payload = RANKINGS if _is_stage2(messages) else ANSWERS
    return {model: {"content": payload[i]} for i, model in enumerate(models)}


async def fake_chairman(model, messages, timeout=None):
    return {"content": CHAIRMAN_SYNTHESIS, "reasoning": None}


@pytest.fixture
def mocked_network(monkeypatch):
    monkeypatch.setattr(core, "query_models_parallel", fake_parallel)
    monkeypatch.setattr(core, "query_model", fake_chairman)


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #

VALID = {"Response A", "Response B", "Response C", "Response D"}


def test_parse_clean_numbered():
    assert parse_ranking_from_text(RANKINGS[0], VALID) == [
        "Response C",
        "Response A",
        "Response B",
        "Response D",
    ]


def test_parse_markdown_bold():
    assert parse_ranking_from_text(RANKINGS[1], VALID) == [
        "Response C",
        "Response B",
        "Response A",
        "Response D",
    ]


def test_parse_lowercase_header_plain_list():
    assert parse_ranking_from_text(RANKINGS[2], VALID) == [
        "Response A",
        "Response C",
        "Response B",
        "Response D",
    ]


def test_parse_dedupes_and_filters_unknown_labels():
    # Duplicate "Response C" collapses; hallucinated "Response Z" is dropped.
    assert parse_ranking_from_text(RANKINGS[3], VALID) == [
        "Response C",
        "Response A",
        "Response B",
        "Response D",
    ]


def test_parse_empty_text():
    assert parse_ranking_from_text("", VALID) == []


def test_parse_no_header_falls_back_to_body():
    text = "I prefer Response B over Response A."
    assert parse_ranking_from_text(text, VALID) == ["Response B", "Response A"]


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #


def test_aggregate_orders_by_average_rank():
    label_to_model = {
        "Response A": COUNCIL_MODELS[0],
        "Response B": COUNCIL_MODELS[1],
        "Response C": COUNCIL_MODELS[2],
        "Response D": COUNCIL_MODELS[3],
    }
    stage2 = [{"ranking": r} for r in RANKINGS]

    aggregate = calculate_aggregate_rankings(stage2, label_to_model)

    assert [row["model"] for row in aggregate] == [
        COUNCIL_MODELS[2],
        COUNCIL_MODELS[0],
        COUNCIL_MODELS[1],
        COUNCIL_MODELS[3],
    ]
    winner = aggregate[0]
    assert winner["average_rank"] == 1.25
    assert winner["first_place_votes"] == 3
    assert winner["rankings_count"] == 4


# --------------------------------------------------------------------------- #
# Full deliberation
# --------------------------------------------------------------------------- #


async def test_deliberate_end_to_end(mocked_network):
    result = await deliberate("OpenRouter or direct provider APIs?")

    assert result["error"] is False
    assert result["answer"] == CHAIRMAN_SYNTHESIS
    assert len(result["stage1"]) == 4
    assert len(result["stage2"]) == 4
    assert result["label_to_model"]["Response C"] == COUNCIL_MODELS[2]

    top = result["aggregate_rankings"][0]
    assert top["model"] == COUNCIL_MODELS[2]
    assert top["average_rank"] == 1.25
    assert top["first_place_votes"] == 3


async def test_deliberate_passes_context_to_models(monkeypatch):
    stage1_messages = {}

    async def capture_parallel(models, messages):
        if not _is_stage2(messages):  # capture only the stage-1 call
            stage1_messages["value"] = messages
        payload = RANKINGS if _is_stage2(messages) else ANSWERS
        return {m: {"content": payload[i]} for i, m in enumerate(models)}

    monkeypatch.setattr(core, "query_models_parallel", capture_parallel)
    monkeypatch.setattr(core, "query_model", fake_chairman)

    await deliberate("Q?", context="The user is on a tight budget.")

    messages = stage1_messages["value"]
    assert messages[0]["role"] == "system"
    assert "tight budget" in messages[0]["content"]


async def test_deliberate_graceful_degradation(monkeypatch):
    async def degraded_parallel(models, messages):
        out = {}
        for i, model in enumerate(models):
            # Second model fails in both stages.
            if i == 1:
                out[model] = None
            else:
                payload = RANKINGS if _is_stage2(messages) else ANSWERS
                out[model] = {"content": payload[i]}
        return out

    monkeypatch.setattr(core, "query_models_parallel", degraded_parallel)
    monkeypatch.setattr(core, "query_model", fake_chairman)

    result = await deliberate("Q?")

    assert result["error"] is False
    assert len(result["stage1"]) == 3
    assert COUNCIL_MODELS[1] in result["errors"]["stage1"]
    assert result["answer"] == CHAIRMAN_SYNTHESIS


async def test_deliberate_single_response_skips_ranking(monkeypatch):
    calls = {"parallel": 0}

    async def single_parallel(models, messages):
        calls["parallel"] += 1
        return {
            model: ({"content": ANSWERS[0]} if i == 0 else None)
            for i, model in enumerate(models)
        }

    monkeypatch.setattr(core, "query_models_parallel", single_parallel)
    monkeypatch.setattr(core, "query_model", fake_chairman)

    result = await deliberate("Q?")

    assert calls["parallel"] == 1  # stage 2 skipped
    assert result["stage2"] == []
    assert len(result["aggregate_rankings"]) == 1
    assert result["answer"] == CHAIRMAN_SYNTHESIS


async def test_deliberate_all_models_fail(monkeypatch):
    async def all_fail(models, messages):
        return {model: None for model in models}

    monkeypatch.setattr(core, "query_models_parallel", all_fail)
    monkeypatch.setattr(core, "query_model", fake_chairman)

    result = await deliberate("Q?")

    assert result["error"] is True
    assert "failed" in result["answer"].lower()


async def test_chairman_failure_falls_back_to_top_answer(mocked_network, monkeypatch):
    async def chairman_fails(model, messages, timeout=None):
        return None

    monkeypatch.setattr(core, "query_model", chairman_fails)

    result = await deliberate("Q?")

    # Falls back to the top-ranked individual answer (Response C => models[2]).
    assert result["answer"] == ANSWERS[2]
    assert "fallback" in result["chairman"]


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


async def test_markdown_concise_is_just_the_answer(mocked_network):
    result = await deliberate("Q?")
    md = result_to_markdown(result, verbose=False)

    assert md.strip() == CHAIRMAN_SYNTHESIS
    assert "Stage 1" not in md


async def test_markdown_verbose_includes_deliberation(mocked_network):
    result = await deliberate("Q?")
    md = result_to_markdown(result, verbose=True)

    assert CHAIRMAN_SYNTHESIS in md
    assert "Peer ranking" in md
    assert "Stage 1" in md
    assert ANSWERS[2] in md  # an individual answer is shown


def test_markdown_notes_failed_models():
    result = {
        "answer": "ok",
        "error": False,
        "aggregate_rankings": [],
        "stage1": [],
        "stage2": [],
        "chairman": "x",
        "errors": {"stage1": ["model-x"], "stage2": []},
    }
    md = result_to_markdown(result)
    assert "did not respond" in md
    assert "model-x" in md
