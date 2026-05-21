"""Tests for the MCP tool wrappers (network mocked at the deliberate() boundary)."""

import pytest

from council import server


async def test_council_deliberate_tool_returns_markdown(monkeypatch):
    async def fake_deliberate(question, context=None):
        assert question == "Is this wired up?"
        assert context == "some background"
        return {
            "answer": "Yes, it is wired up.",
            "error": False,
            "aggregate_rankings": [],
            "stage1": [],
            "stage2": [],
            "chairman": "test-chairman",
            "errors": {"stage1": [], "stage2": []},
        }

    monkeypatch.setattr(server, "deliberate", fake_deliberate)

    out = await server.council_deliberate(
        "Is this wired up?", context="some background"
    )
    assert "Yes, it is wired up." in out


def test_council_info_lists_roster():
    info = server.council_info()
    assert "Council members" in info
    assert "Chairman" in info
