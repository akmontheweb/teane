"""The code reviewer's list is bounded, and a reply cut off is not lost.

Three of six reviews in lumina run 01a27566 repeated findings up to the output
limit, and the JSON that came of it could not be read (2026-12-16).
"""

import asyncio
import json

import pytest

from harness import graph
from harness.gateway import LLMResponse, TokenUsage


def _finding(n, line=1, file="a.py"):
    return {"file": file, "line": line, "severity": "high", "suggestion": f"fix {n}"}


class _Config:
    code_reviewer_primary = "p:m"
    max_code_review_cycles = 1
    code_review_max_findings = 3


class _Gateway:
    config = _Config()

    def __init__(self, content, finish_reason):
        self.reply, self.prompts = (content, finish_reason), []

    async def dispatch(self, *, messages, budget_remaining_usd, **_kw):
        self.prompts.append(messages)
        content, why = self.reply if len(self.prompts) == 1 else ("", "stop")
        return LLMResponse(content=content, usage=TokenUsage(), model="stub",
                           finish_reason=why), budget_remaining_usd

    def aggregate_tokens(self, tracker, _usage, role=None):
        return tracker or {}


def _review(tmp_path, monkeypatch, content, finish_reason="stop"):
    (tmp_path / "a.py").write_text("x = 1\n")
    gateway = _Gateway(content, finish_reason)
    monkeypatch.setattr(graph, "get_gateway", lambda: gateway)
    monkeypatch.setattr(graph, "get_gateway_config", lambda: _Config())
    asyncio.run(graph.code_review_node({
        "workspace_path": str(tmp_path), "modified_files": ["a.py"],
        "budget_remaining_usd": 5.0, "loop_counter": {}, "node_state": {}}))
    text = (tmp_path / "docs/CODE_REVIEW.md").read_text()
    found = json.loads(text.split("```json\n")[1].split("\n```")[0])["findings"]
    return gateway, [f["suggestion"] for f in found]


def test_the_limit_is_asked_for_and_held(tmp_path, monkeypatch):
    gateway, found = _review(
        tmp_path, monkeypatch, json.dumps({"findings": [_finding(n) for n in range(9)]}))
    assert "at most 3 of them" in gateway.prompts[0][0]["content"]
    assert found == ["fix 0", "fix 1", "fix 2"]


def test_a_repeated_finding_counts_once(tmp_path, monkeypatch):
    _, found = _review(tmp_path, monkeypatch, json.dumps(
        {"findings": [*[_finding(1, line=n) for n in range(50)], _finding(2)]}))
    assert found == ["fix 1", "fix 2"]


def test_a_cut_off_reply_keeps_what_was_complete(tmp_path, monkeypatch):
    whole = json.dumps({"findings": [_finding(1), _finding(2), _finding(3)]})
    gateway, found = _review(tmp_path, monkeypatch, whole[:-30], "length")
    assert found == ["fix 1", "fix 2"]
    # It was not sent back to be written again.
    assert not any("findings" in str(m) and "malformed" in str(m).lower()
                   for p in gateway.prompts[1:] for m in p)


@pytest.mark.parametrize("raw, value", [(7, 7), (0, 1), (500, 100), ("x", 20)])
def test_the_limit_is_configured(raw, value):
    from harness.gateway import create_gateway_from_config

    config = create_gateway_from_config({
        "node_throttle": {"code_review_max_findings": raw, "no_progress_budget_usd": 2}}).config
    assert config.code_review_max_findings == value
    assert config.no_progress_budget_usd == 2
