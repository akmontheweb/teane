"""A model going round in search calls still ends its turn with edits.

lumina 01a23d2a, repair #1: the same ``glob`` about twenty times, the whole
navigation allowance spent, the last call discarded, nothing patched.
"""

from __future__ import annotations

import pytest

from harness import graph
from harness.gateway import LLMResponse, NodeRole, TokenUsage
from harness.retrieval_tools import RETRIEVAL_TOOL_NAMES


def _call(name, n, **args):
    return {"name": name, "id": f"c{n}", "input": args}


def _resp(calls):
    return LLMResponse(
        content="", usage=TokenUsage(), model="stub", tool_calls=list(calls),
        finish_reason="tool_calls")


EDIT = ("create_file", {"file_path": "client/index.html", "content": "<html></html>"})


class _Gateway:
    """Searches for as long as it is offered a search tool."""

    def __init__(self, pattern_for=lambda n: "client/index.html"):
        self.pattern_for = pattern_for
        self.offered: list[set[str]] = []
        self.messages: list[list] = []

    async def dispatch(self, *, messages, tools=None, **kwargs):
        names = {t["name"] for t in tools or []}
        self.offered.append(names)
        self.messages.append(list(messages))
        n = len(self.offered)
        if "glob" in names:
            return _resp([_call("glob", n, pattern=self.pattern_for(n))]), 1.0
        return _resp([_call(EDIT[0], n, **EDIT[1])]), 1.0


def _state(**dispatch):
    return {"llm_dispatch_config": dispatch}


async def _repair_turn(tmp_path, gateway, state):
    return await graph._dispatch_tools_as_dsl(
        gateway=gateway, messages=[{"role": "user", "content": "fix"}],
        budget=1.0, role=NodeRole.REPAIR, cache_family="t",
        tools=graph._patch_tools_for_state(state), workspace=str(tmp_path),
        state=state, node_label="repair_node",
    )


async def _patch_turn(tmp_path, gateway, state):
    response, _budget, _messages, _seen = await graph._patching_tool_loop(
        gateway=gateway, messages=[{"role": "user", "content": "build"}],
        budget=1.0, workspace=str(tmp_path), use_tools=True,
        tools=graph._patch_tools_for_state(state), state=state,
    )
    return response


class TestRepairTurn:
    @pytest.mark.asyncio
    async def test_repeats_end_early_in_edits(self, tmp_path):
        gateway = _Gateway()
        response, _ = await _repair_turn(
            tmp_path, gateway, _state(patching_read_file_cap=20))
        # First search, one repeat answered, the second repeat stops it.
        assert len(gateway.offered) == 4
        assert not gateway.offered[-1] & set(RETRIEVAL_TOOL_NAMES)
        assert "create_file" in gateway.offered[-1]
        assert "<<<CREATE_FILE>>>" in response.content

    @pytest.mark.asyncio
    async def test_the_repeat_is_told_so(self, tmp_path):
        gateway = _Gateway()
        await _repair_turn(tmp_path, gateway, _state())
        answered = str(gateway.messages[2][-1]["content"])
        assert "already made this exact call" in answered

    @pytest.mark.asyncio
    async def test_a_spent_allowance_still_ends_in_edits(self, tmp_path):
        gateway = _Gateway(pattern_for=lambda n: f"file{n}")
        response, _ = await _repair_turn(
            tmp_path, gateway, _state(patching_read_file_cap=3))
        assert len(gateway.offered) == 5
        assert "glob" not in gateway.offered[-1]
        assert "<<<CREATE_FILE>>>" in response.content

    @pytest.mark.asyncio
    async def test_every_stored_call_is_answered(self, tmp_path):
        # Providers reject a history with an unanswered tool_use id.
        gateway = _Gateway()
        await _repair_turn(tmp_path, gateway, _state())
        history = gateway.messages[-1]
        asked = sum(
            1 for m in history if m["role"] == "assistant"
            for b in m["content"] if b.get("type") == "tool_use")
        answered = sum(
            1 for m in history if m["role"] == "user"
            and isinstance(m["content"], list)
            for b in m["content"] if b.get("type") == "tool_result")
        assert asked == answered > 0

    @pytest.mark.asyncio
    async def test_the_limit_is_configurable(self, tmp_path):
        gateway = _Gateway()
        await _repair_turn(
            tmp_path, gateway, _state(repeated_search_turns=4))
        assert len(gateway.offered) == 6


class TestPatchingTurn:
    @pytest.mark.asyncio
    async def test_repeats_end_early_in_edits(self, tmp_path):
        gateway = _Gateway()
        response = await _patch_turn(
            tmp_path, gateway, _state(patching_read_file_cap=20))
        assert len(gateway.offered) == 4
        assert "glob" not in gateway.offered[-1]
        assert [c["name"] for c in response.tool_calls] == ["create_file"]

    @pytest.mark.asyncio
    async def test_edits_on_the_last_round_are_not_thrown_away(self, tmp_path):
        class _EditsOnTheLastRound(_Gateway):
            async def dispatch(self, *, messages, tools=None, **kwargs):
                self.offered.append({t["name"] for t in tools or []})
                n = len(self.offered)
                if n <= 2:
                    return _resp([_call("glob", n, pattern=f"p{n}")]), 1.0
                return _resp([_call(EDIT[0], n, **EDIT[1])]), 1.0

        gateway = _EditsOnTheLastRound()
        response = await _patch_turn(
            tmp_path, gateway, _state(patching_read_file_cap=2))
        assert len(gateway.offered) == 3, "no extra call replaced the edits"
        assert response.tool_calls[0]["name"] == "create_file"
