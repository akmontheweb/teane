"""A model-to-harness signal must survive a compelled tool call.

``ef4968b`` set ``tool_choice="required"`` on repair's native-tool path to
stop the run-13 pathology: eight rounds, ``finish: length``,
``tokens_out=32768``, ``tool_calls=0``, ~123,000 characters of prose, no
patch. Compelling a tool call and asking for a prose signal are mutually
exclusive requests: the model can satisfy one.

``<<<PROMOTE_DEFERRED>>>`` is how the model overrides the diagnostic
ranking, and it lived in message TEXT. As the tool
``promote_deferred_diagnostics`` it folds back to the exact block the
existing parser reads, so compulsion and signal stop competing.

This module used to cover a second such channel, the
``declare_unsatisfiable_test`` tool. ADR-0010 step 4 removed it together
with the escape ladder it fed: repair may now edit a test directly, under
review (see ``tests/test_test_edit_review.py``).
"""

from __future__ import annotations

import json
import pathlib

import pytest

import harness.graph as g
from harness.patcher import parse_promote_deferred_blocks
from harness.tool_schemas import (
    PATCH_TOOLS,
    PROMOTE_DEFERRED_SCHEMA,
    REPAIR_SIGNAL_TOOLS,
    TOOL_CHOICE_REQUIRED,
    tool_call_to_dsl,
)


class TestPromoteDeferred:
    def _call(self, codes):
        return {
            "id": "p1",
            "name": "promote_deferred_diagnostics",
            "input": {"codes": codes},
        }

    def test_the_rendered_block_parses_back(self):
        dsl = tool_call_to_dsl(self._call(["TS2769", "TS2353"]))
        assert parse_promote_deferred_blocks(str(dsl)) == ["TS2769", "TS2353"]

    def test_a_bare_string_is_accepted(self):
        """The predictable mis-call. Dropping the signal over the model's
        choice of container would be a worse outcome than accepting it."""
        dsl = tool_call_to_dsl(self._call("F401"))
        assert parse_promote_deferred_blocks(str(dsl)) == ["F401"]

    def test_empty_codes_render_nothing(self):
        assert tool_call_to_dsl(self._call([])) is None
        assert tool_call_to_dsl(self._call(["", "  "])) is None

    def test_a_non_list_is_survivable(self):
        assert tool_call_to_dsl(self._call(42)) is None

    def test_the_marker_is_not_reported_as_stray_patch_dsl(self):
        """``_note_dsl_in_native_mode`` warns about text patch DSL on a
        tools-enabled turn. The fold emits this block by design, so it must
        already be excused."""
        assert "PROMOTE_DEFERRED" in g._NON_PATCH_DSL_MARKERS


class TestWhoIsOfferedTheTools:
    def test_repair_gets_the_signal_tool(self):
        names = {t["name"] for t in g._repair_tools_for_state({})}
        assert "promote_deferred_diagnostics" in names

    def test_patching_does_not(self):
        """Patching has no deferred-diagnostic tail to reorder, and a tool
        offered where it cannot apply is a way to skip work."""
        names = {t["name"] for t in g._patch_tools_for_state({})}
        assert "promote_deferred_diagnostics" not in names

    def test_repair_still_gets_every_patch_tool(self):
        names = {t["name"] for t in g._repair_tools_for_state({})}
        for t in PATCH_TOOLS:
            assert t["name"] in names

    def test_the_signal_set_is_exactly_the_one_prose_channel(self):
        assert REPAIR_SIGNAL_TOOLS == [PROMOTE_DEFERRED_SCHEMA]

    def test_the_declaration_tool_is_gone(self):
        # ADR-0010 step 4: there is nothing to declare. A test that is
        # wrong is corrected, by the agent that found it.
        names = {t["name"] for t in g._repair_tools_for_state({})}
        assert "declare_unsatisfiable_test" not in names
        assert tool_call_to_dsl({
            "id": "t", "name": "declare_unsatisfiable_test",
            "input": {"file_path": "tests/test_x.py", "reason": "r"},
        }) is None

    def test_repair_honours_retrieval_being_disabled(self):
        state = {"retrieval_tools_config": {"enabled": False}}
        names = {t["name"] for t in g._repair_tools_for_state(state)}
        assert "grep" not in names
        assert "promote_deferred_diagnostics" in names

    def test_the_schemas_are_closed_enough_to_be_offered(self):
        for schema in REPAIR_SIGNAL_TOOLS:
            assert schema["input_schema"]["type"] == "object"
            assert schema["input_schema"]["required"]
            assert schema["description"].strip()


class _Usage:
    cost_usd = 0.0
    input_tokens = 1
    output_tokens = 1
    cached_tokens = 0
    model = "stub"


class _Resp:
    def __init__(self, content, tool_calls):
        self.content = content
        self.tool_calls = tool_calls
        self.finish_reason = "stop"
        self.usage = _Usage()


class _GW:
    class config:
        scoped_spec_context = False

    def __init__(self, content, calls):
        self._content, self._calls = content, calls
        self.seen: dict = {}

    async def dispatch(self, **kw):
        self.seen.update(kw)
        return _Resp(self._content, list(self._calls)), kw["budget_remaining_usd"]

    def aggregate_tokens(self, t, _u, role=None):
        return t


_PROMOTE = {
    "id": "p1", "name": "promote_deferred_diagnostics",
    "input": {"codes": ["TS2769"]},
}


class TestEndToEndThroughTheFold:
    """A compelled round whose only tool call is the signal must still
    reach the parser."""

    async def _fold(self, content, calls):
        gw = _GW(content, calls)
        resp, _budget = await g._dispatch_tools_as_dsl(
            gateway=gw, messages=[{"role": "user", "content": "fix it"}],
            budget=1.0, role="repair", cache_family="f",
            tools=g._repair_tools_for_state({}), workspace="/ws", state={},
            node_label="repair_node", tool_choice=TOOL_CHOICE_REQUIRED,
        )
        return gw, resp

    @pytest.mark.asyncio
    async def test_a_forced_promotion_with_null_content_reaches_its_parser(self):
        gw, resp = await self._fold(None, [_PROMOTE])
        assert gw.seen.get("tool_choice") == TOOL_CHOICE_REQUIRED
        assert parse_promote_deferred_blocks(resp.content) == ["TS2769"]

    @pytest.mark.asyncio
    async def test_the_response_leaves_carrying_no_tool_calls(self):
        """Repair's pipeline is DSL-based; a leftover tool_use id would be
        an unanswered call on the next dispatch."""
        _gw, resp = await self._fold(None, [_PROMOTE])
        assert not resp.tool_calls

    @pytest.mark.asyncio
    async def test_a_promotion_alongside_a_patch_keeps_both(self):
        patch_call = {
            "id": "c1", "name": "create_file",
            "input": {"file_path": "a.py", "content": "x = 1\n"},
        }
        _gw, resp = await self._fold("", [patch_call, _PROMOTE])
        assert "<<<CREATE_FILE>>>" in resp.content
        assert parse_promote_deferred_blocks(resp.content) == ["TS2769"]


class TestTheShippedConfigIsUnchangedHere:
    def test_repair_still_compels(self):
        cfg = json.loads(
            (pathlib.Path(__file__).parent.parent / "config" / "config.json")
            .read_text()
        )
        assert cfg["llm_dispatch"]["repair_tool_choice"] == "required"
