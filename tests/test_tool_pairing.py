"""A history whose tool calls and tool results do not pair up must never reach a provider.

lumina 01a22ceb (2026-11-30): after a story's repair succeeded,
``apply_memory_cleanse`` compressed 103 messages to 4. It kept the last
assistant turn — which, in native tool mode, carries ``tool_use`` blocks — and
dropped the user turn holding their ``tool_result`` blocks. The next repair
dispatch therefore began ``system, user, assistant(tool_use x2), system``;
DeepSeek answered HTTP 400 "An assistant message with 'tool_calls' must be
followed by tool messages…", the gateway classified a 400 as a configuration
error, and the run ended on its first repair round.

Two layers, both pinned: the compaction no longer strands a call, and the
gateway heals any history that still does (including ones already sitting in a
checkpoint).
"""

from __future__ import annotations


from harness.gateway import _heal_tool_pairing, _normalize_messages_for_openai_tools
from harness.graph import _detach_tool_blocks, apply_memory_cleanse, apply_repair_iteration_cleanse


def _call(i: str, name="patch_file", file="a.py"):
    return {"type": "tool_use", "id": i, "name": name, "input": {"file": file}}


def _result(i: str, text="ok"):
    return {"type": "tool_result", "tool_use_id": i, "content": text}


def _wire_is_valid(messages) -> bool:
    """The provider's rule, applied to what would actually be sent."""
    wire = _normalize_messages_for_openai_tools(messages)
    for idx, m in enumerate(wire):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            need = {c["id"] for c in m["tool_calls"]}
            got = set()
            j = idx + 1
            while j < len(wire) and wire[j].get("role") == "tool":
                got.add(wire[j]["tool_call_id"])
                j += 1
            if need != got:
                return False
        if m.get("role") == "tool":
            prev = wire[idx - 1]
            if prev.get("role") not in ("assistant", "tool"):
                return False
    return True


# The exact shape the failing run sent.
DANGLING = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "plan"},
    {"role": "assistant", "content": [{"type": "text", "text": "fixing"}, _call("c1"), _call("c2")]},
    {"role": "system", "content": "[System]: Successfully resolved compilation fault"},
    {"role": "user", "content": "error summary for the repair round"},
]


class TestTheGuard:
    def test_the_real_failing_history_is_invalid_on_the_wire_until_healed(self):
        assert not _wire_is_valid(DANGLING)
        assert _wire_is_valid(_heal_tool_pairing(DANGLING))

    def test_every_unanswered_call_gets_a_result_before_the_next_turn(self):
        healed = _heal_tool_pairing(DANGLING)
        idx = next(i for i, m in enumerate(healed) if m["role"] == "assistant")
        results = healed[idx + 1]
        assert results["role"] == "user"
        assert {b["tool_use_id"] for b in results["content"]} == {"c1", "c2"}
        assert "compacted" in results["content"][0]["content"]

    def test_a_history_ending_on_an_unanswered_call_is_completed(self):
        h = _heal_tool_pairing(DANGLING[:3])
        assert h[-1]["role"] == "user" and len(h[-1]["content"]) == 2
        assert _wire_is_valid(h)

    def test_a_partly_answered_turn_gets_only_the_missing_result(self):
        msgs = [
            {"role": "assistant", "content": [_call("c1"), _call("c2")]},
            {"role": "user", "content": [_result("c1", "real")]},
        ]
        healed = _heal_tool_pairing(msgs)
        by_id = {b["tool_use_id"]: b["content"] for b in healed[1]["content"]}
        assert by_id["c1"] == "real" and "compacted" in by_id["c2"]
        assert _wire_is_valid(healed)

    def test_a_result_with_no_matching_call_is_dropped(self):
        msgs = [
            {"role": "user", "content": "go"},
            {"role": "user", "content": [_result("ghost"), {"type": "text", "text": "hi"}]},
        ]
        healed = _heal_tool_pairing(msgs)
        assert healed[1]["content"] == [{"type": "text", "text": "hi"}]

    def test_a_result_message_left_empty_is_removed(self):
        healed = _heal_tool_pairing([
            {"role": "user", "content": "go"},
            {"role": "user", "content": [_result("ghost")]},
        ])
        assert len(healed) == 1

    def test_a_well_formed_history_is_returned_untouched(self):
        ok = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": [_call("c1")]},
            {"role": "user", "content": [_result("c1")]},
            {"role": "assistant", "content": "done"},
        ]
        assert _heal_tool_pairing(ok) is ok

    def test_it_is_idempotent(self):
        once = _heal_tool_pairing(DANGLING)
        assert _heal_tool_pairing(once) == once

    def test_plain_text_histories_are_untouched(self):
        plain = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        assert _heal_tool_pairing(plain) is plain


class TestTheSource:
    def _state(self):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "plan"}]
        for n in range(20):
            msgs.append({"role": "assistant", "content": [_call(f"x{n}")]})
            msgs.append({"role": "user", "content": [_result(f"x{n}")]})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": "final"}, _call("last1"), _call("last2")]})
        msgs.append({"role": "user", "content": [_result("last1"), _result("last2")]})
        return {"messages": msgs, "modified_files": ["client/src/X.tsx"], "token_tracker": {}}

    def test_success_cleanse_no_longer_strands_the_final_turns_calls(self):
        out = apply_memory_cleanse(self._state())["messages"]
        assert len(out) == 4
        assert not any(
            isinstance(m.get("content"), list)
            and any(b.get("type") == "tool_use" for b in m["content"])
            for m in out
        )
        # And the whole history, with the next repair message appended, is valid.
        assert _wire_is_valid([*out, {"role": "user", "content": "error summary"}])

    def test_the_final_turn_is_still_on_record_as_text(self):
        out = apply_memory_cleanse(self._state())["messages"]
        final = next(m for m in out if m["role"] == "assistant")
        assert "final" in final["content"]
        assert "[tool call: patch_file on a.py]" in final["content"]

    def test_iteration_cleanse_has_the_same_guarantee(self):
        st = self._state()
        st["messages"].append({"role": "assistant", "content": [_call("z")]})
        out = apply_repair_iteration_cleanse(st)["messages"]
        assert not any(isinstance(m.get("content"), list) for m in out)
        assert _wire_is_valid([*out, {"role": "user", "content": "next"}])

    def test_reasoning_content_survives_detaching(self):
        m = {"role": "assistant", "content": [_call("c1")], "reasoning_content": "thinking"}
        assert _detach_tool_blocks(m)["reasoning_content"] == "thinking"

    def test_a_text_only_turn_is_returned_as_is(self):
        m = {"role": "assistant", "content": "just text"}
        assert _detach_tool_blocks(m) is m


class TestThroughTheGateway:
    """The provider is handed a valid history even when the caller's was not."""

    def test_dispatch_heals_before_sending(self):
        import asyncio

        from harness.gateway import (
            Gateway, GatewayConfig, LLMResponse, ModelSpec, NodeRole, TokenUsage, register_model,
        )

        seen = {}

        class Prov:
            spec = ModelSpec(
                provider="stub", model_id="p", context_window=128_000,
                input_cost_per_1m=0.5, output_cost_per_1m=1.0, api_base_url="", api_key="x",
            )
            api_key = "x"

            async def chat_completion(self, **kw):
                seen["messages"] = kw["messages"]
                return LLMResponse(content="ok", usage=TokenUsage(input_tokens=1, output_tokens=1), model="m")

            async def close(self):
                return None

        register_model("stub:pairing", Prov.spec)
        gw = Gateway(GatewayConfig(planning_primary="stub:pairing", planning_fallback="stub:pairing", max_retries=0))
        gw._providers["stub:pairing"] = Prov()  # type: ignore[index]
        asyncio.run(gw.dispatch(messages=list(DANGLING), role=NodeRole.PLANNING, budget_remaining_usd=5.0))
        assert _wire_is_valid(seen["messages"])
