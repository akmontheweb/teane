"""Regeneration anchors on the code. Always.

``test_regeneration_node`` rewrites one defective unit-test file from the
module it maps to (the 1:1 ``# @tests:`` model), with the specification as a
tiebreaker.

It used to have a second mode in which the specification led instead and the
author was told NOT to trust the code. That mode existed for the repair
loop's escape ladder — a test proved false against code that had been bent to
satisfy it — and it was switched on by a substring match on the reason text
(``"spec"``, ``"srs"``, ``"asm-"``…).

ADR-0010 step 4 removed the ladder. The callers left are the two
generation-time gates, where the code is the reference by definition: the
birth gate regenerates a unit test *because* it disagrees with
acceptance-verified code. In that setting the old trigger was a hazard, not a
feature — a failure message containing "inspect", "special" or "respect"
would have told the author to distrust the very code it was asked to
describe. The mode is gone, and these tests hold the line.
"""

from __future__ import annotations

import pathlib

import pytest

from harness import test_regeneration as tr
from harness.test_regeneration import build_regeneration_messages

SRC = (pathlib.Path(__file__).parent.parent / "harness" / "test_regeneration.py").read_text()


def _build(reason: str) -> str:
    return build_regeneration_messages(
        test_rel_path="server/tests/test_api_birthdays.py",
        test_source="OLD_TEST_BODY",
        code_module_path="server/app/api/birthdays.py",
        code_module_source="CODE_BODY",
        module_symbols=["list_birthdays"],
        unsat_reason=reason,
        failing_output="E assert 400 == 200",
        spec_tiebreaker="SRS_BODY",
    )[-1]["content"]


#: Reasons that used to flip the anchor — the last three by accident.
REASONS = [
    "NameError: name 'resolve_caller_timezone' is not defined",
    "the test asserts an unconditional 400 but ASM-009 in the SRS says otherwise",
    "the acceptance criterion in the spec says the URI has no leading +",
    "failed at birth. test_inspect_headers: assert 'x' == 'y'",
    "test_special_characters: assert 'a&b' == 'a&amp;b'",
    "with respect to ordering, assert ['b', 'a'] == ['a', 'b']",
]


class TestTheCodeLeads:
    @pytest.mark.parametrize("reason", REASONS)
    def test_the_code_comes_before_the_specification(self, reason):
        body = _build(reason)
        assert body.index("CODE_BODY") < body.index("SRS_BODY")

    @pytest.mark.parametrize("reason", REASONS)
    def test_the_specification_is_only_ever_a_tiebreaker(self, reason):
        body = _build(reason)
        assert "TIEBREAKER ONLY" in body
        assert "AUTHORITATIVE" not in body
        assert "Do not derive the expected values from the code" not in body

    def test_the_reason_still_reaches_the_author(self):
        body = _build(REASONS[3])
        assert "Why it was handed back" in body and "test_inspect_headers" in body

    def test_the_author_is_not_told_the_repair_loop_sent_it(self):
        # Repair no longer sends anything here. The framing has to fit the
        # callers that are left.
        messages = build_regeneration_messages(
            test_rel_path="t.py", test_source="x", code_module_path="m.py",
            code_module_source="CODE_BODY", module_symbols=[],
            unsat_reason="whatever", failing_output="",
        )
        text = "\n".join(str(m["content"]) for m in messages)
        assert "repair loop" not in text.lower()


class TestTheOtherModeIsGone:
    @pytest.mark.parametrize("name", [
        "spec_outranks_the_code", "reason_cites_spec_conflict",
        "_SPEC_CONFLICT_MARKERS", "_PROVEN_CONTRADICTION_REASONS",
    ])
    def test_the_trigger_is_gone(self, name):
        assert not hasattr(tr, name)
        assert name not in SRC

    def test_the_prompt_builder_has_no_switch_for_it(self):
        import inspect
        params = inspect.signature(build_regeneration_messages).parameters
        assert "spec_authoritative" not in params

    def test_the_coverage_gate_has_no_proof_exemption(self):
        # Removals used to be excused when the router's AST proof named
        # them. Nothing produces that proof any more, so nothing is excused.
        import inspect
        params = inspect.signature(tr.coverage_nonregression_ok).parameters
        assert list(params) == ["old_source", "new_source"]
        old = "def test_a():\n    assert 1\n\n\ndef test_b():\n    assert 2\n\n\ndef test_c():\n    assert 3\n"
        ok, why = tr.coverage_nonregression_ok(old, "def test_a():\n    assert 1\n")
        assert not ok and "test-function count dropped 3->1" in why
