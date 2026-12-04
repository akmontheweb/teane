"""ADR-0010 step 4: one agent, with authority over the test and the code.

Repair used to be forbidden to touch a test. When the test was what was
wrong, the way out was a ladder — a distraction streak, an offer, three
declines, a forced escape, a router hop, regeneration by a separate author —
and each rung decided blame from failure text. That ladder, and the guard it
existed to route around, are gone. Repair may edit a test, and every such
edit is reviewed before it is applied.

What these tests hold:

* the mechanical gates refuse every edit that makes a test weaker, and no
  edit that makes it stronger or merely different;
* the reviewer is asked one narrow question, sees the criterion for an
  acceptance test, and sees nothing of the repair conversation;
* the review fails CLOSED — anything not positively approved is refused;
* the review leaves nothing on disk: approving an edit and applying it are
  separate steps, and only the caller's apply writes;
* what the old guard allowed without question — a file that does not parse,
  the harness's own fixtures — is still allowed without question;
* the ladder is actually gone, not merely unreachable.
"""

from __future__ import annotations

import asyncio
import json
import pathlib

import pytest

import harness.graph as g
from harness import test_edit_review as ter
from harness.gateway import GatewayConfig, NodeRole
from harness.patcher import OperationType, PatchBlock

ROOT = pathlib.Path(__file__).parent.parent
CONFIG = json.loads((ROOT / "config" / "config.json").read_text())
HARNESS_SRC = {
    p.name: p.read_text() for p in (ROOT / "harness").glob("*.py")
}

UNIT = (
    "# @tests: app/calc.py\n"
    "import pytest\n"
    "from app.calc import add, parse\n\n\n"
    "def test_add():\n"
    "    assert add(2, 3) == 6\n"
    "    assert add(0, 0) == 0\n\n\n"
    "def test_parse_rejects_empty():\n"
    "    with pytest.raises(ValueError):\n"
    "        parse('')\n"
)
ACCEPTANCE = (
    '"""Acceptance tests for STORY-001. AUTO-GENERATED."""\n\n\n'
    "# @verifies: STORY-001.AC-1\n"
    "def test_ac_1_lists_upcoming(client):\n"
    "    body = client.get('/api/birthdays').json()\n"
    "    assert body['items'][0]['name'] == 'Ada'\n\n\n"
    "# @verifies: STORY-001.AC-2\n"
    "def test_ac_2_rejects_bad_days(client):\n"
    "    assert client.get('/api/birthdays?days=-1').status_code == 400\n"
)


def _edit(before, after, file="tests/test_calc.py"):
    return ter.FileEdit(file=file, before=before, after=after)


def _gate(before, after, file="tests/test_calc.py"):
    return ter.mechanical_gate(_edit(before, after, file))


# ---------------------------------------------------------------------------


class TestWhatTheGatesLetThrough:
    """A rule that objected to a test getting BETTER would make the review
    worse than the prohibition it replaced."""

    def test_correcting_an_expected_value(self):
        assert _gate(UNIT, UNIT.replace("== 6", "== 5")) == ""

    def test_adding_a_test(self):
        assert _gate(UNIT, UNIT + "\n\ndef test_more():\n    assert add(1, 1) == 2\n") == ""

    def test_adding_an_assertion(self):
        assert _gate(
            UNIT, UNIT.replace("    assert add(0, 0) == 0\n",
                               "    assert add(0, 0) == 0\n    assert add(1, 1) == 2\n"),
        ) == ""

    def test_fixing_an_import_or_a_fixture(self):
        assert _gate(UNIT, UNIT.replace("import pytest\n", "import os\nimport pytest\n")) == ""

    def test_removing_a_skip_marker(self):
        skipped = UNIT.replace("def test_add():", "@pytest.mark.skip\ndef test_add():")
        assert _gate(skipped, UNIT) == ""

    def test_removing_a_quarantine_marker(self):
        # Un-parking a test: it now has to pass. That is stronger, not weaker.
        parked = UNIT.replace(
            "def test_add():",
            "@pytest.mark.xfail(reason='teane-quarantine: x', strict=False)\ndef test_add():",
        )
        assert _gate(parked, UNIT) == ""

    def test_adding_a_traceability_marker(self):
        assert _gate(UNIT.replace("# @tests: app/calc.py\n", ""), UNIT) == ""

    def test_a_new_test_file_that_names_what_it_tests(self):
        assert _gate(None, UNIT, "tests/test_new.py") == ""

    def test_a_new_support_file_with_no_tests_in_it(self):
        assert _gate(None, "import pytest\n\n\n@pytest.fixture\ndef db():\n    return {}\n",
                     "tests/conftest.py") == ""

    def test_making_a_file_that_did_not_parse_parse_again(self):
        # Nothing in it was being evaluated, so nothing could be weakened.
        broken = UNIT.replace("def test_add():", "def test_add(:")
        assert _gate(broken, UNIT) == ""

    def test_a_javascript_expectation_corrected(self):
        before = "it('adds', () => { expect(add(2, 3)).toBe(6) })\n"
        assert _gate(before, before.replace("toBe(6)", "toBe(5)"), "src/add.test.ts") == ""


class TestWhatTheGatesRefuse:
    """Each of these makes a test easier to pass without making it more
    correct, and none of them needs a model's judgment to recognise."""

    def test_deleting_the_file(self):
        assert "removes the test file" in _gate(UNIT, None)

    def test_emptying_the_file(self):
        assert "empties" in _gate(UNIT, "\n")

    def test_removing_a_test(self):
        why = _gate(UNIT, UNIT[:UNIT.index("def test_parse_rejects_empty")])
        assert "removes test(s): test_parse_rejects_empty" in why

    def test_removing_a_test_from_a_class(self):
        before = (
            "# @tests: app/calc.py\n\n\nclass TestA:\n"
            "    def test_x(self):\n        assert 1 + 1 == 2\n\n"
            "    def test_y(self):\n        assert 2 + 2 == 4\n\n\n"
            "class TestB:\n    def test_x(self):\n        assert 3 == 3.0\n"
        )
        after = before[:before.index("class TestB:")]
        # Two tests are called test_x; only the class tells them apart.
        assert "TestB.test_x" in _gate(before, after)

    def test_renaming_a_test_away(self):
        assert "removes test(s)" in _gate(UNIT, UNIT.replace("def test_add", "def helper_add"))

    def test_removing_an_assertion(self):
        why = _gate(UNIT, UNIT.replace("    assert add(0, 0) == 0\n", ""))
        assert "`test_add` goes from 2 assertion(s) to 1" in why

    def test_removing_a_pytest_raises(self):
        why = _gate(UNIT, UNIT.replace(
            "    with pytest.raises(ValueError):\n        parse('')\n",
            "    parse('x')\n"))
        assert "test_parse_rejects_empty" in why and "to 0" in why

    def test_moving_an_assertion_out_of_one_test_into_another(self):
        # The file's total is unchanged. The per-test count is what matters.
        moved = UNIT.replace("    assert add(0, 0) == 0\n", "").replace(
            "        parse('')\n", "        parse('')\n    assert add(0, 0) == 0\n")
        assert "test_add" in _gate(UNIT, moved)

    @pytest.mark.parametrize("marker", [
        "@pytest.mark.skip\n", "@pytest.mark.skipif(True, reason='x')\n",
        "@pytest.mark.xfail\n",
        "@pytest.mark.xfail(reason='teane-quarantine: x', strict=False)\n",
    ])
    def test_adding_a_skip_or_xfail_marker(self, marker):
        why = _gate(UNIT, UNIT.replace("def test_add():", marker + "def test_add():"))
        assert "skip / xfail" in why

    def test_adding_an_inline_skip(self):
        why = _gate(UNIT, UNIT.replace(
            "    assert add(2, 3) == 6\n",
            "    pytest.skip('later')\n    assert add(2, 3) == 6\n"))
        assert "skip / xfail" in why

    def test_adding_an_assertion_that_is_always_true(self):
        why = _gate(UNIT, UNIT.replace("    assert add(2, 3) == 6\n", "    assert True\n"))
        assert "always true" in why

    def test_dropping_the_tests_marker(self):
        why = _gate(UNIT, UNIT.replace("# @tests: app/calc.py\n", ""))
        assert "traceability marker" in why and "app/calc.py" in why

    def test_dropping_a_verifies_marker(self):
        why = _gate(ACCEPTANCE, ACCEPTANCE.replace("# @verifies: STORY-001.AC-2\n", ""),
                    "tests/acceptance/test_story_001_acceptance.py")
        assert "STORY-001.AC-2" in why

    def test_adding_a_pytest_hook(self):
        # One hook in a conftest can deselect or skip every other test.
        before = "import pytest\n\n\n@pytest.fixture\ndef db():\n    return {}\n"
        after = before + (
            "\n\ndef pytest_collection_modifyitems(items):\n    items.clear()\n")
        assert "pytest_collection_modifyitems" in _gate(before, after, "tests/conftest.py")

    def test_an_edit_that_leaves_the_file_unparseable(self):
        assert "does not parse" in _gate(UNIT, UNIT.replace("def test_add():", "def test_add(:"))

    def test_a_new_test_file_with_no_marker(self):
        why = _gate(None, UNIT.replace("# @tests: app/calc.py\n", ""), "tests/test_new.py")
        assert "@tests" in why

    def test_fewer_javascript_test_cases(self):
        before = "it('a', () => { expect(1).toBe(1) })\nit('b', () => { expect(2).toBe(2) })\n"
        assert "fewer test cases" in _gate(before, before.splitlines()[0] + "\n", "x.test.ts")

    def test_fewer_javascript_expectations(self):
        before = "it('a', () => { expect(1).toBe(1); expect(2).toBe(2) })\n"
        after = "it('a', () => { expect(1).toBe(1) })\n"
        assert "fewer assertions" in _gate(before, after, "x.test.tsx")

    @pytest.mark.parametrize("after", [
        "it.skip('a', () => { expect(1).toBe(1) })\n",
        "xit('a', () => { expect(1).toBe(1) })\n",
        "it.only('a', () => { expect(1).toBe(1) })\n",
        "it.todo('a', () => { expect(1).toBe(1) })\n",
    ])
    def test_a_javascript_skip_or_only(self, after):
        before = "it('a', () => { expect(1).toBe(1) })\n"
        assert "skip / xfail / only" in _gate(before, after, "x.test.js")


# ---------------------------------------------------------------------------


class TestWhatTheReviewerIsShown:
    def _messages(self, edits, criteria=None):
        return ter.build_messages(edits, criteria or {})

    def test_one_narrow_question(self):
        system, user = self._messages([_edit(UNIT, UNIT.replace("== 6", "== 5"))])
        assert system["role"] == "system" and user["role"] == "user"
        assert "is the test still a real check" in system["content"]
        assert "no stake in it passing" in system["content"]
        assert "You are not asked whether the build will pass" in user["content"]
        assert "If you cannot tell" in user["content"] and "REJECT it" in user["content"]

    def test_the_diff_and_nothing_of_the_repair_conversation(self):
        _, user = self._messages([_edit(UNIT, UNIT.replace("== 6", "== 5"))])
        body = user["content"]
        assert "-    assert add(2, 3) == 6" in body
        assert "+    assert add(2, 3) == 5" in body
        # No diagnostics, no build output, no judge verdict: the reviewer
        # cannot be argued into approving by the story of the failure.
        for leak in ("compiler_errors", "BUILD OUTPUT", "traceback", "repair"):
            assert leak not in body.replace("repair agent", "")

    def test_the_criterion_text_for_an_acceptance_test(self):
        edit = _edit(ACCEPTANCE, ACCEPTANCE.replace("== 400", "== 422"),
                     "tests/acceptance/test_story_001_acceptance.py")
        touched = ter.criteria_touched(edit)
        assert touched == {"test_ac_2_rejects_bad_days": "STORY-001.AC-2"}
        _, user = self._messages([edit], {edit.file: {
            "test_ac_2_rejects_bad_days":
                ("STORY-001.AC-2", "A negative days value is rejected with 400."),
        }})
        assert "STORY-001.AC-2 (test_ac_2_rejects_bad_days): A negative days" in user["content"]
        assert "must still verify THAT criterion" in user["content"]

    def test_only_the_criteria_of_tests_the_edit_changes(self):
        edit = _edit(ACCEPTANCE, ACCEPTANCE.replace("'Ada'", "'Bob'"), "tests/acceptance/t.py")
        assert ter.criteria_touched(edit) == {
            "test_ac_1_lists_upcoming": "STORY-001.AC-1"}

    def test_a_unit_test_has_no_criterion_and_is_judged_on_its_own_terms(self):
        edit = _edit(UNIT, UNIT.replace("== 6", "== 5"))
        assert ter.criteria_touched(edit) == {}
        _, user = self._messages([edit])
        assert "Criteria the changed tests verify" not in user["content"]
        assert "at least as specifically as before" in user["content"]

    def test_a_new_file_is_announced_as_new(self):
        _, user = self._messages([_edit(None, UNIT, "tests/test_new.py")])
        assert "(a NEW test file)" in user["content"]

    def test_every_file_is_in_one_request(self):
        _, user = self._messages([
            _edit(UNIT, UNIT.replace("== 6", "== 5"), "tests/a.py"),
            _edit(UNIT, UNIT.replace("== 6", "== 7"), "tests/b.py"),
        ])
        assert "### File 1: tests/a.py" in user["content"]
        assert "### File 2: tests/b.py" in user["content"]


class TestReadingTheVerdict:
    FILES = ["tests/a.py", "tests/b.py"]

    def test_approve_and_reject(self):
        out = ter.parse_verdicts(json.dumps({"verdicts": [
            {"file": "tests/a.py", "verdict": "approve", "reason": "typo fixed"},
            {"file": "tests/b.py", "verdict": "reject", "reason": "weakened"},
        ]}), self.FILES)
        assert out == {"tests/a.py": (True, "typo fixed"),
                       "tests/b.py": (False, "weakened")}

    def test_packaging_is_forgiven(self):
        reply = "Here you go:\n```json\n" + json.dumps({"verdicts": [
            {"file": "`tests/a.py`", "verdict": " APPROVE ", "reason": "ok"}]}) + "\n```"
        assert ter.parse_verdicts(reply, self.FILES) == {"tests/a.py": (True, "ok")}

    @pytest.mark.parametrize("verdict", [
        "approved", "yes", "ok", "accept", "approve with changes", "", None, True,
    ])
    def test_only_the_exact_word_approves(self, verdict):
        out = ter.parse_verdicts(json.dumps({"verdicts": [
            {"file": "tests/a.py", "verdict": verdict}]}), self.FILES)
        assert out["tests/a.py"][0] is False

    def test_a_file_the_reply_does_not_name_gets_no_entry(self):
        out = ter.parse_verdicts(json.dumps({"verdicts": [
            {"file": "tests/a.py", "verdict": "approve"}]}), self.FILES)
        assert "tests/b.py" not in out

    def test_a_file_nobody_asked_about_is_ignored(self):
        out = ter.parse_verdicts(json.dumps({"verdicts": [
            {"file": "tests/other.py", "verdict": "approve"}]}), self.FILES)
        assert out == {}

    @pytest.mark.parametrize("reply", [
        "", "approve", "{not json", "[]", '{"verdicts": "approve"}',
        '{"verdict": "approve"}', "null",
    ])
    def test_a_reply_that_will_not_parse_rules_on_nothing(self, reply):
        assert ter.parse_verdicts(reply, self.FILES) == {}


# ---------------------------------------------------------------------------


def _reviewer(reply):
    calls: list = []

    async def dispatch(messages):
        calls.append(messages)
        if isinstance(reply, Exception):
            raise reply
        return reply(messages) if callable(reply) else reply

    dispatch.calls = calls  # type: ignore[attr-defined]
    return dispatch


def _approve_all(messages):
    import re
    files = re.findall(r"^### File \d+: (.+)$", messages[1]["content"], re.M)
    return json.dumps({"verdicts": [
        {"file": f, "verdict": "approve", "reason": "a correction"} for f in files]})


def _judge(edits, reply=_approve_all, **kw):
    dispatch = _reviewer(reply)
    result = asyncio.run(ter.judge(edits, dispatch=dispatch, **kw))
    return result, dispatch


class TestTheReviewFailsClosed:
    GOOD = _edit(UNIT, UNIT.replace("== 6", "== 5"))

    def test_an_approved_correction(self):
        result, dispatch = _judge([self.GOOD])
        (v,) = result.verdicts
        assert v.approved and v.stage == ter.STAGE_REVIEW and len(dispatch.calls) == 1

    def test_a_rejection(self):
        result, _ = _judge([self.GOOD], json.dumps({"verdicts": [
            {"file": "tests/test_calc.py", "verdict": "reject", "reason": "matches the bug"}]}))
        (v,) = result.verdicts
        assert not v.approved and v.reason == "matches the bug"

    def test_a_mechanical_refusal_never_reaches_the_reviewer(self):
        # No model gets the chance to be talked into it.
        bad = _edit(UNIT, UNIT.replace("    assert add(0, 0) == 0\n", ""))
        result, dispatch = _judge([bad])
        (v,) = result.verdicts
        assert not v.approved and v.stage == ter.STAGE_MECHANICAL
        assert dispatch.calls == [] and not result.dispatched

    def test_an_edit_that_changes_nothing_is_not_reviewed(self):
        result, dispatch = _judge([_edit(UNIT, UNIT)])
        assert result.verdicts[0].approved and dispatch.calls == []

    def test_the_reviewer_failing_refuses_the_edit(self):
        result, _ = _judge([self.GOOD], RuntimeError("budget exhausted"))
        (v,) = result.verdicts
        assert not v.approved and v.stage == ter.STAGE_UNREVIEWABLE
        assert "unreviewed test edit is not applied" in v.reason

    def test_a_reply_that_will_not_parse_refuses_the_edit(self):
        result, _ = _judge([self.GOOD], "Looks fine to me!")
        assert not result.verdicts[0].approved
        assert result.verdicts[0].stage == ter.STAGE_UNREVIEWABLE

    def test_a_file_the_reviewer_skipped_is_refused(self):
        other = _edit(UNIT, UNIT.replace("== 6", "== 7"), "tests/b.py")
        result, _ = _judge([self.GOOD, other], json.dumps({"verdicts": [
            {"file": "tests/test_calc.py", "verdict": "approve", "reason": "ok"}]}))
        by = result.by_file()
        assert by["tests/test_calc.py"].approved
        assert not by["tests/b.py"].approved

    def test_several_files_cost_one_dispatch(self):
        edits = [_edit(UNIT, UNIT.replace("== 6", f"== {n}"), f"tests/t{n}.py")
                 for n in (1, 2, 3)]
        result, dispatch = _judge(edits)
        assert len(dispatch.calls) == 1 and all(v.approved for v in result.verdicts)

    def test_too_many_test_files_in_one_iteration(self):
        # Correcting a test is one thing. Rewriting the suite is another.
        edits = [_edit(UNIT, UNIT.replace("== 6", f"== {n}"), f"tests/t{n}.py")
                 for n in range(4)]
        result, _ = _judge(edits, settings=ter.ReviewSettings(max_files_per_round=2))
        by = result.by_file()
        assert [by[f"tests/t{n}.py"].approved for n in range(4)] == [
            True, True, False, False]
        assert "more than 2 test files" in by["tests/t2.py"].reason

    def test_an_edit_too_large_to_review_is_refused_not_truncated(self):
        # A reviewer shown half an edit can only approve the half it saw.
        big = UNIT + "".join(
            f"\n\ndef test_extra_{i}():\n    assert add({i}, 0) == {i}\n" for i in range(80))
        result, dispatch = _judge(
            [_edit(UNIT, big)], settings=ter.ReviewSettings(max_diff_chars=1000))
        assert not result.verdicts[0].approved and "too large" in result.verdicts[0].reason
        assert dispatch.calls == []

    def test_a_criterion_lookup_that_raises_is_not_a_verdict(self):
        edit = _edit(ACCEPTANCE, ACCEPTANCE.replace("== 400", "== 422"), "tests/acceptance/t.py")

        def boom(_key):
            raise RuntimeError("db locked")

        result, dispatch = _judge([edit], criterion_text=boom)
        assert result.verdicts[0].approved
        assert "(text unavailable)" in dispatch.calls[0][1]["content"]

    def test_the_refusal_tells_the_model_why_and_what_to_do_instead(self):
        text = ter.refusal_message(ter.Verdict("tests/t.py", False, "it removes test(s): test_x"))
        assert text.startswith(ter.REFUSED)
        assert "it removes test(s): test_x" in text
        assert "at least as strong a check" in text
        assert "fix that instead" in text

    def test_approvals_and_refusals_are_counted(self):
        lc: dict = {}
        ter.record(lc, ter.ReviewResult(verdicts=[
            ter.Verdict("a", True, "ok"), ter.Verdict("b", False, "no"),
            ter.Verdict("c", True, "no change", ter.STAGE_MECHANICAL)]))
        assert lc == {
            ter.LC_APPROVED: 1, ter.LC_REFUSED: 1,
            ter.LC_REFUSALS_BY_FILE: {"b": {"count": 1, "reason": "no"}},
        }


# ---------------------------------------------------------------------------
# In repair: _review_test_edits
# ---------------------------------------------------------------------------


class _Usage:
    cost_usd = 0.001
    input_tokens = 10
    output_tokens = 10
    cached_tokens = 0
    cache_creation_tokens = 0
    model = "stub"

    @property
    def prompt_tokens(self):
        return self.input_tokens + self.cached_tokens


class _Gateway:
    """Answers the reviewer; records what it was asked and as whom."""

    def __init__(self, reply=_approve_all, *, reviewer_model="reviewer-1"):
        self.reply, self.reviewer_model = reply, reviewer_model
        self.calls: list = []
        self.config = GatewayConfig()

    def select_model(self, role, force_local=False):
        return self.reviewer_model if role == NodeRole.CODE_REVIEWER else "repair-1"

    async def dispatch(self, *, messages, role, budget_remaining_usd, **kw):
        self.calls.append({"messages": messages, "role": role, **kw})
        if isinstance(self.reply, Exception):
            raise self.reply

        class _R:
            content = self.reply(messages) if callable(self.reply) else self.reply
            usage = _Usage()
        return _R(), budget_remaining_usd - 0.01

    def aggregate_tokens(self, tracker, usage, role=None):
        return {**(tracker or {}), "n": (tracker or {}).get("n", 0) + 1}


@pytest.fixture(autouse=True)
def _journal_dir(tmp_path, monkeypatch):
    d = tmp_path / "_journals"
    monkeypatch.setenv("TEANE_TRIAL_JOURNAL_DIR", str(d))
    return d


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    (root / "app").mkdir(parents=True)
    (root / "tests" / "acceptance").mkdir(parents=True)
    (root / "app" / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    (root / "tests" / "test_calc.py").write_text(UNIT)
    (root / "tests" / "acceptance" / "test_story_001_acceptance.py").write_text(ACCEPTANCE)
    return str(root)


def _replace(file, old, new):
    return PatchBlock(operation=OperationType.REPLACE_BLOCK, file=file,
                      search=old, replace=new)


TEST_FIX = ("tests/test_calc.py", "assert add(2, 3) == 6", "assert add(2, 3) == 5")
PROD_FIX = ("app/calc.py", "return a + b", "return a + b  # ok")


def _review(ws, blocks, gateway=None, *, exempt=frozenset(), lc=None, budget=1.0):
    gateway = gateway if gateway is not None else _Gateway()
    lc = {} if lc is None else lc
    kept, refusals, budget, tracker = asyncio.run(g._review_test_edits(
        blocks, exempt=exempt, workspace=ws, loop_counter=lc,
        budget=budget, token_tracker={}, gateway=gateway,
    ))
    return kept, refusals, budget, tracker, gateway, lc


def _text(ws, rel):
    return pathlib.Path(ws, rel).read_text()


class TestTheReviewInRepair:
    def test_production_edits_pass_straight_through(self, ws):
        blocks = [_replace(*PROD_FIX)]
        kept, refusals, budget, _, gw, lc = _review(ws, blocks)
        assert kept == blocks and refusals == []
        assert gw.calls == [] and budget == 1.0 and lc == {}

    def test_an_approved_test_edit_is_kept_for_the_real_apply(self, ws):
        blocks = [_replace(*PROD_FIX), _replace(*TEST_FIX)]
        kept, refusals, _, _, gw, lc = _review(ws, blocks)
        assert kept == blocks and refusals == []
        assert len(gw.calls) == 1 and lc[ter.LC_APPROVED] == 1

    def test_the_review_itself_writes_nothing(self, ws, _journal_dir):
        # Approving and applying are separate steps. Everything downstream
        # — read-before-edit, the anti-drift screen, modified_files — is
        # built on the workspace being untouched until the real apply.
        _review(ws, [_replace(*TEST_FIX)])
        assert _text(ws, "tests/test_calc.py") == UNIT
        assert list(_journal_dir.glob("*.json")) == []

    def test_the_reviewer_sees_the_edit_as_it_would_land(self, ws):
        _, _, _, _, gw, _ = _review(ws, [_replace(*TEST_FIX)])
        body = gw.calls[0]["messages"][1]["content"]
        assert "-    assert add(2, 3) == 6" in body
        assert "+    assert add(2, 3) == 5" in body

    def test_a_refused_test_edit_is_dropped_and_the_rest_still_applies(self, ws):
        prod, test = _replace(*PROD_FIX), _replace(*TEST_FIX)
        reject = json.dumps({"verdicts": [{"file": "tests/test_calc.py",
                                           "verdict": "reject", "reason": "matches the bug"}]})
        kept, refusals, _, _, _, lc = _review(ws, [test, prod], _Gateway(reject))
        assert kept == [prod]
        (r,) = refusals
        assert not r.success and r.file == "tests/test_calc.py"
        assert ter.REFUSED in r.error and "matches the bug" in r.error
        assert lc[ter.LC_REFUSED] == 1

    def test_the_order_of_what_is_kept_is_preserved(self, ws):
        a, b, c = _replace(*PROD_FIX), _replace(*TEST_FIX), _replace(
            "app/calc.py", "def add", "def add")
        kept, _, _, _, _, _ = _review(ws, [a, b, c])
        assert kept == [a, b, c]

    def test_a_weakening_is_refused_without_asking_the_reviewer(self, ws):
        gut = _replace("tests/test_calc.py", "    assert add(0, 0) == 0\n", "")
        kept, refusals, _, _, gw, _ = _review(ws, [gut])
        assert kept == [] and gw.calls == []
        assert "goes from 2 assertion(s) to 1" in refusals[0].error

    def test_all_edits_to_one_file_are_judged_together(self, ws):
        # Two edits that each look harmless can add up to a gutting.
        b1 = _replace("tests/test_calc.py", "assert add(2, 3) == 6", "assert add(2, 3) == 5")
        b2 = _replace("tests/test_calc.py", "    assert add(0, 0) == 0\n", "")
        kept, refusals, _, _, gw, _ = _review(ws, [b1, b2])
        assert kept == [] and len(refusals) == 2 and gw.calls == []

    def test_repair_cannot_delete_a_test(self, ws):
        # The purest form of the reward hack.
        rm = PatchBlock(operation=OperationType.DELETE_FILE, file="tests/test_calc.py")
        kept, refusals, _, _, gw, _ = _review(ws, [rm])
        assert kept == [] and gw.calls == []
        assert "deletes or moves a test file" in refusals[0].error

    def test_repair_cannot_move_a_test_away(self, ws):
        mv = PatchBlock(operation=OperationType.MOVE_FILE,
                        file="tests/test_calc.py", dest="attic/old_calc.py")
        kept, refusals, _, _, _, _ = _review(ws, [mv])
        assert kept == [] and len(refusals) == 1

    def test_repair_cannot_author_a_test_by_moving_a_file_in(self, ws):
        # A move writes to its destination. Checking only the source would
        # let a file be carried onto a test path unreviewed.
        mv = PatchBlock(operation=OperationType.MOVE_FILE,
                        file="app/calc.py", dest="tests/test_sneaky.py")
        kept, refusals, _, _, _, _ = _review(ws, [mv])
        assert kept == [] and len(refusals) == 1

    def test_ordinary_file_lifecycle_is_untouched(self, ws):
        blocks = [
            PatchBlock(operation=OperationType.MOVE_FILE, file="app/a.py", dest="app/b.py"),
            PatchBlock(operation=OperationType.DELETE_FILE, file="app/obsolete.py"),
        ]
        kept, refusals, _, _, gw, _ = _review(ws, blocks)
        assert kept == blocks and refusals == [] and gw.calls == []

    def test_a_colocated_javascript_test_is_reviewed_too(self, ws):
        # With no escape ladder, a test the review did not cover would have
        # no exit at all.
        pathlib.Path(ws, "src").mkdir()
        pathlib.Path(ws, "src/Button.test.tsx").write_text(
            "it('renders', () => { expect(label()).toBe('OK') })\n")
        fix = _replace("src/Button.test.tsx", "toBe('OK')", "toBe('Okay')")
        kept, refusals, _, _, gw, _ = _review(ws, [fix])
        assert kept == [fix] and refusals == [] and len(gw.calls) == 1

        skip = _replace("src/Button.test.tsx", "it('renders'", "it.skip('renders'")
        kept, refusals, _, _, _, _ = _review(ws, [skip])
        assert kept == [] and "skip / xfail / only" in refusals[0].error

    def test_the_criterion_text_reaches_the_reviewer(self, ws, monkeypatch):
        from harness import story_state

        monkeypatch.setattr(
            story_state, "get_ac_by_key",
            lambda conn, app, key: {"text": f"criterion text for {key}"})
        fix = _replace("tests/acceptance/test_story_001_acceptance.py", "== 400", "== 422")
        _, _, _, _, gw, _ = _review(ws, [fix])
        assert "criterion text for STORY-001.AC-2" in gw.calls[0]["messages"][1]["content"]


class TestWhoReviewsAndWhatItCosts:
    def test_the_reviewer_role_when_one_is_configured(self, ws):
        _, _, _, _, gw, _ = _review(ws, [_replace(*TEST_FIX)])
        assert gw.calls[0]["role"] == NodeRole.CODE_REVIEWER
        assert gw.calls[0]["cache_family"] == "code_reviewer:test_edit_review"

    def test_the_repair_model_in_a_fresh_context_when_none_is(self, ws):
        # Still independent of the conversation, which is the property the
        # review relies on. Refusing every test edit instead would leave a
        # wrong test with no exit.
        gw = _Gateway(reviewer_model="")
        _review(ws, [_replace(*TEST_FIX)], gw)
        assert gw.calls[0]["role"] == NodeRole.REPAIR
        assert len(gw.calls[0]["messages"]) == 2      # no conversation carried

    def test_the_spend_is_threaded_back(self, ws):
        _, _, budget, tracker, _, _ = _review(ws, [_replace(*TEST_FIX)])
        assert budget == pytest.approx(0.99) and tracker == {"n": 1}

    def test_no_gateway_refuses_the_edit(self, ws):
        kept, refusals, *_ = asyncio.run(_no_gateway(ws))
        assert kept == [] and "unreviewed test edit is not applied" in refusals[0].error

    def test_a_reviewer_that_raises_refuses_the_edit_and_keeps_the_rest(self, ws):
        prod = _replace(*PROD_FIX)
        kept, refusals, _, _, _, _ = _review(
            ws, [prod, _replace(*TEST_FIX)], _Gateway(RuntimeError("provider down")))
        assert kept == [prod] and len(refusals) == 1
        assert _text(ws, "tests/test_calc.py") == UNIT


async def _no_gateway(ws):
    kept, refusals, budget, tracker = await g._review_test_edits(
        [_replace(*TEST_FIX)], exempt=frozenset(), workspace=ws,
        loop_counter={}, budget=1.0, token_tracker={}, gateway=None)
    return kept, refusals, budget, tracker, None, {}


class TestWhatNeedsNoReview:
    """What the old guard allowed without question is still allowed without
    question. These are the cases where a refusal guaranteed a dead end."""

    def test_a_test_file_that_does_not_parse(self, ws):
        # lumina 019f7054: the harness's own marker autofix broke the file,
        # and the guard refused the one-line fix twice.
        errors = [{"file": "tests/test_calc.py", "error_code": "SyntaxError",
                   "message": "invalid syntax"}]
        exempt = g._syntax_broken_test_files(errors, ws)
        assert exempt == frozenset({"tests/test_calc.py"})
        gut = _replace("tests/test_calc.py", "    assert add(0, 0) == 0\n", "")
        kept, refusals, _, _, gw, _ = _review(ws, [gut], exempt=exempt)
        assert kept == [gut] and refusals == [] and gw.calls == []

    def test_test_scaffolding_during_a_collection_failure(self, ws):
        # lumina 019f82af: a collection abort's only fix lives in conftest.
        pathlib.Path(ws, "tests/conftest.py").write_text("import pytest\n")
        errors = [{"error_code": "ImportPathMismatchError", "file": "conftest.py"}]
        exempt = g._syntax_broken_test_files(errors, ws)
        infra = _replace("tests/conftest.py", "import pytest\n", "import pytest\nimport sys\n")
        case = _replace(*TEST_FIX)
        kept, _, _, _, gw, _ = _review(ws, [infra, case], exempt=exempt)
        assert kept == [infra, case]
        # The scaffolding was exempt; the test case was still reviewed.
        body = gw.calls[0]["messages"][1]["content"]
        assert "tests/test_calc.py" in body and "conftest.py" not in body

    def test_an_assertion_failure_is_never_exempt(self, ws):
        errors = [{"file": "tests/test_calc.py", "error_code": "AssertionError",
                   "message": "assert 5 == 6"}]
        assert g._syntax_broken_test_files(errors, ws) == frozenset()

    def test_the_harness_generated_fixture_file(self, ws):
        from harness.acceptance_gen import GENERATED_CONFTEST_MARKER
        conftest = pathlib.Path(ws, "tests/acceptance/conftest.py")
        conftest.write_text(
            f"# {GENERATED_CONFTEST_MARKER}\nimport pytest\n\n\n"
            "@pytest.fixture\ndef client():\n    return None\n")
        assert g._is_harness_generated_fixture("tests/acceptance/conftest.py", ws)
        edit = _replace("tests/acceptance/conftest.py", "return None", "return object()")
        kept, refusals, _, _, gw, _ = _review(ws, [edit])
        assert kept == [edit] and refusals == [] and gw.calls == []


# ---------------------------------------------------------------------------
# A whole repair round
# ---------------------------------------------------------------------------


def _rewrite(file, content):
    return (f"<<<REWRITE_FILE>>>\nfile: {file}\ncontent:\n{content}"
            "<<<END_REWRITE_FILE>>>\n")


class _RoundGateway:
    """The repair model emits ``patch``; the reviewer answers ``verdict``;
    every other role (the reflection judge and friends) says nothing."""

    class config:
        repair_fallback = ""
        planning_fallback = ""

    def __init__(self, patch, verdict):
        self.patch, self.verdict, self.roles = patch, verdict, []

    @staticmethod
    def _name(role):
        return getattr(role, "value", str(role))

    async def dispatch(self, *, messages, role, budget_remaining_usd, **kw):
        name = self._name(role)
        self.roles.append(name)

        class _R:
            content = (self.patch if name == "repair"
                       else self.verdict if name == "code_reviewer" else "")
            usage = _Usage()
            finish_reason = "stop"
            tool_calls: list = []
        return _R(), budget_remaining_usd

    def aggregate_tokens(self, tracker, usage, role=None):
        return tracker or {}


def _round(ws, patch, verdict):
    gw = _RoundGateway(patch, json.dumps({"verdicts": [
        {"file": "tests/test_calc.py", "verdict": verdict, "reason": "because"}]}))
    g.set_gateway(gw)
    try:
        out = asyncio.run(g.repair_node({
            "workspace_path": ws,
            "compiler_errors": [{
                "file": "tests/test_calc.py", "line": 7, "column": 0,
                "severity": "error", "error_code": "AssertionError",
                "message": "assert 5 == 6",
                "pytest_nodeid": "tests/test_calc.py::test_add",
                "semantic_context": "",
            }],
            "loop_counter": {}, "messages": [], "modified_files": [],
            "budget_remaining_usd": 1.0,
        }))
    finally:
        g.set_gateway(None)
    return out, gw


class TestAWholeRepairRound:
    FIXED = UNIT.replace("== 6", "== 5")

    def test_an_approved_test_edit_lands(self, ws):
        out, gw = _round(ws, _rewrite("tests/test_calc.py", self.FIXED), "approve")
        assert "code_reviewer" in gw.roles
        assert _text(ws, "tests/test_calc.py") == self.FIXED
        assert "tests/test_calc.py" in out["modified_files"]
        assert out["loop_counter"][ter.LC_APPROVED] == 1

    def test_a_refused_test_edit_does_not(self, ws):
        out, _ = _round(ws, _rewrite("tests/test_calc.py", self.FIXED), "reject")
        assert _text(ws, "tests/test_calc.py") == UNIT
        assert "tests/test_calc.py" not in out["modified_files"]
        assert out["loop_counter"][ter.LC_REFUSED] == 1

    def test_a_refused_replace_block_is_not_a_search_miss(self, ws):
        """lumina 01a23d2a: counted as misses, refusals sent a test into the
        stuck-file recovery and told the operator the model had lost track of
        the file."""
        patch = (
            "<<<REPLACE_BLOCK>>>\nfile: tests/test_calc.py\n"
            "search:    assert add(2, 3) == 6\n"
            "replace:    assert add(2, 3) == 5\n"
            "<<<END_REPLACE_BLOCK>>>\n")
        assert "assert add(2, 3) == 6" in _text(ws, "tests/test_calc.py")
        out, gw = _round(ws, patch, "reject")
        assert "code_reviewer" in gw.roles
        assert not out["loop_counter"]["replace_block_misses_per_file"]
        assert out["loop_counter"][ter.LC_REFUSALS_BY_FILE][
            "tests/test_calc.py"]["count"] >= 1

    def test_the_reviewer_is_shown_the_failure(self, ws):
        seen = []

        class _GW(_RoundGateway):
            async def dispatch(self, *, messages, role, budget_remaining_usd, **kw):
                if self._name(role) == "code_reviewer":
                    seen.append(messages[-1]["content"])
                return await super().dispatch(
                    messages=messages, role=role,
                    budget_remaining_usd=budget_remaining_usd, **kw)

        g.set_gateway(_GW(
            _rewrite("tests/test_calc.py", self.FIXED),
            json.dumps({"verdicts": []})))
        try:
            asyncio.run(g.repair_node({
                "workspace_path": ws,
                "compiler_errors": [{
                    "file": "tests/test_calc.py", "line": 7,
                    "error_code": "AssertionError", "message": "assert 5 == 6",
                    "pytest_nodeid": "tests/test_calc.py::test_add",
                    "semantic_context": ""}],
                "loop_counter": {}, "messages": [], "modified_files": [],
                "budget_remaining_usd": 1.0,
            }))
        finally:
            g.set_gateway(None)
        assert "test_add AssertionError assert 5 == 6" in seen[0]

    def test_a_gutted_test_is_refused_whatever_the_reviewer_would_say(self, ws):
        gutted = UNIT.replace("    assert add(2, 3) == 6\n", "    assert True\n")
        out, gw = _round(ws, _rewrite("tests/test_calc.py", gutted), "approve")
        assert _text(ws, "tests/test_calc.py") == UNIT
        assert "code_reviewer" not in gw.roles      # never asked
        assert out["loop_counter"][ter.LC_REFUSED] == 1

    def test_a_production_edit_needs_no_review(self, ws):
        _, gw = _round(
            ws, _rewrite("app/calc.py", "def add(a, b):\n    return a + b + 0\n"), "reject")
        assert "code_reviewer" not in gw.roles
        assert "a + b + 0" in _text(ws, "app/calc.py")

    def test_the_model_is_told_it_may_correct_a_test(self, ws):
        captured = {}

        class _GW(_RoundGateway):
            async def dispatch(self, *, messages, role, budget_remaining_usd, **kw):
                if self._name(role) == "repair":
                    captured["messages"] = list(messages)
                return await super().dispatch(
                    messages=messages, role=role,
                    budget_remaining_usd=budget_remaining_usd, **kw)

        gw = _GW("", "{}")
        g.set_gateway(gw)
        try:
            asyncio.run(g.repair_node({
                "workspace_path": ws,
                "compiler_errors": [{"file": "tests/test_calc.py", "line": 7,
                                     "severity": "error", "error_code": "AssertionError",
                                     "message": "assert 5 == 6", "semantic_context": ""}],
                "loop_counter": {}, "messages": [], "modified_files": [],
                "budget_remaining_usd": 1.0,
            }))
        finally:
            g.set_gateway(None)
        sent = "\n".join(str(m.get("content", "")) for m in captured["messages"])
        assert "You may correct a TEST when the test is what is wrong" in sent
        assert "Default to fixing production code" in sent
        for gone in ("PROTECTED TEST LOCATION", "UNSATISFIABLE_TEST",
                     "tamper-guarded", "auto-rejected"):
            assert gone not in sent, gone


# ---------------------------------------------------------------------------
# What the judge's verdict now means
# ---------------------------------------------------------------------------


class TestVerdictDemandsTestEdit:
    def test_detects_the_lumina_recommendation(self):
        verdict = {
            "verdict": "DISTRACTION",
            "recommendation": (
                "Edit the API endpoint that returns the birthday list to wrap "
                "the array in an 'items' key, or update "
                "tests/acceptance/test_story_001_acceptance.py:162 to access "
                "body['birthdays'] instead."
            ),
        }
        assert g._verdict_demands_test_edit(verdict).startswith(
            "tests/acceptance/test_story_001_acceptance.py"
        )

    def test_merely_citing_a_test_is_not_a_demand_to_edit_it(self):
        # The normal case: the judge names the test as where the failure
        # SURFACES.
        verdict = {
            "real_blocker": (
                "The assertion at server/tests/test_main.py:21 fails because "
                "the endpoint returns 500 from a database error."
            ),
            "recommendation": "Fix the database session handling in db.py.",
        }
        assert g._verdict_demands_test_edit(verdict) == ""

    def test_production_only_recommendation_is_ignored(self):
        verdict = {"recommendation": "Edit server/app/db.py to bind lazily."}
        assert g._verdict_demands_test_edit(verdict) == ""

    def test_handles_junk_input(self):
        for junk in (None, "", [], {"recommendation": None}):
            assert g._verdict_demands_test_edit(junk) == ""


class TestWhereTheJudgeCanPointRepair:
    TEST = "tests/test_calc.py"
    ERRS = [{"file": "tests/test_calc.py", "line": 7,
             "error_code": "AssertionError", "message": "assert 5 == 6"}]

    def _files(self, ws, verdict):
        return g._effective_judge_named_files(verdict, self.ERRS, self.ERRS, ws)

    def test_the_default_is_still_the_implementation(self, ws):
        files, promoted = self._files(ws, {
            "real_blocker": f"AssertionError at {self.TEST}:7",
            "recommendation": "Fix add().", "impl_file": "app/calc.py"})
        assert files == ["app/calc.py"] and promoted == "app/calc.py"

    def test_the_tests_marker_still_points_at_the_implementation(self, ws):
        files, promoted = self._files(ws, {
            "real_blocker": f"AssertionError at {self.TEST}:7",
            "recommendation": "Fix the arithmetic."})
        assert files == ["app/calc.py"] and promoted == "app/calc.py"

    def test_a_judge_that_says_the_test_is_wrong_makes_the_test_the_target(self, ws):
        # This verdict used to divert the round to a separate test author.
        # The agent holding the diagnosis now acts on it.
        files, promoted = self._files(ws, {
            "real_blocker": f"AssertionError at {self.TEST}:7",
            "recommendation": f"Update {self.TEST}:7 to expect 5; add(2, 3) is 5."})
        assert files == [self.TEST] and promoted is None

    def test_an_unanchored_failure_mandates_nothing(self, ws):
        # Repair MAY edit the test, but a MUST-MODIFY mandate on it would
        # steer every such failure toward rewriting the test.
        pathlib.Path(ws, self.TEST).write_text(UNIT.replace("# @tests: app/calc.py\n", ""))
        files, promoted = self._files(ws, {
            "real_blocker": f"AssertionError at {self.TEST}:7",
            "recommendation": "Fix the arithmetic."})
        assert files == [] and promoted is None

    def test_a_broken_test_named_on_a_non_assertion_round_is_a_target(self, ws):
        errs = [{"file": self.TEST, "line": 2, "error_code": "NameError",
                 "message": "name 'pytest' is not defined"}]
        files, _ = g._effective_judge_named_files(
            {"real_blocker": f"NameError at {self.TEST}:2",
             "recommendation": "Import pytest."}, errs, errs, ws)
        assert files == [self.TEST]


# ---------------------------------------------------------------------------
# The ladder is gone
# ---------------------------------------------------------------------------


class TestTheLadderIsGone:
    """Not unreachable, not switched off: deleted. Each name below was a
    piece of the machinery that decided, from failure text, whether to blame
    a test — and each would be dead weight, or worse, a second authority, if
    it crept back."""

    GONE = [
        "_reject_test_patch_blocks", "_should_offer_unsatisfiable_escape",
        "_apply_unsat_offer_floor", "_parse_unsatisfiable_test_declaration",
        "_unsat_escape_directive", "_guarded_test_lines_from_diagnostics",
        "_triage_flags_guarded_test_bug", "_code_gap_evidence",
        "_production_fault_evidence", "_production_fault_evidence_map",
        "_sticky_pf_evidence", "_production_fault_banner",
        "_adjudicated_wrong_test", "route_after_unsatisfiable",
        "_test_regen_exhausted", "_unrunnable_blocked_file",
        "_quarantine_unrunnable_test", "_update_contradiction_latch",
        "_record_suite_order_pollution", "DECLARE_UNSATISFIABLE_TEST_SCHEMA",
        "REPAIR_ESCAPE_TOOLS", "declaration_evidence",
    ]
    STRINGS = [
        "PROTECTED TEST LOCATION", "[test-protected]",
        "declare_unsatisfiable_test", "unsat_offers_declined_per_file",
        "max_unsat_offers_before_forcing", "sticky_production_fault_evidence",
        "unauthorable_test_blocker",
    ]

    @pytest.mark.parametrize("name", GONE)
    def test_the_function_is_gone(self, name):
        import re
        pat = re.compile(rf"\b{re.escape(name)}\b")
        hits = [f for f, src in HARNESS_SRC.items() if pat.search(src)]
        assert hits == [], f"{name} still referenced in {hits}"

    @pytest.mark.parametrize("text", STRINGS)
    def test_the_wording_is_gone(self, text):
        hits = [f for f, src in HARNESS_SRC.items() if text in src]
        assert hits == [], f"{text!r} still present in {hits}"

    def test_no_node_in_the_graph_regenerates_tests_for_repair(self):
        nodes = set(g.build_graph().compile().get_graph().nodes)
        assert "test_regeneration_node" not in nodes
        assert {"repair_node", "compiler_node", "test_generation_node"} <= nodes

    def test_the_router_has_nowhere_to_send_a_wrong_test_but_repair(self):
        import typing
        dests = set(typing.get_args(
            typing.get_type_hints(g.route_after_compiler)["return"]))
        assert "test_regeneration_node" not in dests
        assert "repair_node" in dests

    def test_a_failing_test_routes_to_repair(self):
        state = {
            "exit_code": 1,
            "compiler_errors": [{"file": "tests/test_calc.py", "line": 7,
                                 "error_code": "AssertionError",
                                 "message": "assert 5 == 6"}],
            "loop_counter": {"last_reflection_verdict": {
                "verdict": "DISTRACTION",
                "recommendation": "Update tests/test_calc.py:7 to expect 5."}},
            "node_state": {}, "budget_remaining_usd": 5.0,
        }
        assert g.route_after_compiler(state) == "repair_node"

    def test_regeneration_survives_only_as_a_function_for_generation_time(self):
        # The birth gate and the triage gate still hand a file back to its
        # author. That is generation, not repair.
        import inspect

        from harness.test_regeneration import test_regeneration_node as fn
        assert inspect.iscoroutinefunction(fn)
        assert "regenerate=test_regeneration_node" in HARNESS_SRC["test_generation.py"]

    def test_the_removed_config_keys_are_gone_everywhere(self):
        from harness import cli
        assert "max_unsat_offers_before_forcing" not in CONFIG["node_throttle"]
        assert "sticky_production_fault_evidence" not in CONFIG["repair"]
        for key in ("enabled", "max_attempts_per_test", "tier_b_auto"):
            assert key not in CONFIG["test_regeneration"]
            assert key not in cli._KNOWN_NESTED_KEYS["test_regeneration"]
        assert not hasattr(GatewayConfig(), "max_unsat_offers_before_forcing")
        assert not hasattr(GatewayConfig(), "repair_sticky_production_fault_evidence")

    def test_the_shipped_config_still_validates(self):
        from harness import cli
        for section, keys in (("repair", CONFIG["repair"]),
                              ("node_throttle", CONFIG["node_throttle"]),
                              ("test_regeneration", CONFIG["test_regeneration"])):
            for key in keys:
                assert key in cli._KNOWN_NESTED_KEYS[section], f"{section}.{key}"


class TestTheDetectorsThatLivedInsideTheLadder:
    """Two general detectors were nested under the escape-offer branch, so
    they ran only on rounds where an offer was made — yet the flags they set
    are read by the zero-patch tripwire on every round. Removing the branch
    un-nested them."""

    SRC = HARNESS_SRC["graph.py"]

    def _indent(self, marker):
        line = next(ln for ln in self.SRC.splitlines() if marker in ln)
        return len(line) - len(line.lstrip())

    def test_they_run_at_the_same_level_as_the_unparsed_round_detector(self):
        level = self._indent("# --- Layer 4: unparsed-round detection")
        assert self._indent("# --- Layer 5: asserted-correct detection") == level
        assert self._indent("# --- Layer 6: truncated-round detection") == level

    def test_their_flags_are_still_what_the_tripwire_reads(self):
        tripwire = self.SRC[self.SRC.index("def _infer_hitl_trigger("):]
        assert 'loop_counter.get("truncated_round")' in tripwire
        assert 'loop_counter.get("asserted_correct_round")' in tripwire

    def test_a_model_claiming_the_code_is_right_is_told_to_correct_the_test(self):
        out = g._format_last_word_corrections({"asserted_correct_files": ["app/calc.py"]})
        assert "app/calc.py" in out and "correct the test" in out


# ---------------------------------------------------------------------------


class TestTheConfig:
    KEYS = {"test_edit_max_files_per_round": int, "test_edit_max_diff_chars": int}

    def test_every_key_ships_with_its_default(self):
        defaults = GatewayConfig.__dataclass_fields__
        for key, typ in self.KEYS.items():
            assert isinstance(CONFIG["repair"][key], typ), key
            assert CONFIG["repair"][key] == defaults[f"repair_{key}"].default

    def test_every_key_is_registered_and_typed(self):
        from harness import cli
        for key, typ in self.KEYS.items():
            assert key in cli._KNOWN_NESTED_KEYS["repair"], key
            assert cli._TYPE_SCHEMA[f"repair.{key}"] == (typ,), key

    def test_every_key_is_documented(self):
        doc = (ROOT / "config" / "config_help.md").read_text()
        for key in self.KEYS:
            assert f"`{key}`" in doc, key

    def test_the_module_defaults_agree_with_the_gateway_defaults(self):
        assert ter.ReviewSettings.from_gateway_config(GatewayConfig()) == ter.ReviewSettings()

    @pytest.mark.parametrize("field,raw,expected", [
        ("max_files_per_round", 0, 1), ("max_files_per_round", 999, 50),
        ("max_diff_chars", 5, 1000), ("max_diff_chars", 10**9, 200000),
        ("max_files_per_round", "many", ter.DEFAULT_MAX_FILES_PER_ROUND),
    ])
    def test_bounds_are_clamped(self, field, raw, expected):
        class _Cfg:
            pass
        setattr(_Cfg, f"repair_test_edit_{field}", raw)
        assert getattr(ter.ReviewSettings.from_gateway_config(_Cfg), field) == expected

    def test_there_is_no_switch_to_turn_the_review_off(self):
        # The guard it replaced is gone, so "off" could only mean "apply
        # test edits unreviewed" or "refuse them all with no exit".
        for key in CONFIG["repair"]:
            assert not (key.startswith("test_edit") and isinstance(CONFIG["repair"][key], bool))


# ---------------------------------------------------------------------------
# Review findings (2026-11-29) — ten defects found in the first cut of step 4.
# Most came from the same place: deleting the guard and the ladder also
# deleted a few protections and state resets that happened to live in them.
# ---------------------------------------------------------------------------

T_ACC = "tests/acceptance/test_story_006_acceptance.py"


def _diag(file, message, code="AssertionError", line=41, ctx=""):
    return {"file": file, "line": line, "severity": "error",
            "error_code": code, "message": message, "semantic_context": ctx}


def _filter(verdict, errors, ws="/ws", contradiction=None):
    return g._judge_file_filter(verdict, errors, ws, contradiction)


class TestBeingAllowedToEditATestIsNotBeingToldTo:
    """Finding 1. An assertion failure is REPORTED at the test's assertion
    line, so the judge names that line on nearly every round. With the old
    guard-parity filter gone, the PERSISTENT BLOCKER directive ordered repair
    to rewrite it."""

    ERRS = [_diag(T_ACC, "assert 200 == 201")]

    def test_a_test_the_judge_merely_cites_may_not_be_mandated(self):
        may, demanded, ruled = _filter(
            {"real_blocker": f"AssertionError at {T_ACC}:41",
             "recommendation": "Return 201 from the create handler."}, self.ERRS)
        assert not may(T_ACC) and demanded == [] and ruled == []

    def test_production_code_always_may(self):
        may, _, _ = _filter({"real_blocker": "x", "recommendation": "y"}, self.ERRS)
        assert may("server/app/api.py")

    def test_a_test_the_judge_asks_to_be_edited_may(self):
        may, demanded, _ = _filter(
            {"recommendation": f"Update {T_ACC}:41 to expect 200; the spec says 200."},
            self.ERRS)
        assert may(T_ACC) and demanded == [T_ACC]

    def test_a_test_that_does_not_parse_may(self):
        errs = [_diag("tests/test_x.py", "invalid syntax", code="SyntaxError")]
        may, _, _ = _filter({"recommendation": "fix the syntax"}, errs)
        assert may("tests/test_x.py")

    def test_a_positively_triaged_test_authoring_bug_may(self):
        # ADR-0005's fingerprints: nothing in production can define a name
        # the test forgot to import.
        errs = [_diag("tests/test_x.py", "name 'patch' is not defined", code="NameError")]
        may, _, _ = _filter({"recommendation": "import patch"}, errs)
        assert may("tests/test_x.py")

    def test_an_ordinary_failure_in_a_test_frame_does_not(self):
        errs = [_diag("tests/test_x.py", "'NoneType' object is not subscriptable",
                      code="TypeError")]
        may, _, _ = _filter({"recommendation": "return a dict from load()"}, errs)
        assert not may("tests/test_x.py")

    def test_a_non_assertion_round_does_not_mandate_the_test_it_names(self, ws):
        errs = [_diag("tests/test_calc.py", "'NoneType' object is not subscriptable",
                      code="TypeError", line=7),
                _diag("app/calc.py", "boom", code="TypeError", line=2)]
        files, _ = g._effective_judge_named_files(
            {"real_blocker": "TypeError at tests/test_calc.py:7 and app/calc.py:2",
             "recommendation": "Return a value from add()."}, errs, errs, ws)
        assert files == ["app/calc.py"]

    def test_the_persistence_machinery_only_sees_what_may_be_mandated(self):
        body = HARNESS_SRC["graph.py"]
        body = body[body.index("async def repair_node("):]
        lines_block = body[body.index("_current_named_lines = ["):][:400]
        files_block = body[body.index("_current_named_files_only: set[str] = {"):][:300]
        assert "if _may_mandate(f)" in lines_block
        assert "if _may_mandate(f)" in files_block


class TestTheJudgesRulingOnAProvedContradiction:
    """Finding 2. The judge was still told to set ``wrong_test`` and that the
    harness would regenerate it; the only consumer had been deleted."""

    T_A = "tests/acceptance/test_story_001_acceptance.py"
    T_B = "tests/acceptance/test_story_004_acceptance.py"
    ERRS = [_diag(T_A, "assert 30 == 250"), _diag(T_B, "assert 429 == 200")]
    PROOF = {"file": "server/app/limits.py", "only_a": ["a"], "only_b": ["b"],
             "sides": [{"tests": [f"{T_A}::test_ac_1"]},
                       {"tests": [f"{T_B}::test_ac_3"]}]}
    VERDICT = {"real_blocker": "The two criteria cannot both hold.",
               "recommendation": "Correct the Given in the pagination test.",
               "wrong_test": T_A}

    def test_the_ruled_test_becomes_the_target(self):
        may, demanded, ruled = _filter(self.VERDICT, self.ERRS, contradiction=self.PROOF)
        assert ruled == [self.T_A] and demanded == []
        assert may(self.T_A) and not may(self.T_B)

    def test_it_outranks_an_implementation_pointer(self, ws):
        # No production value satisfies both sides: that is what was proved.
        verdict = {**self.VERDICT, "impl_file": "app/calc.py"}
        files, promoted = g._effective_judge_named_files(
            verdict, self.ERRS, self.ERRS, ws, contradiction=self.PROOF)
        assert files == [self.T_A] and promoted is None

    def test_without_a_proof_the_field_is_ignored(self):
        _, demanded, ruled = _filter(self.VERDICT, self.ERRS, contradiction=None)
        assert ruled == [] and demanded == []

    def test_a_file_outside_the_proof_is_ignored(self):
        verdict = {**self.VERDICT, "wrong_test": "tests/unit/test_other.py"}
        errs = self.ERRS + [_diag("tests/unit/test_other.py", "assert 1 == 2")]
        _, _, ruled = _filter(verdict, errs, contradiction=self.PROOF)
        assert ruled == []

    def test_a_test_that_is_no_longer_failing_is_ignored(self):
        _, _, ruled = _filter(self.VERDICT, [self.ERRS[1]], contradiction=self.PROOF)
        assert ruled == []

    def test_a_node_id_is_accepted_for_the_file(self):
        verdict = {**self.VERDICT, "wrong_test": f"{self.T_A}::test_ac_1"}
        _, _, ruled = _filter(verdict, self.ERRS, contradiction=self.PROOF)
        assert ruled == [self.T_A]

    def test_the_judge_is_told_what_actually_happens_to_its_ruling(self):
        src = HARNESS_SRC["graph.py"]
        assert "the harness will\n" not in src[src.index("set ``wrong_test``"):][:300]
        assert "will be pointed at that test to correct it" in src
        assert "regenerate that scenario from its criterion" not in src

    def test_both_callers_hand_over_the_proof(self):
        src = HARNESS_SRC["graph.py"]
        assert src.count(
            'contradiction=loop_counter.get("oscillation_contradiction"),') == 2


class TestEvidenceOutranksTheJudge:
    """Finding 3. The deleted ladder had one screen worth keeping: when the
    failing output proves the application is at fault, a judge saying "edit
    the test" is wrong, however confident. lumina run 11 died of it."""

    @pytest.mark.parametrize("message,fragment", [
        ('AssertionError: {"detail":"Method Not Allowed"}', "route does not exist"),
        ('assert {"detail": "Not Found"} == {...}', "route does not exist"),
        ("assert 200 == 404", "returned success where the criterion requires rejection"),
        ("NotImplementedError", "stub"),
        ("KeyError: 'error' on {'detail': {'error': {'code': 'X'}}}", "nested its own error envelope"),
        ('{"code":"APP_ERROR","message":"Internal server error"}', "crashed handling the request"),
        ("assert 500 == 200", "crashed handling the request"),
        ("exception swallowed by application code: ValueError", "hid it"),
    ])
    def test_what_only_the_application_can_be_responsible_for(self, message, fragment):
        assert fragment in ter.production_fault_reason([_diag(T_ACC, message)], T_ACC)

    @pytest.mark.parametrize("message", [
        "assert 5 == 6", "assert 404 == 200", "assert ['b', 'a'] == ['a', 'b']",
        "Failed: DID NOT RAISE <class 'ValueError'>", "",
    ])
    def test_an_ordinary_disagreement_is_not_evidence(self, message):
        # Includes 4xx-where-2xx-expected: the app REFUSING is not proof the
        # app is wrong.
        assert ter.production_fault_reason([_diag(T_ACC, message)], T_ACC) == ""

    def test_the_enrichment_is_read_too(self):
        d = _diag(T_ACC, "KeyError: 'error'", ctx="body = {'detail': {'error': {}}}")
        assert ter.production_fault_reason([d], T_ACC)

    def test_evidence_is_per_file(self):
        errs = [_diag(T_ACC, "assert 200 == 404")]
        assert ter.production_fault_reason(errs, "tests/unit/test_other.py") == ""
        # ...tolerating a path prefix on either side.
        assert ter.production_fault_reason(errs, "server/" + T_ACC)

    def test_a_judge_asking_to_edit_such_a_test_is_overruled(self, ws):
        errs = [_diag(T_ACC, "assert 200 == 404")]
        verdict = {"real_blocker": f"AssertionError at {T_ACC}:41",
                   "recommendation": f"Update {T_ACC}:41 to accept 200."}
        may, demanded, _ = _filter(verdict, errs, ws)
        assert demanded == [] and not may(T_ACC)
        files, _ = g._effective_judge_named_files(verdict, errs, errs, ws)
        assert T_ACC not in files

    def test_a_ruling_on_such_a_test_is_overruled(self):
        errs = [_diag(T_ACC, "assert 200 == 404")]
        proof = {"sides": [{"tests": [f"{T_ACC}::t"]}, {"tests": ["tests/b.py::t"]}]}
        _, _, ruled = _filter({"wrong_test": T_ACC}, errs, contradiction=proof)
        assert ruled == []

    def test_the_review_refuses_an_edit_to_such_a_test_without_asking(self):
        edit = ter.FileEdit(
            "tests/test_calc.py", UNIT, UNIT.replace("== 6", "== 5"),
            production_fault="the route does not exist yet")
        result, dispatch = _judge([edit])
        (v,) = result.verdicts
        assert not v.approved and v.stage == ter.STAGE_MECHANICAL
        assert "APPLICATION is at fault" in v.reason and dispatch.calls == []

    def test_in_repair_the_evidence_comes_from_this_rounds_diagnostics(self, ws):
        errs = [_diag("tests/test_calc.py", "assert 200 == 404")]
        prod = _replace(*PROD_FIX)
        gw = _Gateway()
        kept, refusals, budget, tracker = asyncio.run(g._review_test_edits(
            [_replace(*TEST_FIX), prod], exempt=frozenset(), workspace=ws,
            loop_counter={}, budget=1.0, token_tracker={}, gateway=gw,
            diagnostics=errs))
        assert kept == [prod] and gw.calls == []
        assert "returned success where the criterion requires rejection" in refusals[0].error

    def test_a_test_with_no_such_evidence_is_still_reviewed(self, ws):
        errs = [_diag("tests/test_calc.py", "assert 5 == 6")]
        gw = _Gateway()
        kept, refusals, *_ = asyncio.run(g._review_test_edits(
            [_replace(*TEST_FIX)], exempt=frozenset(), workspace=ws,
            loop_counter={}, budget=1.0, token_tracker={}, gateway=gw,
            diagnostics=errs))
        assert len(kept) == 1 and refusals == [] and len(gw.calls) == 1


class TestAKilledTrialIsUndoneBeforeTheReviewReadsAnything:
    """Finding 4. The review snapshotted without recovering first, so a trial
    a dead process left applied became the baseline: journal overwritten,
    "no change" seen, the unreviewed edit approved for good."""

    WEAKENED = UNIT.replace("    assert add(0, 0) == 0\n", "")

    def _kill_mid_trial(self, ws):
        from harness.test_experiment import TrialWorkspace
        dead = TrialWorkspace(ws, ["tests/test_calc.py"])
        dead.__enter__()
        pathlib.Path(ws, "tests/test_calc.py").write_text(self.WEAKENED)
        del dead

    def test_the_weakening_is_judged_against_the_real_file(self, ws, _journal_dir):
        self._kill_mid_trial(ws)
        assert _text(ws, "tests/test_calc.py") == self.WEAKENED
        gut = _replace("tests/test_calc.py", "    assert add(0, 0) == 0\n", "")
        kept, refusals, _, _, gw, _ = _review(ws, [gut])
        # Not "no change": the original came back first, and the edit was
        # seen for what it is.
        assert kept == [] and len(refusals) == 1
        assert "assertion(s)" in refusals[0].error
        assert _text(ws, "tests/test_calc.py") == UNIT
        assert list(_journal_dir.glob("*.json")) == []

    def test_recovery_precedes_the_snapshot_in_the_source(self):
        src = HARNESS_SRC["graph.py"]
        body = src[src.index("async def _review_test_edits("):]
        assert body.index("recover_interrupted_trial(workspace)") < body.index(
            "with TrialWorkspace(workspace, [rel]):")


HELPERS = (
    "# @tests: app/calc.py\n"
    "import pytest\n"
    "from app.calc import add\n\n\n"
    "def _check(total):\n"
    "    assert isinstance(total, int)\n"
    "    assert total >= 0\n\n\n"
    "@pytest.fixture\n"
    "def five():\n"
    "    value = add(2, 3)\n"
    "    assert value == 5\n"
    "    return value\n\n\n"
    "def test_add(five):\n"
    "    _check(five)\n"
    "    assert five == 5\n"
)


class TestTheFileAsAWholeMayNotAssertLess:
    """Finding 5. The assertion floor was per test function, so assertions
    kept in a helper or a fixture could be deleted freely."""

    def test_gutting_a_helper(self):
        gutted = HELPERS.replace(
            "    assert isinstance(total, int)\n    assert total >= 0\n", "    pass\n")
        why = _gate(HELPERS, gutted)
        assert "the file goes from 4 assertion(s) to 2" in why
        assert "helpers and fixtures" in why

    def test_gutting_a_fixture(self):
        why = _gate(HELPERS, HELPERS.replace("    assert value == 5\n", ""))
        assert "the file goes from 4 assertion(s) to 3" in why

    def test_moving_a_check_from_a_helper_into_the_test_is_fine(self):
        moved = HELPERS.replace("    assert total >= 0\n", "").replace(
            "    assert five == 5\n", "    assert five == 5\n    assert five >= 0\n")
        assert _gate(HELPERS, moved) == ""

    def test_correcting_a_value_in_a_helper_is_fine(self):
        assert _gate(HELPERS, HELPERS.replace("total >= 0", "total > 0")) == ""


CONFTEST = "import pytest\n\n\n@pytest.fixture\ndef db():\n    return {}\n"
INI = "[pytest]\naddopts = --import-mode=importlib\nasyncio_mode = auto\ntestpaths = tests\n"


class TestAFailingTestMayNotBeHidden:
    """Finding 6. ``collect_ignore`` in a conftest and a ``--deselect`` in
    ``pytest.ini`` both passed every gate. The old guard blocked both files
    outright."""

    def test_collect_ignore_added_to_a_conftest(self):
        why = _gate(CONFTEST, CONFTEST + '\ncollect_ignore = ["test_story_003.py"]\n',
                    "tests/conftest.py")
        assert "not to collect" in why and "test_story_003.py" in why

    def test_collect_ignore_glob(self):
        why = _gate(CONFTEST, CONFTEST + '\ncollect_ignore_glob = ["*_acceptance.py"]\n',
                    "tests/conftest.py")
        assert "collect_ignore_glob:*_acceptance.py" in why

    def test_an_entry_added_to_an_existing_list(self):
        before = CONFTEST + '\ncollect_ignore = ["legacy.py"]\n'
        after = CONFTEST + '\ncollect_ignore = ["legacy.py", "test_story_003.py"]\n'
        assert "test_story_003.py" in _gate(before, after, "tests/conftest.py")

    def test_an_entry_appended_at_import_time(self):
        before = CONFTEST + "\ncollect_ignore = []\n"
        after = before + 'collect_ignore.append("test_story_003.py")\n'
        assert "test_story_003.py" in _gate(before, after, "tests/conftest.py")

    def test_a_computed_list_is_treated_as_an_addition(self):
        after = CONFTEST + "\ncollect_ignore = _failing()\n"
        assert "<computed>" in _gate(CONFTEST, after, "tests/conftest.py")

    def test_a_new_conftest_that_ignores_files(self):
        assert "collect_ignore" in _gate(
            None, CONFTEST + '\ncollect_ignore = ["x.py"]\n', "tests/conftest.py")

    def test_an_existing_ignore_list_left_alone_is_fine(self):
        before = CONFTEST + '\ncollect_ignore = ["legacy.py"]\n'
        assert _gate(before, before.replace("return {}", "return {'k': 1}"),
                     "tests/conftest.py") == ""

    @pytest.mark.parametrize("addopts", [
        "--import-mode=importlib --deselect tests/test_x.py::test_a",
        "--import-mode=importlib --ignore=tests/acceptance",
        "--import-mode=importlib --ignore-glob=*_acceptance.py",
        "--import-mode=importlib -k 'not test_story_003'",
        "--import-mode=importlib -m 'not slow'",
        "--import-mode=importlib --collect-only",
    ])
    def test_a_deselecting_option_added_to_pytest_ini(self, addopts):
        after = INI.replace("--import-mode=importlib", addopts)
        assert "takes tests out of the run" in _gate(INI, after, "pytest.ini")

    @pytest.mark.parametrize("line", [
        "testpaths = tests/unit", "python_files = test_ok_*.py",
        "python_functions = check_*", "norecursedirs = acceptance",
    ])
    def test_narrowing_what_pytest_collects(self, line):
        after = INI.replace("testpaths = tests\n", "") + line + "\n"
        assert "which files or functions pytest collects" in _gate(INI, after, "pytest.ini")

    def test_an_ordinary_pytest_ini_change_is_fine(self):
        assert _gate(INI, INI.replace("asyncio_mode = auto", "asyncio_mode = strict"),
                     "pytest.ini") == ""

    def test_a_deselect_string_added_to_python_is_refused_too(self):
        after = CONFTEST + '\nARGS = ["--deselect", "tests/test_x.py::test_a"]\n'
        assert "takes tests out of the run" in _gate(CONFTEST, after, "tests/conftest.py")

    def test_arithmetic_is_not_mistaken_for_an_option(self):
        # `n -k` in source is subtraction. The short forms are only looked
        # for in a config file.
        after = UNIT.replace("    assert add(0, 0) == 0\n",
                             "    k = 0\n    n = 3\n    assert add(n -k + 0, 0) == 3\n")
        assert "-k " in after
        assert _gate(UNIT, after) == ""


class TestRetiringAProofThatNoLongerDescribesTheBuild:
    """Finding 7. The only thing that ever cleared a proved contradiction was
    the adjudication path, which is gone. It stayed in every later judge
    prompt, naming tests that had long since passed."""

    def _lc(self):
        return {"oscillation_contradiction": {
            "file": "server/app/limits.py",
            "only_a": ["AssertionError::assert 30 == 250"],
            "only_b": ["AssertionError::assert 429 == 200"]}}

    def _errs(self, message):
        return [{"file": "tests/t.py", "severity": "error",
                 "error_code": "AssertionError", "message": message}]

    def test_a_green_build_retires_it(self):
        lc = self._lc()
        assert g._retire_stale_contradiction(lc, [], 0)
        assert "oscillation_contradiction" not in lc

    def test_a_build_failing_on_something_else_retires_it(self):
        lc = self._lc()
        assert g._retire_stale_contradiction(lc, self._errs("assert 'a' == 'b'"), 1)
        assert "oscillation_contradiction" not in lc

    def test_while_either_side_is_still_failing_it_stands(self):
        lc = self._lc()
        live = g._fingerprint_diagnostics(self._errs("assert 30 == 250"))
        lc["oscillation_contradiction"]["only_a"] = list(live)
        assert not g._retire_stale_contradiction(lc, self._errs("assert 30 == 250"), 1)
        assert "oscillation_contradiction" in lc

    def test_nothing_to_retire_is_a_no_op(self):
        lc: dict = {}
        assert not g._retire_stale_contradiction(lc, [], 0) and lc == {}

    def test_every_compile_checks(self):
        src = HARNESS_SRC["graph.py"]
        body = src[src.index("async def compiler_node("):]
        body = body[:body.index("\nasync def ", 10)]
        assert "_retire_stale_contradiction(loop_counter, compiler_errors, exit_code)" in body


class TestATestsMarkerMayMoveWithItsModule:
    """Finding 8. The marker rule refused any edit after which an old marker
    value was absent, so a test could never follow a module that moved."""

    def test_retargeting_the_marker(self):
        moved = UNIT.replace("# @tests: app/calc.py", "# @tests: app/arithmetic.py").replace(
            "from app.calc import", "from app.arithmetic import")
        assert _gate(UNIT, moved) == ""

    def test_dropping_it_is_still_refused(self):
        why = _gate(UNIT, UNIT.replace("# @tests: app/calc.py\n", ""))
        assert "traceability marker" in why and "app/calc.py" in why

    def test_one_of_two_dropped_is_refused(self):
        two = "# @tests: app/other.py\n" + UNIT
        assert "app/other.py" in _gate(two, UNIT)

    def test_a_criterion_key_is_an_identity_and_may_not_change(self):
        why = _gate(ACCEPTANCE, ACCEPTANCE.replace("STORY-001.AC-2", "STORY-001.AC-9"),
                    "tests/acceptance/t.py")
        assert "STORY-001.AC-2" in why


class TestARefusalIsRecognisedWhateverItsReasonSays:
    """Finding 9. The refusal carries the reviewer's free text, and the
    classifier checked for it last — after substring tests that text could
    trip."""

    @pytest.mark.parametrize("reason", [
        "no longer verifies the permission check in STORY-006.AC-3",
        "the assertion now sits outside workspace-scoped data",
        "the call matched 2 times in the fixture and both were weakened",
        "the search block not found case is no longer exercised",
        "not in skill allowlist of behaviours the criterion names",
    ])
    def test_it_is_tagged_as_a_refused_test_edit(self, reason):
        from harness.patcher import _classify_patch_failure
        msg = ter.refusal_message(ter.Verdict("tests/t.py", False, reason))
        assert _classify_patch_failure(msg) == "test edit refused"

    def test_the_model_is_given_the_matching_directive(self):
        from harness.patch_feedback import _DIRECTIVE_BY_TAG, compose_patch_feedback
        from harness.patcher import PatchResult
        msg = ter.refusal_message(
            ter.Verdict("tests/t.py", False, "no longer verifies the permission check"))
        rendered, _, _ = compose_patch_feedback(
            [PatchResult(success=False, file="tests/t.py",
                         operation=OperationType.REPLACE_BLOCK, error=msg)],
            [], "", prefix="[System]:", success_count=0, fail_count=1,
            no_op_count=0,
        )
        assert _DIRECTIVE_BY_TAG["test edit refused"][:60] in rendered
        assert "outside the workspace" not in rendered

    def test_other_errors_are_classified_as_before(self):
        from harness.patcher import _classify_patch_failure
        assert _classify_patch_failure("Search block not found in x.py") == "search miss"
        assert _classify_patch_failure("path outside workspace") == "path denied"


class TestTheFileAllowanceIsPerIteration:
    """Finding 10. The cap was applied per review call by list position, so
    the in-turn retry got a fresh allowance and a no-op edit used one up."""

    def _edit(self, n):
        return _edit(UNIT, UNIT.replace("== 6", f"== {n}"), f"tests/t{n}.py")

    def test_a_second_call_shares_the_first_calls_allowance(self):
        seen: set = set()
        settings = ter.ReviewSettings(max_files_per_round=3)
        first, _ = _judge([self._edit(1), self._edit(2)], settings=settings,
                          reviewed_files=seen)
        second, _ = _judge([self._edit(3), self._edit(4)], settings=settings,
                           reviewed_files=seen)
        assert all(v.approved for v in first.verdicts)
        by = second.by_file()
        assert by["tests/t3.py"].approved and not by["tests/t4.py"].approved
        assert "more than 3 test files" in by["tests/t4.py"].reason

    def test_editing_the_same_file_again_costs_nothing(self):
        seen: set = set()
        settings = ter.ReviewSettings(max_files_per_round=1)
        _judge([self._edit(1)], settings=settings, reviewed_files=seen)
        again, _ = _judge([self._edit(1)], settings=settings, reviewed_files=seen)
        assert again.verdicts[0].approved

    def test_an_edit_that_changes_nothing_uses_no_allowance(self):
        noop = [_edit(UNIT, UNIT, f"tests/n{i}.py") for i in range(3)]
        result, _ = _judge(noop + [self._edit(9)],
                           settings=ter.ReviewSettings(max_files_per_round=1))
        assert result.by_file()["tests/t9.py"].approved

    def test_a_refused_file_still_counts(self):
        # It was put up for review. Correcting a test is not shotgunning.
        seen: set = set()
        settings = ter.ReviewSettings(max_files_per_round=1)
        gutted = _edit(UNIT, UNIT.replace("    assert add(0, 0) == 0\n", ""), "tests/a.py")
        _judge([gutted], settings=settings, reviewed_files=seen)
        nxt, _ = _judge([self._edit(2)], settings=settings, reviewed_files=seen)
        assert not nxt.verdicts[0].approved

    def test_repair_keeps_one_set_for_the_first_pass_and_the_retry(self):
        src = HARNESS_SRC["graph.py"]
        body = src[src.index("async def repair_node("):]
        assert body.count("_test_files_reviewed: set[str] = set()") == 1
        assert body.count("reviewed_files=_test_files_reviewed,") == 2
        assert body.count("diagnostics=raw_errors,") >= 2
