"""ADR-0017: the requirements specification is checked before it is built."""

from __future__ import annotations

import json
import os
import re
from types import SimpleNamespace

import pytest

from harness import (cli, screen_criteria, spec_check, spec_criteria,
                     spec_reconciler, story_state)
from harness.acceptance_gen import _cross_cutting_rules, gather_story_acceptance_context
from harness.traceability import audit_workspace

SPEC = """# Spec

## Epic: EPIC-001 — App

Vision.

## Product decisions

| R1 | The age filter uses the age the contact turns on their next birthday. |

## Data model

The timezone column has default `UTC`.

A request with no header and no saved timezone returns 400.

## Feature: FEAT-001 — Directory

### Story: STORY-001 — Filter

**Acceptance Criteria:**

> ```gherkin
> Scenario: Age bucket
>   Given today is 2026-07-15
>   And a contact born 2010-01-01
>   When the user filters 18-30
>   Then the contact born 2010 is returned
>
> Scenario: Empty list
>   Given no contacts
>   When the page loads
>   Then the screen says "Nobody"
> ```

## Non-Functional Requirements — Enabler Stories

### Enabler Story: STORY-NFR-005 — Fast entry

**Acceptance Criteria:**

```gherkin
Scenario: People are quick
  Given five new users
  When each adds a record
  Then the median time is under 60 seconds
```

## Assumptions and dependencies

- **ASM-001:** Single user.

---

## Traceability matrix

| Story ID | Test |
|---|---|
| STORY-001 | TEST-1 |
"""

FIXED = ("Given today is 2026-07-15\nAnd a contact born 2010-01-01\n"
         "When the user filters 18-30\nThen the contact born 2010 is not returned")

WRONG_ROW = {
    "verdict": "wrong_expectation", "working": "turns 17",
    "quote_rule": "uses the age the contact turns on their next birthday",
    "quote_example": "Then the contact born 2010 is returned",
    "corrected_steps": FIXED,
}
HUMAN_ROW = {"verdict": "unverifiable", "reason": "human-participants",
             "why": "needs five people", "working": "-"}
CONFLICT = {
    "quote_a": "The timezone column has default `UTC`.",
    "quote_b": "A request with no header and no saved timezone returns 400.",
    "example": "first request, no header", "working": "UTC versus 400",
    "decision": "The default does not count as saved until the user saves it",
    "contradiction": True,
}


class FakeGateway:
    """Answers by what the prompt asks."""

    def __init__(self, examples=None, conflicts=(), wrong_holds=False,
                 checkable=False, both_hold=False, acceptable=True,
                 corrected_ok=True, fail=False, second_try=False):
        self.second_try = second_try
        self.examples = {"Age bucket": WRONG_ROW, "People are quick": HUMAN_ROW,
                         **(examples or {})}
        self.conflicts = list(conflicts)
        self.wrong_holds = wrong_holds
        self.checkable = checkable
        self.both_hold = both_hold
        self.acceptable = acceptable
        self.corrected_ok = corrected_ok
        self.fail = fail
        self.prompts: list[str] = []
        self.systems: list[str] = []
        self.stable: list[object] = []
        self.roles: list[tuple[str, str]] = []

    def select_model(self, role):
        return "model"

    async def dispatch(self, *, messages, role, budget_remaining_usd, cache_family, **kw):
        assert messages[0]["role"] == "system" and len(messages) == 2
        self.stable.append(kw.get("stable_messages"))
        self.systems.append(messages[0]["content"])
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        self.roles.append((cache_family, role.value))
        if self.fail:
            raise RuntimeError("no network")
        return SimpleNamespace(content=json.dumps(self._answer(prompt))), budget_remaining_usd - 0.01

    def _answer(self, prompt):
        if prompt.startswith("Reply with the JSON object"):
            return {}
        if prompt.startswith("Find acceptance criteria"):
            results = []
            for ident, title in re.findall(r"^(C\d+): (.+)$", prompt, re.M):
                row = self.examples.get(title, {"verdict": "ok", "working": "-"})
                results.append({"id": ident, **row})
            return {"results": results}
        if prompt.startswith("Find contradictions"):
            return {"conflicts": self.conflicts}
        if prompt.startswith("Decide whether one example is right"):
            if "is not returned" in prompt.split("# Example")[1]:
                return {"follows_rules": self.corrected_ok, "tests_title": True,
                        "required_result": "not returned"}
            return {"follows_rules": self.wrong_holds, "tests_title": True,
                    "required_result": "not returned"}
        if prompt.startswith("Correct the expected result"):
            return {"corrected_steps": FIXED}
        if prompt.startswith("Can an automated build"):
            return {"checkable_in_build": self.checkable}
        if prompt.startswith("Can one implementation"):
            return {"both_can_hold": self.both_hold}
        if prompt.startswith("Two statements") and "Write the decision" in prompt:
            return {"decision": "Reject the request until a timezone is saved"}
        if prompt.startswith("Two statements"):
            second = "Reject the request until" in prompt
            return {"acceptable": self.acceptable or (second and self.second_try),
                    "why": "it drops the 400"}
        raise AssertionError(prompt[:80])


@pytest.fixture
def spec_path(tmp_path):
    docs = tmp_path / "app" / "docs"
    docs.mkdir(parents=True)
    path = docs / "SPEC_REQUIREMENTS.md"
    path.write_text(SPEC, encoding="utf-8")
    return str(path)


async def _run(path, gateway, *, decide=True, **settings):
    return await spec_check.check_spec(
        path, gateway, 5.0, settings=spec_check.CheckSettings(**settings),
        decide_conflicts=decide)


def _read(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return fh.read()


def _report(path):
    return _read(os.path.join(os.path.dirname(path), "SPEC_CHECK.md"))


def _steps(path, title):
    for story in spec_reconciler.parse_spec_requirements(_read(path))["stories"]:
        for criterion in story["criteria"]:
            if criterion.title == title:
                return criterion.detail


@pytest.mark.asyncio
async def test_a_wrong_result_is_corrected_and_a_human_study_is_marked(spec_path):
    result = await _run(spec_path, FakeGateway())

    assert result.changed and result.criteria == 3
    assert _steps(spec_path, "Age bucket") == FIXED
    assert _steps(spec_path, "Empty list").endswith('Then the screen says "Nobody"')
    assert spec_criteria.parse_hand_checks(_read(spec_path)) == [spec_criteria.HandCheck(
        "STORY-NFR-005", "People are quick", "human-participants", "needs five people")]
    text = _read(spec_path)
    assert text.index("## Checked by hand") < text.index("## Traceability matrix")
    assert result.budget_remaining_usd < 5.0
    assert "Expected results corrected (1)" in _report(spec_path)


@pytest.mark.asyncio
async def test_the_confirming_call_is_not_told_the_answer(spec_path):
    gateway = FakeGateway()
    await _run(spec_path, gateway)

    confirms = [p for p in gateway.prompts if p.startswith("Decide whether")]
    assert len(confirms) == 2
    for prompt in confirms:
        assert "turns 17" not in prompt
        assert "Empty list" not in prompt  # only the one criterion
    assert "is not returned" not in confirms[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("gateway", [
    FakeGateway(wrong_holds=True, checkable=True),
    FakeGateway(examples={
        "Age bucket": {**WRONG_ROW, "quote_rule": "a rule that is not there"},
        "People are quick": {**HUMAN_ROW, "reason": "too-hard"}}),
])
async def test_doubt_leaves_the_specification_alone(spec_path, gateway):
    result = await _run(spec_path, gateway)

    assert not result.changed and _read(spec_path) == SPEC
    assert result.count(spec_check.DROPPED) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("steps", [
    "Given today is 2030-01-01\nThen the contact born 2010 is not returned",
    "Given today is 2026-07-15\nAnd a contact born 2010-01-01\n"
    "When the user filters 18-30\nThen something happens",
])
async def test_a_correction_may_not_change_the_example_or_say_less(spec_path, steps):
    gateway = FakeGateway(examples={"Age bucket": {**WRONG_ROW, "corrected_steps": steps}})
    await _run(spec_path, gateway)

    # the first proposal is refused; the revised one is accepted
    assert _steps(spec_path, "Age bucket") == FIXED


@pytest.mark.asyncio
async def test_a_correction_nobody_accepts_is_left_open(spec_path):
    result = await _run(spec_path, FakeGateway(corrected_ok=False))

    assert result.count(spec_check.OPEN) == 1
    assert "is returned" in _steps(spec_path, "Age bucket")
    kinds = {r.title: r.kind for r in spec_criteria.parse_hand_checks(_read(spec_path))}
    assert kinds["Age bucket"] == spec_criteria.OPEN_CONTRADICTION


@pytest.mark.asyncio
async def test_a_contradiction_between_rules_is_settled_by_an_assumption(spec_path):
    result = await _run(spec_path, FakeGateway(conflicts=[CONFLICT]))

    assert result.count(spec_check.DECIDED) == 1
    text = _read(spec_path)
    assert "- **ASM-002:** The default does not count as saved until the user saves it." in text
    assert text.index("ASM-001") < text.index("ASM-002") < text.index("---\n\n## Checked")
    assert "ASM-002" in _cross_cutting_rules(os.path.dirname(os.path.dirname(spec_path)))


@pytest.mark.asyncio
async def test_with_a_reused_architecture_rules_are_only_reported(spec_path):
    result = await _run(spec_path, FakeGateway(conflicts=[CONFLICT]), decide=False)

    assert result.count(spec_check.REPORTED) == 1
    assert "ASM-002" not in _read(spec_path)
    assert _steps(spec_path, "Age bucket") == FIXED  # examples are still corrected


@pytest.mark.asyncio
async def test_with_a_person_to_decide_a_rule_conflict_is_left_open_for_them(spec_path):
    # Review of b52d2fa: reported only, it wrote no row and was never asked.
    from harness import spec_questions

    async def _ask(gateway):
        return await spec_check.check_spec(
            spec_path, gateway, 5.0, settings=spec_check.CheckSettings(),
            decide_conflicts=False, ask_conflicts=True)

    await _run(spec_path, FakeGateway(conflicts=[CONFLICT]), decide=False)
    # A check that only reported does not stand for one that asks.
    result = await _ask(FakeGateway(conflicts=[CONFLICT]))
    assert not result.skipped and result.count(spec_check.OPEN) >= 1
    asked = spec_questions.open_contradictions(_read(spec_path))
    assert any(not q.row[0] for q in asked)  # between two rules
    assert "ASM-002" not in _read(spec_path)
    assert (await _ask(FakeGateway(conflicts=[CONFLICT]))).skipped


@pytest.mark.asyncio
async def test_a_decision_that_is_not_accepted_leaves_it_open(spec_path):
    await _run(spec_path, FakeGateway(conflicts=[CONFLICT], acceptable=False))

    rows = [r for r in spec_criteria.parse_hand_checks(_read(spec_path))
            if r.kind == spec_criteria.OPEN_CONTRADICTION]
    assert len(rows) == 1 and rows[0].story_key == ""


@pytest.mark.asyncio
async def test_a_refused_decision_is_revised_knowing_why(spec_path):
    gateway = FakeGateway(conflicts=[CONFLICT], acceptable=False, second_try=True)
    result = await _run(spec_path, gateway)

    assert result.count(spec_check.DECIDED) == 1
    assert "Reject the request until a timezone is saved" in _read(spec_path)
    assert any("it drops the 400" in p for p in gateway.prompts
               if "Write the decision" in p)


@pytest.mark.asyncio
async def test_the_rules_reading_asks_only_for_contradictions_and_states_a_limit(spec_path):
    # lumina 01a255c8: a row format with "contradiction": false had the model
    # list agreeing pairs until its output ran out (208 rows, 203 false).
    gateway = FakeGateway()
    await _run(spec_path, gateway, max_findings=7)

    prompt = next(p for p in gateway.prompts if p.startswith("Find contradictions"))
    assert '"contradiction"' not in prompt
    assert "at most 7 rows" in prompt
    assert '{"conflicts": []}' in prompt


class CutOffGateway(FakeGateway):
    """The rules reading stops mid-row, as at the output limit."""

    async def dispatch(self, *, messages, role, budget_remaining_usd, cache_family, **kw):
        if messages[-1]["content"].startswith("Find contradictions"):
            self.prompts.append(messages[-1]["content"])
            whole = json.dumps({"conflicts": [CONFLICT]})
            return SimpleNamespace(content=whole[:-2] + ', {"quote_a": "The tim'), 0.0 + budget_remaining_usd - 0.01
        return await super().dispatch(messages=messages, role=role,
                                      budget_remaining_usd=budget_remaining_usd,
                                      cache_family=cache_family, **kw)


@pytest.mark.asyncio
async def test_a_cut_off_rules_reply_keeps_its_complete_rows_and_is_incomplete(spec_path):
    result = await _run(spec_path, CutOffGateway())

    conflicts = [f for f in result.findings if f.kind == spec_check.CONFLICT]
    assert len(conflicts) == 1 and conflicts[0].outcome == spec_check.DECIDED
    assert any("cut off after 1 complete row" in item for item in result.not_checked)
    assert _report(spec_path).startswith("<!-- spec-check incomplete ")


def test_salvage_keeps_only_complete_rows():
    text = '{"conflicts": [{"a": 1}, {"a": "x,]"}, {"a": "unterminated'
    assert spec_check._salvage_rows(text, "conflicts") == [{"a": 1}, {"a": "x,]"}]
    assert spec_check._salvage_rows('{"other": [{"a": 1}]', "conflicts") == []


@pytest.mark.asyncio
async def test_every_call_starts_with_the_same_system_message(spec_path):
    # lumina 01a255c8: the rules sat inside each user message after
    # call-specific text, and all six calls read 0 cached tokens.
    gateway = FakeGateway()
    await _run(spec_path, gateway)

    assert len(gateway.systems) > 3 and len(set(gateway.systems)) == 1
    assert "The age filter uses the age" in gateway.systems[0]
    assert not any("# Shared rules" in p for p in gateway.prompts)
    # Only the system message is the shared prefix, so the drift check
    # compares only that.
    assert set(gateway.stable) == {1}


class TimedGateway(FakeGateway):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.events: list[tuple[str, str]] = []

    async def dispatch(self, *, messages, role, budget_remaining_usd, cache_family, **kw):
        import asyncio
        self.events.append(("start", cache_family))
        await asyncio.sleep(0.01)
        out = await super().dispatch(messages=messages, role=role,
                                     budget_remaining_usd=budget_remaining_usd,
                                     cache_family=cache_family, **kw)
        self.events.append(("end", cache_family))
        return out


@pytest.mark.asyncio
async def test_a_primer_finishes_before_the_readings_start_together(spec_path):
    # lumina 01a25661: readings started 10 s after a first reading that took
    # three minutes all missed the cache; the cache is filled once a request
    # carrying the system message has finished.
    gateway = TimedGateway()
    await _run(spec_path, gateway, cache_warmup_seconds=5)

    assert gateway.events[:2] == [("start", "spec_check:primer"),
                                  ("end", "spec_check:primer")]
    assert gateway.events[2:4] == [("start", "spec_check:examples"),
                                   ("start", "spec_check:rules")]
    primer_system = gateway.systems[0]
    assert all(system == primer_system for system in gateway.systems)


@pytest.mark.asyncio
async def test_without_a_warm_up_no_primer_is_sent(spec_path):
    gateway = TimedGateway()
    await _run(spec_path, gateway, cache_warmup_seconds=0)

    assert [e for e, _ in gateway.events[:2]] == ["start", "start"]
    assert all(family != "spec_check:primer" for _, family in gateway.events)


@pytest.mark.asyncio
async def test_a_failed_primer_leaves_the_check_complete(spec_path):
    class PrimerFails(FakeGateway):
        async def dispatch(self, *, messages, **kw):
            if messages[-1]["content"].startswith("Reply with the JSON object"):
                raise RuntimeError("timeout")
            return await super().dispatch(messages=messages, **kw)

    await _run(spec_path, PrimerFails())

    assert "spec-check incomplete" not in _report(spec_path).split("\n")[0]


@pytest.mark.asyncio
async def test_conflicts_are_what_the_cap_cuts(spec_path):
    result = await _run(spec_path, FakeGateway(conflicts=[CONFLICT]), max_findings=2)

    outcomes = {f.kind: f.outcome for f in result.findings}
    assert outcomes[spec_check.CONFLICT] == spec_check.OVER_LIMIT
    assert "Over spec_check.max_findings, not confirmed (1)" in _report(spec_path)
    assert "Found and left unchanged" not in _report(spec_path)
    assert outcomes[spec_check.UNVERIFIABLE] == spec_check.MARKED
    assert outcomes[spec_check.WRONG] == spec_check.CORRECTED
    # Unconfirmed findings are unread work: the next run checks again.
    assert _report(spec_path).startswith("<!-- spec-check incomplete ")
    assert any("over spec_check.max_findings (2)" in i for i in result.not_checked)


OK_EXAMPLES = {"Age bucket": {"verdict": "ok"}, "People are quick": {"verdict": "ok"}}


@pytest.mark.asyncio
async def test_rows_the_reading_found_consistent_do_not_use_up_the_limit(spec_path):
    # Review of 2026-12-08: the cap was applied before the self-check, so
    # consistent rows at the top pushed a genuine contradiction out.
    consistent = {**CONFLICT, "quote_a": "Single user.", "both_can_hold": True}
    same = {**CONFLICT, "requires_a": "a 400", "requires_b": "A 400."}
    gateway = FakeGateway(examples=OK_EXAMPLES, conflicts=[consistent, same, CONFLICT])
    result = await _run(spec_path, gateway, max_findings=1)

    decided = [f for f in result.findings if f.outcome == spec_check.DECIDED]
    assert len(decided) == 1 and decided[0].quote_a == CONFLICT["quote_a"]
    assert result.count(spec_check.OVER_LIMIT) == 0


@pytest.mark.asyncio
async def test_genuine_rows_past_the_limit_are_kept_as_over_the_limit(spec_path):
    other = {**CONFLICT, "quote_b": "Single user."}
    result = await _run(spec_path, FakeGateway(examples=OK_EXAMPLES,
                                               conflicts=[CONFLICT, other]),
                        max_findings=1)

    over = [f for f in result.findings if f.outcome == spec_check.OVER_LIMIT]
    assert [f.quote_b for f in over] == ["Single user."]
    assert "Over spec_check.max_findings, not confirmed (1)" in _report(spec_path)


def test_a_dropped_copy_does_not_hide_one_still_to_confirm():
    dropped = spec_check.Finding(kind=spec_check.CONFLICT, quote_a="a rule", quote_b="b rule",
                                 outcome=spec_check.DROPPED)
    live = spec_check.Finding(kind=spec_check.CONFLICT, quote_a="b rule", quote_b="a rule")
    assert spec_check._unique([dropped, live]) == [live]


def _with_rows(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(spec_criteria.write_hand_checks(SPEC, rows))


OPEN_AGE = spec_criteria.HandCheck(
    "STORY-001", "Age bucket", spec_criteria.OPEN_CONTRADICTION, "turns 17")
OPEN_RULES = spec_criteria.HandCheck(
    "", f"{CONFLICT['quote_b']} / {CONFLICT['quote_a']}",
    spec_criteria.OPEN_CONTRADICTION, "first request")
OPEN_GONE = spec_criteria.HandCheck(
    "STORY-001", "A criterion since removed", spec_criteria.OPEN_CONTRADICTION, "-")


@pytest.mark.asyncio
async def test_an_open_contradiction_not_raised_again_stays(spec_path):
    # Review of 2026-12-08: a row was erased whenever its story was read
    # again, so a run whose first reading did not raise it lost it.
    _with_rows(spec_path, [OPEN_AGE, OPEN_RULES, OPEN_GONE])
    await _run(spec_path, FakeGateway(examples=OK_EXAMPLES))

    rows = spec_criteria.parse_hand_checks(_read(spec_path))
    assert OPEN_AGE in rows and OPEN_RULES in rows
    # A row whose story no longer has that criterion goes.
    assert OPEN_GONE not in rows


@pytest.mark.asyncio
async def test_an_open_contradiction_this_check_settles_goes(spec_path):
    _with_rows(spec_path, [OPEN_AGE, OPEN_RULES])
    await _run(spec_path, FakeGateway(conflicts=[CONFLICT]))

    rows = spec_criteria.parse_hand_checks(_read(spec_path))
    assert OPEN_AGE not in rows      # corrected
    assert OPEN_RULES not in rows    # decided, quotations in the other order


@pytest.mark.asyncio
async def test_an_open_contradiction_a_second_reading_rejects_goes(spec_path):
    _with_rows(spec_path, [OPEN_AGE])
    await _run(spec_path, FakeGateway(wrong_holds=True))

    assert OPEN_AGE not in spec_criteria.parse_hand_checks(_read(spec_path))


@pytest.mark.parametrize("reading, fault", [
    ({"fault": "input", "follows_rules": False}, spec_check.FAULT_INPUT),
    ({"follows_rules": True, "tests_title": False}, spec_check.FAULT_INPUT),
    ({"tests_title": False}, spec_check.FAULT_INPUT),
    ({"follows_rules": False, "tests_title": True}, spec_check.FAULT_RESULT),
    ({"follows_rules": False, "tests_title": False}, "fallback"),
    (None, "fallback"),
])
def test_the_fault_follows_the_verdicts_when_it_is_not_named(reading, fault):
    assert spec_check._fault_of(reading, "fallback") == fault


@pytest.mark.asyncio
async def test_a_short_quotation_from_the_criterion_itself_is_evidence(spec_path):
    gateway = FakeGateway(examples={"Age bucket": {**WRONG_ROW, "quote_example": "2010"}})
    result = await _run(spec_path, gateway)

    assert {f.title: f.outcome for f in result.findings}["Age bucket"] == spec_check.CORRECTED


@pytest.mark.asyncio
async def test_a_reading_that_succeeds_on_its_retry_leaves_the_check_complete(spec_path):
    class FirstReadingFails(FakeGateway):
        failed_once = False

        async def dispatch(self, *, messages, **kw):
            if (messages[-1]["content"].startswith("Find acceptance criteria")
                    and not self.failed_once):
                self.failed_once = True
                raise RuntimeError("timeout")
            return await super().dispatch(messages=messages, **kw)

    result = await _run(spec_path, FirstReadingFails())

    assert not result.not_checked
    assert "spec-check incomplete" not in _report(spec_path).split("\n")[0]


@pytest.mark.asyncio
async def test_a_failed_confirmation_still_makes_the_check_incomplete(spec_path):
    class ConfirmFails(FakeGateway):
        async def dispatch(self, *, messages, **kw):
            if messages[-1]["content"].startswith("Can an automated build"):
                raise RuntimeError("timeout")
            return await super().dispatch(messages=messages, **kw)

    await _run(spec_path, ConfirmFails())

    assert _report(spec_path).startswith("<!-- spec-check incomplete ")


@pytest.mark.asyncio
async def test_a_slow_primer_is_awaited_and_its_cost_counted(spec_path):
    # Review of cf14b7b: a cancelled primer is still billed, and its cost
    # never came off the budget.
    import asyncio

    class SlowPrimer(FakeGateway):
        async def dispatch(self, *, messages, **kw):
            if messages[-1]["content"].startswith("Reply with the JSON object"):
                await asyncio.sleep(0.3)
                return SimpleNamespace(content="{}"), kw["budget_remaining_usd"] - 0.5
            return await super().dispatch(messages=messages, **kw)

    gateway = SlowPrimer()
    result = await asyncio.wait_for(_run(spec_path, gateway, cache_warmup_seconds=0.05), 10)

    calls = len([p for p in gateway.prompts if not p.startswith("Reply with")])
    assert result.budget_remaining_usd == pytest.approx(5.0 - 0.5 - 0.01 * calls)
    assert "spec-check incomplete" not in _report(spec_path).split("\n")[0]


@pytest.mark.asyncio
async def test_the_readers_are_told_unmentioned_values_are_open(spec_path):
    gateway = FakeGateway()
    await _run(spec_path, gateway)

    for start in ("You are checking", "Decide whether"):
        assert all("open, not empty" in p for p in gateway.prompts if p.startswith(start))
    rules = next(p for p in gateway.prompts if p.startswith("Find contradictions"))
    assert "Scenario: Age bucket" not in rules and "contact born 2010" not in rules


@pytest.mark.asyncio
async def test_only_the_whole_specification_reading_leaves_the_planning_role(spec_path):
    gateway = FakeGateway()
    await _run(spec_path, gateway)

    others = {r for f, r in gateway.roles if f != "spec_check:rules"}
    assert dict(gateway.roles)["spec_check:rules"] == "decomposition_reviewer"
    assert others == {"planning"}


@pytest.mark.asyncio
async def test_each_contradiction_sees_what_was_already_decided(spec_path):
    again = {**CONFLICT, "quote_a": "The timezone column has default",
             "quote_b": "no saved timezone returns 400"}
    gateway = FakeGateway(conflicts=[CONFLICT, again])
    await _run(spec_path, gateway)

    confirms = [p for p in gateway.prompts if p.startswith("Can one implementation")]
    assert "Decisions already recorded" not in confirms[0]
    assert CONFLICT["decision"] in confirms[1].split("Decisions already recorded")[1]


@pytest.mark.asyncio
async def test_report_mode_changes_nothing(spec_path):
    result = await _run(spec_path, FakeGateway(conflicts=[CONFLICT]), mode="report")

    assert not result.changed and _read(spec_path) == SPEC
    assert result.count(spec_check.REPORTED) == 3


@pytest.mark.asyncio
async def test_an_unchanged_specification_is_not_checked_twice(spec_path):
    await _run(spec_path, FakeGateway())
    again = FakeGateway()
    result = await _run(spec_path, again)

    assert not again.prompts and "not changed" in result.skipped


@pytest.mark.asyncio
async def test_a_failed_call_is_retried_next_run_and_changes_nothing(spec_path):
    result = await _run(spec_path, FakeGateway(fail=True))

    assert _read(spec_path) == SPEC and len(result.not_checked) == 4
    again = FakeGateway()
    await _run(spec_path, again)
    assert again.prompts


@pytest.mark.asyncio
async def test_windows_line_endings_survive(spec_path):
    with open(spec_path, "w", encoding="utf-8", newline="") as fh:
        fh.write(SPEC.replace("\n", "\r\n"))
    await _run(spec_path, FakeGateway(conflicts=[CONFLICT]))

    text = _read(spec_path)
    assert "ASM-002" in text and "People are quick" in text
    assert text.count("\n") == text.count("\r\n")


def test_the_by_hand_table_reads_back_and_can_be_removed():
    rows = [spec_criteria.HandCheck("STORY-001", "a | b", "external-service", "x\ny"),
            spec_criteria.HandCheck("", "rules", spec_criteria.OPEN_CONTRADICTION)]
    written = spec_criteria.write_hand_checks(SPEC, rows)

    assert spec_criteria.parse_hand_checks(written) == [
        spec_criteria.HandCheck("STORY-001", "a | b", "external-service", "x y"), rows[1]]
    assert spec_criteria.write_hand_checks(written, []) == SPEC
    assert spec_reconciler.parse_spec_requirements(written)["stories"] == (
        spec_reconciler.parse_spec_requirements(SPEC)["stories"])


def test_a_criterion_checked_by_hand_is_left_out_of_the_build(spec_path):
    ws = os.path.dirname(os.path.dirname(spec_path))
    rows = [spec_criteria.HandCheck("STORY-001", "Empty list", "external-service", "x")]
    app = story_state.app_name_for_workspace(ws)
    conn = story_state.open_story_db(workspace_path=ws)
    spec_reconciler.reconcile_workspace_from_spec(conn, app, spec_path)
    with open(spec_path, "w", encoding="utf-8") as fh:
        fh.write(spec_criteria.write_hand_checks(SPEC, rows))

    spec_criteria.sync_workspace(ws)

    assert [r["ac_key"] for r in story_state.manual_criteria(conn, app)] == ["STORY-001.AC-2"]
    assert "STORY-001.AC-2" not in {
        r["ac_key"] for r in story_state.acs_without_verifying_test(conn, app)}
    context = gather_story_acceptance_context(ws, "STORY-001")
    assert [a["ac_key"] for a in context.acceptance_criteria] == ["STORY-001.AC-1"]
    assert "checked by hand:\n- Empty list" in context.criteria_as_specified
    assert audit_workspace(ws).total_acs == 2
    os.makedirs(os.path.join(ws, "frontend"))
    with open(os.path.join(ws, "frontend", "App.tsx"), "w", encoding="utf-8") as fh:
        fh.write("export default () => null\n")
    assert "STORY-001.AC-2" not in screen_criteria.sync_checks(ws)

    # removing the row gives the criterion back to the build
    with open(spec_path, "w", encoding="utf-8") as fh:
        fh.write(SPEC)
    spec_criteria.sync_workspace(ws)
    assert not story_state.manual_criteria(conn, app)
    conn.close()


def test_the_test_writer_gets_the_shared_rules_not_just_the_title(spec_path):
    rules = _cross_cutting_rules(os.path.dirname(os.path.dirname(spec_path)))

    assert "age the contact turns" in rules and "ASM-001" in rules
    assert "TEST-1" not in rules and "Age bucket" not in rules
    cut = _cross_cutting_rules(os.path.dirname(os.path.dirname(spec_path)), max_chars=160)
    assert "ASM-001" in cut  # decisions survive a cut


@pytest.mark.parametrize("kind,code", [("external-service", 0), (spec_criteria.OPEN_CONTRADICTION, 1)])
def test_only_an_open_contradiction_makes_the_run_partial(spec_path, capsys, kind, code):
    with open(spec_path, "w", encoding="utf-8") as fh:
        fh.write(spec_criteria.write_hand_checks(
            SPEC, [spec_criteria.HandCheck("STORY-001", "Empty list", kind)]))
    final: dict = {"node_state": {}}

    cli._report_hand_checks(final, os.path.dirname(os.path.dirname(spec_path)), "build")

    assert "STORY-001: Empty list" in capsys.readouterr().out
    assert cli._resolve_cli_exit_code(graph_exit_code=0, final_state=final) == code


def test_the_shipped_configuration_is_accepted():
    with open(os.path.join(os.path.dirname(__file__), "..", "config", "config.json")) as fh:
        settings = spec_check.CheckSettings.from_config(json.load(fh))
    assert settings == spec_check.CheckSettings()


# ---------------------------------------------------------------------------
# A wrong example whose fault is in its input (lumina 01a255c8)
# ---------------------------------------------------------------------------

INPUT_SPEC = """# Spec

## Epic: EPIC-001 — App

## Product decisions

| R1 | Contact ids are UUIDs; a request with an id that is not a UUID returns 422. |

## Feature: FEAT-001 — Directory

### Story: STORY-001 — Read

**Acceptance Criteria:**

```gherkin
Scenario: Missing contact returns not found
  Given no contact with id "missing-999" exists
  When the client requests GET /api/contacts/missing-999
  Then the response status is 404
```
"""

UUID = "6f1c2a9e-0000-4000-8000-000000000000"
INPUT_FIXED = (f'Given no contact with id "{UUID}" exists\n'
               f"When the client requests GET /api/contacts/{UUID}\n"
               "Then the response status is 404")
RESULT_FIXED = ('Given no contact with id "missing-999" exists\n'
                "When the client requests GET /api/contacts/missing-999\n"
                "Then the response status is 422")


class InputGateway(FakeGateway):
    def __init__(self, first_fault="input", second_fault="input", first_steps=INPUT_FIXED):
        super().__init__(examples={"Missing contact returns not found": {
            "verdict": "wrong_expectation", "working": "not a UUID", "fault": first_fault,
            "quote_rule": "a request with an id that is not a UUID returns 422",
            "quote_example": "missing-999", "corrected_steps": first_steps}})
        self.second_fault = second_fault

    def _answer(self, prompt):
        if prompt.startswith("Decide whether one example is right"):
            example = prompt.split("# Example")[1]
            if "missing-999" not in example:
                return {"follows_rules": True, "tests_title": True}
            if "422" in example:
                return {"follows_rules": True, "tests_title": False,
                        "working": "tests a malformed id"}
            row = {"follows_rules": False, "tests_title": False, "required_result": "422"}
            return {**row, "fault": self.second_fault} if self.second_fault else row
        if prompt.startswith("A value in this example's input"):
            return {"corrected_steps": INPUT_FIXED}
        if prompt.startswith("Correct the expected result"):
            return {"corrected_steps": RESULT_FIXED}
        return super()._answer(prompt)


@pytest.fixture
def input_spec(tmp_path):
    docs = tmp_path / "app" / "docs"
    docs.mkdir(parents=True)
    path = docs / "SPEC_REQUIREMENTS.md"
    path.write_text(INPUT_SPEC, encoding="utf-8")
    return str(path)


@pytest.mark.asyncio
async def test_an_input_fault_changes_only_the_value_and_keeps_the_result(input_spec):
    result = await _run(input_spec, InputGateway())

    [finding] = result.findings
    assert finding.outcome == spec_check.CORRECTED and finding.fault == spec_check.FAULT_INPUT
    assert _steps(input_spec, "Missing contact returns not found") == INPUT_FIXED
    assert "Fault: in the input" in _report(input_spec)


@pytest.mark.asyncio
async def test_the_second_reading_decides_the_fault_and_a_result_correction_is_not_used(input_spec):
    gateway = InputGateway(first_fault="result", first_steps=RESULT_FIXED)
    result = await _run(input_spec, gateway)

    assert result.findings[0].outcome == spec_check.CORRECTED
    assert _steps(input_spec, "Missing contact returns not found") == INPUT_FIXED
    assert any(p.startswith("A value in this example's input") for p in gateway.prompts)


@pytest.mark.asyncio
async def test_a_result_correction_that_no_longer_tests_the_title_turns_to_the_input(input_spec):
    gateway = InputGateway(first_fault="result", second_fault="", first_steps=RESULT_FIXED)
    result = await _run(input_spec, gateway)

    assert result.findings[0].outcome == spec_check.CORRECTED
    assert result.findings[0].fault == spec_check.FAULT_INPUT
    assert _steps(input_spec, "Missing contact returns not found") == INPUT_FIXED


@pytest.mark.asyncio
async def test_an_input_correction_that_rewords_a_step_is_refused(input_spec):
    reworded = INPUT_FIXED.replace("Given no contact", "Given there is no contact")
    gateway = InputGateway(first_steps=reworded)
    orig = gateway._answer

    def answer(prompt):
        if prompt.startswith("A value in this example's input"):
            return {"corrected_steps": reworded}
        return orig(prompt)
    gateway._answer = answer
    result = await _run(input_spec, gateway)

    assert result.findings[0].outcome == spec_check.OPEN
    assert "wording" in result.findings[0].note
    assert "missing-999" in _steps(input_spec, "Missing contact returns not found")


def test_example_correction_refusal_accepts_either_half_but_not_both():
    old = spec_criteria.Criterion(
        title="Missing contact returns not found",
        detail=INPUT_SPEC.split("```gherkin\n")[1].split("```")[0]
        .split("\n", 1)[1].replace("  ", "").strip())
    assert spec_criteria.example_correction_refusal(old, INPUT_FIXED) == ""
    assert spec_criteria.example_correction_refusal(old, RESULT_FIXED) == ""
    both = INPUT_FIXED.replace("404", "422")
    assert "as an input correction" in spec_criteria.example_correction_refusal(old, both)


# ---------------------------------------------------------------------------
# Steps written as a bulleted list, and a value the expected result repeats
# (lumina 01a25661)
# ---------------------------------------------------------------------------

BULLET_SPEC = """# Spec

## Epic: EPIC-001 — App

## Product decisions

| R1 | Contact ids are UUIDs. |

## Feature: FEAT-001 — Directory

### Story: STORY-001 — Delete

**Acceptance Criteria:**

**Scenario: Confirmed deletion removes the record**
- Given a contact exists with `id=bc2`
- When the user confirms the deletion
- Then the request is sent to `DELETE /api/v1/birthdays/bc2`
- And the system returns HTTP 204

**Scenario: Unknown id returns not found**
- Given no contact exists with `id=missing-id`
- When the user sends `DELETE /api/v1/birthdays/missing-id`
- Then the system returns HTTP 404 with error code `NOT_FOUND`
"""

DELETE_FIXED = ("Given a contact exists with `id=" + UUID + "`\n"
                "When the user confirms the deletion\n"
                "Then the request is sent to `DELETE /api/v1/birthdays/" + UUID + "`\n"
                "And the system returns HTTP 204")
MISSING_FIXED = ("Given no contact exists with `id=" + UUID + "`\n"
                 "When the user sends `DELETE /api/v1/birthdays/" + UUID + "`\n"
                 "Then the system returns HTTP 404 with error code `NOT_FOUND`")


def _criterion(spec, title):
    for story in spec_reconciler.parse_spec_requirements(spec)["stories"]:
        for criterion in story["criteria"]:
            if criterion.title == title:
                return criterion
    raise AssertionError(title)


def test_an_input_correction_of_bulleted_steps_may_drop_the_bullets():
    old = _criterion(BULLET_SPEC, "Unknown id returns not found")
    assert old.detail.startswith("- Given")
    assert spec_criteria.input_correction_refusal(old, MISSING_FIXED) == ""


def test_a_result_correction_of_bulleted_steps_may_drop_the_bullets():
    old = _criterion(BULLET_SPEC, "Unknown id returns not found")
    new = old.detail.replace("- ", "").replace("404 with error code `NOT_FOUND`",
                                               "400 with error code `INVALID_ID`")
    assert spec_criteria.correction_refusal(old, new) == ""


def test_a_value_the_expected_result_repeats_changes_there_too():
    old = _criterion(BULLET_SPEC, "Confirmed deletion removes the record")
    assert spec_criteria.input_correction_refusal(old, DELETE_FIXED) == ""


def test_a_repeated_value_left_unchanged_in_the_result_is_refused():
    old = _criterion(BULLET_SPEC, "Confirmed deletion removes the record")
    kept = DELETE_FIXED.replace("birthdays/" + UUID, "birthdays/bc2")
    assert "must change there the same way" in spec_criteria.input_correction_refusal(old, kept)


def test_an_input_correction_may_not_change_the_result_otherwise():
    old = _criterion(BULLET_SPEC, "Confirmed deletion removes the record")
    changed = DELETE_FIXED.replace("HTTP 204", "HTTP 200")
    assert "beyond the input values" in spec_criteria.input_correction_refusal(old, changed)


def test_one_value_changed_into_two_is_refused():
    old = spec_criteria.Criterion(
        title="t", detail="Given a contact `bc2`\nAnd another contact `bc2`\nThen it works")
    new = "Given a contact `x1`\nAnd another contact `y2`\nThen it works"
    assert "two different values" in spec_criteria.input_correction_refusal(old, new)


def test_a_value_inside_a_longer_one_is_not_substituted():
    old = spec_criteria.Criterion(
        title="t", detail="Given a contact `bc2`\nThen the list shows `bc20` and `bc2`")
    good = "Given a contact `bc3`\nThen the list shows `bc20` and `bc3`"
    bad = "Given a contact `bc3`\nThen the list shows `bc30` and `bc3`"
    assert spec_criteria.input_correction_refusal(old, good) == ""
    assert spec_criteria.input_correction_refusal(old, bad) != ""


@pytest.mark.parametrize("detail, new, why", [
    # A decimal is one value, changed everywhere it is repeated.
    ("Given an amount of 10.50\nThen the total is 10.50",
     "Given an amount of 10.75\nThen the total is 10.75", ""),
    ("Given an amount of 10.50\nThen the total is 10.50",
     "Given an amount of 10.75\nThen the total is 10.50", "must change there the same way"),
    # So is a time.
    ("Given the reminder time is 09:30\nThen a reminder is sent at 09:30",
     "Given the reminder time is 10:00\nThen a reminder is sent at 10:00", ""),
    # A short number may recur in the result by coincidence and stay.
    ("Given 3 contacts\nWhen the page loads\nThen page 3 of 30 is shown",
     "Given 4 contacts\nWhen the page loads\nThen page 3 of 30 is shown", ""),
    # The request method is the request, not a value.
    ("Given a contact `bc2`\nWhen the user sends `DELETE /x/bc2`\nThen 404",
     "Given a contact `bc2`\nWhen the user sends `GET /x/bc2`\nThen 404", "request method"),
    # Two values may not become one.
    ("Given a contact `bc2`\nAnd a contact `bc7`\nThen both are listed",
     "Given a contact `bc3`\nAnd a contact `bc3`\nThen both are listed", "the same value"),
    # Two changes inside one quoted value are two changes, both carried through.
    ("Given a note `users/bc2/notes/n1`\nThen `GET /users/bc2/notes/n1` returns 200",
     "Given a note `users/bc3/notes/n2`\nThen `GET /users/bc3/notes/n2` returns 200", ""),
    ("Given a note `users/bc2/notes/n1`\nThen `GET /users/bc2/notes/n1` returns 200",
     "Given a note `users/bc3/notes/n2`\nThen `GET /users/bc3/notes/n1` returns 200",
     "must change there the same way"),
    # A value changed in one step and kept in another is two values now.
    ("Given a contact `bc2`\nAnd a note for `bc2`\nThen it is listed",
     "Given a contact `bc3`\nAnd a note for `bc2`\nThen it is listed", "keeps it in another"),
])
def test_input_corrections_change_whole_values_consistently(detail, new, why):
    refusal = spec_criteria.input_correction_refusal(
        spec_criteria.Criterion(title="t", detail=detail), new)
    if why:
        assert why in refusal
    else:
        assert refusal == ""


def test_a_correction_without_bullets_is_written_as_a_list():
    text, applied, refused = spec_criteria.rewrite(
        BULLET_SPEC, {("STORY-001", "Unknown id returns not found"): MISSING_FIXED},
        refusal=spec_criteria.example_correction_refusal)

    assert not refused and applied
    detail = _criterion(text, "Unknown id returns not found").detail
    assert detail.split("\n") == ["- " + line for line in MISSING_FIXED.split("\n")]
    assert _criterion(text, "Confirmed deletion removes the record").detail.startswith("- Given")


class BulletGateway(FakeGateway):
    """The model's quotation and corrections leave the bullets out."""

    def __init__(self):
        super().__init__(examples={
            "Unknown id returns not found": {
                "verdict": "wrong_expectation", "working": "not a UUID", "fault": "input",
                "quote_rule": "Contact ids are UUIDs.",
                "quote_example": ("Given no contact exists with `id=missing-id` When the "
                                  "user sends `DELETE /api/v1/birthdays/missing-id`"),
                "corrected_steps": MISSING_FIXED},
            "Confirmed deletion removes the record": {
                "verdict": "wrong_expectation", "working": "not a UUID", "fault": "input",
                "quote_rule": "Contact ids are UUIDs.",
                "quote_example": "Given a contact exists with `id=bc2`",
                "corrected_steps": DELETE_FIXED}})

    def _answer(self, prompt):
        if prompt.startswith("Decide whether one example is right"):
            example = prompt.split("# Example")[1]
            if UUID in example:
                return {"follows_rules": True, "tests_title": True}
            return {"follows_rules": False, "tests_title": False, "fault": "input",
                    "required_result": "a UUID id"}
        return super()._answer(prompt)


@pytest.mark.asyncio
async def test_bulleted_examples_with_input_faults_are_corrected(tmp_path):
    docs = tmp_path / "app" / "docs"
    docs.mkdir(parents=True)
    path = docs / "SPEC_REQUIREMENTS.md"
    path.write_text(BULLET_SPEC, encoding="utf-8")

    result = await _run(str(path), BulletGateway())

    assert {f.outcome for f in result.findings} == {spec_check.CORRECTED}
    text = _read(str(path))
    assert "bc2" not in text and "missing-id" not in text
    assert f"- Then the request is sent to `DELETE /api/v1/birthdays/{UUID}`" in text


# ---------------------------------------------------------------------------
# The rules reading states each side's requirement and its own verdict
# (lumina 01a25661: 26 of 32 rows were pairs its own working said agree)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rows_the_reading_itself_found_consistent_are_not_confirmed(spec_path):
    agrees = {**CONFLICT, "quote_b": "Single user.", "both_can_hold": True}
    same = {**CONFLICT,
            "quote_a": "The age filter uses the age the contact turns on their next birthday.",
            "quote_b": "Single user.",
            "requires_a": "HTTP 400", "requires_b": "http 400", "both_can_hold": False}
    real = {**CONFLICT, "requires_a": "UTC is used", "requires_b": "HTTP 400",
            "both_can_hold": False}
    gateway = FakeGateway(conflicts=[agrees, same, real])
    result = await _run(spec_path, gateway)

    notes = sorted(f.note for f in result.findings
                   if f.kind == spec_check.CONFLICT and f.outcome == spec_check.DROPPED)
    assert notes == ["its two statements require the same result",
                     "the reading itself found both can hold"]
    confirms = [p for p in gateway.prompts if p.startswith("Can one implementation")]
    assert len(confirms) == 1
    rules = next(p for p in gateway.prompts if p.startswith("Find contradictions"))
    assert '"both_can_hold"' in rules and '"requires_a"' in rules


# ---------------------------------------------------------------------------
# Review of cf14b7b
# ---------------------------------------------------------------------------


class _Fails(FakeGateway):
    """Fails every call whose prompt starts with one of ``prefixes``."""

    def __init__(self, *prefixes, **kw):
        super().__init__(**kw)
        self.prefixes = prefixes

    async def dispatch(self, *, messages, **kw):
        if messages[-1]["content"].startswith(self.prefixes):
            raise RuntimeError("timeout")
        return await super().dispatch(messages=messages, **kw)


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["Decide whether one example", "Correct the expected"])
async def test_a_failed_call_does_not_settle_an_open_row(spec_path, prefix):
    # A failed second reading was taken as one that found the example right,
    # and the open row was removed.
    _with_rows(spec_path, [OPEN_AGE])
    gateway = _Fails(prefix, examples={"Age bucket": {**WRONG_ROW, "corrected_steps": ""}})
    result = await _run(spec_path, gateway)

    age = next(f for f in result.findings if f.title == "Age bucket")
    assert age.outcome == spec_check.FAILED and "checked again next run" in age.note
    assert OPEN_AGE in spec_criteria.parse_hand_checks(_read(spec_path))
    assert not result.complete
    assert "Not finished: a call failed" in _report(spec_path)


@pytest.mark.asyncio
async def test_a_failed_rules_confirmation_keeps_the_open_rules_row(spec_path):
    _with_rows(spec_path, [OPEN_RULES])
    await _run(spec_path, _Fails("Can one implementation", conflicts=[CONFLICT]))

    assert OPEN_RULES in spec_criteria.parse_hand_checks(_read(spec_path))


@pytest.mark.asyncio
async def test_an_open_row_goes_once_a_person_changes_the_criterion(spec_path):
    # An open row now records the criterion as it was checked; a person who
    # fixes the steps (keeping the title) is no longer stuck with the row.
    result = await _run(spec_path, FakeGateway(corrected_ok=False))
    row = next(r for r in spec_criteria.parse_hand_checks(_read(spec_path))
               if r.title == "Age bucket")
    assert spec_criteria.hand_fingerprint(row.why)
    assert result.count(spec_check.OPEN) == 1

    fixed = _read(spec_path).replace(
        "Then the contact born 2010 is returned", "Then the contact born 2010 is not returned")
    with open(spec_path, "w", encoding="utf-8") as fh:
        fh.write(fixed)
    await _run(spec_path, FakeGateway(examples=OK_EXAMPLES))

    assert not [r for r in spec_criteria.parse_hand_checks(_read(spec_path))
                if r.title == "Age bucket"]


@pytest.mark.asyncio
async def test_an_open_row_stays_while_the_criterion_is_unchanged(spec_path):
    await _run(spec_path, FakeGateway(corrected_ok=False))
    # Anything else in the specification changes, so it is checked again.
    with open(spec_path, "a", encoding="utf-8") as fh:
        fh.write("\nA note.\n")
    await _run(spec_path, FakeGateway(examples=OK_EXAMPLES))

    assert [r for r in spec_criteria.parse_hand_checks(_read(spec_path))
            if r.title == "Age bucket"]


@pytest.mark.asyncio
async def test_a_rules_row_goes_when_a_statement_is_gone(spec_path):
    _with_rows(spec_path, [OPEN_RULES])
    text = _read(spec_path).replace(
        "A request with no header and no saved timezone returns 400.",
        "A request with no header uses the saved timezone.")
    with open(spec_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    await _run(spec_path, FakeGateway(examples=OK_EXAMPLES))

    assert OPEN_RULES not in spec_criteria.parse_hand_checks(_read(spec_path))


@pytest.mark.asyncio
async def test_a_quotation_only_in_the_checks_own_output_is_not_evidence(spec_path):
    _with_rows(spec_path, [spec_criteria.HandCheck(
        "STORY-001", "Empty list", "external-service", "the rule nobody wrote down")])
    gateway = FakeGateway(examples={"Age bucket": {
        **WRONG_ROW, "quote_rule": "the rule nobody wrote down"}})
    result = await _run(spec_path, gateway)

    age = next(f for f in result.findings if f.title == "Age bucket")
    assert age.outcome == spec_check.DROPPED


@pytest.mark.asyncio
async def test_a_common_word_is_not_a_quotation_of_the_example(spec_path):
    gateway = FakeGateway(examples={"Age bucket": {**WRONG_ROW, "quote_example": "the"}})
    result = await _run(spec_path, gateway)

    age = next(f for f in result.findings if f.title == "Age bucket")
    assert age.outcome == spec_check.DROPPED


DUPLICATE_SPEC = SPEC.replace(
    "> Scenario: Empty list\n>   Given no contacts",
    "> Scenario: Age bucket\n>   Given no contacts")


@pytest.mark.asyncio
async def test_criteria_sharing_a_title_are_each_examined_and_not_lost(spec_path, caplog):
    with open(spec_path, "w", encoding="utf-8") as fh:
        fh.write(DUPLICATE_SPEC)
    result = await _run(spec_path, FakeGateway())

    assert "more than one criterion titled 'Age bucket'" in caplog.text
    age = [f for f in result.findings if f.title == "Age bucket"]
    # Its correction cannot be written by title: it stays open, and says so.
    assert any(f.outcome == spec_check.OPEN and "more than one criterion" in f.note
               for f in age)
    assert "is returned" in _read(spec_path)


@pytest.mark.asyncio
async def test_a_check_with_decisions_covers_one_without(spec_path):
    await _run(spec_path, FakeGateway(), decide=True)
    again = FakeGateway()
    result = await _run(spec_path, again, decide=False)

    assert not again.prompts and "not changed" in result.skipped
    assert "decide=true" in _report(spec_path).split("\n")[0]


@pytest.mark.asyncio
async def test_a_check_without_decisions_does_not_cover_one_with(spec_path):
    await _run(spec_path, FakeGateway(), decide=False)
    again = FakeGateway()
    await _run(spec_path, again, decide=True)

    assert again.prompts


@pytest.mark.asyncio
async def test_a_changed_product_specification_is_checked_again(spec_path):
    await spec_check.check_spec(spec_path, FakeGateway(), 5.0,
                                settings=spec_check.CheckSettings(), product_spec="v1")
    again = FakeGateway()
    await spec_check.check_spec(spec_path, again, 5.0,
                                settings=spec_check.CheckSettings(), product_spec="v2")
    assert again.prompts


@pytest.mark.asyncio
async def test_an_unchanged_specification_that_never_finishes_is_not_paid_for_forever(spec_path):
    for _ in range(2):
        gateway = _Fails("Can an automated build")
        result = await _run(spec_path, gateway, max_incomplete_runs=2)
        assert gateway.prompts and not result.complete
    assert "runs=2" in _report(spec_path).split("\n")[0]
    third = FakeGateway()
    result = await _run(spec_path, third, max_incomplete_runs=2)
    assert not third.prompts and "without finishing" in result.skipped
    # 0 keeps asking.
    fourth = FakeGateway()
    await _run(spec_path, fourth, max_incomplete_runs=0)
    assert fourth.prompts


@pytest.mark.asyncio
async def test_a_skipped_check_is_reported_as_an_event(spec_path, monkeypatch):
    events = []
    monkeypatch.setattr("harness.observability.emit_event",
                        lambda name, **kw: events.append((name, kw)))
    await _run(spec_path, FakeGateway(), enabled=False)

    assert events and events[0][0] == "spec_check"
    assert events[0][1]["skipped"] == "spec_check.enabled is false"


@pytest.mark.asyncio
async def test_spending_is_counted_when_the_check_fails_part_way(spec_path, monkeypatch):
    async def spend_then_fail(model, *a, **kw):
        await model.ask("Reply with the JSON object {} and nothing else.", "x")
        raise RuntimeError("bug")

    monkeypatch.setattr(spec_check, "_confirm_wrong", spend_then_fail)
    result = await _run(spec_path, FakeGateway())
    assert result.skipped.startswith("failed")
    assert result.budget_remaining_usd < 5.0


@pytest.mark.asyncio
async def test_report_mode_keeps_why_a_finding_was_left(spec_path):
    result = await _run(spec_path, FakeGateway(corrected_ok=False), mode="report")

    age = next(f for f in result.findings if f.title == "Age bucket")
    assert age.outcome == spec_check.REPORTED
    assert age.note.startswith("report only; would be open (no correction was accepted")


@pytest.mark.asyncio
async def test_an_open_finding_shows_its_last_attempt_not_a_correction(spec_path):
    await _run(spec_path, FakeGateway(corrected_ok=False))

    report = _report(spec_path)
    assert "Last proposed correction (not accepted):" in report
    assert "\nCorrection:" not in report


NUMBERED = SPEC.replace("## Assumptions and dependencies", "## 9. Assumptions and Dependencies") \
    .replace("## Traceability matrix", "## 8. Traceability Matrix")


@pytest.mark.asyncio
async def test_numbered_sections_are_recognised(spec_path):
    with open(spec_path, "w", encoding="utf-8") as fh:
        fh.write(NUMBERED)
    gateway = FakeGateway(conflicts=[CONFLICT])
    await _run(spec_path, gateway)

    text = _read(spec_path)
    assert text.count("Assumptions") == 1
    section = text.split("## 9. Assumptions and Dependencies")[1].split("---")[0]
    assert "ASM-002" in section
    # The traceability matrix is no story's text.
    assert not any("Story ID" in p for p in gateway.prompts
                   if p.startswith(("Find acceptance", "Decide whether")))
    # The by-hand table goes before the numbered matrix.
    assert text.index("## Checked by hand") < text.index("## 8. Traceability Matrix")


ONE_LINE_SPEC = SPEC.replace(
    "> Scenario: Empty list\n>   Given no contacts\n>   When the page loads\n"
    ">   Then the screen says \"Nobody\"\n", "")


class OneLine(FakeGateway):
    def _answer(self, prompt):
        if prompt.startswith("Find acceptance criteria"):
            ids = re.findall(r"^(C\d+): (.+)$", prompt, re.M)
            return {"results": [
                {"id": i, "verdict": "wrong_expectation", "working": "turns 17",
                 "quote_rule": WRONG_ROW["quote_rule"], "quote_example": "18-30",
                 "corrected_steps": ""}
                if t.startswith("A contact born 2010") else {"id": i, "verdict": "ok"}
                for i, t in ids]}
        if prompt.startswith("This one-line acceptance criterion is wrong"):
            return {"corrected_steps": "A contact born 2010 is not in the 18-30 filter"}
        if prompt.startswith("Decide whether one example is right"):
            right = "is not in the 18-30" in prompt
            return {"follows_rules": right, "tests_title": True, "required_result": "-"}
        return super()._answer(prompt)


@pytest.mark.asyncio
async def test_a_one_line_criterion_can_be_corrected(tmp_path):
    docs = tmp_path / "app" / "docs"
    docs.mkdir(parents=True)
    path = docs / "SPEC_REQUIREMENTS.md"
    path.write_text("""# Spec

## Product decisions

The age filter uses the age the contact turns on their next birthday.

## Feature: FEAT-001 — Directory

### Story: STORY-001 — Filter

**Acceptance Criteria:**

- A contact born 2010 is in the 18-30 filter
- The filter has a reset button
""", encoding="utf-8")
    result = await _run(str(path), OneLine())

    finding = next(f for f in result.findings if f.kind == spec_check.WRONG)
    assert finding.outcome == spec_check.CORRECTED, finding.note
    assert "- A contact born 2010 is not in the 18-30 filter" in path.read_text()


def test_restamp_carries_a_finished_check_over_a_confirmed_edit(spec_path):
    import asyncio
    asyncio.run(_run(spec_path, FakeGateway(examples=OK_EXAMPLES)))
    before = _read(spec_path)
    after = before.replace("the screen says", "the page says")
    with open(spec_path, "w", encoding="utf-8") as fh:
        fh.write(after)

    assert spec_check.restamp(spec_path, before, after)
    again = FakeGateway()
    asyncio.run(_run(spec_path, again))
    assert not again.prompts
    # Not from a text the last check did not read.
    assert not spec_check.restamp(spec_path, before, after + "x")


@pytest.mark.asyncio
async def test_the_confirmer_reads_the_criterion_with_new_steps(spec_path):
    reader = spec_check.Confirmer(FakeGateway(), _read(spec_path), 1.0)
    right, working = await reader.confirm("STORY-001", "Age bucket", FIXED)
    assert right is True and reader.budget < 1.0
    wrong, _ = await reader.confirm(
        "STORY-001", "Age bucket", FIXED.replace("is not returned", "is returned"))
    assert wrong is False
    missing, _ = await reader.confirm("STORY-001", "No such criterion", FIXED)
    assert missing is None


@pytest.mark.asyncio
async def test_the_confirmer_stops_at_the_floor_for_readings_side_by_side(spec_path):
    # Review of cf14b7b: each reading was given the budget from before any
    # ran, so together they spent past the floor and the budget.
    import asyncio

    reader = spec_check.Confirmer(FakeGateway(), _read(spec_path), 0.35,
                                  budget_floor_usd=0.32, concurrency=1)
    answers = await asyncio.gather(*(reader.confirm("STORY-001", "Age bucket", FIXED)
                                     for _ in range(6)))
    assert [a[0] for a in answers].count(True) == 3
    assert reader.budget == pytest.approx(0.32)


# Review of cf14b7b: the end of a run says when the specification it was
# built from was not fully checked.


ONE_STORY = """# Spec

### Story: STORY-001 — Thing

**Acceptance Criteria:**

- **Scenario: One**
- Given one
- When it runs
- Then 1
"""


def test_unfinished_reads_the_stamp(tmp_path):
    from harness import spec_check

    docs = tmp_path / "docs"
    docs.mkdir()
    spec = docs / "SPEC_REQUIREMENTS.md"
    spec.write_text(ONE_STORY)
    assert spec_check.unfinished(str(tmp_path), {}) == "the specification was not checked"
    assert spec_check.unfinished(str(tmp_path), {"spec_check": {"enabled": False}}) == ""
    sha = spec_check._sha(ONE_STORY)
    stamp = spec_check._Stamp(sha, spec_check._sha(""), "resolve", True)
    (docs / "SPEC_CHECK.md").write_text(stamp.line() + "\n")
    assert spec_check.unfinished(str(tmp_path), {}) == ""
    (docs / "SPEC_CHECK.md").write_text(
        spec_check._Stamp(sha, sha, "resolve", True, complete=False, runs=2).line())
    assert "did not finish (2 run(s)" in spec_check.unfinished(str(tmp_path), {})
    spec.write_text(ONE_STORY + "x")
    assert "changed after" in spec_check.unfinished(str(tmp_path), {})


def test_unfinished_is_quiet_for_a_spec_with_no_criteria(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "SPEC_REQUIREMENTS.md").write_text("# Spec\n\nNo stories yet.\n")
    assert spec_check.unfinished(str(tmp_path), {}) == ""


def test_an_open_row_for_a_shared_title_stays(tmp_path):
    spec = """# Spec

### Story: STORY-001 — Thing

**Acceptance Criteria:**

- **Scenario: Same**
- Given one
- When it runs
- Then 1

- **Scenario: Same**
- Given two
- When it runs
- Then 2
"""
    stories = spec_check._read_stories(spec)
    fps = {}
    for s_ in stories:
        for e in s_.entries:
            fps.setdefault(s_.key, {}).setdefault(
                spec_check._title_key(e.criterion.title), set()).add(
                    spec_check._fingerprint(e.statement))
    first = stories[0].entries[0]
    why = spec_criteria.with_hand_fingerprint("400 vs 404", spec_check._fingerprint(first.statement))
    spec = spec_criteria.write_hand_checks(spec, [spec_criteria.HandCheck(
        "STORY-001", "Same", spec_criteria.OPEN_CONTRADICTION, why)])
    rows = spec_check._hand_rows(spec, [], fps, "")
    assert [r.title for r in rows] == ["Same"]


# Review of the cf14b7b fixes: the requirements gate checks only what it
# changed, and shows a corrected text again.


def _gate(monkeypatch, tmp_path, edits, corrects):
    import asyncio

    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text("v0")
    rounds, checks = [], []

    async def _loop(path, gateway, *, budget_remaining_usd=None):
        rounds.append(spec.read_text())
        if edits:
            spec.write_text(edits.pop(0))
        return spec.read_text(), budget_remaining_usd - 0.1

    async def _check(path, gateway, config, budget, **kw):
        checks.append(spec.read_text())
        if corrects:
            spec.write_text(corrects.pop(0))
        return budget - 0.2

    monkeypatch.setattr(cli, "interactive_review_loop", _loop)
    monkeypatch.setattr(cli, "_check_requirements_spec", _check)
    out = asyncio.run(cli._reviewed_and_checked(
        str(spec), None, {}, 1.0, product_spec="", budget_floor_usd=0.0))
    return out, rounds, checks


def test_an_unchanged_spec_is_not_checked_again_at_the_gate(monkeypatch, tmp_path):
    (text, budget), rounds, checks = _gate(monkeypatch, tmp_path, [], [])
    assert text == "v0" and checks == [] and budget == pytest.approx(0.9)


def test_an_edit_is_checked_and_a_correction_shown_again(monkeypatch, tmp_path):
    (text, budget), rounds, checks = _gate(monkeypatch, tmp_path, ["v1"], ["v1-fixed"])
    assert checks == ["v1"] and rounds == ["v0", "v1-fixed"]
    assert text == "v1-fixed" and budget == pytest.approx(0.6)


# Review of the spec check, 2026-12-09.


def _conflict(a, b, outcome=spec_check.OPEN):
    return spec_check.Finding(kind=spec_check.CONFLICT, quote_a=a, quote_b=b,
                              outcome=outcome, working="they disagree")


def test_the_same_two_rules_found_again_are_one_row():
    spec = "# S\n"
    first = spec_check._hand_rows(spec, [_conflict("A is 400.", "B is 404.")], {}, "")
    spec2 = spec_criteria.write_hand_checks(spec, first)
    again = spec_check._hand_rows(spec2, [_conflict("B is 404", "A is 400")], {},
                                  "a is 400. b is 404.")
    assert [r for r in again if not r.story_key] and len([r for r in again if not r.story_key]) == 1


def test_an_unverifiable_reading_does_not_settle_an_open_contradiction():
    row = spec_criteria.HandCheck("STORY-001", "Delete", spec_criteria.OPEN_CONTRADICTION, "x")
    spec = spec_criteria.write_hand_checks("# S\n", [row])
    dropped = spec_check.Finding(
        kind=spec_check.UNVERIFIABLE, story_key="STORY-001", title="Delete",
        outcome=spec_check.DROPPED, note="a second reading found part of it can be checked")
    rows = spec_check._hand_rows(spec, [dropped], {"STORY-001": {"Delete": set()}}, "")
    assert [r.title for r in rows] == ["Delete"]
    marked = spec_check.Finding(
        kind=spec_check.UNVERIFIABLE, story_key="STORY-001", title="Delete",
        outcome=spec_check.MARKED, category="human-participants", why="people")
    rows = spec_check._hand_rows(spec, [marked], {"STORY-001": {"Delete": set()}}, "")
    assert rows[0].kind == spec_criteria.OPEN_CONTRADICTION


def test_a_decision_already_in_the_assumptions_is_not_added_twice():
    spec = "# S\n\n## 9. Assumptions and Dependencies\n\n- **ASM-001:** Ids are UUIDs.\n"
    decided = spec_check.Finding(kind=spec_check.CONFLICT, quote_a="a", quote_b="b",
                                 decision="Ids are UUIDs.", outcome=spec_check.DECIDED)
    assert spec_check._add_decisions(spec, [decided]) == spec


def test_a_changed_limit_does_not_count_as_another_unfinished_run():
    a = spec_check._Stamp("a" * 64, "b" * 64, "resolve", True, complete=False, runs=2, limits="deadbeef")
    assert spec_check._Stamp.parse(a.line()) == a
    assert spec_check._Stamp.parse(
        spec_check._Stamp("a" * 64, "b" * 64, "resolve", True).line()).limits == ""


def test_a_spec_that_is_not_utf8_does_not_break_the_report(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "SPEC_REQUIREMENTS.md").write_bytes(b"# S\n\xff\xfe\n")
    assert spec_check.unfinished(str(tmp_path), {}) == ""


def test_the_table_of_what_is_checked_by_hand_is_not_in_the_story_prompts(tmp_path):
    (tmp_path / "docs").mkdir()
    row = spec_criteria.HandCheck("STORY-001", "Delete", spec_criteria.OPEN_CONTRADICTION, "x")
    (tmp_path / "docs" / "SPEC_REQUIREMENTS.md").write_text(
        spec_criteria.write_hand_checks(ONE_STORY, [row]))
    rules = _cross_cutting_rules(str(tmp_path))
    assert "Checked by hand" not in rules and "open-contradiction" not in rules
