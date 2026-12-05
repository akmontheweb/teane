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
        self.roles: list[tuple[str, str]] = []

    def select_model(self, role):
        return "model"

    async def dispatch(self, *, messages, role, budget_remaining_usd, cache_family):
        prompt = messages[0]["content"]
        self.prompts.append(prompt)
        self.roles.append((cache_family, role.value))
        if self.fail:
            raise RuntimeError("no network")
        return SimpleNamespace(content=json.dumps(self._answer(prompt))), budget_remaining_usd - 0.01

    def _answer(self, prompt):
        if prompt.startswith("You are checking"):
            results = []
            for ident, title in re.findall(r"^(C\d+): (.+)$", prompt, re.M):
                row = self.examples.get(title, {"verdict": "ok", "working": "-"})
                results.append({"id": ident, **row})
            return {"results": results}
        if prompt.startswith("Find contradictions"):
            return {"conflicts": self.conflicts}
        if prompt.startswith("Decide whether the expected result"):
            if "is not returned" in prompt.split("# Example")[1]:
                return {"follows_rules": self.corrected_ok, "required_result": "not returned"}
            return {"follows_rules": self.wrong_holds, "required_result": "not returned"}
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
async def test_a_pair_the_reader_found_consistent_is_not_a_finding(spec_path):
    agreeing = {**CONFLICT, "contradiction": False}
    result = await _run(spec_path, FakeGateway(conflicts=[agreeing]))

    assert not [f for f in result.findings if f.kind == spec_check.CONFLICT]


@pytest.mark.asyncio
async def test_conflicts_are_what_the_cap_cuts(spec_path):
    result = await _run(spec_path, FakeGateway(conflicts=[CONFLICT]), max_findings=2)

    outcomes = {f.kind: f.outcome for f in result.findings}
    assert outcomes[spec_check.CONFLICT] == spec_check.REPORTED
    assert outcomes[spec_check.UNVERIFIABLE] == spec_check.MARKED
    assert outcomes[spec_check.WRONG] == spec_check.CORRECTED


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
