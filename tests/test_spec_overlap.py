"""Stories that assert the same thing twice are trimmed in the specification
(lumina run 01a269ec: STORY-020 restated STORY-013 and STORY-014)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from harness import graph, spec_criteria
from harness import spec_overlap as so

SPEC = """\
# Requirements

## Epic: EPIC-002 — Tracker

### Feature: FEAT-005 — Dashboard
**Parent epic:** EPIC-002

#### Story: STORY-013 — Show today's celebrations
**Parent feature:** FEAT-005

**Acceptance Criteria:**

```gherkin
Scenario: Today's celebration cards displayed
  Given the dashboard is loaded and a contact has a birthday today
  When the home screen renders
  Then each celebrating contact is shown as a card with a Call button

Scenario: No celebrations today
  Given no contact has a next occurrence today
  When the dashboard loads
  Then an empty-state message "No birthdays today" is shown
  And no quick-action buttons are displayed
```

#### Story: STORY-014 — Upcoming feed
**Parent feature:** FEAT-005

**Acceptance Criteria:**

```gherkin
Scenario: Feed grouped
  Given contacts have birthdays in the next 30 days
  When the dashboard loads
  Then they are grouped under This Week, Next Week and Later This Month
```

#### Story: STORY-020 — Show Quick Insights dashboard zone
**Parent feature:** FEAT-005

**Acceptance Criteria:**

```gherkin
Scenario: Quick Insights zone rendered
  Given the dashboard is loaded
  When the home screen renders
  Then the screen displays a Quick Insights zone and an Upcoming Alerts zone

Scenario: Empty Quick Insights zone
  Given no contact has a next occurrence today
  When the dashboard loads
  Then Quick Insights shows the "No birthdays today" empty state
```

### Enabler Story: STORY-NFR-001 — Latency
**Parent feature:** FEAT-005

**Acceptance Criteria:**

```gherkin
Scenario: Threshold met
  Given 2,000 records
  When the list is requested
  Then p95 is below 300 ms
```
"""


def _p(**kw):
    base = dict(
        trim_story="STORY-020", criterion="Empty Quick Insights zone", action="drop",
        covered_by_story="STORY-013", covered_by_criterion="No celebrations today")
    base.update(kw)
    return so.Proposal(**base)


def test_the_stories_and_their_criteria_are_read():
    found = {s.key: [c.title for c in s.criteria] for s in so.stories(SPEC)}
    assert found["STORY-020"] == ["Quick Insights zone rendered", "Empty Quick Insights zone"]
    assert found["STORY-NFR-001"] == ["Threshold met"]


def test_near_copies_are_candidates_and_nfr_criteria_never_are():
    pairs = so.candidates(SPEC, 40)
    assert any({p.story_a, p.story_b} == {"STORY-013", "STORY-020"}
               and "No celebrations today" in (p.title_a, p.title_b) for p in pairs)
    assert not any("NFR" in p.story_a + p.story_b for p in pairs)
    assert so.candidates(SPEC, 100) == []


def test_a_dropped_criterion_leaves_the_rest_of_the_story_intact():
    text, applied, refused = so.apply(SPEC, [_p()])
    assert applied == [_p()] and not refused
    assert "Empty Quick Insights zone" not in text
    assert "Quick Insights zone rendered" in text and "No celebrations today" in text
    assert [c.title for s in so.stories(text) if s.key == "STORY-020" for c in s.criteria] == [
        "Quick Insights zone rendered"]
    # Everything else reads back exactly as before.
    before = {s.key: [(c.title, c.detail) for c in s.criteria] for s in so.stories(SPEC)}
    after = {s.key: [(c.title, c.detail) for c in s.criteria] for s in so.stories(text)}
    before["STORY-020"] = before["STORY-020"][:1]
    assert after == before


def test_a_stories_last_criterion_is_never_removed():
    once, _a, _r = so.apply(SPEC, [_p()])
    text, applied, refused = so.apply(once, [_p(criterion="Quick Insights zone rendered",
        covered_by_story="STORY-014", covered_by_criterion="Feed grouped")])
    assert not applied and "only criterion" in next(iter(refused.values()))
    assert text == once


@pytest.mark.parametrize("bad, why", [
    (dict(criterion="Not there"), "does not state"),
    (dict(covered_by_criterion="Not there"), "not in the specification"),
    (dict(covered_by_story="STORY-020", covered_by_criterion="Quick Insights zone rendered"),
     "same story"),
    (dict(trim_story="STORY-NFR-001", criterion="Threshold met"), "non-functional"),
])
def test_a_proposal_that_does_not_hold_up_is_refused(bad, why):
    text, applied, refused = so.apply(SPEC, [_p(**bad)])
    assert not applied and text == SPEC and why in next(iter(refused.values()))


def test_two_stories_cannot_each_give_up_for_the_other():
    a = _p()
    b = _p(trim_story="STORY-013", criterion="No celebrations today",
           covered_by_story="STORY-020", covered_by_criterion="Empty Quick Insights zone")
    text, applied, refused = so.apply(SPEC, [a, b])
    assert applied == [a] and b in refused
    assert "No celebrations today" in text


_SHOWN = "Given the dashboard is loaded\nWhen the page loads\nThen the zone remains rendered"


def test_two_reductions_cannot_each_rely_on_the_other():
    # a reduced criterion is still in the text but no longer asserts the outcome
    a = _p(action="rewrite", new_steps=_SHOWN)
    b = _p(trim_story="STORY-013", criterion="No celebrations today", action="rewrite",
           covered_by_story="STORY-020", covered_by_criterion="Empty Quick Insights zone",
           new_steps=_SHOWN)
    text, applied, refused = so.apply(SPEC, [a, b])
    assert applied == [a] and "cut down" in refused[b]
    assert "No birthdays today" not in text.split("Scenario: Empty Quick Insights zone")[1]
    assert text.count("No celebrations today") == 1


def test_a_criterion_another_overlap_relies_on_is_not_itself_trimmed():
    a = _p()  # STORY-020's copy is dropped; STORY-013's criterion now carries it
    b = _p(trim_story="STORY-013", criterion="No celebrations today", action="rewrite",
           covered_by_story="STORY-014", covered_by_criterion="Feed grouped", new_steps=_SHOWN)
    text, applied, refused = so.apply(SPEC, [a, b])
    assert applied == [a] and "relies on" in refused[b]
    assert 'Quick Insights shows the "No birthdays today"' not in text
    assert text.count("No celebrations today") == 1


def test_a_reduction_keeps_the_scenario_and_adds_nothing():
    steps = ("Given the dashboard is loaded\nWhen the home screen renders\n"
             "Then a Quick Insights zone and an Upcoming Alerts zone are present")
    p = _p(criterion="Quick Insights zone rendered", action="rewrite", new_steps=steps,
           covered_by_story="STORY-014", covered_by_criterion="Feed grouped")
    text, applied, refused = so.apply(SPEC, [p])
    assert applied == [p], refused
    assert "are present" in text and "displays a Quick Insights zone and" not in text


@pytest.mark.parametrize("steps, why", [
    ("Given x\nThen y", "lack a When"),
    ("Given the dashboard is loaded\nWhen it renders\nThen it shows 42 zones", "values"),
    ("Given the dashboard is loaded\nWhen the home screen renders\nThen the screen "
     "displays a Quick Insights zone and an Upcoming Alerts zone", "same as"),
])
def test_a_reduction_that_adds_or_loses_the_scenario_is_refused(steps, why):
    p = _p(criterion="Quick Insights zone rendered", action="rewrite", new_steps=steps,
           covered_by_story="STORY-014", covered_by_criterion="Feed grouped")
    text, applied, refused = so.apply(SPEC, [p])
    assert not applied and text == SPEC and why in next(iter(refused.values()))


def test_the_reply_is_read_and_a_bad_row_is_skipped():
    reply = "```json\n" + json.dumps({"overlaps": [
        {"trim_story": "STORY-020", "criterion": "Empty Quick Insights zone",
         "action": "drop", "covered_by_story": "STORY-013",
         "covered_by_criterion": "No celebrations today", "why": "same state"},
        {"trim_story": "STORY-020", "criterion": "x", "action": "merge",
         "covered_by_story": "S", "covered_by_criterion": "c"},
        "junk",
    ]}) + "\n```"
    got = so.parse(reply)
    assert [(p.trim_story, p.action, p.why) for p in got] == [
        ("STORY-020", "drop", "same state")]
    assert so.parse("not json") == []


def test_the_question_names_the_pairs_and_every_story():
    q = so.question(SPEC, 40, "PRODUCT NOTES")
    assert "PRODUCT NOTES" in q and "STORY-020" in q and "Pairs that read alike" in q
    assert "never remove a story" in q.lower()


# --- the step in the pipeline ----------------------------------------------


class _Gateway:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    async def dispatch(self, *, messages, budget_remaining_usd, **_kw):
        self.calls += 1
        if not self.replies:
            raise RuntimeError("no more replies")
        return SimpleNamespace(content=self.replies.pop(0), usage=None), budget_remaining_usd - 0.05


def _reply(*proposals):
    return json.dumps({"overlaps": [dataclass_dict(p) for p in proposals]})


def dataclass_dict(p):
    return {"trim_story": p.trim_story, "criterion": p.criterion, "action": p.action,
            "covered_by_story": p.covered_by_story,
            "covered_by_criterion": p.covered_by_criterion,
            "new_steps": p.new_steps, "why": p.why}


@pytest.fixture
def spec_path(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    path = docs / "SPEC_REQUIREMENTS.md"
    path.write_text(SPEC)
    return path


def test_the_step_writes_the_trimmed_spec_and_a_report(spec_path):
    gateway = _Gateway(_reply(_p()), _reply())
    left = asyncio.run(graph.settle_overlap(str(spec_path), gateway=gateway, budget=1.0))
    assert "Empty Quick Insights zone" not in spec_path.read_text()
    report = (spec_path.parent / "SPEC_OVERLAP.md").read_text()
    assert "STORY-020" in report and "Applied" in report
    assert gateway.calls == 2 and left == pytest.approx(0.9)


def test_the_step_stops_asking_when_nothing_is_proposed(spec_path):
    gateway = _Gateway(_reply())
    asyncio.run(graph.settle_overlap(str(spec_path), gateway=gateway, budget=1.0))
    assert gateway.calls == 1 and spec_path.read_text() == SPEC
    assert not (spec_path.parent / "SPEC_OVERLAP.md").exists()


def test_a_refused_proposal_leaves_the_spec_and_is_reported(spec_path):
    gateway = _Gateway(_reply(_p(criterion="Not there")))
    asyncio.run(graph.settle_overlap(str(spec_path), gateway=gateway, budget=1.0))
    assert spec_path.read_text() == SPEC
    assert "Left as they were" in (spec_path.parent / "SPEC_OVERLAP.md").read_text()


def test_a_failing_gateway_never_stops_the_build(spec_path):
    asyncio.run(graph.settle_overlap(str(spec_path), gateway=_Gateway(), budget=1.0))
    assert spec_path.read_text() == SPEC


def test_no_budget_means_no_call(spec_path):
    gateway = _Gateway(_reply(_p()))
    asyncio.run(graph.settle_overlap(str(spec_path), gateway=gateway, budget=0.0))
    assert gateway.calls == 0


def test_the_passes_are_configured_and_zero_turns_it_off(spec_path, monkeypatch):
    from harness.gateway import GatewayConfig  # noqa: F401  (the dataclass exists)

    monkeypatch.setattr(graph, "_review_setting",
                        lambda name, default: 0 if name == "spec_overlap_passes" else default)
    gateway = _Gateway(_reply(_p()))
    asyncio.run(graph.settle_overlap(str(spec_path), gateway=gateway, budget=1.0))
    assert gateway.calls == 0 and spec_path.read_text() == SPEC


def test_the_knobs_are_known_typed_clamped_documented_and_shipped():
    import pathlib

    from harness import cli
    from harness.gateway import DEFAULT_SPEC_OVERLAP_PASSES

    root = pathlib.Path(cli.__file__).resolve().parent.parent
    for key in ("spec_overlap_passes", "spec_overlap_similarity_percent"):
        assert f"node_throttle.{key}" in cli._TYPE_SCHEMA
        assert key in (root / "config" / "config_help.md").read_text()
        assert key in json.loads((root / "config" / "config.json").read_text())["node_throttle"]
    assert DEFAULT_SPEC_OVERLAP_PASSES == 2


def test_remove_criterion_refuses_what_it_cannot_cut_safely():
    spec = SPEC.replace("```gherkin\nScenario: Feed grouped", "**Scenario: Feed grouped**\n\n```gherkin\nWhen x\nThen y\n```\n\n```gherkin\nScenario: Other")
    _text, why = spec_criteria.remove_criterion(spec, "STORY-014", "Feed grouped")
    assert why
