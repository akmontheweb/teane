"""What a stuck repair round is told (``harness.repair_opinion``, ADR-0023).

The second opinion used to be a judge whose verdict could stop the run, pick
the file to edit and forbid the rest. It is advice now. What earlier runs
taught about the evidence it needs, and the answers it may not give, still
holds and is pinned here.
"""

from __future__ import annotations

import json

import pytest

from harness import repair_opinion as ro

ERROR = {
    "error_code": "AssertionError", "file": "tests/test_middleware.py",
    "line": 118, "message": "assert 2 == 1",
    "semantic_context": "len(calls) = 2\ncalled from app/middleware.py:40",
}
PROOF = {
    "file": "app/config.py", "only_a": ["PROD_IMPORT_SMOKE::KEY required"],
    "only_b": ["tests/test_config.py::test_raises"],
    "sides": [
        {"tests": ["smoke"], "criteria": {}},
        {"tests": ["tests/test_config.py::test_raises"],
         "criteria": {"STORY-001.AC-2": "Given no key\nThen it refuses"}},
    ],
}


def prompt(**over):
    return ro.build_prompt(**{"errors": [ERROR], **over})


# --- the evidence ------------------------------------------------------------


def test_the_values_behind_a_bare_assertion_are_shown():
    """Session 01a079dc: the repair model had them, the judge did not, and it
    answered "insufficient data" five rounds in a row."""
    text = prompt()
    assert "tests/test_middleware.py:118: assert 2 == 1" in text
    assert "len(calls) = 2" in text and "called from app/middleware.py" in text


def test_the_code_and_the_build_output_are_shown_when_given():
    text = prompt(failing_code="\nFAILING CODE\nx = 1",
                  test_source="\nTEST\ny = 2", build_output_tail="boom")
    assert "x = 1" in text and "y = 2" in text and "boom" in text
    assert "END OF THE BUILD OUTPUT" not in prompt()


def test_what_the_last_round_changed_is_a_list_not_a_memory():
    """A judge once blamed a file the round had not touched."""
    text = prompt(patches=[
        {"file": "a.py", "op": "replace", "outcome": "applied"},
        {"file": "b.py", "op": "replace", "outcome": "REJECTED"},
    ])
    assert "a.py  replace  applied" in text and "b.py  replace  REJECTED" in text
    assert "the round changed nothing" in prompt(patches=[])


def test_files_one_step_away_are_named():
    """Run 01a21929 blamed a schema for eleven rounds: the faults were in two
    files it was never told of."""
    text = prompt(imports=["app/db.py"], importers=["app/main.py"])
    assert "app/db.py" in text and "app/main.py" in text


def test_a_source_directory_is_not_a_missing_package():
    text = prompt(unresolved_source_dir="server", install_failure=True)
    assert "do not add it to a manifest" in text
    assert "Most of these errors are packages" not in text
    assert "Most of these errors are packages" in prompt(install_failure=True)


def test_an_opinion_that_did_not_help_is_shown_back():
    earlier = {"real_blocker": "the route is missing",
               "recommendation": "app/main.py: include the router"}
    assert "the route is missing" in prompt(previous=earlier)
    for nothing in (None, {}, {"real_blocker": ""}, "junk"):
        assert "YOUR LAST OPINION" not in prompt(previous=nothing)


def test_the_fixed_part_leads_so_it_can_be_cached():
    one, two = prompt(), prompt(errors=[dict(ERROR, line=9)], patches=[{}])
    assert one.startswith(ro._ROLE) and two.startswith(ro._ROLE)


def test_a_test_may_be_called_wrong_but_not_weakened():
    """Framework defaults and a refusal that succeeds were both once read as
    faults of the test (ADR-0005)."""
    assert "the route does not exist yet" in ro._ROLE
    assert "a success where the test expects a refusal" in ro._ROLE
    assert "Never suggest weakening or deleting a check" in ro._ROLE


# --- the answer --------------------------------------------------------------


def answer(cause="the cause", edit="app/a.py line 2: return 2"):
    return json.dumps({"real_blocker": cause, "recommendation": edit})


def test_an_opinion_is_read_also_from_inside_prose():
    want = {"real_blocker": "the cause",
            "recommendation": "app/a.py line 2: return 2"}
    assert ro.parse(answer()) == want
    assert ro.parse(f"Sure:\n```json\n{answer()}\n```") == want


@pytest.mark.parametrize("raw", [
    "", "no json", "{broken", "[1]", answer(cause=""), answer(cause="  "),
    json.dumps({"real_blocker": 3}),
])
def test_an_answer_without_a_cause_is_no_opinion(raw):
    assert ro.parse(raw) is None


@pytest.mark.parametrize("edit", [
    "Run pytest with -vv and --log-cli-level=DEBUG",
    "Please investigate why the session is closed",
    "First, check the fixture in conftest.py", "Add logging to app/a.py",
    "Verify that the router is included", "- Re-run the build",
])
def test_advice_to_look_at_something_is_dropped(edit):
    """Repair can only edit. Run 01a079dc was told to run pytest, as a
    required action, in every round."""
    assert ro.parse(answer(edit=edit)) == {
        "real_blocker": "the cause", "recommendation": ""}


@pytest.mark.parametrize("edit", [
    "Edit foo.py:20 to check for None before use",
    "app/a.py: run the migration inside lifespan()",
    "Add a logger argument to make_app in app/main.py",
])
def test_an_edit_that_mentions_looking_is_kept(edit):
    assert ro.parse(answer(edit=edit))["recommendation"] == edit


def test_the_opinion_is_offered_as_one():
    text = ro.as_advice(ro.parse(answer()))
    assert "the cause" in text and "app/a.py line 2" in text
    assert "It may be wrong" in text
    for order in ("MUST", "REQUIRED", "ONLY"):
        assert order not in text
    assert ro.as_advice(None) == "" == ro.as_advice({"real_blocker": ""})
    assert "Suggested edit" not in ro.as_advice(
        {"real_blocker": "x", "recommendation": ""})


# --- the facts ---------------------------------------------------------------


def notice(**over):
    return ro.stuck_notice(**{"stalled": 0, "limit": 5, **over})


def test_nothing_is_said_while_the_failure_moves():
    assert notice(patches=[{"file": "a.py"}], importers=["b.py"]) == ""


def test_a_stall_says_what_was_tried_and_how_long_is_left():
    text = notice(stalled=2, patches=[
        {"file": "a.py", "op": "replace", "outcome": "applied"}],
        importers=["app/main.py"])
    assert "The last 2 rebuild(s)" in text and "repair stops after 5" in text
    assert "a.py  replace  applied" in text and "app/main.py" in text


def test_a_file_going_round_is_named_even_while_others_advance():
    text = notice(cycling=["app/config.py"])
    assert "`app/config.py`" in text and "Neither version is the fix" in text
    assert "rebuild(s)" not in text


def test_a_proved_contradiction_shows_both_sides_and_the_criteria():
    for text in (notice(contradiction=PROOF), prompt(contradiction=PROOF)):
        assert "PROD_IMPORT_SMOKE::KEY required" in text
        assert "tests/test_config.py::test_raises" in text
        assert "STORY-001.AC-2" in text and "Then it refuses" in text
        assert "Correct that test to match its criterion" in text


@pytest.mark.parametrize("junk", [
    None, {}, "x", {"file": "a", "only_a": ["1"], "only_b": []}])
def test_half_a_proof_is_no_proof(junk):
    assert ro.describe_contradiction(junk) == ""
    assert notice(contradiction=junk) == ""


@pytest.mark.parametrize("raw", [
    "", "no json here", '{"real_blocker": "a", }', '{"real_blocker": ', "}{",
    '{"real_blocker": ["a"]}', '{"recommendation": "edit a.py"}',
])
def test_an_answer_that_names_no_readable_cause_is_no_opinion(raw):
    assert ro.parse(raw) is None
