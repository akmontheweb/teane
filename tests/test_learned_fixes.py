"""Fixes a green build proved, kept for the next time (ADR-0024)."""

from __future__ import annotations

import os
import sqlite3

import pytest

from harness import learned_fixes as lf


def _err(message, code="TypeError", **extra):
    return {"file": "server/app/a.py", "line": 3, "severity": "error",
            "error_code": code, "message": message, **extra}


BOOL = "TypeError: 'bool' object is not subscriptable"
NONE = "AttributeError: 'NoneType' object has no attribute 'tzinfo'"
GAP = ("Acceptance criterion STORY-006.AC-1 is not satisfied by the current "
       "production code (in-process acceptance test failed): AssertionError: "
       '{"detail":"Method Not Allowed"} assert 405 == 200. Fix the code.')


# --- the same error ---------------------------------------------------------

@pytest.mark.parametrize("a, b", [
    # The harness's wrappers, and where it happened, say nothing about what.
    (_err(BOOL), _err("'bool' object is not subscriptable",
                      "TEST_FAILURE:TypeError")),
    (_err(BOOL), _err("Production module `server.app.main` failed to import "
                      "(TypeError) at server/app/x.py:59: 'bool' object is "
                      "not subscriptable", "PROD_IMPORT_SMOKE:TypeError")),
    (_err("IsADirectoryError: [Errno 21] Is a directory: '/tmp/a/b/c'"),
     _err("IsADirectoryError: [Errno 21] Is a directory: '/var/x/y'")),
    (_err("pkg._core.LookupError: no row 12", "AssertionError"),
     _err("no row 977", "LookupError")),
    (_err('AssertionError: {"detail":"Not Found"} assert 404 == 200',
          "AssertionError"),
     _err("{'detail': 'Not Found', 'id': 7}\nassert 404 == 200",
          "AssertionError")),
    (_err("The frontend build failed (client/package.json).\n---\nup to date\n"
          "src/App.tsx(3,4): error TS2304: Cannot find name 'Foo'.",
          "CLIENT_BUILD_FAILED"),
     _err("The frontend build failed (web/package.json).\n---\nadded 70\n"
          "src/pages/Home.tsx(91,14): error TS2304: Cannot find name 'Foo'.",
          "CLIENT_BUILD_FAILED")),
])
def test_one_error_reads_the_same_in_another_build(a, b):
    assert lf.signature(a) and lf.signature(a) == lf.signature(b)


def test_an_acceptance_gap_is_named_by_what_failed():
    assert lf.signature(_err(GAP, "ACCEPTANCE_GAP")) == (
        "Request answered 405 where 200 was expected (Method Not Allowed)")


@pytest.mark.parametrize("a, b", [
    ("No module named 'pydantic'", "No module named 'sqlalchemy'"),
    (BOOL, "TypeError: 'function' object is not subscriptable"),
])
def test_different_errors_stay_different(a, b):
    assert lf.signature(_err(a)) != lf.signature(_err(b))


@pytest.mark.parametrize("message, code", [
    ("AssertionError: {'celebrations': []}", "AssertionError"),
    ("AssertionError: assert 'next_week' == 'later'", "AssertionError"),
    ("assert 3 == 2", "AssertionError"),
    # Anything at all may have raised behind a 500.
    ('{"detail":"Internal Server Error"} assert 500 == 200', "AssertionError"),
    ("AssertionError: Internal Server Error", "AssertionError"),
    ("KeyError", "KeyError"),
    ("", "ValueError"),
    ("2 validation errors for Birthday", "ValidationError"),
    ("The frontend build failed (client/package.json).", "CLIENT_BUILD_FAILED"),
    ("[SCREEN TEST FAILED] This file draws the screen", "SCREEN_ACCEPTANCE_GAP"),
])
def test_an_error_that_says_too_little_has_no_name(message, code):
    assert lf.signature(_err(message, code)) == ""


# --- which change fixed it --------------------------------------------------

def _play(*steps, led=None):
    """A failing episode: a list of errors is a failing build, a string a
    round that changed something, None a round that did not."""
    spent = 0.0
    seen = lf.Seen([], [])
    for step in steps:
        if isinstance(step, list):
            # As the graph does: the build reports, then the repair round asks
            # with whatever is failing, which a later check may have found.
            later = [e for e in step if lf._gate(e["error_code"]) != lf.BATCH
                     or e["error_code"] == "ACCEPTANCE_GAP"]
            for built in ([False] if later else [True, False]):
                led, found = lf.observe(led, step, spent, built=built)
                seen.worked += found.worked
                seen.missed += found.missed
        else:
            spent += 1.0
            led = lf.changed(led, ["a.py"] if step else [], step or "")
    return led, spent, seen


def _proved(*steps):
    led, spent, _ = _play(*steps)
    _, fixes, _ = lf.green(led, spent)
    return {f.error: (f.diff, f.rounds) for f in fixes}


def test_the_change_before_the_error_went_is_the_fix():
    assert _proved([_err(BOOL)], "wrong", [_err(BOOL)], "right") == {
        BOOL: ("right", 2)}


def test_each_error_gets_its_own_change():
    got = _proved([_err(BOOL), _err(NONE)], "one", [_err(NONE)], "two")
    assert got == {BOOL: ("one", 1), NONE: ("two", 2)}


def test_an_error_that_came_back_was_not_fixed_the_first_time():
    got = _proved([_err(BOOL), _err(NONE)], "one", [_err(NONE)], "two",
                  [_err(BOOL)], "three")
    assert got[BOOL][0] == "three" and got[NONE][0] == "two"


def test_an_error_hidden_by_a_new_one_is_not_fixed_yet():
    """The edit that broke an import also made the other error disappear."""
    broken = _err("No module named 'x.y'", "PROD_IMPORT_SMOKE:ImportError")
    got = _proved([_err(BOOL)], "breaks it", [broken], "mends both")
    assert got[BOOL][0] == "breaks it\nmends both"


def test_rounds_that_changed_nothing_count_but_prove_nothing():
    assert _proved([_err(BOOL)], None, [_err(BOOL)], "right") == {
        BOOL: ("right", 2)}
    assert _proved([_err(BOOL)], None) == {BOOL: ("", 1)}


def test_a_test_rewritten_by_its_author_credits_no_edit():
    """Between two builds without a repair round, something else changed."""
    led, spent, _ = _play([_err(BOOL)], "tried", [_err(BOOL), _err(NONE)],
                          [_err(NONE)], "later")
    _, fixes, _ = lf.green(led, spent)
    assert {f.error: f.diff for f in fixes} == {BOOL: "", NONE: "later"}


def test_asked_twice_about_one_build_it_counts_once():
    errs = [_err(BOOL)]
    _, _, seen = _play(errs, errs, "x", errs, errs)
    assert sum(r for _, _, r, _ in seen.worked) == 1


def test_a_warning_is_not_an_error():
    led, _, seen = _play([_err(BOOL, severity="warning")])
    assert led["open"] == {} and seen.worked == []


def test_cost_is_shared_between_what_was_failing():
    _, _, seen = _play([_err(BOOL), _err(NONE)], "x", [_err(BOOL)])
    assert [c for *_, c in seen.worked if c] == [0.5, 0.5]


def test_what_a_later_gate_found_waits_for_the_batch():
    led, spent, _ = _play([_err(GAP, "ACCEPTANCE_GAP")], "route")
    led, fixes, _ = lf.green(led, spent)
    assert fixes == []
    # Its criterion was set aside, not met.
    assert _settled(led, lf.BATCH, deferred=["STORY-006.AC-1"]) == []
    assert _settled(led, lf.BATCH, deferred=["STORY-001.AC-1"]) == ["route"]
    # The gate runs again and still finds it.
    led, spent, _ = _play([_err(GAP, "ACCEPTANCE_GAP")], "again", led=led)
    led, _, _ = lf.green(led, spent)
    assert _settled(led, lf.BATCH) == ["again"]


def _settled(led, gate, **passed):
    return [f.diff for f in lf.settled(led, gate, **passed)[1]]


SQLI = _err("bandit/B608 in app/a.py:9: SQL injection", "BANDIT:B608")


def test_a_red_build_says_nothing_about_what_a_later_check_found():
    """The build it broke on the way does not end the search for the fix."""
    led, spent, _ = _play([SQLI], "half", [_err(BOOL)], "rest")
    led, fixes, _ = lf.green(led, spent)
    assert {f.error: f.diff for f in fixes} == {BOOL: "rest"}
    assert _settled(led, lf.SECURITY, scanners=["bandit"]) == ["half\nrest"]


def test_only_the_check_that_found_it_can_say_it_is_gone():
    down = _err("[DEPLOYMENT FAULT]: container api exited early",
                "DEPLOYMENT_CONTAINER_EXITED")
    for err, gate in ((SQLI, lf.SECURITY), (down, lf.DEPLOYMENT)):
        led, spent, _ = _play([err], "fix")
        led, fixes, _ = lf.green(led, spent)
        assert fixes == []
        for other in {lf.BATCH, lf.SECURITY, lf.DEPLOYMENT} - {gate}:
            assert _settled(led, other) == []
        left, _ = lf.settled(led, gate)
        assert _settled(led, gate) == ["fix"] and left == {}
    led, spent, _ = _play([SQLI], "fix")
    led, _, _ = lf.green(led, spent)
    assert _settled(led, lf.SECURITY, scanners=["semgrep"]) == []


def test_telling_the_scanner_to_look_away_is_not_a_fix():
    led, spent, _ = _play([SQLI], "+    run(sql)  # nosec B608\n")
    led, _, _ = lf.green(led, spent)
    assert _settled(led, lf.SECURITY, scanners=["bandit"]) == []


def test_an_error_the_build_no_longer_minds_was_not_fixed():
    opinion = _err("route /api/x is called but not served", "ROUTE_MISSING")
    led, spent, _ = _play([opinion, _err(BOOL)], "tried", [opinion], "again")
    led = lf.given_up(led, [opinion])
    _, fixes, _ = lf.green(led, spent)
    assert [f.error for f in fixes] == [BOOL]


def test_a_build_cut_short_hides_what_it_does_not_mention():
    link = _err("./x resolves to no file", "LINK_BROKEN")
    led, _ = lf.observe(None, [_err(BOOL)], 0.0)
    led = lf.changed(led, ["a.py"], "breaks a link")
    for _ in range(2):
        led, _ = lf.observe(led, [link], 1.0, cut_short=True)
    led = lf.changed(led, ["a.py"], "mends both")
    _, fixes, _ = lf.green(led, 2.0)
    assert {f.error.split(":")[0]: f.diff for f in fixes} == {
        "TypeError": "breaks a link\nmends both", "LINK_BROKEN": "mends both"}


def test_an_import_error_that_stood_beside_it_hides_nothing():
    missing = _err("No module named 'x.y'", "ImportError")
    got = _proved([_err(BOOL), missing], "one", [missing], "two")
    assert got[BOOL][0] == "one"


def test_the_state_carries_only_changes_that_may_matter():
    steps = []
    for i in range(30):
        steps += [[_err(BOOL)], f"change {i}"]
    led, _, _ = _play(*steps, [_err(BOOL)])
    assert led["changes"] == {}


# --- what a round changed ---------------------------------------------------

def test_a_diff_of_changed_new_and_deleted_files(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "gone.py").write_text("y = 1\n")
    before = lf.contents(
        str(tmp_path), ["a.py", "gone.py", "new.py", "", "../../etc/hosts"])
    assert set(before) == {"a.py", "gone.py", "new.py"}
    (tmp_path / "a.py").write_text("x = 2\n")
    (tmp_path / "gone.py").unlink()
    (tmp_path / "new.py").write_text("z = 1\n")
    files, diff = lf.diff_since(str(tmp_path), before, limit=3000)
    assert files == ["a.py", "gone.py", "new.py"]
    assert "-x = 1\n+x = 2" in diff and "--- /dev/null\n+++ b/new.py" in diff
    assert lf.diff_since(
        str(tmp_path), lf.contents(str(tmp_path), files), limit=9) == ([], "")


def test_a_long_diff_is_cut_and_says_so(tmp_path):
    before = {f"{n}.py": None for n in "abc"}
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "b.py").write_text("long line of code\n" * 90)
    (tmp_path / "c.py").write_text("long line of code\n" * 99)
    files, diff = lf.diff_since(str(tmp_path), before, limit=800)
    assert len(files) == 3 and len(diff) < 900
    assert "+x = 1" in diff and "[... cut]" in diff
    assert diff.endswith("[1 more file(s) changed]")


# --- the store --------------------------------------------------------------

@pytest.fixture
def store():
    return lf.Store(lf.Config(enabled=True))


def _fixed(store, run, diff, workspace="app", error=BOOL, hint=0):
    store.note(lf.observe(None, [_err(error)], 0.0)[1], run=run,
               workspace=workspace)
    store.save([lf.Fix(lf._id(error), error, 2, 0.5, ["a.py"], diff, hint)],
               run=run, workspace=workspace)


def _ask(store, led=None, workspace="app", error=BOOL):
    if led is None:
        led, _ = lf.observe(None, [_err(error)], 0.0)
    return store.hints(led, workspace=workspace)


def test_an_earlier_fix_is_shown_once_and_dropped_when_it_does_not_help(store):
    _fixed(store, "r1", "the fix")
    for run in ("r2", "r3"):
        led, hints = _ask(store)
        assert [h.diff for h in hints] == ["the fix"]
        assert _ask(store, led)[1] == []
        led = lf.changed(led, ["a.py"], "tried it")
        led, seen = lf.observe(led, [_err(BOOL)], 1.0)
        store.note(seen, run=run, workspace="app")
        assert _ask(store, led)[1] == []  # not twice for one failure
    assert _ask(store)[1] == []  # missed twice: dropped


def test_a_hint_no_edit_followed_is_shown_again(store):
    _fixed(store, "r1", "the fix")
    led, _ = _ask(store)
    led, seen = lf.observe(lf.changed(led, [], ""), [_err(BOOL)], 1.0)
    assert seen.missed == [] and len(_ask(store, led)[1]) == 1


def test_a_hint_that_helped_is_kept_and_nothing_is_stored_twice(store):
    _fixed(store, "r1", "old")
    _fixed(store, "r2", "new")
    led, [hint] = _ask(store)
    assert hint.diff == "new"
    led = lf.changed(led, ["a.py"], "as hinted")
    _, fixes, _ = lf.green(led, 1.0)
    assert store.save(fixes, run="r3", workspace="app") == 0
    with sqlite3.connect(store.path) as conn:
        rows = conn.execute(
            "SELECT change, helped FROM fixes ORDER BY id").fetchall()
    assert rows == [("old", 0), ("new", 1)]


def test_this_applications_own_fix_comes_first(store):
    _fixed(store, "r1", "mine", workspace="app")
    _fixed(store, "r2", "theirs", workspace="other")
    assert _ask(store)[1][0].diff == "mine"
    assert _ask(store, workspace="third")[1][0].diff == "theirs"


def test_only_so_many_fixes_and_hints(store):
    for i in range(6):
        _fixed(store, f"r{i}", f"fix {i}")
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM fixes").fetchone() == (3,)
    names = [f"No module named 'm{c}'" for c in "abcd"]
    for n in names:
        _fixed(store, "r", "add it", error=f"TypeError: {n}")
    led, _ = lf.observe(None, [_err(n) for n in names], 0.0)
    assert len(_ask(store, led)[1]) == 2


def test_a_secret_in_a_change_is_not_stored(store):
    secret = "sk-" + "a1B2c3D4" * 6
    _fixed(store, "r1", f'+API_KEY = "{secret}"')
    assert secret not in _ask(store)[1][0].diff


def test_repeats_are_errors_of_several_runs(store):
    for run in ("r1", "r2", "r3"):
        _fixed(store, run, "fix", workspace="a" if run == "r1" else "b")
        _fixed(store, run, "fix", workspace="a")  # again in the same run
    _fixed(store, "r3", "fix", error=NONE)
    [repeat] = store.repeats()
    assert (repeat.error, repeat.runs, repeat.fixed) == (BOOL, 3, 3)
    assert store.repeats(run="r3") and store.repeats(run="r9") == []
    text = lf.as_report([repeat])
    assert BOOL in text and "3 runs" in text and "a.py" in text
    assert len(store.repeats(at_least=1)) == 2


def test_an_error_still_failing_at_the_end_is_counted_too(store):
    for run in ("r1", "r2", "r3"):
        _, _, seen = _play([_err(BOOL)], "x", [_err(BOOL)])
        store.note(seen, run=run, workspace="app")
    [repeat] = store.repeats()
    assert (repeat.fixed, repeat.rounds, repeat.files) == (0, 3, "")


def test_off_unless_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("TEANE_LEARNED_FIXES_DB", str(tmp_path / "x.db"))
    for section in (None, {}, {"enabled": False}):
        store = lf.Store(lf.Config.from_section(section))
        _fixed(store, "r1", "fix")
        assert _ask(store)[1] == [] and store.repeats() == []
    assert not (tmp_path / "x.db").exists()
    assert lf.Config.from_section({"max_hints": 1}).enabled


def test_a_store_that_cannot_be_used_stops_nothing(tmp_path, monkeypatch, caplog):
    bad = tmp_path / "db"
    bad.write_text("this is no database, and long enough to be read as one")
    monkeypatch.setenv("TEANE_LEARNED_FIXES_DB", str(bad))
    store = lf.Store(lf.Config(enabled=True))
    _fixed(store, "r1", "fix")
    assert _ask(store)[1] == [] and store.repeats() == []
    assert "learned_fixes" in caplog.text


def test_the_hint_says_it_may_not_apply():
    assert lf.as_hints([]) == "" and lf.as_report([]) == ""
    text = lf.as_hints([lf.Hint(1, "k", BOOL, 2, "-a\n+b")])
    assert BOOL in text and "-a\n+b" in text and "another application" in text


def test_the_shipped_config_matches_the_code():
    from harness.cli import load_raw_config
    section = load_raw_config()["learned_fixes"]
    cfg = lf.Config.from_section(section)
    assert cfg.enabled and set(section) == set(lf.Config.__dataclass_fields__)
    assert cfg == lf.Config(
        enabled=True, path=os.path.expanduser(lf.Config.path))


# --- where an episode ends without a fix -----------------------------------

def test_a_resume_begins_anew():
    from harness.cli import _reset_iteration_counters
    led, _, _ = _play([_err(BOOL)], "x")
    assert lf.KEY not in _reset_iteration_counters({lf.KEY: led})


def test_the_command_and_the_end_of_a_run_name_the_repeats(store, capsys):
    import argparse

    from harness.cli import _report_repeats, cmd_learned, load_raw_config
    config = load_raw_config()
    _report_repeats(config, "r3")
    assert capsys.readouterr().out == ""
    assert cmd_learned(argparse.Namespace(runs=0)) == 0
    assert "No error" in capsys.readouterr().out
    for run in ("r1", "r2", "r3"):
        _fixed(store, run, "fix")
    _report_repeats(config, "r3")
    assert BOOL in capsys.readouterr().out
    cmd_learned(argparse.Namespace(runs=0))
    assert BOOL in capsys.readouterr().out
    cmd_learned(argparse.Namespace(runs=4))
    assert "4 or more" in capsys.readouterr().out
