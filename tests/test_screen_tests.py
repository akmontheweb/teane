"""ADR-0016 phase 3 — screen criteria verified by browser tests in the build."""

from __future__ import annotations

import asyncio
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from harness import acceptance_gen as ag
from harness import acceptance_node as an
from harness import acceptance_run as ar
from harness import sandbox, screen_criteria, story_state, test_regeneration
from harness import screen_probe as sp
from harness import screen_probe_runner as runner
from harness import screen_test_files as files
from harness import screen_test_writer as writer
from harness import screen_tests as st

GOOD = (
    'r = api.post("/api/people", json={"name": "Ada", "born": str(today)})\n'
    'assert r.status_code < 300, f"arrange: {r.status_code} {r.text}"\n'
    'page.goto("/")\n'
    'expect(page.get_by_role("heading", name="Today")).to_be_visible()\n'
    'expect(page.get_by_test_id("badge")).to_have_text("1")'
)


def _scenario(ac_key: str, body: str = GOOD) -> ag.AcceptanceScenario:
    return ag.AcceptanceScenario(ac_key, "shows badge", body)


# --- the checks on a generated test -----------------------------------------

def test_a_test_a_user_could_perform_is_accepted() -> None:
    assert files.rejection(GOOD) == ""
    typed = ('page.goto("/")\npage.get_by_label("Token").fill(credential)\n'
             'expect(page.get_by_text("Hello")).to_be_visible()')
    assert files.rejection(typed) == ""


@pytest.mark.parametrize("line,why", [
    ('page.add_init_script("window.T=1")', "add_init_script"),
    ('page.set_extra_http_headers({"Authorization": credential})', "set_extra_http_headers"),
    ('page.context.add_cookies([])', "add_cookies"),
    ('page.route("**/api/**", lambda r: r.fulfill(body="[]"))', "route"),
    ('page.evaluate("1")', "evaluate"),
    ('time.sleep(1)', "sleep"),
    ('page.wait_for_timeout(500)', "wait_for_timeout"),
    ('pytest.skip("not built")', "skip"),
    ('page.goto("https://example.com/")', "path of the application"),
    ('page.goto(f"/?t={credential}")', "credential"),
    ('x = "localStorage"', "browser storage"),
    ('import os', "imports"),
    ('print(server.url)', "server"),
])
def test_what_a_user_cannot_do_is_refused(line: str, why: str) -> None:
    assert why in files.rejection(GOOD + "\n" + line)


def test_a_test_must_assert_about_the_page() -> None:
    assert "asserts nothing" in files.rejection('page.goto("/")\nassert True')
    assert "never uses the page" in files.rejection('expect(api).to_be_ok()')
    assert files.rejection("page.goto(") == "it does not parse"


def test_a_rewrite_may_change_how_things_are_found_not_what_is_expected() -> None:
    expected = files.expected_results(GOOD)
    assert files.expected_results(GOOD.replace(
        'get_by_test_id("badge")', 'get_by_role("status")')) == expected
    assert files.expected_results(GOOD.replace('to_have_text("1")', 'to_have_text("0")')) != expected
    assert files.expected_results(GOOD.replace('to_be_visible', 'to_be_attached')) != expected
    assert files.expected_results(GOOD.rsplit("\n", 1)[0]) != expected


# --- the module on disk -----------------------------------------------------

def test_tests_are_added_replaced_and_removed(tmp_path: Path) -> None:
    ws = str(tmp_path)
    files.write_tests(ws, "STORY-001", {
        "STORY-001.AC-1": _scenario("STORY-001.AC-1"),
        "STORY-001.AC-2": _scenario("STORY-001.AC-2"),
    })
    path = tmp_path / "tests/screen/test_story_001_screen.py"
    source = path.read_text()
    ast.parse(source)
    assert files.is_generated_screen_suite(source)
    assert not test_regeneration._is_generated_acceptance_suite(source)
    assert "def test_story_001_ac_1_shows_badge(page, api, today):" in source
    assert set(files.tests_on_disk(ws, "STORY-001")) == {"STORY-001.AC-1", "STORY-001.AC-2"}

    found = files.tests_on_disk(ws, "STORY-001")["STORY-001.AC-1"]
    assert files.rejection(files.body_of(found[2])) == ""
    quarantined = ag.quarantine_criterion(source, "STORY-001.AC-1", "no badge")
    assert quarantined.startswith('"""') and quarantined.count("\nimport pytest\n") == 1

    files.write_tests(ws, "STORY-001", {"STORY-001.AC-1": None})
    assert set(files.tests_on_disk(ws, "STORY-001")) == {"STORY-001.AC-2"}
    files.write_tests(ws, "STORY-001", {"STORY-001.AC-2": None})
    assert not path.exists()


def test_other_pytest_runs_do_not_collect_screen_tests(tmp_path: Path) -> None:
    """The compile gate and the image's test stage have no browser."""
    ws = str(tmp_path)
    files.write_tests(ws, "STORY-001", {"STORY-001.AC-1": _scenario("STORY-001.AC-1")})
    files.write_conftest(ws, files.render_conftest(
        db_override=ag.DbOverride("APP_DB_PATH", ag.DB_VALUE_PATH), secret_env=["APP_API_TOKEN"],
        auth=ag.AuthContract("APP_API_TOKEN", "Authorization", "Bearer "), wait_seconds=7))
    conftest = (tmp_path / "tests/screen/conftest.py").read_text()
    ast.parse(conftest)
    assert "{{" not in conftest and "_WAIT_MS = 7000" in conftest
    (tmp_path / "tests/test_unit.py").write_text("def test_ok():\n    assert True\n")
    env = {k: v for k, v in os.environ.items() if k != "TEANE_SCREEN_APP_DIR"}
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-vv", "-p", "no:cacheprovider", "tests"],
        cwd=ws, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout
    assert "test_unit.py::test_ok" in run.stdout and "screen.py::" not in run.stdout
    # ...and the dropped-test guard knows that is on purpose.
    assert sandbox._detect_dropped_test_files(run.stdout, "pytest -vv tests", ws) == []


# --- inside the container ---------------------------------------------------

def _case(tmp_path: Path, child: str) -> str:
    path = tmp_path / "junit.xml"
    path.write_text(f'<testsuites><testsuite><testcase name="t">{child}</testcase>'
                    "</testsuite></testsuites>")
    return str(path)


@pytest.mark.parametrize("child,outcome", [
    ("", "passed"),
    ('<failure message="m">trace</failure>', "failed"),
    ('<error message="m">trace</error>', "error"),
    ('<skipped type="pytest.xfail" message="teane-quarantine"/>', "xfail"),
    ('<skipped type="pytest.skip" message="no"/>', "error"),
])
def test_a_report_says_what_the_test_did(tmp_path: Path, child: str, outcome: str) -> None:
    assert runner.read_junit(_case(tmp_path, child))[0] == outcome


def test_one_test_runs_in_its_own_process(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    screen.mkdir()
    (screen / "pytest.ini").write_text("[pytest]\n")
    (screen / "test_x.py").write_text(
        "import time\n"
        "def test_ok():\n    pass\n"
        "def test_bad():\n    assert 1 == 2, 'nope'\n"
        "def test_gone():\n    raise RuntimeError('Target page, context or browser has been closed')\n"
        "def test_hangs():\n    time.sleep(60)\n")

    def run(name: str, timeout: int = 60) -> dict:
        return runner.run_one(
            {"file": "test_x.py", "function": name}, str(tmp_path), str(screen),
            str(tmp_path / "log"), timeout)

    assert run("test_ok")["outcome"] == "passed"
    failed = run("test_bad")
    assert failed["outcome"] == "failed" and "nope" in failed["message"]
    assert run("test_gone")["outcome"] == "unverified"
    assert run("test_hangs", timeout=4)["outcome"] == "timeout"


def test_a_pass_on_retry_counts_and_is_marked_flaky() -> None:
    seen = iter(["failed", "passed"])
    out = runner.run_with_retries(
        {"file": "f", "function": "t"}, 2, lambda _t: {"outcome": next(seen)})
    assert (out["outcome"], out["attempts"], out["flaky"]) == ("passed", 2, True)
    out = runner.run_with_retries(
        {"file": "f", "function": "t"}, 1, lambda _t: {"outcome": "failed"})
    assert (out["outcome"], out["attempts"], out["flaky"]) == ("failed", 2, False)


# --- the writer -------------------------------------------------------------

class _Response:
    def __init__(self, data: object) -> None:
        self.content = "```json\n" + json.dumps(data) + "\n```"


class _Gateway:
    def __init__(self, *replies: object) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def dispatch(self, *, messages, role, budget_remaining_usd, cache_family):
        self.prompts.append(messages[1]["content"])
        return _Response(self.replies.pop(0)), budget_remaining_usd - 0.01


def _ctx(*keys: str) -> ag.StoryAcceptanceContext:
    return ag.StoryAcceptanceContext(
        story_key="STORY-001", title="Dashboard", description="",
        acceptance_criteria=[{"ac_key": k, "text": f"{k} badge shows"} for k in keys],
        db_tables={"people": ["id", "name"]})


def test_the_writer_keeps_only_acceptable_tests_for_asked_criteria() -> None:
    keys = ("STORY-001.AC-1", "STORY-001.AC-2", "STORY-001.AC-3")
    gateway = _Gateway({
        "tests": [
            {"verifies": keys[0], "name": "n", "body": GOOD},
            {"verifies": keys[1], "name": "n", "body": 'page.evaluate("1")'},
            {"verifies": "STORY-009.AC-1", "name": "n", "body": GOOD},
        ],
        "cannot_express": [{"verifies": keys[2], "reason": "29 February"}],
    })
    out = asyncio.run(writer.write(
        _ctx(*keys), screens={"/": '- heading "Today"'}, sources="SOURCE-HERE",
        auth=None, gateway=gateway, budget_remaining_usd=1.0))
    assert list(out.tests) == [keys[0]]
    assert "evaluate" in out.rejected[keys[1]]
    assert out.cannot_express == {keys[2]: "29 February"}
    prompt = gateway.prompts[0]
    assert '- heading "Today"' in prompt and "SOURCE-HERE" in prompt
    assert "client.seed" not in prompt      # data is arranged through the API


@pytest.mark.parametrize("body,verdict", [
    (GOOD.replace('get_by_test_id("badge")', 'get_by_role("status")'), "test"),
    (GOOD.replace('to_have_text("1")', 'to_have_text("0")'), "undecided"),
    (GOOD + '\npage.evaluate("1")', "undecided"),
])
def test_a_rewrite_that_expects_something_else_is_refused(body: str, verdict: str) -> None:
    gateway = _Gateway({"verdict": "test", "reason": "r", "body": body})
    got = asyncio.run(writer.review(
        _ctx("STORY-001.AC-1"), "STORY-001.AC-1", body=GOOD, failure="not found",
        evidence="", sources="", auth=None, gateway=gateway, budget_remaining_usd=1.0))
    assert got[0] == verdict


# --- in the build -----------------------------------------------------------

@pytest.fixture
def app(tmp_path: Path) -> Path:
    root = tmp_path / "screen-app"
    for rel, text in {
        ".teane/serve.py": "app = None\n",
        "server/app/main.py": "def create_app():\n    return None\n",
        "server/requirements.txt": "fastapi\nuvicorn\n",
        "client/package.json": "{}\n",
        "client/src/App.tsx": "export default function App() { return null; }\n",
    }.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def _db(app: Path, work):
    name = story_state.app_name_for_workspace(str(app))
    conn = story_state.open_story_db()
    try:
        return work(conn, name)
    finally:
        conn.close()


def _story(app: Path, criteria, scope=("client/src/App.tsx",), title="Dashboard") -> str:
    def _make(conn, name):
        story_state.ensure_feature(conn, name, "f", name="F")
        (key,) = story_state.create_stories(conn, name, [{
            "title": title, "feature": "f", "acceptance_criteria": list(criteria),
            "scope_files": list(scope)}])
        return key
    key = _db(app, _make)
    screen_criteria.sync_checks(str(app), story_keys=[key])
    return key


def _ac(app: Path, ac_key: str) -> dict:
    return _db(app, lambda c, a: story_state.get_ac_by_key(c, a, ac_key))


def _deferral(app: Path, ac_key: str) -> tuple[str, str]:
    for d in _db(app, story_state.list_acceptance_deferrals):
        if d["ac_key"] == ac_key:
            return d["status"], d["detail"]
    return "", ""


def _verified(app: Path, provenance: str = "screen") -> set[str]:
    return _db(app, lambda c, a: story_state.acs_verified_with_provenance(c, a, provenance))


class _Sandbox:
    """Answers each screen-test run with the next outcome map."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *rounds) -> None:
        self.rounds = list(rounds)
        self.asked: list[list[str]] = []

        async def _run(workspace, config, **_kw):
            self.asked.append([t["function"] for t in config["tests"]])
            outcome = self.rounds.pop(0)
            if isinstance(outcome, sp.ScreenProbeResult):
                return outcome
            return sp.ScreenProbeResult("ran", tests=[
                {**t, "outcome": outcome[0], "message": outcome[1], "evidence": "Page: -"}
                for t in config["tests"]])

        monkeypatch.setattr(sp, "run_in_sandbox", _run)


def _gateway(monkeypatch: pytest.MonkeyPatch, *replies) -> _Gateway:
    gateway = _Gateway(*replies)
    monkeypatch.setattr("harness.graph.get_gateway", lambda: gateway)
    return gateway


def _written(*keys: str) -> dict:
    return {"tests": [{"verifies": k, "name": "n", "body": GOOD} for k in keys]}


def _state(app: Path, **extra) -> dict:
    return {
        "workspace_path": str(app),
        "acceptance_config": {"enabled": True, "scenario_source": "llm"},
        "session_id": "s1", "current_batch_id": 0, "loop_counter": {},
        "batch_patched_story_keys": ["STORY-001"], "compiler_errors": [],
        "budget_remaining_usd": 1.0, **extra,
    }


def _run(state: dict, previous: dict | None = None) -> dict:
    return asyncio.run(st.run(state, previous or {"node_state": {}}))


def test_a_passing_screen_test_verifies_the_criterion(app: Path, monkeypatch) -> None:
    key = _story(app, ["A badge is shown"])
    ac = f"{key}.AC-1"
    box = _Sandbox(monkeypatch, ("passed", ""))
    gateway = _gateway(monkeypatch, _written(ac))

    out = _run(_state(app))

    assert _verified(app) == {ac}
    assert _deferral(app, ac) == ("", "")
    assert screen_criteria.unverified(str(app)) == []
    assert not out["node_state"].get("acceptance_attributable")
    assert out["budget_remaining_usd"] == pytest.approx(0.99)
    assert box.asked == [["test_story_001_ac_1_n"]]
    # Verified once: nothing is written or run again.
    _run(_state(app))
    assert len(gateway.prompts) == 1 and len(box.asked) == 1


def test_the_api_check_is_still_owed_after_the_screen_passes(app: Path, monkeypatch) -> None:
    key = _story(app, ["A badge is shown"])
    ac = f"{key}.AC-1"
    screen_criteria.sync_checks(str(app), declared={ac: {"api"}})
    _Sandbox(monkeypatch, ("passed", ""))
    _gateway(monkeypatch, _written(ac))

    _run(_state(app))

    (row,) = screen_criteria.unverified(str(app))
    assert row["reason"] == "screen check passed; API check not passed"


def test_a_failing_screen_goes_to_repair_then_is_set_aside(app: Path, monkeypatch) -> None:
    key = _story(app, ["A badge is shown"])
    ac = f"{key}.AC-1"
    failing = ("failed", "AssertionError: Locator expected to be visible\n"
               "E   Locator: get_by_text('Imported 2 records')\n"
               "tests/screen/test_story_001_screen.py:12: AssertionError")
    box = _Sandbox(monkeypatch, failing, failing, failing)
    # Written once, then asked about every time it fails: the test is right.
    gateway = _gateway(monkeypatch, _written(ac), *[
        {"verdict": "application", "reason": "the badge is missing"}] * 3)

    out = _run(_state(app))

    assert out["node_state"]["acceptance_attributable"] is True
    assert an.route_after_acceptance({**_state(app), **out}) == "repair_node"
    diags = out["compiler_errors"]
    assert [d["file"] for d in diags] == [
        "tests/screen/test_story_001_screen.py", "client/src/App.tsx"]
    assert "A badge is shown" in diags[0]["message"] and "Page: -" in diags[0]["message"]
    assert diags[0]["line"] > 0
    status, detail = _deferral(app, ac)
    assert status == ar.STATUS_ATTRIBUTABLE and "screen test failed" in detail
    # The record names the locator, not just the first line, and the reviewer's reason.
    assert "get_by_text('Imported 2 records')" in detail
    assert "reviewer: the badge is missing" in detail

    counter = out["loop_counter"]
    counter = _run(_state(app, loop_counter=counter))["loop_counter"]
    assert counter["screen_test_repair"] == 2
    # The second look is told the application was changed and it still fails.
    assert "has been changed 1 time(s)" in gateway.prompts[2]
    last = _run(_state(app, loop_counter=counter))
    assert not last["node_state"].get("acceptance_attributable")
    # Out of repair rounds the claim is withdrawn: cause not established.
    status, detail = _deferral(app, ac)
    assert status == ar.STATUS_DEFERRED_UNPROVEN
    assert "still failing after 2 repair round(s)" in detail
    source = (app / files.story_path(key)).read_text()
    assert "teane-quarantine" in source
    assert len(gateway.prompts) == 4 and len(box.asked) == 3
    assert _verified(app) == set()


def test_a_failure_with_no_verdict_is_blamed_on_nothing(app: Path, monkeypatch) -> None:
    """No reviewer answer: nothing shows the application is wrong, so there is
    no repair, and the record says the cause is not established."""
    key = _story(app, ["A badge is shown"])
    ac = f"{key}.AC-1"
    _Sandbox(monkeypatch, ("failed", "AssertionError: Locator expected to be visible"))
    _gateway(monkeypatch, _written(ac))             # the reviewer call finds no reply

    out = _run(_state(app))

    assert not out["node_state"].get("acceptance_attributable")
    assert not out.get("compiler_errors")
    status, detail = _deferral(app, ac)
    assert status == ar.STATUS_DEFERRED_UNPROVEN
    assert "screen test failed" in detail and "no answer" in detail
    assert "teane-quarantine" in (app / files.story_path(key)).read_text()
    (row,) = screen_criteria.unverified(str(app))
    assert row["reason"].startswith("deferred:unproven-test: screen test failed")


def test_a_test_the_reviewer_rewrote_and_that_still_fails_is_not_blamed(
    app: Path, monkeypatch,
) -> None:
    key = _story(app, ["A badge is shown"])
    ac = f"{key}.AC-1"
    fixed = GOOD.replace('get_by_test_id("badge")', 'get_by_role("status")')
    box = _Sandbox(monkeypatch, ("failed", "strict mode violation"),
                   ("failed", "AssertionError: Locator expected to be visible"))
    _gateway(monkeypatch, _written(ac),
             {"verdict": "test", "reason": "two matches", "body": fixed})

    out = _run(_state(app))

    assert len(box.asked) == 2
    assert not out["node_state"].get("acceptance_attributable")
    assert _deferral(app, ac)[0] == ar.STATUS_DEFERRED_UNPROVEN


def test_an_app_that_did_not_start_is_the_applications_fault_without_a_review(
    app: Path, monkeypatch,
) -> None:
    key = _story(app, ["A badge is shown"])
    ac = f"{key}.AC-1"
    _Sandbox(monkeypatch, ("failed", f"Failed: {st._APP_DID_NOT_START}\nTraceback"))
    gateway = _gateway(monkeypatch, _written(ac))

    out = _run(_state(app))

    assert out["node_state"]["acceptance_attributable"] is True
    assert _deferral(app, ac)[0] == ar.STATUS_ATTRIBUTABLE
    assert len(gateway.prompts) == 1                  # written, never reviewed


def test_a_failure_record_keeps_what_the_test_looked_for() -> None:
    text = ("AssertionError: Locator expected to be visible\n"
            "Actual value: None\n"
            "E   Locator: get_by_text('Grace Hopper')\n"
            "E   Call log:\n"
            "E     - waiting for get_by_text('Grace Hopper')\n"
            "tests/screen/test_story_017_screen.py:31: AssertionError\n"
            "unrelated noise line")
    got = st.failure_summary(text, 600)
    assert got.startswith("AssertionError: Locator expected to be visible")
    assert "get_by_text('Grace Hopper')" in got and "test_story_017_screen.py:31" in got
    assert "unrelated noise" not in got
    assert len(st.failure_summary(text, 120)) == 120
    assert st.failure_summary("", 600) == ""


def test_a_test_wrong_at_birth_is_rewritten_and_run_again(app: Path, monkeypatch) -> None:
    key = _story(app, ["A badge is shown"])
    ac = f"{key}.AC-1"
    box = _Sandbox(monkeypatch, ("failed", "strict mode violation"), ("passed", ""))
    fixed = GOOD.replace('get_by_test_id("badge")', 'get_by_role("status")')
    _gateway(monkeypatch, _written(ac),
             {"verdict": "test", "reason": "two matches", "body": fixed})

    out = _run(_state(app))

    assert len(box.asked) == 2 and _verified(app) == {ac}
    assert not out["node_state"].get("acceptance_attributable")
    assert 'get_by_role("status")' in (app / files.story_path(key)).read_text()


def test_a_broken_test_is_never_blamed_on_the_application(app: Path, monkeypatch) -> None:
    key = _story(app, ["A badge is shown"])
    ac = f"{key}.AC-1"
    _Sandbox(monkeypatch, ("failed", "NameError: name 'foo' is not defined"))
    _gateway(monkeypatch, _written(ac), {"verdict": "application"})

    out = _run(_state(app))

    assert not out["node_state"].get("acceptance_attributable")
    assert not (app / files.story_path(key)).exists()
    status, detail = _deferral(app, ac)
    assert status == ar.STATUS_DEFERRED_SCREEN and "broken" in detail


@pytest.mark.parametrize("result", [
    sp.ScreenProbeResult("unverified", stage="client_build", detail="tsc failed"),
    ("unverified", "Target page, context or browser has been closed"),
    ("timeout", "did not finish in 90s"),
])
def test_what_could_not_be_run_blames_nothing(app: Path, monkeypatch, result) -> None:
    key = _story(app, ["A badge is shown"])
    ac = f"{key}.AC-1"
    _Sandbox(monkeypatch, result)
    _gateway(monkeypatch, _written(ac))

    out = _run(_state(app))

    assert not out["node_state"].get("acceptance_attributable")
    assert "compiler_errors" not in out
    status, detail = _deferral(app, ac)
    assert status == ar.STATUS_DEFERRED_SCREEN and detail.startswith("not run: ")
    (row,) = screen_criteria.unverified(str(app))
    assert "not run" in row["reason"]


def test_no_test_is_written_before_its_screen_exists(app: Path, monkeypatch) -> None:
    key = _story(app, ["A badge is shown"], scope=["client/src/Badge.tsx"])
    ac = f"{key}.AC-1"
    box = _Sandbox(monkeypatch, ("passed", ""))
    gateway = _gateway(monkeypatch, _written(ac))

    _run(_state(app))

    assert gateway.prompts == [] and box.asked == []
    assert "client/src/Badge.tsx" in _deferral(app, ac)[1]
    # Once patching has been asked about the file, the test decides.
    _run(_state(app, loop_counter={screen_criteria.DIRECTED_KEY: [key]}))
    assert _verified(app) == {ac}


def test_a_backend_story_waits_for_the_stories_that_draw_the_screen(
    app: Path, monkeypatch,
) -> None:
    key = _story(app, ["The dashboard shows the count"], scope=["server/app/main.py"])
    ui = _story(app, ["Rejects a bad date"], scope=["client/src/Dash.tsx"], title="UI")
    screen_criteria.sync_checks(str(app))      # the app now has a planned screen
    ac = f"{key}.AC-1"
    _Sandbox(monkeypatch, ("passed", ""))
    gateway = _gateway(monkeypatch, _written(ac))

    _run(_state(app, batch_patched_story_keys=[key]))
    assert gateway.prompts == [] and ui in _deferral(app, ac)[1]

    # A later batch picks the parked criterion up once that story is done.
    _db(app, lambda c, a: story_state.mark_done(c, a, ui))
    _run(_state(app, batch_patched_story_keys=[ui]))
    assert _verified(app) == {ac}


def test_a_criterion_no_screen_test_can_express_is_asked_about_once(
    app: Path, monkeypatch,
) -> None:
    key = _story(app, ["A badge is shown on 29 February"])
    ac = f"{key}.AC-1"
    box = _Sandbox(monkeypatch)
    gateway = _gateway(monkeypatch, {
        "tests": [], "cannot_express": [{"verifies": ac, "reason": "needs a fixed date"}]})
    _run(_state(app))
    _run(_state(app))
    assert len(gateway.prompts) == 1 and box.asked == []
    assert "needs a fixed date" in _deferral(app, ac)[1]


@pytest.mark.parametrize("previous,cfg", [
    ({"node_state": {"acceptance_attributable": True}}, {}),
    ({"node_state": {}}, {"screen_tests": False}),
    ({"node_state": {}}, {"enabled": False}),
])
def test_nothing_runs_while_a_repair_is_pending_or_when_off(
    app: Path, monkeypatch, previous, cfg,
) -> None:
    _story(app, ["A badge is shown"])
    box = _Sandbox(monkeypatch)
    state = _state(app)
    state["acceptance_config"].update(cfg)
    assert _run(state, previous) is previous
    assert box.asked == []


def test_nothing_is_tested_against_an_app_that_did_not_start(app: Path, monkeypatch) -> None:
    key = _story(app, ["A badge is shown"])
    box = _Sandbox(monkeypatch)
    _run(_state(app), {"node_state": {"screen_probe_status": "app_failed"}})
    assert box.asked == []
    assert "page probe" in _deferral(app, f"{key}.AC-1")[1]


def test_settings_come_from_config_and_are_clamped() -> None:
    s = st.TestSettings.from_config({
        "screen_tests": False, "screen_test_retries": 99, "screen_test_timeout_seconds": 1,
        "screen_wait_timeout_seconds": 30, "screen_source_max_chars": 1,
        "birth_check_rounds": 0})
    assert (s.enabled, s.retries, s.test_timeout_seconds, s.wait_seconds,
            s.source_max_chars, s.birth_rounds) == (False, 5, 20, 30, 5000, 0)
    assert st.TestSettings.from_config(None) == st.TestSettings()
    assert (s.failure_detail_chars, s.pinned_date) == (600, "2025-01-15")
    t = st.TestSettings.from_config({
        "screen_failure_detail_chars": 5, "screen_pinned_date": "2024-02-29"})
    assert (t.failure_detail_chars, t.pinned_date) == (100, "2024-02-29")


# --- a screen test ruled impossible -----------------------------------------

def test_regeneration_removes_the_screen_test_for_the_next_pass(tmp_path: Path) -> None:
    ws = str(tmp_path)
    files.write_tests(ws, "STORY-001", {
        "STORY-001.AC-1": _scenario("STORY-001.AC-1"),
        "STORY-001.AC-2": _scenario("STORY-001.AC-2")})
    rel = files.story_path("STORY-001")
    line = files.tests_on_disk(ws, "STORY-001")["STORY-001.AC-1"][1] + 1
    out = test_regeneration._regenerate_screen_suite(
        {"workspace_path": ws, "compiler_errors": [
            {"file": rel, "line": line, "message": "no badge"}]},
        rel=rel, abs_path=str(tmp_path / rel), source=(tmp_path / rel).read_text(),
        reason="contradicts AC-2", loop_counter={}, give_up=lambda *a: {"gave_up": a})
    assert out["node_state"]["test_regeneration"]["criteria"] == ["STORY-001.AC-1"]
    assert set(files.tests_on_disk(ws, "STORY-001")) == {"STORY-001.AC-2"}
    notes = ag.load_scenario_feedback(str(tmp_path / files.SCREEN_DIR))
    assert "contradicts AC-2" in notes["STORY-001.AC-1"][0]


def test_a_screen_test_named_on_the_command_line_is_skipped_elsewhere(tmp_path: Path) -> None:
    """A targeted run, or repair's run_tests, names files that are not collected."""
    ws = str(tmp_path)
    files.write_tests(ws, "STORY-001", {"STORY-001.AC-1": _scenario("STORY-001.AC-1")})
    files.write_conftest(ws, files.render_conftest(
        db_override=None, secret_env=[], auth=None, wait_seconds=5))
    env = {k: v for k, v in os.environ.items() if k != "TEANE_SCREEN_APP_DIR"}
    pytest.importorskip("playwright")
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-rs", "-p", "no:cacheprovider",
         files.story_path("STORY-001")], cwd=ws, env=env, capture_output=True, text=True)
    assert run.returncode == 0 and "1 skipped" in run.stdout, run.stdout


def test_a_planned_file_written_elsewhere_is_not_missing(app: Path) -> None:
    (app / "client/src/pages").mkdir()
    (app / "client/src/pages/Dashboard.tsx").write_text("export default 1\n")
    assert screen_criteria.missing_screen_files(
        str(app), ["client/src/components/Dashboard.jsx", "client/src/Badge.tsx"], []
    ) == ["client/src/Badge.tsx"]


def test_a_probe_status_from_an_earlier_pass_is_forgotten(app: Path) -> None:
    out = asyncio.run(an._probe_screens(
        {"workspace_path": str(app), "acceptance_config": {"enabled": False}},
        {"node_state": {"screen_probe_status": "app_failed", "x": 1}}))
    assert out["node_state"] == {"x": 1}


@pytest.mark.parametrize("detail,tried", [
    ("over repair cap: 500", True), ("screen test failed: no badge", False)])
def test_what_is_tried_again_in_a_later_batch(app: Path, detail: str, tried: bool) -> None:
    key = _story(app, ["A badge is shown"])
    ac = f"{key}.AC-1"
    _db(app, lambda c, a: story_state.record_acceptance_deferral(
        c, a, int(story_state.get_ac_by_key(c, a, ac)["id"]), ar.STATUS_ATTRIBUTABLE, detail))
    candidates, _ = st.select(str(app), [])
    assert [c.ac_key for c in candidates] == ([ac] if tried else [])


def test_the_screen_conftest_asks_the_clock_in_utc():
    from harness import screen_test_files

    text = screen_test_files.render_conftest(
        db_override=None, secret_env=[], auth=None, wait_seconds=10)
    assert "datetime.now(timezone.utc).date()" in text
    assert 'tz="UTC"' in text and "timezone_id=tz" in text
    assert "date.today()" not in text
    # The test process and the served app (which inherits its environment)
    # run on UTC too, so `date.today()` inside a test agrees with `today`.
    assert 'os.environ["TZ"] = "UTC"' in text and "time.tzset()" in text
    assert text.index('os.environ["TZ"]') < text.index("def server(")
    compile(text.replace("{{", "{").replace("}}", "}"), "conftest.py", "exec")


# --- a pinned clock (lumina 01a28cfb: three tests depended on the real date) --

LUMINA_SEAM = {
    "server/app/services/timezone_service.py": (
        "from datetime import datetime\n\n"
        "def today_in_timezone(timezone_name: str) -> datetime:\n"
        "    return datetime.now()\n"),
    "server/app/api/birthdays.py": (
        "from server.app.services.timezone_service import today_in_timezone\n\n"
        "def upcoming(tz):\n    return today_in_timezone(tz)\n"),
    ".teane/serve.py": (
        "from server.app.api import birthdays\n\n"
        "async def app(scope, receive, send):\n"
        "    if scope['type'] != 'http':\n        return\n"
        "    body = str(birthdays.today_in_timezone('UTC').date()).encode()\n"
        "    await send({'type': 'http.response.start', 'status': 200, 'headers': []})\n"
        "    await send({'type': 'http.response.body', 'body': body})\n"),
}


def _seam_workspace(tmp_path: Path) -> Path:
    for rel, src in LUMINA_SEAM.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(src)
    return tmp_path


def test_a_clock_plan_pins_only_what_it_can_and_ignores_a_bad_date(tmp_path: Path) -> None:
    ws = _seam_workspace(tmp_path)
    plan = files.clock_plan(str(ws), "2025-01-15")
    assert plan.can_pin and plan.pinned_now == "2025-01-15T12:00:00+00:00"
    assert "2025-01-15 (Wednesday)" in plan.note() and "at(moment, tz)" in plan.note()
    assert files.clock_plan(str(ws), "tomorrow").pinned_now == ""
    assert files.clock_plan(str(ws), "").pinned_now == ""
    bare = tmp_path / "bare"
    bare.mkdir()
    none = files.clock_plan(str(bare), "2025-01-15")
    assert not none.can_pin and none.pinned_now == ""
    assert "cannot be set from a test" in none.note() and "at(" in none.note()


def test_the_conftest_carries_the_pinned_moment_and_the_launcher(tmp_path: Path) -> None:
    plan = files.clock_plan(str(_seam_workspace(tmp_path)), "2025-01-15")
    text = files.render_conftest(
        db_override=None, secret_env=[], auth=None, wait_seconds=10, clock=plan)
    assert "_PINNED_NOW = '2025-01-15T12:00:00+00:00'" in text
    assert "screen_serve:app" in text and "/__teane/now" in text
    assert "def at(browser, server, request)" in text
    compile(text.replace("{{", "{").replace("}}", "}"), "conftest.py", "exec")
    bare = files.render_conftest(
        db_override=None, secret_env=[], auth=None, wait_seconds=10)
    assert "_PINNED_NOW = ''" in bare and "_LAUNCHER = ''" in bare


def test_a_test_may_use_at_in_place_of_page() -> None:
    body = ('p = at(date(2024, 12, 1), tz="America/Los_Angeles")\n'
            'p.goto("/")\nexpect(p.get_by_text("Sunday")).to_be_visible()')
    assert files.rejection(body) == ""
    assert "def t(page, at):" in files._render_test("STORY-001.AC-1", "t", body)
    assert "never uses the page" in files.rejection('expect(1).to_be_visible()')


def test_the_launcher_pins_the_served_clock_at_start_and_on_request(tmp_path: Path) -> None:
    import subprocess
    import sys

    ws = _seam_workspace(tmp_path)
    plan = files.clock_plan(str(ws), "2025-01-15")
    launcher = tmp_path / "launch"
    launcher.mkdir()
    (launcher / "screen_serve.py").write_text(plan.launcher())
    driver = (
        "import asyncio, json, os\n"
        "import screen_serve\n"
        "async def call(method, path, body=b''):\n"
        "    sent = []\n"
        "    async def receive():\n"
        "        return {'type': 'http.request', 'body': body, 'more_body': False}\n"
        "    async def send(m):\n"
        "        sent.append(m)\n"
        "    await screen_serve.app({'type': 'http', 'method': method, 'path': path}, receive, send)\n"
        "    return sent[0]['status'], sent[-1]['body'].decode()\n"
        "async def main():\n"
        "    out = [await call('GET', '/today')]\n"
        "    out.append(await call('POST', '/__teane/now', json.dumps({'now': '2024-12-01T20:00:00+00:00'}).encode()))\n"
        "    out.append(await call('GET', '/today'))\n"
        "    out.append((await call('POST', '/__teane/now', b'not json'))[0])\n"
        "    print(json.dumps(out))\n"
        "asyncio.run(main())\n")
    env = {**__import__("os").environ, "TEANE_SCREEN_NOW": plan.pinned_now,
           "PYTHONPATH": f"{ws}:{ws / '.teane'}:{launcher}", "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([sys.executable, "-c", driver], env=env, cwd=str(ws),
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    import json as _json
    first, pinned, second, bad = _json.loads(done.stdout.strip().splitlines()[-1])
    assert first == [200, "2025-01-15"]            # pinned from TEANE_SCREEN_NOW at start
    assert pinned == [204, ""]
    assert second == [200, "2024-12-01"]           # and again by the request
    assert bad == 400                              # a bad moment says so
