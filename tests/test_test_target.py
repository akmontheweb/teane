"""``teane test``: the build's screen tests against the deployed image
(FR-073, ADR-0016 phase 4). Only docker and the sandbox are stood in for."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from harness import acceptance_gen as ag
from harness import acceptance_run as ar
from harness import appdeploy, cli, flow_state, screen_criteria, screen_suite, story_state
from harness import screen_probe as sp
from harness import screen_probe_runner as runner
from harness import screen_test_files as files
from harness import screen_tests as st
from harness import test_defects as defects
from harness import test_target as target

BODY = 'page.goto("/")\nexpect(page.get_by_text("Hello")).to_be_visible()'
IMAGE = "screen-app:abc123"
CONFIG = {"acceptance": {"enabled": True}}


# --- a workspace as a build and a deploy leave it ---------------------------

def _image_files(root: Path) -> None:
    for rel, text in {
        ".teane/serve.py": "app = None\n",
        "server/app/main.py": "def create_app():\n    return None\n",
        "server/requirements.txt": "fastapi\nuvicorn\n",
        "server/requirements.lock": "fastapi==1\n",
        "client/dist/index.html": "<div id=root></div>\n",
    }.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)


@pytest.fixture
def app(tmp_path: Path) -> Path:
    root = tmp_path / "screen-app"
    _image_files(root)
    (root / "client/package.json").write_text("{}\n")
    (root / "client/src").mkdir(parents=True)
    (root / "client/src/App.tsx").write_text("export default function App() { return 1; }\n")
    return root


def _db(app: Path, work):
    name = story_state.app_name_for_workspace(str(app))
    conn = story_state.open_story_db()
    try:
        return work(conn, name)
    finally:
        conn.close()


def _story(app: Path, *criteria: str, title: str = "Dashboard", tested: bool = True) -> list[str]:
    """A story whose criteria are on the screen; their AC keys."""
    def _make(conn, name):
        story_state.ensure_feature(conn, name, "f", name="F")
        (key,) = story_state.create_stories(conn, name, [{
            "title": title, "feature": "f", "acceptance_criteria": list(criteria),
            "scope_files": ["client/src/App.tsx"]}])
        return key
    story = _db(app, _make)
    screen_criteria.sync_checks(str(app), story_keys=[story])
    mine = [c for c in st.every_criterion(str(app)) if c.story_key == story]
    if tested:
        files.write_tests(str(app), story, {
            c.ac_key: ag.AcceptanceScenario(c.ac_key, "shows", BODY) for c in mine})
        records = files.load_records(str(app))
        records.update({c.ac_key: {"digest": c.digest} for c in mine})
        files.save_records(str(app), records)
    return [c.ac_key for c in mine]


def _criterion(app: Path, key: str) -> st.Criterion:
    return next(c for c in st.every_criterion(str(app)) if c.ac_key == key)


def _pass_in_build(app: Path, *keys: str) -> None:
    st.record_passed(str(app), [(_criterion(app, k), "test_x") for k in keys])
    _db(app, lambda c, a: [story_state.link_test_to_ac(
        c, a, "tests/integration/t.py", _criterion(app, k).ac_id, provenance="build")
        for k in keys])


def _verified(app: Path) -> set[str]:
    return _db(app, lambda c, a: story_state.acs_verified_with_provenance(c, a, "screen"))


def _deferral(app: Path, key: str) -> tuple[str, str]:
    return _db(app, st._deferrals).get(key, ("", ""))


def _deploy(app: Path, image: str = IMAGE) -> None:
    flow_state.record_flow_completion(
        workspace_path=str(app), flow="build", session_id="b", exit_code=0)
    flow_state.record_flow_completion(
        workspace_path=str(app), flow="deploy", session_id="d", exit_code=0,
        summary={"image": image, "source": sp.source_hash(str(app))} if image else None)


class _Machine:
    """Docker holding one image, and a sandbox answering by criterion."""

    def __init__(self, monkeypatch, answers: dict | None = None, *, create=(0, "cid\nWARNING: The requested image's platform does not match\n")):
        self.docker: list[list[str]] = []
        self.configs: list[dict] = []
        self.kwargs: list[dict] = []
        self.served: list[str] = []
        self.answers = answers or {}
        self.result: sp.ScreenProbeResult | None = None

        async def _cmd(argv, *, cwd, timeout):
            self.docker.append(argv)
            if argv[1] == "create":
                return create
            if argv[1] == "cp":
                _image_files(Path(argv[-1]))
            return 0, ""

        async def _sandbox(workspace, config, **kw):
            self.configs.append(config)
            self.kwargs.append(kw)
            self.served.append((Path(workspace) / config["app_dir"] / ".teane/serve.py").read_text())
            if self.result is not None:
                return self.result
            tests = []
            for t in config["tests"]:
                outcome = next((v for k, v in self.answers.items()
                                if k.lower().replace("-", "_").replace(".", "_") in t["function"]),
                               "passed")
                if isinstance(outcome, str):
                    outcome = {"outcome": outcome}
                tests.append({**t, "message": "", "evidence": "", "flaky": False, **outcome})
            return sp.ScreenProbeResult("ran", tests=tests)

        monkeypatch.setattr(appdeploy, "run_cmd", _cmd)
        monkeypatch.setattr(sp, "run_in_sandbox", _sandbox)


def _test(app: Path, config: dict = CONFIG) -> tuple[int, dict]:
    return asyncio.run(target.run(str(app), config))


FAILED = {"outcome": "failed", "message": "Locator expected to be visible",
          "evidence": "Address: /\nPage:\n- heading"}


# --- what must be there first -----------------------------------------------

def test_nothing_is_tested_without_a_deploy(app: Path, monkeypatch) -> None:
    machine = _Machine(monkeypatch)
    code, report = _test(app)
    assert code == 2 and report["reason"] == "prereq_failed" and "deploy" in report["detail"]
    assert machine.docker == []
    assert "nothing was tested" in target.format_report(report)


def test_a_deploy_that_names_no_image_is_refused(app: Path) -> None:
    _deploy(app, image="")
    ok, why = flow_state.check_test_prereqs(str(app))
    assert not ok and "teane deploy" in why


def test_a_deploy_of_other_source_is_refused(app: Path) -> None:
    """Also when the patch that changed it stopped half way and left no marker."""
    _deploy(app)
    assert flow_state.check_test_prereqs(str(app)) == (True, "ok")
    (app / "server/.pytest_cache").mkdir()
    (app / "server/.pytest_cache/x").write_text("1")
    (app / "server/app.db").write_text("rows")
    (app / "tests").mkdir(exist_ok=True)
    (app / "tests/test_x.py").write_text("")
    assert flow_state.check_test_prereqs(str(app)) == (True, "ok")
    (app / "client/src/App.tsx").write_text("export default function App() { return 2; }\n")
    ok, why = flow_state.check_test_prereqs(str(app))
    assert not ok and "changed since it was deployed" in why


def _finish(app: Path, monkeypatch, flow: str, deployment: dict) -> None:
    """Through the graph: the node after the deploy replaces ``node_state``."""
    from harness import deploy, graph

    async def _deployed(_state):
        return {"exit_code": 0, "compiler_errors": [],
                "node_state": {"deployment": deployment}}

    async def _doc(**_kw):
        return str(app / "docs/INSTALLATION.md")
    monkeypatch.setattr(deploy, "_deploy", _deployed)
    monkeypatch.setattr(graph, "get_gateway", lambda: object())
    monkeypatch.setattr(cli, "synthesize_installation", _doc)
    state = graph.create_initial_state(
        workspace_path=str(app), initial_prompt="x", build_command="make test",
        flow="deploy", install_doc=True, config={})
    final = asyncio.run(graph.compile_graph().ainvoke(
        state, {"configurable": {"thread_id": "t"}}))
    assert "deployment" not in final["node_state"]
    cli._finish_run(final, workspace_path=str(app), session_id="s", flow=flow,
                    config={}, prompt="", exit_code=0)


def test_a_deploy_records_the_image_it_put_in_place(app: Path, monkeypatch) -> None:
    _finish(app, monkeypatch, "deploy", {"success": True, "image": IMAGE, "environment": "local"})
    assert flow_state.deployed_image(str(app)) == IMAGE
    assert flow_state.check_test_prereqs(str(app)) == (True, "ok")


def test_a_build_that_deploys_is_a_deploy_too(app: Path, monkeypatch) -> None:
    _finish(app, monkeypatch, "build", {"success": True, "image": IMAGE, "environment": "local"})
    assert flow_state.check_test_prereqs(str(app)) == (True, "ok")


def test_a_build_that_only_verified_its_image_is_not_a_deploy(app: Path, monkeypatch) -> None:
    _finish(app, monkeypatch, "build", {"success": True, "verified_only": True, "image": IMAGE})
    assert flow_state.read_flow_completion(str(app), "build")
    assert flow_state.read_flow_completion(str(app), "deploy") is None


# --- the run ----------------------------------------------------------------

def test_every_criterion_verified_exits_clean(app: Path, monkeypatch) -> None:
    (key,) = _story(app, "The page shows Hello")
    _pass_in_build(app, key)
    _deploy(app)
    machine = _Machine(monkeypatch)
    code, report = _test(app)
    assert (code, report["reason"]) == (0, "ok"), report
    assert report["passed"] == [key]
    # The app came out of the deployed image, is served from there, and the
    # container that held it is gone.
    assert [a[1] for a in machine.docker] == ["create", "cp", "rm"]
    assert machine.docker[0][-1] == IMAGE
    name = machine.docker[0][machine.docker[0].index("--name") + 1]
    assert machine.docker[1][2] == f"{name}:/app" and machine.docker[2][-1] == name
    assert machine.served == ["app = None\n"]
    (config,) = machine.configs
    assert config["run_quarantined"] and config["run_deadline_seconds"] == 3600
    assert "server/requirements.lock" in machine.kwargs[0]["install_step"]
    assert not (app / sp.PROBE_DIR).exists()


def test_a_failure_is_recorded_and_patch_reads_it(app: Path, monkeypatch) -> None:
    good, bad = _story(app, "The page shows Hello", "The page shows a badge")
    _pass_in_build(app, good, bad)
    _deploy(app)
    _Machine(monkeypatch, {bad: FAILED})
    code, report = _test(app)
    assert (code, report["reason"]) == (1, "defects")
    assert _verified(app) == {good}
    assert _deferral(app, bad)[0] == ar.STATUS_DEFERRED_SCREEN

    pending = cli._list_pending_change_request_files(str(app / "change_requests"))
    assert [f"change_requests/{n}" for n in pending] == report["defects"] and len(pending) == 1
    assert not cli._run_requires_pending_change_request("patch", False, pending)
    text = (app / report["defects"][0]).read_text()
    assert bad in text and "shows a badge" in text and "Locator expected" in text
    assert "- heading" in text and good not in text
    # The next patch tries the criterion again, whatever batch it is in.
    assert bad in [c.ac_key for c in st.select(str(app), [])[0]]


def test_the_next_run_removes_the_request_once_it_holds(app: Path, monkeypatch) -> None:
    one, two = _story(app, "The page shows Hello", "The page shows a badge")
    _pass_in_build(app, one, two)
    _deploy(app)
    (app / "change_requests").mkdir()
    (app / "change_requests/CR-1-mine.md").write_text("the operator's own")
    _Machine(monkeypatch, {one: FAILED, two: FAILED})
    _test(app)
    assert len(list((app / "change_requests").iterdir())) == 3
    _Machine(monkeypatch, {two: FAILED})
    _test(app)
    left = sorted(p.name for p in (app / "change_requests").iterdir())
    assert left == ["CR-1-mine.md", defects._file_name(two)]


def test_a_request_is_kept_while_its_criterion_was_not_checked(app: Path, monkeypatch) -> None:
    (key,) = _story(app, "The page shows Hello")
    _pass_in_build(app, key)
    _deploy(app)
    _Machine(monkeypatch, {key: FAILED})
    _test(app)
    _Machine(monkeypatch, {key: "timeout"})
    code, report = _test(app)
    assert code == 4 and list((app / "change_requests").iterdir())


def test_a_test_that_never_passed_is_not_blamed_on_the_application(app: Path, monkeypatch) -> None:
    (key,) = _story(app, "The page shows Hello")
    path = app / files.story_path(_criterion(app, key).story_key)
    path.write_text(ag.quarantine_criterion(path.read_text(), key, "not visible"))
    st.record_failed(str(app), [(_criterion(app, key), "not visible")])
    assert "xfail" in path.read_text()
    _deploy(app)
    _Machine(monkeypatch, {key: FAILED})
    code, report = _test(app)
    # It has never passed on a screen, so the test may be the wrong one: no
    # change request is written, and the record says so.
    assert code == 1 and report["failed"] == [] and report["unproven"] == [key]
    assert report["defects"] == []
    status, detail = _deferral(app, key)
    assert status == ar.STATUS_DEFERRED_UNPROVEN and "screen test failed" in detail
    text = target.format_report(report)
    assert "UNPROVEN" in text and "no change request was written" in text


@pytest.mark.parametrize("outcome,why", [
    ({"outcome": "timeout", "message": "did not finish in 90s"}, "did not finish"),
    ({"outcome": "unverified", "message": "Target crashed"}, "Target crashed"),
    ({"outcome": "error", "message": "NameError: name 'x' is not defined"}, "its test is broken"),
])
def test_no_answer_is_never_a_pass_or_a_defect(app: Path, monkeypatch, outcome, why) -> None:
    good, odd = _story(app, "The page shows Hello", "The page shows a badge")
    _pass_in_build(app, good, odd)
    _deploy(app)
    _Machine(monkeypatch, {odd: outcome})
    code, report = _test(app)
    assert (code, report["reason"]) == (1, "unverified")
    assert why in report["unchecked"][odd] and report["defects"] == []
    assert _verified(app) == {good, odd}        # an earlier pass is not disproved


def test_nothing_answering_is_a_machine_fault(app: Path, monkeypatch) -> None:
    (key,) = _story(app, "The page shows Hello")
    _pass_in_build(app, key)
    _deploy(app)
    machine = _Machine(monkeypatch)
    machine.result = sp.ScreenProbeResult(sp.STATUS_UNVERIFIED, stage="install", detail="no lock")
    code, report = _test(app)
    assert code == 4 and "install: no lock" in report["detail"]
    assert "NOTHING WAS TESTED" in target.format_report(report)


def test_an_image_that_is_gone_says_so(app: Path, monkeypatch) -> None:
    _story(app, "The page shows Hello")
    _deploy(app)
    _Machine(monkeypatch, create=(1, "Unable to find image 'screen-app:abc123' locally"))
    code, report = _test(app)
    assert code == 4 and "Unable to find image" in report["detail"]
    assert "teane deploy" in report["detail"]


def test_requests_go_where_patch_reads(app: Path, monkeypatch) -> None:
    (key,) = _story(app, "The page shows Hello")
    _pass_in_build(app, key)
    _deploy(app)
    _Machine(monkeypatch, {key: FAILED})
    _code, report = _test(app, {**CONFIG, "change_requests_dir": "crs"})
    (name,) = cli._list_pending_change_request_files(str(app / "crs"))
    assert report["defects"] == [f"crs/{name}"] and not (app / "change_requests").exists()


def test_a_shared_request_keeps_the_criterion_that_gave_no_answer(app: Path, monkeypatch) -> None:
    one, two = _story(app, "The page shows Hello", "The page shows a badge")
    _pass_in_build(app, one, two)
    _deploy(app)
    down = {"outcome": "failed", "message": f"Failed: {st._APP_DID_NOT_START}"}
    _Machine(monkeypatch, {one: down, two: down})
    (shared,) = _test(app)[1]["defects"]
    for _ in range(2):
        _Machine(monkeypatch, {one: FAILED, two: "timeout"})
        (second,) = _test(app)[1]["defects"]
        assert second != shared and two in (app / shared).read_text()
        assert len(list((app / "change_requests").iterdir())) == 2


def test_a_failure_is_tried_again_though_its_api_check_waits(app: Path, monkeypatch) -> None:
    (key,) = _story(app, "The page shows Hello")
    _pass_in_build(app, key)
    _db(app, lambda c, a: story_state.record_acceptance_deferral(
        c, a, _criterion(app, key).ac_id, ar.STATUS_DEFERRED_DEP, "no route yet"))
    _deploy(app)
    _Machine(monkeypatch, {key: FAILED})
    _test(app)
    assert key in [c.ac_key for c in st.select(str(app), [])[0]]


def test_a_criterion_with_no_test_is_unverified(app: Path, monkeypatch) -> None:
    (key,) = _story(app, "The page shows Hello", tested=False)
    _deploy(app)
    machine = _Machine(monkeypatch)
    code, report = _test(app)
    assert (code, report["reason"]) == (1, "unverified")
    assert "no screen test" in report["untested"][key] and machine.docker == []


def test_a_test_for_an_earlier_wording_is_not_proof(app: Path, monkeypatch) -> None:
    (key,) = _story(app, "The page shows Hello")
    records = files.load_records(str(app))
    files.save_records(str(app), {**records, key: {"digest": "old"}})
    _deploy(app)
    _Machine(monkeypatch)
    assert "earlier wording" in _test(app)[1]["untested"][key]


def test_criteria_of_any_kind_count_unless_not_enforced(app: Path, monkeypatch) -> None:
    (key,) = _story(app, "The page shows Hello")
    _pass_in_build(app, key)
    _deploy(app)

    def _api_story(conn, name):
        story_state.create_stories(conn, name, [{
            "title": "Api", "feature": "f", "acceptance_criteria": ["POST returns 201"],
            "scope_files": ["server/app/main.py"]}])
    _db(app, _api_story)
    _Machine(monkeypatch)
    code, report = _test(app)
    assert (code, report["reason"]) == (1, "unverified")
    assert "nothing has verified" in target.format_report(report)
    code, report = _test(app, {**CONFIG, "traceability": {"enforce_acs": False}})
    assert code == 0 and "not enforced" in target.format_report(report)


def test_foundation_criteria_do_not_make_the_run_partial(app: Path, monkeypatch) -> None:
    """A foundation story has no acceptance test by design (ADR-0019), so its
    open criteria are listed apart and are not "unverified"."""
    from harness import layering

    (key,) = _story(app, "The page shows Hello")
    _pass_in_build(app, key)
    _deploy(app)

    def _base_story(conn, name):
        story_state.create_stories(conn, name, [{
            "title": "Base", "feature": "f", "acceptance_criteria": ["Rows are stored"],
            "scope_files": ["server/app/models/row.py"]}])
    _db(app, _base_story)
    monkeypatch.setattr(
        layering, "layer_of_story",
        lambda ws, story: layering.FOUNDATION if story == "STORY-002" else None)
    _Machine(monkeypatch)
    code, report = _test(app)
    assert (code, report["reason"]) == (0, "ok")
    assert report["unverified"] == {} and report["foundation"] == ["STORY-002.AC-1"]
    text = target.format_report(report)
    assert "Foundation criteria covered by unit tests only: 1" in text
    assert "Every criterion that has an acceptance test is verified." in text


def test_a_docker_outage_is_raised_not_blamed(app: Path, monkeypatch) -> None:
    from harness import infra
    _story(app, "The page shows Hello")
    _deploy(app)
    _Machine(monkeypatch, create=(127, "docker: not found"))
    with pytest.raises(infra.InfrastructureUnavailable):
        _test(app)


# --- defects ----------------------------------------------------------------

def _failure(key: str, **outcome) -> defects.Failure:
    return (st.Criterion(key, 1, key.split(".")[0], f"{key} holds", False, False, []),
            {"message": "m", "evidence": "", **outcome})


def test_one_fault_is_one_request() -> None:
    # As the conftest cuts a long one: its first lines are gone.
    trace = (f"Page:\n- heading\n{files.SERVER_ERROR}\nin run_in_threadpool\n"
             '  File "/app/server/app/x.py", line 3, in f\n    g()\n'
             "sqlite3.OperationalError: unable to open database file")
    groups = defects.group([
        _failure("STORY-001.AC-1", evidence=trace), _failure("STORY-002.AC-1", evidence=trace),
        _failure("STORY-003.AC-1"), _failure("STORY-003.AC-2"),
    ])
    assert [[c.ac_key for c, _ in g] for g in groups] == [
        ["STORY-001.AC-1", "STORY-002.AC-1"], ["STORY-003.AC-1"], ["STORY-003.AC-2"]]
    down = defects.group([_failure(f"STORY-00{n}.AC-1", message=f"{st._APP_DID_NOT_START}\nx")
                          for n in (1, 2, 3)])
    assert len(down) == 1


def test_the_server_error_is_kept_when_a_long_page_is_cut() -> None:
    text = "Page:\n" + "- row\n" * 900 + f"{files.SERVER_ERROR}\nTraceback\nValueError: bad row"
    cut = st.evidence_of({"evidence": text}, 500)
    assert len(cut) <= 501 and cut.startswith("Page:") and cut.endswith("ValueError: bad row")
    assert st.evidence_of({"evidence": text}, 99999) == text
    assert st.evidence_of({"evidence": "x" * 900}, 500) == "x" * 500
    request = defects._render([_failure("STORY-001.AC-1", evidence=text)], "i")
    assert "ValueError: bad row" in request


# --- the last step of a build -----------------------------------------------

def _state(flow: str = "build", **acceptance) -> dict:
    return {"flow": flow, "acceptance_config": {"enabled": True, **acceptance}}


def test_a_build_ends_by_running_every_screen_test(app: Path, monkeypatch) -> None:
    broken, given_up = _story(app, "The page shows Hello", "The page shows a badge")
    _pass_in_build(app, broken)
    st.record_failed(str(app), [(_criterion(app, given_up), "never appeared")])
    _Machine(monkeypatch, {broken: FAILED, given_up: FAILED})
    asyncio.run(screen_suite.run_at_end_of_build(_state(), str(app), IMAGE))
    assert _verified(app) == set()
    assert {r["ac_key"] for r in screen_criteria.unverified(str(app))} == {broken, given_up}
    assert _deferral(app, broken)[0] == ar.STATUS_DEFERRED_SCREEN
    # One the build already gave up on stays as the build left it.
    assert _deferral(app, given_up) == (
        ar.STATUS_ATTRIBUTABLE, "screen test failed: never appeared")
    assert not (app / "change_requests").exists()


@pytest.mark.parametrize("state", [
    _state("deploy"), _state(enabled=False), _state(screen_tests=False)])
def test_the_final_run_is_for_builds_that_check_screens(app: Path, monkeypatch, state) -> None:
    _story(app, "The page shows Hello")
    machine = _Machine(monkeypatch)
    asyncio.run(screen_suite.run_at_end_of_build(state, str(app), IMAGE))
    assert machine.docker == []


# --- inside the container ---------------------------------------------------

def test_an_app_from_an_image_is_served_as_it_is(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(runner, "_run", lambda *a, **k: pytest.fail("nothing is built"))
    _image_files(tmp_path / "ws" / "x" / "app")
    (tmp_path / "root").mkdir()
    laid = Path(runner.lay_out(str(tmp_path / "ws"), str(tmp_path / "root"), 5, "x/app"))
    assert (laid / "client/dist/index.html").is_file() and (laid / ".teane/serve.py").is_file()


def test_a_set_aside_test_runs_for_real_when_asked(tmp_path: Path) -> None:
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_s.py").write_text(
        "import pytest\n\n@pytest.mark.xfail(reason='r', strict=False)\n"
        "def test_a():\n    assert 0, 'still wrong'\n")
    case = {"file": "test_s.py", "function": "test_a"}
    log = str(tmp_path / "log")
    assert runner.run_one(case, "", str(tmp_path), log, 60)["outcome"] == "xfail"
    found = runner.run_one(case, "", str(tmp_path), log, 60, ("--runxfail",))
    assert found["outcome"] == "failed" and "still wrong" in found["message"]


# --- the command ------------------------------------------------------------

def test_the_command_takes_a_workspace_and_no_prompt() -> None:
    args = cli.build_parser().parse_args(["test", "-w", "/tmp/x"])
    assert args.command == "test"
    for gone in ("--scope=full", "--retries=0", "--no-cleanup", "-p=x", "--git=true"):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(["test", "-w", "/tmp/x", gone])


def test_the_command_never_enters_the_build(app: Path, monkeypatch, capsys) -> None:
    """With no specification on disk it used to start writing one."""
    (key,) = _story(app, "The page shows Hello")
    _pass_in_build(app, key)
    _deploy(app)
    _Machine(monkeypatch, {key: FAILED})
    monkeypatch.setattr(cli, "discover_config", lambda _w: dict(CONFIG))
    monkeypatch.setattr(cli, "_preflight_config_env_report", lambda _c: None)
    monkeypatch.setattr(cli, "_configure_session_logging", lambda *a: None)

    async def _never(*_a, **_k):
        pytest.fail("teane test entered the build")
    monkeypatch.setattr(cli, "cmd_run", _never)
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr("harness.observability.emit_event",
                        lambda name, **f: events.append((name, f)))
    args = cli.build_parser().parse_args(["test", "-w", str(app)])
    assert asyncio.run(cli.cmd_test(args)) == 1
    assert f"FAILED   {key}" in capsys.readouterr().out
    name, fields = [e for e in events if e[0] == target.EVENT][-1]
    assert fields["failed"] == [key] and fields["exit_code"] == 1
    assert not (app / "docs").exists()

    from harness.dashboard_v5views import render_session_test_results_card
    log = app / "log.jsonl"
    log.write_text(json.dumps({"event": name, **fields}) + "\n")
    card = render_session_test_results_card(str(app), str(log))
    assert key in card and "/api/workspace-file" in card
