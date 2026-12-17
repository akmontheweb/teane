"""The acceptance tests on disk stand between passes.

Found 2026-12-16 reviewing the harness: the node rewrote a story's module with
only the criteria not passed yet, so 7 of 35 tests of verified criteria were
gone at the end of run 01a27566; a criterion the generator returned nothing for
was in no count; and a deferred criterion was never tried again.
"""

from __future__ import annotations

import asyncio
import os
import pathlib

import pytest

from harness import acceptance_gen as ag
from harness import acceptance_node as an
from harness import acceptance_run as ar
from harness import story_state

MAIN = "def create_app():\n    return None\n"
SUITE = "tests/acceptance"


class App:
    """A workspace with two stories, a generator and a runner that obey it."""

    def __init__(self, root: pathlib.Path, monkeypatch) -> None:
        import harness.graph as graph

        self.root = root
        (root / "server").mkdir(parents=True)
        (root / "server" / "main.py").write_text(MAIN)
        self.name = story_state.app_name_for_workspace(str(root))
        with self._db() as conn:
            story_state.ensure_feature(conn, self.name, "f", name="F")
            self.first, self.second = story_state.create_stories(conn, self.name, [
                {"title": t, "feature": "f", "acceptance_criteria": ["one", "two"]}
                for t in ("Pets", "Reminders")])
        self.asked: list[list[str]] = []
        self.silent: dict[str, int] = {}     # criterion → times the writer says nothing
        self.fails: dict[str, str] = {}      # criterion → the failure its test has
        self.path = "/pets"
        self.test_name = "test_it"

        async def generate(ctx, **kw):
            keys = [a["ac_key"] for a in ctx.acceptance_criteria]
            self.asked.append(keys)
            out = []
            for key in keys:
                if self.silent.get(key, 0) > 0:
                    self.silent[key] -= 1
                    continue
                out.append(ag.AcceptanceScenario(
                    key, f"{self.test_name}_{key[-1]}",
                    f"r = client.get('{self.path}')\nassert r.status_code == 200"))
            return ag.AcceptanceGenResult(
                ctx.story_key, out, kw["budget_remaining_usd"] - 0.1)

        monkeypatch.setattr(graph, "get_gateway", lambda: object())
        monkeypatch.setattr(ag, "generate_acceptance_scenarios", generate)
        monkeypatch.setattr(an, "_make_sandbox_runner", lambda state, d: self._run)
        # The contract probe and the screens are not under test here.
        self.cfg = {"enabled": True, "scenario_source": "llm", "contract_probes": False,
                    "screen_probe": False, "integration_dir": SUITE}

    def _db(self):
        from contextlib import closing
        return closing(story_state.open_story_db(workspace_path=str(self.root)))

    def _run(self, paths, workspace):
        out = []
        for p in paths:
            src = pathlib.Path(p).read_text()
            for fn, (key, first, last) in ag.verifies_by_function(src).items():
                held = "xfail" in "\n".join(src.splitlines()[first - 1:last])
                bad = self.fails.get(key, "")
                status = ("XFAIL" if bad else "XPASS") if held else ("FAILED" if bad else "PASSED")
                out.append(ar.TestOutcome(
                    f"{os.path.relpath(p, workspace)}::{fn}", not bad, bad, status))
        return out

    def check(self, *stories, rounds=0):
        out = asyncio.run(an._verify_criteria({
            "acceptance_config": {**self.cfg, "max_repair_rounds_per_batch": rounds},
            "workspace_path": str(self.root), "current_batch_id": 0,
            "batch_patched_story_keys": list(stories), "budget_remaining_usd": 5.0,
            "loop_counter": {}, "node_state": {}, "sandbox_config": {}}))
        return out

    def module(self, story):
        return (self.root / SUITE / ag.suite_file_name(story)).read_text()

    def deferrals(self):
        with self._db() as conn:
            return {d["ac_key"]: d["status"]
                    for d in story_state.list_acceptance_deferrals(conn, self.name)}

    def verified(self):
        with self._db() as conn:
            return story_state.acs_verified_with_provenance(conn, self.name, "build")


@pytest.fixture
def app(tmp_path, monkeypatch):
    return App(tmp_path / "app", monkeypatch)


NOT_FOUND = "assert 404 == 200 +  where 404 = <Response [404 Not Found]>.status_code"


def test_a_second_pass_keeps_the_tests_of_verified_criteria(app):
    a, b = f"{app.first}.AC-1", f"{app.first}.AC-2"
    app.fails[b] = "assert 1 == 2"
    app.check(app.first)
    app.fails.clear()
    app.check(app.first)
    tests = {v[0] for v in ag.verifies_by_function(app.module(app.first)).values()}
    assert tests == {a, b}
    assert app.verified() == {a, b}


def test_a_criterion_with_a_test_is_judged_by_that_test(app):
    app.fails[f"{app.first}.AC-2"] = "assert 1 == 2"
    app.check(app.first, rounds=2)
    path = app.root / SUITE / ag.suite_file_name(app.first)
    path.write_text(path.read_text().replace("/pets", "/pets?edited=1"))
    app.check(app.first, rounds=2)
    assert len(app.asked) == 1
    assert "edited=1" in app.module(app.first)


def test_a_reworded_criterion_gets_a_new_test(app):
    key = f"{app.first}.AC-2"
    app.fails[key] = "assert 1 == 2"
    app.check(app.first, rounds=2)
    with app._db() as conn:
        conn.execute("UPDATE acceptance_criteria SET text='three' WHERE ac_key=?", (key,))
        conn.commit()
    app.check(app.first, rounds=2)
    assert app.asked[1:] == [[key]]
    assert app.module(app.first).count(f"@verifies: {key}") == 1


def test_a_silent_generator_is_asked_again_for_what_is_missing(app):
    key = f"{app.first}.AC-2"
    app.silent[key] = 1
    out = app.check(app.first)
    assert app.asked[1:] == [[key]]
    assert out["node_state"]["acceptance_summary"]["verified"] == 2
    assert out["budget_remaining_usd"] == pytest.approx(4.8)


def test_a_criterion_without_a_test_is_reported(app):
    key = f"{app.first}.AC-2"
    app.silent[key] = 9
    summary = app.check(app.first)["node_state"]["acceptance_summary"]
    assert (key, ar.STATUS_DEFERRED_NO_TEST) in summary["deferred_acs"]
    assert summary["total"] == 2 and len(app.asked) == 2
    assert app.deferrals() == {key: ar.STATUS_DEFERRED_NO_TEST}


def test_a_criterion_waiting_for_a_route_is_tried_when_the_route_is_built(app):
    app.path = "/reminders"
    key = f"{app.first}.AC-1"
    app.fails[key] = NOT_FOUND
    app.check(app.first)
    assert app.deferrals() == {key: ar.STATUS_DEFERRED_DEP}
    # The build after this one must not fail on it.
    assert "xfail" in app.module(app.first)

    # Not there yet: left alone, and still known to be waiting.
    app.check(app.second)
    assert app.deferrals() == {key: ar.STATUS_DEFERRED_DEP}

    (app.root / "server" / "api.py").write_text(
        "router = APIRouter(prefix='/reminders')\n@router.get('')\ndef f(): ...\n")
    with app._db() as conn:     # something left to verify in the second batch
        conn.execute("DELETE FROM test_verifies_ac WHERE ac_id IN (SELECT id FROM "
                     "acceptance_criteria WHERE ac_key LIKE ?)", (f"{app.second}%",))
        conn.commit()
    app.fails.clear()
    app.check(app.second)
    assert key in app.verified() and app.deferrals() == {}
    assert "xfail" not in app.module(app.first)


def _owe_again(app, story):
    """Leave something to verify in ``story``'s batch."""
    with app._db() as conn:
        conn.execute("DELETE FROM test_verifies_ac WHERE ac_id IN (SELECT id FROM "
                     "acceptance_criteria WHERE ac_key LIKE ?)", (f"{story}%",))
        conn.commit()


@pytest.mark.parametrize("failure", ["assert 1 == 2", NOT_FOUND])
def test_a_criterion_set_aside_counts_once_its_test_passes(app, failure):
    """Parked over the cap, or held back for a route that cannot be recognised:
    the suite runs it every time, and a later batch may have built what it needs."""
    key = f"{app.first}.AC-1"
    app.fails[key] = failure
    app.check(app.first)
    assert key in app.deferrals()
    app.check(app.second)
    assert key in app.deferrals() and key not in app.verified()
    app.fails.clear()
    out = app.check(app.second)      # every criterion of this batch is verified
    assert key in app.verified() and app.deferrals() == {}
    assert "xfail" not in app.module(app.first)
    assert key in out["node_state"]["acceptance_summary"]["passed_acs"]


def test_a_criterion_released_late_is_still_owed_its_screen(app, monkeypatch):
    key = f"{app.first}.AC-1"
    app.path = "/reminders"
    app.fails[key] = NOT_FOUND
    app.check(app.first)
    asked = {}

    def sync(workspace, *, story_keys, declared):
        asked["stories"] = set(story_keys)
        return {key, f"{app.first}.AC-2"}
    monkeypatch.setattr(an.screen_criteria, "sync_checks", sync)
    (app.root / "server" / "api.py").write_text("@app.get('/reminders')\ndef f(): ...\n")
    app.fails.clear()
    app.check(app.second)
    assert asked["stories"] == {app.first, app.second}
    # AC-2 is neither of this batch nor tried again: it is left as it was.
    assert app.deferrals() == {key: ar.STATUS_DEFERRED_SCREEN}


def test_every_test_of_a_criterion_is_held_back():
    source = ("# @verifies: S-1.AC-1\ndef test_a(client):\n    pass\n\n\n"
              "# @verifies: S-1.AC-2\ndef test_b(client):\n    pass\n\n\n"
              "# @verifies: S-1.AC-1\ndef test_c(client):\n    pass\n")
    held = ag.quarantine_criterion(source, "S-1.AC-1", "why")
    assert held.count("xfail") == 2 and held.count("import pytest") == 1
    assert {k for k, _f, _l in ag.verifies_by_function(held).values()} == {"S-1.AC-1", "S-1.AC-2"}
    assert ag.quarantine_criterion(held, "S-1.AC-1", "why") is None
    assert "xfail" not in ag.unquarantine_criterion(held, "S-1.AC-1")


def test_a_reworded_criterion_is_verified_afresh(app):
    key = f"{app.first}.AC-2"
    app.check(app.first)
    assert key in app.verified()
    with app._db() as conn:
        story = story_state.get_ac_by_key(conn, app.name, key)["story_id"]
        row = {"ac_key": key, "ordinal": 2}
        story_state.create_acceptance_criteria(conn, app.name, story, [{**row, "text": " two "}])
    assert key in app.verified()
    with app._db() as conn:
        story_state.create_acceptance_criteria(conn, app.name, story, [{**row, "text": "three"}])
    assert key not in app.verified()
    app.check(app.first)
    assert app.asked[1:] == [[key]] and key in app.verified()


def test_an_outage_while_tests_are_written_suspends_the_run(app, monkeypatch):
    from harness import infra

    asked = []

    async def generate(ctx, **kw):
        asked.append(ctx.story_key)
        raise infra.InfrastructureUnavailable(infra.KIND_PROVIDER, "HTTP 429")
    monkeypatch.setattr(ag, "generate_acceptance_scenarios", generate)
    with pytest.raises(infra.InfrastructureUnavailable):
        app.check(app.first)
    assert len(asked) == 1 and app.deferrals() == {}


def test_a_404_from_a_route_that_is_there_goes_to_repair(app):
    (app.root / "server" / "api.py").write_text("@app.get('/pets')\ndef f(): ...\n")
    key = f"{app.first}.AC-1"
    app.fails[key] = NOT_FOUND
    out = app.check(app.first, rounds=2)
    assert out["node_state"]["acceptance_attributable"]
    assert key in out["compiler_errors"][0]["message"]


def test_a_parked_failure_stays_a_failure_on_the_next_pass(app):
    key = f"{app.first}.AC-1"
    app.fails[key] = "assert 1 == 2"
    app.check(app.first)
    app.check(app.first)
    assert app.deferrals() == {key: ar.STATUS_ATTRIBUTABLE}


def test_one_name_is_never_used_by_two_criteria(app):
    # Outcomes are read back by function name alone.
    bad = f"{app.second}.AC-1"
    app.fails[bad] = "assert 1 == 2"
    app.check(app.first, app.second)
    names = [fn for s in (app.first, app.second) for fn in ag.verifies_by_function(app.module(s))]
    assert len(names) == len(set(names)) == 4
    assert app.deferrals() == {bad: ar.STATUS_ATTRIBUTABLE}
    assert len(app.verified()) == 3


@pytest.mark.parametrize("body, missing", [
    ("client.get('/api/pets/7')", False),              # mounted under a prefix
    ("client.get(f\"/pets/{pet['id']}?x=1\")", False),
    ("client.post('/pets/7')", True),                  # another method
    ("client.get('/owners')", True),
    ("client.get('/pets/7'); client.get('/owners')", True),
    ("client.request(method, url)", True),             # cannot be read
    ("client.request('GET', '/pets')", False),
    ("client.get(f\"/pets/{pet['id']}/notes\")", True),
    ("base = '/api/pets'\nclient.get(f'{base}/7')", False),
    ("client.get('/pets/' + str(pet_id))", False),
    ("client.get('/pets/%s' % pet_id)", False),
    ("client.get('/pets/{}/notes'.format(pet_id))", True),
    ("for path in ('/pets', '/owners/7'):\n    client.get(path)", True),
    ("client.get(f'/pets{query}')", False),
    ("r = client.get('/pets')\nr.json().get('/owners/7/x')", True),
    ("client.get('/pets')\nassert r.json().get('name')", False),
])
def test_which_requests_ask_for_a_route_that_is_missing(body, missing):
    routes = [{"method": "GET", "path": "/pets/{pet_id}"}, {"method": "GET", "path": "/{any}"},
              {"method": "GET", "path": "/pets"}]
    if body.endswith("'/owners')"):
        routes.pop(1)
    assert ag.requests_unbuilt_route(body, routes) is missing


def test_a_planned_route_is_not_answered_by_its_neighbours_parameter():
    built = [{"method": "GET", "path": "/pets/{pet_id}"}]
    planned = [{"method": "GET", "path": "/api/pets/upcoming"},
               {"method": "GET", "path": "/api/pets/{id}"}]
    assert ag.requests_unbuilt_route("client.get('/api/pets/upcoming')", built, planned)
    assert not ag.requests_unbuilt_route("client.get('/api/pets/missing-id')", built, planned)


def test_routes_are_read_off_the_code(tmp_path):
    (tmp_path / "pets.py").write_text(
        "r = APIRouter(dependencies=[Depends(auth)], prefix='/pets')\n"
        "@r.get('')\nasync def a(): ...\n@r.delete(path='/{id}')\ndef b(): ...\n"
        "@mock.patch('server.pets')\ndef c(): ...\n")
    (tmp_path / "notes.py").write_text(
        "router = APIRouter()\n@router.post('/')\ndef a(): ...\n")
    (tmp_path / "main.py").write_text(
        "from app import pets\nfrom app.notes import router as notes\n"
        "app.include_router(pets.r, prefix='/api')\n"
        "app.include_router(notes, prefix='/notes')\n")
    assert sorted((r["method"], r["path"]) for r in ag.discover_routes(str(tmp_path))) == [
        ("DELETE", "/api/pets/{id}"), ("GET", "/api/pets"), ("POST", "/notes/")]


def test_a_route_that_is_only_parameters_does_not_vouch_for_a_longer_path():
    routes = [{"method": "GET", "path": "/{pet_id}"}]
    assert ag.requests_unbuilt_route("client.get('/reminders/7')", routes)


@pytest.mark.parametrize("status, partial", [
    (ar.STATUS_ATTRIBUTABLE, True), (ar.STATUS_DEFERRED_NO_TEST, True),
    (ar.STATUS_DEFERRED_DEP, True), (ar.STATUS_DEFERRED_NOT_RUNTIME, False),
])
def test_a_build_with_unmet_criteria_is_partial(app, status, partial, capsys):
    """The batch seals with them, so the graph itself ends with 0."""
    from harness import cli

    key = f"{app.first}.AC-1"
    with app._db() as conn:
        ac = story_state.get_ac_by_key(conn, app.name, key)
        story_state.record_acceptance_deferral(conn, app.name, int(ac["id"]), status, "why")
    final = {"node_state": {}}
    cli._report_api_criteria(final, str(app.root), "build")
    assert (key in capsys.readouterr().out) is partial
    code = cli._resolve_cli_exit_code(graph_exit_code=0, final_state=final)
    assert code == (cli.EXIT_PARTIAL_SUCCESS if partial else cli.EXIT_CLEAN)


def test_a_criterion_verified_since_is_not_unmet(app):
    from harness import cli

    key = f"{app.first}.AC-1"
    app.fails[key] = NOT_FOUND
    app.check(app.first)
    with app._db() as conn:
        story_state.link_test_to_ac(
            conn, app.name, "t.py", int(story_state.get_ac_by_key(conn, app.name, key)["id"]),
            test_function_name="t", provenance="test")
    final = {"node_state": {}}
    cli._report_api_criteria(final, str(app.root), "build")
    assert "criteria_unmet" not in final["node_state"]
