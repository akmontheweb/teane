"""A criterion about the screen is not verified by an API test (ADR-0016).

lumina 01a23d2a batch 112 recorded "Quick actions are hidden when contact
channels are absent" and "Notification badge shows today and next 7 days
count" as passed. The app had no quick actions and no badge: its page was a
list of names, and three of the planned screen files were never written.
"""

from __future__ import annotations

import asyncio
import os
import pathlib

import pytest

from harness import acceptance_gen as ag
from harness import acceptance_node as an
from harness import acceptance_run as ar
from harness import cli, screen_criteria, story_loop, story_state

#: Criterion titles from lumina, with whether each describes the screen.
LUMINA = [
    ("Today celebration displayed with age badge", True),
    ("Quick actions are hidden when contact channels are absent", True),
    ("Notification badge shows today and next 7 days count", True),
    ("Reject a date of birth in the future", False),
]


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "lumina-screen"
    (root / "server" / "app").mkdir(parents=True)
    (root / "server" / "app" / "main.py").write_text(
        "def create_app():\n    return None\n")
    return root


def _seed(ws, criteria, *, scope=("client/src/App.tsx",)) -> str:
    app = story_state.app_name_for_workspace(str(ws))
    conn = story_state.open_story_db()
    try:
        story_state.ensure_feature(conn, app, "f", name="F")
        (key,) = story_state.create_stories(conn, app, [{
            "title": "Dashboard", "feature": "f",
            "acceptance_criteria": list(criteria),
            "scope_files": list(scope),
        }])
        return key
    finally:
        conn.close()


def _with_db(ws, fn):
    app = story_state.app_name_for_workspace(str(ws))
    conn = story_state.open_story_db()
    try:
        return fn(conn, app)
    finally:
        conn.close()


def _link(ws, ac_key, provenance):
    def _do(conn, app):
        ac = story_state.get_ac_by_key(conn, app, ac_key)
        story_state.link_test_to_ac(
            conn, app, f"tests/{provenance or 'unit'}.py", int(ac["id"]),
            test_function_name=f"test_{provenance}", provenance=provenance,
        )
    _with_db(ws, _do)


def _unmet(ws) -> list[str]:
    return _with_db(ws, lambda conn, app: [
        r["ac_key"] for r in story_state.acs_without_verifying_test(conn, app)])


# ---------------------------------------------------------------------------
# Which criteria need a screen
# ---------------------------------------------------------------------------


class TestTheFloor:
    @pytest.mark.parametrize("text,screen", LUMINA)
    def test_lumina_titles(self, text, screen):
        assert screen_criteria.names_screen(text) is screen

    def test_the_scenario_block_decides_when_the_title_does_not(self, ws):
        spec = (
            "Scenario: No celebrations today\n"
            "  Given no contact has a birthday today\n"
            "  Then the dashboard says nobody is celebrating\n"
            "Scenario: Reject a future date\n"
            "  Then the API returns 422\n"
        )
        block = screen_criteria.criterion_block(spec, "No celebrations today")
        assert "dashboard" in block and "422" not in block
        assert screen_criteria.names_screen(block)

    def test_checks_are_the_union_of_the_writer_and_the_floor(self, ws):
        key = _seed(ws, ["Quick actions are hidden", "Rejects a bad date"])

        screen = screen_criteria.sync_checks(
            str(ws), declared={f"{key}.AC-1": {"api"}, f"{key}.AC-2": {"api"}})

        assert screen == {f"{key}.AC-1"}
        stored = _with_db(ws, lambda c, a: [
            story_state.get_ac_by_key(c, a, f"{key}.AC-{i}")["checks"]
            for i in (1, 2)])
        assert stored == [{"api", "screen"}, {"api"}]

    def test_a_later_answer_cannot_take_a_check_away(self, ws):
        key = _seed(ws, ["Totals are right"])
        screen_criteria.sync_checks(str(ws), declared={f"{key}.AC-1": {"screen"}})

        again = screen_criteria.sync_checks(
            str(ws), declared={f"{key}.AC-1": {"api"}})

        assert again == {f"{key}.AC-1"}

    def test_rewritten_text_is_a_new_criterion(self, ws):
        key = _seed(ws, ["A badge is shown"])
        screen_criteria.sync_checks(str(ws))

        def _rewrite(conn, app):
            ac = story_state.get_ac_by_key(conn, app, f"{key}.AC-1")
            story_state.create_acceptance_criteria(
                conn, app, int(ac["story_id"]),
                [{"ac_key": f"{key}.AC-1", "text": "Returns 422", "ordinal": 1}])
            return story_state.get_ac_by_key(conn, app, f"{key}.AC-1")["checks"]

        assert _with_db(ws, _rewrite) == set()

    def test_an_app_without_a_ui_has_no_screen_checks(self, ws):
        _seed(ws, ["The report is shown"], scope=("server/app/report.py",))
        assert screen_criteria.sync_checks(
            str(ws), declared={"STORY-001.AC-1": {"screen"}}) == set()


# ---------------------------------------------------------------------------
# What counts as verified
# ---------------------------------------------------------------------------


class TestVerified:
    def test_every_needed_check_must_have_passed(self, ws):
        key = _seed(ws, ["A badge is shown", "Rejects a bad date"])
        screen_criteria.sync_checks(
            str(ws), declared={f"{key}.AC-1": {"api"}, f"{key}.AC-2": {"api"}})

        _link(ws, f"{key}.AC-1", "build")
        _link(ws, f"{key}.AC-2", "build")
        assert _unmet(ws) == [f"{key}.AC-1"]

        _link(ws, f"{key}.AC-1", "screen")
        assert _unmet(ws) == []

    def test_a_screen_only_criterion_needs_only_the_screen(self, ws):
        key = _seed(ws, ["A badge is shown"])
        screen_criteria.sync_checks(str(ws))
        _link(ws, f"{key}.AC-1", "screen")
        assert _unmet(ws) == []

    def test_a_unit_test_marker_does_not_verify_a_screen(self, ws):
        key = _seed(ws, ["A badge is shown"])
        screen_criteria.sync_checks(str(ws))
        _link(ws, f"{key}.AC-1", "")
        assert [r["ac_key"] for r in screen_criteria.unverified(str(ws))] == [
            f"{key}.AC-1"]

    def test_the_views_say_so_beside_done(self, ws):
        key = _seed(ws, ["A badge is shown"])
        screen_criteria.sync_checks(str(ws))

        def _views(conn, app):
            story_state.mark_done(conn, app, key)
            return story_state.regenerate_markdown_views(conn, str(ws))

        stories_md, trace_md = _with_db(ws, _views)
        assert "1 screen criterion unverified" in pathlib.Path(stories_md).read_text()
        assert "screen not checked" in pathlib.Path(trace_md).read_text()

    def test_a_needs_browser_deferral_is_carried_over(self, ws):
        key = _seed(ws, ["Totals are right"])

        def _to_v6(conn, app):
            ac = story_state.get_ac_by_key(conn, app, f"{key}.AC-1")
            story_state.record_acceptance_deferral(
                conn, app, int(ac["id"]), "deferred:needs-browser", "ui-only")
            conn.execute("ALTER TABLE acceptance_criteria DROP COLUMN checks")
            conn.execute(
                "UPDATE schema_meta SET value = '6' WHERE key = 'schema_version'")
            conn.commit()

        _with_db(ws, _to_v6)

        def _read(conn, app):
            return (
                story_state.get_ac_by_key(conn, app, f"{key}.AC-1")["checks"],
                [d["status"] for d in
                 story_state.list_acceptance_deferrals(conn, app)],
            )

        assert _with_db(ws, _read) == ({"screen"}, ["deferred:awaiting-screen"])


# ---------------------------------------------------------------------------
# The batch 112 replay, through the acceptance node
# ---------------------------------------------------------------------------


def _state(ws, key):
    return {
        "acceptance_config": {
            "enabled": True, "scenario_source": "llm",
            "integration_dir": "tests/acceptance", "seed_source": "fallback",
        },
        "workspace_path": str(ws), "current_batch_id": 0,
        "batch_patched_story_keys": [key], "budget_remaining_usd": 5.0,
        "loop_counter": {}, "node_state": {}, "sandbox_config": {},
    }


def _install(monkeypatch, *, scenarios: bool):
    """The writer answers "api" for everything and every API test passes —
    what batch 112 saw."""
    import harness.graph as graph

    asked: list[str] = []

    async def _generate(ctx, **kw):
        keys = [a["ac_key"] for a in ctx.acceptance_criteria]
        asked.extend(keys)
        return ag.AcceptanceGenResult(
            story_key=ctx.story_key,
            budget_remaining_usd=kw["budget_remaining_usd"],
            scenarios=[
                ag.AcceptanceScenario(
                    k, f"test_{k.replace('.', '_').replace('-', '_').lower()}",
                    "resp = client.get('/x')\nassert resp.status_code == 200")
                for k in keys
            ] if scenarios else [],
            checks={k: {"api"} if scenarios else {"screen"} for k in keys},
        )

    def _passes(written, workspace):
        out = []
        for path in written:
            for line in pathlib.Path(path).read_text().splitlines():
                if line.startswith("def test_"):
                    out.append(ar.TestOutcome(
                        nodeid=f"{os.path.relpath(path, workspace)}::"
                               f"{line[4:line.index('(')]}",
                        passed=True, pytest_status="PASSED"))
        return out

    monkeypatch.setattr(graph, "get_gateway", lambda: object())
    monkeypatch.setattr(ag, "generate_acceptance_scenarios", _generate)
    monkeypatch.setattr(an, "_make_sandbox_runner", lambda state, d: _passes)
    return asked


class TestBatch112:
    def test_api_passes_leave_the_screen_criteria_unverified(
        self, ws, monkeypatch,
    ):
        key = _seed(ws, [text for text, _ in LUMINA])
        _install(monkeypatch, scenarios=True)

        out = asyncio.run(an.acceptance_node(_state(ws, key)))

        screen = [f"{key}.AC-{i}" for i in (1, 2, 3)]
        summary = out["node_state"]["acceptance_summary"]
        assert summary["passed_acs"] == [f"{key}.AC-4"]
        assert summary["deferred_acs"] == [
            (k, ar.STATUS_DEFERRED_SCREEN) for k in screen]
        assert [r["ac_key"] for r in screen_criteria.unverified(str(ws))] == screen
        assert _unmet(ws) == screen
        assert out["node_state"]["acceptance_attributable"] is False

    def test_a_passed_api_check_is_not_bought_again(self, ws, monkeypatch):
        key = _seed(ws, [text for text, _ in LUMINA])
        asked = _install(monkeypatch, scenarios=True)
        asyncio.run(an.acceptance_node(_state(ws, key)))
        asked.clear()

        asyncio.run(an.acceptance_node(_state(ws, key)))

        assert asked == []
        assert len(screen_criteria.unverified(str(ws))) == 3

    def test_not_runtime_does_not_excuse_a_screen(self, ws, monkeypatch):
        key = _seed(ws, ["A badge is shown"])
        _install(monkeypatch, scenarios=False)

        async def _generate(ctx, **kw):
            return ag.AcceptanceGenResult(
                story_key=ctx.story_key,
                budget_remaining_usd=kw["budget_remaining_usd"],
                not_runtime={f"{key}.AC-1": "checked by review"})

        monkeypatch.setattr(ag, "generate_acceptance_scenarios", _generate)

        out = asyncio.run(an.acceptance_node(_state(ws, key)))

        assert out["node_state"]["acceptance_summary"]["deferred_acs"] == [
            (f"{key}.AC-1", ar.STATUS_DEFERRED_SCREEN)]

    def test_screen_only_criteria_are_parked_and_reported(self, ws, monkeypatch):
        key = _seed(ws, ["A badge is shown"])
        _install(monkeypatch, scenarios=False)

        out = asyncio.run(an.acceptance_node(_state(ws, key)))

        assert out["node_state"]["acceptance_summary"]["deferred_acs"] == [
            (f"{key}.AC-1", ar.STATUS_DEFERRED_SCREEN)]
        assert _with_db(ws, lambda c, a: [
            d["status"] for d in story_state.list_acceptance_deferrals(c, a)
        ]) == [ar.STATUS_DEFERRED_SCREEN]


# ---------------------------------------------------------------------------
# The run is partial, and keeps its work
# ---------------------------------------------------------------------------


class TestTheRunIsPartial:
    def test_build_exits_partial_and_lists_them(self, ws, capsys):
        key = _seed(ws, ["A badge is shown"])
        final = {"exit_code": 0, "node_state": {}}

        cli._report_screen_criteria(final, str(ws), "build")

        assert f"{key}.AC-1" in capsys.readouterr().out
        assert final["exit_code"] == 0  # the graph's: nothing is rolled back
        assert cli._resolve_cli_exit_code(
            graph_exit_code=0, final_state=final) == cli.EXIT_PARTIAL_SUCCESS

    @pytest.mark.parametrize("flow,node_state", [
        ("deploy", {}), ("test", {}), ("build", {"hitl_abandon": True}),
    ])
    def test_other_endings_are_left_alone(self, ws, flow, node_state):
        _seed(ws, ["A badge is shown"])
        final = {"node_state": dict(node_state)}
        cli._report_screen_criteria(final, str(ws), flow)
        assert "screen_unverified" not in final["node_state"]

    def test_nothing_unverified_changes_nothing(self, ws, capsys):
        _seed(ws, ["Rejects a bad date"])
        final = {"node_state": {}}
        cli._report_screen_criteria(final, str(ws), "build")
        assert capsys.readouterr().out == ""
        assert cli._resolve_cli_exit_code(
            graph_exit_code=0, final_state=final) == cli.EXIT_CLEAN


# ---------------------------------------------------------------------------
# A planned screen file that was never written
# ---------------------------------------------------------------------------


class TestMissingScreenFiles:
    PLANNED = [
        "server/app/api/birthdays.py",
        "client/src/App.tsx",
        "client/src/components/Dashboard.tsx",
        "client/src/components/BirthdayCard.jsx",
        "client/src/components/QuickActions.tsx",
        "client/src/components/QuickActions.test.tsx",
    ]

    def test_names_only_the_screen_files_nobody_wrote(self, ws):
        (ws / "client" / "src").mkdir(parents=True)
        (ws / "client" / "src" / "App.tsx").write_text("export default 1")

        missing = screen_criteria.missing_screen_files(
            str(ws), self.PLANNED, ["client/src/components/BirthdayCard.tsx"])

        assert missing == [
            "client/src/components/Dashboard.tsx",
            "client/src/components/QuickActions.tsx",
        ]

    def _planned_story(self, ws):
        _seed(ws, ["A badge is shown"])
        app = story_state.app_name_for_workspace(str(ws))
        conn = story_state.open_story_db()
        try:
            story_state.create_stories(
                conn, app, [{"title": "Next", "feature": "f"}])
        finally:
            conn.close()
        base = {"workspace_path": str(ws), "session_id": "s",
                "story_batch_size": 5}
        batch = story_loop.batch_planner_node(base)["current_batch_id"]
        base["current_batch_id"] = batch
        first = story_loop.story_loop_node(base)
        assert first["current_story_id"] == "STORY-001"
        return base

    def test_the_story_gets_one_more_turn_then_advances(self, ws):
        base = self._planned_story(ws)
        counter = {screen_criteria.DIRECTED_KEY: ["STORY-001"]}

        again = story_loop.story_loop_node({
            **base, "current_story_id": "STORY-001", "loop_counter": counter,
            "story_modified_baseline": ["before.py"],
            "modified_files": ["before.py", "client/src/App.tsx"],
            "node_state": {"patch_success": 2,
                           "screen_files_missing": ["client/src/D.tsx"]},
        })
        assert again["current_story_id"] == "STORY-001"
        assert again["story_modified_baseline"] == ["before.py"]

        # The extra turn writes nothing: advance anyway, never block.
        after = story_loop.story_loop_node({
            **base, "current_story_id": "STORY-001",
            "loop_counter": {**counter, "consecutive_zero_patch_rounds": 1},
            "node_state": {"patch_success": 0, "screen_files_missing": []},
        })
        assert after["current_story_id"] == "STORY-002"
        assert after["loop_counter"]["consecutive_zero_patch_rounds"] == 0

    def test_a_story_never_asked_is_retried_as_before(self, ws):
        base = self._planned_story(ws)
        out = story_loop.story_loop_node({
            **base, "current_story_id": "STORY-001",
            "node_state": {"patch_success": 0},
        })
        assert out["current_story_id"] == "STORY-001"
