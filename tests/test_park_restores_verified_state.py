"""Parking undoes the chase.

lumina 01a23d2a: while two impossible tests kept failing, the compile step
re-ran only those two, so nine minutes of edits to one service were checked
against nothing else. Parking them let the full suite run again and it showed
three tests those edits had broken. The harness now remembers what each red
full-suite run's code looked like and goes back to it when it parks.
"""
from __future__ import annotations

import subprocess

import pytest

from harness import blocker_parking as bp
from harness import graph

T_TZ = "tests/test_timezone.py"
T_AGE = "tests/test_age.py"
SERVICE = "app/service.py"
HELPER = "app/helper.py"

TZ_SRC = "def test_boundary():\n    assert False\n"
AGE_SRC = "def test_badge():\n    assert True\n\n\ndef test_feed():\n    assert True\n"
GOOD = "def age():\n    return 36\n"
CHASED = "def age():\n    return 0\n"

BOUNDARY = f"{T_TZ}::test_boundary"
BADGE = f"{T_AGE}::test_badge"
FEED = f"{T_AGE}::test_feed"


def _output(*failing: str, passed: int = 5, errors: tuple[str, ...] = ()) -> str:
    rows = [f"FAILED {n} - AssertionError: assert False" for n in failing]
    rows += [f"ERROR {n} - RuntimeError: fixture broke" for n in errors]
    counts = [f"{len(failing)} failed"] if failing else []
    counts.append(f"{passed} passed")
    if errors:
        counts.append(f"{len(errors)} error{'s' if len(errors) > 1 else ''}")
    return "\n".join([
        "=========================== short test summary info ============================",
        *rows,
        f"========================= {', '.join(counts)} in 1.20s =========================",
    ])


@pytest.fixture
def ws(tmp_path):
    for rel, body in {T_TZ: TZ_SRC, T_AGE: AGE_SRC, SERVICE: GOOD}.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    return tmp_path


def _full_run(lc, ws, *failing, batch=3):
    return bp.record_verified_state(
        lc, workspace=str(ws), batch_id=batch,
        failing_nodeids=bp.complete_failing_nodeids(_output(*failing)),
    )


def _repair(lc, ws, files: dict[str, str]):
    """What repair_node does around its patch application."""
    bp.remember_before_patch(lc, str(ws), list(files))
    for rel, body in files.items():
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text(body)
    bp.remember_after_patch(lc, str(ws), list(files))


def _state(ws, lc, *failing, **over):
    state = {
        "workspace_path": str(ws),
        "session_id": "sess",
        "current_batch_id": 3,
        "loop_counter": lc,
        "compiler_errors": [
            {"file": n.split("::")[0], "severity": "error",
             "error_code": "AssertionError", "message": "assert False",
             "pytest_nodeid": n}
            for n in failing
        ],
        "node_state": {"last_build_output": _output(*failing)},
        "modified_files": [SERVICE],
    }
    state.update(over)
    return state


def _park(state):
    return bp.park_blocker(state, trigger="repair_loop_limit", cap_reason="cap")


class TestTheCompleteFailingSet:
    def test_every_row_of_a_finished_run(self):
        out = _output(BOUNDARY, f"{T_AGE}::test_p[a b]", errors=(FEED,))
        assert bp.complete_failing_nodeids(out) == [
            BOUNDARY, f"{T_AGE}::test_p[a b]", FEED,
        ]

    def test_a_run_that_was_cut_off_names_nothing(self):
        assert bp.complete_failing_nodeids(
            _output(BOUNDARY).rsplit("\n", 1)[0]) == []

    def test_fewer_rows_than_the_closing_line_counts_names_nothing(self):
        out = _output(BOUNDARY, BADGE).replace(
            f"FAILED {BADGE} - AssertionError: assert False\n", "")
        assert bp.complete_failing_nodeids(out) == []

    def test_a_module_that_did_not_collect_names_nothing(self):
        assert bp.complete_failing_nodeids(
            _output(BOUNDARY, errors=("tests/test_broken.py",))) == []


class TestParametrisedIds:
    def test_a_parameter_holding_two_colons_names_the_function(self, ws):
        tests, _ = bp.failing_tests(
            [{"pytest_nodeid": f"{T_AGE}::test_p[a::b]"}], "", str(ws))
        assert [t.function for t in tests] == ["test_p"]


class TestARestoredDeletionUnderGit:
    def test_a_tracked_file_is_still_staged_and_an_untracked_one_is_not(
        self, ws,
    ):
        subprocess.run(["git", "init", "-q", str(ws)], check=True)
        (ws / HELPER).write_text("X = 1\n")
        subprocess.run(["git", "-C", str(ws), "add", HELPER], check=True)
        (ws / HELPER).unlink()
        untracked = "app/other.py"
        lc: dict = {}
        _full_run(lc, ws, BOUNDARY)
        _repair(lc, ws, {HELPER: "X = 2\n", untracked: "Y = 1\n"})
        state = _state(ws, lc, BOUNDARY, modified_files=[HELPER, untracked])

        _park(state)

        assert state["modified_files"] == [HELPER, T_TZ]


class TestParkingGoesBack:
    def test_the_edits_made_while_chasing_are_undone(self, ws):
        lc: dict = {}
        _full_run(lc, ws, BOUNDARY)
        _repair(lc, ws, {SERVICE: CHASED, HELPER: "X = 1\n"})
        _repair(lc, ws, {SERVICE: CHASED + "# again\n"})
        state = _state(ws, lc, BOUNDARY, modified_files=[SERVICE, HELPER])

        outcome = _park(state)

        assert (ws / SERVICE).read_text() == GOOD
        assert not (ws / HELPER).exists(), "a file the chase created stayed"
        assert outcome.restored == [HELPER, SERVICE]
        assert [t.function for t in outcome.parked] == ["test_boundary"]
        assert "xfail" in (ws / T_TZ).read_text()
        assert state["modified_files"] == [SERVICE, T_TZ]
        assert bp.LC_VERIFIED_STATES not in state["loop_counter"]

    def test_tests_the_chase_broke_are_not_parked(self, ws):
        # Full suite every round: the later runs show the damage.
        lc: dict = {}
        _full_run(lc, ws, BOUNDARY)
        _repair(lc, ws, {SERVICE: CHASED})
        _full_run(lc, ws, BOUNDARY, BADGE, FEED)
        state = _state(ws, lc, BOUNDARY, BADGE, FEED)

        outcome = _park(state)

        assert [t.function for t in outcome.parked] == ["test_boundary"]
        assert (ws / T_AGE).read_text() == AGE_SRC
        assert (ws / SERVICE).read_text() == GOOD

    def test_a_fix_made_along_the_way_is_kept(self, ws):
        # The older state still fails test_badge, which passes now.
        lc: dict = {}
        _full_run(lc, ws, BOUNDARY, BADGE)
        _repair(lc, ws, {SERVICE: CHASED})
        _full_run(lc, ws, BOUNDARY)
        _repair(lc, ws, {SERVICE: CHASED + "# more\n"})
        state = _state(ws, lc, BOUNDARY)

        outcome = _park(state)

        assert (ws / SERVICE).read_text() == CHASED
        assert outcome.restored == [SERVICE]

    def test_nothing_is_restored_over_a_change_repair_did_not_make(self, ws):
        lc: dict = {}
        _full_run(lc, ws, BOUNDARY)
        _repair(lc, ws, {SERVICE: CHASED})
        (ws / SERVICE).write_text("# edited by hand\n")

        outcome = _park(_state(ws, lc, BOUNDARY))

        assert outcome.restored == []
        assert (ws / SERVICE).read_text() == "# edited by hand\n"

    def test_a_state_from_another_batch_is_not_used(self, ws):
        lc: dict = {}
        _full_run(lc, ws, BOUNDARY, batch=2)
        _repair(lc, ws, {SERVICE: CHASED})

        assert _park(_state(ws, lc, BOUNDARY)).restored == []
        assert (ws / SERVICE).read_text() == CHASED

    def test_a_park_that_marks_nothing_changes_nothing(self, ws, monkeypatch):
        lc: dict = {}
        _full_run(lc, ws, BOUNDARY)
        _repair(lc, ws, {SERVICE: CHASED})
        monkeypatch.setattr(
            bp, "apply", lambda *a, **k: bp.ParkOutcome(reason="none"))

        assert _park(_state(ws, lc, BOUNDARY)) is None
        assert (ws / SERVICE).read_text() == CHASED

    def test_a_refused_park_changes_nothing(self, ws):
        lc: dict = {}
        _full_run(lc, ws, BOUNDARY)
        _repair(lc, ws, {SERVICE: CHASED})

        assert _park(_state(ws, lc, BOUNDARY, hitl_max_parked_blockers=0)) is None
        assert (ws / SERVICE).read_text() == CHASED

    def test_paths_outside_the_workspace_are_never_remembered(self, ws):
        lc: dict = {}
        _full_run(lc, ws, BOUNDARY)
        bp.remember_before_patch(lc, str(ws), ["../outside.py", "/etc/hosts"])
        assert lc[bp.LC_VERIFIED_STATES][0]["originals"] == {}

    def test_a_state_that_is_no_better_than_a_later_one_is_dropped(self, ws):
        lc: dict = {}
        _full_run(lc, ws, BOUNDARY, BADGE)
        _full_run(lc, ws, BOUNDARY, BADGE, FEED)
        _full_run(lc, ws, BOUNDARY)
        assert [s["failing"] for s in lc[bp.LC_VERIFIED_STATES]] == [[BOUNDARY]]


# -- the real compiler_node and repair_node ------------------------------


class _Diag:
    def __init__(self, nodeid):
        self.nodeid = nodeid

    def to_dict(self):
        return {
            "file": self.nodeid.split("::")[0], "line": 1, "column": 0,
            "severity": "error", "error_code": "AssertionError",
            "message": "assert False", "semantic_context": "",
            "pytest_nodeid": self.nodeid,
        }


class _Result:
    elapsed_seconds = 0.01
    timed_out = log_truncated = False

    def __init__(self, *failing, named=None):
        self.exit_code = 1 if failing else 0
        self.raw_output = self.full_output = (
            _output(*failing) if failing else "5 passed")
        shown = failing if named is None else named
        self.diagnostics = [_Diag(n) for n in shown]


@pytest.fixture
def sandbox(monkeypatch):
    import harness.sandbox as sandbox_mod

    box: dict = {"runs": [], "results": []}

    class _Executor:
        def __init__(self, **kwargs):
            pass

        async def run(self, command):
            box["runs"].append(command)
            # The last result also answers any per-file isolation re-run.
            results = box["results"]
            return results.pop(0) if len(results) > 1 else results[0]

    monkeypatch.setattr(sandbox_mod, "SandboxExecutor", _Executor)
    return box


def _compile_state(ws, **over):
    state = {
        "workspace_path": str(ws),
        "build_command": "pytest -q",
        "allow_network": False,
        "sandbox_config": {"docker_image": "python:3.14-slim"},
        "loop_counter": {},
        "node_state": {},
        "current_batch_id": 3,
        "run_prod_import_smoke_check": False,
        "run_link_check": False,
        "run_route_check": False,
        "compiler_config": {"client_build_check": False},
    }
    state.update(over)
    return state


class TestCompilerNode:
    @pytest.mark.asyncio
    async def test_a_red_full_run_is_remembered_and_a_green_one_forgets(
        self, ws, sandbox, monkeypatch,
    ):
        sandbox["results"] = [_Result(BOUNDARY, BADGE)]
        events: list = []
        monkeypatch.setattr(
            "harness.observability.emit_event",
            lambda name, **fields: events.append((name, fields)))
        out = await graph.compiler_node(_compile_state(ws))
        assert out["loop_counter"][bp.LC_VERIFIED_STATES][0]["failing"] == [
            BOUNDARY, BADGE,
        ]
        snapshot = dict(events)["loop_counter_snapshot"]["loop_counter"]
        assert bp.LC_VERIFIED_STATES not in snapshot

        sandbox["results"] = [_Result()]
        out = await graph.compiler_node(
            _compile_state(ws, loop_counter=out["loop_counter"]))
        assert bp.LC_VERIFIED_STATES not in out["loop_counter"]

    @pytest.mark.asyncio
    async def test_passing_tests_forget_even_when_a_later_gate_is_red(
        self, ws, sandbox, monkeypatch,
    ):
        async def _client_fails(*args, **kwargs):
            return [{"file": "client/src/App.tsx", "severity": "error",
                     "error_code": "TS2304", "message": "no such name"}]

        monkeypatch.setattr(graph, "_client_build_gate", _client_fails)
        lc: dict = {}
        _full_run(lc, ws, BOUNDARY)
        sandbox["results"] = [_Result()]

        out = await graph.compiler_node(_compile_state(ws, loop_counter=lc))

        assert out["exit_code"] == 1
        assert bp.LC_VERIFIED_STATES not in out["loop_counter"]

    @pytest.mark.asyncio
    async def test_a_skipped_sandbox_leaves_nothing_to_park(self, ws, sandbox):
        sandbox["results"] = [_Result(BOUNDARY)]
        first = await graph.compiler_node(_compile_state(ws))
        (ws / SERVICE).write_text("def age():\n    return missing_name\n")
        sandbox["runs"].clear()

        out = await graph.compiler_node(_compile_state(
            ws, compiler_errors=first["compiler_errors"],
            node_state=first["node_state"],
            loop_counter=first["loop_counter"]))

        assert sandbox["runs"] == [], "the sandbox ran again"
        state = _compile_state(
            ws, compiler_errors=out["compiler_errors"],
            node_state=out["node_state"], loop_counter=out["loop_counter"],
            session_id="s")
        assert _park(state) is None
        assert "xfail" not in (ws / T_TZ).read_text()

    @pytest.mark.asyncio
    async def test_the_rerun_covers_every_failure_not_only_the_diagnosed(
        self, ws, sandbox,
    ):
        # The parser keeps one failure per file and error type, so two of the
        # three never reach the diagnostics.
        sandbox["results"] = [
            _Result(BADGE, FEED, BOUNDARY, named=(BADGE, BOUNDARY))]
        first = await graph.compiler_node(_compile_state(ws))

        sandbox["results"] = [
            _Result(BADGE, FEED, BOUNDARY, named=(BADGE, BOUNDARY))]
        sandbox["runs"].clear()
        out = await graph.compiler_node(_compile_state(
            ws, compiler_errors=first["compiler_errors"],
            node_state=first["node_state"],
            loop_counter=first["loop_counter"]))

        # (Later runs are the per-file isolation re-runs.)
        assert "pytest -q" not in sandbox["runs"], "nothing passed: no full run"
        for nodeid in (BOUNDARY, BADGE, FEED):
            assert nodeid in sandbox["runs"][0]
        assert len(out["loop_counter"][bp.LC_VERIFIED_STATES]) == 1

    @pytest.mark.asyncio
    async def test_progress_in_the_rerun_asks_the_whole_suite_again(
        self, ws, sandbox,
    ):
        sandbox["results"] = [_Result(BOUNDARY, BADGE)]
        first = await graph.compiler_node(_compile_state(ws))

        # test_badge passes in the rerun; the full run then shows the damage.
        sandbox["results"] = [_Result(BOUNDARY), _Result(BOUNDARY, FEED)]
        sandbox["runs"].clear()
        out = await graph.compiler_node(_compile_state(
            ws, compiler_errors=first["compiler_errors"],
            node_state=first["node_state"],
            loop_counter=first["loop_counter"]))

        assert sandbox["runs"][1] == "pytest -q"
        assert out["node_state"]["pytest_failing_nodeids"] == [BOUNDARY, FEED]
        assert [s["failing"] for s in out["loop_counter"][bp.LC_VERIFIED_STATES]
                ] == [[BOUNDARY, BADGE], [BOUNDARY, FEED]]


class TestRepairNodeRemembersWhatItOverwrites:
    @pytest.mark.asyncio
    async def test_the_original_survives_the_patch(self, ws, monkeypatch):
        from harness.gateway import LLMResponse, TokenUsage

        class _Gateway:
            class config:
                repair_fallback = ""
                planning_fallback = ""

            async def dispatch(self, *, messages, role, budget_remaining_usd,
                               **kwargs):
                return LLMResponse(content=(
                    "<<<CREATE_FILE>>>\n"
                    f"file: {HELPER}\n"
                    "content:X = 1\n"
                    "<<<END_CREATE_FILE>>>\n"
                ), usage=TokenUsage(), model="stub"), budget_remaining_usd

            def aggregate_tokens(self, tracker, usage, role=None):
                return tracker or {}

        lc: dict = {}
        _full_run(lc, ws, BOUNDARY)
        graph.set_gateway(_Gateway())
        try:
            out = await graph.repair_node(_compile_state(
                ws, loop_counter=lc, messages=[], modified_files=[],
                compiler_errors=[_Diag(BOUNDARY).to_dict()],
                budget_remaining_usd=5.0, token_tracker={}, exit_code=1,
            ))
        finally:
            graph.set_gateway(None)

        assert (ws / HELPER).exists(), "the patch did not land"
        lc = out["loop_counter"]
        assert lc[bp.LC_VERIFIED_STATES][0]["originals"] == {HELPER: None}
        assert lc[bp.LC_REPAIR_WRITES][HELPER]
