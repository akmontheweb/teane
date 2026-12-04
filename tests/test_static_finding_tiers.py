"""No static check can stop the tests from running.

lumina 01a23d2a built green, then wrote a test the hygiene rule rejected. That
one finding skipped the sandbox on every later compile: no test ran again,
repair saw nothing but the finding, parking had no failing test to park, and
the run ended. These drive the real ``compiler_node``.
"""

from __future__ import annotations

import pytest

from harness import static_preflight as sp
from harness.graph import compiler_node


class _Diag:
    def __init__(self, data):
        self._data = data

    def to_dict(self):
        return dict(self._data)


class _Result:
    def __init__(self, exit_code, diags=()):
        self.exit_code = exit_code
        self.raw_output = "pytest output"
        self.full_output = self.raw_output
        self.diagnostics = [_Diag(d) for d in diags]
        self.elapsed_seconds = 0.01
        self.timed_out = False
        self.log_truncated = False


@pytest.fixture
def sandbox(monkeypatch):
    """Records every build command run and returns the canned result."""
    import harness.sandbox as sandbox_mod

    box = {"runs": [], "result": _Result(0)}

    class _Executor:
        def __init__(self, **kwargs):
            pass

        async def run(self, command):
            box["runs"].append(command)
            return box["result"]

    monkeypatch.setattr(sandbox_mod, "SandboxExecutor", _Executor)
    return box


def _write(tmp_path, files):
    for rel, body in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)


def _state(tmp_path, **over):
    state = {
        "workspace_path": str(tmp_path),
        "build_command": "pytest -q",
        "allow_network": False,
        "sandbox_config": {"docker_image": "python:3.14-slim"},
        "loop_counter": {},
        "run_prod_import_smoke_check": False,
        "run_link_check": False,
        "run_route_check": False,
        "compiler_config": {"client_build_check": False},
    }
    state.update(over)
    return state


UTC_APP = (
    "from datetime import datetime, timezone\n"
    "def today():\n    return datetime.now(timezone.utc).date()\n"
)
NAIVE_TEST = (
    "from datetime import date\n"
    "def test_x():\n    assert date.today()\n"
)
UNDEFINED = "def test_y():\n    assert missing_name\n"


def _failure(nodeid="tests/test_dates.py::test_x"):
    return {
        "file": nodeid.split("::")[0], "line": 3, "column": 0,
        "severity": "error", "error_code": "AssertionError",
        "message": "assert False", "semantic_context": "traceback",
        "pytest_nodeid": nodeid,
    }


class TestHygieneNeverFailsABuild:
    @pytest.mark.asyncio
    async def test_the_tests_run_and_a_green_build_stays_green(
        self, tmp_path, sandbox,
    ):
        _write(tmp_path, {"app/clock.py": UTC_APP,
                          "tests/test_dates.py": NAIVE_TEST})
        out = await compiler_node(_state(tmp_path))
        assert sandbox["runs"], "the sandbox was skipped"
        assert out["exit_code"] == 0
        assert not out["compiler_errors"]

    @pytest.mark.asyncio
    async def test_a_failing_test_in_that_file_carries_the_hazard(
        self, tmp_path, sandbox,
    ):
        _write(tmp_path, {"app/clock.py": UTC_APP,
                          "tests/test_dates.py": NAIVE_TEST})
        sandbox["result"] = _Result(1, [_failure()])
        out = await compiler_node(_state(tmp_path))
        assert [e["error_code"] for e in out["compiler_errors"]] == [
            "AssertionError"]
        context = out["compiler_errors"][0]["semantic_context"]
        assert "check the test before the production code" in context
        assert "date.today()" in context
        assert "traceback" in context

    @pytest.mark.asyncio
    async def test_a_failure_elsewhere_is_left_alone(self, tmp_path, sandbox):
        _write(tmp_path, {"app/clock.py": UTC_APP,
                          "tests/test_dates.py": NAIVE_TEST})
        sandbox["result"] = _Result(1, [_failure("tests/test_other.py::t")])
        out = await compiler_node(_state(tmp_path))
        assert out["compiler_errors"][0]["semantic_context"] == "traceback"


class TestCertainFindings:
    @pytest.mark.asyncio
    async def test_first_sight_skips_the_sandbox(self, tmp_path, sandbox):
        _write(tmp_path, {"tests/test_u.py": UNDEFINED})
        out = await compiler_node(_state(
            tmp_path, node_state={"patch_failures": ["kept"]}))
        assert sandbox["runs"] == []
        assert out["exit_code"] == 1
        assert out["compiler_errors"][0]["error_code"] == "STATIC_UNDEFINED_NAME"
        # An early return merges node_state; replacing it erased signals.
        assert out["node_state"]["patch_failures"] == ["kept"]

    @pytest.mark.asyncio
    async def test_after_repair_has_seen_it_the_tests_run_too(
        self, tmp_path, sandbox,
    ):
        _write(tmp_path, {"tests/test_u.py": UNDEFINED})
        first = await compiler_node(_state(tmp_path))
        loop_counter = dict(first["loop_counter"])
        sp.note_shown_to_repair(loop_counter, first["compiler_errors"])

        sandbox["result"] = _Result(1, [_failure("tests/test_a.py::test_a")])
        out = await compiler_node(_state(tmp_path, loop_counter=loop_counter))
        assert sandbox["runs"], "real results were withheld"
        assert [e["error_code"] for e in out["compiler_errors"]] == [
            "STATIC_UNDEFINED_NAME", "AssertionError"]

    @pytest.mark.asyncio
    async def test_it_still_fails_a_green_build(self, tmp_path, sandbox):
        _write(tmp_path, {"tests/test_u.py": UNDEFINED})
        first = await compiler_node(_state(tmp_path))
        loop_counter = dict(first["loop_counter"])
        for _ in range(5):
            sp.note_shown_to_repair(loop_counter, first["compiler_errors"])
        out = await compiler_node(_state(tmp_path, loop_counter=loop_counter))
        assert out["exit_code"] == 1


class TestOpinionsExpire:
    @pytest.mark.asyncio
    async def test_an_unsatisfied_opinion_stops_failing_the_build(
        self, tmp_path, sandbox, monkeypatch,
    ):
        finding = {
            "file": "app/schemas.py", "line": 0, "column": 0,
            "severity": "error",
            "error_code": "SPEC_CONSTRAINT_NOT_DECLARED",
            "message": "M.name declares no length constraint",
            "semantic_context": "",
        }
        monkeypatch.setattr(
            sp, "run_static_preflight", lambda ws, **k: [dict(finding)])
        recorded = []
        import harness.graph as graph
        monkeypatch.setattr(
            graph, "_record_static_defects",
            lambda state, findings: recorded.extend(findings))
        _write(tmp_path, {"app/schemas.py": "x = 1\n"})

        loop_counter: dict = {}
        exits = []
        for _ in range(4):
            out = await compiler_node(
                _state(tmp_path, loop_counter=loop_counter))
            exits.append(out["exit_code"])
            loop_counter = dict(out["loop_counter"])
            sp.note_shown_to_repair(loop_counter, out["compiler_errors"])
        # Never skips the tests; fails for the two default rounds, then not.
        assert len(sandbox["runs"]) == 4
        assert exits == [1, 1, 0, 0]
        assert len(recorded) == 1, "recorded once, not per compile"

    @pytest.mark.asyncio
    async def test_zero_rounds_means_never_blocking(
        self, tmp_path, sandbox, monkeypatch,
    ):
        monkeypatch.setattr(sp, "run_static_preflight", lambda ws, **k: [{
            "file": "a.py", "line": 0, "error_code": "ROUTE_UNRESOLVED",
            "message": "m"}])
        import harness.graph as graph
        monkeypatch.setattr(graph, "_record_static_defects", lambda *a: None)
        _write(tmp_path, {"a.py": "x = 1\n"})
        out = await compiler_node(_state(tmp_path, compiler_config={
            "client_build_check": False,
            "static_finding_repair_rounds": 0}))
        assert out["exit_code"] == 0

    @pytest.mark.asyncio
    async def test_a_route_finding_runs_beside_the_tests(
        self, tmp_path, sandbox, monkeypatch,
    ):
        import harness.graph as graph

        async def _routes(**kwargs):
            return [{"file": "client/src/a.ts", "line": 4, "severity": "error",
                     "error_code": "ROUTE_UNRESOLVED", "message": "no route"}]

        monkeypatch.setattr(graph, "_run_route_contract_check", _routes)
        _write(tmp_path, {"a.py": "x = 1\n"})
        out = await compiler_node(_state(tmp_path, run_route_check=True))
        assert sandbox["runs"]
        assert out["exit_code"] == 1
        assert out["compiler_errors"][0]["error_code"] == "ROUTE_UNRESOLVED"


class TestResolvedFindingsAreForgotten:
    @pytest.mark.asyncio
    async def test_a_finding_that_returns_gets_its_allowance_again(
        self, tmp_path, sandbox, monkeypatch,
    ):
        finding = {"file": "a.py", "line": 0, "error_code": "ROUTE_UNRESOLVED",
                   "message": "m"}
        present = [finding]
        monkeypatch.setattr(
            sp, "run_static_preflight", lambda ws, **k: list(present))
        import harness.graph as graph
        monkeypatch.setattr(graph, "_record_static_defects", lambda *a: None)
        _write(tmp_path, {"a.py": "x = 1\n"})
        loop_counter = {sp.LC_SHOWN: {sp.finding_key(finding): 9},
                        sp.LC_EXPIRED: [sp.finding_key(finding)]}

        present.clear()  # fixed
        out = await compiler_node(_state(tmp_path, loop_counter=loop_counter))
        assert out["loop_counter"][sp.LC_SHOWN] == {}

        present.append(finding)  # regressed
        out = await compiler_node(
            _state(tmp_path, loop_counter=dict(out["loop_counter"])))
        assert out["exit_code"] == 1


class TestRepairLedger:
    def test_only_static_findings_are_counted_once_per_round(self):
        marked = {"error_code": "X", "file": "a", "message": "m",
                  sp.STATIC_MARK: True}
        lc: dict = {}
        sp.note_shown_to_repair(lc, [marked, dict(marked), _failure()])
        assert list(lc[sp.LC_SHOWN].values()) == [1]

    def test_the_line_number_is_not_part_of_identity(self):
        a = {"error_code": "X", "file": "a", "message": "m", "line": 1}
        assert sp.finding_key(a) == sp.finding_key({**a, "line": 9})
