"""ADR-0010 step 2: the repair model can run a test.

Before this, ``tool_schemas.py`` offered edit and read tools only. A patch
was a guess checked by the next full outer cycle, and lumina run 01a21db1
spent 176 repair dispatches on about 13 rounds: the model already looped, it
just could not see. ``run_tests`` runs named pytest selectors in the sandbox
— against the workspace, or against the edits the model put in the same turn
(a trial, rolled back afterwards).

The properties these tests hold:

* a trial leaves no trace, including when the run blows up or the process
  dies mid-trial;
* a passing trial becomes the round's answer only when it could really land
  (every edit applied, every selected test passed, no test file edited);
* the run budget is per repair iteration, and running out of it never costs
  the model its edits;
* nothing here widens which ``declare_unsatisfiable_test`` is honoured.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

import harness.graph as g
from harness import test_experiment as tx
from harness.gateway import GatewayConfig, LLMResponse, TokenUsage
from harness.patcher import apply_patch_blocks
from harness.tool_schemas import tool_call_to_patch_block

ROOT = pathlib.Path(__file__).parent.parent
CONFIG = json.loads((ROOT / "config" / "config.json").read_text())

PYTEST_BUILD = "uv pip install -r requirements.txt ; python3 -m pytest -vv --tb=long"


def _no_positional(_cmd: str) -> bool:
    return False


@pytest.fixture(autouse=True)
def _journal_dir(tmp_path, monkeypatch):
    """Keep trial journals out of the real ``~/.harness``."""
    d = tmp_path / "_journals"
    monkeypatch.setenv("TEANE_TRIAL_JOURNAL_DIR", str(d))
    return d


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    (root / "app").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "app" / "__init__.py").write_text("")
    (root / "app" / "calc.py").write_text(
        "def add(a, b):\n    return a - b\n"
    )
    (root / "tests" / "test_calc.py").write_text(
        "from app.calc import add\n\n\n"
        "def test_add():\n    assert add(2, 3) == 5\n\n\n"
        "def test_add_zero():\n    assert add(0, 0) == 0\n"
    )
    return str(root)


def _read(ws: str, rel: str) -> str:
    return pathlib.Path(ws, rel).read_text()


def _edit(file_path: str, old: str, new: str, cid: str = "e1") -> dict:
    return {"id": cid, "name": "edit_file",
            "input": {"file_path": file_path, "old_string": old,
                      "new_string": new}}


def _run_call(*tests: str, cid: str = "r1") -> dict:
    return {"id": cid, "name": "run_tests", "input": {"tests": list(tests)}}


FIX = ("app/calc.py", "return a - b", "return a + b")
WRONG_FIX = ("app/calc.py", "return a - b", "return a * b")

PASS_OUT = (
    "============ short test summary info ============\n"
    "PASSED tests/test_calc.py::test_add\n"
    "============ 1 passed in 0.01s ============\n"
)
FAIL_OUT = (
    "=================== FAILURES ===================\n"
    "___________________ test_add ___________________\n"
    "    def test_add():\n"
    ">       assert add(2, 3) == 5\n"
    "E       assert -1 == 5\n"
    "tests/test_calc.py:5: AssertionError\n"
    "============ short test summary info ============\n"
    "FAILED tests/test_calc.py::test_add - assert -1 == 5\n"
    "============ 1 failed in 0.01s ============\n"
)


def _runner(script):
    """A fake sandbox. ``script`` is a list of TestRun, or a callable
    ``(command) -> TestRun`` — the callable form lets a test look at the
    workspace WHILE the run is in progress."""
    calls: list[str] = []

    async def run(command: str, timeout: int) -> tx.TestRun:
        calls.append(command)
        if callable(script):
            return script(command)
        return script[min(len(calls), len(script)) - 1]

    run.calls = calls  # type: ignore[attr-defined]
    return run


def _applier(ws: str):
    async def apply(blocks):
        results, _ = await apply_patch_blocks(list(blocks), ws)
        return results
    return apply


async def _experiment(ws, call, *, runner, blocks=None, settings=None, **kw):
    return await tx.run_experiment(
        call,
        workspace=ws,
        build_command=kw.pop("build_command", PYTEST_BUILD),
        settings=settings or tx.ExperimentSettings(),
        runner=runner,
        has_positional_args=kw.pop("has_positional_args", _no_positional),
        trial_blocks=blocks,
        applier=kw.pop("applier", _applier(ws)),
        is_test_path=g._is_test_artifact,
        **kw,
    )


def _blocks(*calls: dict) -> list:
    return [tool_call_to_patch_block(c) for c in calls]


# ---------------------------------------------------------------------------


class TestTheCommand:
    """The experiment is the build command, re-scoped — so it gets the same
    environment as the compile that will judge the real patch."""

    def test_selectors_are_appended_to_the_build_command(self):
        cmd = tx.selector_command(
            PYTEST_BUILD, ["tests/test_x.py::test_a"],
            has_positional_args=_no_positional,
        )
        assert cmd.startswith(PYTEST_BUILD + " ")
        assert cmd.endswith("tests/test_x.py::test_a")
        assert "-rA" in cmd and "--tb=short" in cmd
        assert "no:cacheprovider" in cmd

    def test_a_selector_cannot_break_out_of_the_command(self):
        cmd = tx.selector_command(
            PYTEST_BUILD, ["tests/t.py::test_a[x; rm -rf /]"],
            has_positional_args=_no_positional,
        )
        assert "'tests/t.py::test_a[x; rm -rf /]'" in cmd

    @pytest.mark.parametrize("build", [
        "make build",
        "npm test",
        "",
        # Selectors would land on `npm test`, not on pytest.
        "python -m pytest -q && npm test",
    ])
    def test_it_is_unavailable_when_selectors_cannot_be_appended(self, build):
        assert not tx.available(build, has_positional_args=_no_positional)

    def test_it_is_unavailable_when_the_command_already_names_paths(self):
        # pytest unions positional arguments: appended selectors would
        # widen the run to tests/ plus the selector, not narrow it.
        assert not tx.available(
            "python -m pytest tests/ -q",
            has_positional_args=g._pytest_cmd_has_positional_args,
        )
        assert tx.available(
            PYTEST_BUILD,
            has_positional_args=g._pytest_cmd_has_positional_args,
        )


class TestSelectorValidation:
    def test_node_ids_files_and_directories_pass(self, ws):
        sels, err = tx.validate_selectors(
            ["tests/test_calc.py::test_add", "tests/test_calc.py", "tests"],
            ws, 10,
        )
        assert not err
        assert sels == ["tests/test_calc.py::test_add",
                        "tests/test_calc.py", "tests"]

    def test_a_bare_string_is_accepted_as_one_selector(self, ws):
        sels, err = tx.validate_selectors("tests/test_calc.py", ws, 10)
        assert sels == ["tests/test_calc.py"] and not err

    @pytest.mark.parametrize("bad", [
        "-x", "--pdb", "-p pytest_evil",
    ])
    def test_an_option_is_refused(self, ws, bad):
        sels, err = tx.validate_selectors([bad], ws, 10)
        assert not sels and "option" in err

    @pytest.mark.parametrize("bad", [
        "../outside/test_x.py", "tests/../../etc/passwd", "/etc/passwd",
    ])
    def test_a_path_outside_the_workspace_is_refused(self, ws, bad):
        sels, err = tx.validate_selectors([bad], ws, 10)
        assert not sels and "outside the workspace" in err

    def test_an_absolute_path_inside_the_workspace_is_relativised(self, ws):
        # pytest prints absolute paths in tracebacks; the model echoes them.
        sels, err = tx.validate_selectors(
            [os.path.join(ws, "tests/test_calc.py") + "::test_add"], ws, 10,
        )
        assert not err
        assert sels == ["tests/test_calc.py::test_add"]

    def test_the_selector_count_is_bounded_by_config(self, ws):
        sels, err = tx.validate_selectors(
            [f"tests/t{i}.py" for i in range(4)], ws, 3,
        )
        assert not sels and "at most 3" in err

    @pytest.mark.parametrize("empty", [None, [], [""], {}, 7])
    def test_nothing_to_run_is_an_error_not_the_whole_suite(self, ws, empty):
        sels, err = tx.validate_selectors(empty, ws, 10)
        assert not sels and err

    def test_duplicates_collapse(self, ws):
        sels, _ = tx.validate_selectors(
            ["tests/test_calc.py", "tests/test_calc.py"], ws, 10,
        )
        assert sels == ["tests/test_calc.py"]


class TestATrialLeavesNoTrace:
    """Trials are applied in place. Everything rests on the restore."""

    def test_an_edited_file_gets_its_exact_bytes_back(self, ws):
        before = pathlib.Path(ws, "app/calc.py").read_bytes()
        with tx.TrialWorkspace(ws, ["app/calc.py"]):
            pathlib.Path(ws, "app/calc.py").write_text("garbage")
        assert pathlib.Path(ws, "app/calc.py").read_bytes() == before

    def test_a_created_file_and_its_new_directories_are_removed(self, ws):
        with tx.TrialWorkspace(ws, ["app/new/deep/mod.py"]):
            p = pathlib.Path(ws, "app/new/deep/mod.py")
            p.parent.mkdir(parents=True)
            p.write_text("x = 1\n")
        assert not pathlib.Path(ws, "app/new").exists()

    def test_a_directory_the_run_wrote_into_is_left_alone(self, ws):
        with tx.TrialWorkspace(ws, ["app/new/mod.py"]):
            d = pathlib.Path(ws, "app/new")
            d.mkdir()
            (d / "mod.py").write_text("x = 1\n")
            (d / "artifact.log").write_text("made by the test run")
        assert not pathlib.Path(ws, "app/new/mod.py").exists()
        assert pathlib.Path(ws, "app/new/artifact.log").exists()

    def test_a_deleted_file_comes_back(self, ws):
        with tx.TrialWorkspace(ws, ["app/calc.py"]):
            os.remove(os.path.join(ws, "app/calc.py"))
        assert "return a - b" in _read(ws, "app/calc.py")

    def test_it_restores_when_the_body_raises(self, ws):
        with pytest.raises(RuntimeError):
            with tx.TrialWorkspace(ws, ["app/calc.py"]):
                pathlib.Path(ws, "app/calc.py").write_text("garbage")
                raise RuntimeError("sandbox died")
        assert "return a - b" in _read(ws, "app/calc.py")

    def test_a_path_outside_the_workspace_is_never_touched(self, ws, tmp_path):
        outside = tmp_path / "outside.py"
        outside.write_text("original")
        rel = os.path.relpath(str(outside), ws)
        with tx.TrialWorkspace(ws, [rel, str(outside)]) as trial:
            outside.write_text("changed by something else")
        assert sorted(trial.skipped) == sorted([rel, str(outside)])
        # Not snapshotted, so not "restored" either.
        assert outside.read_text() == "changed by something else"

    def test_the_journal_exists_only_while_the_trial_is_open(
        self, ws, _journal_dir,
    ):
        with tx.TrialWorkspace(ws, ["app/calc.py"]):
            assert len(list(_journal_dir.glob("*.json"))) == 1
        assert list(_journal_dir.glob("*.json")) == []

    def test_the_journal_is_outside_the_workspace(self, ws, _journal_dir):
        # The sandbox mounts the workspace; pytest must not see the journal.
        with tx.TrialWorkspace(ws, ["app/calc.py"]):
            journal = next(_journal_dir.glob("*.json"))
            assert not str(journal).startswith(os.path.realpath(ws))

    def test_a_trial_a_dead_process_left_applied_is_undone(self, ws):
        # Simulate kill -9 inside the trial: enter, edit, never exit.
        trial = tx.TrialWorkspace(
            ws, ["app/calc.py", "tests/test_calc.py", "app/extra.py"],
        )
        trial.__enter__()
        pathlib.Path(ws, "app/calc.py").write_text("trial production edit")
        pathlib.Path(ws, "tests/test_calc.py").write_text("tampered test")
        pathlib.Path(ws, "app/extra.py").write_text("trial-created")
        del trial

        restored = tx.recover_interrupted_trial(ws)

        assert restored == ["app/calc.py", "app/extra.py",
                            "tests/test_calc.py"]
        assert "return a - b" in _read(ws, "app/calc.py")
        assert "assert add(2, 3) == 5" in _read(ws, "tests/test_calc.py")
        assert not os.path.exists(os.path.join(ws, "app/extra.py"))
        # And once is enough.
        assert tx.recover_interrupted_trial(ws) == []

    def test_recovery_is_a_no_op_without_a_journal(self, ws):
        assert tx.recover_interrupted_trial(ws) == []

    def test_the_compiler_recovers_before_it_takes_a_verdict(self):
        src = (ROOT / "harness" / "graph.py").read_text()
        body = src[src.index("async def compiler_node("):]
        assert body.index("recover_interrupted_trial(") < body.index(
            "build_cmd = state.get(\"build_command\""
        )


class TestReadingTheRun:
    def test_outcomes_come_from_the_summary_lines(self):
        out = tx.parse_outcomes(
            "PASSED tests/t.py::test_a\n"
            "FAILED tests/t.py::test_b - assert 1 == 2\n"
            "ERROR tests/t.py::test_c - fixture 'x' not found\n"
            "XFAIL tests/t.py::test_d - reason\n"
            "SKIPPED [1] tests/t.py:9: needs network\n"
        )
        assert out == {
            "tests/t.py::test_a": "PASSED",
            "tests/t.py::test_b": "FAILED",
            "tests/t.py::test_c": "ERROR",
            "tests/t.py::test_d": "XFAIL",
            "tests/t.py": "SKIPPED",
        }

    def test_a_module_that_does_not_import_is_reported_under_its_file(self):
        # Exactly the kind of fact an experiment exists to show.
        out = tx.parse_outcomes("ERROR tests/t.py - ImportError: no mod\n")
        assert out == {"tests/t.py": "ERROR"}

    @pytest.mark.parametrize("exit_code,output,timed_out,verdict", [
        (0, PASS_OUT, False, tx.VERDICT_PASSED),
        (1, FAIL_OUT, False, tx.VERDICT_FAILED),
        (4, "ERROR: file or directory not found: x", False,
         tx.VERDICT_NO_TESTS),
        (5, "no tests ran in 0.01s", False, tx.VERDICT_NO_TESTS),
        (-1, "", True, tx.VERDICT_TIMEOUT),
        # An install step that fails before pytest starts.
        (2, "error: No matching distribution", False, tx.VERDICT_FAILED),
    ])
    def test_verdicts(self, exit_code, output, timed_out, verdict):
        run = tx.TestRun(exit_code=exit_code, output=output,
                         timed_out=timed_out)
        assert tx._verdict(run, tx.parse_outcomes(output)) == verdict

    def test_a_zero_exit_that_ran_nothing_is_not_a_pass(self):
        # e.g. the selectors were all deselected, or the chain's last
        # command was not pytest after all.
        run = tx.TestRun(exit_code=0, output="nothing happened")
        assert tx._verdict(run, {}) == tx.VERDICT_NO_TESTS

    def test_a_pass_alongside_a_failure_is_a_failure(self):
        out = PASS_OUT + "FAILED tests/t.py::test_b - boom\n"
        run = tx.TestRun(exit_code=1, output=out)
        assert tx._verdict(run, tx.parse_outcomes(out)) == tx.VERDICT_FAILED

    def test_the_failure_report_starts_at_the_assertion_not_the_installs(self):
        noisy = "Resolved 40 packages in 2ms\n" * 50 + FAIL_OUT
        report = tx._failure_report(noisy)
        assert report.startswith("=================== FAILURES")
        assert "assert -1 == 5" in report

    def test_long_output_keeps_its_head_and_its_tail(self):
        text = "HEAD" + "x" * 10_000 + "TAIL"
        out = tx._bounded(text, 600)
        assert out.startswith("HEAD") and out.endswith("TAIL")
        assert "characters omitted" in out
        assert len(out) < 700


class TestAnObservation:
    """``run_tests`` on its own: look, change nothing."""

    @pytest.mark.asyncio
    async def test_it_runs_the_selectors_and_reports_the_assertion(self, ws):
        runner = _runner([tx.TestRun(1, FAIL_OUT)])
        exp = await _experiment(
            ws, _run_call("tests/test_calc.py::test_add"), runner=runner,
            runs_left_after=3,
        )
        assert runner.calls[0].endswith("tests/test_calc.py::test_add")
        assert exp.verdict == tx.VERDICT_FAILED and not exp.is_trial
        assert "assert -1 == 5" in exp.text
        assert "workspace as it is now" in exp.text
        assert "3 test run(s) left" in exp.text
        assert exp.spent

    @pytest.mark.asyncio
    async def test_a_passing_observation_is_never_an_answer(self, ws):
        exp = await _experiment(
            ws, _run_call("tests/test_calc.py"),
            runner=_runner([tx.TestRun(0, PASS_OUT)]),
        )
        assert exp.all_passed and not exp.acceptable

    @pytest.mark.asyncio
    async def test_bad_selectors_cost_no_run(self, ws):
        runner = _runner([tx.TestRun(0, PASS_OUT)])
        exp = await _experiment(ws, _run_call("--pdb"), runner=runner)
        assert exp.text.startswith("Error:") and not exp.spent
        assert runner.calls == []

    @pytest.mark.asyncio
    async def test_an_unusable_build_command_costs_no_run(self, ws):
        runner = _runner([tx.TestRun(0, PASS_OUT)])
        exp = await _experiment(
            ws, _run_call("tests/test_calc.py"), runner=runner,
            build_command="make build",
        )
        assert "unavailable" in exp.text and not exp.spent
        assert runner.calls == []

    @pytest.mark.asyncio
    async def test_a_sandbox_fault_is_an_error_string_not_an_exception(
        self, ws,
    ):
        async def boom(command, timeout):
            raise OSError("docker daemon not running")
        exp = await _experiment(ws, _run_call("tests"), runner=boom)
        assert exp.text.startswith("Error:") and "docker daemon" in exp.text
        # The sandbox was asked: this did spend a run.
        assert exp.spent

    @pytest.mark.asyncio
    async def test_the_last_run_says_so(self, ws):
        exp = await _experiment(
            ws, _run_call("tests"), runner=_runner([tx.TestRun(1, FAIL_OUT)]),
            runs_left_after=0,
        )
        assert "No test runs left" in exp.text
        assert "WITHOUT run_tests" in exp.text

    @pytest.mark.asyncio
    async def test_the_timeout_comes_from_settings(self, ws):
        seen = {}

        async def run(command, timeout):
            seen["timeout"] = timeout
            return tx.TestRun(0, PASS_OUT)
        await _experiment(
            ws, _run_call("tests"), runner=run,
            settings=tx.ExperimentSettings(timeout_seconds=45),
        )
        assert seen["timeout"] == 45


class TestATrial:
    """``run_tests`` alongside edits: try them, run, put everything back."""

    @pytest.mark.asyncio
    async def test_the_tests_run_against_the_edits_and_the_edits_are_undone(
        self, ws,
    ):
        during = {}

        def script(_command):
            during["calc"] = _read(ws, "app/calc.py")
            return tx.TestRun(0, PASS_OUT)

        exp = await _experiment(
            ws, _run_call("tests/test_calc.py::test_add"),
            runner=_runner(script), blocks=_blocks(_edit(*FIX)),
        )
        assert "return a + b" in during["calc"]      # visible to the run
        assert "return a - b" in _read(ws, "app/calc.py")   # and gone after
        assert exp.trial_files == ["app/calc.py"]
        assert exp.is_trial and exp.acceptable

    @pytest.mark.asyncio
    async def test_a_failing_trial_is_undone_and_says_so(self, ws):
        exp = await _experiment(
            ws, _run_call("tests/test_calc.py::test_add"),
            runner=_runner([tx.TestRun(1, FAIL_OUT)]),
            blocks=_blocks(_edit(*WRONG_FIX)),
        )
        assert "return a - b" in _read(ws, "app/calc.py")
        assert not exp.acceptable
        assert "rolled back" in exp.text and "Try a different fix" in exp.text

    @pytest.mark.asyncio
    async def test_it_is_undone_when_the_sandbox_dies_mid_run(self, ws):
        async def boom(command, timeout):
            assert "return a + b" in _read(ws, "app/calc.py")
            raise RuntimeError("container OOM-killed")
        exp = await _experiment(
            ws, _run_call("tests"), runner=boom, blocks=_blocks(_edit(*FIX)),
        )
        assert exp.text.startswith("Error:")
        assert "return a - b" in _read(ws, "app/calc.py")
        assert not exp.acceptable

    @pytest.mark.asyncio
    async def test_a_new_file_created_by_the_trial_is_removed(self, ws):
        create = {"id": "c1", "name": "create_file", "input": {
            "file_path": "app/util/helper.py", "content": "X = 1\n"}}
        during = {}

        def script(_command):
            during["exists"] = os.path.isfile(
                os.path.join(ws, "app/util/helper.py"))
            return tx.TestRun(0, PASS_OUT)

        await _experiment(
            ws, _run_call("tests"), runner=_runner(script),
            blocks=_blocks(create),
        )
        assert during["exists"]
        assert not os.path.exists(os.path.join(ws, "app/util"))

    @pytest.mark.asyncio
    async def test_an_absolute_path_edit_is_restored_too(self, ws):
        # The patcher relativises absolute in-workspace paths and writes
        # them. A snapshot keyed on the absolute spelling would be skipped
        # and the trial edit would be left on disk for good.
        abs_edit = _edit(os.path.join(ws, "app/calc.py"), FIX[1], FIX[2])
        exp = await _experiment(
            ws, _run_call("tests"), runner=_runner([tx.TestRun(0, PASS_OUT)]),
            blocks=_blocks(abs_edit),
        )
        assert exp.trial_files == ["app/calc.py"]
        assert "return a - b" in _read(ws, "app/calc.py")

    @pytest.mark.asyncio
    async def test_a_refused_edit_is_reported_and_the_trial_is_not_an_answer(
        self, ws,
    ):
        bad = _edit("app/calc.py", "this text is not in the file", "x")
        exp = await _experiment(
            ws, _run_call("tests"), runner=_runner([tx.TestRun(0, PASS_OUT)]),
            blocks=_blocks(bad),
        )
        assert exp.apply_errors and exp.trial_files == []
        assert "edit refused" in exp.text
        assert "UNCHANGED" in exp.text
        # The tests passed, but against nothing the model wrote.
        assert exp.all_passed and not exp.acceptable

    @pytest.mark.asyncio
    async def test_one_refused_edit_among_good_ones_blocks_acceptance(
        self, ws,
    ):
        # A partial apply was tested as a whole; the real apply would land
        # a different patch than the one the model believes it tested.
        bad = _edit("app/calc.py", "not in the file", "x", cid="e2")
        exp = await _experiment(
            ws, _run_call("tests"), runner=_runner([tx.TestRun(0, PASS_OUT)]),
            blocks=_blocks(_edit(*FIX), bad),
        )
        assert exp.trial_files == ["app/calc.py"] and exp.apply_errors
        assert not exp.acceptable

    @pytest.mark.asyncio
    async def test_a_trial_may_edit_a_test_but_that_is_never_an_answer(
        self, ws,
    ):
        # "Prove the test wrong by experiment": allowed, recorded, undone.
        test_edit = _edit(
            "tests/test_calc.py", "assert add(2, 3) == 5",
            "assert add(2, 3) == -1",
        )
        exp = await _experiment(
            ws, _run_call("tests/test_calc.py::test_add"),
            runner=_runner([tx.TestRun(0, PASS_OUT)]),
            blocks=_blocks(test_edit),
        )
        assert exp.trial_test_files == ["tests/test_calc.py"]
        assert exp.all_passed and not exp.acceptable
        assert "Test edits are never kept" in exp.text
        assert "declare_unsatisfiable_test" in exp.text
        assert "assert add(2, 3) == 5" in _read(ws, "tests/test_calc.py")

    @pytest.mark.asyncio
    async def test_trials_can_be_switched_off(self, ws):
        runner = _runner([tx.TestRun(0, PASS_OUT)])
        exp = await _experiment(
            ws, _run_call("tests"), runner=runner, blocks=_blocks(_edit(*FIX)),
            settings=tx.ExperimentSettings(trial_edits=False),
        )
        assert exp.text.startswith("Error:") and not exp.spent
        assert runner.calls == []
        assert "return a - b" in _read(ws, "app/calc.py")

    @pytest.mark.asyncio
    async def test_when_acceptance_is_off_the_model_is_told_to_re_emit(
        self, ws,
    ):
        exp = await _experiment(
            ws, _run_call("tests"), runner=_runner([tx.TestRun(0, PASS_OUT)]),
            blocks=_blocks(_edit(*FIX)),
            settings=tx.ExperimentSettings(accept_passing_trial=False),
        )
        assert "emit the SAME edits again" in exp.text
        assert "kept as your answer" not in exp.text

    @pytest.mark.asyncio
    async def test_a_dirty_workspace_from_a_dead_trial_is_cleaned_first(
        self, ws,
    ):
        dead = tx.TrialWorkspace(ws, ["app/calc.py"])
        dead.__enter__()
        pathlib.Path(ws, "app/calc.py").write_text("left by a dead trial\n")
        del dead
        during = {}

        def script(_command):
            during["calc"] = _read(ws, "app/calc.py")
            return tx.TestRun(1, FAIL_OUT)

        await _experiment(ws, _run_call("tests"), runner=_runner(script))
        assert "return a - b" in during["calc"]


class TestAgainstRealPytest:
    """No fakes: a real pytest process, a real patcher, a real restore."""

    @staticmethod
    def _real_runner(ws):
        async def run(command: str, timeout: int) -> tx.TestRun:
            proc = subprocess.run(
                command, shell=True, cwd=ws, capture_output=True, text=True,
                timeout=timeout,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                     "PYTHONPATH": ws},
            )
            return tx.TestRun(proc.returncode, proc.stdout + proc.stderr)
        return run

    @pytest.mark.asyncio
    async def test_see_the_failure_try_a_wrong_fix_then_the_right_one(
        self, ws,
    ):
        build = f"{sys.executable} -m pytest -q -p no:randomly"
        runner = self._real_runner(ws)
        sel = "tests/test_calc.py::test_add"

        seen = await _experiment(
            ws, _run_call(sel), runner=runner, build_command=build)
        assert seen.verdict == tx.VERDICT_FAILED
        assert seen.failed == [sel]
        assert "assert -1 == 5" in seen.text

        wrong = await _experiment(
            ws, _run_call(sel), runner=runner, build_command=build,
            blocks=_blocks(_edit(*WRONG_FIX)))
        assert wrong.verdict == tx.VERDICT_FAILED and not wrong.acceptable
        assert "assert 6 == 5" in wrong.text      # the trial really ran
        assert "return a - b" in _read(ws, "app/calc.py")

        right = await _experiment(
            ws, _run_call(sel), runner=runner, build_command=build,
            blocks=_blocks(_edit(*FIX)))
        assert right.passed == [sel] and right.acceptable
        assert "return a - b" in _read(ws, "app/calc.py")

    @pytest.mark.asyncio
    async def test_a_selector_that_names_nothing_is_not_a_verdict(self, ws):
        build = f"{sys.executable} -m pytest -q"
        exp = await _experiment(
            ws, _run_call("tests/test_calc.py::test_no_such"),
            runner=self._real_runner(ws), build_command=build,
            blocks=_blocks(_edit(*FIX)),
        )
        assert exp.verdict == tx.VERDICT_NO_TESTS
        assert not exp.acceptable
        assert "NO TESTS RAN" in exp.text


# ---------------------------------------------------------------------------
# The in-round loop
# ---------------------------------------------------------------------------


class _Gateway:
    """Replays scripted responses and keeps what it was sent."""

    class config:
        scoped_spec_context = False

    def __init__(self, *responses):
        self._responses = list(responses)
        self.sent: list[list] = []

    async def dispatch(self, **kw):
        self.sent.append(list(kw["messages"]))
        resp = self._responses[min(len(self.sent), len(self._responses)) - 1]
        return resp, kw.get("budget_remaining_usd", 1.0)


def _resp(*calls: dict, content: str = "") -> LLMResponse:
    return LLMResponse(
        content=content,
        usage=TokenUsage(input_tokens=1, output_tokens=1),
        model="stub",
        tool_calls=[dict(c) for c in calls],
    )


@pytest.fixture
def loop(ws, monkeypatch):
    """Drive ``_dispatch_tools_as_dsl`` with a scripted model and sandbox."""
    box = {"settings": tx.ExperimentSettings(), "runs": []}
    monkeypatch.setattr(g, "_experiment_settings", lambda: box["settings"])
    monkeypatch.setattr(
        g, "_experiment_applier", lambda workspace: _applier(workspace))

    def set_runs(*runs):
        runner = _runner(list(runs))
        box["runner"] = runner
        monkeypatch.setattr(
            g, "_experiment_runner_for_state", lambda state: runner)

    async def drive(gateway, *, log, tools=None, resolve_reads=False):
        return await g._dispatch_tools_as_dsl(
            gateway=gateway, messages=[{"role": "user", "content": "fix it"}],
            budget=1.0, role="repair", cache_family="f",
            tools=tx.RUN_TESTS_TOOLS if tools is None else tools,
            workspace=ws,
            state={"build_command": PYTEST_BUILD, "workspace_path": ws},
            node_label="repair_node", experiment_log=log,
            resolve_reads=resolve_reads,
        )

    box["set_runs"] = set_runs
    box["drive"] = drive
    return box


def _tool_results(message) -> dict:
    return {b["tool_use_id"]: b["content"] for b in message["content"]}


class TestTheLoop:
    @pytest.mark.asyncio
    async def test_a_passing_trial_ends_the_loop_with_its_edits(
        self, ws, loop,
    ):
        loop["set_runs"](tx.TestRun(0, PASS_OUT))
        gw = _Gateway(_resp(_edit(*FIX), _run_call("tests/test_calc.py")))
        log: list = []

        response, _ = await loop["drive"](gw, log=log)

        assert len(gw.sent) == 1                 # no second dispatch
        assert log[0].accepted
        # The edits leave as the DSL the rest of repair is built on...
        assert "<<<REPLACE_BLOCK>>>" in response.content
        assert "return a + b" in response.content
        assert response.tool_calls == []
        # ...and the workspace is untouched: the REAL apply is the caller's,
        # with the tamper guard and the bookkeeping that go with it.
        assert "return a - b" in _read(ws, "app/calc.py")

    @pytest.mark.asyncio
    async def test_an_accepted_trial_is_not_logged_as_a_dropped_call(
        self, ws, loop, caplog,
    ):
        # "N native tool call(s) had no DSL form and were dropped" is the
        # signal for a model emitting something the harness cannot carry.
        # A run_tests call that ran is not that.
        loop["set_runs"](tx.TestRun(0, PASS_OUT))
        gw = _Gateway(_resp(_edit(*FIX), _run_call("tests/test_calc.py")))
        with caplog.at_level("WARNING", logger="harness.graph"):
            await loop["drive"](gw, log=[])
        assert "were dropped" not in caplog.text

    @pytest.mark.asyncio
    async def test_a_failing_trial_is_fed_back_and_the_model_tries_again(
        self, ws, loop,
    ):
        loop["set_runs"](tx.TestRun(1, FAIL_OUT), tx.TestRun(0, PASS_OUT))
        gw = _Gateway(
            _resp(_edit(*WRONG_FIX), _run_call("tests/test_calc.py")),
            _resp(_edit(*FIX, cid="e2"),
                  _run_call("tests/test_calc.py", cid="r2")),
        )
        log: list = []

        response, _ = await loop["drive"](gw, log=log)

        assert len(gw.sent) == 2
        assert [e.accepted for e in log] == [False, True]
        fed_back = _tool_results(gw.sent[1][-1])
        assert "FAILED" in fed_back["r1"] and "assert -1 == 5" in fed_back["r1"]
        assert "rolled back" in fed_back["e1"]
        assert "return a + b" in response.content
        assert "return a * b" not in response.content
        assert "return a - b" in _read(ws, "app/calc.py")

    @pytest.mark.asyncio
    async def test_every_tool_call_in_the_turn_is_answered(self, ws, loop):
        # OpenAI-compatible providers 400 the next request when any
        # tool_call id is left without a tool response.
        loop["set_runs"](tx.TestRun(1, FAIL_OUT))
        declare = {"id": "d1", "name": "declare_unsatisfiable_test",
                   "input": {"file_path": "tests/test_calc.py",
                             "reason": "x"}}
        grep = {"id": "g1", "name": "grep", "input": {"pattern": "def add"}}
        read = {"id": "f1", "name": "read_file",
                "input": {"file_path": "app/calc.py"}}
        second = _run_call("tests", cid="r2")
        gw = _Gateway(
            _resp(_edit(*WRONG_FIX), _run_call("tests/test_calc.py"),
                  declare, grep, read, second),
            _resp(_edit(*FIX, cid="e9")),
        )
        await loop["drive"](gw, log=[])

        results = _tool_results(gw.sent[1][-1])
        assert set(results) == {"e1", "r1", "d1", "g1", "f1", "r2"}
        assert "one run_tests call per turn" in results["r2"]
        assert results["d1"].startswith("Deferred")
        assert results["f1"].startswith("Deferred")
        assert "calc.py" in results["g1"]          # navigation is resolved

    @pytest.mark.asyncio
    async def test_an_observation_is_answered_and_the_model_continues(
        self, ws, loop,
    ):
        loop["set_runs"](tx.TestRun(1, FAIL_OUT))
        gw = _Gateway(
            _resp(_run_call("tests/test_calc.py::test_add")),
            _resp(_edit(*FIX)),
        )
        log: list = []
        response, _ = await loop["drive"](gw, log=log)

        assert len(gw.sent) == 2 and len(log) == 1
        assert not log[0].is_trial and not log[0].accepted
        assert "workspace as it is now" in _tool_results(gw.sent[1][-1])["r1"]
        assert "return a + b" in response.content

    @pytest.mark.asyncio
    async def test_out_of_runs_a_turn_with_edits_is_taken_as_the_answer(
        self, ws, loop,
    ):
        # Running out of budget must never cost the model its edits.
        loop["settings"] = tx.ExperimentSettings(max_per_round=1)
        loop["set_runs"](tx.TestRun(1, FAIL_OUT))
        gw = _Gateway(
            _resp(_edit(*WRONG_FIX), _run_call("tests/test_calc.py")),
            _resp(_edit(*FIX, cid="e2"),
                  _run_call("tests/test_calc.py", cid="r2")),
        )
        log: list = []
        response, _ = await loop["drive"](gw, log=log)

        assert len(loop["runner"].calls) == 1     # the second never ran
        assert len(gw.sent) == 2 and len(log) == 1
        assert "return a + b" in response.content
        assert "No test runs left" in _tool_results(gw.sent[1][-1])["r1"]

    @pytest.mark.asyncio
    async def test_out_of_runs_a_bare_call_is_told_to_emit_edits(
        self, ws, loop,
    ):
        loop["settings"] = tx.ExperimentSettings(max_per_round=1)
        loop["set_runs"](tx.TestRun(1, FAIL_OUT))
        gw = _Gateway(
            _resp(_run_call("tests/test_calc.py")),
            _resp(_run_call("tests/test_calc.py", cid="r2")),
            _resp(_edit(*FIX)),
        )
        response, _ = await loop["drive"](gw, log=[])

        assert len(loop["runner"].calls) == 1
        refusal = _tool_results(gw.sent[2][-1])["r2"]
        assert refusal.startswith("Error: no test runs left")
        assert "return a + b" in response.content

    @pytest.mark.asyncio
    async def test_the_budget_is_per_iteration_not_per_dispatch(
        self, ws, loop,
    ):
        # A read_file ends the tool turn and repair's read cycle dispatches
        # afresh. The same log comes back in, so the budget does too.
        loop["settings"] = tx.ExperimentSettings(max_per_round=1)
        loop["set_runs"](tx.TestRun(1, FAIL_OUT))
        log: list = []
        await loop["drive"](
            _Gateway(_resp(_run_call("tests/test_calc.py")),
                     _resp(_edit(*WRONG_FIX))),
            log=log,
        )
        assert len(loop["runner"].calls) == 1

        gw2 = _Gateway(_resp(_run_call("tests/test_calc.py")),
                       _resp(_edit(*FIX)))
        await loop["drive"](gw2, log=log)
        assert len(loop["runner"].calls) == 1     # still one

    @pytest.mark.asyncio
    async def test_earlier_results_are_put_back_in_front_of_the_model(
        self, ws, loop,
    ):
        loop["set_runs"](tx.TestRun(1, FAIL_OUT))
        log: list = []
        await loop["drive"](
            _Gateway(_resp(_run_call("tests/test_calc.py")),
                     _resp(_edit(*WRONG_FIX))),
            log=log,
        )
        gw2 = _Gateway(_resp(_edit(*FIX)))
        await loop["drive"](gw2, log=log)

        note = gw2.sent[0][-1]["content"]
        assert "already made this iteration" in note
        assert "assert -1 == 5" in note

    @pytest.mark.asyncio
    async def test_with_acceptance_off_a_passing_trial_is_fed_back(
        self, ws, loop,
    ):
        loop["settings"] = tx.ExperimentSettings(accept_passing_trial=False)
        loop["set_runs"](tx.TestRun(0, PASS_OUT))
        gw = _Gateway(
            _resp(_edit(*FIX), _run_call("tests/test_calc.py")),
            _resp(_edit(*FIX, cid="e2")),
        )
        log: list = []
        response, _ = await loop["drive"](gw, log=log)
        assert len(gw.sent) == 2 and not log[0].accepted
        assert "return a + b" in response.content

    @pytest.mark.asyncio
    async def test_a_passing_trial_on_a_test_file_does_not_end_the_loop(
        self, ws, loop,
    ):
        loop["set_runs"](tx.TestRun(0, PASS_OUT))
        test_edit = _edit("tests/test_calc.py", "assert add(2, 3) == 5",
                          "assert add(2, 3) == -1")
        gw = _Gateway(
            _resp(test_edit, _run_call("tests/test_calc.py")),
            _resp(_edit(*FIX, cid="e2")),
        )
        log: list = []
        response, _ = await loop["drive"](gw, log=log)

        assert len(gw.sent) == 2 and not log[0].accepted
        assert "== -1" not in response.content     # the test edit is gone
        assert "assert add(2, 3) == 5" in _read(ws, "tests/test_calc.py")

    @pytest.mark.asyncio
    async def test_a_caller_that_passes_no_log_gets_no_test_runs(
        self, ws, loop,
    ):
        # test_generation_node shares this function and must not change.
        loop["set_runs"](tx.TestRun(0, PASS_OUT))
        gw = _Gateway(_resp(_edit(*FIX), _run_call("tests/test_calc.py")))
        response, _ = await loop["drive"](gw, log=None)
        assert loop["runner"].calls == []
        assert "return a + b" in response.content

    @pytest.mark.asyncio
    async def test_a_tools_array_without_the_tool_gets_no_test_runs(
        self, ws, loop,
    ):
        loop["set_runs"](tx.TestRun(0, PASS_OUT))
        gw = _Gateway(_resp(_edit(*FIX), _run_call("tests/test_calc.py")))
        await loop["drive"](gw, log=[], tools=[])
        assert loop["runner"].calls == []

    @pytest.mark.asyncio
    async def test_runs_count_against_the_tool_loop_cap(self, ws, loop):
        # A model that only ever calls run_tests with bad selectors spends
        # no run budget — the loop cap is what stops it.
        loop["set_runs"](tx.TestRun(1, FAIL_OUT))
        gw = _Gateway(_resp(_run_call("--pdb")))
        cap = g._resolve_patching_read_file_cap({})
        await loop["drive"](gw, log=[])
        assert len(gw.sent) == cap + 1
        assert loop["runner"].calls == []


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


class TestWhoGetsTheTool:
    @pytest.fixture(autouse=True)
    def _settings(self, monkeypatch):
        self.settings = tx.ExperimentSettings()
        monkeypatch.setattr(g, "_experiment_settings", lambda: self.settings)

    @staticmethod
    def _names(tools):
        return [t["name"] for t in tools]

    def test_repair_gets_it_for_a_pytest_build(self):
        tools = g._repair_tools_for_state({"build_command": PYTEST_BUILD})
        assert "run_tests" in self._names(tools)

    def test_it_goes_last_so_the_cached_prefix_does_not_move(self):
        tools = g._repair_tools_for_state({"build_command": PYTEST_BUILD})
        assert self._names(tools)[-1] == "run_tests"

    def test_patching_never_gets_it(self):
        tools = g._patch_tools_for_state({"build_command": PYTEST_BUILD})
        assert "run_tests" not in self._names(tools)

    @pytest.mark.parametrize("build", [
        "make build", "npm test", "python -m pytest tests/ -q", "",
    ])
    def test_it_is_withheld_when_it_could_only_answer_unavailable(
        self, build,
    ):
        tools = g._repair_tools_for_state({"build_command": build})
        assert "run_tests" not in self._names(tools)

    def test_the_switch_withholds_it(self):
        self.settings = tx.ExperimentSettings(enabled=False)
        tools = g._repair_tools_for_state({"build_command": PYTEST_BUILD})
        assert "run_tests" not in self._names(tools)

    def test_a_zero_budget_withholds_it(self):
        self.settings = tx.ExperimentSettings(max_per_round=0)
        tools = g._repair_tools_for_state({"build_command": PYTEST_BUILD})
        assert "run_tests" not in self._names(tools)

    def test_the_schema_converts_for_both_wire_formats(self):
        from harness.tool_schemas import to_anthropic_tools, to_openai_tools
        assert to_openai_tools(tx.RUN_TESTS_TOOLS)[0]["function"]["name"] \
            == "run_tests"
        assert to_anthropic_tools(tx.RUN_TESTS_TOOLS)[0]["name"] == "run_tests"

    def test_it_has_no_dsl_form_so_it_can_never_reach_the_patcher(self):
        from harness.tool_schemas import tool_call_to_dsl
        call = _run_call("tests/test_calc.py")
        assert tool_call_to_dsl(call) is None
        assert tool_call_to_patch_block(call) is None


class TestTheRepairNodeWiring:
    SRC = (ROOT / "harness" / "graph.py").read_text()

    def test_repair_passes_one_log_per_iteration(self):
        body = self.SRC[self.SRC.index("async def repair_node("):]
        assert "_round_experiments: list[Any] = []" in body
        assert "experiment_log=_round_experiments" in body
        # Declared outside the dispatch closure, or each dispatch would get
        # a fresh budget.
        assert body.index("_round_experiments: list[Any] = []") < body.index(
            "async def _dispatch_repair(")

    def test_the_reminder_teaches_the_tool_only_when_it_is_offered(
        self, monkeypatch,
    ):
        text = g._RUN_TESTS_REMINDER.format(max_runs=4)
        assert "run_tests" in text and "at most 4 runs" in text
        body = self.SRC[self.SRC.index("async def repair_node("):]
        assert "if _repair_use_tools and _run_tests_offered(state) else \"\"" \
            in body

    def test_the_sandbox_run_matches_the_compile(self, monkeypatch):
        import asyncio

        import harness.sandbox as sandbox

        seen = {}

        class _Exec:
            def __init__(self, **kw):
                seen.update(kw)

            async def run(self, command):
                seen["command"] = command

                class _R:
                    exit_code = 1
                    raw_output = "filtered"
                    full_output = "the whole log"
                    timed_out = False
                    elapsed_seconds = 1.5
                return _R()

        monkeypatch.setattr(sandbox, "SandboxExecutor", _Exec)
        state = {
            "build_command": PYTEST_BUILD, "workspace_path": "/ws",
            "sandbox_config": {"timeout_seconds": 900, "docker_image": "img"},
            "allow_network": True,
        }
        run = asyncio.run(g._experiment_runner_for_state(state)("CMD", 45))

        assert seen["command"] == "CMD" and seen["workspace_path"] == "/ws"
        assert seen["sandbox_config"]["timeout_seconds"] == 45
        assert seen["sandbox_config"]["docker_image"] == "img"
        assert seen["allow_network"] is True
        # The unfiltered log: the filter can reduce a pytest report to
        # installer chatter.
        assert run.output == "the whole log" and run.exit_code == 1
        # The caller's config is not mutated.
        assert state["sandbox_config"]["timeout_seconds"] == 900

    @pytest.mark.asyncio
    async def test_a_trial_is_applied_under_the_real_path_allowlist(
        self, ws, monkeypatch,
    ):
        monkeypatch.setattr(g, "_build_patcher_allowlist", lambda w: ["app"])
        results = await g._experiment_applier(ws)(_blocks(
            _edit(*FIX),
            {"id": "c", "name": "create_file", "input": {
                "file_path": "elsewhere/x.py", "content": "x = 1\n"}},
        ))
        by_file = {r.file: r.success for r in results}
        assert by_file == {"app/calc.py": True, "elsewhere/x.py": False}


class TestTheRecord:
    def _trial(self, *, files, test_files, passed=True):
        exp = tx.Experiment(
            selectors=["tests/test_calc.py::test_add"], had_edits=True,
            verdict=tx.VERDICT_PASSED if passed else tx.VERDICT_FAILED,
            exit_code=0 if passed else 1,
            outcomes={"tests/test_calc.py::test_add":
                      "PASSED" if passed else "FAILED"},
            trial_files=files, trial_test_files=test_files, spent=True,
        )
        return exp

    def test_runs_are_counted(self):
        lc: dict = {}
        tx.record(lc, [self._trial(files=["app/calc.py"], test_files=[])])
        tx.record(lc, [self._trial(files=["app/calc.py"], test_files=[])])
        assert lc[tx.LC_RUNS] == 2
        assert tx.LC_TEST_EDIT_TRIALS not in lc

    def test_a_call_that_never_ran_is_not_counted(self):
        lc: dict = {}
        tx.record(lc, [tx.Experiment(error="bad selector")])
        assert lc == {}

    def test_a_test_only_trial_that_passes_is_evidence(self):
        lc: dict = {}
        tx.record(lc, [self._trial(
            files=["tests/test_calc.py"], test_files=["tests/test_calc.py"])])
        ev = tx.declaration_evidence(lc, "tests/test_calc.py")
        assert "only the test edited" in ev
        assert "tests/test_calc.py::test_add" in ev

    def test_a_trial_that_also_changed_production_is_not(self):
        # It shows a test edit AND a code edit pass together — which says
        # nothing about the test alone.
        lc: dict = {}
        tx.record(lc, [self._trial(
            files=["tests/test_calc.py", "app/calc.py"],
            test_files=["tests/test_calc.py"])])
        assert tx.declaration_evidence(lc, "tests/test_calc.py") == ""

    def test_a_failing_test_edit_trial_is_not(self):
        lc: dict = {}
        tx.record(lc, [self._trial(
            files=["tests/test_calc.py"], test_files=["tests/test_calc.py"],
            passed=False)])
        assert tx.declaration_evidence(lc, "tests/test_calc.py") == ""

    def test_evidence_is_per_file(self):
        lc: dict = {}
        tx.record(lc, [self._trial(
            files=["tests/test_calc.py"], test_files=["tests/test_calc.py"])])
        assert tx.declaration_evidence(lc, "tests/test_other.py") == ""

    def test_a_later_failing_trial_retracts_earlier_evidence(self):
        lc: dict = {}
        tx.record(lc, [self._trial(
            files=["tests/test_calc.py"], test_files=["tests/test_calc.py"])])
        tx.record(lc, [self._trial(
            files=["tests/test_calc.py"], test_files=["tests/test_calc.py"],
            passed=False)])
        assert tx.declaration_evidence(lc, "tests/test_calc.py") == ""

    def test_evidence_informs_a_declaration_without_widening_it(self):
        # The honouring condition is the one it always was.
        src = (ROOT / "harness" / "graph.py").read_text()
        assert (
            "if _unsat_path_norm in _unsat_offer_files and not "
            "_any_real_patch:"
        ) in src
        assert "experiment_backed=bool(_unsat_experiment)" in src

    def test_the_summary_is_json_safe(self):
        exp = self._trial(files=["app/calc.py"], test_files=[])
        json.dumps(exp.summary())


class TestTheConfig:
    KEYS = {
        "run_tests_tool": bool,
        "run_tests_max_per_round": int,
        "run_tests_max_selectors": int,
        "run_tests_timeout_seconds": int,
        "run_tests_max_output_chars": int,
        "run_tests_trial_edits": bool,
        "run_tests_accept_passing_trial": bool,
    }

    def test_every_key_ships_in_the_config_with_its_default(self):
        defaults = GatewayConfig.__dataclass_fields__
        for key, typ in self.KEYS.items():
            assert isinstance(CONFIG["repair"][key], typ), key
            assert CONFIG["repair"][key] == defaults[f"repair_{key}"].default

    def test_every_key_is_registered_and_typed(self):
        from harness import cli
        for key, typ in self.KEYS.items():
            assert key in cli._KNOWN_NESTED_KEYS["repair"], key
            assert cli._TYPE_SCHEMA[f"repair.{key}"] == (typ,), key

    def test_every_key_is_documented(self):
        doc = (ROOT / "config" / "config_help.md").read_text()
        for key in self.KEYS:
            assert f"`{key}`" in doc, key

    def test_the_module_defaults_agree_with_the_gateway_defaults(self):
        assert tx.ExperimentSettings.from_gateway_config(GatewayConfig()) \
            == tx.ExperimentSettings()

    @pytest.mark.parametrize("field,raw,expected", [
        ("max_per_round", 999, 20),
        ("max_per_round", -3, 0),
        ("max_selectors", 0, 1),
        ("timeout_seconds", 1, 10),
        ("timeout_seconds", 99999, 1800),
        ("max_output_chars", 5, 500),
        ("max_per_round", "many", tx.DEFAULT_MAX_PER_ROUND),
    ])
    def test_values_are_clamped(self, field, raw, expected):
        class _Cfg:
            pass
        setattr(_Cfg, f"repair_run_tests_{field}", raw)
        got = tx.ExperimentSettings.from_gateway_config(_Cfg)
        assert getattr(got, field) == expected

    def test_a_config_from_before_the_feature_behaves_as_the_defaults(self):
        assert tx.ExperimentSettings.from_gateway_config(object()) \
            == tx.ExperimentSettings()
        assert tx.ExperimentSettings.from_gateway_config(None) \
            == tx.ExperimentSettings()
