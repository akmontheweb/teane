"""ADR-0010 step 3: the unit tier as characterization tests.

A unit test in teane is anchored on the code (``# @tests:``), yet one that
failed the moment it was written used to be routed to repair, which may only
change the code. ADR-0005 measured 77% of repair calls fighting such tests.

What these tests hold:

* the unit tier is generated after the batch's acceptance tests, exactly
  once per batch, and no return path of the node can make the router loop;
* a test that fails at birth is the suspect — rewritten once, then set
  aside — unless its failure shows the application crashing;
* nothing outside the files written this call is touched;
* outside batch mode, or without an acceptance tier, nothing changes.

The failure classifier and the gate are exercised against REAL pytest
output, produced by running pytest. A hand-written log would only prove the
parser agrees with whoever typed it.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import subprocess
import sys

import pytest

import harness.graph as g
from harness import unit_birth as ub

ROOT = pathlib.Path(__file__).parent.parent
CONFIG = json.loads((ROOT / "config" / "config.json").read_text())

# The flags the harness's own pytest invocation uses (cli._pytest_run).
PYTEST = [sys.executable, "-m", "pytest", "-vv", "--tb=long", "--showlocals",
          "-p", "no:cacheprovider", "-p", "no:randomly"]


class _Build:
    def __init__(self, exit_code: int, output: str):
        self.exit_code = exit_code
        self.raw_output = output
        self.full_output = output
        self.diagnostics: list = []


def _pytest(ws: str) -> _Build:
    proc = subprocess.run(
        PYTEST, cwd=ws, capture_output=True, text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": ws},
    )
    return _Build(proc.returncode, proc.stdout + proc.stderr)


def _write(ws, rel: str, body: str) -> None:
    p = pathlib.Path(ws, rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body)


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    _write(root, "app/__init__.py", "")
    _write(root, "app/calc.py", (
        "def add(a, b):\n"
        "    return a + b\n\n\n"
        "def label(n):\n"
        "    return undefined_helper(n)\n\n\n"
        "def parse(s):\n"
        "    if not s:\n"
        "        raise ValueError('empty')\n"
        "    return int(s)\n\n\n"
        "def status(ok):\n"
        "    return 200 if ok else 500\n"
    ))
    return str(root)


def _parse(ws: str):
    return ub.parse_failures(
        _pytest(ws).full_output, workspace=ws,
        is_test_path=g._is_test_artifact,
    )


def _state(batch: int = 3, *, acceptance: bool = True, lc=None, **extra):
    return {
        "current_batch_id": batch,
        "acceptance_config": {"enabled": acceptance},
        "test_generation_config": {},
        "loop_counter": dict(lc or {}),
        **extra,
    }


# ---------------------------------------------------------------------------


class TestWhenItApplies:
    def test_a_batch_with_acceptance_is_characterized(self):
        assert ub.active(_state())

    def test_not_outside_batch_mode(self):
        # Patch and change-request flows have no acceptance tier ahead of
        # the unit tests, so there is no oracle for the code to have passed.
        assert not ub.active(_state(batch=0))

    def test_not_without_an_acceptance_tier(self):
        assert not ub.active(_state(acceptance=False))

    def test_not_when_switched_off(self):
        s = _state()
        s["test_generation_config"] = {"characterization_unit_tier": False}
        assert not ub.active(s)

    def test_not_when_test_generation_is_off(self):
        s = _state()
        s["test_generation_config"] = {"enabled": False}
        assert not ub.active(s)

    def test_a_state_with_no_config_at_all_is_legacy(self):
        assert not ub.active({})


class TestTheBatchStateMachine:
    def test_before_acceptance_the_tier_is_deferred(self):
        assert ub.should_defer(_state())

    def test_once_acceptance_has_run_for_the_batch_it_is_not(self):
        assert not ub.should_defer(_state(lc={ub.LC_ACCEPTANCE_SEEN: 3}))

    def test_another_batchs_acceptance_does_not_count(self):
        assert ub.should_defer(_state(lc={ub.LC_ACCEPTANCE_SEEN: 2}))

    def test_a_deferral_writes_nothing_and_charges_nothing(self):
        s = _state(lc={"test_generation": 2}, node_state={"keep": "me"})
        out = ub.deferral(s)
        assert out["loop_counter"][ub.LC_DEFERRED] == 3
        # No iteration consumed: the compiler reads this to decide whether
        # "no tests collected" is a failure.
        assert out["loop_counter"]["test_generation"] == 2
        assert out["node_state"]["test_generation"]["status"] == "deferred"
        assert out["node_state"]["keep"] == "me"
        assert "generated_tests" not in out and "compiler_errors" not in out

    def test_a_deferred_batch_is_pending_until_its_tier_is_done(self):
        assert ub.pending(_state(lc={ub.LC_DEFERRED: 3}))
        assert not ub.pending(_state(lc={ub.LC_DEFERRED: 3, ub.LC_DONE: 3}))

    def test_a_batch_that_never_deferred_is_not_pending(self):
        assert not ub.pending(_state())
        assert not ub.pending(_state(lc={ub.LC_DEFERRED: 2}))

    def test_nothing_is_pending_when_inactive(self):
        assert not ub.pending(_state(batch=0, lc={ub.LC_DEFERRED: 0}))
        assert not ub.pending(
            _state(acceptance=False, lc={ub.LC_DEFERRED: 3}))

    @pytest.mark.parametrize("out", [
        {}, None,
        {"node_state": {"test_generation": {"status": "skipped"}}},
        {"node_state": {"test_generation": {"status": "passed"}}},
        {"node_state": {"llm_behavior": True}},
        {"node_state": {"env_misconfig": True}},
        {"compiler_errors": [{"file": "x"}],
         "node_state": {"test_generation": {"status": "failed"}}},
    ])
    def test_every_kind_of_return_is_stamped_done(self, out):
        # The router sends a pending batch back to the node. A return that
        # was not stamped would be sent back for ever.
        s = _state(lc={ub.LC_DEFERRED: 3, ub.LC_ACCEPTANCE_SEEN: 3})
        stamped = ub.mark_done(s, out)
        assert stamped["loop_counter"][ub.LC_DONE] == 3
        assert not ub.pending({**s, "loop_counter": stamped["loop_counter"]})

    @pytest.mark.parametrize("out", [
        {}, None,
        {"node_state": {"test_generation": {"status": "skipped"}}},
        {"node_state": {"test_generation": {"status": "passed"}}},
    ])
    def test_a_birth_that_left_nothing_for_repair_vouches_for_acceptance(
        self, out,
    ):
        # A skip wrote nothing; a green birth wrote only tests. Either way
        # the code acceptance judged is the code that is there now.
        s = _state(lc={"total_repairs": 5})
        assert ub.mark_done(s, out)["loop_counter"][ub.LC_BORN] == {
            "batch": 3, "total_repairs": 5,
        }

    @pytest.mark.parametrize("out", [
        {"node_state": {"llm_behavior": True}},
        {"node_state": {"env_misconfig": True}},
        {"compiler_errors": [{"file": "x"}]},
        {"node_state": {"test_generation": {"status": "failed"}}},
    ])
    def test_a_birth_with_failures_or_a_human_request_does_not(self, out):
        s = _state(lc={ub.LC_BORN: {"batch": 3, "total_repairs": 0}})
        assert ub.LC_BORN not in ub.mark_done(s, out)["loop_counter"]

    def test_the_stamp_keeps_the_counters_the_node_returned(self):
        s = _state(lc={"total_repairs": 1})
        out = {"loop_counter": {"total_repairs": 1, "test_generation": 4}}
        assert ub.mark_done(s, out)["loop_counter"]["test_generation"] == 4

    def test_a_green_birth_remembers_how_many_repairs_had_run(self):
        s = _state(lc={"total_repairs": 7})
        out = {"node_state": {"test_generation": {"status": "passed"}}}
        assert ub.mark_done(s, out)["loop_counter"][ub.LC_BORN] == {
            "batch": 3, "total_repairs": 7,
        }

    def test_acceptance_stands_after_a_green_birth_with_no_repair_since(self):
        lc = {ub.LC_BORN: {"batch": 3, "total_repairs": 7},
              "total_repairs": 7}
        assert ub.acceptance_still_stands(_state(lc=lc))

    def test_a_repair_since_the_birth_means_acceptance_must_run_again(self):
        lc = {ub.LC_BORN: {"batch": 3, "total_repairs": 7},
              "total_repairs": 8}
        assert not ub.acceptance_still_stands(_state(lc=lc))

    def test_a_birth_stamp_from_another_batch_is_ignored(self):
        lc = {ub.LC_BORN: {"batch": 2, "total_repairs": 7},
              "total_repairs": 7}
        assert not ub.acceptance_still_stands(_state(lc=lc))

    def test_without_a_birth_stamp_acceptance_runs(self):
        assert not ub.acceptance_still_stands(_state())

    def test_acceptance_retires_the_birth_stamp(self):
        # It vouches for one pass only. After a code-review re-patch the
        # code HAS changed and acceptance must run in full.
        lc = {ub.LC_BORN: {"batch": 3, "total_repairs": 7},
              "total_repairs": 7}
        out = ub.stamp_acceptance(_state(lc=lc), {}, ran=False)
        assert ub.LC_BORN not in out["loop_counter"]
        assert out["loop_counter"][ub.LC_ACCEPTANCE_SEEN] == 3


# ---------------------------------------------------------------------------


class TestReadingABirth:
    """Which failures show a crash, and which only show a wrong test."""

    def test_a_wrong_expected_value_is_the_tests_fault(self, ws):
        _write(ws, "tests/test_calc.py", (
            "from app.calc import add\n\n\n"
            "def test_add():\n    assert add(2, 3) == 6\n"
        ))
        failures, obstacles = _parse(ws)
        assert not obstacles
        (f,) = failures
        assert f.nodeid == "tests/test_calc.py::test_add"
        assert (f.file, f.function) == ("tests/test_calc.py", "test_add")
        assert f.exc_type == "AssertionError" and not f.crash
        assert "assert 5 == 6" in f.message

    def test_a_programming_error_in_production_is_a_crash(self, ws):
        _write(ws, "tests/test_calc.py", (
            "from app.calc import label\n\n\n"
            "def test_label():\n    assert label(1) == 'one'\n"
        ))
        (f,) = _parse(ws)[0]
        assert f.exc_type == "NameError"
        assert f.frame_file == "app/calc.py"
        assert f.crash and "app/calc.py" in f.crash_reason

    def test_the_same_error_raised_by_the_test_itself_is_not(self, ws):
        # A NameError in the TEST's own frame: a missing import, a typo.
        _write(ws, "tests/test_calc.py", (
            "from app.calc import add\n\n\n"
            "def test_add():\n    assert add(1, 2) == expected_total\n"
        ))
        (f,) = _parse(ws)[0]
        assert f.exc_type == "NameError"
        assert f.frame_file == "tests/test_calc.py"
        assert not f.crash

    def test_calling_production_with_the_wrong_arity_is_not_a_crash(self, ws):
        # TypeError, but raised at the call site in the test.
        _write(ws, "tests/test_calc.py", (
            "from app.calc import add\n\n\n"
            "def test_add():\n    assert add(1) == 1\n"
        ))
        (f,) = _parse(ws)[0]
        assert f.exc_type == "TypeError" and not f.crash

    def test_an_exception_the_code_raises_on_purpose_is_not_a_crash(self, ws):
        # The code's behaviour IS to raise ValueError here. A
        # characterization test that did not expect it is wrong about the
        # code.
        _write(ws, "tests/test_calc.py", (
            "from app.calc import parse\n\n\n"
            "def test_parse_empty():\n    assert parse('') == 0\n"
        ))
        (f,) = _parse(ws)[0]
        assert f.exc_type == "ValueError" and f.frame_file == "app/calc.py"
        assert not f.crash

    def test_a_server_error_in_the_assertion_is_a_crash(self, ws):
        _write(ws, "tests/test_calc.py", (
            "from app.calc import status\n\n\n"
            "def test_status():\n    assert status(False) == 200\n"
        ))
        (f,) = _parse(ws)[0]
        assert f.crash and "server error" in f.crash_reason

    def test_did_not_raise_is_the_tests_fault(self, ws):
        _write(ws, "tests/test_calc.py", (
            "import pytest\nfrom app.calc import parse\n\n\n"
            "def test_parse():\n"
            "    with pytest.raises(ValueError):\n        parse('7')\n"
        ))
        (f,) = _parse(ws)[0]
        assert not f.crash and "DID NOT RAISE" in f.message

    def test_a_broken_fixture_is_the_tests_fault(self, ws):
        _write(ws, "tests/test_calc.py", (
            "import pytest\n\n\n"
            "@pytest.fixture\ndef thing():\n    return {}['missing']\n\n\n"
            "def test_uses_thing(thing):\n    assert thing\n"
        ))
        (f,) = _parse(ws)[0]
        assert f.nodeid == "tests/test_calc.py::test_uses_thing"
        assert f.exc_type == "KeyError" and not f.crash

    def test_methods_and_parametrised_cases_are_named(self, ws):
        _write(ws, "tests/test_calc.py", (
            "import pytest\nfrom app.calc import add, label\n\n\n"
            "class TestAdd:\n"
            "    def test_sum(self):\n        assert add(1, 1) == 3\n\n"
            "    def test_label(self):\n        assert label(1)\n\n\n"
            "@pytest.mark.parametrize('n', [1, 2])\n"
            "def test_many(n):\n    assert add(n, n) == 0\n"
        ))
        by_id = {f.nodeid: f for f in _parse(ws)[0]}
        assert set(by_id) == {
            "tests/test_calc.py::TestAdd::test_sum",
            "tests/test_calc.py::TestAdd::test_label",
            "tests/test_calc.py::test_many[1]",
            "tests/test_calc.py::test_many[2]",
        }
        assert by_id["tests/test_calc.py::TestAdd::test_sum"].function \
            == "test_sum"
        assert not by_id["tests/test_calc.py::TestAdd::test_sum"].crash
        assert by_id["tests/test_calc.py::TestAdd::test_label"].crash
        assert by_id["tests/test_calc.py::test_many[2]"].function \
            == "test_many"

    def test_the_same_test_name_in_two_files_is_not_confused(self, ws):
        # pytest heads both failure blocks "test_it". One is a crash and
        # one is not; swapping them would send the wrong test to repair.
        _write(ws, "tests/test_a.py", (
            "from app.calc import add\n\n\n"
            "def test_it():\n    assert add(1, 1) == 3\n"
        ))
        _write(ws, "tests/test_b.py", (
            "from app.calc import label\n\n\n"
            "def test_it():\n    assert label(1)\n"
        ))
        by_id = {f.nodeid: f for f in _parse(ws)[0]}
        assert not by_id["tests/test_a.py::test_it"].crash
        assert by_id["tests/test_b.py::test_it"].crash

    def test_a_module_that_does_not_collect_is_an_obstacle(self, ws):
        _write(ws, "tests/test_calc.py",
               "from app.calc import no_such_name\n")
        failures, obstacles = _parse(ws)
        assert failures == [] and obstacles == ["tests/test_calc.py"]

    def test_every_failure_is_reported_not_one_per_file(self, ws):
        # The structured diagnostics are deduplicated by (file, error
        # code) and would report one of these three.
        _write(ws, "tests/test_calc.py", (
            "from app.calc import add\n\n\n"
            + "".join(
                f"def test_{i}():\n    assert add({i}, 0) == -1\n\n\n"
                for i in range(3)
            )
        ))
        assert len(_parse(ws)[0]) == 3

    def test_a_passing_run_has_nothing_to_report(self, ws):
        _write(ws, "tests/test_calc.py", (
            "from app.calc import add\n\n\n"
            "def test_add():\n    assert add(2, 3) == 5\n"
        ))
        assert _parse(ws) == ([], [])

    def test_a_frame_shaped_line_in_captured_output_is_not_a_frame(self):
        # Captured stderr can hold anything. Reading on past the traceback
        # would let a logged line pose as a production crash.
        log = (
            "=================== FAILURES ===================\n"
            "___________________ test_x ___________________\n"
            ">       assert 1 == 2\n"
            "E       assert 1 == 2\n\n"
            "tests/test_x.py:3: AssertionError\n"
            "----------- Captured stderr call -----------\n"
            "app/calc.py:9: NameError\n"
            "=========== short test summary info ===========\n"
            "FAILED tests/test_x.py::test_x - assert 1 == 2\n"
        )
        (f,) = ub.parse_failures(
            log, is_test_path=g._is_test_artifact)[0]
        assert f.exc_type == "AssertionError" and not f.crash

    def test_a_failure_with_no_block_claims_no_crash(self):
        # A truncated log. No evidence of a crash, so none is asserted.
        (f,) = ub.parse_failures(
            "FAILED tests/test_x.py::test_x - boom\n",
            is_test_path=g._is_test_artifact,
        )[0]
        assert not f.crash and f.exc_type == ""

    def test_the_crash_list_is_the_documented_one(self):
        doc = (ROOT / "config" / "config_help.md").read_text()
        for name in ub.CRASH_EXCEPTIONS:
            assert f"`{name}`" in doc, name
        # Things code raises on purpose stay out.
        for name in ("ValueError", "KeyError", "AssertionError",
                     "HTTPException", "RuntimeError"):
            assert name not in ub.CRASH_EXCEPTIONS


# ---------------------------------------------------------------------------


WRONG_TEST = (
    "# @tests: app/calc.py\n"
    "from app.calc import add\n\n\n"
    "def test_add():\n    assert add(2, 3) == 6\n\n\n"
    "def test_add_zero():\n    assert add(0, 0) == 0\n"
)
RIGHT_TEST = WRONG_TEST.replace("== 6", "== 5")
CRASH_TEST = (
    "# @tests: app/calc.py\n"
    "from app.calc import label\n\n\n"
    "def test_label():\n    assert label(1) == 'one'\n"
)


async def _gate(ws, *, born, authorable=None, regenerate=None, settings=None,
                state=None, already=(), lc=None):
    lc = {} if lc is None else lc
    runs = {"n": 0}

    async def run_tests():
        runs["n"] += 1
        return _pytest(ws)

    out = await ub.birth_gate(
        state=state or {"workspace_path": ws},
        build_result=_pytest(ws),
        run_tests=run_tests,
        workspace=ws,
        born_files=born,
        authorable_files=born if authorable is None else authorable,
        loop_counter=lc,
        token_tracker={"n": 0},
        budget=2.0,
        settings=settings or ub.BirthSettings(),
        is_test_path=g._is_test_artifact,
        regenerate=regenerate,
        already_regenerated=already,
    )
    return out, runs["n"], lc


def _author(ws, rewrites: dict[str, str], calls: list):
    """A test author that rewrites the files it is given as ``rewrites``."""
    async def regenerate(regen_state):
        rel = regen_state["node_state"]["unsatisfiable_test"]
        calls.append(regen_state)
        if rel not in rewrites:
            return {"loop_counter": regen_state["loop_counter"]}
        _write(ws, rel, rewrites[rel])
        return {
            "modified_files": [rel],
            "budget_remaining_usd": regen_state["budget_remaining_usd"] - 0.1,
            "token_tracker": {"n": 1},
            "loop_counter": {**regen_state["loop_counter"], "regen": 1},
        }
    return regenerate


class TestTheGate:
    @pytest.mark.asyncio
    async def test_the_suspect_goes_back_to_its_author_and_passes(self, ws):
        _write(ws, "tests/test_calc.py", WRONG_TEST)
        calls: list = []
        out, runs, lc = await _gate(
            ws, born=["tests/test_calc.py"],
            regenerate=_author(ws, {"tests/test_calc.py": RIGHT_TEST}, calls),
        )
        assert out.build_result.exit_code == 0
        assert out.regenerated == ["tests/test_calc.py"]
        assert out.quarantined == [] and out.crashes == []
        assert out.modified == ["tests/test_calc.py"]
        assert runs == 1                       # one re-run, no quarantine run
        assert out.budget == pytest.approx(1.9)
        assert out.token_tracker == {"n": 1}
        assert lc[ub.LC_REGENERATED] == 1 and lc["regen"] == 1
        assert "teane-quarantine" not in pathlib.Path(
            ws, "tests/test_calc.py").read_text()

    @pytest.mark.asyncio
    async def test_the_author_is_told_which_test_failed_and_with_what(
        self, ws,
    ):
        _write(ws, "tests/test_calc.py", WRONG_TEST)
        calls: list = []
        await _gate(
            ws, born=["tests/test_calc.py"],
            regenerate=_author(ws, {"tests/test_calc.py": RIGHT_TEST}, calls),
        )
        (sent,) = calls
        reason = sent["node_state"]["unsatisfiable_test_reason"]
        assert "the code's behaviour is the reference" in reason
        assert "test_add" in reason and "assert 5 == 6" in reason
        (diag,) = sent["compiler_errors"]
        assert diag["pytest_nodeid"] == "tests/test_calc.py::test_add"
        assert "assert 5 == 6" in diag["message"]

    @pytest.mark.asyncio
    async def test_what_the_author_cannot_fix_is_set_aside_not_repaired(
        self, ws,
    ):
        _write(ws, "tests/test_calc.py", WRONG_TEST)
        calls: list = []
        # The "rewrite" is just as wrong.
        still_wrong = WRONG_TEST.replace("== 6", "== 7")
        out, runs, lc = await _gate(
            ws, born=["tests/test_calc.py"],
            regenerate=_author(
                ws, {"tests/test_calc.py": still_wrong}, calls),
        )
        assert out.quarantined == ["tests/test_calc.py::test_add"]
        assert out.build_result.exit_code == 0
        assert "1 passed, 1 xfailed" in out.build_result.full_output
        assert runs == 2
        assert lc[ub.LC_QUARANTINED] == 1
        body = pathlib.Path(ws, "tests/test_calc.py").read_text()
        assert "teane-quarantine" in body and "failed at birth" in body
        # The sibling that passed is untouched.
        assert body.count("teane-quarantine") == 1

    @pytest.mark.asyncio
    async def test_a_crash_is_left_for_repair(self, ws):
        _write(ws, "tests/test_calc.py", CRASH_TEST)
        calls: list = []
        out, runs, _ = await _gate(
            ws, born=["tests/test_calc.py"],
            regenerate=_author(ws, {}, calls),
        )
        # Nothing for the gate to do: the caller routes it to repair.
        assert out is None and runs == 0 and calls == []
        assert "teane-quarantine" not in pathlib.Path(
            ws, "tests/test_calc.py").read_text()

    @pytest.mark.asyncio
    async def test_a_suspect_and_a_crash_in_one_birth_part_ways(self, ws):
        _write(ws, "tests/test_calc.py", WRONG_TEST)
        _write(ws, "tests/test_label.py", CRASH_TEST)
        out, _, _ = await _gate(
            ws, born=["tests/test_calc.py", "tests/test_label.py"],
            settings=ub.BirthSettings(max_regen_files=0),
        )
        assert out.quarantined == ["tests/test_calc.py::test_add"]
        assert out.crashes == ["tests/test_label.py::test_label"]
        # Still red — on the crash, which is what repair should see.
        assert out.build_result.exit_code != 0
        assert "teane-quarantine" not in pathlib.Path(
            ws, "tests/test_label.py").read_text()

    @pytest.mark.asyncio
    async def test_a_test_that_was_not_born_this_call_is_not_judged(self, ws):
        # An older batch's test failing now is a regression, not a birth.
        _write(ws, "tests/test_old.py", WRONG_TEST)
        _write(ws, "tests/test_new.py", RIGHT_TEST)
        out, runs, _ = await _gate(ws, born=["tests/test_new.py"])
        assert out is None and runs == 0
        assert "teane-quarantine" not in pathlib.Path(
            ws, "tests/test_old.py").read_text()

    @pytest.mark.asyncio
    async def test_a_deterministic_test_has_no_author_to_go_back_to(
        self, ws,
    ):
        _write(ws, "tests/contract/test_calc_contract.py", WRONG_TEST)
        calls: list = []
        out, _, _ = await _gate(
            ws, born=["tests/contract/test_calc_contract.py"],
            authorable=[], regenerate=_author(ws, {}, calls),
        )
        assert calls == []
        assert out.quarantined == [
            "tests/contract/test_calc_contract.py::test_add"]

    @pytest.mark.asyncio
    async def test_a_file_already_rewritten_this_call_is_not_rewritten_again(
        self, ws,
    ):
        _write(ws, "tests/test_calc.py", WRONG_TEST)
        calls: list = []
        out, _, _ = await _gate(
            ws, born=["tests/test_calc.py"],
            regenerate=_author(ws, {"tests/test_calc.py": RIGHT_TEST}, calls),
            already=("tests/test_calc.py",),
        )
        assert calls == []
        assert out.quarantined == ["tests/test_calc.py::test_add"]

    @pytest.mark.asyncio
    async def test_the_second_chance_is_bounded_by_config(self, ws):
        for i in range(3):
            _write(ws, f"tests/test_c{i}.py", WRONG_TEST)
        born = [f"tests/test_c{i}.py" for i in range(3)]
        calls: list = []
        out, _, _ = await _gate(
            ws, born=born, regenerate=_author(ws, {}, calls),
            settings=ub.BirthSettings(max_regen_files=2),
        )
        assert len(calls) == 2
        assert len(out.quarantined) == 3      # none was fixed; all set aside

    @pytest.mark.asyncio
    async def test_too_many_suspects_is_not_a_few_wrong_tests(self, ws):
        # A broken generation or environment. Quarantining it wholesale
        # would hide exactly the thing that needs looking at.
        _write(ws, "tests/test_calc.py", WRONG_TEST + (
            "\n\ndef test_also_wrong():\n    assert add(1, 1) == 9\n"))
        calls: list = []
        out, runs, _ = await _gate(
            ws, born=["tests/test_calc.py"],
            regenerate=_author(ws, {}, calls),
            settings=ub.BirthSettings(max_suspect_tests=1),
        )
        assert out is None and runs == 0 and calls == []
        assert "teane-quarantine" not in pathlib.Path(
            ws, "tests/test_calc.py").read_text()

    @pytest.mark.asyncio
    async def test_an_author_that_raises_does_not_sink_the_build(self, ws):
        _write(ws, "tests/test_calc.py", WRONG_TEST)

        async def boom(_state):
            raise RuntimeError("gateway down")

        out, _, _ = await _gate(
            ws, born=["tests/test_calc.py"], regenerate=boom)
        assert out.quarantined == ["tests/test_calc.py::test_add"]
        assert out.build_result.exit_code == 0

    @pytest.mark.asyncio
    async def test_a_parametrised_suspect_takes_one_marker(self, ws):
        _write(ws, "tests/test_calc.py", (
            "# @tests: app/calc.py\n"
            "import pytest\nfrom app.calc import add\n\n\n"
            "@pytest.mark.parametrize('n', [1, 2, 3])\n"
            "def test_many(n):\n    assert add(n, n) == 0\n"
        ))
        out, _, _ = await _gate(
            ws, born=["tests/test_calc.py"],
            settings=ub.BirthSettings(max_regen_files=0),
        )
        assert len(out.quarantined) == 3
        assert out.build_result.exit_code == 0
        assert pathlib.Path(ws, "tests/test_calc.py").read_text().count(
            "teane-quarantine") == 1

    @pytest.mark.asyncio
    async def test_a_method_in_a_class_can_be_set_aside(self, ws):
        _write(ws, "tests/test_calc.py", (
            "# @tests: app/calc.py\nfrom app.calc import add\n\n\n"
            "class TestAdd:\n"
            "    def test_sum(self):\n        assert add(1, 1) == 3\n\n"
            "    def test_ok(self):\n        assert add(1, 1) == 2\n"
        ))
        out, _, _ = await _gate(
            ws, born=["tests/test_calc.py"],
            settings=ub.BirthSettings(max_regen_files=0),
        )
        assert out.quarantined == ["tests/test_calc.py::TestAdd::test_sum"]
        assert "1 passed, 1 xfailed" in out.build_result.full_output

    @pytest.mark.asyncio
    async def test_a_green_birth_is_none_of_the_gates_business(self, ws):
        _write(ws, "tests/test_calc.py", RIGHT_TEST)
        out, runs, lc = await _gate(ws, born=["tests/test_calc.py"])
        assert out is None and runs == 0 and lc == {}

    @pytest.mark.asyncio
    async def test_each_test_set_aside_leaves_a_defect_on_record(self, ws):
        from harness import story_state

        _write(ws, "tests/test_calc.py", WRONG_TEST)
        await _gate(
            ws, born=["tests/test_calc.py"],
            settings=ub.BirthSettings(max_regen_files=0),
            state={"workspace_path": ws, "session_id": "sess-1"},
        )
        conn = story_state.open_story_db(workspace_path=ws)
        try:
            rows = conn.execute(
                "SELECT severity, summary, session_id FROM defects"
            ).fetchall()
        finally:
            conn.close()
        assert len(rows) == 1
        assert rows[0][0] == ub.DEFECT_SEVERITY == "failed_at_birth"
        assert "tests/test_calc.py::test_add" in rows[0][1]
        assert rows[0][2] == "sess-1"


# ---------------------------------------------------------------------------
# The graph wrappers
# ---------------------------------------------------------------------------


class _Node:
    def __init__(self, out):
        self.out, self.calls = out, 0

    async def __call__(self, state):
        self.calls += 1
        return self.out(state) if callable(self.out) else self.out


class TestTheUnitTierNode:
    @pytest.mark.asyncio
    async def test_before_acceptance_the_node_is_not_run_at_all(self):
        inner = _Node({"generated_tests": ["x"]})
        out = await g._characterized_test_generation(inner)(_state())
        assert inner.calls == 0
        assert out["node_state"]["test_generation"]["status"] == "deferred"
        assert out["loop_counter"][ub.LC_DEFERRED] == 3

    @pytest.mark.asyncio
    async def test_after_acceptance_it_runs_and_is_stamped(self):
        inner = _Node(
            {"node_state": {"test_generation": {"status": "passed"}}})
        s = _state(lc={ub.LC_DEFERRED: 3, ub.LC_ACCEPTANCE_SEEN: 3,
                       "total_repairs": 4})
        out = await g._characterized_test_generation(inner)(s)
        assert inner.calls == 1
        assert out["loop_counter"][ub.LC_DONE] == 3
        assert out["loop_counter"][ub.LC_BORN]["total_repairs"] == 4

    @pytest.mark.asyncio
    async def test_an_empty_return_is_still_stamped(self):
        # "No modified files. Skipping." returns {}.
        s = _state(lc={ub.LC_DEFERRED: 3, ub.LC_ACCEPTANCE_SEEN: 3})
        out = await g._characterized_test_generation(_Node({}))(s)
        assert out["loop_counter"][ub.LC_DONE] == 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize("state", [
        _state(batch=0), _state(acceptance=False), {},
    ])
    async def test_outside_its_scope_the_node_is_returned_untouched(
        self, state,
    ):
        sentinel = {"generated_tests": ["x"]}
        inner = _Node(sentinel)
        out = await g._characterized_test_generation(inner)(state)
        assert inner.calls == 1 and out is sentinel


class TestTheAcceptanceNode:
    @pytest.mark.asyncio
    async def test_it_records_that_acceptance_has_run_for_the_batch(self):
        inner = _Node({"node_state": {"acceptance_attributable": True},
                       "loop_counter": {"acceptance_repair": 1}})
        out = await g._acceptance_before_unit_tier(inner)(_state())
        assert inner.calls == 1
        assert out["loop_counter"][ub.LC_ACCEPTANCE_SEEN] == 3
        assert out["loop_counter"]["acceptance_repair"] == 1
        assert out["node_state"]["acceptance_attributable"] is True

    @pytest.mark.asyncio
    async def test_it_is_not_re_run_right_after_a_green_birth(self):
        inner = _Node({"node_state": {"acceptance_attributable": True}})
        s = _state(
            lc={ub.LC_BORN: {"batch": 3, "total_repairs": 2},
                "total_repairs": 2, ub.LC_ACCEPTANCE_SEEN: 3},
            node_state={"acceptance_attributable": True, "keep": 1},
        )
        out = await g._acceptance_before_unit_tier(inner)(s)
        assert inner.calls == 0
        # Passes through to code review, whatever a stale flag said.
        assert out["node_state"]["acceptance_attributable"] is False
        assert out["node_state"]["keep"] == 1
        assert ub.LC_BORN not in out["loop_counter"]

    @pytest.mark.asyncio
    async def test_it_is_re_run_when_a_repair_changed_the_code(self):
        inner = _Node({"node_state": {}})
        s = _state(lc={ub.LC_BORN: {"batch": 3, "total_repairs": 2},
                       "total_repairs": 3})
        await g._acceptance_before_unit_tier(inner)(s)
        assert inner.calls == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("state", [
        _state(batch=0), _state(acceptance=False), {},
    ])
    async def test_outside_its_scope_the_node_is_returned_untouched(
        self, state,
    ):
        sentinel = {"node_state": {"skipped": True}}
        inner = _Node(sentinel)
        out = await g._acceptance_before_unit_tier(inner)(state)
        assert inner.calls == 1 and out is sentinel


class TestTheRouter:
    @staticmethod
    def _route(dest):
        return g._route_after_acceptance_then_unit_tier(lambda _s: dest)

    def test_a_pending_batch_generates_its_unit_tier_before_review(self):
        s = _state(lc={ub.LC_DEFERRED: 3, ub.LC_ACCEPTANCE_SEEN: 3})
        assert self._route("code_review_node")(s) == "test_generation_node"

    def test_repair_comes_first(self):
        # Acceptance still has attributable failures: the code is not the
        # reference yet.
        s = _state(lc={ub.LC_DEFERRED: 3, ub.LC_ACCEPTANCE_SEEN: 3})
        assert self._route("repair_node")(s) == "repair_node"

    def test_once_the_tier_is_done_the_batch_goes_to_review(self):
        s = _state(lc={ub.LC_DEFERRED: 3, ub.LC_DONE: 3})
        assert self._route("code_review_node")(s) == "code_review_node"

    @pytest.mark.parametrize("state", [
        _state(batch=0, lc={ub.LC_DEFERRED: 0}),
        _state(acceptance=False, lc={ub.LC_DEFERRED: 3}),
        {},
    ])
    def test_outside_its_scope_the_route_is_the_old_one(self, state):
        assert self._route("code_review_node")(state) == "code_review_node"


class TestOneBatchEndToEnd:
    """The three wrappers together, driven the way the graph drives them."""

    def _run(self, *, birth_status="passed", acceptance_outs=None):
        trace: list[str] = []
        acceptance_outs = list(acceptance_outs or [{"node_state": {}}])

        def gen(state):
            trace.append("unit_tier")
            return ({} if birth_status is None else
                    {"node_state": {"test_generation":
                                    {"status": birth_status}}})

        def acc(state):
            trace.append("acceptance")
            return acceptance_outs[
                min(trace.count("acceptance"), len(acceptance_outs)) - 1]

        unit = g._characterized_test_generation(_Node(gen))
        acceptance = g._acceptance_before_unit_tier(_Node(acc))
        route = g._route_after_acceptance_then_unit_tier(
            lambda s: "repair_node"
            if (s.get("node_state") or {}).get("acceptance_attributable")
            else "code_review_node")

        state = _state()

        def step(node):
            out = asyncio.run(node(state))
            state.update(out or {})

        step(unit)                      # straight after patching
        trace.append("compile")
        for _ in range(8):              # bounded: a loop must fail the test
            step(acceptance)
            dest = route(state)
            trace.append(f"->{dest}")
            if dest == "code_review_node":
                break
            if dest == "repair_node":
                state["loop_counter"]["total_repairs"] = (
                    state["loop_counter"].get("total_repairs", 0) + 1)
                trace.append("compile")
                continue
            step(unit)
            trace.append("compile")
        return trace

    def test_the_tier_is_generated_once_after_acceptance(self):
        assert self._run() == [
            "compile",                       # no unit tests yet
            "acceptance", "->test_generation_node",
            "unit_tier", "compile",
            "->code_review_node",            # acceptance NOT re-run
        ]

    def test_acceptance_repair_finishes_before_the_tier_is_written(self):
        trace = self._run(acceptance_outs=[
            {"node_state": {"acceptance_attributable": True}},
            {"node_state": {"acceptance_attributable": False}},
        ])
        assert trace == [
            "compile",
            "acceptance", "->repair_node", "compile",
            "acceptance", "->test_generation_node",
            "unit_tier", "compile",
            "->code_review_node",
        ]

    def test_a_birth_that_was_not_green_re_runs_acceptance(self):
        # A crash went to repair, so the code may have changed.
        trace = self._run(birth_status="failed")
        assert trace[-3:] == ["compile", "acceptance", "->code_review_node"]
        assert trace.count("unit_tier") == 1

    def test_a_node_that_returns_nothing_cannot_loop_the_router(self):
        trace = self._run(birth_status=None)
        assert trace.count("unit_tier") == 1
        assert trace[-1] == "->code_review_node"
        # And having written nothing, it did not cost a second acceptance.
        assert trace.count("acceptance") == 1


class TestTheGraphWiring:
    SRC = (ROOT / "harness" / "graph.py").read_text()

    def test_the_graph_registers_the_wrapped_nodes(self):
        assert "_characterized_test_generation(_test_generation_node)" \
            in self.SRC
        assert "_acceptance_before_unit_tier(_acceptance_node)" in self.SRC
        assert "_route_after_acceptance_then_unit_tier(" \
               "_route_after_acceptance)" in self.SRC

    def test_the_graph_builds_with_the_new_edge(self):
        drawn = g.build_graph().compile().get_graph()
        edges = {(e.source, e.target) for e in drawn.edges}
        assert ("acceptance_node", "test_generation_node") in edges
        assert ("acceptance_node", "code_review_node") in edges
        assert ("acceptance_node", "repair_node") in edges

    def test_the_compiler_does_not_fail_a_batch_for_having_no_tests_yet(self):
        # With the tier deferred, a first batch compiles with no tests at
        # all. The compiler folds "no tests collected" to success only
        # while test generation has not run — which a deferral must not
        # disturb.
        body = self.SRC[self.SRC.index("async def compiler_node("):]
        assert "tests_expected = bool(generated_tests) or test_gen_iters > 0" \
            in body
        out = ub.deferral(_state(lc={}))
        assert "test_generation" not in out["loop_counter"]
        assert "generated_tests" not in out


# ---------------------------------------------------------------------------
# Inside test_generation_node
# ---------------------------------------------------------------------------


class _Usage:
    input_tokens = 10
    output_tokens = 10
    cached_tokens = 0
    cost_usd = 0.001
    model = "stub"


class _Gateway:
    class config:
        repair_fallback = ""
        planning_fallback = ""

    def __init__(self, content: str):
        self.content, self.dispatched = content, []

    async def dispatch(self, *, messages, role, budget_remaining_usd, **kw):
        self.dispatched.append({"messages": list(messages), "role": role})

        class _R:
            content = self.content
            usage = _Usage()
        return _R(), budget_remaining_usd - 0.001

    def aggregate_tokens(self, tracker, usage, role=None):
        return dict(tracker or {})


@pytest.fixture
def real_node(tmp_path, monkeypatch):
    """``test_generation_node`` with a scripted author and a sandbox that
    really runs pytest in the workspace."""
    import harness.sandbox as sandbox_mod
    from harness.test_generation import test_generation_node as node

    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='x'\n")
    (root / "calc.py").write_text("def add(a, b):\n    return a + b\n")

    class _Exec:
        commands: list = []

        def __init__(self, **kw):
            pass

        async def run(self, command):
            _Exec.commands.append(command)
            result = _pytest(str(root))
            # What the shell prints once the install step has succeeded.
            result.full_output = "TEANE_TEST_DEPS_OK\n" + result.full_output
            return result

    monkeypatch.setattr(sandbox_mod, "SandboxExecutor", _Exec)

    def run(test_body: str, source: str = "", **state):
        if source:
            (root / "calc.py").write_text(source)
        gw = _Gateway(
            "<<<CREATE_FILE>>>\nfile: tests/test_calc.py\ncontent:\n"
            + test_body + "<<<END_CREATE_FILE>>>\n"
        )
        g.set_gateway(gw)
        try:
            out = asyncio.run(node({
                "workspace_path": str(root),
                "modified_files": ["calc.py"],
                "messages": [],
                "budget_remaining_usd": 2.0,
                "token_tracker": {},
                **state,
            }))
        finally:
            g.set_gateway(None)
        return out, gw, root

    return run


_BORN_WRONG = (
    "# @tests: calc.py\nfrom calc import add\n\n\n"
    "def test_add():\n    assert add(2, 3) == 6\n\n\n"
    "def test_zero():\n    assert add(0, 0) == 0\n"
)
_CHARACTERIZED = dict(
    current_batch_id=3,
    acceptance_config={"enabled": True},
    loop_counter={ub.LC_ACCEPTANCE_SEEN: 3},
    # No second chance: keeps the scripted author to one turn.
    test_generation_config={"birth_max_regen_files": 0},
)


def _roles(gw):
    return [getattr(d["role"], "value", str(d["role"]))
            for d in gw.dispatched]


class TestInsideTheNode:
    def test_a_wrong_test_at_birth_no_longer_reaches_repair(self, real_node):
        out, gw, root = real_node(_BORN_WRONG, **_CHARACTERIZED)
        tg = out["node_state"]["test_generation"]
        assert tg["status"] == "passed"
        assert tg["birth"]["quarantined"] == ["tests/test_calc.py::test_add"]
        # The router reads this: empty means lintgate, not repair.
        assert not out.get("compiler_errors")
        body = (root / "tests/test_calc.py").read_text()
        assert "teane-quarantine" in body
        assert "tests/test_calc.py" in out["modified_files"]

    def test_the_legacy_flow_still_sends_it_to_repair(self, real_node):
        out, _, root = real_node(_BORN_WRONG)
        assert out["node_state"]["test_generation"]["status"] == "failed"
        assert out["compiler_errors"]
        assert "birth" not in out["node_state"]["test_generation"]
        assert "teane-quarantine" not in (
            root / "tests/test_calc.py").read_text()

    def test_a_crash_at_birth_still_reaches_repair(self, real_node):
        # Production raises NameError. Whatever the test expected, that is
        # the code's fault, and quarantining the test would hide it.
        test = (
            "# @tests: calc.py\nimport calc\n\n\n"
            "def test_add():\n    assert calc.add(1, 2) == 3\n"
        )
        out, _, root = real_node(
            test, source="def add(a, b):\n    return helper(a, b)\n",
            **_CHARACTERIZED,
        )
        tg = out["node_state"]["test_generation"]
        assert tg["status"] == "failed" and out["compiler_errors"]
        assert "teane-quarantine" not in (
            root / "tests/test_calc.py").read_text()

    def test_a_suspect_is_set_aside_while_a_crash_goes_on_to_repair(
        self, real_node,
    ):
        test = (
            "# @tests: calc.py\nimport calc\n\n\n"
            "def test_add():\n    assert calc.add(1, 2) == 4\n\n\n"
            "def test_label():\n    assert calc.label(1) == 'one'\n"
        )
        out, _, root = real_node(
            test,
            source=("def add(a, b):\n    return a + b\n\n\n"
                    "def label(n):\n    return helper(n)\n"),
            **_CHARACTERIZED,
        )
        tg = out["node_state"]["test_generation"]
        assert tg["status"] == "failed"
        assert tg["birth"]["quarantined"] == ["tests/test_calc.py::test_add"]
        assert tg["birth"]["crashes"] == ["tests/test_calc.py::test_label"]
        assert (root / "tests/test_calc.py").read_text().count(
            "teane-quarantine") == 1

    def test_the_author_is_told_these_are_characterization_tests(
        self, real_node,
    ):
        _, gw, _ = real_node(_BORN_WRONG, **_CHARACTERIZED)
        sent = "\n".join(
            str(m.get("content", "")) for m in gw.dispatched[0]["messages"])
        assert "characterization tests" in sent
        assert "ALREADY passed its acceptance tests" in sent

    def test_the_legacy_prompt_is_unchanged(self, real_node):
        _, gw, _ = real_node(_BORN_WRONG)
        sent = "\n".join(
            str(m.get("content", "")) for m in gw.dispatched[0]["messages"])
        assert "characterization tests" not in sent

    def test_the_spec_review_is_skipped_for_a_characterization_tier(
        self, real_node,
    ):
        # It would "correct" a test toward the spec and away from the code,
        # and its reason for existing — a false test that cannot be fixed
        # once the build is red — is what the birth gate removes.
        _, gw, _ = real_node(_BORN_WRONG, **_CHARACTERIZED)
        assert "code_reviewer" not in _roles(gw)

    def test_the_spec_review_still_runs_in_the_legacy_flow(self, real_node):
        _, gw, _ = real_node(_BORN_WRONG)
        assert "code_reviewer" in _roles(gw)

    def test_the_prompt_helper_adds_the_section_only_when_asked(
        self, tmp_path,
    ):
        from harness.test_generation import _build_test_gen_prompt
        (tmp_path / "a.py").write_text("x = 1\n")
        plain = _build_test_gen_prompt(str(tmp_path), ["a.py"], "python")
        marked = _build_test_gen_prompt(
            str(tmp_path), ["a.py"], "python", characterization=True)
        assert ub.CHARACTERIZATION_PROMPT not in plain
        assert ub.CHARACTERIZATION_PROMPT in marked
        assert marked.index("characterization tests") < marked.index(
            "## Source files to test")


# ---------------------------------------------------------------------------


class TestTheConfig:
    KEYS = {
        "characterization_unit_tier": bool,
        "birth_max_regen_files": int,
        "birth_max_suspect_tests": int,
    }

    def test_every_key_ships_with_the_module_default(self):
        tg = CONFIG["test_generation"]
        for key, typ in self.KEYS.items():
            assert isinstance(tg[key], typ), key
        assert ub.BirthSettings.from_config(tg) == ub.BirthSettings()

    def test_every_key_is_registered_and_typed(self):
        from harness import cli
        for key, typ in self.KEYS.items():
            assert key in cli._KNOWN_NESTED_KEYS["test_generation"], key
            assert cli._TYPE_SCHEMA[f"test_generation.{key}"] == (typ,), key

    def test_every_key_is_documented(self):
        doc = (ROOT / "config" / "config_help.md").read_text()
        for key in self.KEYS:
            assert f"`{key}`" in doc, key

    @pytest.mark.parametrize("key,field,raw,expected", [
        ("birth_max_regen_files", "max_regen_files", -1, 0),
        ("birth_max_regen_files", "max_regen_files", 999, 50),
        ("birth_max_suspect_tests", "max_suspect_tests", 0, 1),
        ("birth_max_suspect_tests", "max_suspect_tests", 10**6, 500),
        ("birth_max_suspect_tests", "max_suspect_tests", "lots",
         ub.DEFAULT_MAX_SUSPECT_TESTS),
    ])
    def test_bounds_are_clamped(self, key, field, raw, expected):
        assert getattr(ub.BirthSettings.from_config({key: raw}), field) \
            == expected

    def test_a_missing_section_is_the_defaults(self):
        assert ub.BirthSettings.from_config(None) == ub.BirthSettings()


class TestThePropertyTierIsOff:
    """ADR-0003: "ships behind a config flag, off by default, until its
    false-positive rate is measured." It never was, and the shipped config
    had drifted to true."""

    def test_the_shipped_config_has_it_off(self):
        assert CONFIG["test_generation"]["property_based_tests"] is False

    def test_the_code_default_is_off(self):
        src = (ROOT / "harness" / "test_generation.py").read_text()
        assert 'cfg.get("property_based_tests", False)' in src

    def test_the_help_says_why(self):
        doc = (ROOT / "config" / "config_help.md").read_text()
        entry = doc[doc.index("**`property_based_tests`**"):][:900]
        assert "Default false" in entry and "ADR-0003" in entry
