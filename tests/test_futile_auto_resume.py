"""A headless auto-resume that leaves the same failure only repeats it (lumina
run 01a269ec: repair answered "already correct" for three rounds, then
auto-resumed into the same three; run 01a27566: edit after edit landed and the
same import kept failing)."""

from __future__ import annotations

import sys

import pytest

from harness import cli

ENV = {
    "file": "server/migrations/env.py", "line": 13, "severity": "error",
    "error_code": "PROD_IMPORT_SMOKE",
    "message": "module 'alembic.context' has no attribute 'config'",
}


def _headless(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("HARNESS_AUTO_APPROVE", raising=False)
    monkeypatch.setattr(cli, "_HITL_FLAGS", {"repair": False})


def _state(tmp_path, **loop):
    return {
        "workspace_path": str(tmp_path), "session_id": "sess-futile",
        "compiler_errors": [dict(ENV)], "exit_code": 1,
        "loop_counter": dict(loop),
        "node_state": {
            "last_build_output": "",
            "hitl_trigger": "zero_patch_loop:2",
            "hitl_active": True, "hitl_awaiting_input": True,
        },
        "modified_files": [], "current_batch_id": 118,
        "budget_remaining_usd": 10.0, "budget_initial_usd": 12.0,
    }


def _trip_again(state):
    state["compiler_errors"] = [dict(ENV)]
    state["node_state"].update({
        "hitl_trigger": "zero_patch_loop:2", "hitl_active": True,
        "hitl_awaiting_input": True, "hitl_resolved": False,
    })
    return state


def test_the_first_resume_for_a_failure_is_allowed(tmp_path, monkeypatch):
    _headless(monkeypatch)
    out = cli.hitl_menu_loop(_state(tmp_path))
    assert out["node_state"].get("hitl_resolved") is True
    assert not out["node_state"].get("hitl_suspend")
    assert out["loop_counter"]["hitl_last_auto_resume"]["failures"]


def test_the_same_failure_after_a_resume_ends_the_run(tmp_path, monkeypatch, capsys):
    _headless(monkeypatch)
    state = cli.hitl_menu_loop(_state(tmp_path))
    state = _trip_again(state)
    # An edit that moved the line and fixed nothing is not progress.
    state["compiler_errors"] = [dict(ENV, line=ENV["line"] + 7)]
    state = cli.hitl_menu_loop(state)
    assert state["node_state"].get("hitl_suspend") is True
    err = capsys.readouterr().err
    assert "the last auto-resume ended at the same failure" in err
    assert "another would repeat it" in err


@pytest.mark.parametrize("change", [
    {"file": "server/app/db.py"},
    {"message": "No module named 'server.app.db'"},
])
def test_a_different_failure_is_progress(tmp_path, monkeypatch, change):
    _headless(monkeypatch)
    state = _trip_again(cli.hitl_menu_loop(_state(tmp_path)))
    state["compiler_errors"] = [dict(ENV, **change)]
    state = cli.hitl_menu_loop(state)
    assert state["node_state"].get("hitl_resolved") is True
    assert state["loop_counter"]["hitl_auto_resumes_taken"] == 2


def test_a_different_failing_test_is_progress(tmp_path, monkeypatch):
    _headless(monkeypatch)
    state = _state(tmp_path)
    state["node_state"]["pytest_failing_nodeids"] = ["t.py::a"]
    state = _trip_again(cli.hitl_menu_loop(state))
    state["node_state"]["pytest_failing_nodeids"] = ["t.py::b"]
    state = cli.hitl_menu_loop(state)
    assert not state["node_state"].get("hitl_suspend")
