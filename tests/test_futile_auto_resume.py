"""A headless auto-resume that follows a resume after which nothing was
changed only repeats the failure (lumina run 01a269ec: repair answered
"already correct" about ``server/app/db.py`` for three rounds while the
blocker sat in ``server/migrations/env.py``, then auto-resumed into the same
three rounds).  And a file the judge only MENTIONS, as the one that does not
matter, must not become the file to modify."""

from __future__ import annotations

import sys

import pytest

from harness import cli, graph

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


def test_the_first_resume_for_a_blocker_is_allowed(tmp_path, monkeypatch):
    _headless(monkeypatch)
    out = cli.hitl_menu_loop(_state(tmp_path, real_patches_landed=2))
    assert out["node_state"].get("hitl_resolved") is True
    assert not out["node_state"].get("hitl_suspend")
    assert out["loop_counter"]["hitl_last_auto_resume"] == {
        "blocker": "server/migrations/env.py:13", "landed": 2}


def test_a_resume_after_one_that_changed_nothing_ends_the_run(
    tmp_path, monkeypatch, capsys,
):
    _headless(monkeypatch)
    state = cli.hitl_menu_loop(_state(tmp_path, real_patches_landed=2))
    # One more is allowed by default (cap 1) ...
    state = cli.hitl_menu_loop(_trip_again(state))
    assert state["node_state"].get("hitl_resolved") is True
    assert state["loop_counter"]["hitl_futile_resumes"] == 1
    # ... and the next, with still no patch landed, ends the run.
    state = cli.hitl_menu_loop(_trip_again(state))
    assert state["node_state"].get("hitl_suspend") is True
    err = capsys.readouterr().err
    assert "no repair changed anything since the last auto-resume" in err
    assert "A higher cap will not help here" in err


def test_a_patch_that_landed_between_resumes_is_progress(tmp_path, monkeypatch):
    _headless(monkeypatch)
    state = cli.hitl_menu_loop(_state(tmp_path, real_patches_landed=2))
    for landed in (3, 4):
        state["loop_counter"]["real_patches_landed"] = landed
        state = cli.hitl_menu_loop(_trip_again(state))
        assert state["node_state"].get("hitl_resolved") is True
        assert not state["node_state"].get("hitl_suspend")
    assert state["loop_counter"]["hitl_futile_resumes"] == 0


def test_a_different_blocker_is_not_futile(tmp_path, monkeypatch):
    _headless(monkeypatch)
    state = cli.hitl_menu_loop(_state(tmp_path, real_patches_landed=2))
    state = cli.hitl_menu_loop(_trip_again(state))
    state = _trip_again(state)
    state["compiler_errors"] = [dict(ENV, file="server/app/db.py", line=4)]
    state = cli.hitl_menu_loop(state)
    assert state["node_state"].get("hitl_resolved") is True
    assert state["loop_counter"]["hitl_futile_resumes"] == 0


def test_the_cap_is_configurable_and_zero_refuses_the_second_resume(
    tmp_path, monkeypatch,
):
    _headless(monkeypatch)
    state = _state(tmp_path, real_patches_landed=2)
    state["harness_config"] = {"hitl": {"auto_resume_futile_cap": 0}}
    state["hitl_auto_resume_futile_cap"] = 0
    state = cli.hitl_menu_loop(state)
    assert state["node_state"].get("hitl_resolved") is True
    state = cli.hitl_menu_loop(_trip_again(state))
    assert state["node_state"].get("hitl_suspend") is True


def test_the_cap_is_known_typed_documented_and_shipped():
    import json
    import pathlib

    root = pathlib.Path(cli.__file__).resolve().parent.parent
    assert "hitl.auto_resume_futile_cap" in cli._TYPE_SCHEMA
    assert "auto_resume_futile_cap" in (root / "config" / "config_help.md").read_text()
    shipped = json.loads((root / "config" / "config.json").read_text())
    assert shipped["hitl"]["auto_resume_futile_cap"] == cli._HITL_AUTO_RESUME_FUTILE_CAP


# --- the judge's mention of a file is not a mandate to change it --------------


def _verdict():
    return {
        "verdict": "DISTRACTION",
        "real_blocker": (
            "The persistent AttributeError at server/migrations/env.py:13 shows "
            "alembic.context has no attribute config, but the previous round's "
            "only applied patch was to server/app/db.py, which does not touch it."),
        "recommendation": "",
    }


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "server" / "migrations").mkdir(parents=True)
    (tmp_path / "server" / "app").mkdir(parents=True)
    (tmp_path / "server" / "migrations" / "env.py").write_text("x = 1\n")
    (tmp_path / "server" / "app" / "db.py").write_text("y = 1\n")
    return str(tmp_path)


def test_a_file_only_mentioned_by_the_judge_is_still_mandated_by_default(workspace):
    files, _ = graph._effective_judge_named_files(
        _verdict(), [dict(ENV)], [dict(ENV)], workspace)
    assert "server/migrations/env.py" in files and "server/app/db.py" in files


def test_a_file_repair_already_called_correct_is_not_mandated_again(workspace):
    files, _ = graph._effective_judge_named_files(
        _verdict(), [dict(ENV)], [dict(ENV)], workspace,
        already_correct=["server/app/db.py"])
    assert files == ["server/migrations/env.py"]


def test_the_failing_file_stays_mandated_even_when_called_correct(workspace):
    files, _ = graph._effective_judge_named_files(
        _verdict(), [dict(ENV)], [dict(ENV)], workspace,
        already_correct=["server/migrations/env.py"])
    assert "server/migrations/env.py" in files
