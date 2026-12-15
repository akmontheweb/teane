"""How a headless run ends when repair has nothing left to try.

The operator of finsearch session 5f65a887 had to work out from the log why
the process had exited. The banner says it: the reason, where to look, and how
to go on. The work is kept.
"""

from __future__ import annotations

import sys
from typing import Any

import pytest

from harness import cli, repair_control


def _minimal_state(*,
                   trigger: str = "zero_patch_loop",
                   resumes_taken: int = 3,
                   cap: int = 3,
                   session_id: str = "test-sess-abcd1234",
                   total_repairs: int = 8,
                   budget_left: float = 4.20) -> dict[str, Any]:
    lc: dict[str, Any] = {
        "hitl_auto_resumes_taken": resumes_taken,
        "total_repairs": total_repairs,
    }
    return {
        "session_id": session_id,
        "budget_remaining_usd": budget_left,
        "budget_initial_usd": 10.0,
        "hitl_auto_resume_cap": cap,
        "loop_counter": lc,
        "compiler_errors": [],
        "exit_code": 1,
        "modified_files": [],
        "workspace_path": "/tmp/x",
        "node_state": {
            "hitl_trigger": trigger,
            "hitl_active": True,
            "hitl_awaiting_input": True,
        },
    }


def _force_headless(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure ``_gatekeeper_auto_approves`` returns True so the code
    takes the auto-resume branch."""
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("HARNESS_AUTO_APPROVE", raising=False)
    # Also disable the repair HITL gate so _hitl_gate_enabled('repair')
    # returns False in the "not enabled OR auto-approve" branch — both
    # paths converge on the auto-resume block.
    monkeypatch.setattr(cli, "_HITL_FLAGS", {"repair": False})


def _run(monkeypatch, capsys, stalled=5, **kw):
    _force_headless(monkeypatch)
    state = _minimal_state(**kw)
    if repair_control.is_repair_stop(kw["trigger"]):
        state["loop_counter"][repair_control.KEY] = {"stalled": stalled}
    out = cli.hitl_menu_loop(state)
    return out, capsys.readouterr().err


@pytest.mark.parametrize("trigger, taken, why", [
    ("zero_patch_loop:2", 3, "session cap 3/3"),
    ("no_progress_repairs:5/5", 0,
     "repair has no step left (no_progress_repairs:5/5)"),
])
def test_the_banner_says_why_and_how_to_go_on(
    monkeypatch, capsys, trigger, taken, why,
):
    out, err = _run(monkeypatch, capsys, trigger=trigger, resumes_taken=taken)
    assert "=" * 78 in err and "STOPPED" in err
    assert why in err and trigger in err
    assert f"Auto-resumes taken:   {taken}/3" in err
    assert "test-sess-abcd1234" in err and "$4.2" in err
    assert "teane resume --session-id" in err and "--hitl-repair" in err
    ns = out["node_state"]
    assert ns["hitl_auto_resume_cap_hit"] is True
    assert ns["hitl_suspend"] is True and not ns.get("hitl_abandon")
    assert ns["hitl_active"] is False


@pytest.mark.parametrize("trigger", sorted(repair_control.STOP_REASONS))
def test_a_repair_stop_is_never_resumed_into_itself(monkeypatch, capsys, trigger):
    """cec4d124 resumed 19 times into one failure. Repair stops after asking
    for the file whole and after thinking, so a resume has nothing new."""
    out, _ = _run(monkeypatch, capsys, trigger=f"{trigger}:x",
                  resumes_taken=0, cap=18)
    assert out["node_state"]["hitl_suspend"] is True
    assert out["loop_counter"]["hitl_auto_resumes_taken"] == 0


def test_patching_out_of_paths_still_gives_repair_its_turn(monkeypatch, capsys):
    """Patching stops under the same label as repair, before repair ran."""
    out, _ = _run(monkeypatch, capsys, trigger="all_allowlist_rejected:2",
                  resumes_taken=0, stalled=0)
    assert out["node_state"]["hitl_resolved"] is True
    assert not out["node_state"].get("hitl_suspend")


def test_other_stops_are_resumed_and_counted(monkeypatch, capsys):
    out, err = _run(monkeypatch, capsys, trigger="zero_patch_loop:2",
                    resumes_taken=1)
    assert out["node_state"]["hitl_resolved"] is True and "STOPPED" not in err
    assert out["loop_counter"]["hitl_auto_resumes_taken"] == 2


def test_the_same_stop_again_ends_the_run_though_its_label_counts_up(
    monkeypatch, capsys,
):
    """security_fix_limit:2/2, :3/2 ... :9/2: one problem, nine labels, and
    nothing failing to compare."""
    state, _ = _run(monkeypatch, capsys, trigger="security_fix_limit:8/2",
                    resumes_taken=0)
    state["node_state"].update(hitl_trigger="security_fix_limit:9/2",
                               hitl_active=True, hitl_awaiting_input=True)
    out = cli.hitl_menu_loop(state)
    assert out["node_state"]["hitl_suspend"] is True
    assert "same stop ('security_fix_limit')" in capsys.readouterr().err


def test_the_same_stop_in_another_batch_is_another_problem(monkeypatch, capsys):
    state, _ = _run(monkeypatch, capsys, trigger="zero_patch_loop:2",
                    resumes_taken=0)
    state["node_state"].update(hitl_trigger="zero_patch_loop:2",
                               hitl_active=True, hitl_awaiting_input=True)
    state["current_batch_id"] = 7
    out = cli.hitl_menu_loop(state)
    assert not out["node_state"].get("hitl_suspend")


def test_the_cap_is_read_from_the_config(monkeypatch, capsys):
    _force_headless(monkeypatch)
    state = _minimal_state(resumes_taken=5)
    del state["hitl_auto_resume_cap"]
    assert not cli.hitl_menu_loop(state)["node_state"].get("hitl_suspend")
    state = _minimal_state(resumes_taken=5)
    del state["hitl_auto_resume_cap"]
    state["harness_config"] = {"hitl": {"auto_resume_cap": 5}}
    cli.hitl_menu_loop(state)
    assert "session cap 5/5" in capsys.readouterr().err
