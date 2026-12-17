"""Unit tests for harness.graph._infer_hitl_trigger.

This helper is consulted by ``human_intervention_node`` before it
hands off to the cli's ``hitl_menu_loop`` — it turns the state
snapshot at HITL-time into a precise, operator-friendly trigger
label. Routers escalate to HITL via conditional edges (no state
mutation), so the inference layer is the only place these signals
get a readable name.

The 2026-06-25 incident that motivated these tests: a security run
hit HITL with ``Trigger: unknown`` because the inference table
didn't cover the security_fix_limit path. Operators had to dig
through the log to figure out why the run paused.
"""

from __future__ import annotations

import pytest

from harness import graph
from harness import repair_control as rc
from harness.graph import _infer_hitl_trigger


def _state(**overrides) -> dict:
    """Construct a minimal AgentState-shaped dict for inference."""
    base: dict = {
        "loop_counter": {},
        "node_state": {},
        "budget_remaining_usd": 5.00,
        "exit_code": 0,
        "security_scan_config": {},
    }
    base.update(overrides)
    return base


def test_unknown_when_no_signal_present():
    assert _infer_hitl_trigger(_state()) == "unknown"


def test_env_misconfig_with_symbol():
    out = _infer_hitl_trigger(
        _state(node_state={"env_misconfig": True, "env_misconfig_symbol": "pytest"})
    )
    assert out == "env_misconfig:pytest"


def test_env_misconfig_without_symbol():
    out = _infer_hitl_trigger(
        _state(node_state={"env_misconfig": True})
    )
    assert out == "env_misconfig"


def test_budget_exhausted_takes_priority_over_loop_signals():
    """Budget at $0 short-circuits even when other failure flags fire,
    because no other branch can productively rerun without money."""
    out = _infer_hitl_trigger(
        _state(
            budget_remaining_usd=0.0,
            loop_counter={
                "security": 99,
                "consecutive_zero_patch_rounds": 99,
                "total_repairs": 99,
            },
            exit_code=1,
        )
    )
    assert out == "budget_exhausted"


def test_no_progress_failsafe_trips_when_tracker_marked():
    """Layer-3 no-progress failsafe must produce the canonical label
    so an operator knows the run wasn't just slow — it was bleeding
    budget without producing patches."""
    out = _infer_hitl_trigger(
        _state(loop_counter={
            "progress_tracker": {
                "budget_at_last_progress": 10.0,
                "tripped": True,
            },
        })
    )
    assert out == "no_progress_failsafe"


def test_security_fix_limit_with_attempts_label():
    """The label includes the attempt count so the operator sees how
    many rounds were burned before HITL."""
    out = _infer_hitl_trigger(
        _state(
            loop_counter={"security": 2},
            security_scan_config={"max_security_fix_attempts": 2},
        )
    )
    assert out == "security_fix_limit:2/2"


def test_security_fix_limit_respects_config_override():
    out = _infer_hitl_trigger(
        _state(
            loop_counter={"security": 5},
            security_scan_config={"max_security_fix_attempts": 5},
        )
    )
    assert out == "security_fix_limit:5/5"


def test_zero_patch_loop_label_includes_count():
    out = _infer_hitl_trigger(
        _state(loop_counter={"consecutive_zero_patch_rounds": 3})
    )
    assert out == "zero_patch_loop:3"


def test_persistent_build_failure_when_nothing_more_specific():
    """exit_code != 0 with no other signal — last branch."""
    out = _infer_hitl_trigger(_state(exit_code=1))
    assert out == "persistent_build_failure"


def test_specific_security_label_wins_over_persistent_build_failure():
    """Regression test for the 2026-06-25 incident: with exit_code=0
    (semgrep itself succeeded) and security attempts at the cap, the
    label MUST be ``security_fix_limit``, not ``unknown`` or
    ``persistent_build_failure``."""
    out = _infer_hitl_trigger(
        _state(
            exit_code=0,
            loop_counter={"security": 2},
            security_scan_config={"max_security_fix_attempts": 2},
        )
    )
    assert out == "security_fix_limit:2/2"


def test_traceability_block_wins_over_persistent_build_failure():
    """Phase 7 BUG #6 regression: when installation_doc_node sets
    traceability_blocked + exit_code=1, the trigger MUST be
    ``traceability_block``, not ``persistent_build_failure`` — the
    HITL UX needs to route to coverage-gap advice, not
    open-failing-files advice."""
    out = _infer_hitl_trigger(
        _state(
            exit_code=1,
            node_state={"traceability_blocked": True},
        )
    )
    assert out == "traceability_block"


def test_traceability_block_when_combined_with_other_signals():
    """If traceability AND other signals coexist, traceability wins —
    it's the most specific reason the run is at HITL."""
    out = _infer_hitl_trigger(
        _state(
            exit_code=1,
            node_state={"traceability_blocked": True},
            loop_counter={"total_repairs": 99},
        )
    )
    assert out == "traceability_block"


# ---------------------------------------------------------------------------
# A build that keeps failing. Session finsearch-156032347 mislabelled 6 of 10
# stops, because the label was worked out from its own copy of the router's
# conditions, and the post-mortem then learned from the wrong cause. Both ask
# ``repair_control.decide`` now; these hold them together.
# ---------------------------------------------------------------------------


def test_build_command_blocked_wins_over_persistent_build_failure():
    out = _infer_hitl_trigger(
        _state(
            exit_code=1,
            node_state={
                "build_command_blocked": True,
                "build_command_blocked_rule": "cd_not_allowed",
            },
        )
    )
    assert out == "build_command_blocked:cd_not_allowed"


def test_build_command_blocked_without_rule_still_labeled():
    out = _infer_hitl_trigger(
        _state(exit_code=1, node_state={"build_command_blocked": True})
    )
    assert out == "build_command_blocked"


def _stopped_at(errors, outcome, rounds=5, **loop) -> dict:
    """The state after that many repair rounds on one failing build."""
    state = _state(exit_code=1, compiler_errors=errors, loop_counter=dict(loop))
    state["loop_counter"]["total_repairs"] = rounds
    for _ in range(rounds):
        history = graph._repair_history(state)
        state["loop_counter"][rc.KEY] = rc.record(history, outcome)
    return state


PIP = {"file": "<sandbox>", "line": 0, "severity": "error",
       "error_code": "MISSING_DEP", "missing_symbol": "pip", "message": "pip"}
TYPE = {"file": "a.ts", "line": 3, "severity": "error",
        "error_code": "TS2769", "message": "no overload"}


@pytest.mark.parametrize("errors, outcome, rounds, loop, label", [
    ([TYPE], rc.LANDED, 5, {}, "no_progress_repairs:5/5"),
    ([TYPE], rc.UNLANDED, 5, {}, "no_progress_repairs:5/5"),
    ([TYPE], rc.UNLANDED, 5,
     {"replace_block_misses_per_file": {"b.py": 4, "a.py": 3, "c.py": 5}},
     "replace_block_stuck:a.py+2"),
    ([PIP], rc.AUTOFIX, 5, {}, "same_missing_dep:pip"),
    # Something else may fail because of it.
    ([PIP, TYPE], rc.LANDED, 5, {}, "same_missing_dep:pip"),
    ([TYPE], rc.OUTSIDE, 2, {}, "all_allowlist_rejected:2"),
])
def test_the_label_is_the_reason_the_router_stopped(
    errors, outcome, rounds, loop, label,
):
    stopped = _stopped_at(errors, outcome, rounds, **loop)
    assert graph.route_after_compiler(stopped) == "human_intervention_node"
    assert _infer_hitl_trigger(stopped) == label
    # One round earlier neither says so.
    before = _stopped_at(errors, outcome, rounds - 1, **loop)
    assert graph.route_after_compiler(before) == "repair_node"
    assert _infer_hitl_trigger(before) == "persistent_build_failure"


def test_a_build_a_security_fix_broke_is_named_for_the_build():
    """The fixes are at their limit, but the build is what nobody mended."""
    state = _stopped_at([TYPE], rc.LANDED, security=2)
    assert _infer_hitl_trigger(state) == "no_progress_repairs:5/5"
    assert _infer_hitl_trigger(
        _state(exit_code=1, loop_counter={"security": 2})
    ) == "security_fix_limit:2/2"


def test_counters_of_the_patching_node_do_not_stop_repair():
    """cec4d124: two empty rounds from before a green build ended the run at
    the next ordinary failure."""
    state = _state(exit_code=1, compiler_errors=[TYPE], loop_counter={
        "consecutive_zero_patch_rounds": 4, "total_repairs": 40})
    assert graph.route_after_compiler(state) == "repair_node"


def test_a_silent_model_and_a_refused_call_keep_their_names():
    """Both were reported as a failed build, or as a spent budget."""
    assert _infer_hitl_trigger(_state(
        exit_code=1, node_state={"llm_silent": True})) == "llm_silent"
    assert _infer_hitl_trigger(_state(exit_code=1, node_state={
        "budget_exhausted": True, "hitl_trigger": "budget_preflight"})) == "budget_preflight"
