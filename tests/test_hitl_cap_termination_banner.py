"""Tests for the loud termination banner + per-trigger frequency
tracking when the HITL auto-resume cap is exhausted in headless mode.

Before this fix (finsearch session 5f65a887, 2026-07-09), the cap-hit
path emitted a single WARNING line buried in verbose output. The
operator had to reconstruct "why did the process exit" from log
archaeology. This banner surfaces the exit reason with a visually
distinct stderr block, the trigger that finally exhausted the cap,
the frequency of each auto-resumed trigger this session, and copy-
pasteable recovery hints.
"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stderr
from typing import Any

import pytest

from harness import cli


def _minimal_state(*,
                   trigger: str = "zero_patch_loop",
                   resumes_taken: int = 3,
                   cap: int = 3,
                   per_trigger: dict[str, int] | None = None,
                   session_id: str = "test-sess-abcd1234",
                   total_repairs: int = 8,
                   budget_left: float = 4.20) -> dict[str, Any]:
    lc: dict[str, Any] = {
        "hitl_auto_resumes_taken": resumes_taken,
        "total_repairs": total_repairs,
    }
    if per_trigger is not None:
        lc["hitl_auto_resumes_per_trigger"] = dict(per_trigger)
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


class TestCapHitBannerAndState:
    def test_banner_printed_to_stderr(self, monkeypatch, capsys):
        _force_headless(monkeypatch)
        state = _minimal_state(
            trigger="zero_patch_loop",
            resumes_taken=3, cap=3,
            per_trigger={
                "zero_patch_loop": 2,
                "persistent_build_failure": 1,
            },
        )
        buf = io.StringIO()
        with redirect_stderr(buf):
            result = cli.hitl_menu_loop(state)
        stderr = buf.getvalue()
        # Banner is visually distinct.
        assert "=" * 78 in stderr
        assert "TERMINATED" in stderr
        # Fix 1 (2026-07-10) split the "N/N exhausted" header into a
        # dedicated "Cap tripped:" line so the banner can distinguish
        # session-cap trips from per-trigger-cap trips.
        assert "HITL auto-resume cap exhausted" in stderr
        assert "Cap tripped:" in stderr
        assert "session cap 3/3" in stderr
        # Trigger context.
        assert "zero_patch_loop" in stderr
        assert "persistent_build_failure" in stderr
        # Session + numbers.
        assert "test-sess-abcd1234" in stderr
        assert "$4.20" in stderr or "4.2" in stderr
        # Recovery hints.
        assert "Recovery options" in stderr
        assert "--hitl-repair" in stderr
        assert "auto_resume_cap" in stderr
        # State reflects a suspend: the work is kept.
        ns = result.get("node_state", {})
        assert ns.get("hitl_auto_resume_cap_hit") is True
        assert ns.get("hitl_suspend") is True
        assert not ns.get("hitl_abandon")
        assert ns.get("hitl_active") is False

    def test_banner_survives_missing_per_trigger(self, monkeypatch):
        """Legacy states with no per-trigger dict still get a sane
        banner ("no per-trigger accounting recorded") — no KeyError."""
        _force_headless(monkeypatch)
        state = _minimal_state(
            trigger="persistent_build_failure",
            resumes_taken=3, cap=3,
            per_trigger=None,
        )
        buf = io.StringIO()
        with redirect_stderr(buf):
            result = cli.hitl_menu_loop(state)
        stderr = buf.getvalue()
        assert "TERMINATED" in stderr
        assert "no per-trigger accounting recorded" in stderr
        assert result["node_state"]["hitl_auto_resume_cap_hit"] is True


class TestPerTriggerFrequency:
    def test_auto_resume_increments_per_trigger_counter(self, monkeypatch):
        _force_headless(monkeypatch)
        state = _minimal_state(
            trigger="zero_patch_loop",
            resumes_taken=0, cap=3,
            per_trigger=None,
        )
        result = cli.hitl_menu_loop(state)
        lc = result["loop_counter"]
        assert lc.get("hitl_auto_resumes_taken") == 1
        per_trig = lc.get("hitl_auto_resumes_per_trigger", {})
        assert per_trig.get("zero_patch_loop") == 1

    def test_multiple_triggers_accumulate_independently(self, monkeypatch):
        _force_headless(monkeypatch)
        state = _minimal_state(
            trigger="persistent_build_failure",
            resumes_taken=1, cap=3,
            per_trigger={"zero_patch_loop": 1},
        )
        result = cli.hitl_menu_loop(state)
        per_trig = result["loop_counter"]["hitl_auto_resumes_per_trigger"]
        assert per_trig.get("zero_patch_loop") == 1
        assert per_trig.get("persistent_build_failure") == 1


class TestPerTriggerCap:
    """Fix 1 (2026-07-10): each trigger has its own auto-resume budget so
    one exhausted failure class can't monopolize the session pool
    (session 44c5e194: 1× test_gen + 2× zero_patch_loop = 3 session cap,
    leaving no slack for follow-on failures). The per-trigger cap
    defaults to the same value as the session cap so raising the
    session cap alone doesn't quietly re-open the monopoly hole."""

    def test_per_trigger_cap_trips_before_session_cap(self, monkeypatch):
        # Session cap raised to 10, per-trigger cap left at default 3.
        # Trigger A has already burned 3 — this call would be the 4th
        # for that trigger, so the per-trigger cap must trip and the
        # banner must name it (not "session cap").
        _force_headless(monkeypatch)
        state = _minimal_state(
            trigger="zero_patch_loop",
            resumes_taken=3, cap=10,
            per_trigger={"zero_patch_loop": 3},
        )
        state["hitl_auto_resume_cap_per_trigger"] = 3
        buf = io.StringIO()
        with redirect_stderr(buf):
            result = cli.hitl_menu_loop(state)
        stderr = buf.getvalue()
        assert "TERMINATED" in stderr
        assert "per-trigger cap 3/3 for 'zero_patch_loop'" in stderr
        # And "session cap 3/10" is NOT what tripped — session still had slack.
        assert "session cap 3/10" not in stderr
        # State reflects the abandon.
        assert result["node_state"]["hitl_auto_resume_cap_hit"] is True

    def test_count_suffixed_trigger_accumulates_by_class(self, monkeypatch):
        # Regression: labels like ``security_fix_limit:8/2`` embed a
        # per-round counter. Accounting must key on the CLASS
        # (``security_fix_limit``) so successive rounds accumulate, instead
        # of each ``:N/M`` label creating a fresh key that never trips the
        # sub-cap (the security HITL ping-pong bug).
        _force_headless(monkeypatch)
        state = _minimal_state(
            trigger="security_fix_limit:8/2",
            resumes_taken=1, cap=9,
            per_trigger={"security_fix_limit": 1},
        )
        result = cli.hitl_menu_loop(state)
        per_trig = result["loop_counter"]["hitl_auto_resumes_per_trigger"]
        assert per_trig.get("security_fix_limit") == 2
        # The raw counted label must NOT leak in as its own key.
        assert "security_fix_limit:8/2" not in per_trig

    def test_security_pingpong_trips_per_trigger_cap(self, monkeypatch):
        # The exact lumina-deploy failure: each security round's label
        # differs (:2/2, :3/2, ... :9/2) yet they must share one class
        # budget. With the class fix, the 4th security resume trips the
        # per-trigger cap (3) and terminates — instead of running to the
        # session cap (9) as it did before.
        _force_headless(monkeypatch)
        state = _minimal_state(
            trigger="security_fix_limit:9/2",
            resumes_taken=3, cap=10,
            per_trigger={"security_fix_limit": 3},
        )
        state["hitl_auto_resume_cap_per_trigger"] = 3
        buf = io.StringIO()
        with redirect_stderr(buf):
            result = cli.hitl_menu_loop(state)
        stderr = buf.getvalue()
        assert "TERMINATED" in stderr
        assert "per-trigger cap 3/3 for 'security_fix_limit'" in stderr
        assert result["node_state"]["hitl_auto_resume_cap_hit"] is True

    def test_session_cap_still_trips_when_it_hits_first(self, monkeypatch):
        # Session cap 3, per-trigger cap 10. Session cap trips first.
        _force_headless(monkeypatch)
        state = _minimal_state(
            trigger="zero_patch_loop",
            resumes_taken=3, cap=3,
            per_trigger={"zero_patch_loop": 2, "other_trigger": 1},
        )
        state["hitl_auto_resume_cap_per_trigger"] = 10
        buf = io.StringIO()
        with redirect_stderr(buf):
            cli.hitl_menu_loop(state)
        stderr = buf.getvalue()
        assert "TERMINATED" in stderr
        assert "session cap 3/3" in stderr
        # The per-trigger cap was NOT the thing that tripped.
        assert "per-trigger cap" not in stderr.split("Recovery options")[0]

    def test_session_cap_default_is_3x_per_trigger(self):
        # Class fix from finsearch session 156032347: previously the
        # module-level session cap and per-trigger cap were both 3, which
        # meant 3 distinct triggers each spending 1 auto-resume would
        # trip the session kill-switch before ANY trigger came near its
        # per-trigger cap. The session cap now defaults to 3× the
        # per-trigger cap so up to three distinct failure classes can
        # each exercise their full per-trigger slack before the session
        # kill-switch fires. Locks that ratio — a future change that
        # reverts them to equal defeats the point of having two caps.
        assert cli._HITL_AUTO_RESUME_CAP >= (
            3 * cli._HITL_AUTO_RESUME_CAP_PER_TRIGGER
        ), (
            "session cap must be at least 3× per-trigger cap so multi-"
            "trigger runs don't trip the session kill-switch before any "
            "single trigger reaches its own cap"
        )

    def test_multi_trigger_run_does_not_trip_session_cap_prematurely(
        self, monkeypatch
    ):
        # Simulates the finsearch 156032347 shape: 2× repair_loop_limit
        # + 1× test_generation_max_iterations previously terminated at
        # session cap 3/3. With the new default (session cap = 9), the
        # same shape must auto-resume rather than terminate.
        _force_headless(monkeypatch)
        state = _minimal_state(
            trigger="test_generation_max_iterations",
            resumes_taken=3,
            # Use the module default, not the test's explicit override.
            cap=cli._HITL_AUTO_RESUME_CAP,
            per_trigger={
                "repair_loop_limit": 2,
                "test_generation_max_iterations": 0,
            },
        )
        # Drop the per-session cap override so the resolver falls to
        # ``cli._HITL_AUTO_RESUME_CAP`` (the whole point of the test).
        del state["hitl_auto_resume_cap"]
        buf = io.StringIO()
        with redirect_stderr(buf):
            cli.hitl_menu_loop(state)
        stderr = buf.getvalue()
        assert "TERMINATED" not in stderr, (
            "session cap tripped prematurely on the finsearch multi-"
            "trigger shape — session cap default is too tight"
        )
        # And the auto-resume counter advanced (proving we took the
        # resume branch, not just skipped the check).
        assert (
            state["loop_counter"]["hitl_auto_resumes_taken"] == 4
        )

    def test_config_dot_key_flows_through_state(self, monkeypatch):
        # The banner promises `hitl.auto_resume_cap_per_trigger` as a
        # config lever. Set it on state["harness_config"] (which
        # create_initial_state populates from config.json) and confirm
        # the check picks it up rather than falling to the module
        # default of 3. Trigger has already been auto-resumed 5×;
        # config cap is 5; so 5 >= 5 trips the per-trigger cap.
        _force_headless(monkeypatch)
        state = _minimal_state(
            trigger="zero_patch_loop",
            resumes_taken=6, cap=10,
            per_trigger={"zero_patch_loop": 5},
        )
        state["harness_config"] = {
            "hitl": {"auto_resume_cap_per_trigger": 5}
        }
        buf = io.StringIO()
        with redirect_stderr(buf):
            cli.hitl_menu_loop(state)
        stderr = buf.getvalue()
        assert "per-trigger cap 5/5 for 'zero_patch_loop'" in stderr
