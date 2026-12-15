"""A headless run is not a developer, and has no menu to read.

lumina 01a23d2a logged "Developer chose to abandon" and printed the full menu
for a run nobody was watching. The same path held a worse defect: a headless
run out of budget chose "abandon", the confirmation was answered "no" with
nobody to ask, and it chose "abandon" again, forever.
"""
from __future__ import annotations

import logging

import pytest

from harness import cli, graph


class _Looping(BaseException):
    """Not an Exception: nothing in the gate may swallow it."""


@pytest.fixture
def headless(monkeypatch):
    monkeypatch.setenv("HARNESS_AUTO_APPROVE", "true")
    calls = {"n": 0}
    real = cli.logger.warning

    def _warning(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] > 20:
            raise _Looping
        real(*args, **kwargs)

    monkeypatch.setattr(cli.logger, "warning", _warning)


def _state(tmp_path, trigger, **node_state):
    return {
        "node_state": {"hitl_trigger": trigger, **node_state},
        "loop_counter": {},
        "workspace_path": str(tmp_path),
        "budget_remaining_usd": 0.0,
        "exit_code": 1,
        "compiler_errors": [
            {"file": "app/x.py", "line": 3, "message": "assert False"}],
        "modified_files": ["app/x.py"],
    }


@pytest.mark.parametrize("trigger", ["budget_exhausted", "budget_preflight"])
class TestOutOfBudget:
    def test_it_stops_and_keeps_the_work(
        self, tmp_path, headless, monkeypatch, trigger,
    ):
        rollbacks: list = []
        monkeypatch.setattr(cli, "_attempt_git_rollback", rollbacks.append)

        out = cli.hitl_menu_loop(_state(tmp_path, trigger))

        ns = out["node_state"]
        assert ns["budget_terminated"] is True
        assert ns["hitl_suspend"] is True
        assert not ns.get("hitl_abandon")
        assert rollbacks == []
        assert graph.route_after_hitl(out) == "__end__"


class TestWhatAHeadlessRunWrites:
    def test_no_menu_on_stdout_and_the_diagnosis_in_the_log(
        self, tmp_path, headless, capsys, caplog,
    ):
        with caplog.at_level(logging.INFO):
            cli.hitl_menu_loop(_state(
                tmp_path, "repair_loop_limit",
                hitl_escalation_summary="the same assertion for six rounds",
            ))

        out = capsys.readouterr().out
        assert "Options:" not in out and "HUMAN-IN-THE-LOOP" not in out
        assert "reached with nobody to ask" in caplog.text
        assert "the same assertion for six rounds" in caplog.text
        assert "app/x.py:3" in caplog.text
        assert "Developer" not in caplog.text
        assert "Auto-resume. A fresh repair episode begins" in caplog.text

    def test_a_spent_cap_keeps_the_work(
        self, tmp_path, headless, capsys,
    ):
        state = _state(tmp_path, "repair_loop_limit")
        state["session_id"] = "sess-1"
        state["hitl_auto_resume_cap"] = 1
        state["loop_counter"] = {"hitl_auto_resumes_taken": 1}
        state["hitl_park_blocker_on_cap"] = False

        out = cli.hitl_menu_loop(state)

        ns = out["node_state"]
        assert ns["hitl_suspend"] is True
        assert ns["suspended_from"] == "hitl_menu"
        assert not ns.get("hitl_abandon")
        assert not ns.get("budget_terminated")
        err = capsys.readouterr().err
        assert "nothing is rolled back" in err
        assert "teane resume --session-id sess-1" in err

    def test_the_router_does_not_credit_a_developer(
        self, tmp_path, headless, caplog,
    ):
        state = _state(tmp_path, "repair_loop_limit")
        state["hitl_auto_resume_cap"] = 1
        state["loop_counter"] = {"hitl_auto_resumes_taken": 1}
        state["hitl_park_blocker_on_cap"] = False
        out = cli.hitl_menu_loop(state)

        with caplog.at_level(logging.INFO):
            assert graph.route_after_hitl(out) == "__end__"

        assert "run stopped (repair_loop_limit)" in caplog.text
        assert "Developer" not in caplog.text

    def test_a_developer_who_abandons_is_still_named(self, caplog):
        with caplog.at_level(logging.INFO):
            graph.route_after_hitl({"node_state": {"hitl_abandon": True}})
        assert "Developer chose to abandon" in caplog.text


class TestAnInteractiveRun:
    def test_still_gets_the_menu(self, tmp_path, monkeypatch, capsys):
        import harness.hitl as hitl

        class _Channel:
            def prompt(self, *args, **kwargs):
                return "s"

        monkeypatch.setattr(cli, "_gatekeeper_auto_approves", lambda *a: False)
        monkeypatch.setattr(cli, "_hitl_gate_enabled", lambda name: True)
        monkeypatch.setattr(hitl, "get_channel", _Channel)

        cli.hitl_menu_loop(_state(tmp_path, "repair_loop_limit"))

        out = capsys.readouterr().out
        assert "HUMAN-IN-THE-LOOP" in out and "Options:" in out


class TestResumeAfterACapStop:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("flags", [
        {"hitl_suspend": True, "suspended_from": "hitl_menu"},
        # A checkpoint written when the cap stop still abandoned.
        {"hitl_abandon": True},
    ])
    async def test_it_re_enters_with_the_stuck_trackers_cleared(self, flags):
        updates: list = []

        class _Snapshot:
            next = ()
            values = {
                "node_state": {"hitl_auto_resume_cap_hit": True, **flags},
                "loop_counter": {"replace_block_misses_per_file": {"a.py": 3}},
            }

        class _Graph:
            async def aget_state(self, config):
                return _Snapshot()

            async def aupdate_state(self, config, update, **kwargs):
                updates.append((update, kwargs.get("as_node")))

        await graph._rewind_suspended_checkpoint(_Graph(), {})

        update, as_node = updates[-1]
        assert as_node == "human_intervention_node"
        assert update["node_state"]["hitl_suspend"] is False
        assert not update["node_state"].get("hitl_abandon")
        assert "hitl_auto_resume_cap_hit" not in update["node_state"]
        assert update["loop_counter"]["replace_block_misses_per_file"] == {}


class TestResumeForgetsHowTheLastRunEnded:
    @pytest.mark.asyncio
    async def test_the_flags_are_cleared(self):
        updates: list = []

        class _Snapshot:
            next = ()
            values = {
                "node_state": {
                    "hitl_suspend": True, "suspended_from": "hitl_menu",
                    "budget_terminated": True,
                    "hitl_terminated_reason": "budget_exhausted",
                },
                "loop_counter": {},
            }

        class _Graph:
            async def aget_state(self, config):
                return _Snapshot()

            async def aupdate_state(self, config, update, **kwargs):
                updates.append(update)

        await graph._rewind_suspended_checkpoint(_Graph(), {})

        node_state = updates[-1]["node_state"]
        assert "budget_terminated" not in node_state
        assert "hitl_terminated_reason" not in node_state
