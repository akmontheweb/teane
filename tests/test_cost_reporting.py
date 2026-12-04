"""Cost lines report what was spent, not what a node remembered to record.

lumina 01a23d2a: repair calls cost $3.46; the per-stage line said $0.63 and
named neither planning nor judgment, and ``Repair #1 complete cost=$0.061``
sat beside a budget that had fallen $0.16.
"""

from __future__ import annotations

import json
import logging

import pytest

from harness import graph
from harness.gateway import LLMResponse, TokenUsage
from harness.metrics import aggregate_session


class _Gateway:
    """Keeps its own record of every call, as the real gateway does."""

    class config:
        repair_fallback = ""
        planning_fallback = ""
        stages = None
        hard_cap_usd = 0.0

    def __init__(self, session_tracker=None):
        self.session_tracker = session_tracker or {}

    def session_cost_summary(self):
        return json.loads(json.dumps(self.session_tracker))

    def spend(self, role, usd):
        t = self.session_tracker
        t["total_cost_usd"] = t.get("total_cost_usd", 0.0) + usd
        stage = t.setdefault("per_stage", {}).setdefault(
            role, {"cost_usd": 0.0, "calls": 0})
        stage["cost_usd"] += usd
        stage["calls"] += 1

    async def dispatch(self, *, messages, role, budget_remaining_usd, **kwargs):
        # A call no node records in state, then the repair call itself.
        self.spend("judgment", 0.10)
        self.spend("repair", 0.06)
        return LLMResponse(
            content="no edits", usage=TokenUsage(cost_usd=0.06), model="stub",
        ), budget_remaining_usd - 0.16

    def aggregate_tokens(self, tracker, usage, role=None):
        return tracker or {}


@pytest.fixture
def gateway():
    gw = _Gateway({
        "total_cost_usd": 0.5,
        "per_stage": {"planning": {"cost_usd": 0.5, "calls": 3}},
    })
    graph.set_gateway(gw)
    yield gw
    graph.set_gateway(None)


@pytest.mark.asyncio
async def test_a_repair_line_covers_the_whole_iteration(
    tmp_path, gateway, caplog,
):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "m.py").write_text("x = 1\n")
    with caplog.at_level(logging.INFO, logger="harness.graph"):
        await graph.repair_node({
            "workspace_path": str(tmp_path),
            "compiler_errors": [{
                "file": "app/m.py", "line": 1, "column": 0,
                "severity": "error", "error_code": "AssertionError",
                "message": "assert False", "semantic_context": "",
            }],
            "loop_counter": {}, "messages": [], "modified_files": [],
            "budget_remaining_usd": 2.0,
        })
    lines = [r.getMessage() for r in caplog.records]
    done = next(x for x in lines if "Repair #1 complete" in x)
    spent = gateway.session_tracker["total_cost_usd"] - 0.5
    assert f"cost=${spent:.6f}" in done
    stages = next(x for x in lines if "Per-stage spend" in x)
    assert "planning=$0.5000(3c)" in stages and "judgment=$" in stages
    assert f"total=${spent + 0.5:.4f}" in stages


def test_the_breakdown_survives_into_a_resumed_process(tmp_path):
    def _call(role, cost):
        return {
            "ts": "2026-12-03T10:00:00+00:00", "event": "llm_call",
            "role": role, "cost_usd": cost, "tokens_in": 10,
            "tokens_out": 5, "cached_tokens": 2,
        }

    (tmp_path / "s1.jsonl").write_text("".join(
        json.dumps(r) + "\n"
        for r in (_call("repair", 0.2), _call("repair", 0.3),
                  _call("planning", 0.5))))
    totals = aggregate_session("s1", str(tmp_path))
    assert totals.per_stage["repair"] == {
        "input_tokens": 20, "output_tokens": 10, "cached_tokens": 4,
        "cost_usd": pytest.approx(0.5), "calls": 2,
    }
    assert totals.per_stage["planning"]["calls"] == 1
    assert totals.to_jsonable()["per_stage"]["repair"]["calls"] == 2
