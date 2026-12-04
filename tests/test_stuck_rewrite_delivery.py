"""The REWRITE_FILE recovery round actually reaches the model.

lumina 01a23d2a armed it six times and delivered it none: ``repair_node`` put
the signal in ``node_state``, and ``compiler_node`` replaced ``node_state``
before the router read it. These run the real nodes and router through a
compiled graph, which is where that happened.
"""

from __future__ import annotations

import pytest
from langgraph.graph import END, START, StateGraph

from harness import graph
from harness.diagnostics_gate import diagnostics_node
from harness.gateway import LLMResponse, TokenUsage

TARGET = "app/service.py"

# A search block that cannot match, so the file's third miss lands.
MISSING_SEARCH = (
    "<<<REPLACE_BLOCK>>>\n"
    f"file: {TARGET}\n"
    "search:this line is not in the file\n"
    "replace:replacement\n"
    "<<<END_REPLACE_BLOCK>>>\n"
)


class _Result:
    exit_code = 1
    raw_output = full_output = "pytest output"
    elapsed_seconds = 0.01
    timed_out = log_truncated = False

    class _Diag:
        def to_dict(self):
            return {
                "file": "tests/test_service.py", "line": 1, "column": 0,
                "severity": "error", "error_code": "AssertionError",
                "message": "assert False", "semantic_context": "",
                "pytest_nodeid": "tests/test_service.py::test_x",
            }

    diagnostics = [_Diag()]


class _Gateway:
    class config:
        repair_fallback = ""
        planning_fallback = ""

    def __init__(self):
        self.prompts: list[str] = []

    async def dispatch(self, *, messages, role, budget_remaining_usd, **kwargs):
        self.prompts.append("\n".join(str(m.get("content", "")) for m in messages))
        return LLMResponse(
            content=MISSING_SEARCH, usage=TokenUsage(), model="stub",
        ), budget_remaining_usd

    def aggregate_tokens(self, tracker, usage, role=None):
        return tracker or {}


@pytest.fixture
def harness(monkeypatch):
    import harness.sandbox as sandbox_mod

    class _Executor:
        def __init__(self, **kwargs):
            pass

        async def run(self, command):
            return _Result()

    monkeypatch.setattr(sandbox_mod, "SandboxExecutor", _Executor)
    gateway = _Gateway()
    graph.set_gateway(gateway)
    yield gateway
    graph.set_gateway(None)


def _loop(gateway, rounds):
    """repair → diagnostics → compiler → router, as the real graph wires it.

    ``rounds`` collects the prompts each repair round sent."""
    async def repair(state: graph.AgentState):
        before = len(gateway.prompts)
        out = await graph.repair_node(state)
        rounds.append(gateway.prompts[before:])
        return out

    g = StateGraph(graph.AgentState)
    g.add_node("repair_node", repair)
    g.add_node("diagnostics_node", diagnostics_node)
    g.add_node("compiler_node", graph.compiler_node)
    g.add_edge(START, "repair_node")
    g.add_edge("repair_node", "diagnostics_node")
    g.add_conditional_edges(
        "diagnostics_node", graph.route_after_diagnostics,
        {"repair_node": "repair_node", "compiler_node": "compiler_node"},
    )
    g.add_conditional_edges(
        "compiler_node", graph.route_after_compiler,
        {
            "repair_node": "repair_node",
            "human_intervention_node": END,
            "security_scan_node": END,
            "test_generation_node": END,
        },
    )
    return g.compile()


def _state(tmp_path):
    (tmp_path / "app").mkdir(exist_ok=True)
    (tmp_path / TARGET).write_text("def value():\n    return 1\n")
    return _state_without_files(tmp_path)


def _state_without_files(tmp_path):
    return {
        "workspace_path": str(tmp_path),
        "build_command": "pytest -q",
        "allow_network": False,
        "sandbox_config": {"docker_image": "python:3.14-slim"},
        "messages": [],
        "modified_files": [],
        "compiler_errors": [dict(_Result._Diag().to_dict())],
        "loop_counter": {"replace_block_misses_per_file": {TARGET: 2}},
        "budget_remaining_usd": 5.0,
        "node_state": {},
        "run_prod_import_smoke_check": False,
        "run_link_check": False,
        "run_route_check": False,
        "compiler_config": {"client_build_check": False},
    }


async def _run(gateway, state):
    rounds: list[list[str]] = []
    final = await _loop(gateway, rounds).ainvoke(state, {"recursion_limit": 40})
    return final, rounds


def _has_mandate(prompts):
    headline = graph._format_stuck_rewrite_mandate(
        [TARGET], "/nowhere").strip().splitlines()[0]
    return any(headline in p for p in prompts)


class TestRecoveryIsDelivered:
    @pytest.mark.asyncio
    async def test_through_a_sandbox_compile(self, tmp_path, harness):
        final, rounds = await _run(harness, _state(tmp_path))
        # Armed, delivered once, then HITL.
        assert [_has_mandate(r) for r in rounds] == [False, True]
        assert final["stuck_rewrite_signal_paths"] == []

    @pytest.mark.asyncio
    async def test_through_a_static_preflight_short_circuit(
        self, tmp_path, harness,
    ):
        # The path that erased it: a certain finding returns before the sandbox.
        state = _state(tmp_path)
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests" / "test_u.py").write_text(
            "def test_y():\n    assert missing_name\n")
        _final, rounds = await _run(harness, state)
        assert [_has_mandate(r) for r in rounds] == [False, True]


class TestSignalLifetime:
    @pytest.mark.asyncio
    async def test_a_green_build_clears_it(self, tmp_path, harness, monkeypatch):
        import harness.sandbox as sandbox_mod

        class _Green:
            exit_code = 0
            raw_output = full_output = "ok"
            elapsed_seconds = 0.01
            timed_out = log_truncated = False
            diagnostics: list = []

        class _Executor:
            def __init__(self, **kwargs):
                pass

            async def run(self, command):
                return _Green()

        monkeypatch.setattr(sandbox_mod, "SandboxExecutor", _Executor)
        out = await graph.compiler_node({
            **_state(tmp_path),
            "loop_counter": {
                "replace_block_misses_per_file": {TARGET: 3},
                "stuck_rewrite_recovery_attempted": [TARGET],
            },
            "stuck_rewrite_signal_paths": [TARGET],
        })
        assert out["exit_code"] == 0
        # All three together, so the file can still earn a recovery round.
        assert out["stuck_rewrite_signal_paths"] == []
        assert out["loop_counter"]["replace_block_misses_per_file"] == {}
        assert out["loop_counter"]["stuck_rewrite_recovery_attempted"] == []

    @pytest.mark.asyncio
    async def test_a_round_that_never_reaches_the_model_keeps_it(
        self, tmp_path, harness,
    ):
        # Deterministic autofix resolves everything: no prompt was sent, so the
        # recovery round is still owed.
        (tmp_path / "app.py").write_text("app.run(debug=True)\n")
        out = await graph.repair_node({
            "workspace_path": str(tmp_path),
            "compiler_errors": [{
                "file": str(tmp_path / "app.py"), "line": 1, "column": 0,
                "severity": "error", "error_code": "BANDIT:B201",
                "message": "[SECURITY HIGH] bandit/B201: Flask debug=True",
                "semantic_context": "",
            }],
            "stuck_rewrite_signal_paths": ["app.py"],
            "loop_counter": {}, "messages": [], "modified_files": [],
            "budget_remaining_usd": 1.0,
        })
        assert harness.prompts == []
        assert "stuck_rewrite_signal_paths" not in out
