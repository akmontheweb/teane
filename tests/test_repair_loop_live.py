"""One whole repair episode through the real nodes, as the graph wires them.

``tests/test_repair_control.py`` covers the decision. These cover that it is
asked with the right history and that its answer reaches the model: a recovery
round was once decided six times and delivered none, because it travelled in a
part of the state the next node replaced (lumina 01a23d2a).
"""

from __future__ import annotations

import json

import pytest
from langgraph.graph import END, START, StateGraph

from harness import graph, repair_control, repair_opinion
from harness.diagnostics_gate import diagnostics_node
from harness.gateway import LLMResponse, NodeRole, TokenUsage

TARGET = "app/service.py"

# A search block that cannot match, so every round adds a miss.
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


OPINION = {
    "real_blocker": "app/service.py returns 1 where the test wants 2",
    "recommendation": "app/service.py line 2: return 2",
}


class _Gateway:
    class config:
        repair_primary = "p:plain"
        repair_mode = "non_thinking"
        repair_fallback = "p:thinking"
        repair_fallback_mode = "thinking"
        planning_fallback = ""

    def __init__(self):
        self.prompts: list[str] = []
        self.models: list = []
        self.models_by_round: list[list] = []
        self.opinions: list[str] = []
        self.answer = MISSING_SEARCH

    async def dispatch(self, *, messages, role, budget_remaining_usd, **kwargs):
        text = "\n".join(str(m.get("content", "")) for m in messages)
        if repair_opinion._ROLE in text:
            self.opinions.append(text)
            content = json.dumps(OPINION)
        elif role is not NodeRole.REPAIR:
            content = ""
        else:
            self.prompts.append(text)
            self.models.append(kwargs.get("model_override"))
            content = self.answer
        return LLMResponse(
            content=content, usage=TokenUsage(), model="stub",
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
        asked = len(gateway.models)
        out = await graph.repair_node(state)
        rounds.append(gateway.prompts[before:])
        gateway.models_by_round.append(gateway.models[asked:])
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
        "loop_counter": {},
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


ADVICE = repair_opinion.as_advice(OPINION).strip().splitlines()[0]


@pytest.mark.parametrize("preflight", [False, True])
@pytest.mark.asyncio
async def test_edits_that_never_fit_are_met_with_every_step_once(
    tmp_path, harness, preflight,
):
    """Ordinary twice, then the file whole and thinking, then a stop. Also where
    a certain finding ends the build before the sandbox is started."""
    state = _state(tmp_path)
    if preflight:
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests" / "test_u.py").write_text(
            "def test_y():\n    assert missing_name\n")
    final, rounds = await _run(harness, state)
    # Five flat rebuilds. The finding is a new failure, so its episode starts
    # a round later than the one the state began with.
    assert len(rounds) == 5 + preflight
    asked_whole = [_has_mandate(r) for r in rounds]
    assert asked_whole.count(True) == 1 and asked_whole[2]
    assert [("p:thinking" in m) for m in harness.models_by_round] == (
        [False, False] + [True] * (len(rounds) - 2))
    # From the first rebuild that changed nothing, each round has an opinion
    # about that failure, and is shown it as advice.
    assert len(harness.opinions) == 4
    assert [any(ADVICE in p for p in r) for r in rounds] == (
        [False] * (1 + preflight) + [True] * 4)
    trigger = graph._infer_hitl_trigger(final)
    assert trigger == f"replace_block_stuck:{TARGET}"
    assert graph.route_after_compiler(final) == "human_intervention_node"


@pytest.mark.asyncio
async def test_a_green_build_ends_the_episode(tmp_path, harness, monkeypatch):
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
    history = repair_control.observe(None, ["x"], 1)
    out = await graph.compiler_node({
        **_state(tmp_path),
        "loop_counter": {
            "replace_block_misses_per_file": {TARGET: 3},
            repair_control.KEY: {**history, "stalled": 4},
            repair_control.CYCLES_KEY: {TARGET: 3},
        },
    })
    assert out["exit_code"] == 0
    assert repair_control.KEY not in out["loop_counter"]
    assert repair_control.CYCLES_KEY not in out["loop_counter"]
    assert out["loop_counter"]["replace_block_misses_per_file"] == {}


@pytest.mark.asyncio
async def test_a_fix_that_needs_no_model_is_not_a_refusal(tmp_path, harness):
    (tmp_path / "app.py").write_text("app.run(debug=True)\n")
    out = await graph.repair_node({
        "workspace_path": str(tmp_path),
        "compiler_errors": [{
            "file": str(tmp_path / "app.py"), "line": 1, "column": 0,
            "severity": "error", "error_code": "BANDIT:B201",
            "message": "[SECURITY HIGH] bandit/B201: Flask debug=True",
            "semantic_context": "",
        }],
        "loop_counter": {}, "messages": [], "modified_files": [],
        "budget_remaining_usd": 1.0,
    })
    assert harness.prompts == [] and harness.opinions == []
    history = out["loop_counter"][repair_control.KEY]
    assert history["unlanded"] == 0
    assert (history["pending"], history["pending_free"]) == (1, 1)


@pytest.mark.asyncio
async def test_a_deterministic_fix_counts_though_the_models_edits_did_not_fit(
    tmp_path, harness,
):
    """Two such rounds with edits outside the layout stopped a run that the
    deterministic fixes were still moving."""
    state = _state(tmp_path)
    (tmp_path / "app.py").write_text("app.run(debug=True)\n")
    state["compiler_errors"].append({
        "file": str(tmp_path / "app.py"), "line": 1, "column": 0,
        "severity": "error", "error_code": "BANDIT:B201",
        "message": "[SECURITY HIGH] bandit/B201: Flask debug=True",
        "semantic_context": "",
    })
    out = await graph.repair_node(state)
    assert harness.prompts and "debug=True" not in (
        tmp_path / "app.py").read_text()
    assert out["loop_counter"][repair_control.KEY]["unlanded"] == 0
