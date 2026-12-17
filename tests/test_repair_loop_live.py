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


# --- what a second review found -------------------------------------------------


@pytest.mark.asyncio
async def test_a_lock_that_keeps_failing_ends_the_run(
    tmp_path, harness, monkeypatch,
):
    """The lock is made before the build starts. Its failure kept the type
    checker's count, read as the type checker's findings, and repair went on
    for as long as there was money."""
    async def locked(state):
        return [{"file": "requirements.txt", "line": 0, "severity": "error",
                 "error_code": "DEPENDENCY_LOCK_FAILED", "message": "no match"}]

    monkeypatch.setattr(graph, "_prepare_build_files", locked)
    state = _state(tmp_path)
    for built in range(1, 12):
        # The type checker had found something in the last edits.
        state["loop_counter"]["diagnostics_rounds_since_compile"] = 1
        state = {**state, **await graph.compiler_node(state)}
        assert state["loop_counter"]["diagnostics_rounds_since_compile"] == 0
        if graph.route_after_compiler(state) == "human_intervention_node":
            break
        state["loop_counter"][repair_control.KEY] = repair_control.record(
            graph._repair_history(state), repair_control.LANDED)
    assert built == 6
    assert graph._infer_hitl_trigger(state) == "no_progress_repairs:5/5"


def _failing(line=12, message="assert 3 == 2", file="tests/test_a.py"):
    return {"exit_code": 1, "loop_counter": {}, "compiler_errors": [{
        "file": file, "line": line, "severity": "error",
        "error_code": "AssertionError", "message": message,
        "pytest_nodeid": "tests/test_a.py::test_x"}],
        "node_state": {"pytest_failing_nodeids": ["tests/test_a.py::test_x"]}}


def test_an_assertion_that_gets_another_wrong_value_is_the_same_failure():
    same = graph._failure_identity(_failing())
    assert graph._failure_identity(_failing(message="assert 4 == 2")) == same
    # The next assertion of the same test means the first one holds now.
    assert graph._failure_identity(_failing(line=15)) != same


def test_an_error_in_the_code_is_the_same_wherever_the_edits_moved_it():
    same = graph._failure_identity(_failing(file="app/a.py"))
    assert graph._failure_identity(
        _failing(file="app/a.py", line=40, message="assert 7 == 2")) == same
    assert graph._failure_identity(
        _failing(file="app/a.py", message="no such table")) != same


def test_only_a_file_the_last_round_put_back_is_going_round():
    counts = {repair_control.CYCLES_KEY: {"a.py": 3, "b.py": 2}}
    assert graph._cycling_files({**counts, "files_reverted_last": ["a.py"]}) == [
        "a.py"]
    assert graph._cycling_files({**counts, "files_reverted_last": []}) == []


@pytest.mark.parametrize("touched, misses", [(False, {}), (True, {TARGET: 4})])
@pytest.mark.asyncio
async def test_a_stuck_file_the_model_moved_on_from_is_let_go(
    tmp_path, harness, touched, misses,
):
    """Kept, it had every later round of a repair that was converging think,
    and gave its name to a stop it had no part in."""
    state = _state(tmp_path)
    history = repair_control.record(
        graph._repair_history(state), repair_control.UNLANDED,
        rewrite=[TARGET], missing=[TARGET])
    state["loop_counter"] = {
        "replace_block_misses_per_file": {TARGET: 3},
        repair_control.KEY: history,
    }
    harness.answer = (
        "<<<CREATE_FILE>>>\nfile: app/other.py\ncontent:\nx = 2\n"
        "<<<END_CREATE_FILE>>>\n"
        + (MISSING_SEARCH if touched else ""))
    out = await graph.repair_node(state)
    assert (tmp_path / "app" / "other.py").read_text().strip() == "x = 2"
    assert out["loop_counter"]["replace_block_misses_per_file"] == misses


@pytest.mark.parametrize("stalled, rounds, goes_to", [
    (0, 2, "repair_node"), (0, 3, "compiler_node"),
    (1, 1, "repair_node"), (1, 2, "compiler_node"),
])
def test_a_build_that_does_not_move_gets_one_round_for_the_type_checker(
    stalled, rounds, goes_to,
):
    assert graph.route_after_diagnostics({
        "node_state": {"diagnostics": {"status": "ok", "new": 2}},
        "loop_counter": {"diagnostics_rounds_since_compile": rounds,
                         repair_control.KEY: {"stalled": stalled}},
        "budget_remaining_usd": 1.0, "diagnostics_config": {"max_rounds": 2},
    }) == goes_to


def test_the_stop_summary_is_told_what_repair_counted():
    state = _failing()
    state["loop_counter"] = {
        repair_control.KEY: {"stalled": 5, "unlanded": 3}}
    prompt = graph._build_hitl_escalation_summary_prompt(
        state, "no_progress_repairs:5/5")
    assert "Rebuilds in a row without progress: 5" in prompt
    assert "Repair rounds in a row that changed no file: 3" in prompt


def test_fan_out_engages_once_per_rebuild():
    from harness.speculative import SpeculativeConfig, repair_fanout_should_engage

    cfg = SpeculativeConfig.normalize(
        {"repair_fanout": True, "repair_fanout_after_rounds": 2})
    assert [repair_fanout_should_engage(
        cfg, {repair_control.KEY: {"stalled": 2, "pending": n}})
        for n in (1, 2, 3)] == [True, False, False]


def _build(failing_tests, fault=""):
    """What compiler_node reports: one diagnostic per file and error type,
    and every failing test by name."""
    if fault:
        errors = [{"file": "app/a.py", "line": 1, "severity": "error",
                   "error_code": "PROD_IMPORT_SMOKE", "message": fault}]
    else:
        errors = [{"file": "tests/test_a.py", "line": 10 * failing_tests[0],
                   "severity": "error", "error_code": "AssertionError",
                   "message": "assert 1 == 2",
                   "pytest_nodeid": f"tests/test_a.py::t{failing_tests[0]}"}]
    return {"exit_code": 1, "compiler_errors": errors, "node_state": {
        "pytest_failing_nodeids": [
            f"tests/test_a.py::t{i}" for i in failing_tests if not fault]}}


def test_one_file_of_tests_hidden_by_a_fault_is_still_converging():
    loop: dict = {}
    builds = [_build(range(9)), _build([], fault="cannot import name x")]
    builds += [_build(range(i, 9)) for i in range(1, 9)]
    for build in builds:
        state = {**build, "loop_counter": loop, "budget_remaining_usd": 1.0}
        assert graph.route_after_compiler(state) == "repair_node"
        history = graph._repair_history(state)
        assert history["stalled"] == 0
        loop = {repair_control.KEY: repair_control.record(
            history, repair_control.LANDED)}


def test_failures_are_counted_by_test_and_other_errors_by_themselves():
    state = _build(range(9))
    state["compiler_errors"].append(
        {"file": "app/a.py", "severity": "error", "message": "no"})
    state["compiler_errors"].append(
        {"file": "app/a.py", "severity": "warning", "message": "old"})
    assert graph._failure_count(state) == 10
    state["node_state"] = {}
    assert graph._failure_count(state) == 2


@pytest.mark.parametrize("line", [None, "", "12-14", 0, "x"])
def test_a_line_that_is_no_number_does_not_stop_the_router(line):
    state = {**_failing(line=line), "budget_remaining_usd": 1.0}
    assert graph.route_after_compiler(state) == "repair_node"


def _stalled_state(tmp_path, stalled=2, **loop):
    state = _state(tmp_path)
    history = {**graph._repair_history(state), "stalled": stalled, "pending": 0}
    state["loop_counter"] = {repair_control.KEY: history, **loop}
    return state


@pytest.mark.asyncio
async def test_a_second_opinion_that_breaks_does_not_stop_repair(
    tmp_path, harness, monkeypatch,
):
    def broken(*args, **kwargs):
        raise ValueError("unreadable evidence")

    monkeypatch.setattr(graph, "_reflection_failing_code", broken)
    out = await graph.repair_node(_stalled_state(tmp_path))
    assert harness.prompts and harness.opinions == []
    assert "error" not in out["node_state"]


@pytest.mark.asyncio
async def test_a_thinking_model_that_fails_is_stood_in_for(
    tmp_path, harness, monkeypatch,
):
    """Every failure but an empty reply used to lose the round, and the
    rounds after it, since each asked the same model again."""
    plain = harness.dispatch

    async def dispatch(**kwargs):
        if kwargs.get("model_override") == "p:thinking":
            raise ValueError("400: thinking rejects this request")
        return await plain(**kwargs)

    monkeypatch.setattr(harness, "dispatch", dispatch)
    out = await graph.repair_node(_stalled_state(tmp_path))
    assert harness.models and set(harness.models) == {None}
    assert "error" not in out["node_state"]


@pytest.mark.parametrize("gate, models, opinions", [
    (0, {"p:thinking"}, 1), (1, {None}, 0)])
@pytest.mark.asyncio
async def test_a_round_for_the_type_checker_is_an_ordinary_one(
    tmp_path, harness, gate, models, opinions,
):
    """It repairs what the last edits broke. Thinking, and an opinion on the
    failure that has not moved, cost minutes and answer something else."""
    await graph.repair_node(_stalled_state(
        tmp_path, diagnostics_rounds_since_compile=gate))
    assert set(harness.models) == models
    assert len(harness.opinions) == opinions
    assert any("What has been tried" in p for p in harness.prompts) == (not gate)


@pytest.mark.skipif(
    __import__("shutil").which("pyright") is None,
    reason="pyright is not installed")
@pytest.mark.asyncio
async def test_what_the_type_checker_finds_is_repaired_before_the_build(
    tmp_path, harness, monkeypatch,
):
    """Patching's code, checked, corrected and then built: no git history, as
    in every lumina build. The gate had never once reported there."""
    (tmp_path / "app").mkdir()
    (tmp_path / TARGET).write_text(
        "class Repo:\n"
        "    def list(self) -> list[str]:\n"
        "        return []\n\n"
        "    def search(self, q: str) -> list[str]:\n"
        "        return [q]\n")
    built = []

    class _Green:
        exit_code = 0
        raw_output = full_output = "1 passed"
        elapsed_seconds = 0.01
        timed_out = log_truncated = False
        diagnostics: list = []

    class _Executor:
        def __init__(self, **kwargs):
            pass

        async def run(self, command):
            built.append((tmp_path / TARGET).read_text())
            return _Green()

    monkeypatch.setattr("harness.sandbox.SandboxExecutor", _Executor)
    harness.answer = (
        "<<<REPLACE_BLOCK>>>\n"
        f"file: {TARGET}\n"
        "search:    def list(self) -> list[str]:\n"
        "replace:    def all(self) -> list[str]:\n"
        "<<<END_REPLACE_BLOCK>>>\n")
    state = {**_state_without_files(tmp_path), "compiler_errors": [],
             "modified_files": [TARGET], "flow": "build",
             "diagnostics_config": {"enabled": True, "max_rounds": 2}}
    found = await diagnostics_node(state)
    state.update(found)
    assert graph.route_after_diagnostics(state) == "repair_node"
    _, rounds = await _run(harness, state)
    assert len(rounds) == 1 and len(built) == 1
    assert "def all(self)" in built[0]
    prompt = "\n".join(rounds[0])
    assert "static type checker" in prompt and "Expected class" in prompt
    assert "The build failed" not in prompt and harness.opinions == []


# ---------------------------------------------------------------------------
# What one build learned, the next is shown (ADR-0024)
# ---------------------------------------------------------------------------

BOOL_ERROR = "'bool' object is not subscriptable"


@pytest.fixture
def fails_until_two(tmp_path, monkeypatch):
    """A build that is red until the target returns 2."""
    class _Executor:
        def __init__(self, **kwargs):
            pass

        async def run(self, command):
            result = _Result()
            result.diagnostics = []
            if "return 2" in (tmp_path / TARGET).read_text():
                result.exit_code = 0
            else:
                diag = _Result._Diag().to_dict()
                diag |= {"error_code": "TypeError", "message": BOOL_ERROR}
                result.diagnostics = [type("D", (), {"to_dict": lambda s: diag})()]
            return result

    monkeypatch.setattr("harness.sandbox.SandboxExecutor", _Executor)


def _edit(old, new):
    return (f"<<<REPLACE_BLOCK>>>\nfile: {TARGET}\nsearch:    return {old}\n"
            f"replace:    return {new}\n<<<END_REPLACE_BLOCK>>>\n")


async def _learning_state(tmp_path, run):
    """After the build that showed the failure, as repair is always reached."""
    state = _state(tmp_path)
    state["compiler_errors"] = [{
        **_Result._Diag().to_dict(), "error_code": "TypeError",
        "message": BOOL_ERROR}]
    state = {**state, "session_id": run, "exit_code": 1,
             "learned_fixes_config": {"enabled": True}}
    return {**state, **await graph.compiler_node(state)}


@pytest.mark.asyncio
async def test_a_fix_one_build_proved_is_shown_to_the_next(
    tmp_path, harness, fails_until_two,
):
    from harness import learned_fixes

    answers = [_edit(1, 5), _edit(5, 2)]
    dispatch = harness.dispatch

    async def in_turn(**kwargs):
        before = len(harness.prompts)
        harness.answer = answers[0] if answers else _edit(1, 2)
        out = await dispatch(**kwargs)
        if len(harness.prompts) > before and answers:
            answers.pop(0)
        return out

    harness.dispatch = in_turn
    final, rounds = await _run(harness, await _learning_state(tmp_path, "run-1"))
    assert final["exit_code"] == 0 and len(rounds) == 2
    assert not any("## Fixed before" in p for r in rounds for p in r)
    assert not final["loop_counter"].get(learned_fixes.KEY)

    final, rounds = await _run(harness, await _learning_state(tmp_path, "run-2"))
    assert final["exit_code"] == 0 and len(rounds) == 1
    [prompt] = rounds[0]
    # The change that worked, not the one before it that did not.
    assert "## Fixed before" in prompt and "+    return 2" in prompt
    assert "+    return 5" not in prompt

    store = learned_fixes.Store(learned_fixes.Config(enabled=True))
    [repeat] = store.repeats(at_least=2)
    assert (repeat.runs, repeat.rounds, repeat.fixed) == (2, 3, 2)


@pytest.mark.asyncio
async def test_without_the_setting_nothing_is_learned(
    tmp_path, harness, fails_until_two,
):
    from harness import learned_fixes

    harness.answer = _edit(1, 2)
    state = await _learning_state(tmp_path, "run-1")
    del state["learned_fixes_config"]
    state["loop_counter"].pop(learned_fixes.KEY)
    final, _ = await _run(harness, state)
    assert final["exit_code"] == 0
    assert learned_fixes.KEY not in final["loop_counter"]


def _builds(monkeypatch, *results):
    """Each build answers with the next ``(exit code, diagnostics)``, and the
    last one again: a green run of some tests is followed by one of them all."""
    left = list(results)

    class _Executor:
        def __init__(self, **kwargs):
            pass

        async def run(self, command):
            result = _Result()
            result.exit_code, diags = left.pop(0) if len(left) > 1 else left[0]
            result.diagnostics = [
                type("D", (), {"to_dict": lambda s, d=d: dict(d)})() for d in diags]
            return result

    monkeypatch.setattr("harness.sandbox.SandboxExecutor", _Executor)


def _diag(code, message, **extra):
    return {**_Result._Diag().to_dict(), "error_code": code, "message": message,
            **extra}


@pytest.mark.asyncio
async def test_the_edit_that_broke_an_import_is_not_the_fix(
    tmp_path, harness, monkeypatch,
):
    """The compiler and the repair round after it both look at one build: the
    second look took the hidden error for a fixed one."""
    from harness import learned_fixes

    hidden = _diag("TypeError", BOOL_ERROR)
    broken = _diag("ImportError", "cannot import name 'value' from 'app.service'")
    _builds(monkeypatch, (1, [hidden]), (1, [broken]), (1, [broken]), (0, []))
    state = {**_state(tmp_path), "session_id": "r", "compiler_errors": [],
             "learned_fixes_config": {"enabled": True}}
    state = {**state, **await graph.compiler_node(state)}
    for old, new in ((1, 5), (5, 2)):
        harness.answer = _edit(old, new)
        state = {**state, **await graph.repair_node(state)}
        state = {**state, **await graph.compiler_node(state)}
    assert state["exit_code"] == 0

    ledger, _ = learned_fixes.observe(None, [hidden], 0.0)
    _, [hint] = learned_fixes.Store(
        learned_fixes.Config(enabled=True)).hints(ledger, workspace="w")
    assert "+    return 2" in hint.diff


@pytest.mark.asyncio
async def test_a_review_that_breaks_the_build_early_is_taken_back_at_once(
    tmp_path, harness, monkeypatch,
):
    """Kept past a build that stopped early, the old copy later replaced the
    file repair had mended."""
    _builds(monkeypatch, (0, []))
    state = {**_state(tmp_path), "run_link_check": True, "compiler_errors": []}
    before = (tmp_path / TARGET).read_text()
    (tmp_path / TARGET).write_text("from .gone import x\n")
    state["node_state"] = {"code_review_revert_snapshot": {TARGET: before}}
    out = await graph.compiler_node(state)
    assert out["exit_code"] == 0
    assert (tmp_path / TARGET).read_text() == before
    assert "code_review_revert_snapshot" not in out["node_state"]


@pytest.mark.asyncio
async def test_an_early_stop_that_is_not_the_reviews_fault_keeps_no_copy(
    tmp_path, harness, monkeypatch,
):
    state = {**_state(tmp_path), "run_link_check": True, "compiler_errors": []}
    (tmp_path / "app/other.py").write_text("from .gone import x\n")
    text = (tmp_path / TARGET).read_text()
    state["node_state"] = {"code_review_revert_snapshot": {TARGET: text}}
    out = await graph.compiler_node(state)
    assert [e["error_code"] for e in out["compiler_errors"]] == ["LINK_BROKEN"]
    assert "code_review_revert_snapshot" not in out["node_state"]


@pytest.mark.parametrize("flag", graph.RESUME_CLEARS)
@pytest.mark.asyncio
async def test_after_someone_says_carry_on_a_failure_goes_to_repair(
    tmp_path, harness, monkeypatch, flag,
):
    from harness import cli

    node_state = {flag: "x"}
    cli._forget_conditions(node_state)
    state = {**_state(tmp_path), "node_state": node_state}
    state = {**state, **await graph.compiler_node(state)}
    assert graph.route_after_compiler(state) == "repair_node"


@pytest.mark.asyncio
async def test_what_the_last_build_said_about_its_command_is_not_kept(
    tmp_path, harness,
):
    state = {**_state(tmp_path), "node_state": {
        "build_command_cd_missing": True, "build_env_timeout": True}}
    state = {**state, **await graph.compiler_node(state)}
    assert graph.route_after_compiler(state) == "repair_node"
    # What repair itself found still reaches a person.
    state["node_state"]["env_misconfig"] = True
    state = {**state, **await graph.compiler_node(state)}
    assert graph.route_after_compiler(state) == "human_intervention_node"


@pytest.mark.asyncio
async def test_after_a_miss_repair_still_sees_the_failing_files(
    tmp_path, harness, monkeypatch,
):
    """The list of diagnosed files was only made when no edit had missed, and
    the section that reads it failed quietly in every round after a miss."""
    asked: list[list[str]] = []
    monkeypatch.setattr(
        graph, "_format_workspace_context_for_files",
        lambda files, *_a, **_k: asked.append(list(files)) or "")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_service.py").write_text("def test_x():\n    assert False\n")
    await graph.repair_node({
        **_state(tmp_path),
        "node_state": {"patch_failures": [{
            "file": TARGET, "operation": "replace_block",
            "error": "Search block not found.\n"
                     f"{graph._PATCH_ERROR_WIDER_CONTEXT_MARKER}\n 1| def value():"}]},
    })
    assert asked and "tests/test_service.py" in asked[0]


def test_a_repair_prompt_is_not_the_request():
    """In a resumed session without its request, the first repair prompt stood
    in for it in every later prompt, errors long fixed and all."""
    def _msg(role, content):
        return {"role": role, "content": content}

    old = _msg("user", graph._REPAIR_REQUEST + "errors long fixed")
    rest = [old, _msg("assistant", "a"), _msg("user", "more"), _msg("assistant", "b")]
    cleansed = graph.apply_repair_iteration_cleanse(
        {"messages": [_msg("system", "s"), *rest]})["messages"]
    assert old not in cleansed and cleansed[-1]["content"] == "b"
    # Nor is anything else the harness says, once the request is lost.
    for said in ("[REPAIR — NATIVE TOOL-USE MODE]\ndo not touch a.py", [{"type": "tool_result"}]):
        lost = [_msg("system", "s"), _msg("user", said), _msg("assistant", "a"),
                _msg("user", "Emit the files"), _msg("assistant", "b")]
        assert graph._original_request(lost) is None
        assert graph._original_request([lost[0], *lost[2:]]) is None
    request = _msg("user", "Build the app")
    for cleanse in (graph.apply_repair_iteration_cleanse, graph.apply_memory_cleanse):
        kept = cleanse({"messages": [_msg("system", "s"), request, *rest]})["messages"]
        assert kept[1] == request and old not in kept


@pytest.mark.asyncio
async def test_the_repair_prompt_carries_its_mark(tmp_path, harness):
    out = await graph.repair_node(_state(tmp_path))
    marked = [m for m in out["messages"]
              if str(m["content"]).startswith(graph._REPAIR_REQUEST)]
    assert len(marked) == 1 and len(harness.prompts) >= 1
