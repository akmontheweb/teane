"""Three things repair lacked on lumina run 01a27566, where a method named
``list`` broke the annotation nineteen lines below it and 22 repair calls in a
row missed it: the one-line fix needs no model; a failure that outlives the
ordinary attempts is answered by the fallback model in its own mode (thinking);
and the reflection judge, whose verdict repair acts on, sees the code."""

from __future__ import annotations

import json
import pathlib

import pytest

from harness import autofix, cli, graph
from harness.gateway import (
    EmptyLLMResponseError,
    Gateway,
    GatewayConfig,
    LLMResponse,
    ModelSpec,
    NodeRole,
    TokenUsage,
    create_gateway_from_config,
    register_model,
)

ROOT = pathlib.Path(cli.__file__).resolve().parent.parent

SHADOWED = '''"""Repository."""

from datetime import date


class Repo:
    def list(self):
        return []

    def upcoming(self, today: date) -> list[str]:
        return []
'''

MESSAGE = (
    "Production module `repo` failed to import (TypeError) at repo.py:10: "
    "'function' object is not subscriptable"
)


def _diag(**over):
    return {"file": "repo.py", "line": 10, "severity": "error",
            "error_code": "PROD_IMPORT_SMOKE:TypeError", "message": MESSAGE,
            **over}


# --- the fix that needs no model ---------------------------------------------


@pytest.mark.asyncio
async def test_a_method_shadowing_a_builtin_is_fixed_without_a_model(tmp_path):
    (tmp_path / "repo.py").write_text(SHADOWED)
    unhandled, applied = await autofix.apply_autofixes([_diag()], str(tmp_path))
    assert unhandled == [] and [a.fix_kind for a in applied] == ["annotations"]
    fixed = (tmp_path / "repo.py").read_text()
    assert fixed.index('"""Repository.') < fixed.index(
        "from __future__ import annotations") < fixed.index("from datetime")
    # Valid Python whose class body no longer evaluates the annotation.
    namespace: dict = {}
    exec(compile(fixed, "repo.py", "exec", dont_inherit=True), namespace)
    assert namespace["Repo"].upcoming.__annotations__["return"] == "list[str]"


@pytest.mark.parametrize("source, message", [
    # no method of that name
    (SHADOWED.replace("def list(", "def all_rows("), MESSAGE),
    # already deferred
    ("from __future__ import annotations\n" + SHADOWED, MESSAGE),
    # some other TypeError
    (SHADOWED, "'int' object is not subscriptable"),
])
@pytest.mark.asyncio
async def test_other_cases_are_left_to_the_model(tmp_path, source, message):
    (tmp_path / "repo.py").write_text(source)
    unhandled, applied = await autofix.apply_autofixes(
        [_diag(message=message)], str(tmp_path))
    assert applied == [] and len(unhandled) == 1
    assert (tmp_path / "repo.py").read_text() == source


# --- thinking once the same failure outlives the ordinary attempts -----------


class _Reply:
    content = ""

    class usage:
        input_tokens = output_tokens = cached_tokens = 0
        prompt_tokens = completion_tokens = total_tokens = 0
        cost_usd = 0.0
        model = "stub"


class _Stub:
    """Records which model each repair call asked for."""

    def __init__(self, *, same_model=False, empty_override=False, **config):
        self.asked: list = []
        self.empty_override = empty_override
        self.config = type("Config", (), {
            "repair_primary": "p:pro", "repair_mode": "non_thinking",
            "repair_fallback": "p:pro" if same_model else "p:pro-thinking",
            "repair_fallback_mode": "thinking", "planning_fallback": "",
            **config,
        })()

    async def dispatch(self, *, messages, role, budget_remaining_usd, **kwargs):
        override = kwargs.get("model_override")
        self.asked.append(override)
        if override and self.empty_override:
            raise EmptyLLMResponseError("nothing came back")
        return _Reply(), budget_remaining_usd

    def aggregate_tokens(self, tracker, usage, role=None):
        return tracker or {}


async def _rounds(tmp_path, gateway, diagnostics, loop):
    graph.set_gateway(gateway)
    try:
        for diagnostic in diagnostics:
            out = await graph.repair_node({
                "workspace_path": str(tmp_path),
                "compiler_errors": [diagnostic], "loop_counter": loop,
                "messages": [], "modified_files": [],
                "budget_remaining_usd": 1.0,
            })
            # The node hands back its own copy of the counters.
            loop.clear()
            loop.update(out["loop_counter"])
    finally:
        graph.set_gateway(None)


STUCK = {"file": "unknown.py", "line": 3, "severity": "error",
         "error_code": "X", "message": "something broke", "semantic_context": ""}


@pytest.mark.parametrize("same_model", [False, True])
@pytest.mark.asyncio
async def test_the_third_attempt_at_one_failure_uses_the_fallback(
    tmp_path, same_model,
):
    gateway, loop = _Stub(same_model=same_model), {}
    # The line moves as edits land around it; the failure is the same one.
    await _rounds(tmp_path, gateway,
                  [STUCK, dict(STUCK, line=4), dict(STUCK, line=9)], loop)
    assert gateway.asked == [None, None, gateway.config.repair_fallback]


@pytest.mark.asyncio
async def test_a_failure_that_changes_is_answered_cheaply(tmp_path):
    gateway, loop = _Stub(), {}
    await _rounds(tmp_path, gateway, [
        dict(STUCK, message=f"thing number {word} broke")
        for word in ("one", "two", "three")], loop)
    assert gateway.asked == [None, None, None]


@pytest.mark.asyncio
async def test_progress_ends_the_stretch(tmp_path):
    gateway, loop = _Stub(), {}
    await _rounds(tmp_path, gateway, [STUCK, STUCK], loop)
    graph._reset_stall_tripwires_on_progress(loop)
    await _rounds(tmp_path, gateway, [STUCK], loop)
    assert gateway.asked == [None, None, None]


@pytest.mark.asyncio
async def test_a_headless_resume_does_not_forget_the_count(tmp_path):
    gateway, loop = _Stub(), {}
    await _rounds(tmp_path, gateway, [STUCK, STUCK], loop)
    cli._reset_hitl_trip_counters(loop)
    await _rounds(tmp_path, gateway, [STUCK], loop)
    assert gateway.asked[-1] == "p:pro-thinking"


@pytest.mark.asyncio
async def test_zero_rounds_leaves_only_the_shot_count(tmp_path):
    gateway, loop = _Stub(repair_thinking_after_rounds=0), {}
    await _rounds(tmp_path, gateway, [STUCK] * 3, loop)
    assert gateway.asked == [None, None, None]


@pytest.mark.asyncio
async def test_an_empty_escalated_reply_goes_back_to_the_ordinary_model(tmp_path):
    gateway, loop = _Stub(empty_override=True), {}
    await _rounds(tmp_path, gateway, [STUCK] * 3, loop)
    assert gateway.asked == [None, None, "p:pro-thinking", None]


# --- the fallback model is asked for in its own mode ------------------------


class _Provider:
    def __init__(self):
        self.thinking: list = []
        self.spec = ModelSpec(
            provider="stub", model_id="m", context_window=128_000,
            input_cost_per_1m=0.0, output_cost_per_1m=0.0,
            api_base_url="", api_key="x")
        self.api_key = "x"

    async def chat_completion(self, **kwargs):
        self.thinking.append(kwargs.get("thinking"))
        return LLMResponse(
            content="ok", model="m",
            usage=TokenUsage(input_tokens=1, output_tokens=1, model_name="m",
                             cost_usd=0.0))

    async def close(self):
        return None


@pytest.mark.asyncio
async def test_naming_the_fallback_model_turns_its_mode_on():
    for key in ("stub:pro", "stub:pro-thinking"):
        register_model(key, ModelSpec(
            provider="stub", model_id="m", context_window=128_000,
            input_cost_per_1m=0.0, output_cost_per_1m=0.0,
            api_base_url="", api_key="x"))
    gateway = Gateway(GatewayConfig(
        repair_primary="stub:pro", repair_mode="non_thinking",
        repair_fallback="stub:pro-thinking", repair_fallback_mode="thinking"))
    plain, thinker = _Provider(), _Provider()
    gateway._providers["stub:pro"] = plain  # type: ignore[index]
    gateway._providers["stub:pro-thinking"] = thinker  # type: ignore[index]
    messages = [{"role": "user", "content": "u"}]
    await gateway.dispatch(
        messages=messages, role=NodeRole.REPAIR, budget_remaining_usd=1.0)
    await gateway.dispatch(
        messages=messages, role=NodeRole.REPAIR, budget_remaining_usd=1.0,
        model_override="stub:pro-thinking")
    assert plain.thinking == [False] and thinker.thinking == [True]


def test_the_shipped_fallback_can_actually_think():
    shipped = json.loads((ROOT / "config" / "config.json").read_text())
    routing = shipped["model_routing"]
    model = shipped["models"][routing["repair_fallback"]]
    assert routing["repair_fallback_mode"] == "thinking"
    assert model["supports_thinking"] is True
    # DeepSeek refuses a compelled tool choice in thinking mode.
    assert model["thinking_rejects_forced_tool_choice"] is True
    # Every other role keeps the entry it had.
    others = {k: v for k, v in routing.items() if k != "repair_fallback"}
    assert routing["repair_fallback"] not in others.values()


@pytest.mark.asyncio
async def test_an_escalated_judgment_asks_for_the_fallback_model():
    gateway = _Stub()
    graph.set_gateway(gateway)
    try:
        for escalate in (False, True):
            await graph._maybe_judgment_llm(
                prompt="p", budget_remaining_usd=1.0, purpose="repair_reflection",
                enabled=True, escalate_to_reasoning=escalate)
    finally:
        graph.set_gateway(None)
    assert gateway.asked == [None, "p:pro-thinking"]


# --- the judge sees the code -------------------------------------------------


def test_the_judge_is_shown_the_failing_file(tmp_path):
    (tmp_path / "repo.py").write_text(SHADOWED)
    prompt = graph._build_repair_reflection_prompt(
        prior_diagnostics_count=1, current_diagnostics_count=1,
        resolved_fingerprints=[], persisted_fingerprints=["x"],
        new_fingerprints=[], top_persisted_diagnostics=[_diag()],
        workspace_path=str(tmp_path), current_diagnostics=[_diag()],
        source_chars=4000)
    assert "    7      def list(self):" in prompt
    assert prompt.count("# repo.py\n---") == 1


def test_a_long_file_is_cut_to_the_block_that_holds_the_line(tmp_path):
    padding = "".join(f"def f{i}():\n    return {i}\n\n\n" for i in range(200))
    (tmp_path / "repo.py").write_text(padding + SHADOWED.split("\n\n\n")[1])
    line = len(padding.splitlines()) + 5
    block = graph._reflection_failing_code(
        [_diag(line=line)], str(tmp_path), 1500)
    assert "def list(self):" in block and "def f0()" not in block
    assert len(block) < 1800


@pytest.mark.parametrize("diagnostic, chars", [
    (_diag(), 0),
    (_diag(file="/etc/hosts"), 4000),
    (_diag(file="../repo.py"), 4000),
    (_diag(file=".env"), 4000),
])
def test_what_the_judge_is_not_shown(tmp_path, diagnostic, chars):
    (tmp_path / "repo.py").write_text(SHADOWED)
    (tmp_path / ".env").write_text("KEY=1\n")
    assert graph._reflection_failing_code([diagnostic], str(tmp_path), chars) == ""


@pytest.mark.parametrize("key, default", [
    ("repair_thinking_after_rounds", 2),
    ("judge_source_chars", 16000),
])
def test_the_new_settings_are_wired_documented_and_shipped(key, default):
    assert getattr(GatewayConfig(), key) == default
    built = create_gateway_from_config(
        json.loads((ROOT / "config" / "config.json").read_text())
        | {"node_throttle": {key: 7}})
    assert getattr(built.config, key) == 7
    assert f"node_throttle.{key}" in cli._TYPE_SCHEMA
    assert key in (ROOT / "config" / "config_help.md").read_text()
    shipped = json.loads((ROOT / "config" / "config.json").read_text())
    assert shipped["node_throttle"][key] == default
