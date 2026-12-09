"""The architecture step follows the locked technology stack (core_languages).

lumina 01a255c8: the architecture call was never told the stack and designed
a vanilla-JS frontend (``client/js/*.js``) while the story planner, which is
told it, planned React + TypeScript. Every coding prompt then carried an
architecture describing files and test commands that did not exist.
"""
from __future__ import annotations

import asyncio
import json
import os

import pytest

from harness import graph
from harness.gateway import NodeRole
from harness.stack_policy import (
    FORBIDDEN_BACKEND,
    FORBIDDEN_FRONTEND,
    architecture_stack_violations,
    forbidden_labels,
)


def _arch(roots: list[dict], files: list[str]) -> str:
    inventory = {"files": [{"path": p, "purpose": "x", "kind": "x"} for p in files]}
    layout = {"workspace_layout": {
        "roots": roots, "test_placement": "mixed", "root_files": [],
    }}
    return (
        "# Architecture\n\nDesign.\n\n"
        f"```json\n{json.dumps(inventory)}\n```\n\n"
        f"```json\n{json.dumps(layout)}\n```\n"
    )


_ON_STACK = _arch(
    [{"path": "client", "purpose": "React SPA", "stack": "react"},
     {"path": "server", "purpose": "API", "stack": "fastapi"}],
    ["client/index.html", "client/src/main.tsx", "client/src/pages/Dashboard.tsx",
     "client/vite.config.js", "client/postcss.config.cjs", "client/.eslintrc.js",
     "client/public/sw.js", "server/app/main.py"],
)
_VANILLA = _arch(
    [{"path": "client", "purpose": "Vanilla JS frontend SPA", "stack": "vanilla-js"},
     {"path": "server", "purpose": "API", "stack": "fastapi"}],
    ["client/index.html", "client/js/app.js", "client/js/dashboard.js",
     "server/app/main.py"],
)


class TestStackViolations:
    def test_an_on_stack_architecture_has_none(self):
        assert architecture_stack_violations(_ON_STACK, "Python") == []

    def test_a_vanilla_js_frontend_is_caught_by_stack_and_by_files(self):
        found = architecture_stack_violations(_VANILLA, "Python")
        assert any("`vanilla-js`" in v and "plain JavaScript" in v for v in found)
        assert any("client/js/app.js" in v and "client/js/dashboard.js" in v
                   for v in found)

    def test_tool_configs_and_public_assets_are_not_source(self):
        found = " ".join(architecture_stack_violations(_ON_STACK, "Python"))
        assert "vite.config.js" not in found and "sw.js" not in found

    @pytest.mark.parametrize("stack", ["express", "Node.js", "vue", "angular", "go"])
    def test_a_forbidden_root_stack_is_caught(self, stack):
        doc = _arch([{"path": "server", "purpose": "api", "stack": stack}], [])
        assert architecture_stack_violations(doc, "Python")

    def test_the_backend_the_operator_did_not_pick_is_caught(self):
        spring = _arch([{"path": "server", "purpose": "api", "stack": "spring-boot"}],
                       ["server/src/App.java"])
        found = architecture_stack_violations(spring, "Python")
        assert any("spring-boot" in v for v in found)
        assert any("App.java" in v for v in found)
        assert architecture_stack_violations(spring, "Java") == []

    def test_a_document_without_inventory_blocks_has_nothing_to_check(self):
        assert architecture_stack_violations("# Plain prose design", "Python") == []

    def test_the_prompt_names_what_the_check_enforces(self):
        directive = graph._render_core_languages_directive({})
        assert f"**Forbidden:** {forbidden_labels(FORBIDDEN_FRONTEND)}." in directive
        assert f"**Forbidden:** {forbidden_labels(FORBIDDEN_BACKEND)}." in directive
        assert "plain JavaScript" in forbidden_labels(FORBIDDEN_FRONTEND)


class _Resp:
    def __init__(self, content: str) -> None:
        self.content = content
        self.usage = type("U", (), {"cost_usd": 0.0})()
        self.finish_reason = "stop"


class _ArchGateway:
    """Hands out the queued architecture documents in order."""

    def __init__(self, *docs: str) -> None:
        self.docs = list(docs)
        self.calls: list[list[dict]] = []
        self.config = None

    async def dispatch(self, messages, role, budget_remaining_usd, **_kw):
        self.calls.append(list(messages))
        return _Resp(self.docs.pop(0)), budget_remaining_usd


@pytest.fixture
def _attempts(monkeypatch):
    class _Config:
        architecture_stack_fix_attempts = 1

    monkeypatch.setattr(graph, "get_gateway_config", lambda: _Config())
    return _Config


def _synthesize(tmp_path, gw):
    from harness.cli import synthesize_architecture

    req = tmp_path / "SPEC_REQUIREMENTS.md"
    req.write_text("# Requirements\n\nThe dashboard lists birthdays.\n")
    path, _cost = asyncio.run(synthesize_architecture(
        str(req), str(tmp_path), gw, budget_remaining_usd=1.0,
        config={"core_languages": {"backend_language": "Python"}},
    ))
    return path


class TestSynthesis:
    def test_the_architecture_call_is_told_the_stack(self, tmp_path, _attempts):
        gw = _ArchGateway(_ON_STACK)
        _synthesize(tmp_path, gw)
        system = gw.calls[0][0]["content"]
        assert "Locked Core Technology Stack" in system
        assert "plain JavaScript" in system

    def test_an_off_stack_architecture_is_rewritten(self, tmp_path, _attempts):
        gw = _ArchGateway(_VANILLA, _ON_STACK)
        path = _synthesize(tmp_path, gw)
        assert len(gw.calls) == 2
        fix_request = gw.calls[1][-1]["content"]
        assert "client/js/app.js" in fix_request and "`vanilla-js`" in fix_request
        assert gw.calls[1][-2] == {"role": "assistant", "content": _VANILLA.strip()}
        assert open(path).read() == _ON_STACK.strip()

    def test_still_off_stack_after_the_rewrites_writes_nothing(
        self, tmp_path, _attempts,
    ):
        gw = _ArchGateway(_VANILLA, _VANILLA)
        with pytest.raises(RuntimeError, match="locked technology stack"):
            _synthesize(tmp_path, gw)
        assert not os.path.exists(tmp_path / "SPEC_ARCHITECTURE.md")

    def test_zero_attempts_fails_at_once(self, tmp_path, monkeypatch):
        class _Config:
            architecture_stack_fix_attempts = 0

        monkeypatch.setattr(graph, "get_gateway_config", lambda: _Config())
        gw = _ArchGateway(_VANILLA)
        with pytest.raises(RuntimeError, match="after 0 rewrite"):
            _synthesize(tmp_path, gw)
        assert len(gw.calls) == 1


class _ReviewGateway:
    def __init__(self, revised: str) -> None:
        self.revised = revised
        self.calls: list[tuple[object, list]] = []

    async def dispatch(self, messages, role, budget_remaining_usd, **_kw):
        self.calls.append((role, list(messages)))
        if role == NodeRole.DOC_REVIEWER:
            return _Resp(json.dumps({"contradictions": ["other"]})), budget_remaining_usd
        return _Resp(self.revised), budget_remaining_usd


def _review(tmp_path, original: str, revised: str):
    spec = tmp_path / "SPEC_ARCHITECTURE.md"
    spec.write_text(original)
    gw = _ReviewGateway(revised)
    result = asyncio.run(graph.review_and_revise_spec(
        str(spec), "ARCHITECTURE", gateway=gw, budget_remaining_usd=1.0,
        user_goal="build", harness_config={},
    ))
    return result, gw, spec


class TestReview:
    def test_the_reviewer_and_rewrite_are_told_the_stack(self, tmp_path):
        _, gw, _ = _review(tmp_path, _ON_STACK, _ON_STACK)
        prompts = [m[-1]["content"] for _, m in gw.calls]
        assert all("Locked Core Technology Stack" in p for p in prompts)

    def test_departures_found_by_parsing_go_into_the_critique(self, tmp_path):
        result, _, _ = _review(tmp_path, _VANILLA, _ON_STACK)
        contradictions = result["critique"]["contradictions"]
        assert contradictions[0].startswith("Locked stack:")
        assert contradictions[-1] == "other"
        assert result["revised"] and result["stack_violations"] == []

    def test_an_off_stack_rewrite_is_not_written(self, tmp_path):
        result, _, spec = _review(tmp_path, _ON_STACK, _VANILLA)
        assert not result["revised"]
        assert spec.read_text() == _ON_STACK

    def test_the_departures_left_on_disk_are_reported(self, tmp_path):
        result, _, spec = _review(tmp_path, _VANILLA, _VANILLA)
        assert not result["revised"] and spec.read_text() == _VANILLA
        assert result["stack_violations"]

    def test_without_a_config_the_review_is_unchanged(self, tmp_path):
        spec = tmp_path / "SPEC_ARCHITECTURE.md"
        spec.write_text(_VANILLA)
        gw = _ReviewGateway(_VANILLA)
        result = asyncio.run(graph.review_and_revise_spec(
            str(spec), "ARCHITECTURE", gateway=gw, budget_remaining_usd=1.0,
            user_goal="build",
        ))
        assert result["revised"]
        assert "Locked Core" not in gw.calls[0][1][-1]["content"]


class TestReusedArchitecture:
    def _reuse(self, tmp_path, content, monkeypatch, synth, config=None, write=True):
        from harness import cli

        monkeypatch.setattr(cli, "_synthesize_reviewed_architecture", synth)
        if write:
            (tmp_path / "SPEC_ARCHITECTURE.md").write_text(content)
        return asyncio.run(cli._reusable_architecture(
            content, requirements_path=str(tmp_path / "SPEC_REQUIREMENTS.md"),
            output_dir=str(tmp_path), gateway=object(), budget_usd=1.0,
            config=config or {}, low_budget_skip_usd=0.1, user_goal="build",
        ))

    def test_an_on_stack_architecture_is_reused_as_is(self, tmp_path, monkeypatch):
        async def _never(**_kw):
            raise AssertionError("must not rewrite")

        assert self._reuse(tmp_path, _ON_STACK, monkeypatch, _never) == (_ON_STACK, 1.0)

    def test_an_off_stack_architecture_is_written_again(self, tmp_path, monkeypatch):
        async def _rewrite(**kw):
            path = os.path.join(kw["output_dir"], "SPEC_ARCHITECTURE.md")
            with open(path, "w") as fh:
                fh.write(_ON_STACK)
            return path, kw["budget_usd"] - 0.3

        content, budget = self._reuse(tmp_path, _VANILLA, monkeypatch, _rewrite)
        # What the rewrite cost comes off the run's budget.
        assert content == _ON_STACK and budget == pytest.approx(0.7)

    def test_a_failed_rewrite_moves_the_off_stack_one_aside(
        self, tmp_path, monkeypatch,
    ):
        async def _fail(**_kw):
            raise RuntimeError("still off stack")

        assert self._reuse(tmp_path, _VANILLA, monkeypatch, _fail) == ("", 1.0)
        assert not (tmp_path / "SPEC_ARCHITECTURE.md").exists()
        assert (tmp_path / "SPEC_ARCHITECTURE.off_stack.md").read_text() == _VANILLA


# Review of 2026-12-08.


@pytest.mark.parametrize("roots", [
    [{"path": "client", "purpose": "React SPA", "stack": "react-vite (node toolchain)"}],
    [{"path": "e2e", "purpose": "Browser tests", "stack": "playwright/node"}],
])
def test_node_as_a_frontend_toolchain_is_on_stack(roots):
    doc = _arch(roots + [{"path": "server", "purpose": "API", "stack": "fastapi"}],
                ["client/src/main.tsx", "server/app/main.py"])
    assert architecture_stack_violations(doc, "Python") == []


@pytest.mark.parametrize("stack", [
    "node", "nodejs + typescript", "node/npm", "react + express BFF", "C# / .NET 8",
    "ASP.NET Core", "csharp",
])
def test_a_backend_off_the_stack_is_still_caught(stack):
    doc = _arch([{"path": "api", "purpose": "API", "stack": stack}], ["api/x.txt"])
    assert architecture_stack_violations(doc, "Python")


def test_python_tests_in_a_java_build_are_not_a_departure():
    # The harness writes its acceptance tests in Python for every backend.
    doc = _arch([{"path": "server", "purpose": "API", "stack": "spring-boot"}],
                ["server/src/main/java/App.java", "tests/acceptance/test_api.py"])
    assert architecture_stack_violations(doc, "Java") == []


class TestReusedArchitectureReview20261208:
    """Review of 2026-12-08: what a failed rewrite of a reused architecture
    left behind, and what it cost."""

    _reuse = TestReusedArchitecture._reuse

    def test_a_failed_rewrite_is_tried_again_on_the_next_run(self, tmp_path, monkeypatch):
        async def _fail(**_kw):
            raise RuntimeError("timeout")

        self._reuse(tmp_path, _VANILLA, monkeypatch, _fail)
        assert (tmp_path / "SPEC_ARCHITECTURE.off_stack.md").exists()

        async def _rewrite(**kw):
            path = os.path.join(kw["output_dir"], "SPEC_ARCHITECTURE.md")
            with open(path, "w") as fh:
                fh.write(_ON_STACK)
            return path, kw["budget_usd"]

        # The next run reads no SPEC_ARCHITECTURE.md.
        content, _ = self._reuse(tmp_path, "", monkeypatch, _rewrite, write=False)
        assert content == _ON_STACK
        assert not (tmp_path / "SPEC_ARCHITECTURE.off_stack.md").exists()

    def test_a_review_failure_after_the_rewrite_keeps_the_new_document(
        self, tmp_path, monkeypatch,
    ):
        async def _written_then_review_fails(**kw):
            with open(os.path.join(kw["output_dir"], "SPEC_ARCHITECTURE.md"), "w") as fh:
                fh.write(_ON_STACK)
            raise RuntimeError("review dispatch failed")

        content, _ = self._reuse(tmp_path, _VANILLA, monkeypatch, _written_then_review_fails)
        assert content == _ON_STACK
        assert (tmp_path / "SPEC_ARCHITECTURE.md").read_text() == _ON_STACK
        assert not (tmp_path / "SPEC_ARCHITECTURE.off_stack.md").exists()

    def test_with_the_architecture_step_off_nothing_is_written(self, tmp_path, monkeypatch):
        async def _never(**_kw):
            raise AssertionError("architecture.enabled is false")

        off = {"architecture": {"enabled": False}}
        assert self._reuse(tmp_path, _VANILLA, monkeypatch, _never, off) == ("", 1.0)
        assert (tmp_path / "SPEC_ARCHITECTURE.off_stack.md").read_text() == _VANILLA
        assert self._reuse(tmp_path, _ON_STACK, monkeypatch, _never, off) == (_ON_STACK, 1.0)


class _CostedGateway(_ArchGateway):
    def __init__(self, *docs: str, cost: float) -> None:
        super().__init__(*docs)
        self.cost = cost
        self.budgets: list[float] = []

    async def dispatch(self, messages, role, budget_remaining_usd, **_kw):
        self.budgets.append(budget_remaining_usd)
        self.calls.append(list(messages))
        resp = _Resp(self.docs.pop(0))
        resp.usage = type("U", (), {"cost_usd": self.cost})()
        return resp, budget_remaining_usd - self.cost


def test_a_stack_fix_rewrite_gets_what_is_left_of_the_budget(tmp_path, _attempts):
    from harness.cli import synthesize_architecture

    req = tmp_path / "SPEC_REQUIREMENTS.md"
    req.write_text("# Requirements\n\nThe dashboard lists birthdays.\n")
    gw = _CostedGateway(_VANILLA, _ON_STACK, cost=0.25)
    _path, cost = asyncio.run(synthesize_architecture(
        str(req), str(tmp_path), gw, budget_remaining_usd=1.0,
        config={"core_languages": {"backend_language": "Python"}},
    ))
    assert gw.budgets == [1.0, 0.75]
    assert cost == pytest.approx(0.5)


def test_only_the_greenfield_architecture_is_told_to_follow_the_locked_stack(
    tmp_path, _attempts,
):
    # Review of 2026-12-08: the brownfield snapshot of an existing codebase
    # was told every path follows the locked stack.
    from harness.architecture_inventory import (
        ARCHITECTURE_INVENTORY_INSTRUCTION, GREENFIELD_STACK_INVENTORY_RULE,
    )

    assert "Locked Core" not in ARCHITECTURE_INVENTORY_INSTRUCTION
    assert "locked stack" not in ARCHITECTURE_INVENTORY_INSTRUCTION
    gw = _ArchGateway(_ON_STACK)
    _synthesize(tmp_path, gw)
    assert GREENFIELD_STACK_INVENTORY_RULE.strip() in gw.calls[0][-1]["content"]


# Review of cf14b7b: what a failed architecture spent still comes off the
# budget.


def test_a_failed_synthesis_charges_what_it_spent(tmp_path, _attempts, monkeypatch):
    from harness import cli

    req = tmp_path / "SPEC_REQUIREMENTS.md"
    req.write_text("# Requirements\n\nThe dashboard lists birthdays.\n")
    gw = _CostedGateway(_VANILLA, _VANILLA, cost=0.25)
    with pytest.raises(cli.ArchitectureFailed) as caught:
        asyncio.run(cli._synthesize_reviewed_architecture(
            requirements_path=str(req), output_dir=str(tmp_path), gateway=gw,
            budget_usd=1.0, config={"core_languages": {"backend_language": "Python"}},
            low_budget_skip_usd=0.1, user_goal="build",
        ))
    assert caught.value.budget_usd == pytest.approx(0.5)


def test_a_failed_reused_rewrite_still_charges_what_it_spent(tmp_path, monkeypatch):
    from harness import cli

    async def _fail(**kw):
        raise cli.ArchitectureFailed("still off stack", budget_usd=kw["budget_usd"] - 0.4)

    monkeypatch.setattr(cli, "_synthesize_reviewed_architecture", _fail)
    (tmp_path / "SPEC_ARCHITECTURE.md").write_text(_VANILLA)
    content, budget = asyncio.run(cli._reusable_architecture(
        _VANILLA, requirements_path=str(tmp_path / "SPEC_REQUIREMENTS.md"),
        output_dir=str(tmp_path), gateway=object(), budget_usd=1.0,
        config={}, low_budget_skip_usd=0.1, user_goal="build",
    ))
    assert content == "" and budget == pytest.approx(0.6)


def test_a_review_that_does_not_finish_still_charges_what_it_spent(
        tmp_path, monkeypatch):
    from harness import cli

    class _Config:
        doc_reviewer_primary = "reviewer"
        max_doc_review_cycles = 2
        architecture_stack_fix_attempts = 1

    monkeypatch.setattr(graph, "get_gateway_config", lambda: _Config())
    reviews = []

    async def _review(path, gate, **kw):
        reviews.append(kw["budget_remaining_usd"])
        return {"ok": False, "new_budget_usd": kw["budget_remaining_usd"] - 0.2}

    monkeypatch.setattr(graph, "review_and_revise_spec", _review)
    req = tmp_path / "SPEC_REQUIREMENTS.md"
    req.write_text("# Requirements\n")
    _path, budget = asyncio.run(cli._synthesize_reviewed_architecture(
        requirements_path=str(req), output_dir=str(tmp_path),
        gateway=_CostedGateway(_ON_STACK, cost=0.1), budget_usd=1.0,
        config={"core_languages": {"backend_language": "Python"}},
        low_budget_skip_usd=0.05, user_goal="build",
    ))
    assert reviews == [pytest.approx(0.9)] and budget == pytest.approx(0.7)
