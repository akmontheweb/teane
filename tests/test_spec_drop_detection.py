"""Requirements-refinement drop-detection (#2).

The doc-reviewer critique for the REQUIREMENTS gate is fed the operator's
original product spec as the source of truth, so it can flag (and the
revise pass restore) any user-visible requirement the refinement dropped —
the "next-birthday date vanished from the contract" class of bug.
"""
from __future__ import annotations

import asyncio
import json
import os

import pytest

from harness.gateway import NodeRole
from harness.graph import _join_document_chunks, review_and_revise_spec
from harness.spec_files import read_product_spec


class _Resp:
    def __init__(self, content: str) -> None:
        self.content = content
        self.usage = None


class _StubGateway:
    """Returns a canned critique for the DOC_REVIEWER call and a canned
    revised spec for the PLANNING (revise) call; records every dispatch."""

    def __init__(self, critique_json: str, revised_md: str) -> None:
        self.calls: list[tuple[object, list]] = []
        self._critique = critique_json
        self._revised = revised_md

    async def dispatch(self, messages, role, budget_remaining_usd, **_kw):
        self.calls.append((role, messages))
        content = self._critique if role == NodeRole.DOC_REVIEWER else self._revised
        return _Resp(content), budget_remaining_usd - 0.01


def _run(gw, spec_path, gate, product_spec=""):
    return asyncio.run(review_and_revise_spec(
        spec_path, gate, gateway=gw, budget_remaining_usd=1.0,
        user_goal="build the app", original_product_spec=product_spec,
    ))


def _doc_user_prompts(gw) -> list[str]:
    out = []
    for role, messages in gw.calls:
        if role == NodeRole.DOC_REVIEWER and len(messages) >= 2:
            out.append(str(messages[1].get("content", "")))
    return out


def test_reader_reads_every_spec_file_type(tmp_path):
    # lumina's product spec is a .md file; a .txt-only reader never saw it.
    os.makedirs(tmp_path / "product_spec")
    (tmp_path / "product_spec" / "a.txt").write_text("Dashboard shows the next birthday date.")
    (tmp_path / "product_spec" / "b.md").write_text("Actions pre-fill a greeting template.")
    (tmp_path / "product_spec" / "ignored.docx").write_text("not a spec file")
    text = read_product_spec(str(tmp_path))
    assert "next birthday date" in text and "greeting template" in text
    assert "not a spec file" not in text
    assert read_product_spec(str(tmp_path / "missing")) == ""
    assert read_product_spec("") == ""


def test_reader_reads_the_configured_folder(tmp_path):
    os.makedirs(tmp_path / "briefs")
    (tmp_path / "briefs" / "brief.md").write_text("Export contacts as vCard.")
    assert "vCard" in read_product_spec(str(tmp_path), "briefs")
    assert read_product_spec(str(tmp_path)) == ""


def test_review_node_shows_the_reviewer_a_markdown_spec(tmp_path, monkeypatch):
    from harness import graph

    os.makedirs(tmp_path / "briefs")
    (tmp_path / "briefs" / "brief.md").write_text("Actions pre-fill a greeting template.")
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text("# Refined")
    seen = {}

    async def _fake_review(spec_path, gate, **kwargs):
        seen.update(kwargs)
        return {"ok": False}

    class _Config:
        doc_reviewer_primary = "stub:reviewer"
        max_doc_review_cycles = 1

    monkeypatch.setattr(graph, "review_and_revise_spec", _fake_review)
    monkeypatch.setattr(graph, "get_gateway_config", lambda: _Config())
    monkeypatch.setattr(graph, "get_gateway", lambda: object())
    asyncio.run(graph.spec_review_node({
        "current_gate": "REQUIREMENTS",
        "spec_requirements_path": str(spec),
        "workspace_path": str(tmp_path),
        "harness_config": {"product_spec_dir": "briefs"},
        "budget_remaining_usd": 1.0,
        "loop_counter": {},
        "messages": [],
    }))
    assert "greeting template" in seen["original_product_spec"]


def test_a_long_product_spec_is_cut_at_the_configured_size(tmp_path, monkeypatch, caplog):
    from harness import graph

    class _Config:
        spec_review_product_spec_chars = 1000

    monkeypatch.setattr(graph, "get_gateway_config", lambda: _Config())
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text("# Refined")
    gw = _StubGateway(json.dumps({"followup_questions": []}), "# Revised")
    _run(gw, str(spec), "REQUIREMENTS", product_spec="a" * 1000 + "PAST_THE_CUT")
    prompt = _doc_user_prompts(gw)[0]
    assert "product spec truncated" in prompt and "PAST_THE_CUT" not in prompt
    assert "spec_review_product_spec_chars" in caplog.text


def test_requirements_injects_product_spec_and_surfaces_drops(tmp_path):
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text("# Refined spec that only mentions days_until_next")
    critique = json.dumps({
        "dropped_requirements": ["formatted next-birthday DATE not preserved"],
        "completeness": [], "followup_questions": [],
    })
    gw = _StubGateway(critique, "# Revised spec that restores the next-birthday date")
    res = _run(gw, str(spec), "REQUIREMENTS",
               product_spec="AC-1.1: show the formatted date of the next birthday")
    assert res["ok"]
    # The original product spec is injected as source-of-truth into the critique.
    prompts = _doc_user_prompts(gw)
    assert any("Original Product Spec" in p and "next birthday" in p for p in prompts)
    # Drops are surfaced on the result for callers/logging.
    assert res["dropped_requirements"] == ["formatted next-birthday DATE not preserved"]
    # The revised spec was written back to disk.
    assert "restores the next-birthday date" in spec.read_text()
    assert res["revised"]


def test_a_cut_off_rewrite_never_replaces_the_spec(tmp_path, caplog):
    class _CutOff(_StubGateway):
        async def dispatch(self, messages, role, budget_remaining_usd, **kw):
            resp, budget = await super().dispatch(messages, role, budget_remaining_usd, **kw)
            if role == NodeRole.PLANNING:
                resp.finish_reason = "length"
            return resp, budget

    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text("# Whole spec")
    gw = _CutOff(json.dumps({"followup_questions": []}), "# Whole sp")
    res = _run(gw, str(spec), "REQUIREMENTS")
    assert res["ok"] and not res["revised"]
    assert spec.read_text() == "# Whole spec"
    assert "cut off" in caplog.text


class _CutOffRewrite(_StubGateway):
    """The rewrite arrives in parts; every part but the last hits the limit."""

    def __init__(self, parts: list[str], last_reason: str = "stop") -> None:
        super().__init__(json.dumps({"followup_questions": []}), "")
        self._parts, self._last_reason = list(parts), last_reason

    async def dispatch(self, messages, role, budget_remaining_usd, **_kw):
        resp, budget = await super().dispatch(messages, role, budget_remaining_usd)
        if role == NodeRole.PLANNING:
            resp.content = self._parts.pop(0)
            resp.finish_reason = "length" if self._parts else self._last_reason
        return resp, budget


def _revise(gw, spec, planning=True):
    return asyncio.run(review_and_revise_spec(
        str(spec), "REQUIREMENTS", gateway=gw, budget_remaining_usd=1.0, user_goal="x",
        llm_dispatch_config={"continue_on_length": {"planning": planning}},
    ))


def test_a_long_cut_off_rewrite_is_continued_by_whole_lines(tmp_path):
    # Longer than the no-patch-block gate that once refused every long reply.
    body = "".join(f"- requirement number {n} stays\n" for n in range(300))
    gw = _CutOffRewrite([f"# Spec\n{body}- the half-writ", "- the half-written line\n- last line"])
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text("# Old")
    res = _revise(gw, spec)
    assert res["revised"]
    assert spec.read_text() == f"# Spec\n{body}- the half-written line\n- last line"
    follow_up = gw.calls[-1][1]
    assert follow_up[-2]["content"].endswith("- requirement number 299 stays\n")
    assert "- requirement number 299 stays" in follow_up[-1]["content"]


@pytest.mark.parametrize("second", ["", "# Spec\n## A\npart"])
def test_a_continuation_that_adds_nothing_keeps_the_old_spec(tmp_path, second):
    gw = _CutOffRewrite(["# Spec\n## A\npart", second])
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text("# Old")
    assert not _revise(gw, spec)["revised"]
    assert spec.read_text() == "# Old"


def test_continuation_follows_the_planning_flag(tmp_path):
    gw = _CutOffRewrite(["# Spec\nfirst\n", "second"])
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text("# Old")
    assert not _revise(gw, spec, planning=False)["revised"]
    assert [r for r, _ in gw.calls].count(NodeRole.PLANNING) == 1


@pytest.mark.parametrize("second, expected", [
    # carries straight on, keeping a blank line
    ("\n## B\nmore", "# Spec\n## A\nthe last complete line\n\n## B\nmore"),
    # repeats the line it had already sent
    ("the last complete line\nmore", "# Spec\n## A\nthe last complete line\nmore"),
    # wraps its reply in a fence
    ("```markdown\nmore\n```", "# Spec\n## A\nthe last complete line\nmore"),
    # starts again from the top
    ("# Spec\nrewritten", "# Spec\nrewritten"),
])
def test_document_parts_join_cleanly(second, expected):
    first = "# Spec\n## A\nthe last complete line\n"
    assert _join_document_chunks([first, second]) == expected


def test_a_short_repeated_line_is_kept():
    first = "# Spec\n```gherkin\nGiven x\n```\n"
    assert _join_document_chunks([first, "```\ncode\n```"]).count("```") == 4


def test_architecture_gate_does_not_inject_product_spec(tmp_path):
    spec = tmp_path / "SPEC_ARCHITECTURE.md"
    spec.write_text("# Architecture")
    gw = _StubGateway(json.dumps({"dropped_requirements": [], "followup_questions": []}),
                      "# Revised architecture")
    _run(gw, str(spec), "ARCHITECTURE", product_spec="anything")
    assert all("Original Product Spec" not in p for p in _doc_user_prompts(gw))


def test_requirements_without_product_spec_no_injection(tmp_path):
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text("# Refined")
    gw = _StubGateway(json.dumps({"followup_questions": []}), "# Revised")
    _run(gw, str(spec), "REQUIREMENTS", product_spec="")
    assert all("Original Product Spec" not in p for p in _doc_user_prompts(gw))


def test_architecture_gate_injects_requirements_as_source_of_truth(tmp_path):
    # Prompt defect #4: the architecture reviewer must be fed SPEC_REQUIREMENTS.md
    # so it can flag a policy the architecture contradicts (Feb-29 → March 1 in
    # the RSD vs Feb 28 in the architecture).
    (tmp_path / "SPEC_REQUIREMENTS.md").write_text(
        "R2: February 29 birthdays are observed on March 1 in non-leap years."
    )
    arch = tmp_path / "SPEC_ARCHITECTURE.md"
    arch.write_text("Feb-29 birthdays are observed on February 28 in non-leap years.")
    critique = json.dumps({
        "contradictions": ["arch says Feb 28 but requirements say March 1"],
        "followup_questions": [],
    })
    gw = _StubGateway(critique, "# Revised architecture that observes March 1")
    res = _run(gw, str(arch), "ARCHITECTURE")
    assert res["ok"]
    prompts = _doc_user_prompts(gw)
    # The requirements doc is injected as the behavioural source of truth, with
    # the contradiction instruction and its actual content.
    assert any(
        "BEHAVIOURAL SOURCE OF TRUTH" in p and "March 1" in p for p in prompts
    )


def test_architecture_gate_without_requirements_file_no_injection(tmp_path):
    # No SPEC_REQUIREMENTS.md next to the arch doc → no block (graceful).
    arch = tmp_path / "SPEC_ARCHITECTURE.md"
    arch.write_text("# Architecture")
    gw = _StubGateway(json.dumps({"followup_questions": []}), "# Revised")
    _run(gw, str(arch), "ARCHITECTURE")
    assert all(
        "BEHAVIOURAL SOURCE OF TRUTH" not in p for p in _doc_user_prompts(gw)
    )


def test_arch_doc_skill_forbids_re_deciding_requirements_policy():
    # The generation-side root cause: the architecture skill must forbid
    # re-deciding a behavioural policy the requirements already fixed.
    import pathlib
    skill = pathlib.Path("harness/skills/docgen/arch_doc.md").read_text()
    assert "Requirements are authoritative on BEHAVIOUR" in skill
    assert "NEVER re-decide" in skill
    assert "February-29" in skill or "Feb-29" in skill


# ---------------------------------------------------------------------------
# The architecture review asks for structural gaps, not restated wording
# (lumina 01a255c8: 15 "dropped" screen details every run, copied into the
# architecture by the rewrite)
# ---------------------------------------------------------------------------


def _system_prompts(gw, role):
    return [str(m[0].get("content", "")) for r, m in gw.calls if r == role]


def test_the_architecture_review_asks_for_structural_gaps(tmp_path):
    (tmp_path / "SPEC_REQUIREMENTS.md").write_text("### Story: STORY-006 — Filter by age")
    spec = tmp_path / "SPEC_ARCHITECTURE.md"
    spec.write_text("# Architecture")
    critique = json.dumps({
        "structural_gaps": ["STORY-006: no query parameter or service computes age"],
        "followup_questions": []})
    gw = _StubGateway(critique, "# Revised architecture")
    res = _run(gw, str(spec), "ARCHITECTURE")

    [system] = _system_prompts(gw, NodeRole.DOC_REVIEWER)
    assert '"structural_gaps"' in system and "dropped_requirements" not in system
    assert "never list them" in system
    assert res["structural_gaps"] == ["STORY-006: no query parameter or service computes age"]
    assert "dropped_requirements" not in res
    [revise] = [m[1]["content"] for r, m in gw.calls if r == NodeRole.PLANNING]
    assert "implements STORY-006" in revise and "Do NOT copy requirement text" in revise


def test_the_requirements_review_keeps_drop_detection(tmp_path):
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text("# Refined")
    gw = _StubGateway(json.dumps({"followup_questions": []}), "# Revised")
    _run(gw, str(spec), "REQUIREMENTS", product_spec="show the date")

    [system] = _system_prompts(gw, NodeRole.DOC_REVIEWER)
    assert '"dropped_requirements"' in system and "structural_gaps" not in system
    [revise] = [m[1]["content"] for r, m in gw.calls if r == NodeRole.PLANNING]
    assert "implements STORY-" not in revise


def test_an_architecture_critique_s_dropped_list_is_not_reported_as_drops(tmp_path, caplog):
    spec = tmp_path / "SPEC_ARCHITECTURE.md"
    spec.write_text("# Architecture")
    gw = _StubGateway(json.dumps({"dropped_requirements": ["badge text"]}), "# Revised")
    res = _run(gw, str(spec), "ARCHITECTURE")

    assert "dropped_requirements" not in res
    assert "original product spec" not in caplog.text


# lumina 01a25661: 13 of 15 "gaps" were the inside of components the
# architecture has, the architecture grew 46%, and the rewrite changed the
# architecture's rule to fit an example that broke the requirements' rule.


def test_the_inside_of_a_component_is_not_a_structural_gap(tmp_path):
    spec = tmp_path / "SPEC_ARCHITECTURE.md"
    spec.write_text("# Architecture")
    gw = _StubGateway(json.dumps({"followup_questions": []}), "# Revised")
    _run(gw, str(spec), "ARCHITECTURE")

    [system] = _system_prompts(gw, NodeRole.DOC_REVIEWER)
    assert "the behaviour is covered" in system
    assert "never gaps" in system
    [revise] = [m[1]["content"] for r, m in gw.calls if r == NodeRole.PLANNING]
    assert "smallest addition" in revise
    assert "Keep every section the critique does not name as it is" in revise


def test_the_architecture_follows_the_requirements_rules(tmp_path):
    spec = tmp_path / "SPEC_ARCHITECTURE.md"
    spec.write_text("# Architecture")
    gw = _StubGateway(json.dumps({"followup_questions": []}), "# Revised")
    _run(gw, str(spec), "ARCHITECTURE")

    [system] = _system_prompts(gw, NodeRole.DOC_REVIEWER)
    assert "REQUIREMENTS-INTERNAL:" in system
    assert "the requirements are right and the architecture must change" in system
    [revise] = [m[1]["content"] for r, m in gw.calls if r == NodeRole.PLANNING]
    assert "Never change a rule to fit an example" in revise


def test_the_growth_of_a_revised_spec_is_logged(tmp_path, caplog):
    import logging
    spec = tmp_path / "SPEC_ARCHITECTURE.md"
    spec.write_text("# Architecture\n" + "x" * 98)
    gw = _StubGateway(json.dumps({"followup_questions": []}), "# Revised\n" + "y" * 140)
    with caplog.at_level(logging.INFO):
        _run(gw, str(spec), "ARCHITECTURE")
    assert "(113 → 150 chars, +33%)" in caplog.text


def test_an_architecture_still_off_stack_after_review_is_asked_about(tmp_path, monkeypatch):
    # Review of 2026-12-08: the review's ``stack_violations`` were returned and
    # never read.
    from harness import graph

    spec = tmp_path / "SPEC_ARCHITECTURE.md"
    spec.write_text("# Architecture")

    async def _fake_review(spec_path, gate, **kwargs):
        return {"ok": True, "new_budget_usd": 0.9, "review_path": "r.md",
                "critique": {}, "token_usage_list": [],
                "stack_violations": ["root `client` declares stack `vue`"]}

    class _Config:
        doc_reviewer_primary = "stub:reviewer"
        max_doc_review_cycles = 1

    class _Gateway:
        def aggregate_tokens(self, tracker, usage):
            return tracker

    monkeypatch.setattr(graph, "review_and_revise_spec", _fake_review)
    monkeypatch.setattr(graph, "get_gateway_config", lambda: _Config())
    monkeypatch.setattr(graph, "get_gateway", lambda: _Gateway())
    delta = asyncio.run(graph.spec_review_node({
        "current_gate": "ARCHITECTURE",
        "spec_architecture_path": str(spec),
        "workspace_path": str(tmp_path),
        "harness_config": {},
        "budget_remaining_usd": 1.0,
        "loop_counter": {},
        "messages": [],
    }))
    assert delta["node_state"]["stack_violations"] == ["root `client` declares stack `vue`"]
    questions = delta["discovery_questions"]["modules"][-1]["questions"]
    assert "`vue`" in questions[0]["text"]
