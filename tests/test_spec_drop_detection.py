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


# ---------------------------------------------------------------------------
# Review of cf14b7b: what a review's rewrite may do
# ---------------------------------------------------------------------------

REQ = """# Spec

## 3. Product decisions

- R1: ids are UUIDs.

### Story: STORY-001 — Delete

**Acceptance Criteria:**

- **Scenario: Missing record**
- Given no record
- When it is deleted
- Then 404

## 9. Assumptions and Dependencies

- **ASM-001:** Single user.

## Checked by hand

| Story | Criterion | Kind | Why |
| --- | --- | --- | --- |
| STORY-001 | Missing record | open-contradiction | 400 vs 404 |
"""


def _planning_prompt(gw, index: int = 0) -> str:
    return [str(m[-1]["content"]) for role, m in gw.calls if role == NodeRole.PLANNING][index]


@pytest.mark.parametrize("revised, lost", [
    (REQ.replace("- **ASM-001:** Single user.\n", ""), "ASM-001"),
    (REQ.replace("## 3. Product decisions", "## Decisions"), "product decisions"),
    (REQ.replace("**Scenario: Missing record**", "**Scenario: Unknown record**"),
     "STORY-001: missing record"),
    (REQ.replace("| STORY-001 | Missing record | open-contradiction | 400 vs 404 |\n", ""),
     "'Checked by hand'"),
    ("# Spec\n## 3. Product decisions\n", "characters against"),
])
def test_a_rewrite_that_loses_content_is_not_written(tmp_path, caplog, revised, lost):
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text(REQ)
    res = _run(_StubGateway(json.dumps({"followup_questions": []}), revised),
               str(spec), "REQUIREMENTS")
    assert not res["revised"] and spec.read_text() == REQ
    assert any(lost in why for why in res["rewrite_refused"])
    assert "lost content" in caplog.text


def test_a_rewrite_that_keeps_everything_is_written(tmp_path):
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text(REQ)
    revised = REQ.replace("Then 404", "Then the response is HTTP 404")
    res = _run(_StubGateway(json.dumps({"followup_questions": []}), revised),
               str(spec), "REQUIREMENTS")
    assert res["revised"] and spec.read_text() == revised.strip()


def test_the_requirements_rewrite_keeps_rules_and_answers_no_questions(tmp_path):
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text(REQ)
    critique = {"ambiguity": ["is it soft delete?"],
                "followup_questions": [{"id": "R1", "text": "Soft or hard delete?"}]}
    gw = _StubGateway(json.dumps(critique), REQ)
    _run(gw, str(spec), "REQUIREMENTS")
    prompt = _planning_prompt(gw)
    assert "Never change a rule to fit an example" in prompt
    assert "do not invent a decision" in prompt
    assert "Soft or hard delete?" not in prompt and "followup_questions" not in prompt
    assert "is it soft delete?" in prompt


def test_the_architecture_rewrite_gets_the_requirements_and_only_its_items(tmp_path):
    (tmp_path / "SPEC_REQUIREMENTS.md").write_text(REQ)
    spec = tmp_path / "SPEC_ARCHITECTURE.md"
    spec.write_text("# Architecture\n\n## Components\n\n- api\n")
    critique = {"structural_gaps": ["STORY-001: no owner for deletion"],
                "contradictions": ["the api uses integer ids",
                                   "REQUIREMENTS-INTERNAL: an example uses 400"],
                "ambiguity": ["how big is the cache?"],
                "followup_questions": [{"id": "R1", "text": "Which cloud?"}]}
    gw = _StubGateway(json.dumps(critique), "# Architecture\n\n## Components\n\n- api\n- delete\n")
    _run(gw, str(spec), "ARCHITECTURE")
    prompt = _planning_prompt(gw)
    assert "no owner for deletion" in prompt and "integer ids" in prompt
    assert "Requirements Specification" in prompt and "ASM-001" in prompt
    for absent in ("REQUIREMENTS-INTERNAL: an example", "how big is the cache?", "Which cloud?"):
        assert absent not in prompt


def test_a_long_requirements_document_keeps_its_assumptions_and_hand_checks(
        tmp_path, monkeypatch, caplog):
    from harness import graph

    class _Config:
        spec_review_requirements_chars = 4000

    monkeypatch.setattr(graph, "get_gateway_config", lambda: _Config())
    long = REQ.replace("## 9. Assumptions", "".join(
        f"\n### Story: STORY-{n:03d} — Filler\n\nWords {'x' * 200}\n"
        for n in range(2, 60)) + "\n## 9. Assumptions")
    (tmp_path / "SPEC_REQUIREMENTS.md").write_text(long)
    spec = tmp_path / "SPEC_ARCHITECTURE.md"
    spec.write_text("# Architecture\n")
    gw = _StubGateway(json.dumps({"followup_questions": []}), "# Architecture\n")
    _run(gw, str(spec), "ARCHITECTURE")
    prompt = _doc_user_prompts(gw)[0]
    assert "ASM-001" in prompt and "400 vs 404" in prompt
    assert "characters of the requirements are not shown" in prompt
    assert "spec_review_requirements_chars" in caplog.text


def test_the_json_repair_asks_for_the_keys_the_review_uses(tmp_path):
    seen = {}

    class _Broken(_StubGateway):
        async def dispatch(self, messages, role, budget_remaining_usd, **kw):
            if role == NodeRole.DOC_REVIEWER and len(self.calls) == 1:
                seen["repair"] = "\n".join(str(m.get("content")) for m in messages)
            return await super().dispatch(messages, role, budget_remaining_usd, **kw)

    spec = tmp_path / "SPEC_ARCHITECTURE.md"
    spec.write_text("# A\n")
    _run(_Broken("not json {", "# A\n"), str(spec), "ARCHITECTURE")
    assert "'structural_gaps'" in seen["repair"] and "'issues'" not in seen["repair"]


# Review of cf14b7b: the discovery flow keeps the reviewed specification and
# checks it.


def test_discovery_answers_are_added_to_the_reviewed_spec(tmp_path):
    from harness.graph import write_spec_node

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "SPEC_REQUIREMENTS.md").write_text(REQ)
    messages = [{"role": "user", "content": "old answer"},
                {"role": "user", "content": "Soft delete, please."}]
    out = asyncio.run(write_spec_node({
        "current_gate": "REQUIREMENTS", "workspace_path": str(tmp_path),
        "messages": messages,
        "loop_counter": {"review_spec:REQUIREMENTS": 1,
                         "spec_written_messages:REQUIREMENTS": 1},
    }))
    written = (docs / "SPEC_REQUIREMENTS.md").read_text()
    assert written.startswith(REQ.rstrip("\n"))
    assert "## Answers from the discovery interview" in written
    assert "Soft delete, please." in written and "old answer" not in written
    assert out["loop_counter"]["spec_written_messages:REQUIREMENTS"] == 2


def _discovery_state(tmp_path, gate="REQUIREMENTS", **extra):
    return {"current_gate": gate, "workspace_path": str(tmp_path),
            "spec_requirements_path": str(tmp_path / "SPEC_REQUIREMENTS.md"),
            "spec_architecture_path": str(tmp_path / "SPEC_ARCHITECTURE.md"),
            "harness_config": {}, "budget_remaining_usd": 1.0,
            "loop_counter": {}, "messages": [], **extra}


def _stub_review(monkeypatch, critique):
    from harness import graph

    async def _fake_review(spec_path, gate, **kwargs):
        return {"ok": True, "new_budget_usd": 0.9, "review_path": "r.md",
                "critique": critique, "token_usage_list": [], "stack_violations": []}

    class _Config:
        doc_reviewer_primary = "stub:reviewer"
        max_doc_review_cycles = 1

    class _Gateway:
        def aggregate_tokens(self, tracker, usage):
            return tracker

    monkeypatch.setattr(graph, "review_and_revise_spec", _fake_review)
    monkeypatch.setattr(graph, "get_gateway_config", lambda: _Config())
    monkeypatch.setattr(graph, "get_gateway", lambda: _Gateway())


def test_each_document_has_its_own_review_cycles(tmp_path, monkeypatch):
    from harness import graph

    _stub_review(monkeypatch, {})
    (tmp_path / "SPEC_ARCHITECTURE.md").write_text("# A")
    delta = asyncio.run(graph.spec_review_node(_discovery_state(
        tmp_path, "ARCHITECTURE",
        loop_counter={"review_spec": 1, "review_spec:REQUIREMENTS": 1})))
    assert not delta["node_state"]["skipped"]
    assert delta["loop_counter"]["review_spec:ARCHITECTURE"] == 1


@pytest.mark.parametrize("followups, checked", [([], True), (["ask"], False)])
def test_the_requirements_are_checked_before_the_gate(tmp_path, monkeypatch, followups, checked):
    from harness import graph, spec_check

    (tmp_path / "SPEC_REQUIREMENTS.md").write_text(REQ)
    critique = {"followup_questions": [{"id": "R1", "text": q} for q in followups]}
    _stub_review(monkeypatch, critique)
    seen = []

    async def _check(path, gateway, budget, **kw):
        seen.append((path, budget, kw["decide_conflicts"]))
        return spec_check.CheckResult(budget_remaining_usd=budget - 0.3)

    monkeypatch.setattr(spec_check, "check_spec", _check)
    delta = asyncio.run(graph.spec_review_node(_discovery_state(tmp_path)))
    if checked:
        assert seen == [(str(tmp_path / "SPEC_REQUIREMENTS.md"), 0.9, True)]
        assert delta["budget_remaining_usd"] == pytest.approx(0.6)
    else:
        assert seen == [] and delta["budget_remaining_usd"] == 0.9


# Review of the cf14b7b fixes.


@pytest.mark.parametrize("revised", [
    REQ.replace("— Delete", "— Delete").replace("Missing record", "Missing   record"),
    REQ.replace("## 3. Product decisions", "## 3. **Product decisions**"),
    REQ.replace("## Checked by hand", "## **Checked by hand**"),
    REQ.replace("STORY-001", "STORY-1"),
])
def test_restyling_is_not_a_loss(revised):
    from harness.graph import _rewrite_losses
    assert _rewrite_losses(REQ, revised, "REQUIREMENTS") == []
    amp = REQ.replace("Product decisions", "Product & decisions")
    assert _rewrite_losses(amp, amp.replace("&", "and"), "REQUIREMENTS") == []


def test_curly_quotes_straightened_are_not_a_loss():
    from harness.graph import _rewrite_losses
    curly = REQ.replace("Missing record", "Today’s record")
    assert _rewrite_losses(curly, curly.replace("’", "'"), "REQUIREMENTS") == []


def test_ids_with_a_qualifier_and_ids_only_in_the_matrix():
    from harness.graph import _rewrite_losses
    spec = REQ + "\n### NFR-SEC-001 — Encrypt\n\nAll data at rest is encrypted.\n"
    assert "NFR-SEC-001" in " ".join(_rewrite_losses(
        spec, REQ + "\n" + "x" * 80, "REQUIREMENTS"))
    matrix = "\n## 8. Traceability Matrix\n\n| FEAT-009 | STORY-001 |\n"
    assert "FEAT-009" in " ".join(_rewrite_losses(
        REQ.replace("- R1", "### FEAT-009 Things\n\n- R1") + matrix,
        REQ + "\n" + "y" * 40 + matrix, "REQUIREMENTS"))


def test_the_architecture_may_drop_a_copied_requirement():
    from harness.graph import _rewrite_losses
    arch = ("# A\n\n## Components\n\n- api (STORY-001)\n- FR-007: the full rule text copied here\n"
            + "- a component described at length\n" * 10)
    assert _rewrite_losses(arch, arch.replace("- FR-007: the full rule text copied here",
                                              "- rules: see FR list"), "ARCHITECTURE") == []


def test_a_transcript_becomes_a_spec_without_its_interview_headings():
    from harness.graph import _rewrite_losses
    transcript = ("# Requirements Specification\n\n*Auto-generated from exhaustive "
                  "discovery process.*\n\n## Discovery Questions\n\n### USER\nan app\n")
    assert _rewrite_losses(transcript, "# Requirements\n\n## Scope\n\nAn app for birthdays, "
                           "its people and their days.\n", "REQUIREMENTS") == []


def test_answers_are_worked_in_once_no_review_is_left(tmp_path, monkeypatch):
    from harness import graph

    answered = REQ + "\n## Answers from the discovery interview\n\n### USER\nSoft delete.\n"
    (tmp_path / "SPEC_REQUIREMENTS.md").write_text(answered)
    worked = REQ.replace("- R1: ids are UUIDs.", "- R1: ids are UUIDs.\n- R2: deletion is soft.")

    class _Gw(_StubGateway):
        def aggregate_tokens(self, tracker, usage):
            return tracker

    gw = _Gw("{}", worked)

    class _Config:
        doc_reviewer_primary = "stub:reviewer"
        max_doc_review_cycles = 1

    monkeypatch.setattr(graph, "get_gateway_config", lambda: _Config())
    monkeypatch.setattr(graph, "get_gateway", lambda: gw)
    from harness import spec_check

    async def _check(path, gateway, budget, **kw):
        return spec_check.CheckResult(budget_remaining_usd=budget)

    monkeypatch.setattr(spec_check, "check_spec", _check)
    delta = asyncio.run(graph.spec_review_node(_discovery_state(
        tmp_path, loop_counter={"review_spec:REQUIREMENTS": 1})))
    assert (tmp_path / "SPEC_REQUIREMENTS.md").read_text() == worked.strip()
    assert delta["budget_remaining_usd"] == pytest.approx(0.99)
    assert "work each answer" in gw.calls[0][1][-1]["content"].lower()


def test_a_review_that_fails_still_charges_its_spend(tmp_path, monkeypatch):
    from harness import graph

    (tmp_path / "SPEC_ARCHITECTURE.md").write_text("# A")

    async def _fail(spec_path, gate, **kw):
        return {"ok": False, "new_budget_usd": 0.7}

    _stub_review(monkeypatch, {})
    monkeypatch.setattr(graph, "review_and_revise_spec", _fail)
    delta = asyncio.run(graph.spec_review_node(_discovery_state(tmp_path, "ARCHITECTURE")))
    assert delta["budget_remaining_usd"] == 0.7


# Review of the cf14b7b fixes, second round: the architecture uses the
# requirements' names.

_CONTRACT_REQ = (
    "# Requirements\n\n## 3. Rules\n\n- A repeated id is reported as `DUPLICATE_ID`.\n"
    "- `sort` is `alpha_asc` or `calendar_asc`; `age_group` is `50_69`.\n"
    "\n## 8. Traceability Matrix\n\n| `ghost_name` | STORY-001 |\n")
_ARCH0 = "# Architecture\n\n## Components\n\n- api: sorts by `name_asc`\n" + "- a component\n" * 6


class _Sequence(_StubGateway):
    def __init__(self, critique_json, revised):
        super().__init__(critique_json, revised[0])
        self._seq = list(revised)

    async def dispatch(self, messages, role, budget_remaining_usd, **_kw):
        self.calls.append((role, messages))
        if role == NodeRole.DOC_REVIEWER:
            return _Resp(self._critique), budget_remaining_usd - 0.01
        text = self._seq.pop(0) if len(self._seq) > 1 else self._seq[0]
        return _Resp(text), budget_remaining_usd - 0.01


def _contract_setup(tmp_path):
    (tmp_path / "SPEC_REQUIREMENTS.md").write_text(_CONTRACT_REQ)
    spec = tmp_path / "SPEC_ARCHITECTURE.md"
    spec.write_text(_ARCH0)
    return spec


def test_contract_gaps_are_certain_findings_for_the_rewrite(tmp_path):
    spec = _contract_setup(tmp_path)
    full = _ARCH0 + "- `DUPLICATE_ID` `alpha_asc` `calendar_asc` `50_69` `age_group`\n"
    gw = _Sequence(json.dumps({"followup_questions": []}), [full])
    _run(gw, str(spec), "ARCHITECTURE")
    first = _planning_prompt(gw)
    assert "`DUPLICATE_ID`" in first and "`50_69`" in first
    gap_line = next(ln for ln in first.splitlines() if "Requirements contract" in ln)
    assert "ghost_name" not in gap_line


def test_a_second_rewrite_adds_the_names_the_first_left_out(tmp_path):
    spec = _contract_setup(tmp_path)
    partial = _ARCH0 + "- `DUPLICATE_ID`\n"
    full = partial + "- `alpha_asc` `calendar_asc` `50_69` `age_group`\n"
    gw = _Sequence(json.dumps({"followup_questions": []}), [partial, full])
    result = _run(gw, str(spec), "ARCHITECTURE")
    assert spec.read_text().strip() == full.strip()
    assert result["contract_gaps"] == []
    assert "Names the architecture must use" in _planning_prompt(gw, -1)


def test_a_second_rewrite_that_adds_no_names_is_not_written(tmp_path):
    spec = _contract_setup(tmp_path)
    partial = _ARCH0 + "- `DUPLICATE_ID`\n"
    gw = _Sequence(json.dumps({"followup_questions": []}),
                   [partial, partial + "- more words here\n"])
    result = _run(gw, str(spec), "ARCHITECTURE")
    assert spec.read_text().strip() == partial.strip()
    assert "`alpha_asc`" in " ".join(result["contract_gaps"])


def test_no_second_rewrite_when_the_passes_are_zero(tmp_path, monkeypatch):
    from harness import graph

    class _Config:
        spec_contract_rewrite_passes = 0

    monkeypatch.setattr(graph, "get_gateway_config", lambda: _Config())
    spec = _contract_setup(tmp_path)
    gw = _Sequence(json.dumps({"followup_questions": []}), [_ARCH0 + "- `DUPLICATE_ID`\n"])
    _run(gw, str(spec), "ARCHITECTURE")
    planning = [c for c in gw.calls if c[0] != NodeRole.DOC_REVIEWER]
    assert len(planning) == 1


_ARCH_BLOCKS = (
    "# Architecture\n\n## Components\n\n" + "- a component described\n" * 12
    + '\n## Layout\n\n```json\n{"workspace_layout": {"roots": [{"path": "server", '
    '"stack": "python"}]}}\n```\n\n## Files\n\n```json\n{"files": [{"path": '
    '"server/app/main.py", "purpose": "entry"}]}\n```\n')


def test_an_architecture_rewrite_must_keep_its_machine_read_blocks():
    from harness.graph import _rewrite_losses
    prose = _ARCH_BLOCKS.split("## Layout")[0] + "## Layout\n\nsee components\n\n## Files\n\nsee components\n" + "- more words\n" * 4
    losses = " ".join(_rewrite_losses(_ARCH_BLOCKS, prose, "ARCHITECTURE"))
    assert "file inventory" in losses and "workspace_layout" in losses
    assert _rewrite_losses(_ARCH_BLOCKS, _ARCH_BLOCKS + "- one more\n", "ARCHITECTURE") == []
    renamed = _ARCH_BLOCKS.replace("server/app/main.py", "server/app/other.py")
    assert _rewrite_losses(_ARCH_BLOCKS, renamed, "ARCHITECTURE") == []
    empty = _ARCH_BLOCKS.replace('{"path": "server/app/main.py", "purpose": "entry"}', "")
    assert "inventory" in " ".join(_rewrite_losses(_ARCH_BLOCKS, empty, "ARCHITECTURE"))


def test_a_fenced_rewrite_is_unwrapped_and_a_bad_one_refused(tmp_path):
    from harness.trust import unwrap_document_fence
    doc = "# Spec\n\n## A\n\ntext\n"
    assert unwrap_document_fence(f"```markdown\n{doc}```") == doc.strip()
    part = "intro\n\n```python\nx = 1\n```\n"
    assert unwrap_document_fence(part) == part
    two = "```markdown\n# A\n\n```py\nx\n```\n\nmore\n```"
    assert unwrap_document_fence(two) == two.strip().removeprefix("```markdown\n").removesuffix("\n```")
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text(REQ)
    gw = _StubGateway(json.dumps({"followup_questions": []}), "```markdown\n" + REQ + "\n- more\n```")
    _run(gw, str(spec), "REQUIREMENTS")
    assert not spec.read_text().startswith("```")
    bad = _StubGateway(json.dumps({"followup_questions": []}), REQ + "\n### Story: STORY-001a — x\n")
    spec.write_text(REQ)
    _run(bad, str(spec), "REQUIREMENTS")
    assert spec.read_text().strip() == REQ.strip()
