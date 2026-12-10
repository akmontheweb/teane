"""Open questions about a specification are answered before it is final: by
the harness, or by a person with ``--spec-discovery true``."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from harness import cli, graph, hitl, spec_questions as sq


class _Channel:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.asked: list[str] = []

    def notes(self, message):
        self.asked.append(message)
        return self.replies.pop(0) if self.replies else ""


def _questions(*pairs):
    return [sq.Question(text, recommended=rec, basis="experience") for text, rec in pairs]


def test_questions_merge_without_repeats_critical_first():
    asked = sq.from_critiques([
        {"followup_questions": [{"text": "Which database?"},
                                {"text": "Offline or hosted?", "critical": True}]},
        {"followup_questions": [{"text": "which database", "critical": True}, "junk"]},
        None,
    ])
    merged = sq.merge(asked, limit=10)
    assert [q.text for q in merged] == ["Which database?", "Offline or hosted?"]
    assert all(q.critical for q in merged)
    assert len(sq.merge(asked, limit=1)) == 1
    assert sq.merge(asked, limit=0) == []


def test_what_the_document_marks_open_is_a_question():
    spec = ("## Open Questions\n\n- Retention period is TBD.\n- Names are unique.\n\n"
            "```\nstatus = 'TBD'\n```\n")
    assert [q.text for q in sq.marked_open(spec)] == [
        "The specification leaves this open: Retention period is TBD."]


def test_open_contradictions_are_critical_questions():
    spec = ("## Checked by hand\n\n| Story | Criterion | Kind | Why |\n|---|---|---|---|\n"
            "| STORY-001 | Empty | open-contradiction | 404 here, 200 there [as checked: abc] |\n"
            "| STORY-002 | Load | load-at-scale | 500 users |\n")
    (only,) = sq.open_contradictions(spec)
    assert only.critical and "404 here, 200 there" in only.text
    assert "as checked" not in only.text


def test_enter_accepts_the_draft_and_text_replaces_it():
    channel = _Channel("", "PostgreSQL")
    first, second = sq.ask_person(channel, "REQUIREMENTS",
                                  _questions(("Sorted how?", "By name"), ("Database?", "SQLite")))
    assert (first.text, first.by) == ("By name", sq.PERSON)
    assert (second.text, second.by) == ("PostgreSQL", sq.PERSON)
    assert "Sorted how?" in channel.asked[0] and "By name" in channel.asked[0]


def test_done_leaves_the_rest_to_the_harness():
    channel = _Channel("DONE")
    answers = sq.ask_person(channel, "REQUIREMENTS", _questions(("A?", "a"), ("B?", "b")))
    assert [(a.text, a.by) for a in answers] == [("a", sq.HARNESS), ("b", sq.HARNESS)]
    assert len(channel.asked) == 1


def test_a_blank_reply_without_a_draft_is_asked_twice_then_left_open():
    channel = _Channel()
    (answer,) = sq.ask_person(channel, "REQUIREMENTS", [sq.Question("A?")])
    assert answer.text == "" and len(channel.asked) == 2


def test_suspend_stops_with_the_answers_so_far():
    with pytest.raises(sq.Stopped) as stop:
        sq.ask_person(_Channel("yes", "SUSPEND"), "REQUIREMENTS",
                      _questions(("A?", "a"), ("B?", "b")))
    assert [a.text for a in stop.value.answers] == ["yes"]


def test_the_record_replaces_one_gates_answers(tmp_path):
    q = sq.Question("A | B?", basis="stack")
    sq.record(str(tmp_path), "REQUIREMENTS", [sq.Answer(q, "old", sq.HARNESS)])
    sq.record(str(tmp_path), "ARCHITECTURE", [sq.Answer(q, "arch", sq.PERSON)])
    path = sq.record(str(tmp_path), "REQUIREMENTS", [sq.Answer(q, "new", sq.HARNESS)])
    text = open(path, encoding="utf-8").read()
    assert "new" in text and "arch" in text and "old" not in text
    assert "A \\| B?" in text


def test_surroundings_name_the_stack_and_the_files(tmp_path):
    (tmp_path / "package.json").write_text('{"name": "x"}')
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.js").write_text("")
    seen = sq.surroundings(str(tmp_path), {"core_languages": {"backend_language": "Python"}}, 4000)
    assert "Python" in seen and '{"name": "x"}' in seen and "dep.js" not in seen
    assert sq.surroundings(str(tmp_path), {}, 0) == ""


class _Gateway:
    def __init__(self, content):
        self.content, self.prompts = content, []

    async def dispatch(self, *, messages, budget_remaining_usd, **_kw):
        self.prompts.append(messages[-1]["content"])
        return SimpleNamespace(content=self.content, usage=None), budget_remaining_usd - 0.1


def test_drafts_fill_each_question():
    questions = [sq.Question("A?"), sq.Question("B?")]
    gateway = _Gateway("```json\n" + json.dumps(
        {"answers": [{"n": 2, "answer": "SQLite", "basis": "stack"}]}) + "\n```")
    left = asyncio.run(sq.draft(
        questions, gateway=gateway, gate="REQUIREMENTS", spec_text="SPEC",
        product_spec="PRODUCT", around="AROUND", budget=1.0))
    assert left == pytest.approx(0.9)
    assert (questions[0].recommended, questions[1].recommended) == ("", "SQLite")
    assert all(part in gateway.prompts[0] for part in ("PRODUCT", "AROUND", "simplest"))


def test_a_failed_draft_changes_nothing():
    questions = [sq.Question("A?")]
    asyncio.run(sq.draft(questions, gateway=_Gateway("not json"), gate="REQUIREMENTS",
                         spec_text="S", product_spec="", around="", budget=1.0))
    assert questions[0].recommended == ""


def _answering(tmp_path, monkeypatch, *, ask_person):
    (tmp_path / "docs").mkdir()
    spec = tmp_path / "docs" / "SPEC_REQUIREMENTS.md"
    spec.write_text("# Spec\n\nRecords are stored.\n")
    handed: list[str] = []

    async def work_in(path, gate, **kw):
        handed.append(spec.read_text())
        return True, kw["budget"], None

    monkeypatch.setattr(graph, "_work_in_answers", work_in)
    gateway = _Gateway(json.dumps(
        {"answers": [{"n": 1, "answer": "SQLite", "basis": "experience"}]}))
    answered: list = []
    budget, changed = asyncio.run(cli._answer_spec_questions(
        str(spec), "REQUIREMENTS", [sq.Question("Database?")], gateway=gateway,
        config={}, budget_usd=1.0, product_spec="", ask_person=ask_person,
        budget_floor_usd=0.05, answered=answered))
    record = (tmp_path / "docs" / "SPEC_QUESTIONS.md").read_text()
    return changed, handed, record


def test_without_a_person_the_harness_answers(tmp_path, monkeypatch):
    changed, handed, record = _answering(tmp_path, monkeypatch, ask_person=False)
    assert changed
    assert "## Answers to open questions" in handed[0]
    assert "A: SQLite (harness)" in handed[0]
    assert "| Database? | SQLite | harness | experience |" in record


def test_with_a_person_their_answer_is_used(tmp_path, monkeypatch):
    hitl.set_channel(_Channel("PostgreSQL"))
    try:
        changed, handed, record = _answering(tmp_path, monkeypatch, ask_person=True)
    finally:
        hitl.reset_channel()
    assert changed and "A: PostgreSQL (person)" in handed[0]
    assert "| Database? | PostgreSQL | person | - |" in record
