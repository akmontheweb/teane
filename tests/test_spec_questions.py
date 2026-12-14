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
    merged = sq.merge(asked)
    assert [q.text for q in merged] == ["Which database?", "Offline or hosted?"]
    assert all(q.critical for q in merged)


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
    channel = _Channel("/done")
    answers = sq.ask_person(channel, "REQUIREMENTS", _questions(("A?", "a"), ("B?", "b")))
    assert [(a.text, a.by) for a in answers] == [("a", sq.HARNESS), ("b", sq.HARNESS)]
    assert len(channel.asked) == 1


def test_a_blank_reply_without_a_draft_is_asked_twice_then_left_open():
    channel = _Channel()
    (answer,) = sq.ask_person(channel, "REQUIREMENTS", [sq.Question("A?")])
    assert answer.text == "" and len(channel.asked) == 2


def test_suspend_stops_with_the_answers_so_far():
    with pytest.raises(sq.Stopped) as stop:
        sq.ask_person(_Channel("yes", "/suspend"), "REQUIREMENTS",
                      _questions(("A?", "a"), ("B?", "b")))
    assert [a.text for a in stop.value.answers] == ["yes"]


def test_the_record_updates_a_question_per_gate(tmp_path):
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


# Review of b52d2fa, 2026-12-10.


@pytest.mark.parametrize("line", [
    "- The booking is to be confirmed by the user.",
    "- The status shown is `TBC` until it is paid.",
    '- A row without a date shows "TBD".',
    "- An open question type accepts free text.",
])
def test_ordinary_requirement_words_are_not_open_questions(line):
    assert sq.marked_open(f"# Spec\n\n{line}\n") == []


@pytest.mark.parametrize("line", [
    "- Retention: to be decided.", "- Hosting is to be confirmed with the client",
    "- Open question: which currency?", "- Currency TBC",
])
def test_what_is_marked_undecided_still_is(line):
    assert len(sq.marked_open(f"# Spec\n\n{line}\n")) == 1


def test_answers_not_yet_worked_in_are_not_asked_again():
    spec = "# Spec\n\n## Answers to open questions\n\n- Q: Retention is TBD?\n  A: 1y (person)\n"
    assert sq.marked_open(spec) == []


def test_later_answers_join_the_section_already_there():
    once = sq.with_answers("# Spec\n", "- Q: A?\n  A: a (person)")
    twice = sq.with_answers(once, "- Q: B?\n  A: b (harness)")
    assert twice.count("## Answers to open questions") == 1
    assert twice.index("Q: A?") < twice.index("Q: B?")


def test_the_record_keeps_earlier_questions(tmp_path):
    root = str(tmp_path)
    sq.record(root, "REQUIREMENTS", [sq.Answer(sq.Question("A?"), "a", sq.PERSON)])
    sq.record(root, "REQUIREMENTS", [sq.Answer(sq.Question("B?"), "b", sq.HARNESS)])
    sq.record(root, "REQUIREMENTS", [])
    text = (tmp_path / "docs" / "SPEC_QUESTIONS.md").read_text()
    assert "| A? | a | person |" in text and "| B? | b | harness |" in text


def test_a_rebuild_keeps_only_what_a_person_answered(tmp_path):
    root = str(tmp_path)
    sq.record(root, "REQUIREMENTS", [
        sq.Answer(sq.Question("A | B?"), "x | y", sq.PERSON),
        sq.Answer(sq.Question("C?"), "c", sq.HARNESS)])
    kept = sq.person_answers(root)
    assert kept == [("REQUIREMENTS", "A | B?", "x | y")]
    (tmp_path / "docs" / "SPEC_QUESTIONS.md").unlink()
    sq.restart(root, kept)
    assert sq.person_answers(root) == kept
    sq.restart(root, [])
    assert not (tmp_path / "docs" / "SPEC_QUESTIONS.md").exists()


def test_an_earlier_answer_is_the_draft_and_stays_the_persons():
    question = sq.Question("Which database?", recommended="SQLite", basis="experience")
    sq.recall([question], [("REQUIREMENTS", "which database", "PostgreSQL")])
    (answer,) = sq.drafted([question])
    assert (answer.text, answer.by) == ("PostgreSQL", sq.PERSON)


def test_closed_input_stops_instead_of_accepting():
    class _Closed(_Channel):
        interrupted = True

    with pytest.raises(sq.Stopped):
        sq.ask_person(_Closed(), "REQUIREMENTS", _questions(("A?", "a")))


def test_a_closed_terminal_is_reported_by_the_channel(monkeypatch):
    def _eof(_prompt):
        raise EOFError

    monkeypatch.setattr(hitl, "_auto_approve", lambda: False)
    monkeypatch.setattr("builtins.input", _eof)
    channel = hitl.StdinChannel()
    assert channel.notes("A?") == "" and channel.interrupted


def test_recorded_answers_can_be_asked_and_fail_closed(tmp_path):
    path = tmp_path / "answers.json"
    path.write_text(json.dumps([{"prompt": "Database", "answer": "SQLite"}]))
    channel = hitl.FileChannel(str(path))
    assert channel.can_ask() and not channel.is_interactive()
    with pytest.raises(hitl.HitlChannelUnavailable):
        channel.notes("Something else?")


def test_a_draft_reply_cut_short_keeps_the_rows_it_has():
    questions = [sq.Question("A?"), sq.Question("B?")]
    gateway = _Gateway('{"answers": [{"n": 1, "answer": "yes", "basis": "stack"}, {"n": 2, "ans')
    asyncio.run(sq.draft(questions, gateway=gateway, gate="REQUIREMENTS",
                         spec_text="S", product_spec="", around="", budget=1.0))
    assert [q.recommended for q in questions] == ["yes", ""]


_OPEN_ROW = (
    "# Spec\n\nRecords are stored.\n\n## Checked by hand\n\n"
    "| Story | Criterion | Kind | Why |\n|---|---|---|---|\n"
    "| STORY-001 | Empty | open-contradiction | 404 here, 200 there |\n"
    "| STORY-002 | Load | load-at-scale | 500 users |\n")


@pytest.mark.parametrize("worked_in", [True, False])
def test_an_answered_contradiction_is_no_longer_open(tmp_path, monkeypatch, worked_in):
    (tmp_path / "docs").mkdir()
    spec = tmp_path / "docs" / "SPEC_REQUIREMENTS.md"
    spec.write_text(_OPEN_ROW)

    async def work_in(path, gate, **kw):
        return worked_in, kw["budget"], None

    monkeypatch.setattr(graph, "_work_in_answers", work_in)
    gateway = _Gateway(json.dumps({"answers": [{"n": 1, "answer": "200", "basis": "stack"}]}))
    asyncio.run(cli._answer_spec_questions(
        str(spec), "REQUIREMENTS", sq.open_contradictions(_OPEN_ROW), gateway=gateway,
        config={}, budget_usd=1.0, product_spec="", ask_person=False,
        budget_floor_usd=0.05, answered=[]))
    from harness import spec_criteria
    left = [r.title for r in spec_criteria.parse_hand_checks(spec.read_text())]
    # Not worked in, the text still contradicts itself and the row stays.
    assert left == (["Load"] if worked_in else ["Empty", "Load"])
    assert "A: 200 (harness)" in spec.read_text()


def test_the_answers_do_not_count_against_the_size_of_a_rewrite():
    body = "# Spec\n\n" + "Records are stored for later reading.\n" * 40
    answered = sq.with_answers(body, "- Q: How long?\n  A: one year (harness)\n" * 40)
    assert graph._rewrite_losses(answered, body, "REQUIREMENTS") == []


def test_the_interviews_answers_reach_the_document():
    lines = "\n".join(graph._discovery_sections([
        {"role": "user", "content": "Run discovery on this."},
        {"role": "user", "content": "[Discovery Response - REQUIREMENTS] (Round 1):\n"
                                    "  - Q1: Database? → PostgreSQL"}]))
    assert "PostgreSQL" in lines and "Run discovery" not in lines


def test_without_the_flag_the_harness_answers_the_interview(tmp_path, monkeypatch):
    monkeypatch.setattr(graph, "get_gateway", lambda: None)
    monkeypatch.setattr(cli, "discovery_interview_loop",
                        lambda _state: pytest.fail("nobody is to be asked"))
    out = asyncio.run(cli.discovery_interview_node({
        "harness_answers_discovery": True, "current_gate": "REQUIREMENTS",
        "workspace_path": str(tmp_path), "messages": [], "node_state": {},
        "budget_remaining_usd": 1.0,
        "discovery_questions": {"modules": [{"name": "Data", "questions": [
            {"id": "Q1", "text": "Database?", "suggested_answer": "SQLite", "critical": True},
            {"id": "Q2", "text": "Sort order?"}]}]},
    }))
    said = out["messages"][-1]["content"]
    assert "Database? → SQLite (harness)" in said and "Sort order? →" in said
    assert out["node_state"]["discovery_complete"]
    assert graph.route_after_discovery(
        {"node_state": out["node_state"], "current_gate": "REQUIREMENTS"}) == "write_spec_node"
    assert "| Database? | SQLite | harness |" in (
        tmp_path / "docs" / "SPEC_QUESTIONS.md").read_text()


def test_a_person_is_asked_about_a_reused_architecture(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    arch = tmp_path / "docs" / "SPEC_ARCHITECTURE.md"
    arch.write_text("# Architecture\n\nHosting is TBD.\n")
    asked = []

    async def answer(path, gate, questions, **kw):
        asked.extend((gate, q.text, kw["ask_person"]) for q in questions)
        return kw["budget_usd"], False

    monkeypatch.setattr(cli, "_answer_spec_questions", answer)
    asyncio.run(cli._reusable_architecture(
        arch.read_text(), requirements_path=str(tmp_path / "docs" / "SPEC_REQUIREMENTS.md"),
        output_dir=str(tmp_path / "docs"), gateway=None, budget_usd=1.0, config={},
        low_budget_skip_usd=0.05, user_goal="", ask_person=True))
    assert [(g, p) for g, _t, p in asked] == [("ARCHITECTURE", True)]


@pytest.mark.parametrize("ask_person, modes", [
    # The check decides, the harness answers what it left, and it is read again.
    (False, [(True, False), (True, False)]),
    # Conflicts are the person's: asked, and a new one asked once more.
    (True, [(False, True), (False, True), (False, True)]),
])
def test_who_settles_the_contradictions(tmp_path, monkeypatch, ask_person, modes):
    (tmp_path / "docs").mkdir()
    spec = tmp_path / "docs" / "SPEC_REQUIREMENTS.md"
    spec.write_text(_OPEN_ROW)
    seen: list = []
    asked: list = []
    found = iter(["Empty", "Newer", "Newest"])

    async def check(path, gateway, config, budget, **kw):
        seen.append((kw["decide_conflicts"], kw.get("ask_conflicts", False)))
        spec.write_text(_OPEN_ROW.replace("| Empty |", f"| {next(found)} |"))
        return budget

    async def answer(path, gate, questions, **kw):
        asked.append([q.row[1] for q in questions])
        kw["answered"].extend(sq.Answer(q, "x", sq.PERSON) for q in questions)
        return kw["budget_usd"], bool(questions)

    monkeypatch.setattr(cli, "_check_requirements_spec", check)
    monkeypatch.setattr(cli, "_answer_spec_questions", answer)
    asyncio.run(cli._settle_contradictions(
        str(spec), gateway=None, config={}, budget_usd=1.0, product_spec="",
        ask_person=ask_person, budget_floor_usd=0.05, answered=[]))
    assert seen == modes
    assert asked == ([["Empty"], ["Newer"]] if ask_person else [["Empty"]])


def test_a_manual_edit_at_the_gate_is_not_a_refinement(tmp_path, monkeypatch):
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text("# Spec\n")

    class _Manual:
        def prompt(self, *_a, **_kw):
            return "m"

        def wait_for_manual_edit(self, _path):
            pass

    monkeypatch.setattr(cli, "_gatekeeper_auto_approves", lambda **_kw: False)
    hitl.set_channel(_Manual())
    try:
        out = cli.human_gatekeeper_node({
            "current_gate": "REQUIREMENTS", "spec_requirements_path": str(spec),
            "workspace_path": str(tmp_path), "messages": [],
            "loop_counter": {"gate_requirements": 2}})
    finally:
        hitl.reset_channel()
    assert out["loop_counter"]["gate_requirements"] == 2


@pytest.mark.parametrize("line", [
    "- Hosting: to be decided by the product owner", "- Date to be confirmed by the client",
    "- Pricing is to be determined before launch", "- The layout is to be decided during design",
    "- Open question for the client: which currency?",
])
def test_open_points_that_say_who_or_when(line):
    assert len(sq.marked_open(f"# Spec\n\n{line}\n")) == 1


def test_a_channel_lost_part_way_keeps_the_answers(tmp_path):
    class _Lost(_Channel):
        def notes(self, message):
            if self.asked:
                raise hitl.HitlChannelUnavailable("webhook gone")
            return super().notes(message)

    with pytest.raises(sq.Stopped) as stop:
        sq.ask_person(_Lost("yes"), "REQUIREMENTS", _questions(("A?", "a"), ("B?", "b")))
    assert [a.text for a in stop.value.answers] == ["yes"]


@pytest.mark.parametrize("basis, expected", [
    ("experience", "PostgreSQL"),   # their answer stands
    ("product spec", "SQLite"),     # the product specification has changed since
])
def test_an_earlier_answer_yields_only_to_the_product_spec(basis, expected):
    question = sq.Question("Database?", recommended="SQLite", basis=basis)
    sq.recall([question], [("REQUIREMENTS", "Database?", "PostgreSQL")], "# Product v2")
    assert question.recommended == expected
    # Either way the person's own answer is in front of them.
    assert "PostgreSQL" in question.recommended + question.basis


def test_closed_input_accepts_nothing_in_the_interview():
    class _Closed(_Channel):
        interrupted = True

    assert cli._ask_one_discovery_question(_Closed(), "Q1", "SQLite", False) == ("", "SUSPEND")


def test_a_contradiction_on_a_story_quotes_both_statements():
    from harness import spec_check

    rows = spec_check._hand_rows("# S\n", [spec_check.Finding(
        kind=spec_check.CONFLICT, story_key="STORY-002", title="Leap day",
        quote_a="shows on 28 February", quote_b="shows on 1 March",
        example="born 29 February", outcome=spec_check.OPEN)], {}, "")
    (question,) = sq.open_contradictions(
        spec_check.spec_criteria.write_hand_checks("# S\n", rows))
    assert "28 February" in question.text and "1 March" in question.text


def test_words_that_were_commands_are_answers():
    answers = sq.ask_person(_Channel("done", "skip", "SUSPEND"), "REQUIREMENTS",
                            _questions(("A?", "a"), ("B?", "b"), ("C?", "c")))
    assert [(a.text, a.by) for a in answers] == [
        ("done", sq.PERSON), ("skip", sq.PERSON), ("SUSPEND", sq.PERSON)]


def test_a_contradiction_is_recognised_in_other_words(tmp_path):
    first = sq.Question("STORY-002 Leap day: these cannot both hold. one example Which is right?")
    again = sq.Question("STORY-002 Leap day: these cannot both hold. another Which is right?",
                        recommended="1 March", basis="experience")
    sq.record(str(tmp_path), "REQUIREMENTS", [sq.Answer(first, "28 February", sq.PERSON)])
    sq.recall([again], sq.person_answers(str(tmp_path)))
    assert (again.recommended, again.basis) == ("28 February", sq.EARLIER)


@pytest.mark.parametrize("spec_now, expected", [
    ("spec v1", "PostgreSQL"),   # unchanged since: no draft can overrule them
    ("spec v2", "SQLite"),       # changed, and the draft says it decides
])
def test_only_a_changed_product_spec_overrules_a_person(tmp_path, spec_now, expected):
    ws = str(tmp_path)
    sq.record(ws, "REQUIREMENTS", [sq.Answer(
        sq.Question("Database?"), "PostgreSQL", sq.PERSON)], product_spec="spec v1")
    sq.restart(ws, sq.person_answers(ws))  # a rebuild keeps what it was for
    question = sq.Question("Database?", recommended="SQLite", basis="product spec")
    sq.recall([question], sq.person_answers(ws), spec_now)
    assert question.recommended == expected
    # Applied by the harness, it is still on record as theirs.
    sq.record(ws, "REQUIREMENTS", sq.drafted([question]), product_spec=spec_now)
    assert [d[2] for d in sq.person_answers(ws)] == ["PostgreSQL"]


def test_every_question_is_drafted_a_call_at_a_time():
    gateway = _Gateway('{"answers": [{"n": 1, "answer": "x"}, {"n": 2, "answer": "y"}]}')
    questions = [sq.Question(f"Q{i}?") for i in range(5)]
    asyncio.run(sq.draft(
        questions, gateway=gateway, gate="REQUIREMENTS", spec_text="", product_spec="",
        around="", budget=1.0, per_call=2))
    assert len(gateway.prompts) == 3 and all(q.recommended for q in questions)


def test_a_stopped_run_is_taken_up_by_the_next(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    spec = tmp_path / "docs" / "SPEC_REQUIREMENTS.md"
    spec.write_text("# Requirements\n")

    async def not_worked_in(*_a, **_kw):
        return False, 1.0, None

    monkeypatch.setattr(graph, "_work_in_answers", not_worked_in)

    def run(channel, questions, ask_person):
        monkeypatch.setattr(hitl, "get_channel", lambda: channel)
        return asyncio.run(cli._answer_spec_questions(
            str(spec), "REQUIREMENTS", questions, gateway=_Gateway('{"answers": []}'),
            config={}, budget_usd=0.0, product_spec="", ask_person=ask_person,
            budget_floor_usd=1.0, answered=[]))

    with pytest.raises(sq.Stopped):
        run(_Channel("PostgreSQL", "/suspend"),
            [sq.Question("Database?"), sq.Question("Currency?")], True)
    assert "PostgreSQL" not in spec.read_text()
    # The next run reuses the document and raises neither question again.
    second = _Channel("GBP")
    run(second, [], True)
    assert len(second.asked) == 1 and "Currency?" in second.asked[0]
    assert "PostgreSQL" in spec.read_text() and "GBP" in spec.read_text()
    assert run(_Channel(), [], True)[1] is False  # nothing left


def test_the_interview_shows_its_question_and_records_the_answer(tmp_path, monkeypatch):
    channel = _Channel("Blue")
    monkeypatch.setattr(hitl, "get_channel", lambda: channel)
    cli.discovery_interview_loop({
        "current_gate": "REQUIREMENTS", "workspace_path": str(tmp_path),
        "messages": [], "node_state": {},
        "discovery_questions": {"modules": [{"name": "M", "questions": [
            {"id": "Q1", "text": "Which colour?", "suggested_answer": "Red"}]}]}})
    assert "Which colour?" in channel.asked[0] and "Red" in channel.asked[0]
    assert [(d[1], d[2]) for d in sq.person_answers(str(tmp_path))] == [
        ("Which colour?", "Blue")]


def test_long_interview_answers_reach_the_specification():
    response = "[Discovery Response - REQUIREMENTS] x\n" + "- Q → A\n" * 600 + "- last"
    sections = graph._discovery_sections([{"role": "user", "content": response}])
    assert "- last" in "\n".join(sections)


@pytest.mark.parametrize("harness_answers, asked", [(False, True), (True, False)])
def test_who_decides_a_contradiction_found_at_the_gate(
        tmp_path, monkeypatch, harness_answers, asked):
    seen: list = []

    async def settle(spec_path, **kw):
        seen.append(kw["ask_person"])
        raise sq.Stopped("stopped")

    async def check(*_a, **kw):
        return type("R", (), {"budget_remaining_usd": 1.0})()

    monkeypatch.setattr(cli, "_settle_contradictions", settle)
    from harness import spec_check

    monkeypatch.setattr(spec_check, "check_spec", check)
    monkeypatch.setattr(hitl, "get_channel", lambda: type("C", (), {"can_ask": lambda s: True})())
    spec = tmp_path / "s.md"
    spec.write_text("# S\n")
    _budget, stopped = asyncio.run(graph._check_for_gate(
        {"harness_answers_discovery": harness_answers}, str(spec), object(), 1.0))
    assert (seen == [True], stopped) == (asked, asked)
    assert graph.route_after_requirements_check(
        {"node_state": dict(graph._SUSPENDED_AT_CHECK)}) == "__end__"


def test_without_a_product_spec_a_persons_answer_stands():
    question = sq.Question("Database?", recommended="SQLite", basis="product spec")
    sq.recall([question], [("REQUIREMENTS", "Database?", "PostgreSQL")])
    assert question.recommended == "PostgreSQL"


@pytest.mark.parametrize("gate_pending, then", [
    (True, "human_gatekeeper_node"),   # stopped before the gate was shown
    (False, "architecture_discovery_node"),
])
def test_a_resumed_check_runs_before_the_run_goes_on(gate_pending, then):
    # Review of b9cff8a: the resume showed the gate only, and an approval
    # went on with the contradiction undecided.
    updates: list = []

    class _Graph:
        async def aget_state(self, _config):
            return SimpleNamespace(next=(), values={
                "current_gate": "REQUIREMENTS",
                "node_state": {**graph._SUSPENDED_AT_CHECK, "gate_pending": gate_pending}})

        async def aupdate_state(self, _config, update, as_node):
            updates.append((update, as_node))

    asyncio.run(graph._rewind_suspended_checkpoint(_Graph(), {}))
    ((update, as_node),) = updates
    state = {"current_gate": "REQUIREMENTS", "node_state": update["node_state"]}
    assert as_node == "human_gatekeeper_node"
    assert graph.route_after_gatekeeper(state) == "requirements_check_node"
    checked = asyncio.run(graph.requirements_check_node(state))
    assert graph.route_after_requirements_check(
        {"node_state": checked["node_state"]}) == then


def test_a_stop_keeps_the_answers_carried_from_the_other_document(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    spec = docs / "SPEC_ARCHITECTURE.md"
    spec.write_text("# A\n")
    monkeypatch.setattr(hitl, "get_channel", lambda: _Channel("/suspend"))

    async def _draft(*_a, **kw):
        return kw["budget"]

    monkeypatch.setattr(sq, "draft", _draft)
    carried = [sq.Answer(sq.Question("Currency?"), "GBP", sq.PERSON)]
    with pytest.raises(sq.Stopped):
        asyncio.run(cli._answer_spec_questions(
            str(spec), "ARCHITECTURE", _questions(("Cache?", "none")), gateway=object(),
            config={}, budget_usd=1.0, product_spec="", ask_person=True,
            budget_floor_usd=0.0, answered=[], carried=carried))
    still_open, given = sq.pending(str(tmp_path), "ARCHITECTURE", "# A\n")
    assert [q.text for q in still_open] == ["Cache?"]
    assert [(a.question.text, a.text) for a in given] == [("Currency?", "GBP")]


def test_what_a_stop_left_marked_in_the_text_is_taken_up(tmp_path):
    spec = "## Notes\n\n- Retention period is TBD.\n"
    (question,) = sq.marked_open(spec)
    sq.note_open(str(tmp_path), "REQUIREMENTS", [question])
    still_open, _given = sq.pending(str(tmp_path), "REQUIREMENTS", spec)
    assert [q.text for q in still_open] == [question.text]
    assert sq.pending(str(tmp_path), "REQUIREMENTS", "## Notes\n\n- Kept 30 days.\n")[0] == []


def test_a_suspended_interview_keeps_what_was_answered(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, "get_channel", lambda: _Channel("GBP", "/suspend"))
    out = cli.discovery_interview_loop({
        "current_gate": "REQUIREMENTS", "workspace_path": str(tmp_path),
        "messages": [], "node_state": {},
        "discovery_questions": {"modules": [{"name": "m", "questions": [
            {"id": "Q1", "text": "Which currency?"},
            {"id": "Q2", "text": "Which database?"}]}]}})
    assert "Which currency? → GBP" in out["messages"][-1]["content"]
    assert [q["id"] for m in out["discovery_questions"]["modules"]
            for q in m["questions"]] == ["Q2"]


class _Scripted:
    """A gateway that answers each call with the next reply."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    async def dispatch(self, *, messages, budget_remaining_usd, **_kw):
        self.prompts.append(messages[-1]["content"])
        return (SimpleNamespace(content=self.replies.pop(0), usage=None),
                budget_remaining_usd - 0.1)


def _answers(*rows):
    return json.dumps({"answers": [
        {"n": n, "answer": a, "basis": "experience"} for n, a in rows]})


def _verdicts(*rows):
    return json.dumps({"verdicts": [
        {"n": n, "contradicts": c, "quote": q} for n, c, q in rows]})


_PRODUCT = "One-click CSV and vCard import/export to avoid vendor lock-in."
_QUESTION = "Should import/export have a UI story or are API endpoints sufficient?"


def _draft(questions, gateway, product_spec=_PRODUCT):
    return asyncio.run(sq.draft(
        questions, gateway=gateway, gate="REQUIREMENTS", spec_text="SPEC",
        product_spec=product_spec, around="", budget=1.0))


def test_an_answer_that_defers_what_the_product_spec_asks_for_is_asked_again():
    """Run 01a269ec: 'the one-click UI can be deferred' was accepted although
    the product specification asks for one-click import and export."""
    questions = [sq.Question(_QUESTION)]
    gateway = _Scripted(
        _answers((1, "API endpoints are sufficient; the one-click UI is deferred.")),
        _verdicts((1, True, "One-click CSV and vCard import/export")),
        _answers((1, "Build the one-click import and export controls in the UI.")),
        _verdicts((1, False, "")),
    )
    left = _draft(questions, gateway)
    assert questions[0].recommended == "Build the one-click import and export controls in the UI."
    assert "was refused" in gateway.prompts[2] and "deferred" in gateway.prompts[2]
    assert left == pytest.approx(0.6)


def test_an_answer_that_still_takes_it_away_is_left_open():
    questions = [sq.Question(_QUESTION)]
    gateway = _Scripted(
        _answers((1, "Defer the UI.")),
        _verdicts((1, True, "One-click")),
        _answers((1, "Postpone the UI to a later release.")),
        _verdicts((1, True, "One-click")),
    )
    _draft(questions, gateway)
    assert questions[0].recommended == "" and questions[0].basis == ""


def test_an_answer_that_settles_what_is_open_is_not_checked_twice():
    questions = [sq.Question("Hard or soft delete?")]
    gateway = _Scripted(_answers((1, "Hard delete.")))
    _draft(questions, gateway)
    assert questions[0].recommended == "Hard delete." and len(gateway.prompts) == 1


def test_a_deferral_the_product_spec_does_not_contradict_is_kept():
    questions = [sq.Question("Is search required now?")]
    gateway = _Scripted(
        _answers((1, "Defer search to a later release.")),
        _verdicts((1, False, "")),
    )
    _draft(questions, gateway)
    assert questions[0].recommended == "Defer search to a later release."


def test_without_a_product_spec_nothing_is_checked():
    questions = [sq.Question(_QUESTION)]
    gateway = _Scripted(_answers((1, "Defer the UI.")))
    _draft(questions, gateway, product_spec="")
    assert questions[0].recommended == "Defer the UI." and len(gateway.prompts) == 1


def test_a_failed_check_keeps_the_answer():
    questions = [sq.Question(_QUESTION)]
    gateway = _Scripted(_answers((1, "Defer the UI.")), "not json")
    _draft(questions, gateway)
    assert questions[0].recommended == "Defer the UI."


def test_a_persons_earlier_answer_is_not_second_guessed():
    questions = [sq.Question(_QUESTION, recommended="Defer the UI.", basis=sq.EARLIER)]
    suspect = [q for q in questions if q.recommended and q.basis != sq.EARLIER]
    assert suspect == []
