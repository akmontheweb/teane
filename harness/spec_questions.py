"""The questions a specification leaves open, answered before it is final.

The reviewers ask the author questions, the specification check leaves
contradictions it did not decide, and a document can mark things "TBD". Each
gets an answer before anything is built from the document: the harness drafts
one from what it can see (the product specification, the workspace, the locked
stack) and from experience, preferring the simplest. With
``--spec-discovery true`` a person confirms or replaces each draft; otherwise
the drafts are applied. Every answer is recorded in ``docs/SPEC_QUESTIONS.md``
with who gave it.

This module collects, drafts, asks and records. Working an answer into the
specification is ``graph._work_in_answers``.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
from typing import Any, Iterable, Optional

from harness import spec_criteria
from harness.hitl import HitlChannelUnavailable

logger = logging.getLogger(__name__)

PERSON = "person"
HARNESS = "harness"
RECORD_PATH = os.path.join("docs", "SPEC_QUESTIONS.md")
#: The heading answers sit under until a rewrite works them into the document.
ANSWERS_HEADING = "Answers to open questions"
#: The basis of a draft that is a person's own answer from an earlier run.
EARLIER = "your earlier answer"


@dataclasses.dataclass
class Question:
    text: str
    critical: bool = False
    source: str = ""
    recommended: str = ""
    basis: str = ""
    #: ``(story key, title)`` of the ``Checked by hand`` row asked about.
    row: Optional[tuple[str, str]] = None


@dataclasses.dataclass
class Answer:
    question: Question
    text: str     # "" when nobody could answer it
    by: str       # PERSON or HARNESS


class Stopped(Exception):
    """The person typed SUSPEND: nothing more is to be built. ``answers`` are
    those given before."""

    def __init__(self, message: str, answers: Optional[list["Answer"]] = None) -> None:
        super().__init__(message)
        self.answers = answers or []


# ---------------------------------------------------------------------------
# Collecting
# ---------------------------------------------------------------------------


def from_critiques(critiques: Iterable[Any]) -> list[Question]:
    """The reviewers' questions for the author."""
    out: list[Question] = []
    for critique in critiques:
        raw = critique.get("followup_questions") if isinstance(critique, dict) else None
        for item in raw if isinstance(raw, list) else []:
            if not isinstance(item, dict):
                continue
            text = " ".join(str(item.get("text") or "").split())
            if text:
                out.append(Question(text, bool(item.get("critical")), "review"))
    return out


#: What marks something as undecided. "to be confirmed" and "open question"
#: are also ordinary requirement words ("the booking is to be confirmed by the
#: user", "an open question type"), so they count only where they end the
#: statement or say who is to decide, or when.
_WHO = r"(?:by|with) the (?:client|product owner|stakeholders?|team)\b"
_WHEN = (r"(?:before|during|at) (?:the )?"
         r"(?:launch|release|design|development|implementation|build|kick-?off|handover)\b")
_MARK_RE = re.compile(
    r"\bTBD\b|\bTBC\b"
    r"|\bto be (?:decided|determined|confirmed)\b(?=\s*(?:$|[).;,:|\]*_]|later\b|"
    + _WHO + "|" + _WHEN + r"))"
    r"|\bopen question\b(?=(?: for [^:\n]{1,40})?\s*[:\u2014-])"
    r"|\b(?:is|remains) an open question\b",
    re.I)
#: Code and quoted text name values ("status `TBC`"); they leave nothing open.
_LITERAL_RE = re.compile(r'`[^`\n]*`|"[^"\n]*"|\u201c[^\u201d\n]*\u201d')
_QUESTION_HEADING_RE = re.compile(r"^#{1,6}[ \t].*\bopen questions?\b", re.I)


def marked_open(spec_text: str) -> list[Question]:
    """What the document itself says is not decided."""
    blocks = spec_criteria.fenced_blocks(spec_text)
    # Answers not yet worked in quote their questions, and the hand-check
    # table is asked about row by row (:func:`open_contradictions`).
    skipped = [
        (m.start(), m.end())
        for name in (ANSWERS_HEADING, "Checked by hand")
        for m in spec_criteria.section_re(re.escape(name)).finditer(spec_text)
    ]
    out: list[Question] = []
    at = 0
    for line in spec_text.split("\n"):
        start, at = at, at + len(line) + 1
        if (spec_criteria.in_fence(blocks, start) or _QUESTION_HEADING_RE.match(line)
                or any(a <= start < b for a, b in skipped)):
            continue
        if _MARK_RE.search(_LITERAL_RE.sub(" ", line).rstrip()):
            said = " ".join(line.strip(" \t>-*|").split())
            out.append(Question(f"The specification leaves this open: {said}", False, "document"))
    return out


def open_contradictions(spec_text: str) -> list[Question]:
    """The contradictions the specification check left in the text."""
    out: list[Question] = []
    for row in spec_criteria.parse_hand_checks(spec_text):
        if row.kind != spec_criteria.OPEN_CONTRADICTION:
            continue
        where = f"{row.story_key} {row.title}: " if row.story_key else f"{row.title}: "
        why = re.sub(r"\s*\[as checked:[^\]]*\]", "", row.why)
        out.append(Question(
            f"{where}these cannot both hold. {why} Which is right?", True, "check",
            row=(row.story_key, row.title)))
    return out


def without_rows(spec_text: str, answers: Iterable["Answer"]) -> str:
    """``spec_text`` without the ``Checked by hand`` rows these answers
    decide. The rewrite that works answers in must keep the table, and the
    check removes a row only when the criterion's wording changed, so an
    answer that confirmed the criterion left it untested and asked again."""
    decided = {a.question.row for a in answers if a.text and a.question.row}
    if not decided:
        return spec_text
    rows = spec_criteria.parse_hand_checks(spec_text)
    kept = [r for r in rows
            if r.kind != spec_criteria.OPEN_CONTRADICTION
            or (r.story_key, r.title) not in decided]
    if len(kept) == len(rows):
        return spec_text
    return spec_criteria.write_hand_checks(spec_text, kept)


def with_answers(spec_text: str, lines: str) -> str:
    """``spec_text`` with ``lines`` under :data:`ANSWERS_HEADING`, joining
    answers an earlier rewrite could not work in."""
    section = spec_criteria.section_re(re.escape(ANSWERS_HEADING)).search(spec_text)
    if not section:
        return f"{spec_text.rstrip()}\n\n## {ANSWERS_HEADING}\n\n{lines}\n"
    end = section.start() + len(section.group(0).rstrip())
    rest = spec_text[end:].lstrip("\n")
    return f"{spec_text[:end]}\n{lines}\n" + (f"\n{rest}" if rest else "")


def _key(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def merge(*groups: list[Question], limit: int) -> list[Question]:
    """One list without repeats, critical questions first, at most ``limit``."""
    seen: dict[str, Question] = {}
    for question in (q for group in groups for q in group):
        key = _key(question.text)
        if key in seen:
            seen[key].critical = seen[key].critical or question.critical
        else:
            seen[key] = question
    ordered = sorted(seen.values(), key=lambda q: not q.critical)
    if len(ordered) > limit:
        logger.warning(
            "[spec_questions] %d questions; the first %d are taken "
            "(node_throttle.spec_questions_max).", len(ordered), limit)
    return ordered[:max(0, limit)]


_SKIP_DIRS = {".git", ".teane", "node_modules", "__pycache__", ".venv", "venv",
              "dist", "build", "docs", ".pytest_cache", ".ruff_cache"}
_TELLING = ("README.md", "package.json", "pyproject.toml", "requirements.txt",
            "docker-compose.yml", "go.mod", "pom.xml", "Cargo.toml", ".env.example")


def surroundings(workspace: str, config: dict[str, Any], limit: int) -> str:
    """What the workspace already says: the configured stack, the files there
    and what its manifests hold, in at most ``limit`` characters."""
    if limit <= 0:
        return ""
    parts: list[str] = []
    stack = config.get("core_languages")
    if stack:
        parts.append(f"Configured technology stack: {json.dumps(stack, sort_keys=True)}")
    files: list[str] = []
    telling: list[str] = []
    for root, dirs, names in os.walk(workspace):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for name in sorted(names):
            rel = os.path.relpath(os.path.join(root, name), workspace)
            files.append(rel)
            if name in _TELLING:
                telling.append(rel)
        if len(files) >= 400:
            break
    if files:
        parts.append("Files in the workspace:\n" + "\n".join(files[:400]))
    for rel in telling:
        try:
            with open(os.path.join(workspace, rel), "r", encoding="utf-8") as fh:
                parts.append(f"--- {rel} ---\n{fh.read(2000)}")
        except (OSError, UnicodeDecodeError):
            continue
    return "\n\n".join(parts)[:limit]


# ---------------------------------------------------------------------------
# Drafting
# ---------------------------------------------------------------------------

_DRAFT_PROMPT = """Below are open questions about a {gate} specification. Answer each one.

How to answer:
- First look for the answer in what is given: the product specification, the specification, and the workspace and technology stack. An answer found there wins.
- Otherwise decide from experience of how such applications are usually built.
- Prefer the simplest answer that works: the fewest features, settings, services and moving parts. Do not add anything the product specification does not ask for.
- Never contradict the product specification.
- Give one definite decision in one or two sentences, never "it depends" and never another question.
- Where a person already decided the same thing, give their answer, unless the product specification now says otherwise.
- "basis" says in a few words where it came from: "product spec", "workspace", "stack" or "experience".

Output ONLY JSON: {{"answers": [{{"n": 1, "answer": "...", "basis": "..."}}]}}

## Questions
{questions}

## Decisions a person already gave for this application
{earlier}

## Product specification
{product_spec}

## Workspace and stack
{surroundings}

## Specification ({gate})
{spec}
"""


async def draft(
    questions: list[Question], *, gateway: Any, gate: str, spec_text: str,
    product_spec: str, around: str, budget: float,
    earlier: Iterable[tuple[str, str, str]] = (),
) -> float:
    """Fill each question's ``recommended`` and ``basis``; returns the budget
    left. A failed call leaves the questions without a draft."""
    from harness.gateway import NodeRole
    from harness.spec_check import _salvage_rows
    from harness.trust import strip_code_fences

    if not questions:
        return budget
    earlier = list(earlier)
    prompt = _DRAFT_PROMPT.format(
        gate=gate,
        questions="\n".join(f"{n}. {q.text}" for n, q in enumerate(questions, 1)),
        earlier="\n".join(f"- Q: {q}\n  A: {a}" for _gate, q, a in earlier) or "(none)",
        product_spec=product_spec or "(none)",
        surroundings=around or "(none)",
        spec=spec_text,
    )
    try:
        response, budget = await gateway.dispatch(
            messages=[
                {"role": "system", "content": "You settle open points in a specification. Output JSON only."},
                {"role": "user", "content": prompt},
            ],
            role=NodeRole.PLANNING,
            cache_family="planning:spec_questions",
            budget_remaining_usd=budget,
        )
        content = strip_code_fences(getattr(response, "content", "") or "")
        try:
            rows = json.loads(content)["answers"]
        except (ValueError, KeyError, TypeError):
            # A reply cut off or with one bad row still holds the others.
            rows = _salvage_rows(content, "answers")
            if not rows:
                raise
        for row in rows:
            try:
                n = int(row["n"])
            except (KeyError, TypeError, ValueError):
                continue
            if 1 <= n <= len(questions):
                questions[n - 1].recommended = " ".join(str(row.get("answer") or "").split())
                questions[n - 1].basis = " ".join(str(row.get("basis") or "").split())
    except Exception as exc:  # noqa: BLE001 — drafting never stops a build
        logger.warning("[spec_questions] Could not draft answers for the %s questions: %s",
                       gate, exc)
    return budget


def recall(questions: list[Question], earlier: Iterable[tuple[str, str, str]]) -> None:
    """A question a person answered before gets their answer as its draft,
    unless the new draft says the product specification now decides it
    otherwise; their answer is then shown beside it."""
    said = {_key(q): a for _gate, q, a in earlier}
    for question in questions:
        old = said.get(_key(question.text))
        if old is None:
            continue
        if (question.recommended and question.basis.casefold() == "product spec"
                and _key(question.recommended) != _key(old)):
            question.basis = f"product spec; you answered before: {old}"
        else:
            question.recommended, question.basis = old, EARLIER


# ---------------------------------------------------------------------------
# Answering
# ---------------------------------------------------------------------------


def _accepted(question: Question) -> Answer:
    """The draft, taken without a person typing it: still theirs when it is
    their own earlier answer."""
    return Answer(question, question.recommended,
                  PERSON if question.basis == EARLIER else HARNESS)


def ask_person(channel: Any, gate: str, questions: list[Question]) -> list[Answer]:
    """Ask each question, showing the draft. Enter accepts the draft, text
    replaces it, SKIP leaves it to the harness, DONE leaves all that remain to
    the harness, SUSPEND raises :class:`Stopped`, and so do input that is
    closed or interrupted and a channel that cannot be reached: nobody
    answered, and what was answered before is kept."""
    answers: list[Answer] = []
    done = False
    for n, question in enumerate(questions, 1):
        reply = ""
        # Twice at most: a blank reply may be blank every time.
        for _attempt in range(0 if done else 2):
            # The whole question is the prompt: a dashboard shows nothing else.
            lines = [f"[{gate} question {n}/{len(questions)}"
                     f"{', critical' if question.critical else ''}] {question.text}"]
            if question.recommended:
                lines.append(f"  Recommended ({question.basis or 'experience'}): "
                             f"{question.recommended}")
                lines.append("  Enter = accept, or type your answer. DONE = accept all "
                             "remaining, SUSPEND = stop the run.")
            else:
                lines.append("  Type your answer. SKIP = leave open, SUSPEND = stop the run.")
            try:
                reply = (channel.notes("\n".join(lines)) or "").strip()
            except HitlChannelUnavailable as exc:
                raise Stopped(
                    f"nobody could be asked {gate} question {n} of {len(questions)}: {exc}",
                    answers) from exc
            if getattr(channel, "interrupted", False) is True:
                raise Stopped(
                    f"input was closed at {gate} question {n} of {len(questions)}", answers)
            if reply or question.recommended:
                break
        command = reply.upper()
        if command == "SUSPEND":
            raise Stopped(f"stopped at {gate} question {n} of {len(questions)}", answers)
        if command == "DONE":
            done = True
        if done or command == "SKIP":
            answers.append(_accepted(question))
        elif not reply:
            answers.append(Answer(question, question.recommended, PERSON))
        else:
            answers.append(Answer(question, reply, PERSON))
    return answers


def drafted(questions: list[Question]) -> list[Answer]:
    """The drafts, applied without a person."""
    return [_accepted(q) for q in questions]


def answers_markdown(answers: list[Answer]) -> str:
    """The answers as the lines appended to the specification."""
    return "\n".join(
        f"- Q: {a.question.text}\n  A: {a.text} ({a.by})" for a in answers if a.text)


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------

_RECORD_TITLE = "# Questions about the specification"
_RECORD_HEAD = ["| Question | Answer | Answered by | Basis |", "|---|---|---|---|"]


def _read_record(workspace: str) -> str:
    try:
        with open(os.path.join(workspace, RECORD_PATH), "r", encoding="utf-8") as fh:
            return fh.read()
    except (OSError, ValueError):
        return ""


def _record_rows(text: str, gate: str) -> list[list[str]]:
    """``[question, answer, answered by, basis]`` of one gate's table."""
    section = spec_criteria.section_re(re.escape(gate)).search(text)
    if not section:
        return []
    table = [ln for ln in section.group(0).split("\n") if ln.strip().startswith("|")]
    return [cells for cells in (spec_criteria._cells(ln) for ln in table[2:])
            if len(cells) == 4]


def _write_record(workspace: str, text: str) -> None:
    path = os.path.join(workspace, RECORD_PATH)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    except (OSError, ValueError) as exc:
        logger.warning("[spec_questions] Could not write %s: %s", path, exc)


def _row_line(cells: list[str]) -> str:
    return "| " + " | ".join(
        " ".join(c.split()).replace("|", "\\|") for c in cells) + " |"


def record(workspace: str, gate: str, answers: list[Answer]) -> str:
    """Add ``gate``'s questions and answers to ``docs/SPEC_QUESTIONS.md``. A
    question already there is updated; the others stay. Returns the path;
    never raises."""
    path = os.path.join(workspace, RECORD_PATH)
    old = _read_record(workspace)
    rows = {_key(r[0]): r for r in _record_rows(old, gate)}
    for a in answers:
        rows[_key(a.question.text)] = [
            " ".join(a.question.text.split()), " ".join(a.text.split()) or "*(open)*",
            a.by if a.text else "-",
            (a.question.basis or "-") if a.by == HARNESS else "-"]
    if not rows:
        return path
    section = [f"## {gate}", "", *_RECORD_HEAD, *(_row_line(r) for r in rows.values())]
    rest = spec_criteria.section_re(re.escape(gate)).sub("", old).strip()
    _write_record(workspace, f"{rest or _RECORD_TITLE}\n\n" + "\n".join(section) + "\n")
    return path


def person_answers(workspace: str) -> list[tuple[str, str, str]]:
    """``(gate, question, answer)`` for every answer a person gave."""
    text = _read_record(workspace)
    return [(gate, r[0], r[1])
            for gate in re.findall(r"^## (\S+)[ \t]*$", text, re.M)
            for r in _record_rows(text, gate) if r[2] == PERSON]


def restart(workspace: str, kept: list[tuple[str, str, str]]) -> None:
    """Begin the record of a specification written anew: only what a person
    answered is carried over (a rebuild deletes ``docs/``)."""
    if not kept:
        try:
            os.remove(os.path.join(workspace, RECORD_PATH))
        except OSError:
            pass
        return
    gates: dict[str, list[str]] = {}
    for gate, question, answer in kept:
        gates.setdefault(gate, []).append(_row_line([question, answer, PERSON, "-"]))
    body = "\n\n".join(
        "\n".join([f"## {gate}", "", *_RECORD_HEAD, *rows]) for gate, rows in gates.items())
    _write_record(workspace, f"{_RECORD_TITLE}\n\n{body}\n")
