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

logger = logging.getLogger(__name__)

PERSON = "person"
HARNESS = "harness"
RECORD_PATH = os.path.join("docs", "SPEC_QUESTIONS.md")


@dataclasses.dataclass
class Question:
    text: str
    critical: bool = False
    source: str = ""
    recommended: str = ""
    basis: str = ""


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


_MARK_RE = re.compile(
    r"\bTBD\b|\bTBC\b|\bto be (?:decided|determined|confirmed)\b|\bopen question\b", re.I)
_QUESTION_HEADING_RE = re.compile(r"^#{1,6}[ \t].*\bopen questions?\b", re.I)


def marked_open(spec_text: str) -> list[Question]:
    """What the document itself says is not decided."""
    blocks = spec_criteria.fenced_blocks(spec_text)
    out: list[Question] = []
    at = 0
    for line in spec_text.split("\n"):
        start, at = at, at + len(line) + 1
        if spec_criteria.in_fence(blocks, start) or _QUESTION_HEADING_RE.match(line):
            continue
        if _MARK_RE.search(line):
            said = " ".join(line.strip(" \t>-*|").split())
            out.append(Question(f"The specification leaves this open: {said}", False, "document"))
    return out


def open_contradictions(spec_text: str) -> list[Question]:
    """The contradictions the specification check left in the text."""
    out: list[Question] = []
    for row in spec_criteria.parse_hand_checks(spec_text):
        if row.kind != spec_criteria.OPEN_CONTRADICTION:
            continue
        where = f"{row.story_key} {row.title}: " if row.story_key else ""
        why = re.sub(r"\s*\[as checked:[^\]]*\]", "", row.why)
        out.append(Question(
            f"{where}these cannot both hold. {why} Which is right?", True, "check"))
    return out


def merge(*groups: list[Question], limit: int) -> list[Question]:
    """One list without repeats, critical questions first, at most ``limit``."""
    seen: dict[str, Question] = {}
    for question in (q for group in groups for q in group):
        key = " ".join(re.findall(r"\w+", question.text.casefold()))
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
- "basis" says in a few words where it came from: "product spec", "workspace", "stack" or "experience".

Output ONLY JSON: {{"answers": [{{"n": 1, "answer": "...", "basis": "..."}}]}}

## Questions
{questions}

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
    llm_dispatch_config: Optional[dict[str, Any]] = None,
) -> float:
    """Fill each question's ``recommended`` and ``basis``; returns the budget
    left. A failed call leaves the questions without a draft."""
    from harness.gateway import NodeRole
    from harness.trust import strip_code_fences

    if not questions:
        return budget
    prompt = _DRAFT_PROMPT.format(
        gate=gate,
        questions="\n".join(f"{n}. {q.text}" for n, q in enumerate(questions, 1)),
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
        data = json.loads(strip_code_fences(getattr(response, "content", "") or ""))
        rows = data["answers"]
        for row in rows:
            n = int(row["n"])
            if 1 <= n <= len(questions):
                questions[n - 1].recommended = " ".join(str(row.get("answer") or "").split())
                questions[n - 1].basis = " ".join(str(row.get("basis") or "").split())
    except Exception as exc:  # noqa: BLE001 — drafting never stops a build
        logger.warning("[spec_questions] Could not draft answers for the %s questions: %s",
                       gate, exc)
    return budget


# ---------------------------------------------------------------------------
# Answering
# ---------------------------------------------------------------------------


def ask_person(channel: Any, gate: str, questions: list[Question]) -> list[Answer]:
    """Ask each question, showing the draft. Enter accepts the draft, text
    replaces it, SKIP leaves it to the harness, DONE leaves all that remain to
    the harness, SUSPEND raises :class:`Stopped`."""
    answers: list[Answer] = []
    done = False
    for n, question in enumerate(questions, 1):
        reply = ""
        # Twice at most: a closed input reads as blank every time.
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
            reply = (channel.notes("\n".join(lines)) or "").strip()
            if reply or question.recommended:
                break
        command = reply.upper()
        if command == "SUSPEND":
            raise Stopped(f"stopped at {gate} question {n} of {len(questions)}", answers)
        if command == "DONE":
            done = True
        if done or command == "SKIP" or not reply:
            answers.append(Answer(question, question.recommended, HARNESS if (
                done or command == "SKIP") else PERSON))
        else:
            answers.append(Answer(question, reply, PERSON))
    return answers


def drafted(questions: list[Question]) -> list[Answer]:
    """The drafts, applied without a person."""
    return [Answer(q, q.recommended, HARNESS) for q in questions]


def answers_markdown(answers: list[Answer]) -> str:
    """The answers as the lines appended to the specification."""
    return "\n".join(
        f"- Q: {a.question.text}\n  A: {a.text} ({a.by})" for a in answers if a.text)


def record(workspace: str, gate: str, answers: list[Answer]) -> str:
    """Write ``gate``'s questions and answers to ``docs/SPEC_QUESTIONS.md``,
    replacing what it held for that gate. Returns the path; never raises."""
    def cell(text: str) -> str:
        return " ".join(text.split()).replace("|", "\\|")

    path = os.path.join(workspace, RECORD_PATH)
    section = [f"## {gate}", "",
               "| Question | Answer | Answered by | Basis |",
               "|---|---|---|---|"]
    for a in answers:
        section.append(
            f"| {cell(a.question.text)} | {cell(a.text) or '*(open)*'} | "
            f"{a.by if a.text else '-'} | "
            f"{cell(a.question.basis) if a.by == HARNESS else '-'} |")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        old = ""
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                old = fh.read()
        old = spec_criteria.section_re(re.escape(gate)).sub("", old).strip()
        head = old or "# Questions about the specification"
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"{head}\n\n" + "\n".join(section) + "\n")
    except (OSError, ValueError) as exc:
        logger.warning("[spec_questions] Could not write %s: %s", path, exc)
    return path
