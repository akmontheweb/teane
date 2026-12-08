"""Acceptance criteria, as the specification and the story database hold them.

A criterion is a title (its ``Scenario:`` name) and the steps under it. The
title identifies it; the steps say what must be true. Both live in
``docs/SPEC_REQUIREMENTS.md`` and in ``acceptance_criteria`` (``text`` and
``detail``), and the specification is the source:

* :func:`parse_criteria` is the only reader of the markup.
* :func:`sync_from_spec` brings the database up to the specification.
* :func:`rewrite` is the only way a criterion is changed, so a change is made
  to the specification first and reaches the database through the sync.
* :func:`parse_hand_checks` / :func:`write_hand_checks` hold the criteria the
  build does not test (ADR-0017), in the specification's ``Checked by hand``
  table; the sync mirrors it into ``acceptance_criteria.manual``.

Before this the database held titles only. A reviewer judging "Invalid sort
parameter" never saw that the specification already said HTTP 400 and
``invalid_sort``, rewrote the title in the database alone, and the lookups that
found the steps by title stopped finding them.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import re
import textwrap
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

SPEC_RELPATH = os.path.join("docs", "SPEC_REQUIREMENTS.md")

# Match scenario titles across the formats an LLM-authored spec actually emits:
#   Scenario: X               (plain, inside ```gherkin)
#   **Scenario: X**           (bold, no fence)
#   - Scenario: X             (bulleted)
#   - **Scenario: X**         (bulleted bold)
#   ### Scenario: X            (heading)
# The old parser matched only plain ``Scenario:`` inside a ```gherkin block, so
# the generator's bold ``**Scenario: X**`` + Given/When/Then-bullet format
# yielded ZERO acceptance criteria for every story (lumina 019fff37: the scope
# block showed "(none recorded)" while the spec listed 5 scenarios per story).
SCENARIO_TITLE_RE = re.compile(
    r"^[ \t]*"                          # indent
    r"(?:[-*][ \t]+)?"                  # optional bullet
    r"(?:\*{1,3}|#{2,6}[ \t]*)?"        # optional bold / heading marker
    r"Scenario(?:[ \t]+Outline)?[ \t]*:[ \t]*"
    r"(?P<title>.+?)"                   # scenario title
    r"[ \t]*\*{0,3}[ \t]*$",            # optional trailing bold
    re.M | re.I,
)

# Fallback for specs that list plain acceptance-criteria bullets rather than
# named scenarios: the body under an ``Acceptance Criteria`` label/heading, up
# to the next heading / bold label / end of story.
_AC_SECTION_RE = re.compile(
    r"(?:\*{1,3}[ \t]*|#{2,6}[ \t]*)?Acceptance Criteria[ \t]*:?[ \t]*"
    r"\*{0,3}[ \t]*\n(?P<body>.+?)(?=\n[ \t]*(?:#{1,6}[ \t]|\*\*[A-Z])|\Z)",
    re.S | re.I,
)
_AC_BULLET_RE = re.compile(r"^[ \t]*[-*][ \t]+(?P<text>.+?)[ \t]*$", re.M)

# Markdown blockquote markers at line start, one or more deep (``>``, ``> >``,
# ``>>``), with the single conventional space after each eaten.
#
# The generator renders Gherkin inside a blockquote:
#
#     **Acceptance Criteria:**
#
#     > Scenario: Birthday with known birth year
#     >   Given today's local date is 2026-03-14
#
# Every AC pattern anchors on ``^[ \t]*`` and then expects a bullet,
# bold/heading marker or ``Scenario`` — none of them tolerate a ``>``. So the
# scenario pass found nothing AND the bullet fallback found nothing, and every
# story read as having no criteria. Because the reconciler is authoritative over
# the AC side table, those empty lists then OVERWROTE the 52 ACs decomposition
# had just persisted (lumina 01a21c72: 12 stories, 0 ACs, which left the
# acceptance tests with nothing to anchor and turned them straight into
# protected-test blockers). Normalising once here fixes every pattern.
_BLOCKQUOTE_PREFIX_RE = re.compile(r"^[ \t]*(?:>[ \t]?)+", re.M)

# A line that ends a scenario's steps: a fence, a section heading, a rule, or a
# bold label such as ``**INVEST check:**`` (but not a bolded Given/When/Then).
_STEPS_END_RE = re.compile(
    r"^\s*(?:```|~~~|#{2,}\s|---\s*$|\*\*(?!\s*(?:Given|When|Then|And|But)\b))",
    re.I,
)
_STEP_RE = re.compile(r"^(?:[-*]\s+)?\**(Given|When|Then|And|But)\b", re.I)
# What may follow a blank line and still belong to the steps above it.
_MORE_STEPS_RE = re.compile(
    r'^\s*(?:(?:[-*]\s+)?\**(?:Given|When|Then|And|But)\b|\||"""|Examples:|[#@])', re.I)
_NFR_TAG_RE = re.compile(r"^\s*\[NFR:([^\]]+)\]\s*")
# What a rewrite may not lose: quoted strings, anything carrying a number, a
# path, an assignment or an identifier, and names in capitals (GET, VCARD).
_QUOTED_RE = re.compile(r'"[^"\n]*"|`[^`\n]+`|(?<![A-Za-z])\'[^\'\n]+\'(?![A-Za-z])')
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./{}?=&:+-]*(?:\d|_|/|=)[A-Za-z0-9_./{}?=&:+-]*")
_CAPITALS_RE = re.compile(r"\b[A-Z]{2,}\b")
_NEGATION_RE = re.compile(r"\b(?:no|not|never|without|none|nothing)\b|n't\b", re.I)


def strip_blockquotes(body: str) -> str:
    """Remove leading markdown blockquote markers from every line."""
    return _BLOCKQUOTE_PREFIX_RE.sub("", body)


@dataclasses.dataclass(frozen=True)
class Criterion:
    title: str
    detail: str = ""      # the steps under the title; "" for a one-line criterion
    first: int = -1       # line range of ``detail`` within the story body
    end: int = -1


def parse_criteria(body: str) -> list[Criterion]:
    """The criteria in one story's body, in order.

    Falls back to the bullet items under an ``Acceptance Criteria`` label when a
    story lists plain criteria instead of named scenarios.
    """
    lines = [_BLOCKQUOTE_PREFIX_RE.sub("", line.rstrip("\r")) for line in body.split("\n")]
    heads: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        match = SCENARIO_TITLE_RE.match(line)
        if match:
            title = match.group("title").strip().strip("*").strip()
            if title:
                heads.append((i, title))
    out: list[Criterion] = []
    for n, (index, title) in enumerate(heads):
        stop = heads[n + 1][0] if n + 1 < len(heads) else len(lines)
        first = index + 1
        while first < stop and not lines[first].strip():
            first += 1
        # ``**Scenario: X**`` followed by a fenced block of steps.
        if first < stop and lines[first].lstrip().startswith(("```", "~~~")):
            opened_here = sum(
                line.lstrip().startswith(("```", "~~~")) for line in lines[:index]
            ) % 2 == 0
            if opened_here:
                first += 1
        end, blank = first, False
        while end < stop and not _STEPS_END_RE.match(lines[end]):
            if not lines[end].strip():
                blank = True
            elif blank and not _MORE_STEPS_RE.match(lines[end]):
                break  # prose after the steps
            else:
                blank = False
            end += 1
        while end > first and not lines[end - 1].strip():
            end -= 1
        detail = textwrap.dedent("\n".join(lines[first:end])).strip()
        out.append(Criterion(title, detail, first, end))
    if out:
        return out
    section = _AC_SECTION_RE.search("\n".join(lines))
    if not section:
        return []
    bullets = (m.group("text").strip().strip("*").strip()
               for m in _AC_BULLET_RE.finditer(section.group("body")))
    return [Criterion(b) for b in bullets if b]


def statement(title: str, detail: str) -> str:
    """A criterion in full, as anything judging it should read it."""
    return f"{title or ''}\n{detail or ''}".strip()


def _norm(title: str) -> str:
    return " ".join((title or "").split()).casefold()


# ---------------------------------------------------------------------------
# Criteria checked by hand
# ---------------------------------------------------------------------------

HAND_CHECK_HEADING = "## Checked by hand"
#: The kind recorded for a contradiction the spec check could not resolve.
#: Unlike the other kinds it makes the run partial.
OPEN_CONTRADICTION = "open-contradiction"

_HAND_SECTION_RE = re.compile(
    r"^## Checked by hand[ \t]*\r?$.*?(?=^## |\Z)", re.M | re.S)
_CELL_SPLIT_RE = re.compile(r"(?<!\\)\|")


@dataclasses.dataclass(frozen=True)
class HandCheck:
    story_key: str    # "" when it concerns no single criterion
    title: str
    kind: str
    why: str = ""


def parse_hand_checks(spec_text: str) -> list[HandCheck]:
    """The rows of the ``Checked by hand`` table."""
    section = _HAND_SECTION_RE.search(spec_text)
    if not section:
        return []
    rows: list[HandCheck] = []
    for line in section.group(0).split("\n"):
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip().replace("\\|", "|")
                 for c in _CELL_SPLIT_RE.split(line.strip("|"))]
        if len(cells) < 3 or cells[0] == "Story" or set(cells[0]) <= {"-", ":"} and cells[0] != "-":
            continue
        story = "" if cells[0] in ("-", "—") else cells[0]
        rows.append(HandCheck(story, cells[1], cells[2],
                              cells[3] if len(cells) > 3 else ""))
    return rows


def _cell(value: str) -> str:
    return " ".join((value or "").split()).replace("|", "\\|")


def write_hand_checks(spec_text: str, rows: list[HandCheck]) -> str:
    """``spec_text`` with its ``Checked by hand`` table replaced by ``rows``
    (the section is removed when there are none)."""
    cr = "\r" if "\r\n" in spec_text else ""
    block = ""
    if rows:
        lines = [
            HAND_CHECK_HEADING, "",
            "The build does not test these. Check them yourself before release.", "",
            "| Story | Criterion | Kind | Why |",
            "| --- | --- | --- | --- |",
        ]
        lines += [f"| {_cell(r.story_key) or '—'} | {_cell(r.title)} | {_cell(r.kind)} "
                  f"| {_cell(r.why)} |" for r in rows]
        block = "".join(f"{line}{cr}\n" for line in lines) + f"{cr}\n"
    existing = _HAND_SECTION_RE.search(spec_text)
    if existing:
        return spec_text[:existing.start()] + block + spec_text[existing.end():]
    if not block:
        return spec_text
    before = re.search(r"^## Traceability matrix", spec_text, re.M | re.I)
    if before:
        return spec_text[:before.start()] + block + spec_text[before.start():]
    return f"{spec_text.rstrip()}{cr}\n{cr}\n{block.rstrip()}{cr}\n"


def hand_checks_in_workspace(workspace_path: str) -> list[HandCheck]:
    try:
        with open(os.path.join(workspace_path, SPEC_RELPATH), "r",
                  encoding="utf-8", errors="replace") as fh:
            return parse_hand_checks(fh.read())
    except OSError:
        return []


# ---------------------------------------------------------------------------
# Specification → database
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SyncReport:
    updated: int = 0
    #: Database criteria the specification does not state.
    not_in_spec: list[str] = dataclasses.field(default_factory=list)
    #: Specification criteria of a stored story that the database lacks.
    not_in_db: list[str] = dataclasses.field(default_factory=list)


def sync_from_spec(conn: Any, workspace: str, spec_path: str) -> SyncReport:
    """Bring requirement bodies, criterion steps and the by-hand marks up to
    the specification.

    Titles, keys and the set of rows are the reconciler's business and are left
    alone, so this is safe where a reconcile (which wipes) is not.
    """
    from harness import story_state
    from harness.decomposition import _is_nfr_story_key, _norm_nfr_key, requirement_items
    from harness.spec_reconciler import parse_spec_requirements

    with open(spec_path, "r", encoding="utf-8") as fh:
        text = fh.read()
    items = requirement_items(text)
    if items:
        story_state.create_requirements(conn, workspace, items)

    by_story: dict[str, list[Criterion]] = {}
    by_policy: dict[str, list[Criterion]] = {}
    for story in parse_spec_requirements(text)["stories"]:
        key = story_state._canon(story["story_key"])
        by_story[key] = story["criteria"]
        if _is_nfr_story_key(key):
            by_policy[_norm_nfr_key(key)] = story["criteria"]

    marks: dict[tuple[str, str], str] = {}
    policy_marks: dict[tuple[str, str], str] = {}
    for row in parse_hand_checks(text):
        if not row.story_key:
            continue
        key = story_state._canon(row.story_key)
        mark = f"{row.kind}: {row.why}".rstrip(": ")
        marks[(key, _norm(row.title))] = mark
        if _is_nfr_story_key(key):
            policy_marks[(_norm_nfr_key(key), _norm(row.title))] = mark

    report = SyncReport()
    for story in story_state.list_stories(conn, workspace):
        key = story.get("story_key") or ""
        unclaimed = list(by_story.get(key, []))
        copies: dict[str, set[str]] = {}
        for ac in story_state.list_acceptance_criteria(conn, workspace, story["id"]):
            title = str(ac.get("text") or "")
            # The story's own section first — including a policy criterion the
            # spec itself writes there, tag and all.
            found = next((c for c in unclaimed if _norm(c.title) == _norm(title)), None)
            if found is not None:
                unclaimed.remove(found)
            tag = _NFR_TAG_RE.match(title)
            if found is None and tag:
                # A copy of a policy's criterion (ADR-0004): its steps are the
                # policy story's, and several stories share them.
                policy = _norm_nfr_key(tag.group(1))
                bare = _norm(title[tag.end():])
                found = next((c for c in by_policy.get(policy, [])
                              if _norm(c.title) == bare), None)
                copies.setdefault(policy, set()).add(bare)
            if found is None:
                report.not_in_spec.append(ac["ac_key"])
            detail = found.detail if found else ""
            if detail != (ac.get("detail") or ""):
                story_state.set_criterion_detail(conn, workspace, int(ac["id"]), detail)
                report.updated += 1
            mark = marks.get((key, _norm(title)), "")
            if not mark and tag:
                # A copy is checked by hand wherever its policy criterion is.
                mark = policy_marks.get(
                    (_norm_nfr_key(tag.group(1)), _norm(title[tag.end():])), "")
            if mark != (ac.get("manual") or ""):
                story_state.set_criterion_manual(conn, workspace, int(ac["id"]), mark)
                report.updated += 1
        report.not_in_db.extend(f"{key}: {c.title}" for c in unclaimed)
        report.not_in_db.extend(
            f"{key}: [NFR:{policy}] {c.title}"
            for policy, held in copies.items()
            for c in by_policy.get(policy, []) if _norm(c.title) not in held)
    return report


def sync_workspace(workspace_path: str) -> Optional[SyncReport]:
    """:func:`sync_from_spec` for a workspace. None when there is nothing to
    sync from or it failed — never raises."""
    from harness import story_state

    spec_path = os.path.join(workspace_path, SPEC_RELPATH)
    if not os.path.isfile(spec_path):
        return None
    try:
        app = story_state.app_name_for_workspace(workspace_path)
        conn = story_state.open_story_db(workspace_path=workspace_path)
        try:
            if not story_state.list_stories(conn, app):
                return None
            report = sync_from_spec(conn, app, spec_path)
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001
        logger.warning("[criteria] could not sync the database from the spec: %s", exc)
        return None
    # This runs every batch; report drift when something actually moved.
    if report.updated:
        log_report(report)
    return report


def log_report(report: SyncReport) -> None:
    if report.updated:
        logger.info("[criteria] %d criterion(s) updated from the specification.",
                    report.updated)
    for label, rows in (("in the database but not in the specification", report.not_in_spec),
                        ("in the specification but not in the database", report.not_in_db)):
        if rows:
            logger.warning("[criteria] %d criterion(s) %s: %s%s", len(rows), label,
                           "; ".join(rows[:8]), " …" if len(rows) > 8 else "")


# ---------------------------------------------------------------------------
# Changing a criterion, in the specification
# ---------------------------------------------------------------------------


def _literals(text: str) -> set[str]:
    quoted = set(_QUOTED_RE.findall(text))
    rest = _QUOTED_RE.sub(" ", text)
    bare = {m.strip(".,:;?") for m in _TOKEN_RE.findall(rest)}
    return quoted | {b for b in bare if b} | set(_CAPITALS_RE.findall(rest))


def _expectations(lines: Iterable[str]) -> int:
    """How many Then-clauses a set of steps has (``And`` continues the clause
    it follows)."""
    count, in_then = 0, False
    for line in lines:
        match = _STEP_RE.match(line.strip())
        if not match:
            continue
        word = match.group(1).casefold()
        if word in ("given", "when"):
            in_then = False
        elif word == "then":
            in_then = True
        count += in_then
    return count


def rewrite_refusal(old: Criterion, new: str) -> str:
    """Why ``new`` may not replace ``old``'s steps (or, for a one-line
    criterion, its title). "" when it may.

    These checks catch lost values, lost expectations and lost negations. They
    cannot prove two wordings mean the same.
    """
    # Only plain step lines are replaced. A table, document string or list
    # under a step would be flattened or lost.
    if any(line.strip() and not _STEP_RE.match(line.strip())
           for line in old.detail.split("\n")):
        return "its steps hold more than Given/When/Then lines"
    before = old.detail or old.title
    lost = sorted(_literals(before) - _literals(new))
    if lost:
        return f"it drops {', '.join(lost[:4])}"
    lines = [line.strip() for line in new.split("\n") if line.strip()]
    if not lines:
        return "it is empty"
    if not old.detail:
        if len(lines) != 1 or SCENARIO_TITLE_RE.match(lines[0]):
            return "a one-line criterion must stay one line"
        return ""
    if any(not _STEP_RE.match(line) for line in lines):
        return "every line must be a Given/When/Then step"
    if _expectations(lines) < max(1, _expectations(old.detail.split("\n"))):
        return "it expects less than before"
    if len(_NEGATION_RE.findall(new)) < len(_NEGATION_RE.findall(before)):
        return "it drops a negation"
    return ""


def _then_split(text: str) -> tuple[list[str], list[str]]:
    """``(setup lines, expectation lines)`` of a criterion's steps."""
    setup: list[str] = []
    expected: list[str] = []
    in_then = False
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        match = _STEP_RE.match(line)
        word = match.group(1).casefold() if match else ""
        if word in ("given", "when"):
            in_then = False
        elif word == "then":
            in_then = True
        (expected if in_then else setup).append(" ".join(line.split()))
    return setup, expected


def correction_refusal(old: Criterion, new: str) -> str:
    """Why ``new`` may not correct ``old``'s expected result. "" when it may.

    A correction changes what is expected and nothing else: the example stays
    the same, and it must go on expecting at least as much.
    """
    if not old.detail:
        return "it has no steps to correct"
    if any(line.strip() and not _STEP_RE.match(line.strip())
           for line in old.detail.split("\n")):
        return "its steps hold more than Given/When/Then lines"
    lines = [line.strip() for line in new.split("\n") if line.strip()]
    if not lines:
        return "it is empty"
    if any(not _STEP_RE.match(line) for line in lines):
        return "every line must be a Given/When/Then step"
    old_setup, old_then = _then_split(old.detail)
    new_setup, new_then = _then_split("\n".join(lines))
    if old_setup != new_setup:
        return "it changes the Given or When steps"
    if len(new_then) < max(1, len(old_then)):
        return "it expects less than before"
    if len(_literals("\n".join(new_then))) < len(_literals("\n".join(old_then))):
        return "it states fewer exact values"
    if old_then == new_then:
        return "it changes nothing"
    return ""


def _skeleton(line: str) -> str:
    """A step with its literal values blanked: what may not change when only
    the values of an example's input are corrected."""
    text = _QUOTED_RE.sub("§", line)
    text = _TOKEN_RE.sub(
        lambda m: "§" if m.group(0).strip(".,:;?") else m.group(0), text)
    return " ".join(text.split())


def input_correction_refusal(old: Criterion, new: str) -> str:
    """Why ``new`` may not correct the values in ``old``'s example. "" when it may.

    For an example whose input breaks a rule, so it cannot test what its title
    says (lumina 01a255c8: ``missing-999`` as the id of a missing record, where
    ids are UUIDs). Only literal values in the Given and When steps change; the
    wording of every step and every expected result stay as they were.
    Correcting the expected result instead turned "missing record returns not
    found" into a test of a malformed id.
    """
    if not old.detail:
        return "it has no steps to correct"
    if any(line.strip() and not _STEP_RE.match(line.strip())
           for line in old.detail.split("\n")):
        return "its steps hold more than Given/When/Then lines"
    lines = [line.strip() for line in new.split("\n") if line.strip()]
    if not lines:
        return "it is empty"
    if any(not _STEP_RE.match(line) for line in lines):
        return "every line must be a Given/When/Then step"
    old_setup, old_then = _then_split(old.detail)
    new_setup, new_then = _then_split("\n".join(lines))
    if old_then != new_then:
        return "it changes the expected result"
    if len(old_setup) != len(new_setup):
        return "it adds or removes a Given or When step"
    if any(_skeleton(a) != _skeleton(b) for a, b in zip(old_setup, new_setup)):
        return "it changes the wording of a Given or When step, not only its values"
    if old_setup == new_setup:
        return "it changes nothing"
    return ""


def example_correction_refusal(old: Criterion, new: str) -> str:
    """Why ``new`` is neither a correction of ``old``'s expected result
    (:func:`correction_refusal`) nor of its input values
    (:func:`input_correction_refusal`). "" when it is one of them."""
    as_result = correction_refusal(old, new)
    if not as_result:
        return ""
    as_input = input_correction_refusal(old, new)
    if not as_input:
        return ""
    return f"as a result correction, {as_result}; as an input correction, {as_input}"


def rewrite(
    spec_text: str, changes: dict[tuple[str, str], str],
    *, refusal: Optional[Callable[[Criterion, str], str]] = None,
) -> tuple[str, dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    """Apply ``{(story_key, title): new steps}`` to the specification.

    Returns ``(new text, applied, refused)``. A scenario keeps its title and has
    its steps replaced; a one-line criterion has its line replaced. ``applied``
    maps each change to the title it now has. If the result would not read back
    with the same stories and criteria, nothing is applied.

    ``refusal`` decides which new wording may replace the old; the default,
    :func:`rewrite_refusal`, is for rewording that keeps the meaning.
    :func:`correction_refusal` is for correcting a wrong expected result.
    """
    from harness import story_state
    from harness.spec_reconciler import story_spans

    refused: dict[tuple[str, str], str] = {}
    applied: dict[tuple[str, str], str] = {}
    edits: list[tuple[int, int, list[str]]] = []
    expected: dict[tuple[str, str], tuple[str, str]] = {}
    lines = spec_text.split("\n")
    cr = "\r" if "\r\n" in spec_text else ""
    spans = {story_state._canon(key): (start, end)
             for key, _title, start, end in story_spans(spec_text)}

    for (story_key, title), new in changes.items():
        change = (story_key, title)
        span = spans.get(story_key)
        if span is None:
            refused[change] = "the specification has no such story"
            continue
        offset = spec_text.count("\n", 0, span[0])
        body = spec_text[span[0]:span[1]]
        found = next((c for c in parse_criteria(body) if _norm(c.title) == _norm(title)), None)
        if found is None:
            refused[change] = "the specification does not state it"
            continue
        why = (refusal or rewrite_refusal)(found, new)
        if why:
            refused[change] = why
            continue
        steps = [line.strip() for line in new.split("\n") if line.strip()]
        if found.detail:
            first, end = offset + found.first, offset + found.end
            prefix = re.match(r"^((?:[ \t]*>[ \t]?)*[ \t]*)", lines[first]).group(1)  # type: ignore[union-attr]
            edits.append((first, end, [f"{prefix}{step}{cr}" for step in steps]))
            applied[change] = found.title
            expected[(story_key, _norm(found.title))] = (found.title, "\n".join(steps))
            continue
        for index in range(offset, offset + body.count("\n") + 1):
            bare = lines[index].rstrip("\r")
            bullet = _AC_BULLET_RE.match(bare)
            if bullet and bullet.group("text").strip().strip("*").strip() == found.title:
                head = bare[:bare.index(bullet.group("text"))]
                edits.append((index, index + 1, [f"{head}{steps[0]}{cr}"]))
                applied[change] = steps[0]
                expected[(story_key, _norm(found.title))] = (steps[0], "")
                break
        else:
            refused[change] = "its line could not be located"

    if not edits:
        return spec_text, {}, refused
    for first, end, replacement in sorted(edits, reverse=True):
        lines[first:end] = replacement
    new_text = "\n".join(lines)

    def read(text: str) -> list[tuple[str, list[tuple[str, str]]]]:
        return [(story_state._canon(key),
                 [(c.title, " ".join(c.detail.split())) for c in parse_criteria(text[a:b])])
                for key, _t, a, b in story_spans(text)]

    wanted = [
        (key, [(expected[(key, _norm(t))][0],
                " ".join(expected[(key, _norm(t))][1].split()))
               if (key, _norm(t)) in expected else (t, d)
               for t, d in rows])
        for key, rows in read(spec_text)
    ]
    if read(new_text) != wanted:
        for change in applied:
            refused[change] = "the edited specification would not read back the same"
        return spec_text, {}, refused
    return new_text, applied, refused
