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

#: A section number before a heading's name: ``## 9. Assumptions``,
#: ``## 8 Traceability Matrix``, ``## 4.2 Settings``. lumina numbers its
#: sections; patterns without this missed its assumptions and traceability
#: matrix (lumina 01a25661 review).
SECTION_NUMBER = r"(?:\d+(?:\.\d+)*\.?[ \t]+)?"


_FENCE_RE = re.compile(
    r"^(?P<lead>[ \t>]*)(?P<fence>`{3,}|~{3,})(?P<rest>[^\n]*)", re.M)


def _quote_end(text: str, start: int, depth: int) -> int:
    """Where the block quote ``depth`` deep that holds ``start`` ends."""
    at = text.find("\n", start)
    while at != -1:
        line = re.compile(r"[ \t>]*").match(text, at + 1)
        if line.group(0).count(">") < depth:
            return at + 1
        at = text.find("\n", at + 1)
    return len(text)


#: A section heading, which a stray fence must not swallow.
_LEVEL2_RE = re.compile(r"^##[ \t]", re.M)


def _pair_fences(
    text: str, stray: Optional[int] = None,
) -> tuple[list[tuple[int, int, str]], bool]:
    """The ``(start, end, info)`` blocks when the fence at ``stray`` is
    ignored, and whether one outside a quote was left open."""
    blocks: list[tuple[int, int, str]] = []
    opened: Optional[tuple[int, str, int, str]] = None  # start, fence, quote depth, info
    for m in _FENCE_RE.finditer(text):
        fence, rest, depth = m["fence"], m["rest"], m["lead"].count(">")
        if opened is not None and opened[2]:
            end = _quote_end(text, opened[0], opened[2])
            if end <= m.start():
                blocks.append((opened[0], end, opened[3]))
                opened = None
        if m.start() == stray or (fence[0] == "`" and "`" in rest):
            continue
        this = (m.start(), fence, depth, rest.strip().lower())
        if opened is None:
            opened = this
        elif fence[0] == opened[1][0] and len(fence) >= len(opened[1]) and depth == opened[2]:
            if not this[3]:
                blocks.append((opened[0], m.start(), opened[3]))
                opened = None
            else:
                opened = this
    if opened is not None and opened[2]:
        blocks.append((opened[0], _quote_end(text, opened[0], opened[2]), opened[3]))
        opened = None
    return blocks, opened is not None


def fenced_blocks(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of each fenced block: a Gherkin ``# comment`` inside
    one is not a heading. A block is closed only by a fence of the same
    character at least as long, with nothing after it, as in CommonMark:
    pairing fence lines blindly let a ```` ``` ```` line inside a ``~~~``
    block shift every later pair (review of cf14b7b). A line whose backticks
    open an inline span is not a fence, and a block opened in a quote ends
    with the quote.

    A stray fence must not take later sections with it, unlike in CommonMark
    (review of b52d2fa: the hand-check table and the assumptions were no
    longer found). One never closed hides nothing; a fence naming a language
    inside an open block of its kind shows the earlier one was stray; and
    when one is left over, the stray one opened a block holding a section
    heading if ignoring it pairs every fence and hides fewer headings. A
    Markdown block holds headings by right."""
    blocks, unclosed = _pair_fences(text)
    if unclosed:
        def _hidden(found: list[tuple[int, int, str]]) -> int:
            return sum(len(_LEVEL2_RE.findall(text, a, b)) for a, b, _info in found)

        fewest = _hidden(blocks)
        best = blocks
        for start, end, info in blocks:
            if info.startswith(("markdown", "md")) or not _LEVEL2_RE.search(text, start, end):
                continue
            trial, still_open = _pair_fences(text, start)
            if not still_open and _hidden(trial) < fewest:
                best, fewest = trial, _hidden(trial)
        blocks = best
    return [(a, b) for a, b, _info in blocks]


def in_fence(fences: list[tuple[int, int]], at: int) -> bool:
    return any(a < at < b for a, b in fences)


#: A heading marker at the start of a line.
_HASH_RE = re.compile(r"^([ \t]*)#", re.M)


def _mask_fenced_headings(text: str) -> str:
    """``text`` with the ``#`` that opens a line inside a code block replaced
    by a space, so a heading-shaped line in a code block neither opens nor
    ends a section. Same length, so positions carry over to ``text``."""
    blocks = fenced_blocks(text)
    if not blocks:
        return text
    chars = list(text)
    for m in _HASH_RE.finditer(text):
        at = m.end() - 1
        if in_fence(blocks, at):
            chars[at] = " "
    return "".join(chars)


class _Section:
    """What :func:`section_re` returns: the match of a compiled pattern read
    from ``text`` with its code blocks' headings masked, reported as spans of
    the real ``text``. Offers the calls this module's users make of a
    compiled pattern: ``search``, ``finditer`` and ``sub`` with a plain
    replacement string."""

    def __init__(self, pattern: re.Pattern[str]) -> None:
        self.pattern = pattern

    class _Match:
        def __init__(self, text: str, start: int, end: int) -> None:
            self._text, self._start, self._end = text, start, end

        def group(self, index: int = 0) -> str:
            if index != 0:
                raise IndexError("a section match has no groups")
            return self._text[self._start:self._end]

        def start(self) -> int:
            return self._start

        def end(self) -> int:
            return self._end

    def finditer(self, text: str):
        for m in self.pattern.finditer(_mask_fenced_headings(text)):
            yield self._Match(text, m.start(), m.end())

    def search(self, text: str):
        m = self.pattern.search(_mask_fenced_headings(text))
        return self._Match(text, m.start(), m.end()) if m else None

    def sub(self, repl: str, text: str) -> str:
        out: list[str] = []
        at = 0
        for m in self.finditer(text):
            out.append(text[at:m.start()])
            out.append(repl)
            at = m.end()
        out.append(text[at:])
        return "".join(out)


def section_re(name: str, *, exact: bool = True, also_ends_at: str = "") -> _Section:
    """A level-2 section of the specification, from its heading to the next
    level-1 or level-2 heading. ``name`` is a regular expression, matched
    case-insensitively after any section number; with ``exact`` the heading
    holds nothing else. ``also_ends_at`` is another line pattern that ends
    the section. A heading inside a code block is not one: it neither starts
    the section nor ends it."""
    # Emphasis around the name is still the heading (``## **Checked by
    # hand**``): a rewrite that bolds a heading lost the section's table.
    rest = r"[*_]*[ \t]*\r?$" if exact else r"[^\n]*$"
    end = r"^#{1,2}[ \t]|\Z" + (f"|{also_ends_at}" if also_ends_at else "")
    return _Section(re.compile(
        rf"^##[ \t]+[*_]*{SECTION_NUMBER}(?:{name}){rest}.*?(?={end})", re.M | re.S | re.I))


_HAND_SECTION_RE = section_re("Checked by hand")
_TRACEABILITY_HEADING_RE = re.compile(
    rf"^##[ \t]+{SECTION_NUMBER}Traceability matrix", re.M | re.I)
_CELL_SPLIT_RE = re.compile(r"(?<!\\)\|")
#: The sentence this module writes under the heading.
_HAND_CHECK_INTRO = "The build does not test these. Check them yourself before release."


@dataclasses.dataclass(frozen=True)
class HandCheck:
    story_key: str    # "" when it concerns no single criterion
    title: str
    kind: str
    why: str = ""


def _cells(line: str) -> list[str]:
    return [c.strip().replace("\\|", "|")
            for c in _CELL_SPLIT_RE.split(line.strip().strip("|"))]


def _hand_table(lines: list[str]) -> Optional[tuple[int, int]]:
    """``(first, past last)`` of the table this module writes among the lines
    of the section: the one headed ``| Story | Criterion | Kind | Why |``
    and the table lines right after it. A table a person adds to the section
    is theirs, not rows of this one (review of cf14b7b: every ``|`` line was
    read as a row)."""
    for i, line in enumerate(lines):
        if not _is_table_line(line):
            continue
        # Emphasis and a longer name for the story column ("Story ID") are
        # the same header: a rewrite restyles tables (review of the spec
        # check, 2026-12-09: a bold header read as no table, and a second
        # table was written above it).
        head = [re.sub(r"[*_`]", "", c).strip().casefold() for c in _cells(line)]
        if (len(head) >= 3 and head[0].startswith("story")
                and head[1] == "criterion" and head[2] == "kind"):
            end = i + 1
            while end < len(lines) and _is_table_line(lines[end]):
                end += 1
            return i, end
    return None


def parse_hand_checks(spec_text: str) -> list[HandCheck]:
    """The rows of the ``Checked by hand`` table."""
    section = _HAND_SECTION_RE.search(spec_text)
    if not section:
        return []
    lines = section.group(0).split("\n")
    table = _hand_table(lines)
    if table is None:
        return []
    rows: list[HandCheck] = []
    for line in lines[table[0] + 1:table[1]]:
        cells = _cells(line)
        if len(cells) < 3:
            continue
        # The separator row. A row whose Story cell is empty or "-" is a
        # row: a person may add one (review of cf14b7b: it was dropped).
        if all(c and set(c) <= {"-", ":"} for c in cells) and any(len(c) > 1 for c in cells):
            continue
        story = "" if cells[0] in ("", "-", "—") else cells[0]
        rows.append(HandCheck(story, cells[1], cells[2],
                              cells[3] if len(cells) > 3 else ""))
    return rows


#: How an open row records the criterion it was written for:
#: ``… [as checked: 1a2b3c4d]``. When the criterion no longer has that
#: fingerprint, a person has changed it and the row goes.
_HAND_FINGERPRINT_RE = re.compile(r"\s*\[as checked: ([0-9a-f]{8})\]\s*$")


def hand_fingerprint(why: str) -> str:
    match = _HAND_FINGERPRINT_RE.search(why or "")
    return match.group(1) if match else ""


def with_hand_fingerprint(why: str, fingerprint: str) -> str:
    return f"{_HAND_FINGERPRINT_RE.sub('', why or '')} [as checked: {fingerprint}]".strip()


def _cell(value: str) -> str:
    return " ".join((value or "").split()).replace("|", "\\|")


def _is_table_line(line: str) -> bool:
    return line.strip().startswith("|")


def write_hand_checks(spec_text: str, rows: list[HandCheck]) -> str:
    """``spec_text`` with its ``Checked by hand`` table replaced by ``rows``.

    Only the table is replaced: anything else a person wrote in the section
    stays. The section is removed when it would hold nothing but this
    module's own sentence.
    """
    cr = "\r" if "\r\n" in spec_text else ""
    existing = _HAND_SECTION_RE.search(spec_text)
    prose: list[str] = []
    after: list[str] = []
    if existing:
        body = [line.rstrip("\r") for line in existing.group(0).split("\n")[1:]]
        table = _hand_table(body)
        # Without this module's table, what a person wrote follows where the
        # table goes: the top of the section. Read as "before the table" it
        # moved above the next table, and the table into their sub-section
        # (review of cf14b7b).
        cut = table or (0, 0)
        prose = [ln for ln in body[:cut[0]] if ln.strip() != _HAND_CHECK_INTRO]
        after = [ln for ln in body[cut[1]:] if ln.strip() != _HAND_CHECK_INTRO]
    while prose and not prose[0].strip():
        prose.pop(0)
    while prose and not prose[-1].strip():
        prose.pop()
    while after and not after[0].strip():
        after.pop(0)
    while after and not after[-1].strip():
        after.pop()
    lines: list[str] = []
    if rows or prose or after:
        heading = existing.group(0).split("\n")[0].rstrip("\r") if existing else HAND_CHECK_HEADING
        lines = [heading, ""]
        if prose:
            lines += prose + [""]
        if rows:
            lines += [
                _HAND_CHECK_INTRO, "",
                "| Story | Criterion | Kind | Why |",
                "| --- | --- | --- | --- |",
            ]
            lines += [f"| {_cell(r.story_key) or '—'} | {_cell(r.title)} | {_cell(r.kind)} "
                      f"| {_cell(r.why)} |" for r in rows]
            lines.append("")
        if after:
            lines += after + [""]
    if existing and existing.end() == len(spec_text) and lines and not lines[-1]:
        # The section ends the file: no blank line after it.
        lines.pop()
    block = "".join(f"{line}{cr}\n" for line in lines)
    if existing:
        return spec_text[:existing.start()] + block + spec_text[existing.end():]
    if not block:
        return spec_text
    blocks = fenced_blocks(spec_text)
    before = next((m for m in _TRACEABILITY_HEADING_RE.finditer(spec_text)
                   if not in_fence(blocks, m.start())), None)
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
        why = _HAND_FINGERPRINT_RE.sub("", row.why)
        mark = f"{row.kind}: {why}".rstrip(": ")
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


def refresh_story_criteria(
    conn: Any, workspace: str, spec_path: str, story_keys: Iterable[str],
) -> dict[str, tuple[int, int]]:
    """Make the criteria of the named stories the specification's.

    Used when a patch reopens a built story: a criterion the revised spec
    retitled or dropped is removed together with the proof of it, and one the
    spec added is created, so the story is built and tested against what the
    spec says now and nothing still counts as verified for words that are gone.
    A criterion whose title is unchanged keeps its row (its steps are brought up
    to date by :func:`sync_from_spec`). Returns ``{story_key: (removed, added)}``
    for the stories the spec has a section for.
    """
    from harness import story_state
    from harness.spec_reconciler import parse_spec_requirements

    with open(spec_path, "r", encoding="utf-8") as fh:
        text = fh.read()
    wanted = {story_state._canon(story["story_key"]): story.get("acceptance_criteria") or []
              for story in parse_spec_requirements(text)["stories"]}
    done: dict[str, tuple[int, int]] = {}
    for raw in story_keys:
        key = story_state._canon(raw)
        story = story_state.get_story(conn, workspace, key)
        if story is None or key not in wanted:
            continue
        existing = story_state.list_acceptance_criteria(conn, workspace, story["id"])
        titles = {_norm(t) for t in wanted[key]}
        have = {_norm(str(ac.get("text") or "")) for ac in existing}
        removed = 0
        for ac in existing:
            if _norm(str(ac.get("text") or "")) not in titles:
                conn.execute("DELETE FROM acceptance_criteria WHERE id = ?", (int(ac["id"]),))
                removed += 1
        next_n = 1 + max(
            (int(str(ac["ac_key"]).rsplit("-", 1)[-1]) for ac in existing
             if str(ac["ac_key"]).rsplit("-", 1)[-1].isdigit()), default=0)
        added = 0
        for ordinal, title in enumerate(wanted[key], start=1):
            if _norm(title) in have:
                continue
            story_state.create_acceptance_criteria(conn, workspace, story["id"], [{
                "ac_key": f"{key}.AC-{next_n}", "text": title, "ordinal": ordinal}])
            next_n += 1
            added += 1
        conn.commit()
        done[key] = (removed, added)
    return done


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
    # This runs every batch: report drift when something moved or the
    # unmatched rows changed since this workspace was last reported, so a
    # criterion left out of one side is said once, not every batch and not
    # never.
    drift = (tuple(report.not_in_spec), tuple(report.not_in_db))
    if report.updated or _last_drift.get(workspace_path, ((), ())) != drift:
        log_report(report)
    _last_drift[workspace_path] = drift
    return report


#: The unmatched rows :func:`sync_workspace` last reported, by workspace.
_last_drift: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}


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


def literals(text: str) -> set[str]:
    """The exact values a text states: quoted strings, anything carrying a
    number, a path, an assignment or an identifier, and names in capitals."""
    return _literals(text)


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


def scenarios(lines: Iterable[str]) -> int:
    """How many scenarios a set of steps describes: a Given or When after a
    Then starts another one."""
    count, in_then = 0, None
    for line in lines:
        match = _STEP_RE.match(_step_text(line))
        if not match:
            continue
        word = match.group(1).casefold()
        if word in ("given", "when"):
            if in_then is None or in_then:
                count += 1
            in_then = False
        elif word == "then":
            if in_then is None:
                count += 1
            in_then = True
    return count


def _more_scenarios(old_detail: str, new: str) -> str:
    """Why ``new`` describes more scenarios than ``old_detail``, or "".

    A criterion is one scenario. Remediation once wrote "oversized or
    non-UTF-8 file is rejected" as two Given/When/Then blocks under one title
    and marked the finding fixed (lumina 01a25661, STORY-010): two scenarios
    need two criteria, which only the decomposition may add."""
    if scenarios(new.split("\n")) > max(1, scenarios(old_detail.split("\n"))):
        return "it describes more than one scenario; that needs a criterion per scenario"
    return ""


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
    if any(not _STEP_RE.match(_step_text(line)) for line in lines):
        return "every line must be a Given/When/Then step"
    more = _more_scenarios(old.detail, new)
    if more:
        return more
    if _expectations(lines) < max(1, _expectations(old.detail.split("\n"))):
        return "it expects less than before"
    if len(_NEGATION_RE.findall(new)) < len(_NEGATION_RE.findall(before)):
        return "it drops a negation"
    if _quote_marks_only(before, new):
        return "it changes only quote marks or spacing"
    return ""


def _quote_marks_only(before: str, new: str) -> bool:
    """Whether ``new`` is ``before`` with only quote marks, list markers or
    spacing changed: not a fix of anything (lumina 01a255c8: nine
    remediation rewrites that only added quote marks)."""
    def bare(text: str) -> str:
        lines = [_step_text(line) for line in text.split("\n") if line.strip()]
        return " ".join(re.sub(r"[\"'`]", "", " ".join(lines)).split()).casefold()
    return bare(before) == bare(new)


#: A list marker before a step (``- Given …``).
_STEP_MARKER_RE = re.compile(r"^[-*+][ \t]+")


def _step_text(line: str) -> str:
    """A step as compared: without its list marker or bold markup, and with
    its spacing normalised. The specification may write steps as a bulleted
    list while a corrected example comes back without the bullets (lumina
    01a25661: seven right corrections refused as changing the expected result,
    because ``- Then …`` was compared with ``Then …``)."""
    line = _STEP_MARKER_RE.sub("", line.strip())
    return " ".join(line.replace("**", "").split())


def _then_split(text: str) -> tuple[list[str], list[str]]:
    """``(setup lines, expectation lines)`` of a criterion's steps, each as
    :func:`_step_text` gives it."""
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
        (expected if in_then else setup).append(_step_text(line))
    return setup, expected


def _tolerating_dropped_markup(check: Callable[[Criterion, str], str]) -> Callable[[Criterion, str], str]:
    """``check`` that also accepts a correction which only dropped backticks
    and closing full stops from the steps it kept.

    Models strip markup often, and the right correction (a UUID for an id
    that is not one) was refused as changing the wording of a step (review
    of the spec check, 2026-12-09). The steps are then compared without that
    markup on both sides, which is stricter about words, never looser: only
    a change of values that carry a digit, an underscore, ``/`` or ``=``
    passes. The first refusal is the one reported."""
    import functools

    @functools.wraps(check)
    def wrapped(old: Criterion, new: str) -> str:
        reason = check(old, new)
        if not reason or "`" not in (old.detail or "") or "`" in new:
            return reason
        plain_new = "\n".join(
            line.rstrip()[:-1].rstrip() if line.rstrip().endswith(".")
            and not line.rstrip().endswith("..") else line
            for line in new.split("\n"))
        plain_old = dataclasses.replace(old, detail=old.detail.replace("`", ""))
        return "" if not check(plain_old, plain_new) else reason

    return wrapped


@_tolerating_dropped_markup
def correction_refusal(old: Criterion, new: str) -> str:
    """Why ``new`` may not correct ``old``'s expected result. "" when it may.

    A correction changes what is expected and nothing else: the example stays
    the same, and it must go on expecting at least as much.
    """
    if not old.detail:
        return one_line_correction_refusal(old, new)
    if any(line.strip() and not _STEP_RE.match(line.strip())
           for line in old.detail.split("\n")):
        return "its steps hold more than Given/When/Then lines"
    lines = [line.strip() for line in new.split("\n") if line.strip()]
    if not lines:
        return "it is empty"
    if any(not _STEP_RE.match(_step_text(line)) for line in lines):
        return "every line must be a Given/When/Then step"
    old_setup, old_then = _then_split(old.detail)
    new_setup, new_then = _then_split("\n".join(lines))
    if old_setup != new_setup:
        return "it changes the Given or When steps"
    more = _more_scenarios(old.detail, new)
    if more:
        return more
    if len(new_then) < max(1, len(old_then)):
        return "it expects less than before"
    if len(_literals("\n".join(new_then))) < len(_literals("\n".join(old_then))):
        return "it states fewer exact values"
    if old_then == new_then:
        return "it changes nothing"
    return ""


def one_line_correction_refusal(old: Criterion, new: str) -> str:
    """Why ``new`` may not correct a one-line criterion (one with no steps).
    "" when it may.

    Such a criterion has no Given/When to keep apart from its expected
    result, so the line is corrected whole: it stays one line, states at
    least as many exact values, and changes something. Whether it is now
    right is for the second reading that every correction must pass."""
    lines = [line.strip() for line in new.split("\n") if line.strip()]
    if not lines:
        return "it is empty"
    # "Given …, when …, then …" in one sentence is a one-line criterion too,
    # and its correction keeps that opening (review of cf14b7b: every such
    # correction was refused).
    step_like = bool(_STEP_RE.match(lines[0])) and not _STEP_RE.match(old.title.strip())
    if len(lines) != 1 or SCENARIO_TITLE_RE.match(lines[0]) or step_like:
        return "a one-line criterion must stay one line"
    if len(_literals(lines[0])) < len(_literals(old.title)):
        return "it states fewer exact values"
    if _norm(lines[0]) == _norm(old.title):
        return "it changes nothing"
    return ""


def _values(line: str) -> list[tuple[int, int]]:
    """Where the literal values of a step are, in order: quoted text, and
    anything carrying a number, a path, an assignment or an identifier."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for quoted in [*_QUOTED_RE.finditer(line), None]:
        stop = quoted.start() if quoted else len(line)
        spans += [(pos + m.start(), pos + m.end())
                  for m in _TOKEN_RE.finditer(line[pos:stop])
                  if m.group(0).strip(".,:;?")]
        if quoted:
            spans.append(quoted.span())
            pos = quoted.end()
    return spans


def _skeleton(line: str) -> str:
    """A step with its literal values blanked: what may not change when only
    the values of an example's input are corrected."""
    out, pos = [], 0
    for start, end in _values(line):
        out += [line[pos:start], "§"]
        pos = end
    out.append(line[pos:])
    return " ".join("".join(out).split())


#: A value token: word characters, with ``.``, ``:`` and ``-`` allowed inside
#: it, so ``1.5``, ``10:30``, ``2026-03-10``, ``missing-id`` and ``Zoë1`` stay
#: whole, while ``/``, ``=``, ``?``, ``&``, quotes and spaces separate tokens
#: (``bc2`` in ``/api/v1/birthdays/bc2?days=0``).
_VALUE_TOKEN_RE = re.compile(r"\w(?:[\w.:-]*\w)?")

#: Changing one of these changes the request, not a value in it.
_HTTP_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})

#: A value short enough to recur by coincidence: a count, a page, a day. One
#: changed in the input need not change where an expected result happens to
#: contain the same number ("Given 3 contacts … Then page 3 of 30").
_COINCIDENTAL_RE = re.compile(r"\d{1,2}")


def _tokens(line: str) -> tuple[list[str], list[str]]:
    """``(value tokens, the text between them)`` of a step."""
    tokens: list[str] = []
    between: list[str] = []
    pos = 0
    for m in _VALUE_TOKEN_RE.finditer(line):
        between.append(" ".join(line[pos:m.start()].split()))
        tokens.append(m.group(0))
        pos = m.end()
    between.append(" ".join(line[pos:].split()))
    return tokens, between


#: Changing one of these flips a behaviour, not a value (``permanent=true``
#: to ``false`` deletes for good instead of keeping the record).
_FLAG_VALUES = frozenset({"true", "false", "yes", "no", "on", "off", "null", "none"})

#: A path segment that names a route rather than a record: a word, or an API
#: version. ``/api/v1/birthdays/bc2``: ``bc2`` is a value, the rest is the
#: request.
_ROUTE_SEGMENT_RE = re.compile(r"[A-Za-z]+|v\d+")


#: Words that, among the few before a three-digit number, make it an HTTP
#: status: "status 404", "HTTP 404", "the response status is 404", "it
#: returns 404", "responds with 404".
_STATUS_WORDS = frozenset({"http", "status", "code", "response", "responds", "returns",
                           "returned"})


def _role(
    tokens: list[str], between: list[str], k: int, *,
    new: str = "", named: frozenset[str] | set[str] = frozenset(),
) -> str:
    """What token ``k`` of a step is, when it is not a value it may change:
    ``"field"`` (a name before ``=`` or ``:``, quoted or not), ``"route"``
    (a segment of a request path), ``"status"`` (an HTTP status code), or "".

    A word in a request path names the route (``/contacts/export``,
    ``/api/v1/…``) unless it is a record: it, or the value it changes to,
    carries a digit (``bc2``, a UUID), or the example names it outside a
    path (``Given user bobby … /users/bobby/contacts``): ``named``. Review of
    cf14b7b: a word read as a record only by its place in the path let
    ``/contacts/export`` become ``/contacts/import``, and refused
    ``/users/bobby/…`` to ``/users/alice/…``."""
    before, after = between[k], between[k + 1]
    token = tokens[k]
    unquoted = after.lstrip("\"'` ")
    if unquoted.startswith(("=", ":")) and not before.rstrip("\"'` ").endswith(("=", ":")):
        return "field"
    if before.endswith("/") and _ROUTE_SEGMENT_RE.fullmatch(token):
        record = (not re.fullmatch(r"v\d+", token)
                  and (any(c.isdigit() for c in token + new) or token in named))
        if not record:
            return "route"
    if (re.fullmatch(r"[1-5]\d\d", token)
            and any(t.casefold() in _STATUS_WORDS for t in tokens[max(0, k - 3):k])):
        return "status"
    return ""


def _named(lines: Iterable[str]) -> set[str]:
    """The tokens of ``lines`` that stand outside a request path."""
    out: set[str] = set()
    for line in lines:
        tokens, between = _tokens(line)
        out.update(t for k, t in enumerate(tokens) if not between[k].endswith("/"))
    return out


def _changed_values(old: list[str], new: list[str]) -> tuple[dict[str, str], str]:
    """``({old value: new value}, why not)`` for two lists of steps with the
    same skeletons. A step must keep its shape: the same tokens in the same
    places, so a changed value is a whole token and two changes inside one
    quoted value are two changes.

    What else may not change, each found in review of cf14b7b: a field name
    (``id=`` to ``name=``), a segment of a request path that names the route,
    and a flag (``true`` to ``false``).
    """
    changed: dict[str, str] = {}
    kept: set[str] = set()
    named = _named(old)
    for a, b in zip(old, new):
        (ta, sa), (tb, sb) = _tokens(a), _tokens(b)
        if sa != sb or len(ta) != len(tb):
            return {}, "it changes the shape of a Given or When step, not only its values"
        for k, (x, y) in enumerate(zip(ta, tb)):
            if x == y:
                kept.add(x)
                continue
            if x.upper() in _HTTP_METHODS or y.upper() in _HTTP_METHODS:
                return {}, "it changes the request method, not a value"
            role = _role(ta, sa, k, new=y, named=named)
            if role == "field":
                return {}, f"it changes the field name {x}, not a value"
            if role == "route":
                return {}, f"it changes {x} in the request path, which names the route, not a value"
            if x.casefold() in _FLAG_VALUES or y.casefold() in _FLAG_VALUES:
                return {}, f"it changes the setting {x} to {y}, which changes the behaviour, not a value"
            if changed.setdefault(x, y) != y:
                return {}, f"it changes the input value {x} into two different values"
    # A value changed in one place and kept in another is two values now.
    for x in kept & set(changed):
        if not _COINCIDENTAL_RE.fullmatch(x):
            return {}, (f"it changes the input value {x} in one place and "
                        f"keeps it in another; change it to {changed[x]} "
                        "everywhere")
    if len(set(changed.values())) < len(changed):
        return {}, ("it changes two different input values into the same "
                    "value; give each its own valid value")
    # A new value the example already uses, or one its expected result
    # states, is often the right one: the owner the request must come from,
    # the date the Then line expects to be stored. Whether the example still
    # tests its title is the confirming reading's to judge; refusing them
    # here contradicted the correction prompt (review of cf14b7b).
    return changed, ""


def _then_refusal(old_then: list[str], new_then: list[str], changed: dict[str, str]) -> str:
    """Why the new expected result is not the old one with the changed input
    values carried through. "" when it is. An HTTP status code is never
    carried through: it is the expected result, whatever number the input
    uses."""
    if len(old_then) != len(new_then):
        return "it changes the expected result"
    for a, b in zip(old_then, new_then):
        (ta, sa), (tb, sb) = _tokens(a), _tokens(b)
        if sa != sb or len(ta) != len(tb):
            return "it changes the expected result beyond the input values it changed"
        for k, (x, y) in enumerate(zip(ta, tb)):
            status = _role(ta, sa, k) == "status"
            if x == y:
                if (x in changed and not status
                        and not _COINCIDENTAL_RE.fullmatch(x)):
                    return (f"the input value {x} it changes also appears in a "
                            f"Then line and must change there the same way, to "
                            f"{changed[x]}")
                continue
            if status or changed.get(x) != y:
                return "it changes the expected result beyond the input values it changed"
    return ""


@_tolerating_dropped_markup
def input_correction_refusal(old: Criterion, new: str) -> str:
    """Why ``new`` may not correct the values in ``old``'s example. "" when it may.

    For an example whose input breaks a rule, so it cannot test what its title
    says (lumina 01a255c8: ``missing-999`` as the id of a missing record, where
    ids are UUIDs). Only values in the Given and When steps change, whole
    values and not the request method, and the wording of every step stays as
    it was. Correcting the expected result instead turned "missing record
    returns not found" into a test of a malformed id.

    A value the expected result repeats changes there the same way (lumina
    01a25661: ``id=bc2`` set up, ``DELETE …/bc2`` expected); a short number
    may also just happen to recur there and stay. Nothing else in the
    expected result may change.
    """
    if not old.detail:
        return "it has no steps to correct"
    if any(line.strip() and not _STEP_RE.match(line.strip())
           for line in old.detail.split("\n")):
        return "its steps hold more than Given/When/Then lines"
    lines = [line.strip() for line in new.split("\n") if line.strip()]
    if not lines:
        return "it is empty"
    if any(not _STEP_RE.match(_step_text(line)) for line in lines):
        return "every line must be a Given/When/Then step"
    old_setup, old_then = _then_split(old.detail)
    new_setup, new_then = _then_split("\n".join(lines))
    if len(old_setup) != len(new_setup):
        return "it adds or removes a Given or When step"
    if any(_skeleton(a) != _skeleton(b) for a, b in zip(old_setup, new_setup)):
        return "it changes the wording of a Given or When step, not only its values"
    if old_setup == new_setup:
        return "it changes nothing in the Given or When steps"
    changed, why = _changed_values(old_setup, new_setup)
    if why:
        return why
    return _then_refusal(old_then, new_then, changed)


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


def _read_back(text: str) -> list[tuple[str, list[tuple[str, str]]]]:
    from harness import story_state
    from harness.spec_reconciler import story_spans

    return [(story_state._canon(key),
             [(c.title, " ".join(c.detail.split())) for c in parse_criteria(text[a:b])])
            for key, _t, a, b in story_spans(text)]


def _rewrite_one(
    spec_text: str, story_key: str, title: str, new: str,
    refusal: Callable[[Criterion, str], str],
) -> tuple[str, str, str]:
    """``(new text, the criterion's title now, why not)`` for one change."""
    from harness import story_state
    from harness.spec_reconciler import story_spans

    story_key = story_state._canon(story_key)
    spans = {story_state._canon(key): (start, end)
             for key, _title, start, end in story_spans(spec_text)}
    span = spans.get(story_key)
    if span is None:
        return spec_text, "", "the specification has no such story"
    lines = spec_text.split("\n")
    cr = "\r" if "\r\n" in spec_text else ""
    offset = spec_text.count("\n", 0, span[0])
    body = spec_text[span[0]:span[1]]
    criteria = parse_criteria(body)
    same = [c for c in criteria if _norm(c.title) == _norm(title)]
    if not same:
        return spec_text, "", "the specification does not state it"
    if len(same) > 1:
        # Which of them is meant cannot be told from the title.
        return spec_text, "", "the story has more than one criterion with this title"
    found = same[0]
    if not found.detail:
        # A one-line criterion is written back as the line it replaces: a
        # list marker or bold markup the model put on it would be doubled
        # (review of the spec check, 2026-12-09: "- - text").
        flat = " ".join(new.split())
        flat = _STEP_MARKER_RE.sub("", flat)
        if flat.startswith("**") and flat.endswith("**") and len(flat) > 4:
            flat = flat[2:-2].strip()
        if "\n" not in new.strip():
            new = flat
    why = refusal(found, new)
    if why:
        return spec_text, "", why
    steps = [line.strip() for line in new.split("\n") if line.strip()]
    if found.detail:
        first, end = offset + found.first, offset + found.end
        after = next((ln for ln in lines[end:end + 6] if ln.strip()), "")
        # A fence that opens (an even number of fence lines before it in the
        # story); one that closes a block the scenario sits in is harmless.
        opened = sum(1 for ln in lines[offset:end]
                     if re.match(r"^[ \t>]*(?:`{3,}|~{3,})", ln))
        if re.match(r"^[ \t>]*(?:`{3,}|~{3,})", after) and opened % 2 == 0:
            # The steps are cut short by a code block (a request body): the
            # rest of the scenario would stay behind the new steps.
            return spec_text, "", "its steps hold a code block, which it cannot rewrite safely"
        prefix = re.match(r"^((?:[ \t]*>[ \t]?)*[ \t]*)", lines[first]).group(1)  # type: ignore[union-attr]
        # Steps written as a list stay a list: a correction that comes back
        # without the bullets takes the old steps' marker.
        marker = _STEP_MARKER_RE.match(lines[first][len(prefix):])
        if marker:
            steps = [step if _STEP_MARKER_RE.match(step) else marker.group(0) + step
                     for step in steps]
        lines[first:end] = [f"{prefix}{step}{cr}" for step in steps]
        new_title, new_detail = found.title, "\n".join(steps)
    else:
        for index in range(offset, offset + body.count("\n") + 1):
            bare = lines[index].rstrip("\r")
            quote = re.match(r"^(?:[ \t]*>[ \t]?)*", bare).group(0)  # type: ignore[union-attr]
            bullet = _AC_BULLET_RE.match(bare[len(quote):])
            if bullet and bullet.group("text").strip().strip("*").strip() == found.title:
                head = quote + bare[len(quote):][:bare[len(quote):].index(bullet.group("text"))]
                lines[index:index + 1] = [f"{head}{steps[0]}{cr}"]
                break
        else:
            return spec_text, "", "its line could not be located"
        new_title, new_detail = steps[0], ""
    new_text = "\n".join(lines)
    wanted = [
        (key, [(new_title, " ".join(new_detail.split()))
               if key == story_key and _norm(t) == _norm(found.title) else (t, d)
               for t, d in rows])
        for key, rows in _read_back(spec_text)
    ]
    if _read_back(new_text) != wanted:
        return spec_text, "", "the edited specification would not read back the same"
    return new_text, new_title, ""


def rewrite(
    spec_text: str, changes: dict[tuple[str, str], str],
    *, refusal: Optional[Callable[[Criterion, str], str]] = None,
) -> tuple[str, dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    """Apply ``{(story_key, title): new steps}`` to the specification.

    Returns ``(new text, applied, refused)``. A scenario keeps its title and has
    its steps replaced; a one-line criterion has its line replaced. ``applied``
    maps each change to the title it now has. Each change is made and read
    back on its own: one that would not read back with the same stories and
    criteria is refused, and the others are still made (review of cf14b7b:
    one change failing the read-back cancelled every correction of the run).

    ``refusal`` decides which new wording may replace the old; the default,
    :func:`rewrite_refusal`, is for rewording that keeps the meaning.
    :func:`correction_refusal` is for correcting a wrong expected result.
    """
    refused: dict[tuple[str, str], str] = {}
    applied: dict[tuple[str, str], str] = {}
    text = spec_text
    for (story_key, title), new in changes.items():
        text, now, why = _rewrite_one(text, story_key, title, new, refusal or rewrite_refusal)
        if why:
            refused[(story_key, title)] = why
        else:
            applied[(story_key, title)] = now
    return text, applied, refused


def remove_criterion(spec_text: str, story_key: str, title: str) -> tuple[str, str]:
    """``(new text, why not)``: the specification without one criterion of one
    story. The story keeps its other criteria; the last one is never removed
    (a story with none could not be built or tested), and a criterion whose
    layout cannot be cut safely (a scenario title outside the fence that holds
    its steps, a title two criteria share) is refused. The result is read back:
    it must hold every other criterion exactly as before."""
    from harness import story_state
    from harness.spec_reconciler import story_spans

    story_key = story_state._canon(story_key)
    spans = {story_state._canon(key): (start, end)
             for key, _title, start, end in story_spans(spec_text)}
    span = spans.get(story_key)
    if span is None:
        return spec_text, "the specification has no such story"
    body = spec_text[span[0]:span[1]]
    criteria = parse_criteria(body)
    same = [c for c in criteria if _norm(c.title) == _norm(title)]
    if not same:
        return spec_text, "the specification does not state it"
    if len(same) > 1:
        return spec_text, "the story has more than one criterion with this title"
    if len(criteria) < 2:
        return spec_text, "it is the story's only criterion"
    found = same[0]
    lines = spec_text.split("\n")
    offset = spec_text.count("\n", 0, span[0])
    if found.detail:
        end = offset + found.end
        head = offset + found.first - 1
        while head >= offset and not SCENARIO_TITLE_RE.match(
                _BLOCKQUOTE_PREFIX_RE.sub("", lines[head].rstrip("\r"))):
            if lines[head].strip() and not re.match(r"^[ \t>]*(?:`{3,}|~{3,})", lines[head]):
                return spec_text, "its title could not be located"
            if re.match(r"^[ \t>]*(?:`{3,}|~{3,})", lines[head]):
                return spec_text, "its title is outside the fence that holds its steps"
            head -= 1
        if head < offset:
            return spec_text, "its title could not be located"
        stop = end
    else:
        head = stop = -1
        for index in range(offset, offset + body.count("\n") + 1):
            bare = _BLOCKQUOTE_PREFIX_RE.sub("", lines[index].rstrip("\r"))
            bullet = _AC_BULLET_RE.match(bare)
            if bullet and bullet.group("text").strip().strip("*").strip() == found.title:
                head, stop = index, index + 1
                break
        if head < 0:
            return spec_text, "its line could not be located"
    # A blank line left between two scenarios stays one.
    while stop < len(lines) and not lines[stop].strip() and head > 0 and not lines[head - 1].strip():
        stop += 1
    new_text = "\n".join(lines[:head] + lines[stop:])
    wanted = [
        (key, [(t, d) for t, d in rows
               if not (key == story_key and _norm(t) == _norm(found.title))])
        for key, rows in _read_back(spec_text)
    ]
    if _read_back(new_text) != wanted:
        return spec_text, "the edited specification would not read back the same"
    return new_text, ""

