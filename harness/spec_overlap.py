"""Stories that say the same thing twice, found and trimmed in the specification.

Two stories whose acceptance criteria assert the same outcome for the same
state and trigger are built and tested twice, and the two tests can disagree
(lumina run 01a269ec: a story added to restore the dashboard's "Quick
Insights" zone restated what the two stories under it already asserted,
including a scenario copied almost word for word; the decomposition review saw
it and, being advisory for anything but a reworded criterion, left it).

The fix is made where the story is written, before anything is built from the
document: a criterion that another story already asserts is removed, or cut
down to what its own story adds. A story is never removed: its id is in the
traceability matrix, in other stories' ``Uses:`` lines and in the requirement
links, and the layers are made of stories. A story left with nothing of its own
keeps its one remaining criterion and is reported.

This module finds candidates, builds the question, and applies the answers it
accepts. Asking is :func:`harness.graph.settle_overlap`.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
from typing import Optional

from harness import spec_criteria

logger = logging.getLogger(__name__)

#: Where what was done is written, for a reader of the run.
REPORT_PATH = "docs/SPEC_OVERLAP.md"

_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the "
    "their then there this to was when where which with without given not no "
    "each any all than too into onto over under upon via per".split())
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_/.-]*")
#: A pair shares fewer words than this by chance, whatever the share.
_MIN_SHARED_WORDS = 4
_NFR_TAG_RE = re.compile(r"\[NFR(?::[^\]]*)?\]", re.I)
_STEP_RE = re.compile(r"^\s*(?:[-*+]\s+)?(given|when|then|and|but)\b", re.I)


@dataclasses.dataclass(frozen=True)
class Story:
    key: str
    title: str
    criteria: tuple[spec_criteria.Criterion, ...]


@dataclasses.dataclass(frozen=True)
class Pair:
    story_a: str
    title_a: str
    story_b: str
    title_b: str
    score: float


@dataclasses.dataclass(frozen=True)
class Proposal:
    """One thing to do: ``trim_story`` loses or reduces ``criterion`` because
    ``covered_by_story`` already asserts it in ``covered_by_criterion``."""
    trim_story: str
    criterion: str
    action: str          # "drop" or "rewrite"
    covered_by_story: str
    covered_by_criterion: str
    new_steps: str = ""
    why: str = ""


def _is_nfr(story_key: str, criterion: spec_criteria.Criterion) -> bool:
    """A criterion ADR-0004 repeats across the stories a policy constrains: its
    copies are alike on purpose and are never overlap."""
    return "NFR" in story_key.upper() or bool(
        _NFR_TAG_RE.search(spec_criteria.statement(criterion.title, criterion.detail)))


def stories(spec_text: str) -> list[Story]:
    """The stories of the specification with their criteria, in order."""
    from harness import story_state
    from harness.spec_reconciler import story_spans

    out: list[Story] = []
    for key, title, start, end in story_spans(spec_text):
        out.append(Story(
            story_state._canon(key), title,
            tuple(spec_criteria.parse_criteria(spec_text[start:end]))))
    return out


def _tokens(text: str) -> frozenset[str]:
    return frozenset(
        w.strip("./-") for w in _WORD_RE.findall(text.lower())
        if len(w) > 2 and w not in _STOP)


def candidates(spec_text: str, similarity_percent: int) -> list[Pair]:
    """Pairs of criteria of different stories that read alike: at least
    ``similarity_percent`` of the shorter one's words are in the other. A cheap,
    certain read of what is nearly copied (the share is of the shorter
    criterion's words, so a copy inside a longer one counts); the question to the model also
    names these so it looks at them first, and it finds what this cannot (the
    same outcome in other words)."""
    cut = max(0.0, min(1.0, similarity_percent / 100.0))
    rows: list[tuple[str, str, frozenset[str]]] = []
    for story in stories(spec_text):
        for criterion in story.criteria:
            if _is_nfr(story.key, criterion):
                continue
            words = _tokens(spec_criteria.statement(criterion.title, criterion.detail))
            if words:
                rows.append((story.key, criterion.title, words))
    out: list[Pair] = []
    for i, (key_a, title_a, words_a) in enumerate(rows):
        for key_b, title_b, words_b in rows[i + 1:]:
            if key_a == key_b:
                continue
            shared = len(words_a & words_b)
            # Of the shorter criterion's words, how many the other has: a
            # criterion copied into a longer one differs by what the longer
            # one adds, which a share of the union would count against it.
            score = shared / min(len(words_a), len(words_b))
            if shared >= _MIN_SHARED_WORDS and score >= cut:
                out.append(Pair(key_a, title_a, key_b, title_b, round(score, 2)))
    return sorted(out, key=lambda p: -p.score)


INSTRUCTION = """\
Find acceptance criteria that overlap: criteria of DIFFERENT stories that assert \
the same observable outcome for the same state and trigger, so that both would \
be built and tested. For each, say which story keeps it and which story gives \
it up, and either drop the criterion or reduce it to what its own story adds.

What is an overlap, and what is not:
- Overlap: a criterion restates what another story's criterion already asserts \
(the same Given and When, and the same outcome, even in other words).
- Not an overlap: the same feature seen at two layers. An API story asserts what \
the endpoint returns (status, body, validation, ordering); a screen story asserts \
what the user sees and does. A screen criterion that only RESTATES the API's \
rules (a validation message the API produces, a status code, an ordering rule) \
is an overlap and is cut down to what the user sees. A screen criterion about \
what the user sees or does is not.
- A story that only lays out a screen (names the zones or components that exist) \
keeps a criterion that says they exist; it must not restate what each component \
shows, which the stories that build the components assert.
- Criteria tagged [NFR:...] and stories of non-functional requirements repeat on \
purpose. Never report them.

Rules:
- Never remove a story, and never give up a story's last criterion: reduce it \
instead.
- Never invent behaviour. A reduced criterion states only what the original \
stated, less what is covered elsewhere: keep its numbers, quoted texts, names \
and ids exactly; add none.
- Name the criterion that covers it, by exact story key and exact criterion \
title; it must be one that stays.
- When unsure that two criteria assert the same thing, leave both.

Output ONLY JSON: {"overlaps": [{"trim_story": "STORY-020", "criterion": \
"<exact criterion title>", "action": "drop" | "rewrite", "covered_by_story": \
"STORY-013", "covered_by_criterion": "<exact criterion title>", "new_steps": \
"<for rewrite only: the Given/When/Then lines, one per line>", "why": \
"<one sentence>"}]}. An empty list when nothing overlaps."""


def listing(spec_text: str, per_criterion_lines: int = 8) -> str:
    """The stories as the question shows them: key, title, layer and feature
    when the story says so, and each criterion's title and steps."""
    blocks: list[str] = []
    for story in stories(spec_text):
        lines = [f"### {story.key} — {story.title}"]
        for c in story.criteria:
            lines.append(f"- Criterion: {c.title}")
            steps = [ln.strip() for ln in (c.detail or "").split("\n") if ln.strip()]
            lines.extend(f"    {ln}" for ln in steps[:per_criterion_lines])
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def question(spec_text: str, similarity_percent: int, product_spec: str = "") -> str:
    near = candidates(spec_text, similarity_percent)
    hint = ""
    if near:
        hint = (
            "## Pairs that read alike (look at these first; each may or may not "
            "overlap)\n"
            + "\n".join(
                f"- {p.story_a}: {p.title_a}  ~  {p.story_b}: {p.title_b}  ({p.score})"
                for p in near[:40])
            + "\n\n")
    source = (f"## Product specification (the highest authority)\n{product_spec}\n\n"
              if product_spec.strip() else "")
    return f"{INSTRUCTION}\n\n{source}{hint}## Stories\n{listing(spec_text)}\n"


def parse(content: str) -> list[Proposal]:
    """The proposals in a reply; a row that is not one is skipped."""
    from harness.spec_check import _salvage_rows
    from harness.trust import strip_code_fences

    text = strip_code_fences(content or "")
    try:
        rows = json.loads(text)["overlaps"]
    except (ValueError, KeyError, TypeError):
        rows = _salvage_rows(text, "overlaps")
    out: list[Proposal] = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        action = str(row.get("action") or "").strip().lower()
        fields = [str(row.get(k) or "").strip() for k in (
            "trim_story", "criterion", "covered_by_story", "covered_by_criterion")]
        if action not in ("drop", "rewrite") or not all(fields):
            continue
        out.append(Proposal(
            fields[0], fields[1], action, fields[2], fields[3],
            new_steps=str(row.get("new_steps") or "").strip(),
            why=" ".join(str(row.get("why") or "").split())))
    return out


def _find(spec_text: str, story_key: str, title: str) -> Optional[tuple[Story, spec_criteria.Criterion]]:
    from harness import story_state

    key = story_state._canon(story_key)
    for story in stories(spec_text):
        if story.key != key:
            continue
        hits = [c for c in story.criteria if spec_criteria._norm(c.title) == spec_criteria._norm(title)]
        return (story, hits[0]) if len(hits) == 1 else None
    return None


def _steps_refusal(old: spec_criteria.Criterion, new: str) -> str:
    """Why ``new`` may not replace ``old``'s steps, or ``""``: it must still be
    a scenario (a trigger and an outcome), and state no value the old one did
    not (a reduction adds nothing)."""
    lines = [ln for ln in new.split("\n") if ln.strip()]
    kinds = [m.group(1).lower() for m in map(_STEP_RE.match, lines) if m]
    if "when" not in kinds or "then" not in kinds:
        return "its steps lack a When or a Then"
    added = spec_criteria.literals(new) - spec_criteria.literals(
        spec_criteria.statement(old.title, old.detail))
    if added:
        return "it states values the criterion did not: " + ", ".join(sorted(added)[:5])
    if " ".join(new.split()) == " ".join((old.detail or "").split()):
        return "it is the same as the criterion"
    return ""


def apply(
    spec_text: str, proposals: list[Proposal],
) -> tuple[str, list[Proposal], dict[Proposal, str]]:
    """``(new text, applied, refused)``. Each proposal is checked against the
    text as it stands after the ones before it: the criterion that covers it
    must still be there, so two stories cannot each give up their criterion
    because the other keeps one."""
    applied: list[Proposal] = []
    refused: dict[Proposal, str] = {}
    text = spec_text
    # A criterion cut down is still in the text but no longer asserts what it
    # was relied on for, and one that an earlier proposal relies on must stay
    # as it is: the proposals were all made against the document as it was.
    cut_down: set[tuple[str, str]] = set()
    relied_on: set[tuple[str, str]] = set()
    for p in proposals:
        why = ""
        mine = _find(text, p.trim_story, p.criterion)
        theirs = _find(text, p.covered_by_story, p.covered_by_criterion)
        if mine is None:
            why = "the specification does not state that criterion"
        elif theirs is None:
            why = "the criterion said to cover it is not in the specification"
        elif (theirs[0].key, spec_criteria._norm(theirs[1].title)) in cut_down:
            why = "the criterion said to cover it was itself cut down by another overlap"
        elif (mine[0].key, spec_criteria._norm(mine[1].title)) in relied_on:
            why = "another overlap relies on that criterion as it is"
        elif mine[0].key == theirs[0].key:
            why = "it is covered by a criterion of the same story"
        elif _is_nfr(mine[0].key, mine[1]) or _is_nfr(theirs[0].key, theirs[1]):
            why = "non-functional criteria repeat on purpose"
        elif p.action == "drop":
            text_after, why = spec_criteria.remove_criterion(text, mine[0].key, mine[1].title)
            if not why:
                text = text_after
        else:
            changed, done, refusals = spec_criteria.rewrite(
                text, {(mine[0].key, mine[1].title): p.new_steps}, refusal=_steps_refusal)
            if refusals:
                why = next(iter(refusals.values()))
            elif done:
                text = changed
        if why:
            refused[p] = why
        else:
            applied.append(p)
            cut_down.add((mine[0].key, spec_criteria._norm(mine[1].title)))
            relied_on.add((theirs[0].key, spec_criteria._norm(theirs[1].title)))
    return text, applied, refused


def report(applied: list[Proposal], refused: dict[Proposal, str], found: int) -> str:
    """The record of a run: what was changed, what was not and why."""
    lines = ["# Overlapping stories", "",
             f"{found} overlap(s) proposed: {len(applied)} applied, "
             f"{len(refused)} left as they were.", ""]
    if applied:
        lines += ["## Applied", ""]
        for p in applied:
            what = "removed" if p.action == "drop" else "reduced"
            lines.append(
                f"- {p.trim_story} — {what} \"{p.criterion}\": covered by "
                f"{p.covered_by_story} \"{p.covered_by_criterion}\". {p.why}".rstrip())
    if refused:
        lines += ["", "## Left as they were", ""]
        for p, why in refused.items():
            lines.append(
                f"- {p.trim_story} \"{p.criterion}\" ({p.action}): {why}")
    return "\n".join(lines) + "\n"
