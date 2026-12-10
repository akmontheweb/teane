"""Check the requirements specification before anything is built from it (ADR-0017).

A criterion no implementation can pass costs a build its repair budget and
leaves it partial however good the code is. lumina's specification expected
1 January to sort before 31 December when today is 31 December, and expected a
contact born in 2010 to be in the 18-30 age group. Reading the rules against
each other does not find either: they are found by working the example through.

Three steps, run after the requirements are written and before architecture:

1. **Find.** Every criterion is worked through against the shared rules, and
   the specification is read once for statements that contradict each other.
2. **Confirm.** A finding must quote the specification, and the quotes are
   checked to be there. A second call, which is not told what the first one
   concluded, has to reach the same conclusion. Anything in doubt is dropped.
3. **Resolve.** A wrong expected result is corrected; when the fault is in
   the example's input instead (a value that breaks a format rule, so the
   example cannot test what its title says), only that value is corrected and
   the expected result is kept. Either correction must still test what the
   title says. A contradiction between rules is settled by a recorded
   assumption. A criterion the build cannot verify, or a contradiction that
   cannot be settled without weakening the specification, goes into its
   ``Checked by hand`` table.

The specification is the only thing edited; the story database follows it
through :mod:`harness.spec_criteria`. ``product_spec`` is never touched.
Nothing here may stop a build: on any failure the specification is left as it
was and the check runs again next time.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import os
import re
from typing import Any, Optional

from harness import spec_criteria

logger = logging.getLogger(__name__)

REPORT_RELPATH = os.path.join("docs", "SPEC_CHECK.md")

MODE_RESOLVE = "resolve"
MODE_REPORT = "report"
MODES = (MODE_RESOLVE, MODE_REPORT)

WRONG = "wrong_expectation"
CONFLICT = "conflict"
UNVERIFIABLE = "unverifiable"

#: Where a wrong example's fault lies.
FAULT_RESULT = "result"
FAULT_INPUT = "input"
FAULTS = (FAULT_RESULT, FAULT_INPUT)

#: What happened to a finding.
CORRECTED = "corrected"
DECIDED = "decided"
MARKED = "marked"
OPEN = "open"
REPORTED = "reported"
OVER_LIMIT = "over_limit"
DROPPED = "dropped"
#: A call the finding needed failed: nothing is concluded, and the check is
#: incomplete so the next run asks again.
FAILED = "failed"

#: The ``not_checked`` entry for the reading of rule against rule.
RULES_ITEM = "the rules against each other"

#: Why a criterion may be left to a person. Anything else is the build's job.
MANUAL_KINDS: dict[str, str] = {
    "human-participants": "needs people: a usability study, a timed trial with users",
    "other-platform": "needs an operating system the build does not have (Windows, macOS, iOS, Android)",
    "specific-hardware": "pass or fail is defined on named hardware",
    "external-service": "needs a real third-party service or account",
    "delivery-process": "is about the repository or release process, not the running application",
    "load-at-scale": "needs a load or concurrency the build container cannot produce (hundreds of simultaneous users, a sustained throughput target)",
    "fault-injection": "needs the database, the network or the disk made to fail, and the specification gives no setting or seam to cause it",
    "unreachable-state": "needs an actor or a state the specification gives no way to create (a second kind of caller, a record that can only exist after a failure)",
}

_CAPABILITIES = (
    "The build runs in a Linux container. Its tests call the application's HTTP "
    "API, usually with a fresh database for each test, and open its screens in "
    "a headless Chromium browser to click and type. It has no human "
    "participants, no Windows or macOS machine, no particular physical "
    "hardware and no accounts at third-party services."
)

_NOT_UNVERIFIABLE = (
    "A criterion that needs a particular date, a particular time zone, a large "
    "data set or several steps to set up is NOT unverifiable. Hard to test is "
    "not unverifiable. If any part of the expected result can be checked, the "
    "criterion is verifiable."
)

_PRECEDENCE = (
    "When two statements disagree, the one to keep is decided in this order: "
    "(1) the product specification; (2) the project-wide rules and product "
    "decisions; (3) the data model; (4) otherwise the more conservative "
    "reading (reject rather than guess, keep data rather than discard it). "
    "A decision may not remove or weaken a requirement. Narrowing one statement "
    "for just the input in dispute is how a contradiction is settled; that is "
    "not removing a requirement."
)

_UNSTATED = (
    "A value an example does not mention is open, not empty: a test may choose "
    "any value for it. An expected result is wrong only if NO choice of the "
    "unmentioned values would let an implementation that obeys the rules "
    "produce it."
)

_QUOTING = (
    "Each quotation is one unbroken run of text copied exactly as written, "
    "without ellipses and without a label or table name you added."
)

_FAULT = (
    "Decide where the fault lies. It is in the RESULT when the example's input "
    "is valid and the rules give another outcome. It is in the INPUT when a "
    "value in the Given or When breaks a rule (a format, a range, a required "
    "field), so the example cannot reach what its title says it tests: a "
    "\"missing record returns not found\" example whose id is not a valid id "
    "tests a malformed id, not a missing record. Then the value is what is "
    "wrong, and the expected result follows the title."
)

_SETTLED = (
    "A disagreement that an assumption in the specification already settles is "
    "not a contradiction. Differences of wording, missing detail and matters "
    "one statement leaves open are not contradictions."
)


@dataclasses.dataclass(frozen=True)
class CheckSettings:
    """``spec_check`` in the configuration."""

    enabled: bool = True
    mode: str = MODE_RESOLVE
    max_chars_per_call: int = 12000
    concurrency: int = 4
    max_findings: int = 30
    max_correction_attempts: int = 2
    max_product_spec_chars: int = 24000
    cache_warmup_seconds: float = 30.0
    max_incomplete_runs: int = 2

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "CheckSettings":
        raw = dict((config or {}).get("spec_check") or {})
        base = cls()
        mode = str(raw.get("mode", base.mode)).strip().lower()
        if mode not in MODES:
            logger.warning("[spec-check] unknown spec_check.mode %r; using %r.",
                           mode, MODE_REPORT)
            mode = MODE_REPORT
        return cls(
            enabled=bool(raw.get("enabled", base.enabled)),
            mode=mode,
            max_chars_per_call=max(1, int(raw.get("max_chars_per_call", base.max_chars_per_call))),
            concurrency=max(1, int(raw.get("concurrency", base.concurrency))),
            max_findings=max(0, int(raw.get("max_findings", base.max_findings))),
            max_correction_attempts=max(
                1, int(raw.get("max_correction_attempts", base.max_correction_attempts))),
            max_product_spec_chars=max(
                0, int(raw.get("max_product_spec_chars", base.max_product_spec_chars))),
            cache_warmup_seconds=max(
                0.0, float(raw.get("cache_warmup_seconds", base.cache_warmup_seconds))),
            max_incomplete_runs=max(
                0, int(raw.get("max_incomplete_runs", base.max_incomplete_runs))),
        )


@dataclasses.dataclass
class Finding:
    kind: str
    fault: str = ""       # WRONG only: FAULT_RESULT or FAULT_INPUT
    story_key: str = ""
    title: str = ""
    ident: str = ""       # the criterion examined, when there is one
    checked: str = ""     # its fingerprint as examined (see _fingerprint)
    quote_a: str = ""
    quote_b: str = ""
    example: str = ""
    working: str = ""
    old_steps: str = ""
    new_steps: str = ""
    decision: str = ""
    category: str = ""
    why: str = ""
    outcome: str = ""
    note: str = ""


@dataclasses.dataclass
class CheckResult:
    findings: list[Finding] = dataclasses.field(default_factory=list)
    criteria: int = 0
    not_checked: list[str] = dataclasses.field(default_factory=list)
    skipped: str = ""
    changed: bool = False
    budget_remaining_usd: float = 0.0
    #: Whether every reading and every call it needed was made.
    complete: bool = False

    def count(self, outcome: str) -> int:
        return sum(f.outcome == outcome for f in self.findings)


@dataclasses.dataclass(frozen=True)
class _Entry:
    """One criterion under examination."""

    ident: str
    story_key: str
    criterion: spec_criteria.Criterion
    context: str          # the story's text without its criteria

    @property
    def statement(self) -> str:
        return spec_criteria.statement(self.criterion.title, self.criterion.detail)


@dataclasses.dataclass(frozen=True)
class _Story:
    key: str
    text: str
    entries: list[_Entry]


# ---------------------------------------------------------------------------
# Reading the specification
# ---------------------------------------------------------------------------

_OMIT_RE = spec_criteria.section_re("Traceability matrix|Checked by hand")
_ASSUMPTIONS_RE = spec_criteria.section_re(
    "Assumptions", exact=False, also_ends_at=r"^---[ \t]*\r?$")
_ASM_RE = re.compile(r"\bASM-(\d+)")


def _without_criteria(body: str, criteria: list[spec_criteria.Criterion]) -> str:
    """A story's text with its scenarios removed, so a second reading of one
    criterion does not see the others, or its own earlier wording."""
    lines = body.split("\n")
    drop: set[int] = set()
    for criterion in criteria:
        if criterion.first < 0:
            continue
        head = criterion.first - 1
        while head >= 0 and not spec_criteria.SCENARIO_TITLE_RE.match(
                spec_criteria.strip_blockquotes(lines[head].rstrip("\r"))):
            head -= 1
        drop.update(range(max(0, head), criterion.end))
    return "\n".join(line for i, line in enumerate(lines) if i not in drop).strip()


def _read_stories(text: str) -> list[_Story]:
    from harness import story_state
    from harness.spec_reconciler import story_spans

    stories: list[_Story] = []
    number = 0
    for key, _title, start, end in story_spans(text):
        key = story_state._canon(key)
        body = _OMIT_RE.sub("", text[start:end])
        body = _ASSUMPTIONS_RE.sub("", body)
        criteria = spec_criteria.parse_criteria(body)
        context = _without_criteria(body, criteria)
        titles = [" ".join(c.title.split()).casefold() for c in criteria]
        shared = sorted({c.title for c, t in zip(criteria, titles) if titles.count(t) > 1})
        if shared:
            # Each is still examined, but a correction cannot be written to
            # one of them by its title, and the database cannot tell them
            # apart.
            logger.warning(
                "[spec-check] %s has more than one criterion titled %s; give "
                "each its own title.", key, "; ".join(repr(t) for t in shared))
        entries = []
        for criterion in criteria:
            number += 1
            entries.append(_Entry(f"C{number}", key, criterion, context))
        stories.append(_Story(key, body.strip(), entries))
    return stories


def shared_rules(text: str) -> str:
    """The specification's project-wide rules, data model and assumptions:
    what every criterion is judged against."""
    from harness.spec_slice import cross_cutting_context

    return _OMIT_RE.sub("", cross_cutting_context(text)).strip()


def _batches(stories: list[_Story], max_chars: int) -> list[list[_Story]]:
    out: list[list[_Story]] = []
    size = 0
    for story in stories:
        if not story.entries:
            continue
        if not out or size + len(story.text) > max_chars:
            out.append([])
            size = 0
        out[-1].append(story)
        size += len(story.text)
    return out


_LINE_MARKER_RE = re.compile(r"(?m)^[ \t]*(?:[-*+]|\d+[.)])[ \t]+")


def _flat(text: str) -> str:
    """Text as compared when looking for a quotation: markup, line breaks and
    typographic variants do not count."""
    text = spec_criteria.strip_blockquotes(text or "")
    # A list marker at the start of a line is layout, not wording: a model
    # quoting bulleted steps joins them without the bullets (lumina 01a25661:
    # a genuine finding dropped as "not in the specification").
    text = _LINE_MARKER_RE.sub("", text)
    text = text.translate(str.maketrans({
        "‘": "'", "’": "'", "“": '"', "”": '"',
        "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-"}))
    text = re.sub(r"[*`_|]+", "", text)
    return " ".join(text.split()).casefold()


#: Shorter than this, a "quotation" would be found in almost any text.
_MIN_QUOTE_CHARS = 8
#: A quotation from the one criterion being judged: a few lines, so a short
#: value such as ``id=bc2`` is still evidence (lumina 01a25661: a wrong input
#: whose whole quotation was that value was dropped as "not in the
#: specification").
_MIN_EXAMPLE_QUOTE_CHARS = 3


def _quoted(source_flat: str, quote: str, minimum: int = _MIN_QUOTE_CHARS) -> bool:
    flat = _flat(quote).strip(' ."\'')
    return len(flat) >= minimum and flat in source_flat


def _quoted_from_example(entry: _Entry, quote: str) -> bool:
    """Whether ``quote`` is from the criterion being judged. A quotation
    shorter than :data:`_MIN_QUOTE_CHARS` must be a whole value the criterion
    states (``bc2`` of ``id=bc2``), not a word that is in any sentence
    (review of cf14b7b: "the" passed)."""
    flat = _flat(quote).strip(' ."\'')
    if not _quoted(_flat(entry.statement), quote, _MIN_EXAMPLE_QUOTE_CHARS):
        return False
    if len(flat) >= _MIN_QUOTE_CHARS:
        return True
    whole = re.compile(rf"(?<![\w]){re.escape(flat)}(?![\w])")
    return any(whole.search(_flat(value))
               for value in spec_criteria.literals(entry.statement))


#: The tail :func:`_add_decisions` writes after a decision, quoting the two
#: statements it settles.
_SETTLES_RE = re.compile(r"This settles \".*?\" against \".*?\" \(specification check\)\.")


def _source(spec: str) -> str:
    """The specification as a finding may quote it: without this check's own
    output (its ``Checked by hand`` table, and the quotations in the
    assumptions it recorded), which a finding could otherwise quote as if it
    were a requirement (review of cf14b7b)."""
    return _SETTLES_RE.sub("", _OMIT_RE.sub("", spec))


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


def _salvage_rows(text: str, key: str) -> list[Any]:
    """The complete objects at the start of the ``key`` list of a JSON reply
    that does not parse, usually because it was cut off at the output limit.

    The rules pass once lost all 208 of its rows to one unterminated string at
    the end (lumina 01a255c8).
    """
    match = re.search(r'"%s"\s*:\s*\[' % re.escape(key), text)
    if not match:
        return []
    decoder = json.JSONDecoder()
    rows: list[Any] = []
    at = match.end()
    while True:
        while at < len(text) and text[at] in " \t\r\n,":
            at += 1
        if at >= len(text) or text[at] != "{":
            return rows
        try:
            row, at = decoder.raw_decode(text, at)
        except ValueError:
            return rows
        rows.append(row)


class _Model:
    def __init__(
        self, gateway: Any, budget: float, floor: float, concurrency: int,
        system: str,
    ):
        self.gateway = gateway
        self.budget = budget
        self.floor = floor
        self._slots = asyncio.Semaphore(concurrency)
        self.failed = 0
        # The same first message for every call of the check, so the
        # provider's prefix cache serves the rules and the product
        # specification after the first call (lumina 01a255c8: every call put
        # them inside one user message after call-specific text, and missed).
        self.system = system

    async def ask(
        self, prompt: str, family: str, *, wide: bool = False, rows_key: str = "",
        essential: bool = True,
    ) -> Optional[dict[str, Any]]:
        """The model's JSON object, or None. Never raises.

        ``wide`` is for the one call that reads the whole specification. With
        reasoning on it spent its whole output budget thinking and returned
        nothing (lumina, twice: about seven minutes each, then the answer in
        seconds without it), so it goes to the reviewer role when one is set.

        ``rows_key`` names a list in the reply. When the reply does not parse,
        its complete rows are kept and ``"_cut_off": True`` is set.

        A call that is not ``essential`` leaves the check complete when it
        fails: the cache primer, and the readings that find candidates, whose
        caller records what went unread in ``not_checked`` and asks again, so
        a failure followed by a successful retry loses nothing.
        """
        from harness.decomposition import strip_json_fence
        from harness.gateway import NodeRole

        role = NodeRole.PLANNING
        if wide and self.gateway.select_model(NodeRole.DECOMPOSITION_REVIEWER):
            role = NodeRole.DECOMPOSITION_REVIEWER
        async with self._slots:
            if self.budget <= self.floor:
                self.failed += essential
                return None
            before = self.budget
            try:
                response, after = await self.gateway.dispatch(
                    messages=[
                        {"role": "system", "content": self.system},
                        {"role": "user", "content": prompt},
                    ],
                    role=role,
                    budget_remaining_usd=before,
                    cache_family=f"spec_check:{family}",
                    # Only the system message is shared between calls; the
                    # user message is each call's own question.
                    stable_messages=1,
                )
                # Calls run side by side: take off what this one spent.
                self.budget -= max(0.0, before - float(after))
                raw = strip_json_fence(getattr(response, "content", "") or "")
            except Exception as exc:  # noqa: BLE001 — never stop a build
                logger.warning("[spec-check] %s call failed: %s", family, exc)
                self.failed += essential
                return None
        try:
            data = json.loads(raw)
        except ValueError as exc:
            rows = _salvage_rows(raw, rows_key) if rows_key else []
            if not rows:
                logger.warning("[spec-check] %s call failed: %s", family, exc)
                self.failed += essential
                return None
            logger.warning(
                "[spec-check] %s reply did not parse (%s); keeping its %d "
                "complete row(s).", family, exc, len(rows))
            return {rows_key: rows, "_cut_off": True}
        if not isinstance(data, dict):
            self.failed += essential
            return None
        return data


def _text(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    return value.strip() if isinstance(value, str) else ""


def _product(product_spec: str) -> str:
    return f"\n\n# Product specification (highest authority)\n{product_spec}" if product_spec else ""


def _system_prompt(rules: str, product_spec: str) -> str:
    """The first message of every call: the same text each time, so after the
    first call the provider serves it from its prefix cache."""
    return (
        "You are checking a software requirements specification before it is "
        "built. Each request below asks one question about it; answer only "
        "that question, in the JSON it asks for.\n\n"
        f"# Shared rules\n{rules}{_product(product_spec)}"
    )


# ---------------------------------------------------------------------------
# 1. Find
# ---------------------------------------------------------------------------


def _manual_kinds() -> str:
    return "\n".join(f'- "{k}": {v}' for k, v in MANUAL_KINDS.items())


def _examples_prompt(batch: list[_Story]) -> str:
    kinds = _manual_kinds()
    stories = []
    for story in batch:
        listed = "\n".join(
            f"{e.ident}: " + e.statement.replace("\n", "\n    ") for e in story.entries)
        stories.append(f"## {story.key}\n{story.entries[0].context}\n\n"
                       f"### Criteria of {story.key} to judge\n{listed}")
    return (
        "Find acceptance criteria that no correct implementation could pass, "
        "and criteria this build cannot verify.\n\n"
        "# Stories\n" + "\n\n".join(stories) + "\n\n"
        "# Task\n"
        "Work through EVERY listed criterion. Take its Given and When as exact "
        "inputs, apply every rule that governs them (shared rules, data model, "
        "assumptions, the story's own notes), compute what the system must do, "
        "and only then compare with its Then. Do dates, ages and counts step "
        f"by step. {_UNSTATED}\n\n"
        "Verdicts:\n"
        '- "ok"\n'
        f'- "{WRONG}": the rules require a different result than the Then '
        "states, or a value in the example's input breaks a rule so the "
        "example cannot test what its title says.\n"
        f'- "{CONFLICT}": two statements (two rules, or a default and a rule) '
        "cannot both hold. An example's own input value breaking a rule is "
        f'not a conflict: it is "{WRONG}" with fault "{FAULT_INPUT}".\n'
        f'- "{UNVERIFIABLE}": nothing in the expected result can be checked by '
        "this build, for one of the reasons listed.\n\n"
        f"{_FAULT}\n\n{_SETTLED}\n\n{_PRECEDENCE}\n\n"
        f"What the build can do: {_CAPABILITIES}\n{_NOT_UNVERIFIABLE}\n"
        f"Reasons:\n{kinds}\n\n"
        "Return ONLY a JSON object, one result per listed criterion:\n"
        '{"results": [{"id": "C1", "working": "<the calculation, briefly>", '
        '"verdict": "ok"}]}\n'
        f'For "{WRONG}" add "fault" ("{FAULT_RESULT}" or "{FAULT_INPUT}"), '
        '"quote_rule" (copied exactly from a rule), "quote_example" (copied '
        'exactly from the criterion) and "corrected_steps" (all its '
        "Given/When/Then lines, one per line). For a fault in the result, the "
        "Given and When lines stay unchanged and only the expected result is "
        "corrected. For a fault in the input, only the values in the Given "
        "and When lines change, with the same wording, so the example tests "
        "what its title says; the Then lines stay as they are except that a "
        "value you change is changed the same way wherever a Then line "
        "repeats it.\n"
        f'For "{CONFLICT}" add "quote_a" and "quote_b" (copied exactly), '
        '"example" (one concrete input for which they demand different '
        'results) and "decision" (one or two sentences that settle it).\n'
        f'For "{UNVERIFIABLE}" add "reason" (one of the names above) and "why".\n'
        f"{_QUOTING}"
    )


def _story_statements(stories: list[_Story]) -> str:
    """The stories' statements without their criteria. Each criterion is
    examined on its own, so they are left out of the reading of rule against
    rule; the shared rules are in the system message."""
    return "\n\n".join(
        f"## {s.key}\n{s.entries[0].context}" for s in stories if s.entries)


def _rules_prompt(stories: list[_Story], max_rows: int) -> str:
    # This reading goes to a model without a reasoning channel, so it works
    # out each candidate pair in its reply. Each row therefore states what
    # each statement requires for the input and ends with the model's own
    # verdict; rows it found consistent are discarded without another call
    # (lumina 01a25661: 32 rows, 26 of them pairs whose own working said they
    # agree). The row limit keeps the reply short (lumina 01a255c8: 208 rows
    # until the output ran out).
    return (
        "Find contradictions in this requirements specification: pairs of "
        "statements for which there is a concrete input where one requires a "
        "result the other forbids. Defaults and data-model constraints are "
        "where they most often hide.\n\n"
        f"# Statements of the stories\n{_story_statements(stories)}\n\n"
        f"{_SETTLED}\n\n{_PRECEDENCE}\n\n"
        "Return ONLY a JSON object:\n"
        '{"conflicts": [{"quote_a": "...", "quote_b": "...", "example": '
        '"<one concrete input>", "requires_a": "<the result statement A '
        'requires for that input>", "requires_b": "<the result statement B '
        'requires for that input>", "both_can_hold": false, '
        '"decision": "<one or two sentences that settle it>"}]}\n'
        '"both_can_hold" is your verdict after writing the two requirements: '
        "true when one implementation could meet both for that input. Rows "
        "where it is true are discarded, so add a row only for a pair you "
        "expect to contradict, and never list the same pair twice. List at "
        f"most {max_rows} rows, the most certain first, and stop there. "
        f"{_QUOTING} A consistent specification has none: an empty list, "
        '{"conflicts": []}, is the expected answer.'
    )


async def _find_examples(
    model: _Model, batch: list[_Story], source_flat: str, result: CheckResult,
) -> list[Finding]:
    entries = {e.ident: e for story in batch for e in story.entries}
    verdicts: dict[str, dict[str, Any]] = {}
    for _attempt in range(2):
        missing = [i for i in entries if i not in verdicts]
        if not missing:
            break
        asked = [dataclasses.replace(s, entries=[e for e in s.entries if e.ident in missing])
                 for s in batch]
        data = await model.ask(
            _examples_prompt([s for s in asked if s.entries]),
            "examples", essential=False)
        rows = (data or {}).get("results")
        for row in rows if isinstance(rows, list) else []:
            if isinstance(row, dict) and str(row.get("id")) in entries:
                verdicts[str(row["id"])] = row
    findings: list[Finding] = []
    for ident, entry in entries.items():
        row = verdicts.get(ident)
        if row is None:
            result.not_checked.append(f"{entry.story_key}: {entry.criterion.title}")
            continue
        verdict = _text(row, "verdict")
        if verdict not in (WRONG, CONFLICT, UNVERIFIABLE):
            continue
        finding = Finding(
            kind=verdict, story_key=entry.story_key, title=entry.criterion.title,
            ident=ident, checked=_fingerprint(entry.statement),
            working=_text(row, "working"),
            old_steps=entry.criterion.detail or entry.criterion.title)
        if verdict == WRONG:
            fault = _text(row, "fault")
            finding.fault = fault if fault in FAULTS else FAULT_RESULT
            finding.quote_a = _text(row, "quote_rule")
            finding.quote_b = _text(row, "quote_example")
            finding.new_steps = _text(row, "corrected_steps")
            if not (_quoted(source_flat, finding.quote_a)
                    and _quoted_from_example(entry, finding.quote_b)):
                finding.outcome, finding.note = DROPPED, "its quotations are not in the specification"
        elif verdict == CONFLICT:
            finding.quote_a = _text(row, "quote_a")
            finding.quote_b = _text(row, "quote_b")
            finding.example = _text(row, "example")
            finding.decision = _text(row, "decision")
            if not (_quoted(source_flat, finding.quote_a)
                    and _quoted(source_flat, finding.quote_b) and finding.example):
                finding.outcome, finding.note = DROPPED, "its quotations are not in the specification"
        else:
            finding.category = _text(row, "reason")
            finding.why = _text(row, "why")
            if finding.category not in MANUAL_KINDS:
                finding.outcome, finding.note = DROPPED, "not a reason a criterion may be left to a person"
        findings.append(finding)
    return findings


async def _find_rule_conflicts(
    model: _Model, stories: list[_Story], source_flat: str, result: CheckResult,
    max_rows: int,
) -> list[Finding]:
    data = await model.ask(_rules_prompt(stories, max_rows), "rules", wide=True,
                           rows_key="conflicts", essential=False)
    rows = (data or {}).get("conflicts")
    if not isinstance(rows, list):
        result.not_checked.append(RULES_ITEM)
        return []
    if (data or {}).get("_cut_off"):
        # The rows that did arrive are real findings; the rest of the reading
        # is missing, so the check is recorded as incomplete.
        logger.warning(
            "[spec-check] the reading of the rules against each other was cut "
            "off; %d complete row(s) kept.", len(rows))
        result.not_checked.append(
            f"{RULES_ITEM} (the reply was cut off after {len(rows)} complete row(s))")
    findings = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        requires_a, requires_b = _text(row, "requires_a"), _text(row, "requires_b")
        finding = Finding(
            kind=CONFLICT, quote_a=_text(row, "quote_a"), quote_b=_text(row, "quote_b"),
            example=_text(row, "example"),
            working=(f"A requires: {requires_a} B requires: {requires_b}"
                     if requires_a or requires_b else _text(row, "working")),
            decision=_text(row, "decision"))
        if row.get("both_can_hold") is True:
            finding.outcome, finding.note = DROPPED, "the reading itself found both can hold"
        elif requires_a and requires_b and _flat(requires_a) == _flat(requires_b):
            finding.outcome, finding.note = DROPPED, "its two statements require the same result"
        elif not (_quoted(source_flat, finding.quote_a)
                  and _quoted(source_flat, finding.quote_b) and finding.example):
            finding.outcome, finding.note = DROPPED, "its quotations are not in the specification"
        findings.append(finding)
    consistent = sum(f.note == "the reading itself found both can hold" for f in findings)
    if consistent:
        logger.info(
            "[spec-check] the rules reading found %d of its %d row(s) consistent "
            "on its own working; they are not confirmed.", consistent, len(findings))
    # The limit counts the rows that remain findings, after the reading's own
    # verdicts: capping first let rows it found consistent take the places of
    # genuine contradictions further down.
    genuine = [f for f in findings if not f.outcome]
    for finding in genuine[max_rows:]:
        finding.outcome = OVER_LIMIT
        finding.note = "over spec_check.max_findings"
    if len(genuine) > max_rows:
        logger.warning(
            "[spec-check] the rules reading returned %d possible contradictions; "
            "the first %d are confirmed (spec_check.max_findings).",
            len(genuine), max_rows)
    return findings


def _unique(findings: list[Finding]) -> list[Finding]:
    """One finding per pair of statements or per criterion. Of copies, the
    first still to be confirmed is kept: a copy dropped on the reading's own
    verdict must not hide one it did not drop."""
    kept: dict[Any, int] = {}
    out: list[Finding] = []
    for finding in findings:
        if finding.kind == CONFLICT:
            key: Any = (CONFLICT, frozenset((_flat(finding.quote_a), _flat(finding.quote_b))))
        else:
            # By criterion, not title: two criteria of a story may share a
            # title, and one's finding must not hide the other's.
            key = (finding.kind, finding.ident or (finding.story_key, finding.title))
        if key not in kept:
            kept[key] = len(out)
            out.append(finding)
        elif out[kept[key]].outcome == DROPPED and not finding.outcome:
            out[kept[key]] = finding
    return out


# ---------------------------------------------------------------------------
# 2. Confirm, and 3. resolve
# ---------------------------------------------------------------------------


def _outcome_prompt(entry: _Entry, steps: str) -> str:
    return (
        "Decide whether one example is right: its expected result must be what "
        "the rules require for its input, and its input must let it test what "
        "its title says. Start from its Given and When, check each value "
        "against the rules, work out the result step by step, and only then "
        f"read the Then. {_UNSTATED}\n\n{_FAULT}\n\n"
        f"# Story {entry.story_key}\n{entry.context}\n\n"
        f"# Example\n{entry.criterion.title}\n{steps}\n\n"
        "Return ONLY a JSON object: "
        '{"working": "<the calculation>", "required_result": "<what the rules '
        'require for this input>", "follows_rules": true or false, '
        '"tests_title": true or false, "fault": "result" or "input"}. '
        '"follows_rules" is false only when an implementation that obeys the '
        "rules would fail this example. \"tests_title\" is false only when a "
        "value in the input keeps the example from testing what its title "
        'says. Give "fault" only when one of them is false.'
    )


def _fault_of(reading: dict[str, Any] | None, fallback: str) -> str:
    """The half of the example a reading puts the fault in: its ``fault``
    when it names one, otherwise what its two verdicts imply, and only when
    they do not say, ``fallback``."""
    reading = reading or {}
    fault = _text(reading, "fault")
    if fault in FAULTS:
        return fault
    follows, tests = reading.get("follows_rules"), reading.get("tests_title")
    if tests is False and follows is not False:
        return FAULT_INPUT
    if follows is False and tests is not False:
        return FAULT_RESULT
    return fallback


def _correct_prompt(entry: _Entry, fault: str, required: str, problem: str) -> str:
    if not entry.criterion.detail:
        task = (
            "This one-line acceptance criterion is wrong: no implementation "
            "that obeys the rules can meet it as written. Correct it so that "
            "it states what the rules require and still tests what it is "
            "about. Keep it one line, keep every exact value it states that "
            "is not wrong, and keep it as specific as before.")
        shape = '{"corrected_steps": "<the corrected criterion, one line>"}'
    elif fault == FAULT_INPUT:
        task = (
            "A value in this example's input breaks a rule, so the example "
            "cannot test what its title says. Change only the values in its "
            "Given and When lines so that they follow the rules and the "
            "example tests its title, and keep the wording of every line. "
            "Choose values for which every Then line stays true exactly as "
            "written: where a Then line states something worked out from a "
            "value (an age from a birth year, a count, a date), choose the "
            "value that gives what the Then line states. Change nothing "
            "else in a Then line, except that where it repeats a value you "
            "changed (an id in a request path, a name on a card), it changes "
            "there to the same new value. Do not reuse a value the example "
            "gives to something else unless the title needs them to be the "
            "same (the owner of a record making the request). Never change a "
            "field name, the request method, a part of a request path that "
            "names the route, or a setting such as true or false.")
        shape = ('{"corrected_steps": "<all the Given/When/Then lines, one per '
                 'line>"}')
    else:
        task = (
            "Correct the expected result of this example. Keep every Given "
            "and When line exactly as it is. Keep the checks as specific as "
            "before.")
        shape = ('{"corrected_steps": "<all the Given/When/Then lines, one per '
                 'line>"}')
    return (
        f"{task}\n\n{_FAULT}\n\n"
        f"# Story {entry.story_key}\n{entry.context}\n\n"
        f"# Example\n{entry.criterion.title}\n{entry.criterion.detail}\n\n"
        f"# What the rules require\n{required}\n\n"
        + (f"# Why the last correction was not accepted\n{problem}\n\n" if problem else "")
        + f"Return ONLY a JSON object: {shape}"
    )


def _correction_refusal(fault: str, old: spec_criteria.Criterion, steps: str) -> str:
    if not old.detail:
        return spec_criteria.one_line_correction_refusal(old, steps)
    if fault == FAULT_INPUT:
        return spec_criteria.input_correction_refusal(old, steps)
    return spec_criteria.correction_refusal(old, steps)


def _failed(finding: Finding, step: str) -> None:
    finding.outcome = FAILED
    finding.note = f"the {step} call failed; it is checked again next run"


def _example_of(entry: _Entry, steps: str) -> _Entry:
    """``entry`` as it reads with ``steps``: a one-line criterion is its own
    title, so a correction of it replaces the title shown."""
    if entry.criterion.detail:
        return entry
    return dataclasses.replace(
        entry, criterion=dataclasses.replace(entry.criterion, title=steps))


async def _confirm_wrong(
    model: _Model, entry: _Entry, finding: Finding, attempts: int,
) -> None:
    second = await model.ask(_outcome_prompt(entry, entry.criterion.detail), "confirm")
    if second is None:
        # A failed call is not a reading that found it right (review of
        # cf14b7b: it was taken as one and an open row was removed).
        _failed(finding, "second reading")
        return
    if second.get("follows_rules") is not False and second.get("tests_title") is not False:
        finding.outcome, finding.note = DROPPED, "a second reading did not find it wrong"
        return
    # The second reading looked at this example alone; where it names the
    # fault, it decides which half of the example is corrected.
    fault = _fault_of(second, finding.fault or FAULT_RESULT)
    required = _text(second, "required_result")
    # The first reading's correction is only of use when it fixed the same half.
    steps = finding.new_steps if fault == (finding.fault or FAULT_RESULT) else ""
    problem = ""
    for attempt in range(attempts):
        if attempt or not steps:
            revised = await model.ask(
                _correct_prompt(entry, fault, required, problem), "correct")
            if revised is None:
                _failed(finding, "correction")
                return
            steps = _text(revised, "corrected_steps")
        problem = _correction_refusal(fault, entry.criterion, steps)
        if problem:
            finding.new_steps = steps
            continue
        shown = _example_of(entry, steps)
        check = await model.ask(
            _outcome_prompt(shown, steps if entry.criterion.detail else ""), "confirm")
        if check is None:
            _failed(finding, "confirming")
            return
        finding.new_steps = steps
        if check.get("follows_rules") is True and check.get("tests_title") is True:
            finding.outcome, finding.fault = CORRECTED, fault
            return
        if (fault == FAULT_RESULT and entry.criterion.detail
                and check.get("follows_rules") is True
                and check.get("tests_title") is False):
            # The result now follows from the input, but the input still does
            # not test the title: the input was at fault all along.
            fault = FAULT_INPUT
            problem = ("its expected result follows the rules, but its input "
                       "does not test what its title says: " + _text(check, "working"))
            continue
        problem = "a second reading found it still wrong: " + _text(check, "required_result")
    finding.fault = fault
    finding.outcome = OPEN
    finding.note = f"no correction was accepted ({problem})"


async def _confirm_conflict(
    model: _Model, context: str, finding: Finding,
    decide: bool, attempts: int, settled: list[str], ask: bool = False,
) -> None:
    base = (
        ("# Decisions already recorded\n"
         + "\n".join(f"- {d}" for d in settled) + "\n\n" if settled else "")
        + (f"# Story\n{context}\n\n" if context else "")
        + f"# Statement A\n{finding.quote_a}\n\n# Statement B\n{finding.quote_b}\n\n"
        f"# Input\n{finding.example}\n\n"
    )
    second = await model.ask(
        "Can one implementation obey both statements for this input? Read each "
        "in its context first; one may be an exception to, or a detail of, the "
        "other. Both can hold only when ONE result satisfies both for this "
        "input. If they give the input different values of a single-valued "
        "field (a group, a status, a category, a code), different status "
        "codes or different orders, they cannot both hold, even when each "
        f"has a reading of its own. {_SETTLED}\n\n{base}"
        'Return ONLY a JSON object: {"working": "...", "both_can_hold": true '
        "or false}", "confirm")
    if second is None:
        _failed(finding, "second reading")
        return
    if second.get("both_can_hold") is not False:
        finding.outcome, finding.note = DROPPED, "a second reading found both can hold"
        return
    if ask:
        finding.outcome, finding.note = OPEN, "left for a person to decide"
        return
    if not decide:
        finding.outcome = REPORTED
        finding.note = "the architecture is reused, so no decision was recorded"
        return
    decision, problem = finding.decision, ""
    for attempt in range(attempts):
        if attempt or not decision:
            revised = await model.ask(
                "Two statements of a specification contradict each other. "
                f"Write the decision that settles it. {_PRECEDENCE}\n\n{base}"
                + (f"# Why the last decision was not accepted\n{problem}\n\n"
                   if problem else "")
                + 'Return ONLY a JSON object: {"decision": "<one or two '
                'sentences>"}', "decide")
            if revised is None:
                _failed(finding, "decision")
                return
            decision = _text(revised, "decision")
        if not decision:
            continue
        verdict = await model.ask(
            "Two statements of a specification contradict each other and a "
            f"decision is proposed. {_PRECEDENCE}\n\n{base}"
            f"# Proposed decision\n{decision}\n\n"
            "Accept it only if it settles the contradiction, follows that order "
            "and removes or weakens no requirement.\n"
            'Return ONLY a JSON object: {"working": "...", "acceptable": true '
            'or false, "why": "<if false, what is wrong with it>"}', "confirm")
        if verdict is None:
            _failed(finding, "confirming")
            return
        if verdict.get("acceptable") is True:
            finding.decision, finding.outcome = decision, DECIDED
            return
        problem = f"{decision} — {_text(verdict, 'why')}"
    finding.outcome = OPEN
    finding.note = f"no decision was accepted that keeps every requirement ({problem})"


async def _confirm_unverifiable(model: _Model, entry: _Entry, finding: Finding) -> None:
    second = await model.ask(
        "Can an automated build check any part of this acceptance criterion's "
        f"expected result?\n\n{_CAPABILITIES}\n{_NOT_UNVERIFIABLE}\n"
        "A measurement made on other hardware, a stand-in for the people or a "
        "simulation of the platform is not a check. What the build cannot do:\n"
        f"{_manual_kinds()}\n\n"
        f"# Story {entry.story_key}\n{entry.context}\n\n"
        f"# Criterion\n{entry.statement}\n\n"
        'Return ONLY a JSON object: {"working": "...", "checkable_in_build": '
        "true or false}", "confirm")
    if second is None:
        _failed(finding, "second reading")
        return
    if second.get("checkable_in_build") is not False:
        finding.outcome, finding.note = DROPPED, "a second reading found part of it can be checked"
        return
    finding.outcome = MARKED


# ---------------------------------------------------------------------------
# Writing the specification and the report
# ---------------------------------------------------------------------------


def _add_decisions(spec: str, decided: list[Finding]) -> str:
    if not decided:
        return spec
    cr = "\r" if "\r\n" in spec else ""
    number = max((int(n) for n in _ASM_RE.findall(spec)), default=0)
    lines = []
    have = " ".join(spec.split()).casefold()
    for finding in decided:
        decision = " ".join(finding.decision.split()).rstrip(".")
        if decision.casefold() in have:
            continue  # an incomplete run's retry decided the same thing again
        number += 1
        lines.append(
            f"- **ASM-{number:03d}:** {decision}. This settles "
            f"\"{' '.join(finding.quote_a.split())}\" against "
            f"\"{' '.join(finding.quote_b.split())}\" (specification check)."
            f"{cr}")
    if not lines:
        return spec
    block = "\n".join(lines) + "\n"
    section = _ASSUMPTIONS_RE.search(spec)
    if not section:
        return f"{spec.rstrip()}{cr}\n{cr}\n## Assumptions and dependencies{cr}\n{cr}\n{block}"
    end = section.start() + len(section.group(0).rstrip())
    return f"{spec[:end]}{cr}\n{block.rstrip()}{spec[end:]}"


def _resolved(finding: Finding) -> bool:
    """Whether this check settled the finding: corrected, decided, or found
    not to hold by a reading of it alone. A finding the first reading did not
    raise again, or dropped for its quotations, is not settled: the readings
    vary from run to run. Nor is one whose call failed."""
    return finding.outcome in (CORRECTED, DECIDED) or (
        finding.outcome == DROPPED and finding.note.startswith("a second reading"))


def _title_key(title: str) -> str:
    return " ".join((title or "").split())


def _row_keys(finding: Finding) -> list[tuple[str, str]]:
    """The keys a hand-check row for this finding is written under."""
    if finding.title:
        return [(finding.story_key, _title_key(finding.title))]
    a, b = _title_key(finding.quote_a), _title_key(finding.quote_b)
    return [("", f"{a} / {b}"), ("", f"{b} / {a}")]


def _word_bag(text: str) -> tuple[str, ...]:
    return tuple(sorted(re.findall(r"\w+", (text or "").casefold())))


def _fingerprint(text: str) -> str:
    """A short hash of a criterion as written, so an open row can tell when
    a person has since changed the criterion."""
    return hashlib.sha256(" ".join((text or "").split()).casefold().encode("utf-8")).hexdigest()[:8]


def _statements_still_there(title: str, source_flat: str) -> bool:
    """Whether a between-rules row's two quotations (``a / b``) are both
    still in the specification."""
    parts = title.split(" / ")
    return any(_quoted(source_flat, " / ".join(parts[:i]))
               and _quoted(source_flat, " / ".join(parts[i:]))
               for i in range(1, len(parts)))


def _hand_rows(
    spec: str, findings: list[Finding], criteria: dict[str, dict[str, set[str]]],
    source_flat: str,
) -> list[spec_criteria.HandCheck]:
    """The table after this check.

    ``criteria`` maps each story key to its criteria's titles and the
    fingerprints of the criteria under each title (two may share one). Rows already there stay (a person may have added them). An
    open contradiction goes only when this check settled it, when its story
    no longer has that criterion, when the criterion has changed since the
    row was written (a person fixed it; the check has just read it again), or,
    between two rules, when either statement has gone. Looking at a story
    again and not finding the fault is not enough (lumina 01a25661 review: a
    row disappeared on a run whose first reading happened not to raise it
    again).
    """
    # Only a finding about the same fault settles its row: a criterion read
    # as unverifiable and then found checkable says nothing about an open
    # contradiction in it.
    settled = {key for f in findings
               if _resolved(f) and f.kind in (WRONG, CONFLICT) for key in _row_keys(f)}
    rows: dict[tuple[str, str], spec_criteria.HandCheck] = {}
    for row in spec_criteria.parse_hand_checks(spec):
        key = (row.story_key, _title_key(row.title))
        if row.kind == spec_criteria.OPEN_CONTRADICTION:
            if key in settled:
                continue
            titles = criteria.get(row.story_key)
            if row.story_key and titles is not None:
                if key[1] not in titles:
                    continue
                written = spec_criteria.hand_fingerprint(row.why)
                if written and written not in titles[key[1]]:
                    continue
            if not row.story_key and not _statements_still_there(key[1], source_flat):
                continue
        rows[key] = row
    for finding in findings:
        if finding.outcome == MARKED:
            if (rows.get((finding.story_key, _title_key(finding.title)))
                    and rows[(finding.story_key, _title_key(finding.title))].kind
                    == spec_criteria.OPEN_CONTRADICTION):
                continue  # a fault found there is not hidden by a mark
            row = spec_criteria.HandCheck(
                finding.story_key, _title_key(finding.title), finding.category, finding.why)
        elif finding.outcome == OPEN:
            title = finding.title or f"{finding.quote_a} / {finding.quote_b}"
            why = " ".join((finding.example or finding.working).split())
            if finding.title and finding.quote_a and finding.quote_b:
                # A person is asked which is right: say which two.
                why = " ".join(
                    f'"{finding.quote_a}" against "{finding.quote_b}". {why}'.split())
            if finding.checked:
                why = spec_criteria.with_hand_fingerprint(why, finding.checked)
            row = spec_criteria.HandCheck(
                finding.story_key, _title_key(title), spec_criteria.OPEN_CONTRADICTION, why)
            if not row.story_key:
                # The same two rules found again with the quotes swapped or a
                # full stop added are the same row, not a second one.
                bag = _word_bag(row.title)
                for old_key in [k for k, r in rows.items() if not r.story_key
                                and r.kind == spec_criteria.OPEN_CONTRADICTION
                                and _word_bag(r.title) == bag]:
                    del rows[old_key]
        else:
            continue
        rows[(row.story_key, row.title)] = row
    return list(rows.values())


def _write_atomic(path: str, content: str) -> None:
    from harness.metrics import write_atomic

    write_atomic(path, content)


def _sha(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


@dataclasses.dataclass(frozen=True)
class _Stamp:
    """The first line of the report: what was checked, and whether the check
    finished. A finished check of the same specification and product
    specification is not repeated."""

    spec: str
    product: str
    mode: str
    decide: bool
    complete: bool = True
    runs: int = 1          # unfinished checks of this text in a row
    limits: str = ""       # the limits an unfinished check ran under
    ask: bool = False      # conflicts were left open for a person

    _RE = re.compile(
        r"^<!-- spec-check (?P<incomplete>incomplete )?sha256=(?P<spec>[0-9a-f]{64}) "
        r"product=(?P<product>[0-9a-f]{64}) mode=(?P<mode>\w+) "
        r"decide=(?P<decide>true|false|ask)(?: runs=(?P<runs>\d+))?"
        r"(?: limits=(?P<limits>[0-9a-f]{8}))? -->$")

    def line(self) -> str:
        head = "spec-check" if self.complete else "spec-check incomplete"
        runs = "" if self.complete else f" runs={self.runs}"
        if not self.complete and self.limits:
            runs += f" limits={self.limits}"
        decide = "ask" if self.ask else str(self.decide).lower()
        return (f"<!-- {head} sha256={self.spec} product={self.product} "
                f"mode={self.mode} decide={decide}{runs} -->")

    @classmethod
    def parse(cls, line: str) -> Optional["_Stamp"]:
        match = cls._RE.match((line or "").strip())
        if not match:
            return None
        return cls(match["spec"], match["product"], match["mode"],
                   match["decide"] == "true", not match["incomplete"],
                   int(match["runs"] or 1), match["limits"] or "",
                   match["decide"] == "ask")

    def covers(self, other: "_Stamp") -> bool:
        """Whether a check stamped ``self`` read the same input as one that
        would be stamped ``other``. A check that recorded decisions also
        did all a check without them does (review of cf14b7b: the first
        ``--reuse-specs`` run after a fresh build checked an unchanged
        specification again). One that left the conflicts open for a person
        covers one that only reports them; one that only reported them covers
        neither."""
        return (self.spec == other.spec and self.product == other.product
                and self.mode == other.mode
                and (self.decide
                     or (not other.decide and (self.ask or not other.ask))))


def _read_stamp(report_path: str) -> Optional[_Stamp]:
    try:
        with open(report_path, "r", encoding="utf-8") as fh:
            return _Stamp.parse(fh.readline())
    except (OSError, ValueError):
        return None


def unfinished(workspace_path: str, config: dict[str, Any]) -> str:
    """Why the requirements specification in ``workspace_path`` is not fully
    checked as it now stands, or ``""`` when it is (or the check is off, or
    there is no specification). Read from the report's stamp, so it holds for
    a resumed run too (review of cf14b7b: a skipped or failed check said so
    only in the middle of the log)."""
    if not CheckSettings.from_config(config).enabled:
        return ""
    spec_path = os.path.join(workspace_path, "docs", "SPEC_REQUIREMENTS.md")
    try:
        with open(spec_path, "r", encoding="utf-8", newline="") as fh:
            spec = fh.read()
    except (OSError, ValueError):  # unreadable or not UTF-8: the check reports it
        return ""
    if not any(s.entries for s in _read_stories(spec)):
        return ""  # nothing to check: no report is written for it
    stamp = _read_stamp(os.path.join(workspace_path, REPORT_RELPATH))
    if stamp is None:
        return "the specification was not checked"
    if stamp.spec != _sha(spec):
        return "the specification changed after it was last checked"
    if not stamp.complete:
        return (f"the check did not finish ({stamp.runs} run(s) in a row); "
                "what it did not read was not checked")
    return ""


def restamp(spec_path: str, before: str, after: str) -> bool:
    """After an edit made outside the check whose every change the check's own
    reading confirmed (remediation, ADR-0007), carry a finished check of
    ``before`` over to ``after``, so the next run does not pay to read the
    whole specification again. Returns whether it did."""
    report_path = os.path.join(os.path.dirname(spec_path), os.path.basename(REPORT_RELPATH))
    stamp = _read_stamp(report_path)
    if stamp is None or not stamp.complete or stamp.spec != _sha(before):
        return False
    try:
        with open(report_path, "r", encoding="utf-8") as fh:
            lines = fh.read().split("\n")
        lines[0] = dataclasses.replace(stamp, spec=_sha(after)).line()
        _write_atomic(report_path, "\n".join(lines))
    except OSError:
        return False
    return True


_HEADINGS = (
    (CORRECTED, "Expected results corrected"),
    (DECIDED, "Contradictions settled by an assumption"),
    (MARKED, "Left to be checked by hand"),
    (OPEN, "Open contradictions"),
    (FAILED, "Not finished: a call failed (checked again next run)"),
    (REPORTED, "Found and left unchanged"),
    (OVER_LIMIT, "Over spec_check.max_findings, not confirmed"),
    (DROPPED, "Not confirmed (no action)"),
)


def _report(result: CheckResult, stamp: str, mode: str) -> str:
    lines = [stamp, "# Specification check", "",
             f"{result.criteria} acceptance criteria examined (ADR-0017)."]
    if mode == MODE_REPORT:
        lines.append("Report only: the specification was not changed.")
    lines.append("")
    for outcome, heading in _HEADINGS:
        rows = [f for f in result.findings if f.outcome == outcome]
        if not rows:
            continue
        lines += [f"## {heading} ({len(rows)})", ""]
        for f in rows:
            name = f"{f.story_key} — {f.title}" if f.story_key else "Between rules"
            lines += [f"### {name}", "", f"- Finding: {f.kind}"]
            for label, value in (
                    ("Fault", f"in the {'input' if f.fault == FAULT_INPUT else 'expected result'}"
                     if f.kind == WRONG else ""),
                    ("Statement", f.quote_a), ("Against", f.quote_b),
                    ("Example", f.example), ("Working", f.working),
                    ("Decision", f.decision if f.kind == CONFLICT else ""),
                    ("Reason", f"{f.category}: {f.why}" if f.category else ""),
                    ("Note", f.note)):
                if value:
                    lines.append(f"- {label}: {' '.join(value.split())}")
            if f.kind == WRONG and f.new_steps:
                # Only an accepted correction is one; anything else is what
                # was last proposed (review of cf14b7b: an open finding showed
                # the first reading's steps under "Correction:").
                label = ("Correction:" if f.outcome == CORRECTED
                         else "Would be corrected to:" if f.outcome == REPORTED
                         and "would be corrected" in f.note
                         else "Last proposed correction (not accepted):")
                lines += ["", "Was:", "", "```gherkin", f.old_steps, "```", "",
                          label, "", "```gherkin", f.new_steps, "```"]
            lines.append("")
    if result.not_checked:
        lines += [f"## Not checked ({len(result.not_checked)})", ""]
        lines += [f"- {item}" for item in result.not_checked] + [""]
    return "\n".join(lines)


#: The primer's question: anything short, so the call finishes in seconds.
_PRIMER_PROMPT = 'Reply with the JSON object {} and nothing else.'


async def _find_all(
    model: _Model, stories: list[_Story], batches: list[list[_Story]],
    source_flat: str, result: CheckResult, settings: CheckSettings,
) -> list[list[Finding]]:
    """Run the readings, all at once, after a primer.

    The provider serves the shared system message from its cache only once a
    request carrying it has finished. Started together, every reading paid
    for it in full (lumina 01a255c8: 0 cached tokens on all six calls), and
    so did readings started ten seconds after the first, which took three
    minutes (lumina 01a25661). A one-line question with the same system
    message finishes in seconds; the readings start when it has, or after
    ``cache_warmup_seconds`` at most.

    A primer still running then is awaited, not cancelled: a cancelled call
    is still billed, and its cost would never come off the budget.
    """
    jobs = [_find_examples(model, b, source_flat, result) for b in batches]
    jobs.append(_find_rule_conflicts(model, stories, source_flat, result,
                                     settings.max_findings))
    primer = None
    try:
        if len(jobs) > 1 and settings.cache_warmup_seconds > 0:
            primer = asyncio.ensure_future(
                model.ask(_PRIMER_PROMPT, "primer", essential=False))
            await asyncio.wait({primer}, timeout=settings.cache_warmup_seconds)
        found = await asyncio.gather(*jobs)
    finally:
        if primer is not None:
            await asyncio.gather(primer, return_exceptions=True)
    return list(found)


async def check_spec(
    spec_path: str,
    gateway: Any,
    budget_usd: float,
    *,
    settings: CheckSettings,
    product_spec: str = "",
    decide_conflicts: bool = True,
    ask_conflicts: bool = False,
    budget_floor_usd: float = 0.0,
) -> CheckResult:
    """Check the specification at ``spec_path`` and, in resolve mode, correct it.

    ``decide_conflicts=False`` is for a specification whose architecture is
    being reused: wrong expected results are still corrected, since the design
    does not change, but no decision between rules is recorded.
    ``ask_conflicts`` is for a run where a person decides them: each is left
    in the ``Checked by hand`` table as an open contradiction. Never raises.
    ``budget_remaining_usd`` of the result is what is left after every call
    made, also when the check failed part way.
    """
    result = CheckResult(budget_remaining_usd=budget_usd)
    if len(product_spec) > settings.max_product_spec_chars:
        logger.warning(
            "[spec-check] the product specification is %d characters; only the "
            "first %d are read (spec_check.max_product_spec_chars).",
            len(product_spec), settings.max_product_spec_chars)
        product_spec = product_spec[:settings.max_product_spec_chars]
    if not settings.enabled:
        result.skipped = "spec_check.enabled is false"
    else:
        try:
            await _check(spec_path, gateway, budget_usd, settings, product_spec,
                         decide_conflicts and not ask_conflicts, budget_floor_usd,
                         result, ask_conflicts)
        except Exception as exc:  # noqa: BLE001 — the check must not stop a build
            logger.warning("[spec-check] failed; the specification is unchanged: %s",
                           exc, exc_info=True)
            result.skipped = f"failed: {exc}"
    if result.skipped:
        # A check that did not run is as visible as one that did (review of
        # cf14b7b: a skipped or failed check left no event).
        _emit(result, settings.mode, budget_usd)
    return result


def _emit(result: CheckResult, mode: str, budget_usd: float) -> None:
    try:
        from harness.observability import emit_event

        emit_event(
            "spec_check", mode=mode, criteria=result.criteria,
            corrected=result.count(CORRECTED), decided=result.count(DECIDED),
            by_hand=result.count(MARKED), open=result.count(OPEN),
            failed=result.count(FAILED),
            reported=result.count(REPORTED), over_limit=result.count(OVER_LIMIT),
            dropped=result.count(DROPPED),
            not_checked=len(result.not_checked), skipped=result.skipped,
            complete=result.complete,
            cost_usd=round(budget_usd - result.budget_remaining_usd, 6))
    except Exception:  # noqa: BLE001 — telemetry must not block
        pass


async def _check(
    spec_path: str, gateway: Any, budget_usd: float, settings: CheckSettings,
    product_spec: str, decide: bool, floor: float, result: CheckResult,
    ask: bool = False,
) -> None:
    with open(spec_path, "r", encoding="utf-8", newline="") as fh:
        spec = fh.read()
    report_path = os.path.join(os.path.dirname(spec_path), os.path.basename(REPORT_RELPATH))
    previous = _read_stamp(report_path)
    now = _Stamp(_sha(spec), _sha(product_spec), settings.mode, decide, ask=ask,
                 limits=_sha(repr((settings.max_findings, settings.max_chars_per_call,
                                   settings.max_correction_attempts)))[:8])
    same = previous is not None and previous.covers(now)
    if same and previous.complete:
        result.skipped = "the specification has not changed since it was checked"
        result.complete = True
        logger.info("[spec-check] %s.", result.skipped)
        return
    if (same and previous.limits == now.limits and settings.max_incomplete_runs
            and previous.runs >= settings.max_incomplete_runs):
        # Every run of an unchanged specification ends the same way (over
        # the finding limit, a reading that never finishes): asking again
        # only pays for it again.
        result.skipped = (
            f"the specification was checked {previous.runs} time(s) without "
            "finishing and has not changed since (spec_check.max_incomplete_runs); "
            f"see {report_path}")
        logger.warning("[spec-check] %s.", result.skipped)
        return
    stories = _read_stories(spec)
    entries = {e.ident: e for s in stories for e in s.entries}
    result.criteria = len(entries)
    if not result.criteria:
        result.skipped = "no acceptance criteria found"
        logger.info("[spec-check] %s.", result.skipped)
        return
    if budget_usd <= floor:
        result.skipped = "budget too low"
        logger.warning("[spec-check] %s; the specification was not checked.", result.skipped)
        return

    rules = shared_rules(spec)
    # Every call starts with the same system message, the shared rules and
    # the product specification, so the provider's prefix cache serves it
    # after the first call.
    model = _Model(gateway, budget_usd, floor, settings.concurrency,
                   system=_system_prompt(rules, product_spec))
    try:
        updated = await _examine(spec, spec_path, model, stories, entries, settings,
                                 product_spec, decide, result, ask)
    finally:
        result.budget_remaining_usd = model.budget

    # An incomplete check is not remembered as done, so the next run
    # completes it.
    result.complete = not result.not_checked and not model.failed
    if result.complete:
        stamp = dataclasses.replace(now, spec=_sha(updated))
    else:
        stamp = dataclasses.replace(
            now, spec=_sha(updated), complete=False,
            runs=(previous.runs + 1 if same and not previous.complete
                  and previous.limits == now.limits else 1))
    _write_atomic(report_path, _report(result, stamp.line(), settings.mode))
    logger.info(
        "[spec-check] %d criteria: %d corrected, %d settled by an assumption, "
        "%d to check by hand, %d open, %d not finished, %d reported, %d over the "
        "limit, %d not confirmed%s. See %s.",
        result.criteria, result.count(CORRECTED), result.count(DECIDED),
        result.count(MARKED), result.count(OPEN), result.count(FAILED),
        result.count(REPORTED), result.count(OVER_LIMIT), result.count(DROPPED),
        f", {len(result.not_checked)} not checked" if result.not_checked else "",
        report_path)
    _emit(result, settings.mode, budget_usd)


async def _examine(
    spec: str, spec_path: str, model: _Model, stories: list[_Story],
    entries: dict[str, _Entry], settings: CheckSettings, product_spec: str,
    decide: bool, result: CheckResult, ask: bool = False,
) -> str:
    """Find, confirm and resolve. Returns the specification as written."""
    source_flat = _flat(_source(spec)) + " " + _flat(product_spec)
    batches = _batches(stories, settings.max_chars_per_call)
    logger.info("[spec-check] examining %d criteria in %d call(s).",
                result.criteria, len(batches) + 1)
    found = await _find_all(model, stories, batches, source_flat, result, settings)
    result.findings = _unique([f for group in found for f in group])

    # Conflicts last: they are the most numerous, and what the cap cuts.
    order = {WRONG: 0, UNVERIFIABLE: 1, CONFLICT: 2}
    pending = sorted((f for f in result.findings if not f.outcome), key=lambda f: order[f.kind])
    for finding in pending[settings.max_findings:]:
        finding.outcome, finding.note = OVER_LIMIT, "over spec_check.max_findings"
    over = result.count(OVER_LIMIT)
    if over:
        # Unconfirmed findings are unread work: the check is incomplete, so
        # the next run reads the specification again instead of skipping it
        # as already checked.
        logger.warning(
            "[spec-check] %d finding(s) were over spec_check.max_findings (%d) "
            "and were not confirmed; raise it to have them confirmed.",
            over, settings.max_findings)
        result.not_checked.append(
            f"{over} finding(s) over spec_check.max_findings ({settings.max_findings})")
    jobs = []
    conflicts: list[tuple[Finding, str]] = []
    for finding in pending[:settings.max_findings]:
        entry = entries.get(finding.ident)
        if finding.kind == WRONG and entry:
            jobs.append(_confirm_wrong(model, entry, finding,
                                       settings.max_correction_attempts))
        elif finding.kind == CONFLICT:
            conflicts.append((finding, entry.context if entry else ""))
        elif entry:
            jobs.append(_confirm_unverifiable(model, entry, finding))
    await asyncio.gather(*jobs)
    # One at a time: the same disagreement is often found more than once, in
    # other words, and each must see what has been decided already.
    settled: list[str] = []
    for finding, context in conflicts:
        await _confirm_conflict(
            model, context, finding, decide, settings.max_correction_attempts, settled,
            ask)
        if finding.outcome == DECIDED:
            settled.append(finding.decision)

    if settings.mode != MODE_RESOLVE:
        for finding in result.findings:
            if finding.outcome in (CORRECTED, DECIDED, MARKED, OPEN):
                would = ("would be corrected" if finding.outcome == CORRECTED
                         else f"would be {finding.outcome}")
                finding.note = f"report only; {would}" + (
                    f" ({finding.note})" if finding.note else "")
                finding.outcome = REPORTED
        return spec

    updated = spec
    changes = {(f.story_key, f.title): f.new_steps
               for f in result.findings if f.outcome == CORRECTED}
    if changes:
        # Each correction is written and read back on its own, so one that
        # cannot be written leaves the others in.
        updated, _applied, refused = spec_criteria.rewrite(
            updated, changes, refusal=spec_criteria.example_correction_refusal)
        for finding in result.findings:
            why = refused.get((finding.story_key, finding.title))
            if finding.outcome == CORRECTED and why:
                # Still a wrong example in the specification, which a person
                # must now correct: the same text would fail the same way on
                # every run, so it is recorded, not retried.
                finding.outcome, finding.note = OPEN, f"the correction could not be written: {why}"
    updated = _add_decisions(updated, [f for f in result.findings if f.outcome == DECIDED])
    criteria: dict[str, dict[str, set[str]]] = {}
    for s in stories:
        for e in s.entries:
            criteria.setdefault(s.key, {}).setdefault(
                _title_key(e.criterion.title), set()).add(_fingerprint(e.statement))
    rows = _hand_rows(updated, result.findings, criteria, source_flat)
    if rows != spec_criteria.parse_hand_checks(updated):
        updated = spec_criteria.write_hand_checks(updated, rows)
    if updated != spec:
        _write_atomic(spec_path, updated)
        result.changed = True
    return updated


class Confirmer:
    """The check's confirming reading, for edits made outside the check
    (ADR-0007 remediation): does a criterion with new steps follow the rules
    and still test its title?

    Every reading is paid from one budget and stops at ``budget_floor_usd``,
    as the check's own readings do. Readings run side by side up to
    ``concurrency``; each was once given the budget from before any of them
    ran, so together they could spend past the floor and the budget (review
    of cf14b7b)."""

    def __init__(
        self, gateway: Any, spec: str, budget_usd: float, *,
        product_spec: str = "", budget_floor_usd: float = 0.0, concurrency: int = 1,
    ) -> None:
        self._stories = _read_stories(spec)
        self._model = _Model(gateway, budget_usd, budget_floor_usd, max(1, concurrency),
                             system=_system_prompt(shared_rules(spec), product_spec))

    @property
    def budget(self) -> float:
        return self._model.budget

    async def confirm(
        self, story_key: str, title: str, steps: str,
    ) -> tuple[Optional[bool], str]:
        """``(whether the reading finds it right, its working)``. ``None``
        when the criterion is not in the specification under that title
        alone, the budget is at its floor, or the call failed. Never raises."""
        from harness import story_state

        try:
            key = story_state._canon(story_key)
            same = [e for s in self._stories if s.key == key for e in s.entries
                    if _title_key(e.criterion.title).casefold() == _title_key(title).casefold()]
            if len(same) != 1:
                return None, ""
            entry = same[0]
            shown = _example_of(entry, steps)
            reading = await self._model.ask(
                _outcome_prompt(shown, steps if entry.criterion.detail else ""), "confirm")
            if reading is None:
                return None, ""
            right = reading.get("follows_rules") is True and reading.get("tests_title") is True
            return right, _text(reading, "working") or _text(reading, "required_result")
        except Exception as exc:  # noqa: BLE001 — never stop a build
            logger.warning("[spec-check] confirming reading failed: %s", exc)
            return None, ""
