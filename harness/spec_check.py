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
3. **Resolve.** A wrong expected result is corrected (the example itself is
   never changed). A contradiction between rules is settled by a recorded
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

#: What happened to a finding.
CORRECTED = "corrected"
DECIDED = "decided"
MARKED = "marked"
OPEN = "open"
REPORTED = "reported"
DROPPED = "dropped"

#: Why a criterion may be left to a person. Anything else is the build's job.
MANUAL_KINDS: dict[str, str] = {
    "human-participants": "needs people: a usability study, a timed trial with users",
    "other-platform": "needs an operating system the build does not have (Windows, macOS, iOS, Android)",
    "specific-hardware": "pass or fail is defined on named hardware",
    "external-service": "needs a real third-party service or account",
    "delivery-process": "is about the repository or release process, not the running application",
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
        )


@dataclasses.dataclass
class Finding:
    kind: str
    story_key: str = ""
    title: str = ""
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

_OMIT_RE = re.compile(
    r"^## (?:Traceability matrix|Checked by hand)[ \t]*\r?$.*?(?=^## |\Z)",
    re.M | re.S | re.I)
_ASSUMPTIONS_RE = re.compile(
    r"^## Assumptions[^\n]*$.*?(?=^## |^---[ \t]*\r?$|\Z)", re.M | re.S | re.I)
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
        entries = []
        for criterion in criteria:
            number += 1
            entries.append(_Entry(f"C{number}", key, criterion, context))
        stories.append(_Story(key, body.strip(), entries))
    return stories


def _shared_rules(text: str) -> str:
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


def _flat(text: str) -> str:
    """Text as compared when looking for a quotation: markup, line breaks and
    typographic variants do not count."""
    text = spec_criteria.strip_blockquotes(text or "")
    text = text.translate(str.maketrans({
        "‘": "'", "’": "'", "“": '"', "”": '"',
        "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-"}))
    text = re.sub(r"[*`_|]+", "", text)
    return " ".join(text.split()).casefold()


#: Shorter than this, a "quotation" would be found in almost any text.
_MIN_QUOTE_CHARS = 8


def _quoted(source_flat: str, quote: str) -> bool:
    flat = _flat(quote).strip(' ."\'')
    return len(flat) >= _MIN_QUOTE_CHARS and flat in source_flat


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


class _Model:
    def __init__(self, gateway: Any, budget: float, floor: float, concurrency: int):
        self.gateway = gateway
        self.budget = budget
        self.floor = floor
        self._slots = asyncio.Semaphore(concurrency)
        self.failed = 0

    async def ask(
        self, prompt: str, family: str, *, wide: bool = False,
    ) -> Optional[dict[str, Any]]:
        """The model's JSON object, or None. Never raises.

        ``wide`` is for the one call that reads the whole specification. With
        reasoning on it spent its whole output budget thinking and returned
        nothing (lumina, twice: about seven minutes each, then the answer in
        seconds without it), so it goes to the reviewer role when one is set.
        """
        from harness.decomposition import strip_json_fence
        from harness.gateway import NodeRole

        role = NodeRole.PLANNING
        if wide and self.gateway.select_model(NodeRole.DECOMPOSITION_REVIEWER):
            role = NodeRole.DECOMPOSITION_REVIEWER
        async with self._slots:
            if self.budget <= self.floor:
                self.failed += 1
                return None
            before = self.budget
            try:
                response, after = await self.gateway.dispatch(
                    messages=[{"role": "user", "content": prompt}],
                    role=role,
                    budget_remaining_usd=before,
                    cache_family=f"spec_check:{family}",
                )
                # Calls run side by side: take off what this one spent.
                self.budget -= max(0.0, before - float(after))
                data = json.loads(strip_json_fence(
                    getattr(response, "content", "") or ""))
            except Exception as exc:  # noqa: BLE001 — never stop a build
                logger.warning("[spec-check] %s call failed: %s", family, exc)
                self.failed += 1
                return None
        if not isinstance(data, dict):
            self.failed += 1
            return None
        return data


def _text(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    return value.strip() if isinstance(value, str) else ""


def _product(product_spec: str) -> str:
    return f"\n\n# Product specification (highest authority)\n{product_spec}" if product_spec else ""


# ---------------------------------------------------------------------------
# 1. Find
# ---------------------------------------------------------------------------


def _manual_kinds() -> str:
    return "\n".join(f'- "{k}": {v}' for k, v in MANUAL_KINDS.items())


def _examples_prompt(rules: str, batch: list[_Story], product_spec: str) -> str:
    kinds = _manual_kinds()
    stories = []
    for story in batch:
        listed = "\n".join(
            f"{e.ident}: " + e.statement.replace("\n", "\n    ") for e in story.entries)
        stories.append(f"## {story.key}\n{story.entries[0].context}\n\n"
                       f"### Criteria of {story.key} to judge\n{listed}")
    return (
        "You are checking a software requirements specification before it is "
        "built. Find acceptance criteria that no correct implementation could "
        "pass, and criteria this build cannot verify.\n\n"
        f"# Shared rules\n{rules}{_product(product_spec)}\n\n"
        "# Stories\n" + "\n\n".join(stories) + "\n\n"
        "# Task\n"
        "Work through EVERY listed criterion. Take its Given and When as exact "
        "inputs, apply every rule that governs them (shared rules, data model, "
        "assumptions, the story's own notes), compute what the system must do, "
        "and only then compare with its Then. Do dates, ages and counts step "
        f"by step. {_UNSTATED}\n\n"
        "Verdicts:\n"
        '- "ok"\n'
        f'- "{WRONG}": the rules require a different result than the Then states.\n'
        f'- "{CONFLICT}": two statements (two rules, a default and a rule, or '
        "the example's setup and a rule) cannot both hold.\n"
        f'- "{UNVERIFIABLE}": nothing in the expected result can be checked by '
        "this build, for one of the reasons listed.\n\n"
        f"{_SETTLED}\n\n{_PRECEDENCE}\n\n"
        f"What the build can do: {_CAPABILITIES}\n{_NOT_UNVERIFIABLE}\n"
        f"Reasons:\n{kinds}\n\n"
        "Return ONLY a JSON object, one result per listed criterion:\n"
        '{"results": [{"id": "C1", "working": "<the calculation, briefly>", '
        '"verdict": "ok"}]}\n'
        f'For "{WRONG}" add "quote_rule" (copied exactly from a rule), '
        '"quote_example" (copied exactly from the criterion) and '
        '"corrected_steps" (all its Given/When/Then lines, one per line, with '
        "the Given and When lines unchanged and only the expected result "
        "corrected).\n"
        f'For "{CONFLICT}" add "quote_a" and "quote_b" (copied exactly), '
        '"example" (one concrete input for which they demand different '
        'results) and "decision" (one or two sentences that settle it).\n'
        f'For "{UNVERIFIABLE}" add "reason" (one of the names above) and "why".\n'
        f"{_QUOTING}"
    )


def _rules_text(rules: str, stories: list[_Story]) -> str:
    """The statements of the specification. Each criterion is examined on its
    own, so they are left out of the reading of rule against rule."""
    parts = [rules]
    parts.extend(
        f"## {s.key}\n{s.entries[0].context}" for s in stories if s.entries)
    return "\n\n".join(parts)


def _rules_prompt(spec: str, product_spec: str) -> str:
    return (
        "Find contradictions in this requirements specification: pairs of "
        "statements for which there is a concrete input where one demands a "
        "result the other forbids. Check each default and each data-model "
        "constraint against the rules that depend on it.\n\n"
        f"# Requirements specification\n{spec}{_product(product_spec)}\n\n"
        f"{_SETTLED}\n\n{_PRECEDENCE}\n\n"
        "Return ONLY a JSON object:\n"
        '{"conflicts": [{"quote_a": "...", "quote_b": "...", "example": '
        '"<concrete input>", "working": "<what each demands for it>", '
        '"contradiction": true or false, "decision": "<one or two sentences '
        'that settle it>"}]}\n'
        "List only pairs that cannot both hold; never list a pair to show that "
        "it agrees. Set \"contradiction\" to false if your working shows both "
        f"can hold. {_QUOTING} An empty list is a good answer."
    )


async def _find_examples(
    model: _Model, rules: str, batch: list[_Story], product_spec: str,
    source_flat: str, result: CheckResult,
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
            _examples_prompt(rules, [s for s in asked if s.entries], product_spec),
            "examples")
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
            working=_text(row, "working"), old_steps=entry.criterion.detail)
        if verdict == WRONG:
            finding.quote_a = _text(row, "quote_rule")
            finding.quote_b = _text(row, "quote_example")
            finding.new_steps = _text(row, "corrected_steps")
            if not (_quoted(source_flat, finding.quote_a)
                    and _quoted(_flat(entry.statement), finding.quote_b)):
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
    model: _Model, spec: str, product_spec: str, source_flat: str,
    result: CheckResult,
) -> list[Finding]:
    data = await model.ask(_rules_prompt(spec, product_spec), "rules", wide=True)
    rows = (data or {}).get("conflicts")
    if not isinstance(rows, list):
        result.not_checked.append("the rules against each other")
        return []
    findings = []
    for row in rows:
        if not isinstance(row, dict) or row.get("contradiction") is not True:
            continue
        finding = Finding(
            kind=CONFLICT, quote_a=_text(row, "quote_a"), quote_b=_text(row, "quote_b"),
            example=_text(row, "example"), working=_text(row, "working"),
            decision=_text(row, "decision"))
        if not (_quoted(source_flat, finding.quote_a)
                and _quoted(source_flat, finding.quote_b) and finding.example):
            finding.outcome, finding.note = DROPPED, "its quotations are not in the specification"
        findings.append(finding)
    return findings


def _unique(findings: list[Finding]) -> list[Finding]:
    seen: set[Any] = set()
    out: list[Finding] = []
    for finding in findings:
        if finding.kind == CONFLICT:
            key: Any = (CONFLICT, frozenset((_flat(finding.quote_a), _flat(finding.quote_b))))
        else:
            key = (finding.kind, finding.story_key, finding.title)
        if key not in seen:
            seen.add(key)
            out.append(finding)
    return out


# ---------------------------------------------------------------------------
# 2. Confirm, and 3. resolve
# ---------------------------------------------------------------------------


def _outcome_prompt(rules: str, entry: _Entry, steps: str, product_spec: str) -> str:
    return (
        "Decide whether the expected result of one example is what the rules "
        "require. Start from its Given and When, apply the rules, work out "
        "the result step by step, and only then read the Then. "
        f"{_UNSTATED}\n\n"
        f"# Shared rules\n{rules}{_product(product_spec)}\n\n"
        f"# Story {entry.story_key}\n{entry.context}\n\n"
        f"# Example\n{entry.criterion.title}\n{steps}\n\n"
        "Return ONLY a JSON object: "
        '{"working": "<the calculation>", "required_result": "<what the rules '
        'require>", "follows_rules": true or false}. Answer false only when '
        "an implementation that obeys the rules would fail this example."
    )


async def _confirm_wrong(
    model: _Model, rules: str, entry: _Entry, finding: Finding,
    product_spec: str, attempts: int,
) -> None:
    second = await model.ask(
        _outcome_prompt(rules, entry, entry.criterion.detail, product_spec), "confirm")
    if (second or {}).get("follows_rules") is not False:
        finding.outcome, finding.note = DROPPED, "a second reading did not find it wrong"
        return
    required = _text(second or {}, "required_result")
    steps = finding.new_steps
    problem = ""
    for attempt in range(attempts):
        if attempt:
            revised = await model.ask(
                "Correct the expected result of this example. Keep every Given "
                "and When line exactly as it is. Keep the checks as specific "
                "as before.\n\n"
                f"# Shared rules\n{rules}{_product(product_spec)}\n\n"
                f"# Story {entry.story_key}\n{entry.context}\n\n"
                f"# Example\n{entry.criterion.title}\n{entry.criterion.detail}\n\n"
                f"# What the rules require\n{required}\n\n"
                f"# Why the last correction was not accepted\n{problem}\n\n"
                'Return ONLY a JSON object: {"corrected_steps": "<all the '
                'Given/When/Then lines, one per line>"}', "correct")
            steps = _text(revised or {}, "corrected_steps")
        problem = spec_criteria.correction_refusal(entry.criterion, steps)
        if problem:
            continue
        check = await model.ask(
            _outcome_prompt(rules, entry, steps, product_spec), "confirm")
        if (check or {}).get("follows_rules") is True:
            finding.new_steps, finding.outcome = steps, CORRECTED
            return
        problem = "a second reading found it still wrong: " + _text(check or {}, "required_result")
    finding.outcome = OPEN
    finding.note = f"no correction was accepted ({problem})"


async def _confirm_conflict(
    model: _Model, rules: str, context: str, finding: Finding,
    product_spec: str, decide: bool, attempts: int, settled: list[str],
) -> None:
    base = (
        f"# Shared rules\n{rules}{_product(product_spec)}\n\n"
        + ("# Decisions already recorded\n"
           + "\n".join(f"- {d}" for d in settled) + "\n\n" if settled else "")
        + (f"# Story\n{context}\n\n" if context else "")
        + f"# Statement A\n{finding.quote_a}\n\n# Statement B\n{finding.quote_b}\n\n"
        f"# Input\n{finding.example}\n\n"
    )
    second = await model.ask(
        "Can one implementation obey both statements for this input? Read each "
        "in its context first; one may be an exception to, or a detail of, the "
        f"other. {_SETTLED}\n\n{base}"
        'Return ONLY a JSON object: {"working": "...", "both_can_hold": true '
        "or false}", "confirm")
    if (second or {}).get("both_can_hold") is not False:
        finding.outcome, finding.note = DROPPED, "a second reading found both can hold"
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
            decision = _text(revised or {}, "decision")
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
        if (verdict or {}).get("acceptable") is True:
            finding.decision, finding.outcome = decision, DECIDED
            return
        problem = f"{decision} — {_text(verdict or {}, 'why')}"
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
    if (second or {}).get("checkable_in_build") is not False:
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
    for finding in decided:
        number += 1
        decision = " ".join(finding.decision.split()).rstrip(".")
        lines.append(
            f"- **ASM-{number:03d}:** {decision}. This settles "
            f"\"{' '.join(finding.quote_a.split())}\" against "
            f"\"{' '.join(finding.quote_b.split())}\" (specification check)."
            f"{cr}")
    block = "\n".join(lines) + "\n"
    section = _ASSUMPTIONS_RE.search(spec)
    if not section:
        return f"{spec.rstrip()}{cr}\n{cr}\n## Assumptions and dependencies{cr}\n{cr}\n{block}"
    end = section.start() + len(section.group(0).rstrip())
    return f"{spec[:end]}{cr}\n{block.rstrip()}{spec[end:]}"


def _hand_rows(
    spec: str, findings: list[Finding], checked_stories: set[str], rules_checked: bool,
) -> list[spec_criteria.HandCheck]:
    """The table after this check: rows already there stay (a person may have
    added them), except open contradictions this check looked at again."""
    rows: dict[tuple[str, str], spec_criteria.HandCheck] = {}
    for row in spec_criteria.parse_hand_checks(spec):
        if row.kind == spec_criteria.OPEN_CONTRADICTION:
            if row.story_key in checked_stories or (not row.story_key and rules_checked):
                continue
        rows[(row.story_key, row.title)] = row
    for finding in findings:
        if finding.outcome == MARKED:
            row = spec_criteria.HandCheck(
                finding.story_key, finding.title, finding.category, finding.why)
        elif finding.outcome == OPEN:
            title = finding.title or f"{finding.quote_a} / {finding.quote_b}"
            row = spec_criteria.HandCheck(
                finding.story_key, " ".join(title.split()), spec_criteria.OPEN_CONTRADICTION,
                finding.example or finding.working)
        else:
            continue
        rows[(row.story_key, row.title)] = row
    return list(rows.values())


def _write_atomic(path: str, content: str) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(content)
    os.replace(tmp, path)


def _stamp(spec: str, mode: str, decide: bool) -> str:
    digest = hashlib.sha256(spec.encode("utf-8")).hexdigest()
    return f"<!-- spec-check sha256={digest} mode={mode} decide={str(decide).lower()} -->"


_HEADINGS = (
    (CORRECTED, "Expected results corrected"),
    (DECIDED, "Contradictions settled by an assumption"),
    (MARKED, "Left to be checked by hand"),
    (OPEN, "Open contradictions"),
    (REPORTED, "Found and left unchanged"),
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
                    ("Statement", f.quote_a), ("Against", f.quote_b),
                    ("Example", f.example), ("Working", f.working),
                    ("Decision", f.decision if f.kind == CONFLICT else ""),
                    ("Reason", f"{f.category}: {f.why}" if f.category else ""),
                    ("Note", f.note)):
                if value:
                    lines.append(f"- {label}: {' '.join(value.split())}")
            if f.kind == WRONG and f.new_steps:
                lines += ["", "Was:", "", "```gherkin", f.old_steps, "```", "",
                          "Correction:", "", "```gherkin", f.new_steps, "```"]
            lines.append("")
    if result.not_checked:
        lines += [f"## Not checked ({len(result.not_checked)})", ""]
        lines += [f"- {item}" for item in result.not_checked] + [""]
    return "\n".join(lines)


async def check_spec(
    spec_path: str,
    gateway: Any,
    budget_usd: float,
    *,
    settings: CheckSettings,
    product_spec: str = "",
    decide_conflicts: bool = True,
    budget_floor_usd: float = 0.0,
) -> CheckResult:
    """Check the specification at ``spec_path`` and, in resolve mode, correct it.

    ``decide_conflicts=False`` is for a specification whose architecture is
    being reused: wrong expected results are still corrected, since the design
    does not change, but no decision between rules is recorded. Never raises.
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
        return result
    try:
        await _check(spec_path, gateway, budget_usd, settings, product_spec,
                     decide_conflicts, budget_floor_usd, result)
    except Exception as exc:  # noqa: BLE001 — the check must not stop a build
        logger.warning("[spec-check] failed; the specification is unchanged: %s",
                       exc, exc_info=True)
        result.skipped = f"failed: {exc}"
    return result


async def _check(
    spec_path: str, gateway: Any, budget_usd: float, settings: CheckSettings,
    product_spec: str, decide: bool, floor: float, result: CheckResult,
) -> None:
    with open(spec_path, "r", encoding="utf-8", newline="") as fh:
        spec = fh.read()
    report_path = os.path.join(os.path.dirname(spec_path), os.path.basename(REPORT_RELPATH))
    try:
        with open(report_path, "r", encoding="utf-8") as fh:
            previous = fh.readline().strip()
    except OSError:
        previous = ""
    if previous == _stamp(spec, settings.mode, decide):
        result.skipped = "the specification has not changed since it was checked"
        logger.info("[spec-check] %s.", result.skipped)
        return
    stories = _read_stories(spec)
    entries = {(e.story_key, e.criterion.title): e for s in stories for e in s.entries}
    result.criteria = sum(len(s.entries) for s in stories)
    if not result.criteria:
        result.skipped = "no acceptance criteria found"
        logger.info("[spec-check] %s.", result.skipped)
        return
    if budget_usd <= floor:
        result.skipped = "budget too low"
        logger.warning("[spec-check] %s; the specification was not checked.", result.skipped)
        return

    model = _Model(gateway, budget_usd, floor, settings.concurrency)
    rules = _shared_rules(spec)
    source_flat = _flat(spec) + " " + _flat(product_spec)
    batches = _batches(stories, settings.max_chars_per_call)
    logger.info("[spec-check] examining %d criteria in %d call(s).",
                result.criteria, len(batches) + 1)
    found = await asyncio.gather(
        *(_find_examples(model, rules, b, product_spec, source_flat, result)
          for b in batches),
        _find_rule_conflicts(model, _rules_text(rules, stories), product_spec,
                             source_flat, result))
    result.findings = _unique([f for group in found for f in group])

    # Conflicts last: they are the most numerous, and what the cap cuts.
    order = {WRONG: 0, UNVERIFIABLE: 1, CONFLICT: 2}
    pending = sorted((f for f in result.findings if not f.outcome), key=lambda f: order[f.kind])
    for finding in pending[settings.max_findings:]:
        finding.outcome = REPORTED
        finding.note = "over spec_check.max_findings; not confirmed"
    jobs = []
    conflicts: list[tuple[Finding, str]] = []
    for finding in pending[:settings.max_findings]:
        entry = entries.get((finding.story_key, finding.title))
        if finding.kind == WRONG and entry:
            jobs.append(_confirm_wrong(model, rules, entry, finding, product_spec,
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
            model, rules, context, finding, product_spec, decide,
            settings.max_correction_attempts, settled)
        if finding.outcome == DECIDED:
            settled.append(finding.decision)
    result.budget_remaining_usd = model.budget

    updated = spec
    if settings.mode == MODE_RESOLVE:
        changes = {(f.story_key, f.title): f.new_steps
                   for f in result.findings if f.outcome == CORRECTED}
        if changes:
            updated, _applied, refused = spec_criteria.rewrite(
                updated, changes, refusal=spec_criteria.correction_refusal)
            for finding in result.findings:
                why = refused.get((finding.story_key, finding.title))
                if finding.outcome == CORRECTED and why:
                    finding.outcome, finding.note = OPEN, f"the correction could not be written: {why}"
        updated = _add_decisions(updated, [f for f in result.findings if f.outcome == DECIDED])
        # After a failed call, an earlier open contradiction may simply not
        # have been looked at again: keep it.
        checked = set() if model.failed else {s.key for s in stories} - {
            item.split(":", 1)[0] for item in result.not_checked}
        rows = _hand_rows(updated, result.findings, checked,
                          not model.failed
                          and "the rules against each other" not in result.not_checked)
        if rows != spec_criteria.parse_hand_checks(updated):
            updated = spec_criteria.write_hand_checks(updated, rows)
        if updated != spec:
            _write_atomic(spec_path, updated)
            result.changed = True
    else:
        for finding in result.findings:
            if finding.outcome in (CORRECTED, DECIDED, MARKED, OPEN):
                finding.note = f"report only; would be {finding.outcome}"
                finding.outcome = REPORTED

    # An incomplete check is not remembered, so the next run completes it.
    complete = not result.not_checked and not model.failed
    stamp = (_stamp(updated, settings.mode, decide) if complete
             else "<!-- spec-check incomplete -->")
    _write_atomic(report_path, _report(result, stamp, settings.mode))
    logger.info(
        "[spec-check] %d criteria: %d corrected, %d settled by an assumption, "
        "%d to check by hand, %d open, %d reported, %d not confirmed%s. See %s.",
        result.criteria, result.count(CORRECTED), result.count(DECIDED),
        result.count(MARKED), result.count(OPEN), result.count(REPORTED),
        result.count(DROPPED),
        f", {len(result.not_checked)} not checked" if result.not_checked else "",
        report_path)
    try:
        from harness.observability import emit_event

        emit_event(
            "spec_check", mode=settings.mode, criteria=result.criteria,
            corrected=result.count(CORRECTED), decided=result.count(DECIDED),
            by_hand=result.count(MARKED), open=result.count(OPEN),
            reported=result.count(REPORTED), dropped=result.count(DROPPED),
            not_checked=len(result.not_checked),
            cost_usd=round(budget_usd - model.budget, 6))
    except Exception:  # noqa: BLE001 — telemetry must not block
        pass
