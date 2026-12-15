"""What a repair round is told once the failure has stopped moving (ADR-0023).

Two things, both added to the repair prompt and neither an order:

* :func:`stuck_notice` — facts the harness recorded: what the last round
  changed, which files keep returning to content they had before, and the two
  sides of a proved contradiction.
* a **second opinion** from a cheap model that reads the failing code
  (:func:`build_prompt`, :func:`parse`, :func:`as_advice`). It can be wrong.
  It stops nothing, names no file that must be edited, and is dropped when it
  does not parse.

Pure text: no I/O and no model calls.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Mapping, Optional

#: Openings that ask for an observation. Repair has no shell, so a
#: recommendation that starts with one of these cannot be followed: lumina
#: run 01a15308 spent rounds on "Run pytest with -vv". Only the opening verb
#: counts: "Edit foo.py:20 to check for None" is an edit.
_ASKS_TO_LOOK = re.compile(
    r"^\W*(?:please\W+)?(?:(?:first|next|then)\W+)?"
    r"(?:re-?run|run|execute|invoke|launch|investigate|inspect|examine|review|"
    r"study|analy[sz]e|look\s+at|look\s+into|check|verify|confirm|determine|"
    r"identify|debug|trace|diagnose|reproduce|observe|capture|measure|profile|"
    r"print|log|enable\s+(?:\w+\s+)?logging|add\s+logging|"
    r"add\s+(?:a\s+)?breakpoint)\b",
    re.IGNORECASE,
)


def is_unactionable(recommendation: str) -> bool:
    """Whether a recommendation asks to look at something, not to edit."""
    return bool(_ASKS_TO_LOOK.match(recommendation or ""))


def describe_patches(patches: Optional[Iterable[Any]]) -> str:
    """The edits of the previous round and what became of each."""
    rows = [p for p in (patches or []) if isinstance(p, Mapping)]
    if not rows:
        return "  (none: the round changed nothing)"
    return "\n".join(
        f"  {p.get('file', '?')}  {p.get('op', '?')}  {p.get('outcome', '?')}"
        for p in rows
    )


def describe_contradiction(proof: Any) -> str:
    """The two sides of ``loop_counter['oscillation_contradiction']``, with the
    criteria each side's tests verify in the specification's own words."""
    if not (isinstance(proof, Mapping)
            and proof.get("only_a") and proof.get("only_b")):
        return ""
    sides = list(proof.get("sides") or [])
    lines = [
        f"`{proof.get('file')}` has gone back and forth between two versions. "
        "Each fixes what the other breaks, so no version of that file passes "
        "both sides:",
    ]
    for label, key, i in (("A", "only_a", 0), ("B", "only_b", 1)):
        lines.append(f"  Side {label} leaves failing:")
        lines += [f"    {x}" for x in proof[key][:5]]
        side = sides[i] if i < len(sides) and isinstance(sides[i], Mapping) else {}
        if side.get("tests"):
            lines.append("    tests: " + ", ".join(side["tests"]))
        for ac, text in (side.get("criteria") or {}).items():
            lines.append(f"    verifies {ac}, which the specification states as:")
            lines += [f"      {ln}" for ln in (text or "(text unavailable)").splitlines()]
    lines.append(
        "A test is wrong when it requires something its OWN criterion does "
        "not, for example when it sets up its data through an endpoint the "
        "other criterion limits. Correct that test to match its criterion. If "
        "both tests match their criteria, look for a change outside this file "
        "that satisfies both."
    )
    return "\n".join(lines)


def stuck_notice(
    *,
    stalled: int,
    limit: int,
    patches: Optional[Iterable[Any]] = None,
    cycling: Iterable[str] = (),
    contradiction: Any = None,
    importers: Iterable[str] = (),
) -> str:
    """Facts for a round whose predecessors did not move the failure.
    ``""`` while the failure is moving and nothing is going in circles."""
    cycling = sorted(cycling)
    proof = describe_contradiction(contradiction)
    if stalled <= 0 and not cycling and not proof:
        return ""
    lines = ["", "## What has been tried"]
    if stalled > 0:
        lines += [
            f"The last {stalled} rebuild(s) ended no better than the one "
            f"before; repair stops after {limit}. The previous round's edits:",
            describe_patches(patches),
            "Another edit of the same kind will end the same way. Say to "
            "yourself what those edits assumed, find what in the code below "
            "contradicts it, and change something else. The line an error "
            "names is where it surfaced; the cause can be elsewhere in that "
            "file, in what it imports, or in the test.",
        ]
        callers = [f for f in importers if f]
        if callers:
            lines.append(
                "These files use the failing code: " + ", ".join(callers) + ".")
    if cycling:
        lines.append(
            "These files keep returning to content they already had: "
            + ", ".join(f"`{f}`" for f in cycling)
            + ". Neither version is the fix."
        )
    if proof:
        lines.append(proof)
    return "\n".join(lines) + "\n"


_ROLE = (
    "A repair model is fixing a failing build and the last round did not move "
    "the failure. Read the evidence below and say what the cause is and which "
    "edit would fix it. Your answer is shown to the repair model as a second "
    "opinion.\n\n"
    "Rules:\n"
    "  - Read the FAILING CODE before naming a cause. The line reported is "
    "often only where the fault surfaced; the cause can be elsewhere in that "
    "file. Say nothing about what a line does that the source does not show.\n"
    "  - Name only files that appear in the evidence. Exception: for a missing "
    "package or test plugin, the fix belongs in the manifest (package.json, "
    "requirements.txt, pyproject.toml, pytest.ini), which you may name.\n"
    "  - What the last round changed is the list under EDITS OF THE LAST "
    "ROUND. A file not listed was not touched; a REJECTED entry changed "
    "nothing.\n"
    "  - When a test assertion fails, the fix is usually in the code the test "
    "calls. A different order or value, a \"Not Found\" or \"Method Not "
    "Allowed\" body (the route does not exist yet), or a success where the "
    "test expects a refusal are all faults in the application, not in the "
    "test. If the test itself is wrong, say which line and what it should "
    "expect. Never suggest weakening or deleting a check.\n"
    "  - The repair model can only edit files. It cannot run a command, set "
    "an environment variable or look at anything at run time, so "
    "``recommendation`` must name a file and the change to make in it. Never "
    "begin it with Run, Check, Verify, Investigate, Debug or the like.\n"
    "  - If the evidence does not show the cause, return both fields empty. "
    "That is a useful answer; a guess is not.\n"
)

_SHAPE = (
    "\nRespond with STRICT JSON ONLY, no prose and no code fences:\n"
    '{"real_blocker": "<the cause, in one sentence>", '
    '"recommendation": "<the edit to make: file, place and change>"}\n'
)


def build_prompt(
    *,
    errors: Iterable[Mapping[str, Any]],
    patches: Optional[Iterable[Any]] = None,
    failing_code: str = "",
    test_source: str = "",
    build_output_tail: str = "",
    imports: Iterable[str] = (),
    importers: Iterable[str] = (),
    cycling: Iterable[str] = (),
    contradiction: Any = None,
    unresolved_source_dir: str = "",
    install_failure: bool = False,
    previous: Any = None,
) -> str:
    """The prompt for the second opinion. The fixed part leads, so a provider
    can cache it across rounds."""
    parts = ["\nERRORS NOW:"]
    for e in errors:
        where = str(e.get("file") or "(no location)")
        if e.get("line"):
            where += f":{e['line']}"
        parts.append(
            f"  {e.get('error_code', '?')} at {where}: "
            f"{str(e.get('message', ''))[:1500]}")
        # Values and the call chain: a bare "assert 2 == 1" names no cause
        # (lumina session 01a079dc).
        context = str(e.get("semantic_context") or "").strip()
        if context:
            parts.append("    " + context[:1200].replace("\n", "\n    "))
    parts += ["\nEDITS OF THE LAST ROUND:", describe_patches(patches)]
    for text in (test_source, failing_code):
        if text.strip():
            parts.append(text)
    if build_output_tail.strip():
        parts.append("\nEND OF THE BUILD OUTPUT:\n" + build_output_tail)
    for title, files in (
        ("FILES THE FAILING CODE USES", imports),
        ("FILES THAT USE THE FAILING CODE", importers),
    ):
        files = [f for f in files if f]
        if files:
            parts.append(f"\n{title}:\n  " + "\n  ".join(files))
    cycling = sorted(cycling)
    if cycling:
        parts.append(
            "\nThese files keep returning to content they already had, so "
            "neither version is the fix: " + ", ".join(cycling))
    proof = describe_contradiction(contradiction)
    if proof:
        parts.append("\nPROVED CONTRADICTION:\n" + proof)
    if unresolved_source_dir:
        parts.append(
            f"\nThe module `{unresolved_source_dir}` that cannot be found is a "
            "source directory of this workspace, not a package: do not add it "
            "to a manifest. The fault is in how the tests are started or "
            "configured (pytest.ini, conftest.py), or a directory of the same "
            "name under tests/ hides it.")
    elif install_failure:
        parts.append(
            "\nMost of these errors are packages that cannot be found. The "
            "fault is then in the manifest or the install step, not in the "
            "source that imports them.")
    if isinstance(previous, Mapping) and previous.get("real_blocker"):
        parts.append(
            "\nYOUR LAST OPINION, after which the failure did not move:\n"
            f"  cause: {str(previous['real_blocker'])[:300]}\n"
            f"  edit: {str(previous.get('recommendation') or '')[:300]}\n"
            "If the edits above followed it, it was wrong.")
    return _ROLE + "\n".join(parts) + "\n" + _SHAPE


def parse(raw: str) -> Optional[dict[str, str]]:
    """``{"real_blocker", "recommendation"}``, or ``None`` when the model named
    no cause or did not answer in JSON."""
    start, end = (raw or "").find("{"), (raw or "").rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(raw[start:end + 1])
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    cause = data.get("real_blocker")
    edit = data.get("recommendation")
    cause = cause.strip() if isinstance(cause, str) else ""
    edit = edit.strip() if isinstance(edit, str) else ""
    if not cause:
        return None
    return {
        "real_blocker": cause[:500],
        "recommendation": "" if is_unactionable(edit) else edit[:500],
    }


def as_advice(opinion: Optional[Mapping[str, str]]) -> str:
    """The second opinion as the repair model is shown it."""
    if not opinion or not opinion.get("real_blocker"):
        return ""
    text = (
        "\n## Second opinion\n"
        "Another model read the failing code. It may be wrong: where it "
        "contradicts what you can read yourself, go by the code.\n"
        f"- Cause: {opinion['real_blocker']}\n"
    )
    if opinion.get("recommendation"):
        text += f"- Suggested edit: {opinion['recommendation']}\n"
    return text
