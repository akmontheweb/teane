"""The architecture must agree with the requirements: the same names, and an
API contract (:mod:`harness.api_contract`) their criteria fit.

The architecture is written after the requirements and read by the model
that plans and writes the code; the acceptance tests come from the
requirements. Where the two name the same thing differently (an error code,
a sort or age-group value, a field), the code follows the architecture and
the tests follow the requirements, and every test that touches it fails.
Review of the lumina specification (2026-12-09): the requirements say
``50_69``, ``alpha_asc`` and ``DUPLICATE_ID``, and the architecture said
``50_plus``, ``name_asc`` and nothing for the duplicate.

The names that matter are the ones the requirements put between backticks:
error codes and settings in upper case (``DUPLICATE_ID``,
``BIRTHDAY_TRACKER_API_KEY``) and fields and values in snake_case
(``next_month_or_later``, ``age_turning``). A reviewer reading both
documents misses them; a set difference does not. The result is a list of
sentences for the architecture rewrite and for the build's report, not a
verdict: a name the architecture really does not need is the rewrite's to
say.
"""

from __future__ import annotations

import logging
import os
import re

from harness import api_contract

logger = logging.getLogger(__name__)

#: What is still left between the two documents, for the person to read.
REPORT_PATH = os.path.join("docs", "API_CONTRACT_CHECK.md")

#: An error code, a setting or a constant: UPPER_CASE with an underscore.
_UPPER = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+")
#: A field or a value: snake_case with an underscore (``50_69`` too).
_SNAKE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)+")
_TICKS = re.compile(r"`([^`\n]+)`")
#: Sections that are not requirements: they repeat or record ids and names.
_NOT_REQUIREMENTS = re.compile(
    r"(?ims)^#{1,6}[ \t]*(?:\d+\.?[ \t]*)?\**"
    r"(?:Traceability(?: matrix)?|Checked by hand|Answers to open questions)"
    r"\**[ \t]*$.*?(?=^#{1,6}[ \t]|\Z)")


def _names(text: str) -> tuple[set[str], set[str]]:
    upper: set[str] = set()
    snake: set[str] = set()
    for span in _TICKS.findall(text):
        span = span.strip()
        if _UPPER.fullmatch(span):
            upper.add(span)
        elif _SNAKE.fullmatch(span):
            snake.add(span)
    return upper, snake


def _present(name: str, text: str) -> bool:
    """``name`` appears in ``text`` as a whole name (``next_week`` is not in
    ``next_week_total``), in or out of backticks."""
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text) is not None


def missing_names(requirements: str, architecture: str) -> tuple[list[str], list[str]]:
    """The error codes and settings, and the fields and values, the
    requirements name between backticks that the architecture does not.
    Empty when either document is empty."""
    if not (requirements or "").strip() or not (architecture or "").strip():
        return [], []
    upper, snake = _names(_NOT_REQUIREMENTS.sub("", requirements))
    return (
        sorted(n for n in upper if not _present(n, architecture)),
        sorted(n for n in snake if not _present(n, architecture)),
    )


def _contract_applies(architecture: str, workspace: str) -> bool:
    """Is there a contract to hold the requirements against, or one to ask
    for. Not asked for once there is code: a block written then, by a model
    that has not read it, would be handed to the tests as the truth."""
    if api_contract.block_text(architecture) or not workspace:
        return True
    from harness.graph import _workspace_has_source_files

    return not _workspace_has_source_files(
        workspace, skip=("product_spec", "docs"))


def contract_divergences(
    requirements: str, architecture: str, workspace: str = "",
) -> list[str]:
    """Where the architecture does not follow the requirements.

    At most two sentences for names the requirements use that it lacks
    (error codes and settings; fields and values), each listing every name,
    then one for each disagreement with its API contract. Empty when there is
    none, or when either document is empty."""
    out: list[str] = []
    codes, fields = missing_names(requirements, architecture)
    for label, missing in (
        ("error codes and settings", codes),
        ("fields and values", fields),
    ):
        if missing:
            out.append(
                f"The requirements name these {label}, and the architecture "
                "does not: " + ", ".join(f"`{n}`" for n in missing)
                + ". Where the architecture uses another name for the same "
                "thing, use the requirements' name; where it has no place "
                "for it, give it one (the model, the endpoint or the "
                "component that owns it)."
            )
    if not _contract_applies(architecture, workspace):
        return out
    return out + api_contract.mismatches(requirements, architecture)


def closes_gaps(
    requirements: str, before: str, after: str, workspace: str = "",
) -> bool:
    """Is ``after`` closer to the requirements than ``before``: fewer missing
    names and unmet items of the contract, or a contract that can now be read
    with no name lost."""
    names_before = sum(map(len, missing_names(requirements, before)))
    names_after = sum(map(len, missing_names(requirements, after)))
    if not _contract_applies(before, workspace):
        # Nor is one the rewrite added of its own accord.
        return names_after < names_before and not api_contract.block_text(after)
    if not api_contract.readable(before) and api_contract.readable(after):
        return names_after <= names_before
    unmet = api_contract.unmet(requirements, before)
    listed, kept = api_contract.endpoints(before), api_contract.endpoints(after)
    # An endpoint short of an example is not completed by deleting it.
    deleted = sum(
        1 for e in listed
        if any((kind, f"{e['method']} {e['path']}") in unmet
               for kind in ("incomplete", "notes"))
        and api_contract.counterpart(e, kept, listed) is None)
    return (names_after + deleted + len(api_contract.unmet(requirements, after))
            < names_before + len(unmet))


def write_report(workspace: str) -> list[str]:
    """Compare the two documents on disk and leave what differs in
    ``docs/API_CONTRACT_CHECK.md`` (removed when nothing does). Never raises;
    returns the differences."""
    def _read(name: str) -> str:
        try:
            with open(os.path.join(workspace, "docs", name), "r",
                      encoding="utf-8", errors="replace") as fh:
                return fh.read()
        except OSError:
            return ""

    requirements, architecture = (
        _read("SPEC_REQUIREMENTS.md"), _read("SPEC_ARCHITECTURE.md"))
    gaps = contract_divergences(requirements, architecture, workspace)
    misfits = api_contract.misfits(requirements, architecture)
    path = os.path.join(workspace, REPORT_PATH)
    try:
        if gaps or misfits:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(
                    "# Requirements and architecture: what still differs\n\n"
                    "The code follows the architecture and the tests follow the "
                    "requirements, so each line below is a likely test failure. "
                    "Where the two differ in a response's shape, the tests are "
                    "told to follow the API contract.\n\n"
                    + "".join(f"- {g}\n" for g in gaps)
                    + ("\n## Example values that are not of the declared type\n\n"
                       "The example may be what is wrong. The tests are told to "
                       "use a value of the declared type.\n\n"
                       + "".join(f"- {m}\n" for m in misfits) if misfits else ""))
        elif os.path.isfile(path):
            os.remove(path)
    except OSError as exc:
        logger.warning("[contract_check] Could not write %s: %s", path, exc)
    if gaps or misfits:
        logger.warning(
            "[contract_check] %d difference(s) between the requirements and the "
            "architecture remain. See %s.", len(gaps) + len(misfits), path)
    return gaps + misfits
