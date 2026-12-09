"""The architecture must use the names the requirements use.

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

import re

#: An error code, a setting or a constant: UPPER_CASE with an underscore.
_UPPER = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+")
#: A field or a value: snake_case with an underscore (``50_69`` too).
_SNAKE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)+")
_TICKS = re.compile(r"`([^`\n]+)`")
#: Sections that are not requirements: they repeat or record ids and names.
_NOT_REQUIREMENTS = re.compile(
    r"(?ims)^#{1,6}[ \t]*(?:\d+\.?[ \t]*)?\**"
    r"(?:Traceability(?: matrix)?|Checked by hand|Answers from the discovery interview)"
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


def contract_divergences(requirements: str, architecture: str) -> list[str]:
    """What the requirements name that the architecture does not.

    Returns at most two sentences (error codes and settings; fields and
    values), each listing every name. Empty when the architecture uses all
    of them, or when either document is empty."""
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
    return out
