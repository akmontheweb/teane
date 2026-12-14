"""What the requirements review listed as dropped, checked after its rewrite.

The review names what the generated specification dropped or weakened from the
product notes, and its rewrite is told to restore each one. Nothing read the
result: on lumina run 01a26e6a the review listed 15, the rewrite restored 10
and left four half done (a greeting template for email but not for messages, a
"successful edit" criterion that never appeared).

So the rewritten document is read against the list. What is still missing goes
back to be written, once by default (``node_throttle.spec_dropped_restore_passes``),
and what is missing after that is recorded. This module holds the questions and
reads the answers; :func:`harness.graph._dropped_passes` makes the calls.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

#: The row a capped critique ends with in place of the rest of its list.
_OVERFLOW_RE = re.compile(r"^\W*\d+\s+(?:further|more)\s+items?\s+omitted", re.I)
#: Ways a checker writes "nothing is missing" other than an empty string.
_NOTHING = {"", "none", "nothing", "n/a", "no"}

HEADING = "Dropped requirements after the rewrite"


def listed(items: Any) -> list[str]:
    """The critique's dropped requirements, each once, without its overflow row."""
    out: list[str] = []
    for item in items if isinstance(items, list) else []:
        text = " ".join(str(item).split())
        if text and not _OVERFLOW_RE.match(text) and text not in out:
            out.append(text)
    return out


def question(items: list[str], product_block: str, spec_text: str) -> str:
    numbered = "\n".join(f"{n}. {item}" for n, item in enumerate(items, 1))
    return (
        "A review of the requirements specification below listed what it had "
        "dropped or weakened from the product notes, and the specification was "
        "then rewritten. Say which of those words of the product notes the "
        "specification still does not state.\n\n"
        "The product notes are the only standard, not the review's item. The "
        "review often asks for more than they say: a criterion testing a "
        "property they never mention, how something is to be built, behaviour "
        "for a case or a channel they do not name, a choice they leave open "
        "and the specification has made. None of that is missing.\n\n"
        "For each numbered item, in this order:\n"
        '1. "asked": copy the words of the product notes it is about, "" when '
        "they say nothing of it.\n"
        '2. "stated_by": the titles of the criteria, or the rules, that state '
        "those words. What a user sees happen needs one showing it happen, for "
        "every case the words name: where they say a change on edit updates a "
        "screen, a criterion for adding does not state it. A story\'s own "
        "sentence (As a / I want / So that), a heading or a traceability table "
        "states nothing.\n"
        '3. "missing": "" when nothing in "asked" is left unstated, else one '
        "sentence naming the part that is, in the notes' terms.\n\n"
        'Output JSON only: {"items": [{"n": 1, "asked": "", "stated_by": "", '
        '"missing": ""}, ...]}, one entry for EVERY item.\n\n'
        f"{product_block}"
        f"## Listed items\n{numbered}\n\n"
        f"## Requirements specification\n{spec_text}\n"
    )


def parse(content: str, count: int) -> Optional[dict[int, str]]:
    """``{item number: what is still absent}`` for the items not yet restored,
    or ``None`` when the reply holds no verdict at all. An item the reply does
    not answer counts as not restored, with nothing to say about it: asking
    again for text that is there costs less than losing text that is not."""
    from harness.spec_check import _salvage_rows
    from harness.trust import strip_code_fences

    text = strip_code_fences(content or "")
    try:
        rows = json.loads(text)["items"]
    except (ValueError, KeyError, TypeError):
        rows = _salvage_rows(text, "items")
    verdicts: dict[int, str] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or "missing" not in row:
            continue
        try:
            number = int(row.get("n"))
        except (TypeError, ValueError):
            continue
        value = row["missing"]
        if isinstance(value, list):
            value = "; ".join(str(v) for v in value)
        absent = " ".join(str(value or "").split())
        if 1 <= number <= count:
            verdicts[number] = "" if absent.lower().rstrip(".") in _NOTHING else absent
    if not verdicts:
        return None
    return {n: verdicts.get(n, "") for n in range(1, count + 1)
            if n not in verdicts or verdicts[n]}


def _line(item: str, absent: str) -> str:
    return f"- {item}" + (f" — still missing: {absent}" if absent else "")


def lines(items: list[str], missing: dict[int, str]) -> list[str]:
    return [_line(items[n - 1], absent) for n, absent in sorted(missing.items())]


def restore_prompt(
    items: list[str], missing: dict[int, str], product_block: str,
    spec_text: str, layer_rules: str,
) -> str:
    return (
        f"{product_block}"
        "## Still missing from the requirements\n"
        + "\n".join(lines(items, missing))
        + "\n\nRewrite the COMPLETE requirements below so that each of these is "
        "stated, in full, in the story that owns it: as a rule, a product "
        "decision or an acceptance criterion. State what the Original Product "
        "Spec asks and no more: where an item asks for more than it does, "
        "follow the Spec. Add nothing else and change "
        "nothing these do not touch: keep every section, epic, feature, story, "
        "requirement id, assumption, acceptance criterion title and the "
        "'Checked by hand' table.\n\n"
        f"Anything you add follows the layers:\n{layer_rules}\n\n"
        f"## Requirements\n{spec_text}"
    )


def record(items: list[str], missing: Optional[dict[int, str]]) -> str:
    """The section added to the review file."""
    if missing is None:
        body = "Not checked: the check gave no verdict."
    elif not missing:
        body = f"All {len(items)} listed item(s) are stated."
    else:
        body = (f"{len(missing)} of {len(items)} listed item(s) are still not "
                "stated:\n\n" + "\n".join(lines(items, missing)))
    return f"\n## {HEADING}\n\n{body}\n"
