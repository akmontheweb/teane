"""Birth check for generated acceptance scenarios (ADR-0006 / ADR-0010 Step 3's sibling).

A scenario is written once by a model that cannot run it, then meets the app
for the first time in the sandbox. Unit tests got a birth gate (a unit test
that fails at birth is the suspect) and repair got ``run_tests``; the
acceptance generator had neither, so a scenario broken in a way the harness
can PROVE was left to the triage in :mod:`harness.acceptance_run`, which drops
a ``test-bug`` without a retry and defers every shape it does not recognise
until some later batch happens to regenerate it.

This is the narrow, evidence-only version of the same idea. An acceptance
test failing at birth is NOT presumed wrong — it is anchored on the spec, the
code may simply not exist yet, and turning "the code is behind" into "the
test is wrong" is exactly the pendulum ADR-0010 exists to stop. A failure
counts as a *birth defect* only when the evidence is in the failure itself:

* ``test-bug`` — the classifier already calls the test broken (a ``NameError``,
  a missing import, a response read as a shape it is not).
* ``seed-schema`` — ``client.seed`` rejected the rows. The helper reads the
  database's real schema, so its message names the tables and columns that
  exist; the test asked for ones that do not.
* ``fixture-capability`` — the test called something the harness's own client
  does not have (``'_Client' object has no attribute 'x'``). The client is
  the harness's, so this cannot be an application defect.
* ``auth-misuse`` — the app authenticates, the fixture's client carries the
  valid credential, and a scenario that expects 401 without using
  ``client.anonymous()`` or setting its own header got a 2xx. Only a client
  with no credential can see a 401 from a working app.

Everything else — every ordinary assertion mismatch — stays with repair.

Each defect is regenerated once, with the failure recorded as feedback the
generator sees, and the suite is re-run. The round count and the width are
config-driven; zero rounds is off.

Pure module: no graph, no gateway. The node injects regeneration and re-run.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from harness import acceptance_run as ar
from harness.acceptance_gen import (
    AcceptanceScenario,
    AuthContract,
)

logger = logging.getLogger(__name__)

DEFAULT_BIRTH_ROUNDS = 1
DEFAULT_BIRTH_MAX_CRITERIA = 12

KIND_TEST_BUG = "test-bug"
KIND_SEED_SCHEMA = "seed-schema"
KIND_FIXTURE_CAPABILITY = "fixture-capability"
KIND_AUTH_MISUSE = "auth-misuse"


def clamp_birth_rounds(raw: Any) -> int:
    """``acceptance.birth_check_rounds`` → [0, 3]. 0 disables the check."""
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_BIRTH_ROUNDS
    return max(0, min(3, value))


def clamp_birth_max_criteria(raw: Any) -> int:
    """``acceptance.birth_check_max_criteria`` → [1, 200]."""
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_BIRTH_MAX_CRITERIA
    return max(1, min(200, value))


@dataclass(frozen=True)
class BirthDefect:
    """One scenario that failed in a way the failure itself proves is the test's."""

    ac_key: str
    kind: str
    evidence: str
    feedback: str


@dataclass
class BirthReport:
    """What the check did. ``result`` and ``runnable`` are the ones to carry on with."""

    result: ar.AcceptanceRunResult
    runnable: list[AcceptanceScenario]
    defects: list[BirthDefect] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    """Criteria with a defect left alone because the width cap was reached."""
    regenerated: list[str] = field(default_factory=list)
    recovered: list[str] = field(default_factory=list)
    """Regenerated criteria that no longer fail as a broken test."""
    rounds_run: int = 0


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------

#: ``client.seed`` messages that name a mismatch with the app's schema. The
#: "needs a per-test database" message is deliberately absent: that is the
#: harness failing to isolate a database, which no rewrite of the test fixes.
_SEED_SCHEMA_RE = re.compile(r"client\.seed: |client\.seed could not insert")
_CLIENT_ATTR_RE = re.compile(
    r"'_Client' object has no attribute '(?P<attr>\w+)'"
)
_TWO_XX_VS_REJECTION_RE = re.compile(r"\bassert\s+2\d\d\s*==\s*40[13]\b")
_EXPECTS_REJECTION_RE = re.compile(r"\b40[13]\b")

#: Statuses a birth defect can hide in. A plain assertion mismatch is
#: ``attributable``; an unrecognised failure shape defers as ``blocked-by-
#: dependency``; the classifier names ``test-bug`` itself.
_REVIEWABLE = frozenset({
    ar.STATUS_TEST_BUG, ar.STATUS_ATTRIBUTABLE, ar.STATUS_DEFERRED_DEP,
})


def _auth_misuse(
    sc: AcceptanceScenario, detail: str, auth: Optional[AuthContract],
) -> bool:
    if auth is None or not _TWO_XX_VS_REJECTION_RE.search(detail):
        return False
    body = sc.body or ""
    if "anonymous" in body:
        return False
    if re.search(
        r"""['"]%s['"]\s*[:\]]""" % re.escape(auth.header), body, re.IGNORECASE,
    ):
        return False  # supplies its own credential; a different problem
    return bool(_EXPECTS_REJECTION_RE.search(body))


def find_birth_defects(
    result: ar.AcceptanceRunResult,
    scenarios: list[AcceptanceScenario],
    *,
    auth: Optional[AuthContract] = None,
) -> list[BirthDefect]:
    """The failures in ``result`` that the failure itself proves are the test's."""
    by_ac = {s.verifies: s for s in scenarios}
    found: list[BirthDefect] = []
    for out in result.outcomes:
        sc = by_ac.get(out.ac_key)
        if sc is None or out.status not in _REVIEWABLE:
            continue
        detail = out.detail or ""
        defect: Optional[BirthDefect] = None

        attr = _CLIENT_ATTR_RE.search(detail)
        if attr:
            name = attr.group("attr")
            defect = BirthDefect(
                out.ac_key, KIND_FIXTURE_CAPABILITY, detail[:300],
                f"The scenario called `client.{name}`, which the client "
                "fixture does not have. Use only the client capabilities the "
                "rules describe; do not invent methods on it.",
            )
        elif _SEED_SCHEMA_RE.search(detail):
            defect = BirthDefect(
                out.ac_key, KIND_SEED_SCHEMA, detail[:300],
                f"`client.seed` rejected the data: {detail[:300]} — seed only "
                "tables and columns listed under \"Database tables\"; the "
                "message above names the ones that really exist.",
            )
        elif _auth_misuse(sc, detail, auth):
            defect = BirthDefect(
                out.ac_key, KIND_AUTH_MISUSE, detail[:300],
                "The scenario expects a 401/403 but used the authenticated "
                f"`client`, whose every request carries the valid credential, "
                f"so the app (correctly) returned success: {detail[:200]}. A "
                "missing-credential criterion must use `client.anonymous()`; "
                "an invalid-credential one passes a wrong header on that one "
                "request.",
            )
        elif out.status == ar.STATUS_TEST_BUG:
            defect = BirthDefect(
                out.ac_key, KIND_TEST_BUG, detail[:300],
                f"The scenario is broken as a test, independent of the app: "
                f"{detail[:300]} Fix the test code itself — names, imports, "
                "how the response is read.",
            )
        if defect is not None:
            found.append(defect)
    return found


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

Regenerate = Callable[
    [list[BirthDefect]], Awaitable[dict[str, AcceptanceScenario]]
]
Rerun = Callable[[list[AcceptanceScenario]], Optional[ar.AcceptanceRunResult]]


async def run_birth_check(
    result: ar.AcceptanceRunResult,
    runnable: list[AcceptanceScenario],
    *,
    auth: Optional[AuthContract],
    rounds: int,
    max_criteria: int,
    regenerate: Regenerate,
    rerun: Rerun,
) -> BirthReport:
    """Regenerate scenarios that failed provably as tests, then re-run once each round.

    ``regenerate`` returns replacement integration scenarios by criterion key
    (empty when the generator produced nothing usable); ``rerun`` writes the
    suite for a scenario list and returns the new result, or None when it
    could not be written. Nothing here raises on either failing: the original
    result stands and the run goes on exactly as it did before this existed.
    """
    report = BirthReport(result=result, runnable=list(runnable))
    if rounds <= 0:
        return report
    seen: set[str] = set()
    for _ in range(rounds):
        defects = [
            d for d in find_birth_defects(
                report.result, report.runnable, auth=auth,
            )
            if d.ac_key not in seen
        ]
        if not defects:
            break
        chosen = defects[:max_criteria]
        report.skipped.extend(d.ac_key for d in defects[max_criteria:])
        seen.update(d.ac_key for d in chosen)
        report.defects.extend(chosen)
        report.rounds_run += 1
        try:
            replacements = await regenerate(chosen)
        except Exception as exc:  # noqa: BLE001 — a failed regeneration changes nothing
            logger.warning("[acceptance_birth] regeneration failed: %s", exc)
            break
        if not replacements:
            logger.info(
                "[acceptance_birth] the generator returned nothing usable for "
                "%d defective scenario(s); leaving them as they were.",
                len(chosen),
            )
            break
        # One replacement for all the tests the criterion had.
        new_runnable = [
            s for s in report.runnable if s.verifies not in replacements
        ] + [replacements[k] for k in dict.fromkeys(
            s.verifies for s in report.runnable) if k in replacements]
        try:
            new_result = rerun(new_runnable)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[acceptance_birth] re-run failed: %s", exc)
            break
        if new_result is None:
            break
        report.runnable = new_runnable
        report.result = new_result
        report.regenerated.extend(sorted(replacements))
    still = {
        d.ac_key for d in find_birth_defects(
            report.result, report.runnable, auth=auth,
        )
    }
    report.recovered = [k for k in report.regenerated if k not in still]
    return report


__all__ = [
    "BirthDefect", "BirthReport", "find_birth_defects", "run_birth_check",
    "clamp_birth_rounds", "clamp_birth_max_criteria",
    "DEFAULT_BIRTH_ROUNDS", "DEFAULT_BIRTH_MAX_CRITERIA",
    "KIND_TEST_BUG", "KIND_SEED_SCHEMA", "KIND_FIXTURE_CAPABILITY",
    "KIND_AUTH_MISUSE",
]
