"""In-build acceptance-run engine (ADR-0006, Phase 1).

The graph-independent core that ``acceptance_node`` orchestrates: given generated
integration scenarios and a way to run them in the sandbox, it runs each AC once,
triages every failure into one of three buckets, and returns a structured result
the node uses to decide routing (repair vs forward) and what to record/defer.

Triage buckets (ADR-0006 §Decision.3):
  * ``attributable``            — the app responded and behaved wrong; a real
                                  code defect this batch can fix → repair loop.
  * ``deferred:blocked-by-dependency`` — a prerequisite isn't built yet (app
                                  won't import, route 404s, fixture missing) →
                                  defer + re-queue, DO NOT fail the batch.
  * ``test-bug``                — the generated test itself is broken → drop
                                  (Phase 1 does not regenerate; that's a later
                                  item). Never routed to repair.

Conservative-default safety property (mirrors ADR-0005's triage): on any doubt a
failure is ``deferred``, never ``attributable``. The engine can add a repair
round or defer, but can never manufacture a hard failure that stalls a headless
run — the finsearch 156032347 lesson. The end-of-run traceability gate and the
post-deploy ``teane test`` pass remain the backstops for anything deferred.

This module is pure: the sandbox runner is injected as a callable, so it is fully
unit-testable without a graph, a gateway, or a real sandbox.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Optional

from harness.parser_registry import pytest_block_title
from harness.acceptance_gen import (
    AcceptanceScenario,
    integration_function_name,
    requests_unbuilt_route,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Statuses
# ---------------------------------------------------------------------------

STATUS_PASSED = "passed"
STATUS_ATTRIBUTABLE = "attributable"
STATUS_DEFERRED_DEP = "deferred:blocked-by-dependency"
STATUS_DEFERRED_COLLECTION = "deferred:collection-error"
# A criterion that needs a screen check it has not had (ADR-0016). The check
# itself does not exist yet, so for now this is where every such criterion ends.
STATUS_DEFERRED_SCREEN = "deferred:awaiting-screen"
# A criterion about the repository or process (CI scanning, deployment,
# documentation) rather than the running app: no in-process or browser test
# can prove it, and one that tries ends up asserting files exist.
STATUS_DEFERRED_NOT_RUNTIME = "deferred:not-runtime"
STATUS_TEST_BUG = "test-bug"
# A criterion whose test is QUARANTINED — carried as an xfail because an
# earlier batch parked it over the repair cap. Not verified, and deliberately
# not a failure either: the point of the quarantine is that the next batch
# stops paying to rediscover it. See acceptance_gen.quarantine_criterion.
STATUS_DEFERRED_QUARANTINED = "deferred:quarantined"
# No test could be written for the criterion: the generator was asked twice and
# returned none, or only ones that could not run or proved nothing.
STATUS_DEFERRED_NO_TEST = "deferred:no-test"
# A screen test that fails and has never passed, where nothing shows which is
# wrong, the test or the application: the reviewer gave no answer, or its
# "application" verdict did not survive the repair that followed. Not verified
# and blamed on nothing, so no repair or change request is written for it.
STATUS_DEFERRED_UNPROVEN = "deferred:unproven-test"

# The statuses that mean "not verified, but not this batch's fault" — parked,
# re-queued, or waiting for a screen check.
#
# ``deferred:collection-error`` is distinct from ``blocked-by-dependency`` on
# purpose (Fix B): the latter means a genuine prerequisite isn't built yet, the
# former means the acceptance SUITE ITSELF could not be collected/executed
# (the app didn't import, the sandbox lacked the app's deps, an install step
# failed). Both defer — the never-hard-fail safety property is preserved — but
# conflating them hid the real signal: "acceptance ran and everything was fine"
# vs "acceptance never actually ran". Keeping them apart makes the batch
# summary and traceability honest and lets the re-queue path retry a suite that
# was merely under-provisioned.
_DEFERRED = frozenset({
    STATUS_DEFERRED_DEP, STATUS_DEFERRED_COLLECTION,
    STATUS_DEFERRED_SCREEN, STATUS_DEFERRED_NOT_RUNTIME, STATUS_TEST_BUG,
    STATUS_DEFERRED_QUARANTINED, STATUS_DEFERRED_NO_TEST, STATUS_DEFERRED_UNPROVEN,
})


class AcceptanceCollectionError(Exception):
    """Raised by a runner when the acceptance suite could not be
    collected/executed at all — a whole-suite import/collection failure or a
    failed environment provisioning step, as opposed to individual test
    failures. ``run_acceptance`` catches it and marks every runnable AC
    :data:`STATUS_DEFERRED_COLLECTION` (honest "not run", still deferred)
    rather than silently fanning the batch out to ``blocked-by-dependency``.
    """


# ---------------------------------------------------------------------------
# Result shapes
# ---------------------------------------------------------------------------


@dataclass
class TestOutcome:
    """One executed test's result, normalised from whatever the runner returns.

    ``nodeid`` is the pytest-style ``path::func`` id; ``message`` is the failure
    text (empty when passed). The node adapts the real sandbox runner into a list
    of these so the engine stays runner-agnostic.
    """

    __test__ = False  # not a pytest test class despite the ``Test`` prefix

    nodeid: str
    passed: bool
    message: str = ""
    pytest_status: str = ""
    """Raw pytest outcome (PASSED/FAILED/ERROR/XFAIL/XPASS) when the runner
    reported one. ``passed`` alone cannot express XFAIL: an expected failure
    is neither a pass (nothing was verified) nor this batch's failure."""


@dataclass
class ACOutcome:
    ac_key: str
    status: str
    detail: str = ""
    waits_for_route: bool = False
    """Deferred because the test asks for a route a later story builds."""

    @property
    def is_deferred(self) -> bool:
        return self.status in _DEFERRED


@dataclass
class AcceptanceRunResult:
    story_keys: list[str] = field(default_factory=list)
    outcomes: list[ACOutcome] = field(default_factory=list)
    ran: bool = True
    """False when nothing runnable was found / the run was skipped."""

    def by_status(self, status: str) -> list[ACOutcome]:
        return [o for o in self.outcomes if o.status == status]

    def passed(self) -> list[ACOutcome]:
        return self.by_status(STATUS_PASSED)

    def attributable(self) -> list[ACOutcome]:
        return self.by_status(STATUS_ATTRIBUTABLE)

    def deferred(self) -> list[ACOutcome]:
        return [o for o in self.outcomes if o.is_deferred]

    def has_attributable(self) -> bool:
        return any(o.status == STATUS_ATTRIBUTABLE for o in self.outcomes)


# ---------------------------------------------------------------------------
# Failure triage
# ---------------------------------------------------------------------------

# Dependency-blocked fingerprints — a prerequisite the AC needs isn't ready.
# These are NOT this batch's defect, so they defer (re-queue) rather than repair.
_DEP_BLOCKED_RES = (
    re.compile(r"\b(ModuleNotFoundError|ImportError)\b"),
    re.compile(r"\bcollection error\b", re.IGNORECASE),
    re.compile(r"\bconftest\b.*\berror\b", re.IGNORECASE),
    re.compile(r"fixture '(client|app|async_client)' not found"),
    re.compile(r"\b(ConnectionError|ConnectionRefused|Failed to establish a new connection)\b"),
    re.compile(r"\bapp\b.*\bfailed to (import|start|boot)\b", re.IGNORECASE),
)

# Test-authoring bug fingerprints — the generated test itself is wrong. Reuses
# the ADR-0005 test-bug intuition; conservative (message-only, high confidence).
_TEST_BUG_RES = (
    re.compile(r"NameError: name '.*' is not defined"),
    re.compile(r"cannot import name '.*' from"),
    re.compile(r"AttributeError: .* does not have the attribute"),
    # Read off the client or its response: neither belongs to the app.
    re.compile(r"AttributeError: '(_Client|TestClient|Response)' object has no attribute"),
    re.compile(r"SyntaxError|IndentationError"),
    # Body-shape mismatch: the test read the response as a shape it is not.
    # The acceptance client runs with raise_server_exceptions=False, so the app
    # can only fail through the response — a KeyError/TypeError here was raised
    # by the test's own subscripting, never by the handler. Only the structural
    # forms are listed: a string key is a field the app left out (below).
    re.compile(r"^KeyError: -?\d+\b"),  # body[0] on an object
    re.compile(r"^TypeError: (string|list|tuple) indices must be integers"),
    re.compile(r"\bwhere \d+ = len\(\{"),  # len(body) of an object, as a list
)

# Attributable — the app responded and behaved wrong. A plain assertion mismatch
# on a received response is the class the repair loop is good at.
_ATTRIBUTABLE_RES = (
    re.compile(r"\bAssertionError\b"),
    # pytest prints the "AssertionError: " prefix only when a "where" clause
    # follows; a bare compared-values failure starts at "assert".
    re.compile(r"^assert\b"),
    re.compile(r"\bassert\b.*\b(status_code|response|json)\b"),
    re.compile(r"\b(500|502|503)\b"),  # server error on a route that DID respond
    # The response lacks a field or a row the criterion asks for.
    re.compile(r"^KeyError: ['\"]"),
    re.compile(r"^StopIteration\b"),
)

# The app answered 404 where the scenario wanted something else. pytest prints
# the value it got first; ``assert 200 == 404`` is the opposite case.
_GOT_404_RE = re.compile(r"\bassert\s+404\s*(==|in)\s|\b404 = <Response\b")


# What else a test makes of that 404's body, ``{"detail": "Not Found"}``, when
# it goes on to read the answer it expected.
_READ_OF_A_404_RE = re.compile(
    r"^(KeyError|StopIteration|IndexError)\b|<Response \[404|\{404\b"
    r"|^TypeError: (string|list|tuple) indices|['\"]detail['\"]: ['\"]Not Found")


def failed_for_lack_of_route(message: str) -> bool:
    """Whether this is how a test fails against a route that is not there."""
    m = (message or "").strip()
    return bool(_GOT_404_RE.search(m) or _READ_OF_A_404_RE.search(m))


def classify_acceptance_failure(message: str, *, route_missing: bool = False) -> str:
    """Bucket one failure message. Conservative: defaults to deferred on doubt.

    Order matters: dependency-blocked and test-bug are checked BEFORE
    attributable, because an import error can co-occur with an assertion in
    the same traceback and must not be mistaken for a real code defect.

    A 404, or what a test makes of one, waits for a later story only while the app has no such route
    (``route_missing``, see :func:`acceptance_gen.requests_unbuilt_route`). From
    a route that exists it is the app's answer, and a wrong one.
    """
    m = (message or "").strip()
    if route_missing and failed_for_lack_of_route(m):
        return STATUS_DEFERRED_DEP
    for rx in _DEP_BLOCKED_RES:
        if rx.search(m):
            return STATUS_DEFERRED_DEP
    for rx in _TEST_BUG_RES:
        if rx.search(m):
            return STATUS_TEST_BUG
    for rx in _ATTRIBUTABLE_RES:
        if rx.search(m):
            return STATUS_ATTRIBUTABLE
    # Unknown failure shape → defer (never manufacture an attributable failure).
    return STATUS_DEFERRED_DEP


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

# A runner takes (list of test file paths, workspace) and returns normalised
# per-test outcomes. The node supplies the real sandbox runner; tests supply a fake.
AcceptanceRunner = Callable[[list[str], str], list[TestOutcome]]


def select_runnable(
    scenarios: list[AcceptanceScenario],
    *,
    already_passed: Optional[set[str]] = None,
) -> list[AcceptanceScenario]:
    """Scenarios whose AC hasn't already passed (run-each-AC-once).

    A screen-only criterion has no scenario and is reported by the caller.
    """
    already = already_passed or set()
    return [s for s in scenarios if s.verifies not in already]


def unverifiable_outcomes(
    unverifiable: Optional[dict[str, tuple[str, str]]],
) -> list[ACOutcome]:
    """``{ac_key: (status, detail)}`` → outcomes, for criteria no in-build
    test can decide.

    These used to exist only as rows in the deferral table. The run result —
    and therefore ``summarize`` and the ``acceptance_summary`` in node_state
    — was built from the RUNNABLE scenarios alone, so a screen-only or
    not-runtime criterion never entered the denominator. lumina batch 88
    reported ``total:10`` for a batch whose scope was 17 criteria, and
    STORY-003 sealed ``done`` with 0 of its 4 criteria verified by anything.
    Nothing in the log said so.

    Deferring them is right. Reporting the batch as if they were not in scope
    is not.
    """
    return [
        ACOutcome(ac_key, status, detail)
        for ac_key, (status, detail) in sorted((unverifiable or {}).items())
    ]


def hold_for_screen(
    result: AcceptanceRunResult, screen_acs: set[str],
) -> AcceptanceRunResult:
    """``result`` as it may be reported: an API pass on a criterion that also
    needs the screen is not a verified criterion (ADR-0016)."""
    return replace(result, outcomes=[
        ACOutcome(o.ac_key, STATUS_DEFERRED_SCREEN,
                  "API check passed; the screen is not checked")
        if o.status == STATUS_PASSED and o.ac_key in screen_acs else o
        for o in result.outcomes
    ])


def run_acceptance(
    scenarios: list[AcceptanceScenario],
    written_paths: list[str],
    workspace_path: str,
    *,
    runner: AcceptanceRunner,
    story_keys: Optional[list[str]] = None,
    already_passed: Optional[set[str]] = None,
    unverifiable: Optional[dict[str, tuple[str, str]]] = None,
    routes: Optional[list[dict[str, str]]] = None,
    planned: Iterable[dict[str, Any]] = (),
    others: Optional[list[AcceptanceScenario]] = None,
) -> AcceptanceRunResult:
    """Run the batch's integration scenarios and triage the results.

    ``routes`` are the ones the application has, ``planned`` those it is to
    have; without the first a 404 is taken for a route still to be built.

    ``others`` are the tests on disk of criteria set aside in earlier batches.
    They run with the rest of the suite, and all that counts is that one passes
    now: whatever held it up has been built or repaired since.

    ``written_paths`` are the integration files already rendered to disk (the node
    writes them); ``runner`` executes them in the sandbox. Each scenario maps to a
    pytest function via :func:`integration_function_name`; the outcome for that
    function determines the AC's status.

    ``unverifiable`` carries the criteria in this batch's scope that no
    in-build test can decide — screen-only and not-runtime — as
    ``{ac_key: (status, detail)}``. They are reported as outcomes so the
    denominator is the batch's real scope; see :func:`unverifiable_outcomes`.
    """
    _unverifiable = unverifiable_outcomes(unverifiable)
    runnable = select_runnable(scenarios, already_passed=already_passed)
    others = others or []
    if not runnable and not others:
        # Still report what was in scope. ``ran`` stays False — nothing
        # executed — but a batch of nothing but screen criteria is not a batch
        # with nothing in it.
        return AcceptanceRunResult(
            story_keys=list(story_keys or []), ran=False,
            outcomes=_unverifiable,
        )

    # func-name → scenario, to map nodeids back to ACs.
    by_func: dict[str, AcceptanceScenario] = {
        integration_function_name(s): s for s in runnable
    }
    planned = list(planned)

    try:
        outcomes = runner(written_paths, workspace_path)
    except AcceptanceCollectionError as exc:
        # The suite never ran (import/collection failure or a failed
        # provisioning step). Record it as its own honest bucket instead of
        # the misleading "a prerequisite isn't built yet" — the app may well
        # be complete; the run itself is what failed.
        logger.warning(
            "[acceptance_run] suite did not run (collection/provisioning "
            "error) — recording %d AC(s) as %s, not blocked-by-dependency.",
            len(runnable), STATUS_DEFERRED_COLLECTION,
        )
        return AcceptanceRunResult(
            story_keys=list(story_keys or []),
            outcomes=[ACOutcome(s.verifies, STATUS_DEFERRED_COLLECTION,
                                str(exc)[:500])
                      for s in runnable] + _unverifiable,
        )
    except Exception as exc:  # noqa: BLE001 — a runner crash defers the batch, never fails it
        logger.warning("[acceptance_run] runner crashed: %s — deferring batch", exc)
        return AcceptanceRunResult(
            story_keys=list(story_keys or []),
            outcomes=[ACOutcome(s.verifies, STATUS_DEFERRED_DEP, f"runner error: {exc}")
                      for s in runnable] + _unverifiable,
        )

    outcome_by_func = _index_outcomes_by_func(outcomes)
    ac_outcomes: list[ACOutcome] = []
    for func, sc in by_func.items():
        out = outcome_by_func.get(func)
        if out is None:
            # The test never ran (collection dropped it) → dependency-blocked.
            ac_outcomes.append(ACOutcome(sc.verifies, STATUS_DEFERRED_DEP, "not collected"))
            continue
        if out.passed:
            ac_outcomes.append(ACOutcome(sc.verifies, STATUS_PASSED))
        elif out.pytest_status == "XFAIL":
            # Quarantined by an earlier batch, still failing. Not verified,
            # but not this batch's defect to chase either — which is the
            # whole point of the marker.
            ac_outcomes.append(ACOutcome(
                sc.verifies, STATUS_DEFERRED_QUARANTINED,
                out.message[:500] or "carried as an expected failure",
            ))
        else:
            missing = not routes or requests_unbuilt_route(sc.body, routes, planned)
            status = classify_acceptance_failure(out.message, route_missing=missing)
            ac_outcomes.append(ACOutcome(
                sc.verifies, status, out.message[:500],
                waits_for_route=(status == STATUS_DEFERRED_DEP and missing
                                 and failed_for_lack_of_route(out.message))))
    passing: dict[str, bool] = {}
    for sc in others:
        out = outcome_by_func.get(integration_function_name(sc))
        passing[sc.verifies] = passing.get(sc.verifies, True) and bool(out and out.passed)
    ac_outcomes += [ACOutcome(k, STATUS_PASSED) for k, ok in passing.items() if ok]
    return AcceptanceRunResult(
        story_keys=list(story_keys or []),
        outcomes=_per_criterion(ac_outcomes) + _unverifiable,
    )


def _per_criterion(outcomes: list[ACOutcome]) -> list[ACOutcome]:
    """One outcome for a criterion with several tests: the worst. One that
    passes does not verify a criterion another one shows to fail."""
    order = (STATUS_ATTRIBUTABLE, STATUS_TEST_BUG)

    def _rank(o: ACOutcome) -> int:
        if o.status in order:
            return order.index(o.status)
        return 3 if o.status == STATUS_PASSED else 2

    worst: dict[str, ACOutcome] = {}
    for o in outcomes:
        if o.ac_key not in worst or _rank(o) < _rank(worst[o.ac_key]):
            worst[o.ac_key] = o
    return list(worst.values())


def _index_outcomes_by_func(outcomes: list[TestOutcome]) -> dict[str, TestOutcome]:
    """Map a pytest nodeid's function part → outcome.

    A nodeid looks like ``tests/acceptance/test_x.py::test_add_contact`` (or with a
    parametrisation suffix ``[...]``). We key on the bare function name so the
    scenario mapping is independent of the file path the node chose.
    """
    out: dict[str, TestOutcome] = {}
    for o in outcomes:
        func = o.nodeid.rsplit("::", 1)[-1]
        func = func.split("[", 1)[0].strip()
        # First failure wins over a later pass for the same func name (defensive).
        if func not in out or (out[func].passed and not o.passed):
            out[func] = o
    return out


# ---------------------------------------------------------------------------
# Pytest output parsing — adapt a sandbox run into TestOutcomes
# ---------------------------------------------------------------------------

# Pytest's ``-rA`` short-summary block lists every test with an outcome prefix.
# PASSED lines carry no message; FAILED/ERROR lines carry `- <message>`.
_SUMMARY_LINE_RE = re.compile(
    r"^(?P<status>PASSED|FAILED|ERROR|XFAIL|XPASS)\s+"
    r"(?P<nodeid>\S+::\S+?)\s*(?:-\s*(?P<message>.*))?$"
)

# Pytest emits "no tests ran" / collection-error banners when the whole file
# fails to import — every scenario in it is dependency-blocked, not failed.
_COLLECTION_ERROR_RE = re.compile(r"errors? during collection|ERROR collecting", re.IGNORECASE)


# A FAILURES/ERRORS detail block starts with an underscored header naming the
# test, e.g. ``____ test_add_valid_contact ____`` or
# ``__ ERROR at setup of test_add __``. Assertion/exception text follows on
# ``E   `` lines. Parsing these recovers the failure message even when pytest's
# short-summary line omits it (multi-line assertions), which triage NEEDS to tell
# an attributable failure from a deferred one.
_E_LINE_RE = re.compile(r"^E\s+(?P<text>.*)$")


def _extract_failure_messages(raw_output: str) -> dict[str, str]:
    """Map a test's function name → its joined ``E`` failure lines."""
    out: dict[str, str] = {}
    cur_func: Optional[str] = None
    cur_lines: list[str] = []

    def _flush() -> None:
        if cur_func and cur_lines:
            out.setdefault(cur_func, " ".join(cur_lines).strip())

    for line in (raw_output or "").splitlines():
        title = pytest_block_title(line)
        if title:
            _flush()
            # "ERROR at setup of test_x" / "TestClass.test_x" / "test_x[a b]"
            func = title.partition("[")[0].split()[-1].rsplit(".", 1)[-1]
            cur_func, cur_lines = func, []
            continue
        em = _E_LINE_RE.match(line.rstrip())
        if em and cur_func:
            cur_lines.append(em.group("text").strip())
    _flush()
    return out


def parse_pytest_outcomes(raw_output: str) -> list[TestOutcome]:
    """Parse pytest ``-rA`` output into per-test :class:`TestOutcome`.

    Robust to version drift: keys off the short-summary block for pass/fail, and
    backfills each failure's message from the FAILURES/ERRORS detail sections
    (the summary line often omits multi-line assertion text). When a whole file
    failed to collect (import error), the summary lists ``ERROR <file>`` without a
    ``::func`` — surfaced as a collection-error outcome so the caller defers.
    """
    detail = _extract_failure_messages(raw_output)
    outcomes: list[TestOutcome] = []
    seen: set[str] = set()
    for line in (raw_output or "").splitlines():
        m = _SUMMARY_LINE_RE.match(line.strip())
        if not m:
            continue
        nodeid = m.group("nodeid")
        if nodeid in seen:
            continue
        seen.add(nodeid)
        status = m.group("status")
        message = (m.group("message") or "").strip()
        # XFAIL used to count as PASSED here, which made an expected failure
        # indistinguishable from a verified criterion. That is the worst
        # possible reading: a quarantined test (see
        # acceptance_gen.quarantine_criterion) would have sealed its story
        # ``done`` with nothing verified at all. An xfail is neither a pass
        # nor this batch's failure — it is carried as its own status.
        #
        # XPASS is the reverse: the test RAN and PASSED, so the quarantine
        # has outlived its cause and the criterion really is satisfied. It
        # used to fall through as a failure with no matching fingerprint and
        # end up ``deferred:blocked-by-dependency`` — a genuine pass filed as
        # blocked. ``strict=True`` markers surface the same event as FAILED
        # with an ``[XPASS(strict)]`` message, so both spellings are handled.
        _strict_xpass = status == "FAILED" and "[XPASS(strict)]" in message
        if _strict_xpass:
            status = "XPASS"
        passed = status in ("PASSED", "XPASS")
        if not passed:
            # The summary row is cut to the terminal's width ("assert 40...")
            # and holds the first line only. Of several chained exceptions it
            # names the last.
            func = nodeid.rsplit("::", 1)[-1].split("[", 1)[0].strip()
            full, head = detail.get(func, ""), message.removesuffix("...")
            if full and (not message or message.endswith("...") or head in full):
                message = full[max(full.find(head), 0):]
        if status == "ERROR" and not message:
            message = "collection/setup error"
        outcomes.append(TestOutcome(
            nodeid=nodeid, passed=passed, message=message,
            pytest_status=status,
        ))
    return outcomes


def is_collection_error(raw_output: str) -> bool:
    """True when pytest reported a collection/import error for the run.

    Signals the whole batch's acceptance file couldn't even import — every AC in
    it is dependency-blocked (a prerequisite module isn't built), not failed.
    """
    return bool(_COLLECTION_ERROR_RE.search(raw_output or ""))


def summarize(result: AcceptanceRunResult) -> dict[str, Any]:
    """Compact counts for logging / node_state."""
    counts: dict[str, int] = {}
    for o in result.outcomes:
        counts[o.status] = counts.get(o.status, 0) + 1
    _passed = result.passed()
    return {
        "ran": result.ran,
        "total": len(result.outcomes),
        # ``total`` alone was read as "criteria verified" often enough to be
        # worth ending: it is the batch's SCOPE. These two say what actually
        # happened, and unverified is the number that should be zero.
        "verified": len(_passed),
        "unverified": len(result.outcomes) - len(_passed),
        "counts": counts,
        "passed_acs": [o.ac_key for o in _passed],
        "attributable_acs": [o.ac_key for o in result.attributable()],
        "deferred_acs": [(o.ac_key, o.status) for o in result.deferred()],
    }


__all__ = [
    "STATUS_PASSED", "STATUS_ATTRIBUTABLE", "STATUS_DEFERRED_DEP",
    "STATUS_DEFERRED_COLLECTION", "STATUS_DEFERRED_SCREEN",
    "STATUS_DEFERRED_NOT_RUNTIME", "STATUS_TEST_BUG",
    "AcceptanceCollectionError",
    "TestOutcome", "ACOutcome", "AcceptanceRunResult", "AcceptanceRunner",
    "classify_acceptance_failure", "select_runnable", "run_acceptance", "summarize",
    "failed_for_lack_of_route", "unverifiable_outcomes", "STATUS_DEFERRED_QUARANTINED", "STATUS_DEFERRED_UNPROVEN",
    "parse_pytest_outcomes", "is_collection_error",
]
