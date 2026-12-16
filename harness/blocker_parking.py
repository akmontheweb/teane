"""Park a failing-test blocker instead of ending the run (ADR-0010, Step 1).

A headless build that cannot fix a test used to have exactly one way out of
the repair loop: exhaust an auto-resume cap and terminate. lumina run 12 ended
that way with 13 of 17 criteria verified and zero stories sealed; run 01a21db1
ended that way on three acceptance tests that were correct. In both, one
bounded set of failing tests cost every story in the batch and every batch
after it.

ADR-0006 already contains an acceptance failure that survives the acceptance
repair cap: ``acceptance_node._park_over_cap`` records a deferral, quarantines
the test with a tagged non-strict ``xfail`` and seals the batch. But that
runs only when control RETURNS to ``acceptance_node``, and the inner repair
loop that dies on a HITL cap never returns there. This module applies the same
containment at the level where runs actually die.

Deliberately not clever. Nothing here decides whether the test or the code is
at fault — that is the question the last three months of fixes kept getting
wrong in alternating directions. It only bounds what a wrong answer can cost:
the failing tests are carried as recorded, self-describing expected failures
and the build goes on.

And deliberately empirical. No attempt is made to prove in advance that a park
will turn the build green. The resumed compile says so; if the same blocker
comes back there is nothing new to park and the caller terminates as before,
one cycle later.

Parking also undoes the chase. While the same tests keep failing, the compile
step re-runs only those tests, so every repair patch is validated against them
alone: lumina run 01a23d2a spent nine minutes rewriting one service to satisfy
two impossible tests, broke three others, and saw none of it until the park let
the full suite run again. The full suite is the only thing that says what a
state of the code really does, so each red full run is remembered here
(:func:`record_verified_state`) together with what repair overwrites afterwards
(:func:`remember_before_patch`). Parking restores the remembered state whose
failures are all among the ones being parked, and parks those only.

No dependency on ``harness.graph`` — ``cli`` imports this, and ``graph``
imports ``cli`` lazily.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import subprocess
from dataclasses import dataclass, field, replace
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_PARK_ON_CAP = True
DEFAULT_MAX_PARKED_BLOCKERS = 12
#: Ceiling on how many INDEPENDENT failures one park may carry. A blocker
#: whose tests all fail for the same reason counts once however many tests it
#: holds (see :func:`failure_cause`); a failing set spread over many unrelated
#: causes is a broken build, and that is what this stops.
DEFAULT_MAX_CAUSES_PER_PARK = 8
#: Ceiling on the raw number of tests one park may quarantine. Deliberately
#: generous: it is a sanity bound for the case where every failure shares a
#: cause, not the judge of whether the build is broken.
DEFAULT_MAX_TESTS_PER_PARK = 60

#: ``loop_counter`` keys. Both are plain JSON so they survive a checkpoint.
LC_PARKED_BLOCKERS = "parked_blockers"
LC_PARKED_NODEIDS = "parked_test_nodeids"
#: Red full-suite runs of the current batch: ``{"batch", "failing", "originals"}``.
#: ``originals`` holds what each file repair has since patched looked like at
#: the time of that run (None = did not exist).
LC_VERIFIED_STATES = "verified_states"
#: Digest of each patched file as repair left it, so that a restore never
#: overwrites a change something else made.
LC_REPAIR_WRITES = "verified_states_repair_writes"

#: The ``defects.severity`` label for a test parked here.
DEFECT_SEVERITY = "parked_at_hitl_cap"

#: Trigger classes (the label before the first ``:``) whose blocker is NOT a
#: failing test, whatever stale diagnostics ``compiler_errors`` still holds.
#: Quarantining tests cannot unblock a sandbox that timed out, a security
#: finding or a traceability gap, and would leave markers on tests that had
#: nothing to do with it.
NON_TEST_TRIGGER_CLASSES = frozenset({
    "traceability_block",
    "decomposition_validation_failed",
    "decomposition_missing",
    "llm_behavior",
    "env_misconfig",
    "build_command_blocked",
    "build_command_cd_missing",
    "build_env_timeout",
    "security_fix_limit",
    "budget_exhausted",
    "budget_preflight",
    "discovery_interview_loop",
})

# pytest's short-summary rows. Same shape ``parser_registry`` reads, kept
# local so this module does not depend on a private pattern there.
_SUMMARY_ROW = re.compile(
    r"^(?P<kind>FAILED|ERROR)\s+(?P<file>[^\s:]+\.py)"
    # A parametrised id may itself hold spaces: ``test_x[a b]``.
    r"(?P<tail>::[^\s\[]+(?:\[.*?\])?)?"
    r"(?:\s+-\s+(?P<msg>.*))?$"
)

_SUMMARY_HEADER = re.compile(r"^=+ short test summary info =+$")
_FINAL_LINE = re.compile(r"^=+ (?P<body>.+ in [\d.]+s(?: \([\d:]+\))?) =+$")

_UUID = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I,
)
_HEX = re.compile(r"\b[0-9a-f]{12,}\b", re.I)
# Only LONG numeric runs (ports, timestamps, row counts in the thousands) are
# noise. A status code or a small count is the substance of a failure:
# ``assert 401 == 201`` and ``assert 404 == 200`` are different defects.
_LONG_NUMBER = re.compile(r"\d{5,}")
_SPACE = re.compile(r"\s+")
_CAUSE_MAX_CHARS = 200


def failure_cause(message: str) -> str:
    """A failure message reduced to what makes it the SAME failure.

    Identifiers vary between tests that fail for one reason — a generated
    id, a port, a timestamp — so uuids, long hex strings and long numeric runs
    are collapsed; the exception class, status codes, small numbers and the
    words around them are what is kept. Anything that errs, errs toward
    NOT grouping: a split cause only makes parking refuse sooner.

    Empty in, empty out, and a message that is a bare exception name
    (``AssertionError``) says nothing about WHY the test failed, so it is
    empty too: such a failure is never grouped with another.

    Two tests with the same cause failed for the same reason, so parking them
    is one decision about one defect, not N decisions. lumina run 01a226da
    refused to park 23 acceptance tests that all failed with
    ``{"error":{"code":"UNAUTHORIZED"}}`` because the cap counted tests; the
    unit of a broken build is an independent cause.
    """
    text = _SPACE.sub(" ", str(message or "")).strip()
    if not text:
        return ""
    if not re.search(r"[\s:]", text):
        return ""
    text = _UUID.sub("<id>", text)
    text = _HEX.sub("<id>", text)
    text = _LONG_NUMBER.sub("<n>", text)
    return text[:_CAUSE_MAX_CHARS]


def clamp_max_parked_blockers(raw: Any) -> int:
    """``hitl.max_parked_blockers`` → [0, 200]. 0 disables parking."""
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_MAX_PARKED_BLOCKERS
    return max(0, min(200, value))


def clamp_max_tests_per_park(raw: Any) -> int:
    """``hitl.max_parked_tests_per_blocker`` → [1, 500]."""
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_MAX_TESTS_PER_PARK
    return max(1, min(500, value))


def clamp_max_causes_per_park(raw: Any) -> int:
    """``hitl.max_parked_causes_per_blocker`` → [1, 200]."""
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_MAX_CAUSES_PER_PARK
    return max(1, min(200, value))


@dataclass(frozen=True)
class FailingTest:
    """One failing pytest function, as named by its node id."""

    nodeid: str
    file: str       # workspace-relative, forward slashes
    function: str   # bare function name, parametrisation stripped
    cause: str = ""
    """Normalised failure text (:func:`failure_cause`). Tests with the same
    non-empty cause failed for the same reason. Empty = unknown, which counts
    as a cause of its own — never grouped on the strength of nothing."""


@dataclass
class ParkDecision:
    """Whether the current blocker can be parked, and what that would park."""

    tests: list[FailingTest] = field(default_factory=list)
    refusal: str = ""
    causes: list[tuple[str, int]] = field(default_factory=list)
    """``(cause, tests sharing it)``, most-shared first."""

    @property
    def parkable(self) -> bool:
        return bool(self.tests) and not self.refusal


@dataclass
class ParkOutcome:
    """What a park actually did."""

    parked: list[FailingTest] = field(default_factory=list)
    ac_keys: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    reason: str = ""
    restored: list[str] = field(default_factory=list)
    """Files put back to a verified state before the markers were written."""


def _rel(path: str, workspace: str) -> str:
    """Workspace-relative, forward-slash form of ``path``."""
    p = str(path or "").strip().replace("\\", "/")
    ws = str(workspace or "").rstrip("/").replace("\\", "/")
    if ws and p.startswith(ws + "/"):
        p = p[len(ws) + 1:]
    while p.startswith("./"):
        p = p[2:]
    return p


def _split_nodeid(nodeid: str, workspace: str) -> Optional[FailingTest]:
    """``path.py::[Class::]name[param]`` → :class:`FailingTest`, else None."""
    nid = str(nodeid or "").strip()
    if "::" not in nid:
        return None
    file_part, _, _rest = nid.partition("::")
    # Parameter ids may hold "::" themselves, so they are cut off first.
    function = nid.split("[", 1)[0].rsplit("::", 1)[-1].strip()
    file_rel = _rel(file_part, workspace)
    if not file_rel.endswith(".py") or not function:
        return None
    return FailingTest(nodeid=nid, file=file_rel, function=function)


def failing_tests(
    compiler_errors: Any, raw_output: str, workspace: str,
) -> tuple[list[FailingTest], list[str]]:
    """The failing pytest functions, plus anything that cannot be parked.

    Reads BOTH the structured diagnostics and the raw build output. The
    diagnostics alone under-report: ``PythonParser._dedup`` keys on
    ``(file, error_code)``, so three ``AssertionError`` failures in one file
    arrive as one diagnostic carrying one node id. Parking from that would
    quarantine one test, resume, and meet the second.

    Returns ``(tests, obstacles)``. An obstacle is a reason parking cannot
    make this build green — a module that fails to collect, or a failure that
    is not a Python test at all.
    """
    found: dict[tuple[str, str], FailingTest] = {}
    causes: dict[tuple[str, str], str] = {}
    obstacles: list[str] = []

    def _add(nodeid: str, message: str = "") -> None:
        ft = _split_nodeid(nodeid, workspace)
        if ft is None:
            return
        key = (ft.file, ft.function)
        found.setdefault(key, ft)
        cause = failure_cause(message)
        # The summary row is per TEST; a diagnostic is per (file, error code)
        # after dedup, so it speaks for one test at most. Whichever reached
        # a test first with a message names its cause; neither overwrites.
        if cause and key not in causes:
            causes[key] = cause

    loose: list[str] = []
    for d in compiler_errors or []:
        if not isinstance(d, dict):
            continue
        nid = str(d.get("pytest_nodeid") or "")
        if nid:
            _add(nid, str(d.get("message") or ""))
            continue
        f = _rel(str(d.get("file") or ""), workspace)
        if f:
            loose.append(f)

    for line in str(raw_output or "").splitlines():
        m = _SUMMARY_ROW.match(line.strip())
        if not m:
            continue
        if m.group("tail"):
            _add(m.group("file") + m.group("tail"), m.group("msg") or "")
        else:
            # "ERROR tests/test_x.py - ImportError: ..." — the module never
            # imported, so there is no function to mark and an xfail on one
            # would never be reached.
            obstacles.append(
                f"{_rel(m.group('file'), workspace)} fails to collect"
            )

    # A diagnostic with no node id in a non-Python file is a failure this
    # module has no marker for (a vitest suite, a tsc error). A loose ``.py``
    # diagnostic is tolerated: a failing test whose innermost frame is in
    # production code yields exactly that, and the resumed compile is what
    # tells a derivative traceback from an independent build error.
    for f in loose:
        if not f.endswith(".py"):
            obstacles.append(f"{f} is not a Python test failure")

    # Stable order so a park, its log line and its tests are reproducible.
    tests = sorted(
        (
            replace(t, cause=causes[k]) if k in causes else t
            for k, t in found.items()
        ),
        key=lambda t: (t.file, t.function),
    )
    return tests, sorted(set(obstacles))


def group_by_cause(tests: list[FailingTest]) -> list[tuple[str, int]]:
    """``(cause, count)`` per distinct cause, most-shared first.

    A test with no recorded cause is its own group: grouping on the absence
    of evidence would let an unrelated failure ride in on another's.
    """
    counts: dict[str, int] = {}
    order: list[str] = []
    for t in tests:
        key = t.cause or f"\0{t.file}::{t.function}"
        if key not in counts:
            order.append(key)
        counts[key] = counts.get(key, 0) + 1
    ranked = sorted(order, key=lambda k: (-counts[k], order.index(k)))
    return [("" if k.startswith("\0") else k, counts[k]) for k in ranked]


def complete_failing_nodeids(raw_output: str) -> list[str]:
    """Node id of every failure of a pytest run, else ``[]``.

    Read from the unfiltered output's short summary, which names each failing
    test; the parsed diagnostics keep one per file and error type. Empty
    whenever the list could be short of the truth: no closing line (the run was
    cut off), a module that failed to collect, or fewer summary rows than the
    closing line counts (truncated output).
    """
    lines = [ln.strip() for ln in str(raw_output or "").splitlines()]
    start = next((
        i for i in range(len(lines) - 1, -1, -1)
        if _SUMMARY_HEADER.match(lines[i])
    ), None)
    if start is None:
        return []
    rows: list[re.Match[str]] = []
    for line in lines[start + 1:]:
        final = _FINAL_LINE.match(line)
        if final:
            break
        row = _SUMMARY_ROW.match(line)
        if row:
            rows.append(row)
    else:
        return []
    for kind, word in (("FAILED", "failed"), ("ERROR", "errors?")):
        counted = re.search(rf"\b(\d+) {word}\b", final.group("body"))
        listed = sum(1 for r in rows if r.group("kind") == kind)
        if listed != (int(counted.group(1)) if counted else 0):
            return []
    if any(not r.group("tail") for r in rows):
        return []
    return list(dict.fromkeys(r.group("file") + r.group("tail") for r in rows))


def _keys(nodeids: list[str], workspace: str) -> list[str]:
    """Distinct ``file::function`` for a list of pytest node ids."""
    split = (_split_nodeid(n, workspace) for n in nodeids)
    return list(dict.fromkeys(
        f"{t.file}::{t.function}" for t in split if t is not None
    ))


def record_verified_state(
    loop_counter: dict[str, Any], *, workspace: str,
    failing_nodeids: list[str], batch_id: int,
) -> bool:
    """Remember what the code on disk does, after a red FULL-suite run.

    ``failing_nodeids`` is :func:`complete_failing_nodeids` of that run.
    """
    failing = _keys(failing_nodeids, workspace)
    if not failing:
        return False
    current = set(failing)
    # An older state that fails everything this one does and no less is never
    # the better one to return to.
    kept = [
        s for s in loop_counter.get(LC_VERIFIED_STATES) or []
        if s.get("batch") == batch_id
        and not set(s.get("failing") or []) >= current
    ]
    kept.append({"batch": batch_id, "failing": failing, "originals": {}})
    loop_counter[LC_VERIFIED_STATES] = kept
    return True


def forget_verified_states(loop_counter: dict[str, Any]) -> None:
    loop_counter.pop(LC_VERIFIED_STATES, None)
    loop_counter.pop(LC_REPAIR_WRITES, None)


def _read(workspace: str, rel: str) -> Optional[str]:
    """File text, or None when absent. Raises on anything unreadable."""
    try:
        with open(os.path.join(workspace, rel), "r", encoding="utf-8",
                  newline="") as fh:
            return fh.read()
    except FileNotFoundError:
        return None


def _digest(content: Optional[str]) -> str:
    if content is None:
        return ""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _inside(workspace: str, path: str) -> Optional[str]:
    """``path`` as a workspace-relative file path, or None if it leaves it."""
    rel = _rel(path, workspace)
    if not rel:
        return None
    root = os.path.realpath(workspace)
    full = os.path.realpath(os.path.join(root, rel))
    return rel if full.startswith(root + os.sep) else None


def remember_before_patch(
    loop_counter: dict[str, Any], workspace: str, paths: list[str],
) -> None:
    """Keep what repair is about to overwrite, for every remembered state."""
    states = loop_counter.get(LC_VERIFIED_STATES)
    if not states:
        return
    writes = loop_counter.setdefault(LC_REPAIR_WRITES, {})
    for path in paths:
        rel = _inside(workspace, path)
        if rel is None:
            continue
        try:
            content = _read(workspace, rel)
        except (OSError, UnicodeDecodeError):
            forget_verified_states(loop_counter)
            return
        if rel in writes and writes[rel] != _digest(content):
            # Changed since repair last wrote it, by something else. The
            # remembered states no longer lead back from what is on disk.
            forget_verified_states(loop_counter)
            return
        for s in states:
            s["originals"].setdefault(rel, content)


def remember_after_patch(
    loop_counter: dict[str, Any], workspace: str, paths: list[str],
) -> None:
    """Note what repair left behind in the files it was about to patch."""
    if not loop_counter.get(LC_VERIFIED_STATES):
        return
    writes = loop_counter.setdefault(LC_REPAIR_WRITES, {})
    for path in paths:
        rel = _inside(workspace, path)
        if rel is None:
            continue
        try:
            writes[rel] = _digest(_read(workspace, rel))
        except (OSError, UnicodeDecodeError):
            forget_verified_states(loop_counter)
            return


def _state_to_restore(
    state: dict[str, Any], failing: set[str],
) -> Optional[dict[str, Any]]:
    """The remembered state to go back to when parking ``failing``.

    It must fail nothing that is not failing now. Of those, the one failing
    fewest tests; of equals, the latest. None when the code on disk already is
    that state, or when something other than repair has changed the files.
    """
    loop_counter = state.get("loop_counter") or {}
    workspace = str(state.get("workspace_path") or "")
    batch_id = int(state.get("current_batch_id") or 0)
    candidates = [
        (len(s["failing"]), -i, s)
        for i, s in enumerate(loop_counter.get(LC_VERIFIED_STATES) or [])
        if s.get("batch") == batch_id and set(s["failing"]) <= failing
    ]
    if not candidates:
        return None
    chosen = min(candidates, key=lambda c: c[:2])[2]
    writes = loop_counter.get(LC_REPAIR_WRITES) or {}
    changed = False
    for rel, original in chosen["originals"].items():
        try:
            now = _read(workspace, rel)
        except (OSError, UnicodeDecodeError):
            return None
        if _digest(now) != writes.get(rel, _digest(now)):
            return None
        changed = changed or now != original
    return chosen if changed else None


def _write_files(
    workspace: str, contents: dict[str, Optional[str]],
) -> dict[str, Optional[str]]:
    """Make each file hold ``contents`` (None = absent). Returns the previous
    contents of those that changed; on an error, puts them back and raises."""
    previous: dict[str, Optional[str]] = {}
    try:
        for rel, content in contents.items():
            now = _read(workspace, rel)
            if now == content:
                continue
            previous[rel] = now
            full = os.path.join(workspace, rel)
            if content is None:
                os.remove(full)
                continue
            os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
            with open(full, "w", encoding="utf-8", newline="") as fh:
                fh.write(content)
    except OSError:
        if previous:
            _write_files(workspace, previous)
        raise
    return previous


def _git_tracks(workspace: str, rel: str) -> bool:
    try:
        return subprocess.run(
            ["git", "-C", workspace, "ls-files", "--error-unmatch", "--", rel],
            capture_output=True, timeout=30, check=False,
        ).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def decide(
    state: dict[str, Any], *, max_tests: int, max_blockers: int,
    max_causes: int = DEFAULT_MAX_CAUSES_PER_PARK,
    only: Optional[set[str]] = None,
) -> ParkDecision:
    """Can the blocker in ``state`` be parked? Pure read.

    ``only`` narrows the park to those ``file::function`` keys: the failures
    that remain once an earlier verified state of the code is restored.
    """
    loop_counter = state.get("loop_counter") or {}
    node_state = state.get("node_state") or {}
    workspace = str(state.get("workspace_path") or "")

    _history = loop_counter.get(LC_PARKED_BLOCKERS)
    parks_so_far = len(_history) if isinstance(_history, list) else 0
    if max_blockers <= 0:
        return ParkDecision(refusal="parking is disabled (max_parked_blockers=0)")
    if parks_so_far >= max_blockers:
        return ParkDecision(refusal=(
            f"{parks_so_far}/{max_blockers} blockers already parked this "
            "session"
        ))

    tests, obstacles = failing_tests(
        state.get("compiler_errors"),
        str(node_state.get("last_build_output") or ""),
        workspace,
    )
    if obstacles:
        return ParkDecision(refusal="; ".join(obstacles[:3]))
    if not tests:
        return ParkDecision(refusal="no failing pytest function identified")

    _already_raw = loop_counter.get(LC_PARKED_NODEIDS)
    already = {
        str(x) for x in (_already_raw if isinstance(_already_raw, list) else [])
    }
    fresh = [t for t in tests if f"{t.file}::{t.function}" not in already]
    if not fresh:
        # Every failing test already carries a marker and the build is still
        # red. The previous park did not work, and marking them again cannot.
        return ParkDecision(refusal=(
            "every failing test is already parked and the build is still red"
        ))
    if only is not None:
        fresh = [t for t in fresh if f"{t.file}::{t.function}" in only]
    causes = group_by_cause(fresh)
    if len(causes) > max_causes:
        # Many INDEPENDENT failures is a broken build, not a blocker. Sealing
        # an application behind a wall of unrelated quarantined tests is worse
        # than stopping. The unit is the cause, not the test: twenty-three
        # tests failing one way is one defect (run 01a226da), and a count of
        # tests could not tell that from twenty-three defects.
        return ParkDecision(refusal=(
            f"{len(fresh)} failing tests have {len(causes)} distinct failure "
            f"causes, over max_parked_causes_per_blocker ({max_causes})"
        ), causes=causes)
    if len(fresh) > max_tests:
        return ParkDecision(refusal=(
            f"{len(fresh)} failing tests exceed max_parked_tests_per_blocker "
            f"({max_tests})"
        ), causes=causes)
    return ParkDecision(tests=fresh, causes=causes)


def apply(
    workspace: str, tests: list[FailingTest], reason: str,
) -> ParkOutcome:
    """Write the quarantine markers. Returns what was actually marked.

    A test already carrying a marker, absent from its file, or in a file that
    will not parse is skipped rather than failing the whole park —
    ``quarantine_function`` returns None for each of those.
    """
    from harness import acceptance_gen as ag

    outcome = ParkOutcome(reason=reason)
    by_file: dict[str, list[FailingTest]] = {}
    for t in tests:
        by_file.setdefault(t.file, []).append(t)

    for rel, group in sorted(by_file.items()):
        abs_path = rel if os.path.isabs(rel) else os.path.join(workspace, rel)
        try:
            with open(abs_path, "r", encoding="utf-8") as fh:
                source = fh.read()
        except OSError as exc:
            logger.warning(
                "[park] cannot read %s to quarantine it: %s", abs_path, exc,
            )
            continue
        try:
            verifies = ag.verifies_by_function(source)
        except Exception:  # noqa: BLE001 — AC lookup must not block a park
            verifies = {}
        marked: list[FailingTest] = []
        for t in group:
            new = ag.quarantine_function(source, t.function, reason)
            if new:
                source = new
                marked.append(t)
        if not marked:
            continue
        try:
            with open(abs_path, "w", encoding="utf-8") as fh:
                fh.write(source)
        except OSError as exc:
            logger.warning(
                "[park] could not write the quarantine to %s: %s",
                abs_path, exc,
            )
            continue
        outcome.files.append(rel)
        outcome.parked.extend(marked)
        for t in marked:
            entry = verifies.get(t.function)
            if entry and entry[0] and entry[0] not in outcome.ac_keys:
                outcome.ac_keys.append(str(entry[0]))
    return outcome


def _record(
    state: dict[str, Any], outcome: ParkOutcome, *, trigger: str,
    cap_reason: str,
) -> None:
    """Deferrals for criteria, a defect row per test. Best-effort."""
    workspace = str(state.get("workspace_path") or "")
    session_id = str(state.get("session_id") or "")
    try:
        from harness import story_state
        from harness.acceptance_run import STATUS_ATTRIBUTABLE
        app = story_state.app_name_for_workspace(workspace)
        conn = story_state.open_story_db(workspace_path=workspace)
    except Exception as exc:  # noqa: BLE001 — the record must not undo a park
        logger.warning("[park] could not open the story DB to record: %s", exc)
        return
    try:
        detail = f"parked at the HITL cap ({cap_reason}): {outcome.reason}"
        for key in outcome.ac_keys:
            try:
                ac = story_state.get_ac_by_key(conn, app, key)
                if ac is not None:
                    story_state.record_acceptance_deferral(
                        conn, app, int(ac["id"]), STATUS_ATTRIBUTABLE,
                        detail[:500],
                    )
            except Exception as exc:  # noqa: BLE001
                logger.debug("[park] deferral for %s skipped: %s", key, exc)
        try:
            from harness import acceptance_gen as ag
        except Exception:  # noqa: BLE001
            ag = None  # type: ignore[assignment]
        _sizes = {c: n for c, n in group_by_cause(outcome.parked) if c}
        for t in outcome.parked:
            story_key: Optional[str] = None
            if ag is not None:
                try:
                    abs_path = os.path.join(workspace, t.file)
                    with open(abs_path, "r", encoding="utf-8") as fh:
                        entry = ag.verifies_by_function(fh.read()).get(
                            t.function,
                        )
                    if entry and entry[0]:
                        story_key = str(entry[0]).split(".", 1)[0]
                except Exception:  # noqa: BLE001
                    story_key = None
            try:
                story_state.record_defect(
                    conn, workspace=app, story_key=story_key,
                    session_id=session_id, severity=DEFECT_SEVERITY,
                    summary=(
                        f"{t.file}::{t.function} parked as an expected "
                        f"failure ({cap_reason}; trigger {trigger})"
                    )[:500],
                    diagnostic={
                        "nodeid": t.nodeid, "file": t.file,
                        "function": t.function, "trigger": trigger,
                        "cap": cap_reason, "reason": outcome.reason[:300],
                        "cause": t.cause,
                        "tests_sharing_cause": _sizes.get(t.cause, 1),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("[park] defect for %s skipped: %s", t.nodeid, exc)
        try:
            conn.commit()
        except Exception:  # noqa: BLE001
            pass
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def _spend_acceptance_rounds(state: dict[str, Any]) -> None:
    """Make an acceptance park stick across ``acceptance_node`` re-entry.

    ``acceptance_node`` regenerates every unverified scenario on entry, which
    drops the marker just written, and routes an attributable failure back to
    repair while the batch has rounds left — a second inner loop on the test
    that was just parked. Spending the batch's rounds sends that re-entry down
    the existing ``_park_over_cap`` path instead: quarantine what is still
    attributable, seal, move on.
    """
    cfg = state.get("acceptance_config") or (
        (state.get("harness_config") or {}).get("acceptance") or {}
    )
    try:
        max_repair = int(cfg.get("max_repair_rounds_per_batch", 2))
    except (TypeError, ValueError, AttributeError):
        max_repair = 2
    loop_counter = state.get("loop_counter")
    if not isinstance(loop_counter, dict):
        return
    try:
        batch_id = int(state.get("current_batch_id") or 0)
    except (TypeError, ValueError):
        batch_id = 0
    loop_counter["acceptance_repair"] = max(
        int(loop_counter.get("acceptance_repair", 0) or 0), max_repair,
    )
    loop_counter["acceptance_repair_batch"] = batch_id


def park_blocker(
    state: dict[str, Any], *, trigger: str, cap_reason: str,
    hitl_config: Optional[dict[str, Any]] = None,
) -> Optional[ParkOutcome]:
    """Park the blocker in ``state``, or return None when it cannot be parked.

    The code is first put back to the last full-suite-verified state whose
    failures are all among the current ones, when there is one; only the tests
    failing in that state are parked. On None nothing on disk has changed.

    On success ``state`` is mutated: the park is appended to
    ``loop_counter["parked_blockers"]``, the parked functions join
    ``loop_counter["parked_test_nodeids"]`` and the touched test files join
    ``modified_files``. The caller resumes the graph. On None the caller terminates exactly as it
    did before this module existed.

    No auto-resume counter is touched. The class budget is refunded by the
    existing progress rule once the parked blocker is gone and a new one
    appears; if the park did not work, the same caps are still spent, the
    next trip finds nothing new to park, and the run ends one cycle later.
    """
    cfg = hitl_config or {}

    def _setting(name: str, default: Any) -> Any:
        _override = state.get(f"hitl_{name}")
        if _override is not None:
            return _override
        _value = cfg.get(name)
        return default if _value is None else _value

    if not bool(_setting("park_blocker_on_cap", DEFAULT_PARK_ON_CAP)):
        return None
    _trigger_class = str(trigger or "").split(":", 1)[0].strip()
    if _trigger_class in NON_TEST_TRIGGER_CLASSES:
        logger.info(
            "[park] trigger '%s' is not a failing-test blocker — nothing to "
            "park.", trigger,
        )
        return None
    max_blockers = clamp_max_parked_blockers(
        _setting("max_parked_blockers", DEFAULT_MAX_PARKED_BLOCKERS)
    )
    max_tests = clamp_max_tests_per_park(
        _setting("max_parked_tests_per_blocker", DEFAULT_MAX_TESTS_PER_PARK)
    )
    max_causes = clamp_max_causes_per_park(
        _setting("max_parked_causes_per_blocker", DEFAULT_MAX_CAUSES_PER_PARK)
    )

    workspace = str(state.get("workspace_path") or "")
    _now_failing, _ = failing_tests(
        state.get("compiler_errors"),
        str((state.get("node_state") or {}).get("last_build_output") or ""),
        workspace,
    )
    verified = _state_to_restore(
        state, {f"{t.file}::{t.function}" for t in _now_failing},
    )
    decision = decide(
        state, max_tests=max_tests, max_blockers=max_blockers,
        max_causes=max_causes,
        only=set(verified["failing"]) if verified else None,
    )
    if not decision.parkable:
        logger.warning(
            "[park] blocker NOT parked (%s) — %s. Terminating as before.",
            cap_reason, decision.refusal,
        )
        try:
            from harness.observability import emit_event
            emit_event(
                "blocker_park_refused", trigger=trigger, cap=cap_reason,
                reason=decision.refusal[:300],
                causes=[{"cause": c, "tests": n} for c, n in decision.causes[:8]],
            )
        except Exception:  # noqa: BLE001 — telemetry must not block
            pass
        return None

    reason = (
        f"parked by the harness after {cap_reason} on trigger '{trigger}' — "
        "no node could make this test pass; recorded as a defect"
    )
    # Before the markers: a restored test file must carry them too.
    undone = (
        _write_files(workspace, verified["originals"]) if verified else {}
    )
    outcome = apply(workspace, decision.tests, reason)
    if not outcome.parked:
        _write_files(workspace, undone)
        logger.warning(
            "[park] blocker NOT parked (%s) — none of %d failing test(s) "
            "could be marked. Terminating as before.",
            cap_reason, len(decision.tests),
        )
        return None

    loop_counter = state.get("loop_counter")
    if not isinstance(loop_counter, dict):
        loop_counter = {}
        state["loop_counter"] = loop_counter
    # The next build passes because these tests no longer count.
    from harness import learned_fixes
    learned_fixes.forget(loop_counter)
    _history = loop_counter.get(LC_PARKED_BLOCKERS)
    history = list(_history) if isinstance(_history, list) else []
    history.append({
        "trigger": trigger,
        "cap": cap_reason,
        "tests": [f"{t.file}::{t.function}" for t in outcome.parked],
        "ac_keys": list(outcome.ac_keys),
    })
    loop_counter[LC_PARKED_BLOCKERS] = history
    _ids = loop_counter.get(LC_PARKED_NODEIDS)
    ids = list(_ids) if isinstance(_ids, list) else []
    for t in outcome.parked:
        key = f"{t.file}::{t.function}"
        if key not in ids:
            ids.append(key)
    loop_counter[LC_PARKED_NODEIDS] = ids
    # Every remembered state predates these markers.
    forget_verified_states(loop_counter)
    outcome.restored = sorted(undone)

    if outcome.ac_keys:
        _spend_acceptance_rounds(state)

    modified = state.get("modified_files")
    if isinstance(modified, list):
        for rel in outcome.files + outcome.restored:
            if rel not in modified:
                modified.append(rel)
        for rel in outcome.restored:
            # A deletion git already knows the file by still has to be staged;
            # any other missing path would make ``git add`` fail.
            if (not os.path.exists(os.path.join(workspace, rel))
                    and not _git_tracks(workspace, rel)):
                modified.remove(rel)

    if outcome.restored:
        logger.warning(
            "[park] restored %d file(s) to the last full-suite run that failed "
            "only the tests being parked; the repair edits made since then "
            "were checked against those tests alone: %s",
            len(outcome.restored), ", ".join(outcome.restored),
        )

    _record(state, outcome, trigger=trigger, cap_reason=cap_reason)

    _grouped = group_by_cause(outcome.parked)
    _shared = (
        f" Largest shared cause ({_grouped[0][1]} tests): {_grouped[0][0]!r}."
        if _grouped and _grouped[0][1] > 1 and _grouped[0][0] else ""
    )
    logger.warning(
        "[park] PARKED blocker %d/%d instead of terminating (%s, trigger "
        "'%s'): %d test(s) with %d distinct cause(s) in %d file(s) now "
        "carried as expected failures — %s%s.%s Recorded as defects; the "
        "build resumes and later batches run.",
        len(history), max_blockers, cap_reason, trigger,
        len(outcome.parked), len(_grouped), len(outcome.files),
        ", ".join(f"{t.file}::{t.function}" for t in outcome.parked[:6]),
        (f" (+{len(outcome.parked) - 6} more)"
         if len(outcome.parked) > 6 else ""),
        _shared,
    )
    try:
        from harness.observability import emit_event
        emit_event(
            "blocker_parked", trigger=trigger, cap=cap_reason,
            tests=[f"{t.file}::{t.function}" for t in outcome.parked],
            ac_keys=list(outcome.ac_keys), files=list(outcome.files),
            causes=[{"cause": c, "tests": n} for c, n in _grouped[:8]],
            parked_blockers=len(history), max_parked_blockers=max_blockers,
            restored=outcome.restored,
        )
    except Exception:  # noqa: BLE001 — telemetry must not block
        pass
    return outcome
