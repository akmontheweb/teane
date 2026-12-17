"""The unit tier as characterization tests (ADR-0010 step 3).

A unit test in teane is anchored on the code under test: one test file per
source file, linked by ``# @tests:``, never to a story or a criterion. Yet a
unit test that failed the moment it was written used to default to "the code
is wrong" and go to repair, which may change only the code. ADR-0005 measured
77% of repair calls fighting such tests.

Two changes put the tier back on its own footing.

**Order.** The unit tier is generated *after* the batch's acceptance tests
have had their say. Acceptance is the oracle derived from the specification;
once it has passed (or parked what it could not pass), the code is the
reference and the unit tests describe it. Generated before acceptance, a
characterization test would pin behaviour that acceptance repair is about to
change.

**Blame at birth.** A freshly generated unit test must pass against that
code. One that does not is the suspect. It goes back to its author once,
with the actual result in hand, and is quarantined if it still fails.
Nothing is routed to repair on its account. The exception is a failure that
shows the application *crashing*: an unhandled programming error raised
from production code, or a 5xx. That is the code's fault whatever the test
expected, and repair keeps it.

Scope: batch-mode builds with ``acceptance.enabled``. Without an acceptance
tier there is no independent oracle ahead of the unit tests, so the legacy
order and the legacy blame rule stay. Python (pytest) only for the birth
rule — it needs per-function outcomes and a per-function quarantine.

This module does not import :mod:`harness.graph`.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from harness.parser_registry import pytest_block_title

logger = logging.getLogger("harness.unit_birth")

DEFAULT_CHARACTERIZATION = True
DEFAULT_MAX_REGEN_FILES = 3
DEFAULT_MAX_SUSPECT_TESTS = 25

#: ``loop_counter`` keys.
LC_DEFERRED = "unit_tier_deferred_batch"
LC_DONE = "unit_tier_done_batch"
LC_BORN = "unit_tier_born"
LC_ACCEPTANCE_SEEN = "acceptance_seen_batch"
LC_QUARANTINED = "unit_birth_quarantined"
LC_REGENERATED = "unit_birth_regenerated"

DEFECT_SEVERITY = "failed_at_birth"

#: Exception types that mean the PROGRAM is broken, not that it behaves
#: differently from what a test expected. Deliberately narrow. ``ValueError``,
#: ``KeyError``, an HTTP error, a validation error and the like are things
#: code raises on purpose; a characterization test that did not expect one is
#: wrong about the code. These, raised from a production frame, are not
#: behaviour anybody chose.
CRASH_EXCEPTIONS: frozenset[str] = frozenset({
    "NameError", "UnboundLocalError", "AttributeError", "TypeError",
    "ImportError", "ModuleNotFoundError", "SyntaxError", "IndentationError",
    "RecursionError", "NotImplementedError",
})

#: The application answered a request with a server error. Searched only in
#: the assertion (``E``) lines of a failure.
_SERVER_ERROR_RE = re.compile(
    r"\bassert\s+5\d{2}\s*==\s*[1-4]\d{2}\b|Internal Server Error",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Settings and the per-batch state machine
# ---------------------------------------------------------------------------


def _clamp(raw: Any, default: int, floor: int, ceiling: int) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(floor, min(ceiling, value))


@dataclass(frozen=True)
class BirthSettings:
    """``test_generation.characterization_unit_tier`` and its two bounds."""

    enabled: bool = DEFAULT_CHARACTERIZATION
    #: Test files handed back to the author per birth. 0 skips the second
    #: chance and quarantines straight away.
    max_regen_files: int = DEFAULT_MAX_REGEN_FILES
    #: More suspects than this at one birth is not a few wrong tests, it is
    #: a broken generation or a broken environment. The gate stands down
    #: and the failures take the legacy path.
    max_suspect_tests: int = DEFAULT_MAX_SUSPECT_TESTS

    @classmethod
    def from_config(cls, cfg: Optional[dict[str, Any]]) -> "BirthSettings":
        cfg = cfg if isinstance(cfg, dict) else {}
        return cls(
            enabled=bool(cfg.get(
                "characterization_unit_tier", DEFAULT_CHARACTERIZATION,
            )),
            max_regen_files=_clamp(
                cfg.get("birth_max_regen_files", DEFAULT_MAX_REGEN_FILES),
                DEFAULT_MAX_REGEN_FILES, 0, 50,
            ),
            max_suspect_tests=_clamp(
                cfg.get("birth_max_suspect_tests", DEFAULT_MAX_SUSPECT_TESTS),
                DEFAULT_MAX_SUSPECT_TESTS, 1, 500,
            ),
        )


def _batch(state: dict[str, Any]) -> int:
    try:
        return int(state.get("current_batch_id") or 0)
    except (TypeError, ValueError):
        return 0


def _lc(state: dict[str, Any]) -> dict[str, Any]:
    lc = state.get("loop_counter")
    return lc if isinstance(lc, dict) else {}


def _same_batch(value: Any, batch: int) -> bool:
    try:
        return value is not None and int(value) == batch
    except (TypeError, ValueError):
        return False


def active(state: dict[str, Any]) -> bool:
    """Whether the unit tier is a characterization tier for this state."""
    tg = state.get("test_generation_config") or {}
    if not isinstance(tg, dict) or not tg.get("enabled", True):
        return False
    if not BirthSettings.from_config(tg).enabled:
        return False
    ac = state.get("acceptance_config") or {}
    if not isinstance(ac, dict) or not ac.get("enabled", False):
        return False
    return _batch(state) > 0


def should_defer(state: dict[str, Any]) -> bool:
    """The unit tier was asked for before acceptance has run for this batch."""
    return active(state) and not _same_batch(
        _lc(state).get(LC_ACCEPTANCE_SEEN), _batch(state),
    )


def deferral(state: dict[str, Any]) -> dict[str, Any]:
    """The state update for a deferred unit tier: nothing written, nothing
    charged, and a note that this batch still owes one."""
    batch = _batch(state)
    lc = dict(_lc(state))
    lc[LC_DEFERRED] = batch
    logger.info(
        "[unit_birth] Unit tests for batch %d wait until its acceptance "
        "tests have run — they characterize the code acceptance leaves "
        "behind, not the code patching just wrote.", batch,
    )
    return {
        "loop_counter": lc,
        "node_state": {
            **(state.get("node_state") or {}),
            "current_node": "test_generation",
            "test_generation": {
                "status": "deferred",
                "reason": "after_acceptance",
                "batch": batch,
            },
        },
    }


def pending(state: dict[str, Any]) -> bool:
    """This batch deferred its unit tier and has not generated it yet."""
    if not active(state):
        return False
    batch, lc = _batch(state), _lc(state)
    return _same_batch(lc.get(LC_DEFERRED), batch) and not _same_batch(
        lc.get(LC_DONE), batch,
    )


def mark_done(state: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    """Stamp ``out`` — whatever ``test_generation_node`` returned — as this
    batch's unit tier.

    Applied by the caller to EVERY return of the node, including an empty
    one. The router sends a batch back here while its unit tier is pending;
    a return path that forgot the stamp would be sent back for ever.

    A birth that left nothing for repair also records how many repairs had
    run by then. If none has run since, the acceptance verdict taken a
    moment ago still stands — at most test files have changed — and need
    not be taken again. That covers a green birth and a skip alike (an
    NFR-only batch, nothing testable): a skip changed nothing at all. It
    does not cover a birth that reported failures or asked for a human.
    """
    batch = _batch(state)
    out = dict(out or {})
    lc = dict(out.get("loop_counter") or _lc(state))
    lc[LC_DONE] = batch
    ns = out.get("node_state") or {}
    clean = (
        not out.get("compiler_errors")
        and not ns.get("llm_behavior")
        and not ns.get("env_misconfig")
        and (ns.get("test_generation") or {}).get("status") != "failed"
    )
    if clean:
        lc[LC_BORN] = {
            "batch": batch,
            "total_repairs": int(lc.get("total_repairs", 0) or 0),
        }
    else:
        lc.pop(LC_BORN, None)
    out["loop_counter"] = lc
    return out


def acceptance_still_stands(state: dict[str, Any]) -> bool:
    """The unit tier was just born green and no repair has run since, so
    nothing acceptance looked at has changed."""
    if not active(state):
        return False
    lc = _lc(state)
    born = lc.get(LC_BORN)
    if not isinstance(born, dict):
        return False
    if not _same_batch(born.get("batch"), _batch(state)):
        return False
    try:
        return int(born.get("total_repairs", -1)) == int(
            lc.get("total_repairs", 0) or 0
        )
    except (TypeError, ValueError):
        return False


def stamp_acceptance(
    state: dict[str, Any], out: dict[str, Any], *, ran: bool,
) -> dict[str, Any]:
    """Record that acceptance has had its say for this batch, and retire a
    birth stamp that has now been used (or overtaken)."""
    out = dict(out or {})
    lc = dict(out.get("loop_counter") or _lc(state))
    batch = _batch(state)
    if batch:
        lc[LC_ACCEPTANCE_SEEN] = batch
    lc.pop(LC_BORN, None)
    out["loop_counter"] = lc
    if not ran:
        logger.info(
            "[unit_birth] Acceptance for batch %d not re-run: the unit "
            "tests were just born green and no repair has touched the code "
            "since.", batch,
        )
    return out


CHARACTERIZATION_PROMPT = """\
## These are characterization tests (read this first)
The source below has ALREADY passed its acceptance tests. Your tests describe
what this code does; they are not a second opinion on what it should do.
- Every expected value must be what THIS code produces. Read it off the
  source — the branch taken, the value returned, the exception raised.
- Where the code does something the rules or the specification do not
  describe, assert what the code does.
- The tests are run the moment you write them. One that fails against this
  code is treated as a wrong test: it is handed back to you once and then
  set aside. It is not treated as a bug in the code.
- Do not write a test for behaviour you cannot see in the source."""


# ---------------------------------------------------------------------------
# Reading a birth
# ---------------------------------------------------------------------------

_SUMMARY_ROW = re.compile(r"^(?P<kind>FAILED|ERROR)\s+"
                          r"(?P<nodeid>[^\[\s]+(?:\[.*?\](?=\s+-\s|$))?)")
_SECTION_START = re.compile(r"^=+ (FAILURES|ERRORS) =+$")
_SECTION_ANY = re.compile(r"^=+ .+ =+$")
_CAPTURED = re.compile(r"^-{3,} Captured .* -{3,}$")
_FRAME = re.compile(
    r"^(?P<path>[^\s:][^:\n]*?\.py):(?P<line>\d+):[ ]?(?P<tail>.*)$"
)
_BARE_TYPE = re.compile(r"^[A-Za-z_][\w.]*$")
_E_LINE = re.compile(r"^E\s+(?P<text>.*)$")
_E_TYPED = re.compile(r"^(?P<type>[A-Za-z_][\w.]*)(?::\s|$)")
_NON_USER_FRAGMENTS = (
    "site-packages", "dist-packages", "/lib/python", "<frozen", "<string>",
)
_TITLE_PREFIXES = (
    "ERROR at setup of ", "ERROR at teardown of ", "ERROR collecting ",
)


@dataclass(frozen=True)
class BirthFailure:
    """One test that failed, and what its failure shows."""

    nodeid: str
    file: str
    function: str
    exc_type: str = ""
    #: Innermost frame that is workspace code (test or production).
    frame_file: str = ""
    message: str = ""
    crash: bool = False
    crash_reason: str = ""


def _split_nodeid(nodeid: str) -> tuple[str, str, str]:
    """``(file, function, title)``. ``title`` is how pytest heads the
    failure block: classes joined with dots, the parametrisation kept."""
    name, bracket, params = nodeid.partition("[")
    parts = name.split("::")
    file = parts[0]
    if len(parts) < 2:
        return file, "", ""
    title = ".".join(parts[1:]) + bracket + params
    function = parts[-1].strip()
    return file, function, title


def _blocks(raw_output: str) -> list[tuple[str, list[str]]]:
    """``(title, lines)`` for every failure block in the LAST report."""
    blocks: list[tuple[str, list[str]]] = []
    in_section = False
    current: Optional[tuple[str, list[str]]] = None
    for line in (raw_output or "").splitlines():
        stripped = line.rstrip()
        if _SECTION_START.match(stripped):
            in_section = True
            if current is not None:
                blocks.append(current)
                current = None
            continue
        if not in_section:
            # A later pytest run in the same log starts a fresh report.
            if stripped.startswith("=") and "test session starts" in stripped:
                blocks, current = [], None
            continue
        if _SECTION_ANY.match(stripped):
            in_section = False
            if current is not None:
                blocks.append(current)
                current = None
            continue
        title = pytest_block_title(stripped)
        if title:
            if current is not None:
                blocks.append(current)
            for prefix in _TITLE_PREFIXES:
                if title.startswith(prefix):
                    title = title[len(prefix):]
                    break
            current = (title.strip(), [])
            continue
        if current is not None:
            current[1].append(stripped)
    if current is not None:
        blocks.append(current)
    return blocks


def _is_user_path(path: str) -> bool:
    return not any(frag in path for frag in _NON_USER_FRAGMENTS)


def _read_block(
    lines: list[str], workspace: str, is_test_path: Callable[[str], bool],
) -> tuple[str, str, str, bool, str]:
    """``(exc_type, innermost_user_frame, message, crash, crash_reason)``."""
    exc_type = ""
    frame_file = ""
    e_lines: list[str] = []
    for line in lines:
        if _CAPTURED.match(line):
            # Captured output can contain anything, including lines that
            # look like frames. The traceback is above it.
            break
        e = _E_LINE.match(line)
        if e:
            e_lines.append(e.group("text").strip())
            continue
        frame = _FRAME.match(line)
        if not frame:
            continue
        path = _rel(frame.group("path"), workspace)
        tail = frame.group("tail").strip()
        if _is_user_path(path):
            frame_file = path
        if tail and _BARE_TYPE.match(tail) and not tail.startswith("in "):
            exc_type = tail
    if not exc_type:
        # --tb=short has no terminal "file:line: Type" line.
        for text in e_lines:
            typed = _E_TYPED.match(text)
            if typed and typed.group("type") not in ("assert", "where", "and"):
                exc_type = typed.group("type")
                break
        else:
            if any(t.startswith("assert") for t in e_lines):
                exc_type = "AssertionError"
    message = " ".join(t for t in e_lines if t)[:600]
    short_type = exc_type.rsplit(".", 1)[-1]

    if frame_file and not is_test_path(frame_file) \
            and short_type in CRASH_EXCEPTIONS:
        return exc_type, frame_file, message, True, (
            f"{short_type} raised from production code ({frame_file})"
        )
    if any(_SERVER_ERROR_RE.search(t) for t in e_lines):
        return exc_type, frame_file, message, True, (
            "the application answered with a server error"
        )
    return exc_type, frame_file, message, False, ""


def _rel(path: str, workspace: str) -> str:
    path = path.replace("\\", "/")
    if workspace and os.path.isabs(path):
        ws = os.path.normpath(workspace)
        norm = os.path.normpath(path)
        if norm.startswith(ws + os.sep):
            return os.path.relpath(norm, ws).replace("\\", "/")
    return path[2:] if path.startswith("./") else path


def parse_failures(
    raw_output: str,
    *,
    workspace: str = "",
    is_test_path: Callable[[str], bool],
) -> tuple[list[BirthFailure], list[str]]:
    """Every failing test in a pytest log, classified. ``(failures,
    obstacles)``.

    The node ids come from the summary rows, which pytest prints one per
    test — the structured diagnostics are deduplicated by file and error
    code and under-report. The evidence comes from the matching failure
    block. An obstacle is a failure with no ``::`` tail: a module that does
    not collect. It cannot be judged test by test.
    """
    nodeids: list[str] = []
    obstacles: list[str] = []
    for line in (raw_output or "").splitlines():
        m = _SUMMARY_ROW.match(line.strip())
        if not m:
            continue
        nodeid = m.group("nodeid")
        if "::" not in nodeid:
            if nodeid.endswith(".py") and nodeid not in obstacles:
                obstacles.append(_rel(nodeid, workspace))
            continue
        if nodeid not in nodeids:
            nodeids.append(nodeid)

    blocks = _blocks(raw_output)
    failures: list[BirthFailure] = []
    used: set[int] = set()
    for nodeid in nodeids:
        file, function, title = _split_nodeid(nodeid)
        file = _rel(file, workspace)
        candidates = [
            i for i, (t, _) in enumerate(blocks)
            if t == title and i not in used
        ]
        chosen: Optional[int] = None
        if len(candidates) == 1:
            chosen = candidates[0]
        elif candidates:
            # Same function name in two files: take the block that
            # mentions this file.
            chosen = next(
                (i for i in candidates
                 if any(file in ln for ln in blocks[i][1])),
                candidates[0],
            )
        if chosen is None:
            # No block (truncated log). No evidence of a crash, so none is
            # claimed.
            failures.append(BirthFailure(nodeid, file, function))
            continue
        used.add(chosen)
        exc, frame, message, crash, why = _read_block(
            blocks[chosen][1], workspace, is_test_path,
        )
        failures.append(BirthFailure(
            nodeid=nodeid, file=file, function=function, exc_type=exc,
            frame_file=frame, message=message, crash=crash, crash_reason=why,
        ))
    return failures, obstacles


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


@dataclass
class BirthOutcome:
    build_result: Any
    token_tracker: Any
    budget: float
    modified: list[str] = field(default_factory=list)
    regenerated: list[str] = field(default_factory=list)
    quarantined: list[str] = field(default_factory=list)
    crashes: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def _output_of(build_result: Any) -> str:
    return (getattr(build_result, "full_output", "")
            or getattr(build_result, "raw_output", "") or "")


def _births(
    build_result: Any, *, workspace: str, born: set[str],
    is_test_path: Callable[[str], bool],
) -> tuple[list[BirthFailure], list[BirthFailure], int, list[str]]:
    """``(suspects, crashes, other_failures, obstacles)`` for one run."""
    failures, obstacles = parse_failures(
        _output_of(build_result), workspace=workspace,
        is_test_path=is_test_path,
    )
    born_failures = [f for f in failures if f.file in born]
    suspects = [f for f in born_failures if not f.crash]
    crashes = [f for f in born_failures if f.crash]
    return suspects, crashes, len(failures) - len(born_failures), obstacles


def _regen_reason(suspects: list[BirthFailure]) -> str:
    shown = "; ".join(
        f"{f.function}: {f.message or f.exc_type or 'failed'}"[:260]
        for f in suspects[:6]
    )
    return (
        "failed at birth. This file characterizes code that has already "
        "passed its acceptance tests, so the code's behaviour is the "
        "reference and these expectations are what is wrong. Rewrite each "
        "failing test to assert what the module actually does, or drop a "
        f"case the module does not support. Failing — {shown}"
    )


def _quarantine(
    workspace: str, suspects: list[BirthFailure],
) -> tuple[list[BirthFailure], list[str]]:
    """Mark each suspect as an expected failure. ``(marked, files)``."""
    from harness import acceptance_gen as ag

    by_file: dict[str, list[BirthFailure]] = {}
    for f in suspects:
        by_file.setdefault(f.file, []).append(f)
    marked: list[BirthFailure] = []
    files: list[str] = []
    for rel, items in by_file.items():
        abs_path = os.path.join(workspace, rel)
        try:
            with open(abs_path, "r", encoding="utf-8") as fh:
                source = fh.read()
        except OSError as exc:
            logger.warning("[unit_birth] cannot read %s: %s", rel, exc)
            continue
        done_here: list[BirthFailure] = []
        seen_functions: set[str] = set()
        for f in items:
            if f.function in seen_functions:
                # A parametrised test: one marker covers every case.
                done_here.append(f)
                continue
            new = ag.quarantine_function(
                source, f.function,
                "failed at birth against the code acceptance left behind: "
                + (f.message or f.exc_type or "no detail")[:160],
            )
            if new:
                source = new
                seen_functions.add(f.function)
                done_here.append(f)
        if not done_here:
            continue
        try:
            with open(abs_path, "w", encoding="utf-8") as fh:
                fh.write(source)
        except OSError as exc:
            logger.warning("[unit_birth] cannot write %s: %s", rel, exc)
            continue
        marked.extend(done_here)
        files.append(rel)
    return marked, files


def _record(state: dict[str, Any], marked: list[BirthFailure]) -> None:
    """A ``defects`` row per quarantined test. Best-effort."""
    if not marked:
        return
    workspace = str(state.get("workspace_path") or "")
    try:
        from harness import story_state
        app = story_state.app_name_for_workspace(workspace)
        conn = story_state.open_story_db(workspace_path=workspace)
    except Exception as exc:  # noqa: BLE001 — the record must not undo the gate
        logger.warning("[unit_birth] could not open the story DB: %s", exc)
        return
    try:
        for f in marked:
            try:
                story_state.record_defect(
                    conn, workspace=app, story_key=None,
                    session_id=str(state.get("session_id") or ""),
                    severity=DEFECT_SEVERITY,
                    summary=(
                        f"{f.nodeid} failed at birth and was set aside as "
                        "an expected failure"
                    )[:500],
                    diagnostic={
                        "nodeid": f.nodeid, "file": f.file,
                        "function": f.function, "exc_type": f.exc_type,
                        "frame_file": f.frame_file,
                        "message": f.message[:300],
                    },
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("[unit_birth] defect for %s skipped: %s",
                             f.nodeid, exc)
        try:
            conn.commit()
        except Exception:  # noqa: BLE001
            pass
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


async def birth_gate(
    *,
    state: dict[str, Any],
    build_result: Any,
    run_tests: Callable[[], Awaitable[Any]],
    workspace: str,
    born_files: list[str],
    authorable_files: list[str],
    loop_counter: dict[str, Any],
    token_tracker: Any,
    budget: float,
    settings: BirthSettings,
    is_test_path: Callable[[str], bool],
    regenerate: Optional[Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]] = None,
    already_regenerated: tuple[str, ...] = (),
) -> Optional[BirthOutcome]:
    """Judge the tests that just failed at birth. ``None`` means "nothing
    for this gate to do" and the caller carries on exactly as before.

    ``born_files`` are the test files written this call; a failure anywhere
    else is not a birth and is left alone. ``authorable_files`` is the
    subset an LLM wrote — a deterministic contract test has no author to go
    back to, so a failing one is quarantined without the second chance.

    Sequence: classify → hand the suspects' files back to the author once →
    run → quarantine what is still a suspect → run. Crashes are never
    touched; they are what the caller routes to repair.
    """
    born = {f for f in born_files if f}
    if not born:
        return None
    suspects, crashes, others, obstacles = _births(
        build_result, workspace=workspace, born=born,
        is_test_path=is_test_path,
    )
    if not suspects:
        return None
    if len(suspects) > settings.max_suspect_tests:
        logger.warning(
            "[unit_birth] %d freshly generated tests failed at birth — "
            "more than test_generation.birth_max_suspect_tests (%d). That "
            "is a broken generation or environment, not a few wrong tests; "
            "standing down.", len(suspects), settings.max_suspect_tests,
        )
        _emit("stood_down", suspects=len(suspects), crashes=len(crashes))
        return None

    first_suspects = len(suspects)
    logger.info(
        "[unit_birth] %d freshly generated test(s) failed at birth "
        "without showing a crash; the tests are the suspects: %s%s",
        len(suspects), ", ".join(f.nodeid for f in suspects[:8]),
        f" — and {len(crashes)} DID expose a crash, left for repair"
        if crashes else "",
    )

    modified: list[str] = []
    regenerated: list[str] = []
    result = build_result

    # --- 1. back to the author, once -----------------------------------
    authorable = {f for f in authorable_files if f}
    skip = set(already_regenerated)
    regen_files: list[str] = []
    for f in suspects:
        if (f.file in authorable and f.file not in skip
                and f.file not in regen_files):
            regen_files.append(f.file)
    regen_files = regen_files[: settings.max_regen_files]
    if regen_files and regenerate is not None:
        for rel in regen_files:
            mine = [f for f in suspects if f.file == rel]
            regen_state = {
                "node_state": {
                    "unsatisfiable_test": rel,
                    "unsatisfiable_test_reason": _regen_reason(mine),
                },
                "workspace_path": workspace,
                "loop_counter": loop_counter,
                "test_regeneration_config":
                    state.get("test_regeneration_config", {}) or {},
                "messages": state.get("messages", []) or [],
                "budget_remaining_usd": budget,
                "token_tracker": token_tracker,
                "modified_files": [],
                # So the author sees WHICH test failed and with what.
                "compiler_errors": [
                    {
                        "file": f.file, "line": 0,
                        "error_code": f.exc_type or "AssertionError",
                        "message": f.message or "failed",
                        "pytest_nodeid": f.nodeid,
                        "semantic_context": "",
                    }
                    for f in mine
                ],
            }
            try:
                out = await regenerate(regen_state)
            except Exception:  # noqa: BLE001 — a regen fault must not sink the build
                logger.warning(
                    "[unit_birth] regeneration raised for %s; it goes "
                    "straight to quarantine.", rel, exc_info=True,
                )
                continue
            token_tracker = out.get("token_tracker", token_tracker)
            budget = float(out.get("budget_remaining_usd", budget))
            loop_counter.update(out.get("loop_counter", {}) or {})
            if out.get("modified_files"):
                regenerated.append(rel)
                for m in out.get("modified_files") or []:
                    if m not in modified:
                        modified.append(m)
        if regenerated:
            result = await run_tests()
            suspects, crashes, others, obstacles = _births(
                result, workspace=workspace, born=born,
                is_test_path=is_test_path,
            )

    # --- 2. set aside what is still a suspect --------------------------
    marked: list[BirthFailure] = []
    if suspects and len(suspects) <= settings.max_suspect_tests:
        marked, files = _quarantine(workspace, suspects)
        for rel in files:
            if rel not in modified:
                modified.append(rel)
        if marked:
            result = await run_tests()
            _record(state, marked)
            _, crashes, others, obstacles = _births(
                result, workspace=workspace, born=born,
                is_test_path=is_test_path,
            )

    if regenerated:
        loop_counter[LC_REGENERATED] = int(
            loop_counter.get(LC_REGENERATED, 0) or 0
        ) + len(regenerated)
    if marked:
        loop_counter[LC_QUARANTINED] = int(
            loop_counter.get(LC_QUARANTINED, 0) or 0
        ) + len(marked)

    summary = {
        "suspects": first_suspects,
        "regenerated_files": list(regenerated),
        "quarantined": [f.nodeid for f in marked],
        "crashes": [f.nodeid for f in crashes],
        "other_failures": others,
        "obstacles": list(obstacles),
        "exit_before": getattr(build_result, "exit_code", None),
        "exit_after": getattr(result, "exit_code", None),
    }
    if marked:
        logger.warning(
            "[unit_birth] SET ASIDE %d unit test(s) that still failed "
            "against the code acceptance left behind after one rewrite: %s. Each "
            "is an expected failure with a defect on record; none goes to "
            "repair.", len(marked), ", ".join(f.nodeid for f in marked[:8]),
        )
    _emit("judged", **summary)
    if not modified:
        return None
    return BirthOutcome(
        build_result=result, token_tracker=token_tracker, budget=budget,
        modified=modified, regenerated=regenerated,
        quarantined=[f.nodeid for f in marked],
        crashes=[f.nodeid for f in crashes], summary=summary,
    )


def _emit(outcome: str, **fields: Any) -> None:
    try:
        from harness.observability import emit_event
        emit_event("unit_birth_gate", outcome=outcome, **fields)
    except Exception:  # noqa: BLE001 — telemetry must not block
        pass
