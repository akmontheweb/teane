"""Run tests inside a repair round (ADR-0010 step 2).

Until this module the model could edit and read, and nothing else. A patch
was a guess that only the next full outer cycle could check, and a dispute
between a test and the code was settled by reading failure text. Both need
an experiment, and nothing in the loop could run one.

``run_tests`` is that experiment. It has two forms, told apart by what else
the model put in the same turn:

* **Observation** — ``run_tests`` on its own. The selectors run against the
  workspace as it is. The model sees the real assertion output for the
  tests it is working on, not a deduplicated diagnostic.
* **Trial** — ``run_tests`` alongside edit calls. The edits are applied in
  place, the selectors run, and every touched file is put back to its
  exact prior bytes. Nothing a trial does survives it.

A trial is applied in place rather than in a copy because the workspace
this was built against (lumina) is not a git repository, so a worktree is
not available, and because an in-place run sees the same paths, the same
installed dependencies and the same sandbox as the compile that will judge
the real patch. The price is that a process killed mid-trial would leave
trial edits on disk. :class:`TrialWorkspace` therefore journals the prior
bytes outside the workspace before it changes anything, and
:func:`recover_interrupted_trial` puts them back.

What a passing trial means is the caller's decision, not this module's.
:func:`run_experiment` reports; ``harness.graph._dispatch_tools_as_dsl``
decides whether a passing trial's edits become the round's answer.

This module does not import :mod:`harness.graph`. The sandbox runner and
the patch applier are passed in.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable, Optional

logger = logging.getLogger("harness.test_experiment")

TOOL_NAME = "run_tests"

# Module defaults. Every one is overridable through the ``repair`` config
# section (see ``GatewayConfig.repair_run_tests_*`` and config_help.md).
DEFAULT_ENABLED = True
DEFAULT_MAX_PER_ROUND = 4
DEFAULT_MAX_SELECTORS = 10
DEFAULT_TIMEOUT_SECONDS = 120
DEFAULT_MAX_OUTPUT_CHARS = 6000
DEFAULT_TRIAL_EDITS = True
DEFAULT_ACCEPT_PASSING_TRIAL = True

#: ``loop_counter`` keys. Counters, plus the latest test-edit trial per test
#: file — bounded by the number of test files, so it needs no cap of its own.
LC_RUNS = "test_experiments_run"
LC_TRIALS_ACCEPTED = "test_experiment_trials_accepted"
LC_TEST_EDIT_TRIALS = "test_edit_trials"

VERDICT_PASSED = "passed"
VERDICT_FAILED = "failed"
VERDICT_NO_TESTS = "no_tests"
VERDICT_TIMEOUT = "timeout"
VERDICT_NOT_RUN = "not_run"


RUN_TESTS_SCHEMA: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": (
        "Run pytest tests in the build sandbox and get the real result back "
        "in this same iteration. Use it to CHECK a fix before you commit to "
        "it, instead of guessing and waiting for the next full build. Two "
        "ways to call it. (1) ON ITS OWN: the tests run against the "
        "workspace as it is now, so you see exactly why a test fails. "
        "(2) IN THE SAME TURN AS YOUR EDIT CALLS: the edits are applied as "
        "a temporary trial, the tests run against them, and the edits are "
        "rolled back. If every selected test passes, the harness keeps "
        "those edits as your answer for this iteration and you are done. "
        "If any test fails, nothing was changed — read the output and try "
        "a different fix. A trial may edit a protected test file to show "
        "what the test should have asserted, but test edits are never "
        "kept. The number of runs per iteration is limited; each result "
        "tells you how many are left."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "tests": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "description": (
                    "pytest selectors, workspace-relative: a node id "
                    "('tests/unit/test_x.py::test_name'), a test file, or "
                    "a directory. Name the failing tests you are working "
                    "on rather than the whole suite."
                ),
            },
        },
        "required": ["tests"],
    },
}

RUN_TESTS_TOOLS: list[dict[str, Any]] = [RUN_TESTS_SCHEMA]


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def _clamp(raw: Any, default: int, floor: int, ceiling: int) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(floor, min(ceiling, value))


@dataclass(frozen=True)
class ExperimentSettings:
    """The ``repair.run_tests_*`` knobs, clamped.

    ``max_per_round == 0`` disables the tool as surely as ``enabled`` does:
    a tool that may never be called is not worth the schema tokens.
    """

    enabled: bool = DEFAULT_ENABLED
    max_per_round: int = DEFAULT_MAX_PER_ROUND
    max_selectors: int = DEFAULT_MAX_SELECTORS
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS
    trial_edits: bool = DEFAULT_TRIAL_EDITS
    accept_passing_trial: bool = DEFAULT_ACCEPT_PASSING_TRIAL

    @property
    def active(self) -> bool:
        return self.enabled and self.max_per_round > 0

    @classmethod
    def from_gateway_config(cls, cfg: Any) -> "ExperimentSettings":
        """Read the promoted ``GatewayConfig`` fields. A missing or
        malformed field falls back to its module default, so a config
        object from before this feature behaves as the defaults do."""

        def _get(name: str, default: Any) -> Any:
            return getattr(cfg, name, default) if cfg is not None else default

        return cls(
            enabled=bool(_get("repair_run_tests_tool", DEFAULT_ENABLED)),
            max_per_round=_clamp(
                _get("repair_run_tests_max_per_round", DEFAULT_MAX_PER_ROUND),
                DEFAULT_MAX_PER_ROUND, 0, 20,
            ),
            max_selectors=_clamp(
                _get("repair_run_tests_max_selectors", DEFAULT_MAX_SELECTORS),
                DEFAULT_MAX_SELECTORS, 1, 50,
            ),
            timeout_seconds=_clamp(
                _get("repair_run_tests_timeout_seconds",
                     DEFAULT_TIMEOUT_SECONDS),
                DEFAULT_TIMEOUT_SECONDS, 10, 1800,
            ),
            max_output_chars=_clamp(
                _get("repair_run_tests_max_output_chars",
                     DEFAULT_MAX_OUTPUT_CHARS),
                DEFAULT_MAX_OUTPUT_CHARS, 500, 40000,
            ),
            trial_edits=bool(
                _get("repair_run_tests_trial_edits", DEFAULT_TRIAL_EDITS)
            ),
            accept_passing_trial=bool(_get(
                "repair_run_tests_accept_passing_trial",
                DEFAULT_ACCEPT_PASSING_TRIAL,
            )),
        )


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------

_SEGMENT_SPLIT_RE = re.compile(r"&&|\|\||;")

#: Flags appended after the build command's own. ``-rA`` gives one summary
#: line per test, which is what :func:`parse_outcomes` reads. ``--tb=short``
#: overrides a build command's ``--tb=long``: the model needs the assertion,
#: not forty lines of frames. The cache provider is off so an experiment
#: never changes what ``--lf``-style state a later run would see.
_EXPERIMENT_FLAGS = "-rA --tb=short -p no:cacheprovider"


def _pytest_segment_is_last(build_command: str) -> bool:
    """True when the final shell segment is the pytest invocation.

    Selectors are appended to the end of the chain. If anything follows
    pytest (``pytest && npm test``) they would land on that later command
    instead, so the tool is unavailable for such a build.
    """
    segments = [s for s in _SEGMENT_SPLIT_RE.split(build_command or "")
                if s.strip()]
    return bool(segments) and "pytest" in segments[-1]


def selector_command(
    build_command: str,
    selectors: list[str],
    *,
    has_positional_args: Callable[[str], bool],
) -> Optional[str]:
    """The build command re-scoped to ``selectors``, or ``None``.

    Reuses the build command so the experiment gets the same environment
    setup — venv, installs, timeouts — as the compile that will judge the
    real patch. ``None`` when that cannot be done faithfully: not a pytest
    build, pytest is not the last step, or the command already names paths
    (pytest treats positional arguments as a union, so appended selectors
    would widen the run instead of narrowing it).
    """
    if not selectors or "pytest" not in (build_command or ""):
        return None
    if not _pytest_segment_is_last(build_command):
        return None
    if has_positional_args(build_command):
        return None
    quoted = " ".join(shlex.quote(s) for s in selectors)
    return f"{build_command} {_EXPERIMENT_FLAGS} {quoted}"


def available(
    build_command: str, *, has_positional_args: Callable[[str], bool],
) -> bool:
    """Whether ``run_tests`` can run at all for this build command."""
    return selector_command(
        build_command, ["x"], has_positional_args=has_positional_args,
    ) is not None


def validate_selectors(
    raw: Any, workspace: str, max_selectors: int,
) -> tuple[list[str], str]:
    """Normalise the model's ``tests`` argument. ``(selectors, error)``.

    A selector is a workspace-relative path with an optional ``::`` tail.
    Anything that could be read as a pytest option is refused: the list is
    appended to a shell command, and although every item is quoted, a
    leading ``-`` would still reach pytest as a flag.
    """
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)) or not raw:
        return [], (
            "run_tests needs `tests`: a non-empty list of pytest "
            "selectors, e.g. [\"tests/unit/test_x.py::test_name\"]."
        )
    ws = os.path.realpath(workspace)
    out: list[str] = []
    for item in raw:
        sel = str(item or "").strip().strip("`'\"")
        if not sel:
            continue
        path_part = sel.split("::", 1)[0]
        if os.path.isabs(path_part):
            norm = os.path.normpath(path_part)
            if norm != ws and not norm.startswith(ws + os.sep):
                real = os.path.realpath(norm)
                if real != ws and not real.startswith(ws + os.sep):
                    return [], f"selector outside the workspace: {sel!r}."
                norm = real
            rel = os.path.relpath(norm, ws)
            sel = rel + sel[len(path_part):]
            path_part = rel
        if sel.startswith("-"):
            return [], (
                f"selector {sel!r} looks like an option. Pass test paths "
                "or node ids only."
            )
        if any(ch in sel for ch in "\n\r\0"):
            return [], f"selector {sel!r} contains a control character."
        parts = path_part.replace("\\", "/").split("/")
        if ".." in parts:
            return [], f"selector outside the workspace: {sel!r}."
        if sel not in out:
            out.append(sel)
    if not out:
        return [], "run_tests was given no usable selector."
    if len(out) > max_selectors:
        return [], (
            f"run_tests accepts at most {max_selectors} selectors per call "
            f"(got {len(out)}). Name the tests you are working on, or pass "
            "the file or directory that contains them."
        )
    return out, ""


# ---------------------------------------------------------------------------
# Trial workspace — apply in place, put back exactly
# ---------------------------------------------------------------------------


def _journal_dir() -> str:
    return os.environ.get("TEANE_TRIAL_JOURNAL_DIR") or os.path.join(
        os.path.expanduser("~"), ".harness", "trials",
    )


def _journal_path(workspace: str, journal_dir: Optional[str] = None) -> str:
    key = hashlib.sha256(
        os.path.realpath(workspace).encode("utf-8")
    ).hexdigest()[:24]
    return os.path.join(journal_dir or _journal_dir(), f"{key}.json")


def _workspace_relative(path: str, workspace: str) -> str:
    """``path`` relative to the workspace when it is an absolute path that
    resolves inside it; otherwise unchanged."""
    if not path or not os.path.isabs(path):
        return path
    ws = os.path.realpath(workspace)
    real = os.path.realpath(path)
    if real == ws or not real.startswith(ws + os.sep):
        return path
    return os.path.relpath(real, ws)


def _inside(workspace_real: str, abs_path: str) -> bool:
    real = os.path.realpath(abs_path)
    return real == workspace_real or real.startswith(workspace_real + os.sep)


def _restore_files(
    workspace: str,
    files: dict[str, Optional[bytes]],
    created_dirs: list[str],
) -> list[str]:
    """Write ``files`` back; remove the ones that did not exist. Returns the
    paths that could NOT be restored."""
    failed: list[str] = []
    for rel, data in files.items():
        abs_path = os.path.join(workspace, rel)
        try:
            if data is None:
                if os.path.lexists(abs_path):
                    os.remove(abs_path)
                continue
            os.makedirs(os.path.dirname(abs_path) or workspace, exist_ok=True)
            current: Optional[bytes] = None
            if os.path.isfile(abs_path):
                with open(abs_path, "rb") as fh:
                    current = fh.read()
            if current != data:
                with open(abs_path, "wb") as fh:
                    fh.write(data)
        except OSError as exc:
            logger.error(
                "[test_experiment] could not restore %s after a trial: %s",
                rel, exc,
            )
            failed.append(rel)
    # Deepest first, so a chain of directories the trial created unwinds.
    for rel_dir in sorted(created_dirs, key=len, reverse=True):
        try:
            os.rmdir(os.path.join(workspace, rel_dir))
        except OSError:
            pass  # not empty (the test run wrote into it) or already gone
    return failed


class TrialWorkspace:
    """Snapshot a set of files, and put them back.

    Use as a context manager around the apply-and-run. The snapshot is also
    written to a journal outside the workspace before anything changes, so
    a process killed inside the ``with`` block can be recovered by
    :func:`recover_interrupted_trial`.
    """

    def __init__(
        self,
        workspace: str,
        rel_paths: Iterable[str],
        *,
        journal_dir: Optional[str] = None,
    ) -> None:
        self.workspace = workspace
        self._ws_real = os.path.realpath(workspace)
        self._journal = _journal_path(workspace, journal_dir)
        self.files: dict[str, Optional[bytes]] = {}
        self.created_dirs: list[str] = []
        self.skipped: list[str] = []
        self.unrestored: list[str] = []
        for rel in rel_paths:
            rel = str(rel or "").strip()
            if not rel or rel in self.files:
                continue
            abs_path = os.path.join(workspace, rel)
            if os.path.isabs(rel) or not _inside(self._ws_real, abs_path):
                # The patcher refuses these too. Never snapshot — and so
                # never "restore" — a path outside the workspace.
                self.skipped.append(rel)
                continue
            self.files[rel] = None

    def __enter__(self) -> "TrialWorkspace":
        for rel in list(self.files):
            abs_path = os.path.join(self.workspace, rel)
            if os.path.isfile(abs_path):
                with open(abs_path, "rb") as fh:
                    self.files[rel] = fh.read()
            else:
                self.files[rel] = None
                # Directories the trial will have to create for this file.
                parent = os.path.dirname(rel)
                while parent and not os.path.isdir(
                    os.path.join(self.workspace, parent)
                ):
                    if parent not in self.created_dirs:
                        self.created_dirs.append(parent)
                    parent = os.path.dirname(parent)
        self._write_journal()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.restore()

    def _write_journal(self) -> None:
        payload = {
            "workspace": self._ws_real,
            "files": {
                rel: (None if data is None
                      else base64.b64encode(data).decode("ascii"))
                for rel, data in self.files.items()
            },
            "created_dirs": list(self.created_dirs),
        }
        os.makedirs(os.path.dirname(self._journal), exist_ok=True)
        tmp = self._journal + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, self._journal)

    def restore(self) -> None:
        self.unrestored = _restore_files(
            self.workspace, self.files, self.created_dirs,
        )
        if self.unrestored:
            # Keep the journal: it is the only copy of the prior bytes.
            return
        try:
            os.remove(self._journal)
        except OSError:
            pass


def recover_interrupted_trial(
    workspace: str, *, journal_dir: Optional[str] = None,
) -> list[str]:
    """Undo a trial that a dead process left applied. Returns the restored
    paths (empty when there was nothing to recover).

    Cheap when there is no journal — one ``stat``. Called before every
    experiment and at the top of ``compiler_node``, so no verdict is ever
    taken on a workspace that still carries trial edits.
    """
    path = _journal_path(workspace, journal_dir)
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        raw_files = payload.get("files") or {}
        files: dict[str, Optional[bytes]] = {
            str(rel): (None if data is None else base64.b64decode(data))
            for rel, data in raw_files.items()
        }
        created = [str(d) for d in (payload.get("created_dirs") or [])]
    except (OSError, ValueError, TypeError) as exc:
        logger.error(
            "[test_experiment] trial journal %s is unreadable (%s); "
            "leaving it in place.", path, exc,
        )
        return []
    ws_real = os.path.realpath(workspace)
    files = {
        rel: data for rel, data in files.items()
        if not os.path.isabs(rel)
        and _inside(ws_real, os.path.join(workspace, rel))
    }
    failed = _restore_files(workspace, files, created)
    restored = sorted(rel for rel in files if rel not in failed)
    logger.warning(
        "[test_experiment] An earlier process stopped in the middle of a "
        "run_tests trial. Restored %d file(s) to their pre-trial bytes: %s",
        len(restored), ", ".join(restored) or "(none)",
    )
    if not failed:
        try:
            os.remove(path)
        except OSError:
            pass
    try:
        from harness.observability import emit_event
        emit_event(
            "test_experiment_trial_recovered",
            restored=restored, unrestored=failed,
        )
    except Exception:  # noqa: BLE001 — telemetry must not block
        pass
    return restored


# ---------------------------------------------------------------------------
# Reading the run
# ---------------------------------------------------------------------------

_SUMMARY_LINE_RE = re.compile(
    r"^(?P<status>PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)\s+"
    r"(?P<rest>.+)$"
)
_SKIP_LOCATION_RE = re.compile(r"^\[\d+\]\s+(?P<loc>\S+?):\d+:")
_REPORT_START_RE = re.compile(r"^=+ (FAILURES|ERRORS) =+$", re.MULTILINE)
_SUMMARY_START_RE = re.compile(
    r"^=+ short test summary info =+$", re.MULTILINE,
)
_FINAL_LINE_RE = re.compile(
    r"^=+ .*(passed|failed|error|skipped|xfailed|xpassed|no tests ran|"
    r"deselected).* =+$",
    re.MULTILINE,
)


def parse_outcomes(raw_output: str) -> dict[str, str]:
    """``{nodeid: STATUS}`` from pytest's ``-rA`` summary lines.

    A collection error is reported by pytest as ``ERROR <file>`` with no
    ``::`` tail; it is kept under the file path, because "this module does
    not import" is exactly the kind of fact an experiment exists to show.
    """
    out: dict[str, str] = {}
    for line in (raw_output or "").splitlines():
        m = _SUMMARY_LINE_RE.match(line.strip())
        if not m:
            continue
        status, rest = m.group("status"), m.group("rest").strip()
        if status == "SKIPPED":
            loc = _SKIP_LOCATION_RE.match(rest)
            nodeid = loc.group("loc") if loc else rest.split(" ", 1)[0]
        else:
            nodeid = rest.split(" - ", 1)[0].split(" ", 1)[0]
        if not nodeid or nodeid in out:
            continue
        if status == "FAILED" and "[XPASS(strict)]" in rest:
            status = "XPASS"
        out[nodeid] = status
    return out


def _failure_report(raw_output: str) -> str:
    """The FAILURES/ERRORS detail of the LAST pytest report in the log.

    ERRORS precedes FAILURES inside one report, so the section starts at
    the earliest header that follows the previous report's closing line.
    """
    text = raw_output or ""
    starts = [m.start() for m in _REPORT_START_RE.finditer(text)]
    if not starts:
        return ""
    finals = [m.end() for m in _FINAL_LINE_RE.finditer(text)]
    floor = finals[-2] if len(finals) >= 2 else 0
    in_last = [s for s in starts if s >= floor] or [starts[-1]]
    return text[in_last[0]:]


def _bounded(text: str, limit: int) -> str:
    """Keep the head and the tail. The head names the failing assertion;
    the tail carries the summary lines."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    dropped = len(text) - head - tail
    return (
        text[:head].rstrip()
        + f"\n… [{dropped} characters omitted] …\n"
        + text[-tail:].lstrip()
    )


# ---------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------


@dataclass
class TestRun:
    """What the sandbox returned for one command."""

    __test__ = False  # not a pytest class despite the name

    exit_code: int
    output: str
    timed_out: bool = False
    elapsed_seconds: float = 0.0


#: ``await runner(command, timeout_seconds) -> TestRun``
Runner = Callable[[str, int], Awaitable[TestRun]]

#: ``await applier(blocks) -> list[PatchResult-like]``. Applies in place.
Applier = Callable[[list[Any]], Awaitable[list[Any]]]


@dataclass
class Experiment:
    """One ``run_tests`` call and what it showed."""

    selectors: list[str] = field(default_factory=list)
    verdict: str = VERDICT_NOT_RUN
    exit_code: Optional[int] = None
    outcomes: dict[str, str] = field(default_factory=dict)
    #: Files the trial edited successfully. Empty for an observation.
    trial_files: list[str] = field(default_factory=list)
    #: The subset of ``trial_files`` that are tests.
    trial_test_files: list[str] = field(default_factory=list)
    #: ``"<file>: <reason>"`` for each trial edit the patcher refused.
    apply_errors: list[str] = field(default_factory=list)
    #: Edit calls were present in the turn (whether or not they applied).
    had_edits: bool = False
    #: The sandbox was actually asked to run. A call refused for its
    #: selectors costs a tool turn but none of the round's run budget.
    spent: bool = False
    #: The caller kept this trial's edits as the round's answer.
    accepted: bool = False
    elapsed_seconds: float = 0.0
    #: The model-facing result.
    text: str = ""
    #: Set when the call could not run at all (bad selectors, no command).
    error: str = ""

    @property
    def is_trial(self) -> bool:
        return self.had_edits

    @property
    def passed(self) -> list[str]:
        return sorted(n for n, s in self.outcomes.items()
                      if s in ("PASSED", "XPASS"))

    @property
    def failed(self) -> list[str]:
        return sorted(n for n, s in self.outcomes.items()
                      if s in ("FAILED", "ERROR"))

    @property
    def all_passed(self) -> bool:
        """Every selected test ran and passed. The exit code is the
        authority; the parsed outcomes guard against a zero exit that ran
        nothing."""
        return (
            self.verdict == VERDICT_PASSED
            and self.exit_code == 0
            and bool(self.passed)
            and not self.failed
        )

    @property
    def acceptable(self) -> bool:
        """A trial whose edits may stand as the round's answer: every edit
        applied, every selected test passed, and no test file was edited.

        A trial that edits a test proves something about the test. It
        cannot be a fix, because the tamper guard would strip the test
        edit from the real patch and the remainder was never run alone.
        """
        return (
            self.is_trial
            and self.all_passed
            and bool(self.trial_files)
            and not self.apply_errors
            and not self.trial_test_files
        )

    def summary(self) -> dict[str, Any]:
        """Compact, JSON-safe record for events and ``loop_counter``."""
        return {
            "selectors": list(self.selectors),
            "verdict": self.verdict,
            "exit_code": self.exit_code,
            "passed": len(self.passed),
            "failed": len(self.failed),
            "trial": self.is_trial,
            "trial_files": list(self.trial_files),
            "trial_test_files": list(self.trial_test_files),
            "apply_errors": len(self.apply_errors),
            "accepted": self.accepted,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
        }


def _verdict(run: TestRun, outcomes: dict[str, str]) -> str:
    if run.timed_out:
        return VERDICT_TIMEOUT
    failed = any(s in ("FAILED", "ERROR") for s in outcomes.values())
    passed = any(s in ("PASSED", "XPASS") for s in outcomes.values())
    if run.exit_code == 0 and passed and not failed:
        return VERDICT_PASSED
    # pytest: 4 = usage error (a selector names nothing), 5 = no tests
    # collected. Neither is a verdict on any test.
    if run.exit_code in (4, 5) or (not outcomes and run.exit_code == 0):
        return VERDICT_NO_TESTS
    return VERDICT_FAILED


def _render(
    exp: Experiment, run: Optional[TestRun], *,
    settings: ExperimentSettings, runs_left: int,
) -> str:
    max_output_chars = settings.max_output_chars
    lines: list[str] = []
    counts = (
        f"{len(exp.passed)} passed, {len(exp.failed)} failed"
        f" (exit {exp.exit_code})"
    )
    if exp.verdict == VERDICT_TIMEOUT:
        head = "run_tests: TIMED OUT before pytest finished."
    elif exp.verdict == VERDICT_NO_TESTS:
        head = (
            "run_tests: NO TESTS RAN — a selector names nothing pytest "
            f"could collect (exit {exp.exit_code}). Check the path and the "
            "test name."
        )
    elif exp.verdict == VERDICT_PASSED:
        head = f"run_tests: PASSED — {counts}."
    else:
        head = f"run_tests: FAILED — {counts}."
    lines.append(head)

    if exp.is_trial:
        if exp.trial_files:
            lines.append(
                "Ran against your TRIAL edits to: "
                + ", ".join(exp.trial_files) + "."
            )
        else:
            lines.append(
                "None of your edits could be applied, so the tests ran "
                "against the workspace UNCHANGED."
            )
        for err in exp.apply_errors:
            lines.append(f"  edit refused — {err}")
    else:
        lines.append("Ran against the workspace as it is now (no edits).")

    for nodeid in exp.failed:
        lines.append(f"  {exp.outcomes[nodeid]} {nodeid}")
    for nodeid in exp.passed:
        lines.append(f"  {exp.outcomes[nodeid]} {nodeid}")
    other = sorted(n for n in exp.outcomes
                   if n not in exp.failed and n not in exp.passed)
    for nodeid in other:
        lines.append(f"  {exp.outcomes[nodeid]} {nodeid}")

    if run is not None and exp.verdict != VERDICT_PASSED:
        report = _failure_report(run.output)
        if not report:
            # No FAILURES block: a usage error, an install failure, a
            # timeout. The tail of the log is where the reason is.
            report = (run.output or "").strip()[-max_output_chars:]
        if report.strip():
            lines.append("")
            lines.append(_bounded(report.strip(), max_output_chars))

    lines.append("")
    if exp.is_trial:
        if exp.acceptable and settings.accept_passing_trial:
            lines.append(
                "Every selected test passed with these edits. They are "
                "kept as your answer for this iteration."
            )
        elif exp.acceptable:
            lines.append(
                "Every selected test passed with these edits. They were "
                "rolled back: emit the SAME edits again, WITHOUT "
                "run_tests, to commit them."
            )
        elif exp.all_passed and exp.trial_test_files:
            lines.append(
                "The trial edited test file(s) "
                + ", ".join(exp.trial_test_files)
                + ". Test edits are never kept, and everything was rolled "
                "back. If this run shows the test's expectation is wrong "
                "rather than the code, report it with "
                "`declare_unsatisfiable_test` when the harness offers that "
                "for the file. Otherwise fix the production code."
            )
        else:
            lines.append(
                "All trial edits were rolled back; the workspace is "
                "unchanged. Try a different fix."
            )
    if runs_left > 0:
        lines.append(
            f"{runs_left} test run(s) left this iteration. When you are "
            "confident, emit your edits WITHOUT run_tests to commit them."
        )
    else:
        lines.append(
            "No test runs left this iteration. Emit your best edits now, "
            "WITHOUT run_tests; the full build will check them."
        )
    return "\n".join(lines)


async def run_experiment(
    call: dict[str, Any],
    *,
    workspace: str,
    build_command: str,
    settings: ExperimentSettings,
    runner: Runner,
    has_positional_args: Callable[[str], bool],
    runs_left_after: int = 0,
    trial_blocks: Optional[list[Any]] = None,
    applier: Optional[Applier] = None,
    is_test_path: Optional[Callable[[str], bool]] = None,
    journal_dir: Optional[str] = None,
) -> Experiment:
    """Execute one ``run_tests`` call. Never raises.

    ``trial_blocks`` are the patch blocks from the same turn; when present
    (and trials are enabled) they are applied through ``applier``, the
    selectors run, and every file they name is restored. The restore is in
    a ``finally``: a runner fault, a cancelled task or a patcher exception
    cannot leave a trial edit behind.
    """
    args = call.get("input")
    if not isinstance(args, dict):
        args = {}
    exp = Experiment(had_edits=bool(trial_blocks))

    selectors, err = validate_selectors(
        args.get("tests"), workspace, settings.max_selectors,
    )
    if err:
        exp.error = err
        exp.text = f"Error: {err}"
        return exp
    exp.selectors = selectors
    command = selector_command(
        build_command, selectors, has_positional_args=has_positional_args,
    )
    if command is None:
        exp.error = "unavailable for this build command"
        exp.text = (
            "Error: run_tests is unavailable — the build command is not a "
            "pytest run that selectors can be appended to. Emit your edits "
            "without it."
        )
        return exp

    # Never start from a workspace an earlier, killed trial left dirty.
    try:
        recover_interrupted_trial(workspace, journal_dir=journal_dir)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[test_experiment] trial recovery failed: %s", exc)

    blocks = list(trial_blocks or [])
    if blocks and not (settings.trial_edits and applier is not None):
        exp.text = (
            "Error: trial edits are switched off, so run_tests cannot be "
            "combined with edit calls. Call run_tests on its own to see "
            "the current result, or emit your edits without it."
        )
        exp.error = "trial edits disabled"
        return exp

    run: Optional[TestRun] = None
    exp.spent = True
    try:
        if blocks:
            touched: list[str] = []
            for b in blocks:
                for attr in ("file", "dest"):
                    rel = _workspace_relative(
                        str(getattr(b, attr, "") or "").strip(), workspace,
                    )
                    if not rel:
                        continue
                    # In place, as the patcher itself does: the snapshot
                    # and the write must agree on the spelling, or an
                    # absolute path would be written and never restored.
                    setattr(b, attr, rel)
                    if rel not in touched:
                        touched.append(rel)
            with TrialWorkspace(
                workspace, touched, journal_dir=journal_dir,
            ) as trial:
                assert applier is not None
                results = await applier(blocks)
                for r in results or []:
                    rel = str(getattr(r, "file", "") or "")
                    if getattr(r, "success", False):
                        if rel and rel not in exp.trial_files:
                            exp.trial_files.append(rel)
                    else:
                        reason = " ".join(
                            str(getattr(r, "error", "") or "refused").split()
                        )
                        exp.apply_errors.append(f"{rel}: {reason[:300]}")
                if is_test_path is not None:
                    exp.trial_test_files = [
                        f for f in exp.trial_files if is_test_path(f)
                    ]
                run = await runner(command, settings.timeout_seconds)
            if trial.unrestored:
                logger.error(
                    "[test_experiment] trial restore incomplete: %s",
                    ", ".join(trial.unrestored),
                )
        else:
            run = await runner(command, settings.timeout_seconds)
    except Exception as exc:  # noqa: BLE001 — a tool must never break the loop
        logger.warning("[test_experiment] run failed: %s", exc)
        exp.error = f"{type(exc).__name__}: {exc}"
        exp.text = (
            f"Error: run_tests could not run ({type(exc).__name__}: "
            f"{str(exc)[:200]}). Nothing was changed. Emit your edits "
            "without it."
        )
        _emit(exp)
        return exp

    exp.exit_code = run.exit_code
    exp.elapsed_seconds = run.elapsed_seconds
    exp.outcomes = parse_outcomes(run.output)
    exp.verdict = _verdict(run, exp.outcomes)
    exp.text = _render(
        exp, run, settings=settings, runs_left=runs_left_after,
    )
    _emit(exp)
    return exp


def _emit(exp: Experiment) -> None:
    try:
        from harness.observability import emit_event
        emit_event("test_experiment", error=exp.error, **exp.summary())
    except Exception:  # noqa: BLE001 — telemetry must not block
        pass


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


def prior_runs_note(log: list[Experiment]) -> str:
    """Remind the model of the runs it already made this iteration.

    A repair iteration can dispatch more than once — a ``read_file`` ends
    the tool turn and the read cycle starts a fresh one — and the tool
    transcript does not travel between them. Without this note the model
    would lose every result it had paid for the moment it read a file.
    """
    ran = [e for e in log if e.text and not e.error]
    if not ran:
        return ""
    parts = [
        "[Test runs you already made this iteration — do not repeat them]"
    ]
    for i, e in enumerate(ran, 1):
        parts.append(f"--- run {i}: {' '.join(e.selectors)} ---")
        parts.append(e.text)
    return "\n".join(parts)


def record(loop_counter: dict[str, Any], log: list[Experiment]) -> None:
    """Fold a round's experiments into ``loop_counter``.

    Keeps counters, and for each test file the latest trial that edited it:
    whether the selected tests passed with the test changed and production
    left alone. That is the experiment that bears on whether a test is
    wrong, so it is the one a later declaration can cite.
    """
    ran = [e for e in log if not e.error]
    if not ran:
        return
    loop_counter[LC_RUNS] = int(loop_counter.get(LC_RUNS, 0) or 0) + len(ran)
    trials = loop_counter.get(LC_TEST_EDIT_TRIALS)
    if not isinstance(trials, dict):
        trials = {}
    for e in ran:
        if not e.trial_test_files:
            continue
        production = [f for f in e.trial_files
                      if f not in e.trial_test_files]
        for test_file in e.trial_test_files:
            trials[test_file] = {
                "passed": e.all_passed,
                "production_unchanged": not production,
                "nodeids": e.passed[:20] if e.all_passed else e.failed[:20],
            }
    if trials:
        loop_counter[LC_TEST_EDIT_TRIALS] = trials


def note_accepted(loop_counter: dict[str, Any]) -> None:
    loop_counter[LC_TRIALS_ACCEPTED] = int(
        loop_counter.get(LC_TRIALS_ACCEPTED, 0) or 0
    ) + 1


def declaration_evidence(
    loop_counter: dict[str, Any], test_file: str,
) -> str:
    """One sentence of experimental backing for a declaration about
    ``test_file``, or ``""``.

    Only one experiment qualifies: the test was edited, production was not,
    and the selected tests then passed. It shows the code is coherent with
    a different expectation. It does not by itself show which expectation
    the specification wants — that stays the regenerator's question.
    """
    trials = loop_counter.get(LC_TEST_EDIT_TRIALS)
    if not isinstance(trials, dict):
        return ""
    entry = trials.get(test_file)
    if not isinstance(entry, dict):
        return ""
    if not (entry.get("passed") and entry.get("production_unchanged")):
        return ""
    nodeids = [str(n) for n in (entry.get("nodeids") or [])][:5]
    named = f" ({', '.join(nodeids)})" if nodeids else ""
    return (
        "experiment: with only the test edited and production code "
        f"unchanged, the selected tests passed{named}"
    )
