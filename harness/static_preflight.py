"""Cheap static checks over the generated workspace, before the sandbox runs.

The harness has been finding statically-visible defects by dynamic means.
lumina-run8-20260916-2043 is the worked example: ``server/tests/test_employee.py``
was generated complete and well-formed -- 44 lines, docstring, closing
assertion -- calling ``pytest.raises`` while importing only ``Employee``.
Finding that cost a Docker build, a reflection round, three 32,768-token
regenerations (~$0.088), three ``persistent_build_failure`` auto-resumes,
and the run. Ruff reports it in milliseconds.

This module runs the checks that need no container, no install step and no
test execution, and emits ``compiler_errors``-shaped diagnostics so findings
flow into the existing repair loop exactly like ``PROD_IMPORT_SMOKE`` or
``ROUTE_UNRESOLVED`` do.

Design constraints, inherited from :mod:`harness.route_check`:

  * **False-negative-biased.** Only high-confidence findings are emitted. A
    false diagnostic poisons the repair loop -- it sends the model to edit a
    file that is correct -- which is strictly worse than missing a real one
    that the build would have caught anyway. Every heuristic that could not
    be made precise was left out rather than shipped noisy.
  * **Never fatal.** Any internal failure returns no diagnostics. A broken
    checker must not be able to block a build.

Deliberately NOT checked here: date-dependent tests without clock control.
Detecting those reliably needs to distinguish "asserts on a hardcoded date"
from "uses a date incidentally", and the heuristic version would reject good
tests. It stays a known gap rather than a noisy check.
"""

from __future__ import annotations

import ast
import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Directories that never contain first-party source worth checking.
_SKIP_DIRS = {
    ".git", ".teane", ".harness", "__pycache__", ".pytest_cache",
    ".hypothesis", "node_modules", ".venv", "venv", "dist", "build",
    ".mypy_cache", ".ruff_cache", "htmlcov", ".tox",
}

# Names that look undefined to a static checker but are injected at runtime. A
# file using any of these is not judged at all: a false positive here rolls back
# a good edit, which is worse than missing a bad one.
_DYNAMIC_NAME_MARKERS = (
    "globals()", "locals()", "exec(", "eval(",
    "import *", "# noqa: F821", "# type: ignore",
)

_F821_RE = re.compile(r"^(?P<path>.+?):(?P<line>\d+):(?P<col>\d+):\s+F821\s+"
                      r"Undefined name `(?P<name>[^`]+)`")


def _python_files(workspace: str) -> list[str]:
    """Every first-party ``.py`` file in ``workspace``, workspace-relative."""
    out: list[str] = []
    for root, dirs, files in os.walk(workspace):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for fn in files:
            if fn.endswith(".py"):
                out.append(os.path.relpath(os.path.join(root, fn), workspace))
    return sorted(out)


def _quoted(source: str) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Start and end ``(line, column)`` of every string constant."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    lines = source.splitlines()

    def _at(line: int, byte: int) -> tuple[int, int]:
        text = lines[line - 1] if line <= len(lines) else ""
        return line, len(text.encode("utf-8")[:byte].decode("utf-8", "ignore")) + 1

    return [
        (_at(n.lineno, n.col_offset), _at(n.end_lineno or n.lineno, n.end_col_offset or 0))
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]


def undefined_names(
    workspace: str, rel_paths: list[str], *, timeout: float = 60,
) -> list[tuple[str, int, int, str]]:
    """``(path, line, column, name)`` for each name that is used but not defined.

    A name inside a string is not one: ``Mapped[list["Pet"]]`` is how SQLAlchemy
    names a class of another module, which must not be imported (the import
    would be circular), and nothing evaluates it as the module loads.

    One ruff invocation for the whole set rather than one per file: ruff is
    fast, but process spawn is not, and this runs on every compile. Empty when
    ruff cannot be run.
    """
    sources: dict[str, str] = {}
    for rel in rel_paths:
        try:
            with open(os.path.join(workspace, rel), encoding="utf-8") as fh:
                src = fh.read()
        except (OSError, UnicodeDecodeError):
            continue
        if not any(m in src for m in _DYNAMIC_NAME_MARKERS):
            sources[rel] = src
    if not sources:
        return []
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "ruff", "check",
             "--isolated", "--select", "F821",
             "--output-format", "concise", *sources],
            capture_output=True, text=True, timeout=timeout, cwd=workspace,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("[static-preflight] ruff unavailable (%s); skipping.", exc)
        return []
    hits: list[tuple[str, int, int, str]] = []
    quoted: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {}
    for line in (proc.stdout or "").splitlines():
        m = _F821_RE.match(line.strip())
        if not m:
            continue
        path = m.group("path")
        rel = os.path.relpath(path, workspace) if os.path.isabs(path) else path
        at = int(m.group("line")), int(m.group("col"))
        if rel not in quoted:
            quoted[rel] = _quoted(sources.get(rel, ""))
        if not any(start <= at < end for start, end in quoted[rel]):
            hits.append((rel, *at, m.group("name")))
    return hits


def _undefined_name_diagnostics(
    workspace: str, rel_paths: list[str],
) -> list[dict[str, Any]]:
    """Each undefined name of ``rel_paths`` as a diagnostic."""
    diags: list[dict[str, Any]] = []
    for rel, line, col, name in undefined_names(workspace, rel_paths):
        diags.append({
            "file": rel,
            "line": line,
            "column": col,
            "severity": "error",
            "error_code": "STATIC_UNDEFINED_NAME",
            "message": (
                f"NameError at runtime: `{name}` is used here but never "
                "imported, defined, or received as a parameter. The file "
                "parses, so this is invisible until the line executes."
            ),
            "semantic_context": (
                "Found by static preflight before the build ran. Add the "
                f"missing import for `{name}`, or define it. If `{name}` is "
                "meant to be a pytest fixture, it must be declared as a "
                "parameter of the test function."
            ),
        })
    return diags


def _module_level_assert_diagnostics(
    workspace: str, rels: list[str],
) -> list[dict[str, Any]]:
    """A bare ``assert`` at module scope in production code.

    It runs at IMPORT, so it can only see the state the module has reached
    by that line — and ``python -O`` strips it entirely, so it is not a
    runtime guarantee either. In generated code it appears when a model
    tries to satisfy a test by asserting the same thing in production.

    lumina-run22-20260926-2330 lost most of its run to one:

        router = APIRouter(prefix="/api/birthdays", tags=["birthdays"])

        # Ensure routes are registered as APIRoute instances
        assert len(router.routes) > 0, "Birthday router has no routes"

    placed immediately after the router is created and before any
    ``@router.get`` decorator runs — false by construction, every time. The
    module could not import, so main.py could not import it, the app had no
    routes, and test_main, the acceptance suite and PROD_IMPORT_SMOKE all
    failed at once. The oscillation prover then read the add/remove cycle as
    a conflict between REQUIREMENTS and told the judge "Do NOT name this
    file again" — steering it away from the one file that was broken.

    Only module scope is reported: an assert inside a function is an
    ordinary runtime check and none of the above applies.
    """
    out: list[dict[str, Any]] = []
    for rel in rels:
        base = os.path.basename(rel)
        if (os.sep + "tests" + os.sep) in (os.sep + rel) or \
                base.startswith("test_") or base.endswith("_test.py") or \
                base == "conftest.py":
            continue
        try:
            with open(os.path.join(workspace, rel), "r",
                      encoding="utf-8", errors="replace") as fh:
                tree = ast.parse(fh.read())
        except (OSError, SyntaxError):
            continue
        for node in tree.body:  # module scope only
            if not isinstance(node, ast.Assert):
                continue
            out.append({
                "file": rel,
                "line": getattr(node, "lineno", 0),
                "column": 0,
                "severity": "error",
                "error_code": "MODULE_LEVEL_ASSERT_IN_PRODUCTION",
                "message": (
                    "This module asserts at import time. The assertion can "
                    "only see the state the module has reached by this "
                    "line — anything defined below it, including decorated "
                    "routes and registrations, does not exist yet — and "
                    "`python -O` removes the check entirely, so it is not a "
                    "runtime guarantee either. If it fails, the module "
                    "cannot be imported at all and every consumer fails "
                    "with it, which reads as a missing feature rather than "
                    "a bad line. Delete it: a test asserts behaviour; "
                    "production code implements it."
                ),
                "semantic_context": "Module-scope assert in production code.",
            })
    return out


# ---------------------------------------------------------------------------
# What a finding is allowed to do to a build
# ---------------------------------------------------------------------------
#
# lumina 01a23d2a: one wrong hygiene finding skipped the sandbox on every
# compile. No test ran again, repair was shown nothing but the finding, parking
# had no failing test to park, and the run ended. A static check is allowed
# only as much power as it can be sure of.

#: The named line cannot execute. Worth skipping the sandbox for -- once.
CERTAIN_CODES = frozenset({
    "STATIC_UNDEFINED_NAME", "MODULE_LEVEL_ASSERT_IN_PRODUCTION",
})

#: Observations about a TEST's quality. The code runs; never fails a build.
ADVISORY_CODES = frozenset({
    "TEST_CLIENT_BOUND_AT_IMPORT", "NAIVE_LOCAL_DATE_IN_TEST",
})

# Every other code is an OPINION about production code: it runs beside the
# tests, fails the build, and expires if repair cannot satisfy it.

#: Marker on a diagnostic that came from a static check, so the repair
#: ledger counts only those.
STATIC_MARK = "static_finding"

LC_SHOWN = "static_findings_shown"
LC_EXPIRED = "static_findings_expired"

DEFAULT_OPINION_REPAIR_ROUNDS = 2


def finding_key(diag: dict[str, Any]) -> str:
    """Identity of a finding across rounds. No line number: editing the file
    moves the line without changing the finding."""
    return "|".join(str(diag.get(k) or "")
                    for k in ("error_code", "file", "message"))


@dataclass(frozen=True)
class FindingPlan:
    #: Fail the build.
    blocking: list = field(default_factory=list)
    #: Context only.
    advisory: list = field(default_factory=list)
    #: Opinions repair was given its allowance on and did not satisfy.
    expired: list = field(default_factory=list)
    #: Every certain finding is new: report them without running the build.
    skip_sandbox: bool = False


def plan_findings(
    diags: list[dict[str, Any]], shown: dict[str, int], *,
    opinion_rounds: int = DEFAULT_OPINION_REPAIR_ROUNDS,
) -> FindingPlan:
    """Decide what each finding may do, given how often repair has seen it.

    A certain finding skips the sandbox only while repair has never been
    shown any of them. After that the build runs as well, so the loop always
    has real test results to work with and parking has something to park.
    """
    certain: list[dict[str, Any]] = []
    opinions: list[dict[str, Any]] = []
    advisory: list[dict[str, Any]] = []
    expired: list[dict[str, Any]] = []
    seen_certain = False
    for d in diags:
        code = str(d.get("error_code") or "")
        marked = {**d, STATIC_MARK: True}
        if code in ADVISORY_CODES:
            advisory.append(marked)
            continue
        times = int((shown or {}).get(finding_key(d), 0) or 0)
        if code in CERTAIN_CODES:
            certain.append(marked)
            seen_certain = seen_certain or times > 0
        elif times >= opinion_rounds:
            expired.append(marked)
        else:
            opinions.append(marked)
    return FindingPlan(
        blocking=certain + opinions,
        advisory=advisory,
        expired=expired,
        skip_sandbox=bool(certain) and not seen_certain,
    )


def note_shown_to_repair(
    loop_counter: dict[str, Any], diags: list[dict[str, Any]],
) -> None:
    """One repair round has been given these diagnostics."""
    shown = dict(loop_counter.get(LC_SHOWN) or {})
    keys = {finding_key(d) for d in diags or []
            if isinstance(d, dict) and d.get(STATIC_MARK)}
    for key in keys:
        shown[key] = int(shown.get(key, 0) or 0) + 1
    if keys:
        loop_counter[LC_SHOWN] = shown


def forget_resolved(
    loop_counter: dict[str, Any], diags: list[dict[str, Any]],
) -> None:
    """Drop the history of findings that are gone, so one that returns later
    gets its full allowance again. Call only with every finding of a round."""
    present = {finding_key(d) for d in diags}
    shown = loop_counter.get(LC_SHOWN) or {}
    if shown:
        loop_counter[LC_SHOWN] = {
            k: v for k, v in shown.items() if k in present}
    expired = loop_counter.get(LC_EXPIRED) or []
    if expired:
        loop_counter[LC_EXPIRED] = [k for k in expired if k in present]


def annotate_with_advisories(
    errors: list[dict[str, Any]], advisory: list[dict[str, Any]],
    workspace: str,
) -> int:
    """Attach each advisory to the failing diagnostics of its own file.

    The hazard these describe is a wrong test making correct code look wrong,
    so they matter exactly when that test is failing. Returns how many
    diagnostics were annotated.
    """
    def _rel(path: str) -> str:
        path = str(path or "").replace("\\", "/")
        if os.path.isabs(path) and workspace:
            path = os.path.relpath(path, workspace)
        return path[2:] if path.startswith("./") else path

    notes: dict[str, list[str]] = {}
    for a in advisory:
        notes.setdefault(_rel(a.get("file", "")), []).append(
            f"line {a.get('line')}: {a.get('message')}")
    annotated = 0
    for e in errors:
        nodeid = str(e.get("pytest_nodeid") or "")
        found = None
        for rel in (_rel(nodeid.split("::", 1)[0]), _rel(e.get("file", ""))):
            if rel and rel in notes:
                found = notes[rel]
                break
        if not found:
            continue
        note = ("This test file has a known hazard that may be why it fails "
                "-- check the test before the production code. "
                + " ".join(found[:3]))
        e["semantic_context"] = "\n".join(
            p for p in (note, str(e.get("semantic_context") or "")) if p)
        annotated += 1
    return annotated


def run_static_preflight(
    workspace: str, *, limit: int = 25,
) -> list[dict[str, Any]]:
    """Return ``compiler_errors``-shaped diagnostics for ``workspace``.

    Empty list means "nothing high-confidence found" -- which is NOT a claim
    that the build will pass, only that these particular checks are clean.
    Never raises: an internal failure yields no diagnostics.
    """
    try:
        rels = _python_files(workspace)
        if not rels:
            return []
        diags = _undefined_name_diagnostics(workspace, rels)
        # A constraint the spec states and the model omits is statically
        # visible too, and costs a whole run when it is not surfaced: the
        # property-test generator reads the bare annotation, asserts that any
        # string is valid, and deadlocks against the validation tests
        # (lumina-run20-20260925-1342). See harness/spec_constraints.
        try:
            from harness.spec_constraints import constraint_diagnostics
            diags = diags + constraint_diagnostics(workspace)
        except Exception as exc:  # noqa: BLE001 — a checker must never block
            logger.debug("[static-preflight] constraint check skipped: %s", exc)
        # Generated tests that make correct production code look wrong: a
        # client bound at import in an env-configured app, a local date
        # compared against a UTC application. Both cost the repair loop
        # rounds on files that are fine. See harness/test_hygiene.
        diags = diags + _module_level_assert_diagnostics(workspace, rels)
        try:
            from harness.test_hygiene import run_test_hygiene_checks
            diags = diags + run_test_hygiene_checks(workspace)
        except Exception as exc:  # noqa: BLE001 — a checker must never block
            logger.debug("[static-preflight] hygiene checks skipped: %s", exc)
    except Exception as exc:  # noqa: BLE001 — a checker must never block a build
        logger.warning(
            "[static-preflight] check failed (%s); continuing without it.",
            exc,
        )
        return []
    if not diags:
        logger.info(
            "[static-preflight] %d Python file(s) clean on name resolution.",
            len(rels),
        )
        return []
    # Count by code, not by "everything that is not X" — a new check added
    # later would otherwise be reported as an undefined name.
    _by_code: dict[str, int] = {}
    for d in diags:
        _code = str(d.get("error_code") or "UNKNOWN")
        _by_code[_code] = _by_code.get(_code, 0) + 1
    logger.warning(
        "[static-preflight] %d defect(s) across %d file(s), found without "
        "running the build — %s: %s",
        len(diags), len({d["file"] for d in diags}),
        ", ".join(f"{n} {code}" for code, n in sorted(_by_code.items())),
        ", ".join(sorted({d["file"] for d in diags})[:5]),
    )
    return diags[:limit]
