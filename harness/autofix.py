"""
Deterministic autofix pass: apply compiler suggestions, missing-import imports,
and known-safe security finding fixes WITHOUT spending an LLM call.

Three dispatchers, dispatched per-diagnostic by apply_autofixes():

    R1 (compiler)  — _try_compiler_suggestion
        Consumes any DiagnosticObject.suggested_fix populated by a parser
        (only when applicability is "machine-applicable"). Returns a
        REPLACE_BLOCK PatchBlock built from (file, span, replacement).

    R2 (import)    — _try_missing_import
        Recognises common "name undefined" / "cannot find symbol" / "TS2304"
        / "cannot find symbol" (java) diagnostics.
        Grep-walks the workspace for top-level definitions
        of the missing symbol. If EXACTLY ONE definition exists outside
        the offending file, emits an INSERT_AT_BLOCK at the top of the
        offending file with the language-appropriate import statement.

    R3 (security)  — _try_security_autofix
        Fires only when the diagnostic's error_code carries a scanner
        prefix (BANDIT:, GITLEAKS:, TRIVY:). Dispatched data-driven via
        the _SECURITY_FIX_TABLE registry. Initial coverage:
            - bandit B201 (Flask debug=True) → flip to False
            - bandit B602 (shell=True with list args) → flip to False
            - gitleaks any rule → DELETE the offending line + add
              <RULE_ID>=<placeholder> to .env.example
            - trivy dep-vuln with FixedVersion → bump pin in the
              manifest file (requirements.txt / package.json)

    R6 (web asset) — _try_asset_reference_fix
        Fires when error_code == "WEB_ASSET_REF" (produced by the
        web-asset reference scanner in lintgate). Rewrites the broken
        local reference to the suggested path if (a) a suggestion exists
        and (b) the raw reference appears exactly once in the referring
        file. Otherwise returns None — the diagnostic escalates to the
        LLM, which has full context to choose between fixing the path
        and creating the missing asset.

Each dispatcher returns Optional[PatchBlock]. apply_autofixes() funnels every
emitted PatchBlock through the existing HybridPatcher so AST safety,
allowlist gating, and idempotency-on-resume are all inherited unchanged.

The deliberate exclusions (R3):
    - Bandit B608 (SQL injection): parameterised-query rewrites require
      context the autofixer can't capture.
    - Trivy findings with no FixedVersion: nothing to bump to.
    - shell=True where args are a string-concatenation: skipping shell
      escaping needs human judgment.
"""

from __future__ import annotations

import ast
import builtins
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Optional

from harness.patcher import (
    OperationType,
    PatchBlock,
    PatchResult,
    Placement,
    TextPatcher,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

@dataclass
class AutofixResult:
    """One successful application of an autofix to disk.

    Returned by apply_autofixes for telemetry and to let callers append
    a "we auto-fixed X" system message into the conversation so the LLM
    (if it still gets called) does not try to fix the same issue again.
    """
    diagnostic_index: int          # which input diagnostic was resolved
    fix_kind: str                  # "compiler" | "import" | "security"
    rule_id: str                   # for telemetry / system message
    file: str
    patch_block: PatchBlock
    apply_status: PatchResult


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def apply_autofixes(
    diagnostics: list[dict[str, Any]],
    workspace_path: str,
) -> tuple[list[dict[str, Any]], list[AutofixResult]]:
    """Walk each diagnostic, attempt every dispatcher, apply any success.

    Args:
        diagnostics: A list of DiagnosticObjectDict dicts (the shape the
            graph carries in state["compiler_errors"]). May include the
            optional ``suggested_fix`` field hoisted by a structured-
            diagnostic parser.
        workspace_path: Absolute path to the workspace root. Used both for
            resolving relative file paths in patches and for the
            R2 symbol grep.

    Returns:
        Tuple of (unhandled_diagnostics, applied_fixes). ``unhandled`` is
        the diagnostics list with every successfully-fixed entry removed,
        ready to feed into the LLM repair prompt.
    """
    if not diagnostics:
        return [], []

    # Use the TextPatcher directly rather than the HybridPatcher: autofix
    # already knows exactly which bytes to replace (compiler-suggested
    # span, surgical rule-driven swap, or single-line delete), so the
    # AST overlay's structural-uniqueness check would flag overlapping
    # AST nodes (e.g. expression_statement vs. call_expression with the
    # same text) and reject otherwise-valid patches. The atomic-write
    # and idempotency guarantees of TextPatcher are sufficient here.
    patcher = TextPatcher(workspace_path)

    unhandled: list[dict[str, Any]] = []
    applied: list[AutofixResult] = []
    # Track files mutated by earlier iterations of THIS loop. Layer-1
    # semgrep autofixes rely on diagnostic-supplied line numbers + a
    # current-file hash gate; if an earlier autofix changed the file, the
    # hash now matches the post-mutation bytes but the diagnostic's line
    # numbers are stale relative to those bytes. Skipping mutated files
    # closes that race; the survivor falls through to the LLM repair loop.
    mutated_files: set[str] = set()

    for idx, diag in enumerate(diagnostics):
        candidate = _try_compiler_suggestion(diag, workspace_path)
        fix_kind = "compiler"
        rule_id = str(diag.get("error_code", ""))
        if candidate is None:
            candidate = _try_missing_import(diag, workspace_path)
            if candidate is not None:
                fix_kind = "import"
        if candidate is None:
            candidate = _try_security_autofix(diag, workspace_path, mutated_files=mutated_files)
            if candidate is not None:
                fix_kind = "security"
        if candidate is None:
            candidate = _try_shadowed_annotation(diag, workspace_path)
            if candidate is not None:
                fix_kind = "annotations"
        if candidate is None:
            candidate = _try_missing_dep(diag, workspace_path)
            if candidate is not None:
                fix_kind = "dep"
        if candidate is None:
            candidate = _try_deps_not_installed(diag, workspace_path)
            if candidate is not None:
                fix_kind = "dep"
        if candidate is None:
            candidate = _try_missing_init_py(diag, workspace_path)
            if candidate is not None:
                fix_kind = "init_py"
        if candidate is None:
            candidate = _try_missing_npm_dep(diag, workspace_path)
            if candidate is not None:
                fix_kind = "npm_dep"
        if candidate is None:
            candidate = _try_dep_resolution_conflict(diag, workspace_path)
            if candidate is not None:
                fix_kind = "dep"
        if candidate is None:
            candidate = _try_asset_reference_fix(diag, workspace_path)
            if candidate is not None:
                fix_kind = "web_asset"

        if candidate is None:
            unhandled.append(diag)
            continue

        result = await _apply_block(patcher, candidate)
        if result.success:
            if not result.no_op:
                mutated_files.add(candidate.file)
            applied.append(AutofixResult(
                diagnostic_index=idx,
                fix_kind=fix_kind,
                rule_id=rule_id,
                file=candidate.file,
                patch_block=candidate,
                apply_status=result,
            ))
            logger.info(
                "[autofix] %s fix landed for %s (rule=%s): %s",
                fix_kind, candidate.file, rule_id, result.message,
            )
        else:
            # Apply failed (ambiguity, file moved, idempotency miss).
            # Hand the diagnostic to the LLM untouched so it can still try.
            logger.debug(
                "[autofix] %s fix did not apply for %s (rule=%s): %s",
                fix_kind, candidate.file, rule_id, result.error,
            )
            unhandled.append(diag)

    return unhandled, applied


async def _apply_block(patcher: TextPatcher, block: PatchBlock) -> PatchResult:
    """Dispatch a PatchBlock through the TextPatcher by operation type.

    Mirror of :py:meth:`HybridPatcher.apply_patch`. Must stay in sync
    with the operation enum — when a new ``OperationType`` is added,
    BOTH dispatchers need a new branch. The 2026-06-25 security-gate
    HITL loop was caused by this drifting: ``INSERT_AT_LINE`` /
    ``REPLACE_LINE_RANGE`` were added to the enum (and to the Layer-2
    YAML rule table that emits them) but the autofix dispatcher
    never got the matching branches — every Layer-2 patch returned
    ``success=False, error="unknown operation: …"`` and the security
    finding survived to escalate to the operator.
    """
    # Same ownership rule as HybridPatcher (ADR-0015).
    from harness import appbuild

    refusal = appbuild.refusal_for(patcher.workspace_root, block.file)
    if refusal:
        return PatchResult(
            success=False, file=block.file, operation=block.operation,
            error=f"[protected] {refusal}",
        )
    if block.operation == OperationType.CREATE_FILE:
        return await patcher.create_file(block.file, block.content)
    if block.operation == OperationType.REWRITE_FILE:
        return await patcher.rewrite_file(block.file, block.content)
    if block.operation == OperationType.REPLACE_BLOCK:
        return await patcher.replace_block(block.file, block.search, block.replace)
    if block.operation == OperationType.DELETE_BLOCK:
        return await patcher.delete_block(block.file, block.search)
    if block.operation == OperationType.INSERT_AT_BLOCK:
        return await patcher.insert_at_block(
            block.file, block.anchor, block.placement, block.content,
        )
    if block.operation == OperationType.INSERT_AT_LINE:
        return await patcher.insert_at_line(
            block.file, block.line, block.content,
            expected_file_hash=block.expected_file_hash,
        )
    if block.operation == OperationType.REPLACE_LINE_RANGE:
        return await patcher.replace_line_range(
            block.file, block.line, block.end_line, block.content,
            expected_file_hash=block.expected_file_hash,
        )
    if block.operation == OperationType.DELETE_FILE:
        return await patcher.delete_file(block.file)
    if block.operation == OperationType.MOVE_FILE:
        return await patcher.move_file(block.file, block.dest)
    return PatchResult(
        success=False,
        file=block.file,
        operation=block.operation,
        error=f"unknown operation: {block.operation}",
    )


def autofix_system_message(applied: list[AutofixResult]) -> str:
    """Build a one-shot system message describing what was auto-fixed.

    Appended to the conversation by repair_node / security_scan_node when
    one or more autofixes landed, so the LLM (if it still gets called)
    does not try to re-fix what the deterministic pass already fixed.
    """
    if not applied:
        return ""
    lines = [
        f"[autofix] {len(applied)} finding(s) resolved deterministically — "
        "do not re-attempt these:",
    ]
    for r in applied:
        lines.append(
            f"  - [{r.fix_kind}] {r.rule_id or '(no rule_id)'} "
            f"@ {r.file}: {r.apply_status.message or 'applied'}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# R1 — Compiler suggestion dispatcher
# ---------------------------------------------------------------------------

def _relative_to_workspace(file: str, workspace_path: str) -> Optional[str]:
    """Convert an absolute path inside the workspace to a relative form.

    The patcher's safe_resolve rejects absolute paths outright — every
    PatchBlock we emit must use the relative form. Returns None when the
    file is outside the workspace (rejected).
    """
    if not file:
        return None
    if not os.path.isabs(file):
        # Already relative — verify it stays inside the workspace.
        candidate_abs = os.path.realpath(os.path.join(workspace_path, file))
    else:
        candidate_abs = os.path.realpath(file)
    workspace_real = os.path.realpath(workspace_path)
    try:
        common = os.path.commonpath([candidate_abs, workspace_real])
    except ValueError:
        return None
    if common != workspace_real:
        return None
    rel = os.path.relpath(candidate_abs, workspace_real)
    if rel.startswith("..") or rel == ".":
        return None
    return rel


def _try_compiler_suggestion(
    diag: dict[str, Any],
    workspace_path: str,
) -> Optional[PatchBlock]:
    """Lift a machine-applicable suggested_fix into a REPLACE_BLOCK.

    Maybe-incorrect / unspecified suggestions are explicitly passed through
    to the LLM — they need judgement the autofixer doesn't have.
    """
    sf = diag.get("suggested_fix")
    if not isinstance(sf, dict):
        return None
    applicability = str(sf.get("applicability", "")).lower().replace("_", "-")
    if applicability != "machine-applicable":
        return None

    file = str(diag.get("file", "") or "")
    if not file:
        return None
    replacement = sf.get("replacement", "")
    if replacement is None:
        return None

    rel_file = _relative_to_workspace(file, workspace_path)
    if rel_file is None:
        return None
    file_path = os.path.join(workspace_path, rel_file)
    if not os.path.isfile(file_path):
        return None

    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
            source = fh.read()
    except OSError:
        return None

    span = _slice_span(
        source,
        int(sf.get("span_start_line", 0) or 0),
        int(sf.get("span_start_col", 0) or 0),
        int(sf.get("span_end_line", 0) or 0),
        int(sf.get("span_end_col", 0) or 0),
    )
    if span is None:
        return None
    if not span.strip() and not str(replacement).strip():
        # Replacing whitespace with whitespace is a no-op
        return None

    return PatchBlock(
        operation=OperationType.REPLACE_BLOCK,
        file=rel_file,
        search=span,
        replace=str(replacement),
    )


def _slice_span(
    source: str,
    start_line: int,
    start_col: int,
    end_line: int,
    end_col: int,
) -> Optional[str]:
    """Extract the substring of ``source`` covered by a 1-indexed span.

    Structured-diagnostic parsers conventionally ship EXCLUSIVE 1-based
    end coordinates: a 10-char line spanning the full line gets
    ``end_col=11``. So ``[start_col-1 : end_col-1]`` is the
    correct half-open Python slice, and the bound check accepts
    ``end_col == len+1`` (the after-last position). Do not "fix" the
    -1 on end_col; it is load-bearing.

    Returns None when any coordinate is out of range. The replacement
    will then bypass autofix and fall through to the LLM.
    """
    if start_line <= 0 or end_line <= 0 or start_col <= 0 or end_col <= 0:
        return None
    lines = source.splitlines(keepends=True)
    if start_line > len(lines) or end_line > len(lines):
        return None
    if start_line == end_line:
        line = lines[start_line - 1]
        # Strip the trailing newline before column-slicing
        no_eol = line.rstrip("\n").rstrip("\r")
        if start_col - 1 > len(no_eol) or end_col - 1 > len(no_eol):
            return None
        return no_eol[start_col - 1:end_col - 1]
    # Multi-line span
    parts: list[str] = []
    first = lines[start_line - 1]
    first_no_eol = first.rstrip("\n").rstrip("\r")
    if start_col - 1 > len(first_no_eol):
        return None
    parts.append(first_no_eol[start_col - 1:])
    # Preserve newline that terminated the first line
    if first.endswith("\r\n"):
        parts.append("\r\n")
    elif first.endswith("\n"):
        parts.append("\n")
    for i in range(start_line, end_line - 1):
        parts.append(lines[i])
    last = lines[end_line - 1]
    last_no_eol = last.rstrip("\n").rstrip("\r")
    if end_col - 1 > len(last_no_eol):
        return None
    parts.append(last_no_eol[:end_col - 1])
    return "".join(parts)


# ---------------------------------------------------------------------------
# R2 — Missing-symbol auto-import
# ---------------------------------------------------------------------------

# Per-language matcher table keyed on (parser-hint, error pattern).
# Each entry yields the missing symbol name when the diagnostic matches.
# Hints are matched against (file extension, error_code, message) — see
# _detect_language_for_import for the dispatch.

_PY_IMPORT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"NameError:\s*name\s*'(?P<sym>\w+)'\s*is\s*not\s*defined"),
    re.compile(r"name\s*'(?P<sym>\w+)'\s*is\s*not\s*defined"),
    # STATIC_UNDEFINED_NAME, emitted by harness.static_preflight before the
    # sandbox runs. Without this row the preflight finds the defect in 0.02s
    # and still hands it to the repair loop, which throws away most of the
    # win — the point of finding it early is to fix it without an LLM.
    re.compile(r"`(?P<sym>\w+)`\s+is used here but never imported"),
]
_TS_IMPORT_PATTERN = re.compile(r"Cannot find name\s*'(?P<sym>\w+)'")
_JAVA_IMPORT_PATTERN = re.compile(
    r"cannot find symbol[\s\S]*?symbol:\s*(?:class|method|variable)\s+(?P<sym>\w+)"
)


# Symbols that are importable but have NO definition anywhere in the
# workspace, because they live in the stdlib or an installed package.
#
# R2 resolves a missing symbol by grep-walking the workspace for its
# definition and requiring EXACTLY ONE match. That rule is correct for
# first-party code and structurally blind to everything else: `pytest` has
# zero workspace definitions, so the count is 0, so R2 returns None — every
# time, by construction.
#
# lumina-run8-20260916-2043 is the cost of that gap. `_detect_missing_symbol`
# correctly extracted ('python', 'pytest') from the diagnostic and R2 then
# declined to act, so a one-line import went to the repair loop and the run
# died on it. The detector was already right; only the resolution source was
# incomplete.
#
# Closed allowlist, deliberately. A name absent from this table behaves
# exactly as it does today — this adds capability without adding a failure
# mode. Entries map symbol -> import statement, so `Path` can become
# ``from pathlib import Path`` rather than a wrong ``import Path``.
_PY_STDLIB_IMPORTS: dict[str, str] = {
    name: f"import {name}" for name in (
        "asyncio", "base64", "collections", "contextlib", "copy", "csv",
        "dataclasses", "datetime", "decimal", "enum", "functools", "glob",
        "hashlib", "io", "itertools", "json", "logging", "math", "os",
        "pathlib", "pickle", "random", "re", "shutil", "socket", "sqlite3",
        "string", "subprocess", "sys", "tempfile", "textwrap", "threading",
        "time", "traceback", "types", "typing", "unittest", "uuid", "warnings",
    )
}
_PY_STDLIB_IMPORTS.update({
    "Path": "from pathlib import Path",
    "dataclass": "from dataclasses import dataclass",
    "field": "from dataclasses import field",
    "defaultdict": "from collections import defaultdict",
    "OrderedDict": "from collections import OrderedDict",
    "Counter": "from collections import Counter",
    "namedtuple": "from collections import namedtuple",
    "Decimal": "from decimal import Decimal",
    "Enum": "from enum import Enum",
    "date": "from datetime import date",
    "datetime_cls": "from datetime import datetime",
    "timedelta": "from datetime import timedelta",
    "timezone": "from datetime import timezone",
    "UUID": "from uuid import UUID",
    "wraps": "from functools import wraps",
    "lru_cache": "from functools import lru_cache",
    "suppress": "from contextlib import suppress",
    "Any": "from typing import Any",
    "Optional": "from typing import Optional",
    "mock": "from unittest import mock",
})

# Third-party names. Unlike stdlib these need an installed-check before the
# import is emitted: writing ``import httpx`` into a project that does not
# depend on httpx trades a NameError for a ModuleNotFoundError, which is not
# a fix. See _module_is_importable.
_PY_THIRD_PARTY_IMPORTS: dict[str, str] = {
    "pytest": "import pytest",
    "httpx": "import httpx",
    "requests": "import requests",
    "numpy": "import numpy",
    "pandas": "import pandas",
    "yaml": "import yaml",
    "responses": "import responses",
    "freeze_time": "from freezegun import freeze_time",
    "FastAPI": "from fastapi import FastAPI",
    "TestClient": "from fastapi.testclient import TestClient",
    "BaseModel": "from pydantic import BaseModel",
    "Field": "from pydantic import Field",
    "MagicMock": "from unittest.mock import MagicMock",
    "AsyncMock": "from unittest.mock import AsyncMock",
    "patch": "from unittest.mock import patch",
}


# Test-support packages the sandbox install step always provides, whatever
# the project's own manifests say. Kept in sync with
# _compose_prod_smoke_install_step / the build command's fixed preamble.
_SANDBOX_GUARANTEED = frozenset({
    "pytest", "hypothesis", "httpx", "freezegun", "responses",
})


def _module_available_to_workspace(module: str, workspace_path: str) -> bool:
    """True when ``module`` will resolve where the workspace's tests RUN.

    The environment that matters is the sandbox, not this process. Checking
    the harness venv alone gets this wrong in both directions: freezegun is
    installed by the sandbox preamble but absent here, and a package present
    here may be missing from the target project entirely.

    So: guaranteed sandbox packages, then the workspace's own declared
    dependencies, and only then this runtime as a last resort. Fails closed —
    an unknown package returns False and the diagnostic goes to the LLM,
    because emitting an import for a dependency that does not exist trades a
    NameError for a ModuleNotFoundError, which is not a fix.
    """
    top = module.split(".")[0]
    if top in _SANDBOX_GUARANTEED:
        return True
    for manifest in (
        "requirements.txt", "requirements-dev.txt", "pyproject.toml",
        os.path.join("server", "requirements.txt"),
        os.path.join("server", "requirements-dev.txt"),
        os.path.join("server", "pyproject.toml"),
    ):
        path = os.path.join(workspace_path, manifest)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        if re.search(rf"(?mi)^\s*[\"']?{re.escape(top)}\b", text):
            return True
    import importlib.util
    try:
        return importlib.util.find_spec(top) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _known_import_statement(
    symbol: str, workspace_path: str,
) -> Optional[str]:
    """Import statement for a symbol with no workspace definition, or None.

    Stdlib entries are returned unconditionally — the stdlib is present by
    definition. Third-party entries are gated on the package being available
    where the tests actually run.
    """
    stmt = _PY_STDLIB_IMPORTS.get(symbol)
    if stmt:
        return stmt
    stmt = _PY_THIRD_PARTY_IMPORTS.get(symbol)
    if not stmt:
        return None
    module = stmt.split()[1]
    return stmt if _module_available_to_workspace(module, workspace_path) else None


def _try_missing_import(
    diag: dict[str, Any],
    workspace_path: str,
) -> Optional[PatchBlock]:
    """Emit an import statement for an undefined symbol with exactly one
    workspace definition outside the offending file.

    Ambiguity (zero or multiple matches) is the failure mode — those go
    to the LLM. The "exactly one" rule is strict on purpose.
    """
    file = str(diag.get("file", "") or "")
    if not file:
        return None
    ext = os.path.splitext(file)[1].lower()
    message = str(diag.get("message", "") or "")
    error_code = str(diag.get("error_code", "") or "").upper()

    language: Optional[str]
    symbol: Optional[str]
    language, symbol = _detect_missing_symbol(ext, error_code, message)
    if language is None or symbol is None:
        return None

    rel_file = _relative_to_workspace(file, workspace_path)
    if rel_file is None:
        return None
    file_abs = os.path.join(workspace_path, rel_file)

    candidates = _find_definitions(workspace_path, language, symbol, file_abs)
    import_stmt: Optional[str]
    if len(candidates) == 1:
        import_stmt = _build_import_statement(
            language, symbol, candidates[0], file_abs, workspace_path,
        )
    elif not candidates and language == "python":
        # Zero workspace definitions used to mean "give up". For a stdlib or
        # installed-package symbol that is not ambiguity — it is the only
        # possible answer, and the workspace was simply the wrong place to
        # look. Consult the closed allowlist instead.
        #
        # The ambiguous case (len > 1) is untouched: two candidate
        # definitions still go to the LLM, which has the context to choose.
        import_stmt = _known_import_statement(symbol, workspace_path)
        if import_stmt:
            logger.info(
                "[autofix:R2] `%s` has no workspace definition but is a "
                "known import — emitting `%s` for %s without an LLM call.",
                symbol, import_stmt, rel_file,
            )
    else:
        import_stmt = None
    if not import_stmt:
        return None

    # Defend against re-running on a file that already has the import.
    # errors="replace" so a mixed-encoding file (UnicodeDecodeError is a
    # ValueError, not OSError) doesn't crash the autofix and skip the
    # diagnostic's LLM-fallback (audit §6.6).
    try:
        with open(file_abs, "r", encoding="utf-8", errors="replace") as fh:
            head = fh.read()
    except OSError:
        return None
    if import_stmt.strip() in head:
        return None

    # Emit CREATE_FILE for "insert at start" semantics? No — we want to
    # INSERT_AT_BLOCK but there is no named anchor at the file top. The
    # text-patcher INSERT_AT_BLOCK uses a substring anchor, so we anchor
    # on the first non-empty line and place BEFORE it. We fall back to a
    # REPLACE_BLOCK against the first line when present so the patcher
    # works in both text and AST modes.
    first_line = _first_meaningful_line(head)
    if not first_line:
        # Empty / comment-only file — just write the import as a brand new file.
        return PatchBlock(
            operation=OperationType.CREATE_FILE,
            file=rel_file,
            content=import_stmt + "\n" + head,
        )

    return PatchBlock(
        operation=OperationType.INSERT_AT_BLOCK,
        file=rel_file,
        anchor=first_line,
        placement=Placement.BEFORE,
        content=import_stmt,
    )


#: What Python says when a class member's name stands where an annotation
#: means the built-in: ``list[int]`` or ``type | None``.
_SHADOWED_RE = re.compile(
    r"'(?:function|property|classmethod|staticmethod)' object is not subscriptable"
    r"|unsupported operand type\(s\) for \|: '(?:function|property|classmethod|staticmethod)'"
)
_POSTPONED = "from __future__ import annotations"


def _shadows_in_annotation(tree: ast.Module) -> Optional[tuple[str, str]]:
    """``(class, name)`` for a class whose method named like a built-in is
    what a later annotation in the same class body reaches instead."""
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        taken: set[str] = set()
        for member in cls.body:
            annotations: list[Optional[ast.expr]] = []
            if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                a = member.args
                annotations = [
                    arg.annotation for arg in
                    (*a.posonlyargs, *a.args, a.vararg, *a.kwonlyargs, a.kwarg) if arg
                ] + [member.returns]
            elif isinstance(member, ast.AnnAssign):
                annotations = [member.annotation]
            for annotation in (x for x in annotations if x is not None):
                for node in ast.walk(annotation):
                    if isinstance(node, ast.Name) and node.id in taken:
                        return cls.name, node.id
            if (isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and hasattr(builtins, member.name)):
                taken.add(member.name)
    return None


def _try_shadowed_annotation(
    diag: dict[str, Any], workspace_path: str,
) -> Optional[PatchBlock]:
    """Postpone a module's annotations when a method named like a built-in
    (``def list``) hides it from the annotations written after it.

    Python before 3.14 evaluates them as the class is made, so the module
    cannot be imported, and the error points at the annotation rather than at
    the method (lumina 01a27566: twelve checks in a row, never diagnosed)."""
    rel_file = _relative_to_workspace(str(diag.get("file", "") or ""), workspace_path)
    if not rel_file or not rel_file.endswith(".py"):
        return None
    if not _SHADOWED_RE.search(str(diag.get("message", "") or "")):
        return None
    try:
        with open(os.path.join(workspace_path, rel_file), "r", encoding="utf-8") as fh:
            source = fh.read()
        tree = ast.parse(source)
    except (OSError, ValueError, SyntaxError):
        return None
    if _POSTPONED in source:
        return None
    found = _shadows_in_annotation(tree)
    if not found or not tree.body:
        return None
    # A ``__future__`` import follows the docstring and precedes all else.
    first = tree.body[0]
    has_doc = (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
               and isinstance(first.value.value, str))
    line = (first.end_lineno or first.lineno) + 1 if has_doc else first.lineno
    logger.info(
        "[autofix] %s: method `%s.%s` hides the built-in `%s` from a later "
        "annotation; postponing the module's annotations.",
        rel_file, found[0], found[1], found[1],
    )
    return PatchBlock(
        operation=OperationType.INSERT_AT_LINE,
        file=rel_file,
        line=line,
        content=("\n" if has_doc else "") + _POSTPONED + ("" if has_doc else "\n"),
    )


def _detect_missing_symbol(
    ext: str,
    error_code: str,
    message: str,
) -> tuple[Optional[str], Optional[str]]:
    """Map (ext, error_code, message) → (language, missing_symbol)."""
    if ext in (".py", ".pyi"):
        for pat in _PY_IMPORT_PATTERNS:
            m = pat.search(message)
            if m:
                return "python", m.group("sym")
        # Python parser may have stashed the exception type in error_code
        if "NAMEERROR" in error_code:
            m = re.search(r"name\s*'(\w+)'", message)
            if m:
                return "python", m.group(1)
    if ext in (".ts", ".tsx", ".d.ts"):
        if "TS2304" in error_code or "Cannot find name" in message:
            m = _TS_IMPORT_PATTERN.search(message)
            if m:
                return "typescript", m.group("sym")
    if ext == ".java":
        m = _JAVA_IMPORT_PATTERN.search(message)
        if m:
            return "java", m.group("sym")
    return None, None


# Definition-line patterns per language. These look for top-level symbol
# declarations — not method/parameter shadowing — by leading-of-line plus
# a small whitelist of keyword prefixes.
_DEFINITION_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "python": [
        re.compile(r"^(?:def|class|async\s+def)\s+{name}\b"),
    ],
    "typescript": [
        re.compile(r"^export\s+(?:async\s+)?(?:function|class|const|let|interface|type|enum)\s+{name}\b"),
        re.compile(r"^(?:async\s+)?function\s+{name}\b"),
        re.compile(r"^class\s+{name}\b"),
    ],
    "java": [
        re.compile(r"^(?:public|private|protected)?\s*(?:abstract\s+|final\s+|static\s+)*(?:class|interface|enum)\s+{name}\b"),
    ],
}

_EXTENSION_FOR_LANG: dict[str, tuple[str, ...]] = {
    "python": (".py",),
    "typescript": (".ts", ".tsx"),
    "java": (".java",),
}

_IGNORE_DIRS_FOR_GREP: frozenset[str] = frozenset({
    ".git", "__pycache__", "node_modules", "vendor", "target",
    "build", "dist", ".tox", ".venv", "venv", ".mypy_cache",
    ".pytest_cache", ".ruff_cache",
})


def _find_definitions(
    workspace_path: str,
    language: str,
    symbol: str,
    skip_file: str,
) -> list[str]:
    """Grep the workspace for top-level definitions of ``symbol``.

    Returns absolute paths to any file that has exactly one matching
    definition pattern at the start of a line (after optional whitespace).
    Caps at 2 matches — anything ambiguous goes back to the LLM.
    """
    exts = _EXTENSION_FOR_LANG.get(language)
    pats_template = _DEFINITION_PATTERNS.get(language)
    if not exts or not pats_template:
        return []
    # Materialise the templates against the actual symbol
    pats = [re.compile(p.pattern.replace("{name}", re.escape(symbol))) for p in pats_template]

    skip_real = os.path.realpath(skip_file)
    matches: list[str] = []
    try:
        for root, dirs, files in os.walk(workspace_path):
            dirs[:] = [
                d for d in dirs
                if d not in _IGNORE_DIRS_FOR_GREP and not d.startswith(".")
            ]
            for fname in files:
                if not fname.endswith(exts):
                    continue
                full = os.path.join(root, fname)
                if os.path.realpath(full) == skip_real:
                    continue
                try:
                    with open(full, "r", encoding="utf-8", errors="replace") as fh:
                        text = fh.read()
                except OSError:
                    continue
                for line in text.splitlines():
                    stripped = line.lstrip()
                    if any(p.search(stripped) for p in pats):
                        matches.append(full)
                        break
                if len(matches) >= 2:
                    return matches
    except OSError:
        pass
    return matches


def _build_import_statement(
    language: str,
    symbol: str,
    def_path: str,
    offending_file: str,
    workspace_path: str,
) -> str:
    """Construct a language-canonical import statement."""
    if language == "python":
        module_path = _python_module_path(def_path, workspace_path)
        if not module_path:
            return ""
        return f"from {module_path} import {symbol}"
    if language == "typescript":
        rel = _ts_relative_import(def_path, offending_file)
        if not rel:
            return ""
        return f"import {{ {symbol} }} from '{rel}';"
    if language == "java":
        # Best-effort: read a `package X.Y.Z;` declaration from the def file.
        package = _java_package(def_path)
        if not package:
            return ""
        return f"import {package}.{symbol};"
    return ""


def _python_module_path(def_path: str, workspace_path: str) -> str:
    """Convert ``workspace/foo/bar/baz.py`` → ``foo.bar.baz``.

    Returns ``""`` (caller treats as "no usable import suggestion")
    when any path component would be invalid as a Python module name —
    e.g. ``my-pkg/foo.py`` blindly produces ``from my-pkg.foo import bar``
    which is a SyntaxError, and the LLM then sees a worse error than
    the original NameError. Audit §6.7.
    """
    import keyword
    rel = os.path.relpath(def_path, workspace_path)
    if rel.endswith(".py"):
        rel = rel[:-3]
    elif rel.endswith(".pyi"):
        rel = rel[:-4]
    rel = rel.replace(os.sep, ".")
    if rel.endswith(".__init__"):
        rel = rel[: -len(".__init__")]
    if not rel:
        return ""
    for part in rel.split("."):
        if not part.isidentifier() or keyword.iskeyword(part):
            return ""
    return rel


def _ts_relative_import(def_path: str, offending_file: str) -> str:
    """Compute a relative import path for TypeScript."""
    dest = os.path.splitext(def_path)[0]
    src_dir = os.path.dirname(offending_file)
    rel = os.path.relpath(dest, src_dir)
    rel = rel.replace(os.sep, "/")
    if not rel.startswith("."):
        rel = "./" + rel
    return rel


def _java_package(def_path: str) -> str:
    """Read the top-of-file ``package X;`` line from a Java source file."""
    try:
        with open(def_path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped or stripped.startswith("//"):
                    continue
                m = re.match(r"^package\s+([\w.]+)\s*;", stripped)
                if m:
                    return m.group(1)
                # First non-comment, non-blank line that wasn't a package
                # declaration → no package
                return ""
    except OSError:
        return ""
    return ""


def _first_meaningful_line(source: str) -> str:
    """First non-blank, non-comment line of ``source`` (for INSERT_AT_BLOCK anchor)."""
    for raw in source.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#") or line.startswith("//"):
            continue
        return raw
    return ""


# ---------------------------------------------------------------------------
# R4 — Missing pip-installable dep autofix
# ---------------------------------------------------------------------------

# Symbols whose package name on PyPI differs from the import name. The
# compiler_node sets `missing_symbol` to whatever pytest / python printed —
# usually the import name — but we have to write the *install* name into
# the manifest. Only list symbols whose distribution name truly differs;
# the common case (`pytest` → `pytest`, `pydantic` → `pydantic`) needs no entry.
_DEP_INSTALL_NAMES: dict[str, str] = {
    "yaml": "PyYAML",
    "cv2": "opencv-python",
    "PIL": "Pillow",
    "sklearn": "scikit-learn",
    "skimage": "scikit-image",
    "bs4": "beautifulsoup4",
    # Fix I — common import-name / pip-name mismatches that show up in
    # backend / web-app sessions. Every entry here is a case where the
    # LLM would otherwise guess the wrong pip name (e.g. `pip install
    # jwt`, which is a squatted package, not PyJWT). Confidence bar:
    # PyPI-verified, no ambiguous forks.
    "dotenv": "python-dotenv",
    "jwt": "PyJWT",
    "magic": "python-magic",
    "Crypto": "pycryptodome",
    "dateutil": "python-dateutil",
    "docx": "python-docx",
    "pptx": "python-pptx",
    "dns": "dnspython",
    "attr": "attrs",
    "git": "GitPython",
}


_INSTALL_NAME_OVERRIDES_SENTINEL: dict[str, str] = {}
_INSTALL_NAME_OVERRIDES_LOADED: bool = False


def _install_name_overrides() -> dict[str, str]:
    """Return the operator-supplied override map (empty dict when no
    overrides are configured or the config can't be loaded).

    Cached at module scope after the first successful read — the harness
    doesn't hot-reload config anyway, and this keeps the autofix hot path
    off the disk. Config-load failures are swallowed silently: autofix
    must never crash because of an unrelated config field.
    """
    global _INSTALL_NAME_OVERRIDES_LOADED
    if _INSTALL_NAME_OVERRIDES_LOADED:
        return _INSTALL_NAME_OVERRIDES_SENTINEL
    _INSTALL_NAME_OVERRIDES_LOADED = True
    try:
        from harness.cli import load_raw_config  # lazy — avoid import cycle
        cfg = load_raw_config()
    except Exception:  # noqa: BLE001 — config unavailable → use defaults only
        return _INSTALL_NAME_OVERRIDES_SENTINEL
    deps_section = cfg.get("dependencies") if isinstance(cfg, dict) else None
    if not isinstance(deps_section, dict):
        return _INSTALL_NAME_OVERRIDES_SENTINEL
    overrides = deps_section.get("install_name_overrides")
    if not isinstance(overrides, dict):
        return _INSTALL_NAME_OVERRIDES_SENTINEL
    for k, v in overrides.items():
        if isinstance(k, str) and isinstance(v, str) and v.strip():
            _INSTALL_NAME_OVERRIDES_SENTINEL[k] = v.strip()
    return _INSTALL_NAME_OVERRIDES_SENTINEL


def _resolve_install_name(
    symbol: str, config: Optional[dict[str, Any]] = None,
) -> str:
    """Return the pip install name for ``symbol``. Precedence:

      1. ``dependencies.install_name_overrides[symbol]`` from the supplied
         ``config`` dict (test seam — production callers rely on #2).
      2. ``dependencies.install_name_overrides[symbol]`` from the on-disk
         canonical config (loaded lazily and cached).
      3. Hardcoded ``_DEP_INSTALL_NAMES`` map.
      4. The symbol itself (identity — most packages import and install
         under the same name).

    Fix I — override lets teams declare private-registry / vendored-fork
    mappings once instead of watching the LLM guess wrong every session.
    Additive: unknown symbols still fall through to the default (or the
    symbol itself), so a partial override can't accidentally shrink the
    coverage of the hardcoded defaults. Override wins only for symbols
    it explicitly names.
    """
    if config:
        deps_section = config.get("dependencies") or {}
        if isinstance(deps_section, dict):
            overrides = deps_section.get("install_name_overrides") or {}
            if isinstance(overrides, dict):
                override = overrides.get(symbol)
                if isinstance(override, str) and override.strip():
                    return override.strip()
    disk_override = _install_name_overrides().get(symbol)
    if disk_override:
        return disk_override
    return _DEP_INSTALL_NAMES.get(symbol, symbol)


def _try_missing_dep(
    diag: dict[str, Any],
    workspace_path: str,
) -> Optional[PatchBlock]:
    """Append a missing pip-installable dep to the workspace's requirements
    manifest. Triggered by compiler_node's MISSING_DEP diagnostic.

    The compiler_node already validated that the missing symbol is in
    ``_PIP_INSTALLABLE_SYMBOLS`` (pytest, ruff, mypy, etc.), so we don't
    need to second-guess the package name. We only handle the
    ``requirements.txt`` path here — pyproject.toml `[project.optional-
    dependencies].dev` needs structural TOML edits that the LLM can do
    more accurately than a regex. If the manifest doesn't exist yet, we
    CREATE_FILE it with the single line.

    Idempotent: if the symbol is already present anywhere in the manifest
    (with or without a version pin), we return None so the LLM gets the
    diagnostic and can investigate further.
    """
    if str(diag.get("error_code", "")) != "MISSING_DEP":
        return None
    symbol = str(diag.get("missing_symbol", "") or "").strip()
    if not symbol:
        return None
    install_name = _resolve_install_name(symbol)
    build_cmd = str(diag.get("build_command", "") or "").lower()

    # pyproject.toml path: sessions across FinancialResearch stalled 3-6
    # rounds each on ``aiofiles``, ``pdfplumber``, ``pdf2image``,
    # ``beautifulsoup4`` etc. because the workspace had a pyproject.toml
    # and this function bailed out — every dep add went through the
    # repair LLM, at ~$0.02 and ~30s per attempt. Route to the
    # pyproject-specific autofix now.
    if "pip install -e" in build_cmd or "pyproject" in build_cmd:
        py_block = _try_missing_dep_pyproject(install_name, workspace_path)
        if py_block is not None:
            return py_block
        # No pyproject.toml on disk despite the build command hint — fall
        # through to the requirements.txt branch as a last resort. Better
        # to add the dep to a manifest that's about to be created than
        # to burn another LLM round.

    manifest_rel = "requirements.txt"
    manifest_abs = os.path.join(workspace_path, manifest_rel)

    # If the manifest doesn't exist yet, create it with just this dep.
    if not os.path.isfile(manifest_abs):
        return PatchBlock(
            operation=OperationType.CREATE_FILE,
            file=manifest_rel,
            content=f"{install_name}\n",
        )

    # Read existing content. Treat any line that starts with the install
    # name (case-insensitive, ignoring extras like `package[extra]>=1.0`)
    # as "already present" → idempotent no-op.
    try:
        with open(manifest_abs, "r", encoding="utf-8", errors="replace") as f:
            existing = f.read()
    except OSError:
        return None

    pin_pattern = re.compile(
        rf"^\s*{re.escape(install_name)}(?:\[|[<>=!~]|\s|$)",
        re.MULTILINE | re.IGNORECASE,
    )
    if pin_pattern.search(existing):
        return None

    # Append the dep on a new line. Use INSERT_AT_BLOCK with no anchor
    # would require the AST patcher; instead emit a REPLACE_BLOCK that
    # rewrites the last existing line into "<last_line>\n<dep>", which the
    # TextPatcher applies as a straight substring swap.
    stripped = existing.rstrip("\n")
    if not stripped:
        # File exists but is empty / whitespace — CREATE_FILE will fail
        # ("already exists"), so emit a REPLACE_BLOCK that rewrites the
        # whitespace into the single dep line.
        return PatchBlock(
            operation=OperationType.REPLACE_BLOCK,
            file=manifest_rel,
            search=existing,
            replace=f"{install_name}\n",
        )
    last_line = stripped.split("\n")[-1]
    return PatchBlock(
        operation=OperationType.REPLACE_BLOCK,
        file=manifest_rel,
        search=last_line,
        replace=f"{last_line}\n{install_name}",
    )


# Recovers packages from the human-readable ``Missing: pkg1, pkg2, pkg3.``
# tail on the DEPS_NOT_INSTALLED diagnostic emitted by
# ``harness.graph._run_prod_import_smoke_check``. Only used as a fallback
# when the structured ``missing_packages`` field is absent (legacy shape
# or fingerprint replay from a pre-2026-07-04 checkpoint).
_DEPS_NOT_INSTALLED_LIST_RE = re.compile(
    r"Missing:\s*([^.\n]+?)\.\s*", re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# R4c — Missing ``__init__.py`` for a Python package directory
# ---------------------------------------------------------------------------

# Same regex as harness.graph._MODULE_NAME_RE — re-derived here to avoid a
# circular import at module load time (autofix is imported by graph).
_MODULE_NOT_FOUND_NAME_RE = re.compile(
    r"No module named ['\"]([a-zA-Z_][\w.]*)['\"]"
)


def _try_missing_init_py(
    diag: dict[str, Any],
    workspace_path: str,
) -> Optional[PatchBlock]:
    """Create the missing ``__init__.py`` for a Python package directory
    when a ``ModuleNotFoundError`` on a project-side module names a path
    that exists on disk as a directory but has no init marker.

    Fires when session 44c5e194 hit reflection_distraction_loop:3 with
    ``ModuleNotFoundError: No module named 'server.middleware'`` — the
    workspace had ``server/middleware/rate_limit.py`` on disk (created
    by STORY-NFR-015) but no ``server/middleware/__init__.py``. Five
    repair turns bounced around the problem because the LLM kept
    patching import statements instead of noticing the missing marker.
    Deterministic, zero-token fix.

    Contract:
      1. error_code must start with ``PROD_IMPORT_SMOKE:ModuleNotFoundError``
         (the classifier's tag for project-side missing modules).
      2. The message must carry ``No module named 'X.Y.Z'`` for some
         dotted path.
      3. Every prefix ``X/``, ``X/Y/`` down to but not including the
         final component must exist as a directory in the workspace.
      4. The DEEPEST prefix that exists as a directory must be missing
         its ``__init__.py`` — that's the one we create. If more than
         one level is missing, we intentionally emit only the deepest;
         the next smoke check re-fires this autofix on the next-shallower
         miss, without spending an LLM turn on either.

    Returns a CREATE_FILE PatchBlock for an empty ``__init__.py`` when
    the conditions match. Returns None otherwise (falls through to the
    LLM repair path unchanged).
    """
    error_code = str(diag.get("error_code", "") or "")
    if not error_code.startswith("PROD_IMPORT_SMOKE:ModuleNotFoundError"):
        return None
    message = str(diag.get("message", "") or "")
    match = _MODULE_NOT_FOUND_NAME_RE.search(message)
    if not match:
        return None
    dotted = match.group(1).strip()
    parts = [p for p in dotted.split(".") if p]
    if len(parts) < 2:
        # A bare top-level name (``No module named 'foo'``) doesn't get
        # an ``__init__.py`` at the workspace root — that's not what
        # would fix it. Only nested packages qualify.
        return None
    # Walk from deepest prefix backward. The FIRST prefix that exists
    # on disk as a directory AND lacks ``__init__.py`` is the miss we
    # create. Deepest-first so the failing import gets unblocked in a
    # single autofix; nothing prevents the caller from re-running us
    # on the next round if a shallower level is missing too.
    for depth in range(len(parts), 0, -1):
        prefix = os.path.join(*parts[:depth])
        abs_dir = os.path.join(workspace_path, prefix)
        if not os.path.isdir(abs_dir):
            continue
        init_rel = os.path.join(prefix, "__init__.py").replace(os.sep, "/")
        abs_init = os.path.join(workspace_path, init_rel)
        if os.path.isfile(abs_init):
            # This level already has its marker — deeper problem is
            # somewhere else. Keep walking outward.
            continue
        # We found a directory on disk missing its ``__init__.py``.
        return PatchBlock(
            operation=OperationType.CREATE_FILE,
            file=init_rel,
            content="",
        )
    return None


def _try_deps_not_installed(
    diag: dict[str, Any],
    workspace_path: str,
) -> Optional[PatchBlock]:
    """Batch-append every third-party package named in a
    DEPS_NOT_INSTALLED diagnostic to the workspace's requirements
    manifest. Fires on the coarse diagnostic that
    ``_run_prod_import_smoke_check`` emits when a prod-import smoke
    catches N missing pip packages at once.

    Ciod session 523e86a7 spent 3+ hours in a REPLACE_BLOCK /
    DELETE_BLOCK dance on ``requirements.txt`` because ``flask``,
    ``flask_cors``, and ``flask_limiter`` were bundled into ONE
    DEPS_NOT_INSTALLED diagnostic and the per-symbol
    ``_try_missing_dep`` handler couldn't consume it — the loop's
    autofix path saw no candidate and fell through to the LLM, which
    kept emitting ambiguous DELETE_BLOCKs.

    Idempotent — reuses ``_try_missing_dep``'s pin_pattern check on
    each package so an already-declared dep is silently skipped.
    Returns None when every package is already present or when the
    diagnostic carries no packages.

    Format: emits ONE PatchBlock that appends all missing packages in
    a single REPLACE_BLOCK / CREATE_FILE, so the patcher applies the
    fix atomically and the next compile picks up every dep at once.
    """
    if str(diag.get("error_code", "")) != "DEPS_NOT_INSTALLED":
        return None
    raw = diag.get("missing_packages")
    packages: list[str] = []
    if isinstance(raw, (list, tuple)):
        packages = [str(p).strip() for p in raw if str(p).strip()]
    else:
        # Fallback: re-parse the human-readable message. Handles
        # checkpoint replays from pre-fix runs.
        m = _DEPS_NOT_INSTALLED_LIST_RE.search(
            str(diag.get("message", "") or "")
        )
        if m is None:
            return None
        packages = [
            p.strip() for p in m.group(1).split(",") if p.strip()
        ]
    # Canonicalise: prefer the mapped install name over the import name
    # (``bs4`` → ``beautifulsoup4``). Filter empties defensively.
    install_names = [
        _resolve_install_name(p) for p in packages if p
    ]
    if not install_names:
        return None

    # Route on the diag's ``file`` field — set by
    # ``harness.graph._detect_python_manifest`` to the SAME manifest the
    # install step reads (root pyproject.toml → root requirements.txt →
    # first subdir pyproject.toml → first subdir requirements.txt). Prior
    # code sniffed a ``build_command`` field that the DEPS_NOT_INSTALLED
    # producer never set, so the pyproject branch was dead and every fix
    # landed in a root ``requirements.txt`` the install step ignored —
    # cascading to a 3-round autofix / LLM stall (session on 2026-07-06:
    # celery missing across 3 attempts even though the autofix "landed"
    # each round).
    manifest_hint = str(diag.get("file", "") or "").strip()
    if manifest_hint.endswith("pyproject.toml"):
        py_result = _try_multiple_deps_pyproject(
            install_names, workspace_path, manifest_rel=manifest_hint,
        )
        if py_result is not None:
            return py_result
        # pyproject.toml on the hint but not on disk (or no
        # dependencies span) — fall through to requirements.txt.

    if manifest_hint.endswith("requirements.txt"):
        manifest_rel = manifest_hint
    else:
        manifest_rel = "requirements.txt"
    manifest_abs = os.path.join(workspace_path, manifest_rel)

    if not os.path.isfile(manifest_abs):
        # Fresh manifest — write every dep on its own line.
        content = "\n".join(install_names) + "\n"
        return PatchBlock(
            operation=OperationType.CREATE_FILE,
            file=manifest_rel,
            content=content,
        )

    try:
        with open(manifest_abs, "r", encoding="utf-8", errors="replace") as f:
            existing = f.read()
    except OSError:
        return None

    # Filter out packages already declared. Reuses the
    # ``_try_missing_dep`` pin-pattern shape for consistency.
    new_names: list[str] = []
    for name in install_names:
        pin_pattern = re.compile(
            rf"^\s*{re.escape(name)}(?:\[|[<>=!~]|\s|$)",
            re.MULTILINE | re.IGNORECASE,
        )
        if not pin_pattern.search(existing):
            new_names.append(name)

    if not new_names:
        # Every package is already present — the diagnostic is stale
        # (probably a fingerprint replay after a partial success).
        # Let the diagnostic fall through unhandled so the LLM sees it.
        return None

    stripped = existing.rstrip("\n")
    if not stripped:
        # File is empty / whitespace — REPLACE the whitespace with
        # every missing dep. CREATE_FILE would reject on "already
        # exists".
        return PatchBlock(
            operation=OperationType.REPLACE_BLOCK,
            file=manifest_rel,
            search=existing,
            replace="\n".join(new_names) + "\n",
        )
    last_line = stripped.split("\n")[-1]
    appended = "\n".join(new_names)
    return PatchBlock(
        operation=OperationType.REPLACE_BLOCK,
        file=manifest_rel,
        search=last_line,
        replace=f"{last_line}\n{appended}",
    )


def _try_multiple_deps_pyproject(
    install_names: list[str], workspace_path: str,
    *, manifest_rel: str = "pyproject.toml",
) -> Optional[PatchBlock]:
    """Batch equivalent of ``_try_missing_dep_pyproject`` for the
    DEPS_NOT_INSTALLED path. Emits a single REPLACE_BLOCK that appends
    every missing package to ``[project].dependencies``, preserving
    the existing entry indent style. Returns None when the
    dependencies list can't be located (pyproject.toml uses a
    non-standard shape) so the caller falls back to
    requirements.txt.

    ``manifest_rel`` picks the target pyproject.toml — defaults to the
    workspace root but the DEPS_NOT_INSTALLED caller passes a subdir
    variant (e.g. ``server/pyproject.toml``) when
    ``_detect_python_manifest`` picked one.
    """
    manifest_abs = os.path.join(workspace_path, manifest_rel)
    if not os.path.isfile(manifest_abs):
        return None
    try:
        with open(manifest_abs, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    span = _find_pyproject_dependencies_span(text)
    if span is None:
        return None
    start, end, inner = span
    # Reuse the per-package present check.
    absent: list[str] = []
    for name in install_names:
        already = re.search(
            rf'["\']?\s*{re.escape(name)}(?:\[|[<>=!~]|\s|["\'])',
            inner, re.IGNORECASE,
        )
        if not already:
            absent.append(name)
    if not absent:
        return None
    # Preserve the leading indent (first non-blank entry) if any.
    indent_match = re.search(r"\n(\s+)[\"']", inner)
    indent = indent_match.group(1) if indent_match else "    "
    new_entries = "".join(f'\n{indent}"{n}",' for n in absent)
    # Insert new entries right before the closing ``]``. Include a
    # trailing comma so downstream diffs are minimal if entries are
    # already terminated with commas.
    new_inner = inner.rstrip() + new_entries + "\n"
    return PatchBlock(
        operation=OperationType.REPLACE_BLOCK,
        file=manifest_rel,
        search=text[start : end + 1],
        replace="[" + new_inner + "]",
    )


# ---------------------------------------------------------------------------
# R4b — Missing pip-installable dep autofix for pyproject.toml
# ---------------------------------------------------------------------------

# Anchor the ``dependencies = [`` list header inside the ``[project]``
# table. TOML allows the header line to have a comment or trailing
# whitespace; we accept both. ``\A[^\[]*`` gates the search to the file
# section before the FIRST table header when no ``[project]`` is
# explicit — some minimal pyprojects put ``dependencies`` at the file
# root without an explicit ``[project]`` table.
_PYPROJECT_DEPS_START_RE = re.compile(
    r"^dependencies\s*=\s*\[\s*(?:#[^\n]*)?$",
    re.MULTILINE,
)
_PYPROJECT_OPTIONAL_DEPS_START_RE = re.compile(
    r"^dependencies\s*=\s*\[\s*(?:#[^\n]*)?$",
    re.MULTILINE,
)


def _find_pyproject_dependencies_span(text: str) -> Optional[tuple[int, int, str]]:
    """Locate the ``dependencies = [ ... ]`` list in ``text``. Returns
    ``(start_offset, end_offset, inner_content)`` where ``start`` is the
    character index of the ``[`` opener, ``end`` is the index of the
    matching ``]`` closer, and ``inner_content`` is the substring
    between them. Returns ``None`` when no list is present or the
    brackets don't balance.

    Deliberately regex+bracket-walk instead of full TOML parsing: the
    stdlib ``tomllib`` (Python 3.11+) parses to a dict but throws away
    formatting, and we need to *edit* the file in place so the diff is
    small and the LLM's mental model of the file stays intact.
    """
    m = _PYPROJECT_DEPS_START_RE.search(text)
    if m is None:
        return None
    # Walk forward from the ``[`` looking for the matching ``]``.
    # Ignores brackets inside strings — TOML supports both '...' and
    # "..." but list entries never span quotes across lines in
    # practice, so a small state machine is enough.
    bracket_pos = text.find("[", m.start())
    if bracket_pos < 0:
        return None
    depth = 1
    i = bracket_pos + 1
    in_str: Optional[str] = None  # active quote char, or None
    while i < len(text):
        c = text[i]
        if in_str is not None:
            if c == "\\":
                i += 2
                continue
            if c == in_str:
                in_str = None
            i += 1
            continue
        if c in ("'", '"'):
            in_str = c
            i += 1
            continue
        if c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                return (bracket_pos, i, text[bracket_pos + 1 : i])
        i += 1
    return None


def _try_missing_dep_pyproject(
    install_name: str,
    workspace_path: str,
) -> Optional[PatchBlock]:
    """Append ``install_name`` to ``pyproject.toml``'s
    ``[project].dependencies`` list. Idempotent: returns ``None`` when the
    dep is already present under any pin. Returns ``None`` (fall-through)
    when the file lacks a ``dependencies`` list — the caller can decide
    whether to defer to the LLM or write ``requirements.txt`` instead.

    Emits a REPLACE_BLOCK that surgically appends before the closing
    ``]`` while preserving whatever indent the existing entries use.
    Matches the operator's formatting: 4-space indent + ``"pkg>=X.Y",``
    if the existing entries use that shape, or single-line ``"pkg"``
    if the list is empty. Session 21a638b4's ``pdfplumber`` /
    ``pdf2image`` cascade would have converged in ONE compile cycle
    with this helper instead of the 4+ LLM-driven rounds it actually
    took.
    """
    pyproject_rel = "pyproject.toml"
    pyproject_abs = os.path.join(workspace_path, pyproject_rel)
    if not os.path.isfile(pyproject_abs):
        return None
    try:
        with open(pyproject_abs, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    span = _find_pyproject_dependencies_span(text)
    if span is None:
        return None
    start, end, inner = span

    # Idempotency: dep already present. Match either bare
    # ``"pkg"`` or ``"pkg[extra]>=1.2"`` — the version pin varies.
    _norm_target = install_name.lower()
    _existing_re = re.compile(
        rf'["\']({re.escape(_norm_target)})(?:\[[^\]]*\])?(?:[<>=!~][^"\']*)?["\']',
        re.IGNORECASE,
    )
    if _existing_re.search(inner):
        return None

    # Preserve the caller's indent + quote style. Sample the LAST
    # non-empty entry's leading whitespace — that's the shape the
    # operator has been using.
    lines = inner.split("\n")
    indent = "    "  # sensible default
    quote = '"'
    for _ln in reversed(lines):
        _stripped = _ln.strip()
        if not _stripped or _stripped.startswith("#"):
            continue
        _lead = _ln[: len(_ln) - len(_ln.lstrip())]
        if _lead:
            indent = _lead
        # Detect quote style from the sample line.
        if _stripped.startswith("'"):
            quote = "'"
        break

    new_entry = f"{indent}{quote}{install_name}{quote},"

    # Insert as a new line RIGHT BEFORE the closing ``]``. Preserve
    # the original text on either side of the bracket for a minimal
    # diff. Use INSERT_AT_LINE would require line coordinates we
    # don't want to compute; a REPLACE_BLOCK against the exact
    # closing bracket line is more robust.
    #
    # Locate the closing ``]`` line boundaries so we can build the
    # smallest possible search block that uniquely matches.
    close_line_start = text.rfind("\n", 0, end) + 1
    close_line_end = text.find("\n", end)
    if close_line_end < 0:
        close_line_end = len(text)
    close_line = text[close_line_start:close_line_end]

    # The search block: the closing ``]`` line as it stands on disk.
    # The replace block: same content, but with ``new_entry`` prepended
    # on its own line above.
    return PatchBlock(
        operation=OperationType.REPLACE_BLOCK,
        file=pyproject_rel,
        search=close_line,
        replace=f"{new_entry}\n{close_line}",
    )


# ---------------------------------------------------------------------------
# R7 — Node/npm missing-dep autofix
# ---------------------------------------------------------------------------

# tailwind + postcss plugin namespace — these are dev-time tooling, not
# runtime deps. Anything under @tailwindcss/*, postcss-*, @types/*, eslint-*,
# vite, vitest, jest etc. is conventionally devDependencies. Everything
# else goes into dependencies. The list is intentionally short — common
# cases only. The repair LLM can correct a misclassification later.
_NPM_DEV_NAMESPACE_PREFIXES: tuple[str, ...] = (
    "@tailwindcss/",
    "@types/",
    "@vitejs/",
    "@vitest/",
    "@testing-library/",
    "@storybook/",
    "@babel/",
    "@swc/",
    "@eslint/",
    "@playwright/",
    "postcss-",
    "eslint-",
    "stylelint-",
    "rollup-plugin-",
    "vite-plugin-",
    "webpack-",
    "babel-",
)
_NPM_DEV_EXACT: frozenset[str] = frozenset({
    "vite", "vitest", "jest", "mocha", "chai", "cypress", "playwright",
    "tailwindcss", "postcss", "autoprefixer", "typescript", "ts-node",
    "eslint", "prettier", "stylelint", "rollup", "webpack", "esbuild",
    "nodemon", "concurrently", "husky", "lint-staged",
    # Fix J — bundlers / TS runners / formatting plugins / test mocks
    # that were misclassifying as runtime and landing in ``dependencies``
    # instead of ``devDependencies``. Every entry has no runtime import
    # from application code — they are invoked by build tooling only.
    "parcel", "tsx", "tsup", "swc",
    "msw",
    "prettier-plugin-tailwindcss",
})


def _is_npm_dev_package(name: str) -> bool:
    """Classify ``name`` as devDependencies (True) vs dependencies (False).

    A small heuristic table covering the common JS-tooling namespaces. The
    autofix doesn't need to be exhaustive — a misplaced dep manifests as
    a slightly-bigger production bundle, not a build break, and the repair
    LLM can move it later.
    """
    if not name:
        return False
    if name in _NPM_DEV_EXACT:
        return True
    return any(name.startswith(p) for p in _NPM_DEV_NAMESPACE_PREFIXES)


def _try_missing_npm_dep(
    diag: dict[str, Any],
    workspace_path: str,
) -> Optional[PatchBlock]:
    """Add a missing npm package to ``package.json``.

    Triggered by ``MISSING_DEP`` diagnostics whose ``miss_kind`` is
    ``"node"`` — emitted by ``compiler_node`` when a Vite/PostCSS/Webpack
    "Cannot find module 'X'" error fires and the missing module isn't a
    local source file.

    Locates the nearest ``package.json`` (workspace root first, then
    common subdirs like ``client/`` and ``frontend/``). Adds the package
    to ``devDependencies`` if it matches the dev-tooling heuristic
    (``@tailwindcss/*``, ``postcss-*``, ``vite``, ``eslint``, ...) and
    ``dependencies`` otherwise, with a ``"*"`` version specifier so npm
    picks the latest matching release on install.

    Idempotent: if the package is already in either dep section the
    helper returns None — the repair LLM gets the diagnostic and can
    investigate (typically: the install step failed for an unrelated
    reason).
    """
    if str(diag.get("error_code", "")) != "MISSING_DEP":
        return None
    if str(diag.get("miss_kind", "")) != "node":
        return None
    symbol = str(diag.get("missing_symbol", "") or "").strip().strip("'\"")
    if not symbol:
        return None
    # Strip sub-paths: "next/router" → "next", "@scope/pkg/sub" → "@scope/pkg"
    if symbol.startswith("@"):
        # Scoped: "@scope/pkg" or "@scope/pkg/sub" — keep first two segments.
        parts = symbol.split("/", 2)
        package_name = "/".join(parts[:2]) if len(parts) >= 2 else symbol
    else:
        package_name = symbol.split("/", 1)[0]

    pkg_rel = _find_package_json(workspace_path)
    if pkg_rel is None:
        # No package.json anywhere — CREATE one with a minimal shape
        # naming this dep. Vite/postcss configs without a package.json
        # wouldn't have run in the first place, so this branch is rare.
        package_section = "devDependencies" if _is_npm_dev_package(package_name) else "dependencies"
        minimal = (
            "{\n"
            '  "name": "workspace",\n'
            '  "version": "0.0.0",\n'
            '  "private": true,\n'
            f'  "{package_section}": {{\n'
            f'    "{package_name}": "*"\n'
            "  }\n"
            "}\n"
        )
        return PatchBlock(
            operation=OperationType.CREATE_FILE,
            file="package.json",
            content=minimal,
        )

    pkg_abs = os.path.join(workspace_path, pkg_rel)
    try:
        with open(pkg_abs, "r", encoding="utf-8") as f:
            raw = f.read()
    except OSError:
        return None

    # Idempotency: skip if the package is already present anywhere.
    # Look for a "package_name": entry — a substring match is enough
    # because npm names cannot contain quotes.
    if f'"{package_name}"' in raw:
        return None

    try:
        import json as _json
        manifest = _json.loads(raw)
    except (ValueError, TypeError):
        # Malformed package.json — let the LLM fix it.
        return None
    if not isinstance(manifest, dict):
        return None

    target_section = "devDependencies" if _is_npm_dev_package(package_name) else "dependencies"
    deps = manifest.get(target_section)
    if isinstance(deps, dict):
        deps[package_name] = "*"
    else:
        manifest[target_section] = {package_name: "*"}

    # Preserve 2-space indentation matching npm-init's default; if the
    # original used different indent, the result is still valid JSON.
    import json as _json
    new_body = _json.dumps(manifest, indent=2) + "\n"
    return PatchBlock(
        operation=OperationType.REPLACE_BLOCK,
        file=pkg_rel,
        search=raw,
        replace=new_body,
    )


def _find_package_json(workspace_path: str) -> Optional[str]:
    """Return a workspace-relative path to the first package.json found,
    searching workspace root then common frontend subdirs. ``None`` when
    no package.json exists anywhere reasonable.
    """
    candidates = ["package.json"]
    for sub in ("client", "frontend", "web", "app", "ui"):
        candidates.append(os.path.join(sub, "package.json"))
    for rel in candidates:
        if os.path.isfile(os.path.join(workspace_path, rel)):
            return rel
    return None


# ---------------------------------------------------------------------------
# R5 — pip ResolutionImpossible autofix
# ---------------------------------------------------------------------------

# Matches a requirement-spec line and captures the package name + optional
# extras (e.g. "uvicorn[standard]"). Anything trailing — the version
# specifier — is dropped. Line shapes covered:
#   fastapi
#   fastapi>=0.100.0
#   fastapi >= 0.100.0, < 0.120
#   uvicorn[standard]>=0.23.0
#   pydantic~=2.0
#   pkg-name==1.2.3 ; python_version >= "3.10"
# We deliberately do NOT touch:
#   - URLs / VCS refs (anything starting with git+, http://, etc.)
#   - editable installs (-e .)
#   - local paths (./, /path/to)
#   - constraint / index flags (-c, -r, --index-url)
#   - comments and blanks
_REQ_LINE_RE = re.compile(
    r"^(?P<pkg>[A-Za-z0-9][A-Za-z0-9_.\-]*(?:\[[A-Za-z0-9_,\-]+\])?)"
    r"\s*(?:[<>=!~][^;]*)?(?P<marker>\s*;[^\n]*)?$"
)


def _try_dep_resolution_conflict(
    diag: dict[str, Any],
    workspace_path: str,
) -> Optional[PatchBlock]:
    """Drop every version specifier from ``requirements.txt`` so pip's
    resolver can pick a self-consistent set on its own.

    The repair LLM is otherwise forced to guess which pin to relax —
    pip's "ResolutionImpossible" message rarely names both sides of the
    conflict, so guesses make conflicts worse and burn the repair budget.

    Stripping pins is the right move on greenfield runs where every pin
    is itself an LLM guess. Lines that aren't simple version specs
    (editable installs, VCS refs, URLs, comments, blanks, pip flags) are
    preserved verbatim.

    Returns None when:
      - the diagnostic isn't a DEP_RESOLUTION_CONFLICT,
      - requirements.txt doesn't exist,
      - the file already has no pins anywhere (so stripping would be a no-op).
    """
    if str(diag.get("error_code", "")) != "DEP_RESOLUTION_CONFLICT":
        return None

    manifest_rel = "requirements.txt"
    manifest_abs = os.path.join(workspace_path, manifest_rel)
    if not os.path.isfile(manifest_abs):
        return None

    try:
        with open(manifest_abs, "r", encoding="utf-8", errors="replace") as f:
            existing = f.read()
    except OSError:
        return None

    if not existing.strip():
        return None

    stripped_lines: list[str] = []
    changed = False
    for raw_line in existing.splitlines():
        line = raw_line.rstrip("\r")
        stripped = line.strip()
        # Preserve blanks, comments, and pip flags verbatim.
        if not stripped or stripped.startswith("#") or stripped.startswith("-"):
            stripped_lines.append(line)
            continue
        # Preserve URLs / VCS refs / local paths.
        if any(stripped.startswith(prefix) for prefix in (
            "git+", "hg+", "svn+", "bzr+",
            "http://", "https://", "file://",
            "./", "../", "/",
        )):
            stripped_lines.append(line)
            continue
        m = _REQ_LINE_RE.match(stripped)
        if m is None:
            # Unrecognised shape — leave it untouched.
            stripped_lines.append(line)
            continue
        pkg = m.group("pkg")
        marker = (m.group("marker") or "").strip()
        new_line = pkg if not marker else f"{pkg} {marker}"
        if new_line != stripped:
            changed = True
        stripped_lines.append(new_line)

    if not changed:
        return None

    # Preserve trailing newline if the original had one.
    new_content = "\n".join(stripped_lines)
    if existing.endswith("\n"):
        new_content += "\n"

    return PatchBlock(
        operation=OperationType.REPLACE_BLOCK,
        file=manifest_rel,
        search=existing,
        replace=new_content,
    )


# ---------------------------------------------------------------------------
# R3 — Security finding autofix
# ---------------------------------------------------------------------------

def _try_security_autofix(
    diag: dict[str, Any],
    workspace_path: str,
    *,
    mutated_files: Optional[set[str]] = None,
) -> Optional[PatchBlock]:
    """Dispatch security-finding diagnostics through the rule registry.

    The diagnostic ``error_code`` is shaped ``SCANNER:RULE_ID`` (built by
    harness/security.py::_findings_to_diagnostics). Only diagnostics with
    such a prefix are eligible. ``mutated_files`` (when supplied) lists
    relative file paths that earlier autofixes in the same loop already
    changed — Layer-1 semgrep dispatchers refuse to emit line-coordinate
    patches against them.
    """
    error_code = str(diag.get("error_code", "") or "")
    if ":" not in error_code:
        return None
    scanner, _, rule_id = error_code.partition(":")
    scanner = scanner.upper()
    rule_id = rule_id.upper()

    fix_fn = _SECURITY_FIX_TABLE.get(scanner)
    if fix_fn is None:
        return None
    if scanner == "SEMGREP":
        return _fix_semgrep(rule_id, diag, workspace_path, mutated_files=mutated_files)
    return fix_fn(rule_id, diag, workspace_path)


def _fix_bandit(
    rule_id: str,
    diag: dict[str, Any],
    workspace_path: str,
) -> Optional[PatchBlock]:
    """Bandit-specific autofix dispatch."""
    file = str(diag.get("file", "") or "")
    if not file:
        return None
    rel_file = _relative_to_workspace(file, workspace_path)
    if rel_file is None:
        return None
    file_abs = os.path.join(workspace_path, rel_file)
    if not os.path.isfile(file_abs):
        return None

    # errors="replace" so a Unicode-decode failure doesn't dynamite the
    # autofix path (audit §6.6).
    try:
        with open(file_abs, "r", encoding="utf-8", errors="replace") as fh:
            source = fh.read()
    except OSError:
        return None

    line_no = int(diag.get("line", 0) or 0)
    if line_no <= 0:
        return None
    lines = source.splitlines(keepends=True)
    if line_no > len(lines):
        return None
    target = lines[line_no - 1]
    naked = target.rstrip("\n").rstrip("\r")

    if rule_id == "B201":
        # Flask app.run(debug=True) — flip to False
        if "debug=True" not in naked:
            return None
        new = naked.replace("debug=True", "debug=False")
        return PatchBlock(
            operation=OperationType.REPLACE_BLOCK,
            file=rel_file,
            search=naked,
            replace=new,
        )

    if rule_id == "B602":
        # subprocess(..., shell=True) — only safe to flip when the first
        # positional arg is already a list literal. String args need
        # shell escaping that we cannot synthesise.
        if "shell=True" not in naked:
            return None
        # Heuristic: look for "[ ... ]" before the shell=True keyword.
        # We don't try to fully parse — false negatives are fine, false
        # positives (string args getting flipped) are NOT.
        if not re.search(r"\[[^\]]*\]\s*,", naked):
            return None
        new = naked.replace("shell=True", "shell=False")
        return PatchBlock(
            operation=OperationType.REPLACE_BLOCK,
            file=rel_file,
            search=naked,
            replace=new,
        )

    return None


def _fix_gitleaks(
    rule_id: str,
    diag: dict[str, Any],
    workspace_path: str,
) -> Optional[PatchBlock]:
    """Gitleaks autofix: delete the offending line.

    NOTE: the plan also calls for adding ``<RULE_ID>=<placeholder>`` to
    .env.example. The patch-application API only supports one PatchBlock
    per dispatcher return, so we delete the line here; a follow-up
    enhancement could chain a second patch via apply_autofixes itself.
    Deleting is the security-critical move; the .env.example placeholder
    is a developer-experience nicety.
    """
    file = str(diag.get("file", "") or "")
    if not file:
        return None
    rel_file = _relative_to_workspace(file, workspace_path)
    if rel_file is None:
        return None
    file_abs = os.path.join(workspace_path, rel_file)
    if not os.path.isfile(file_abs):
        return None
    # errors="replace" so a Unicode-decode failure doesn't dynamite the
    # autofix path (audit §6.6).
    try:
        with open(file_abs, "r", encoding="utf-8", errors="replace") as fh:
            source = fh.read()
    except OSError:
        return None

    line_no = int(diag.get("line", 0) or 0)
    if line_no <= 0:
        return None
    lines = source.splitlines(keepends=True)
    if line_no > len(lines):
        return None

    target = lines[line_no - 1]
    naked = target.rstrip("\n").rstrip("\r")
    if not naked.strip():
        return None
    # Use REPLACE_LINE_RANGE with empty content to delete the line by
    # coordinate. The earlier substring-based DELETE_BLOCK approach (a)
    # left a stray blank line behind because ``naked`` excluded the EOL
    # but the EOL was never deleted, and (b) overcounted when ``naked``
    # appeared as a substring inside another line.
    return PatchBlock(
        operation=OperationType.REPLACE_LINE_RANGE,
        file=rel_file,
        line=line_no,
        end_line=line_no,
        replace="",
    )


_TRIVY_FIXED_VERSION_RE = re.compile(r"upgrade to\s+([0-9][\w.\-+]*)")
# Trivy's SecurityFinding.message starts with "<pkg> <installed>: <title>".
# At fix time the diagnostic is usually wrapped with a "[SECURITY ...] ...
# in <file>:<line>: " prefix; the wrapper-less form is also valid (some
# callers pass the bare message). We accept BOTH:
#   * anchored at start-of-string (raw SecurityFinding.message), OR
#   * immediately after a ``: `` boundary (the wrapper's ":<line>: pkg…").
# Variable-width alternation in lookbehind is fine here because each
# branch is fixed-width.
_PKG_FROM_TRIVY_MESSAGE_RE = re.compile(
    r"(?:^|(?<=: ))(?P<pkg>[\w@./-]+)\s+(?P<ver>[\w.\-+]+):"
)


def _fix_trivy(
    rule_id: str,
    diag: dict[str, Any],
    workspace_path: str,
) -> Optional[PatchBlock]:
    """Trivy autofix: bump a version pin when a FixedVersion is known.

    The trivy parser packs ``"upgrade to X"`` into the message string
    when ``FixedVersion`` is non-empty. We extract that, parse the
    package + installed version out of the message prefix, locate the
    pin in the target manifest, and emit a REPLACE_BLOCK.
    """
    file = str(diag.get("file", "") or "")
    if not file:
        return None
    rel_file = _relative_to_workspace(file, workspace_path)
    if rel_file is None:
        return None
    file_abs = os.path.join(workspace_path, rel_file)
    if not os.path.isfile(file_abs):
        return None

    message = str(diag.get("message", "") or "")
    fix_match = _TRIVY_FIXED_VERSION_RE.search(message)
    if not fix_match:
        return None
    fixed_version = fix_match.group(1)

    pkg_match = _PKG_FROM_TRIVY_MESSAGE_RE.search(message)
    if not pkg_match:
        return None
    package = pkg_match.group("pkg")
    installed = pkg_match.group("ver")

    # errors="replace" so a Unicode-decode failure doesn't dynamite the
    # autofix path (audit §6.6).
    try:
        with open(file_abs, "r", encoding="utf-8", errors="replace") as fh:
            source = fh.read()
    except OSError:
        return None

    candidate = _find_version_pin(file_abs, source, package, installed, fixed_version)
    if candidate is None:
        return None
    search, replace = candidate
    if source.count(search) != 1:
        return None
    return PatchBlock(
        operation=OperationType.REPLACE_BLOCK,
        file=rel_file,
        search=search,
        replace=replace,
    )


def _find_version_pin(
    file_abs: str,
    source: str,
    package: str,
    installed: str,
    fixed: str,
) -> Optional[tuple[str, str]]:
    """Return (search, replace) for bumping ``package`` in this manifest."""
    name = os.path.basename(file_abs).lower()
    if name == "package.json":
        # JSON: "package": "installed" → "package": "fixed"
        try:
            data = json.loads(source)
        except (json.JSONDecodeError, ValueError):
            return None
        # Look for the package in any of the dep buckets to confirm it's present.
        if not _package_in_npm_manifest(data, package, installed):
            return None
        # Build search using the literal JSON spelling. We use the
        # human-friendly form (with quotes) so the patcher's exact-match
        # against the file content lands. Handle both "1.0.0" and "^1.0.0".
        # Try the bare version first, then with common prefix sigils.
        for prefix in ("", "^", "~", ">=", ">"):
            search = f'"{package}": "{prefix}{installed}"'
            if search in source:
                replace = f'"{package}": "{prefix}{fixed}"'
                return search, replace
        return None
    if name == "requirements.txt":
        # pip: package==installed → package==fixed
        for sep in ("==", "~=", ">="):
            search = f"{package}{sep}{installed}"
            if search in source:
                return search, f"{package}{sep}{fixed}"
        return None
    return None


def _package_in_npm_manifest(
    data: dict[str, Any],
    package: str,
    installed: str,
) -> bool:
    for bucket in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
        deps = data.get(bucket)
        if not isinstance(deps, dict):
            continue
        if package not in deps:
            continue
        # The pin may be "1.0.0" or "^1.0.0" or "~1.0.0" — accept any
        # that contains the installed substring.
        pin = str(deps[package])
        if installed in pin:
            return True
    return False


def _fix_semgrep(
    rule_id: str,
    diag: dict[str, Any],
    workspace_path: str,
    *,
    mutated_files: Optional[set[str]] = None,
) -> Optional[PatchBlock]:
    """Two-layer semgrep autofix dispatcher.

    Layer 1 — scanner-suggested fix. Semgrep's JSON ships an
    ``extra.rendered_fix`` (or ``extra.fix``) string for any rule whose
    author wrote an autofix template, plus a ``start.line``/
    ``end.line`` range. ``harness.security`` propagates those into the
    diagnostic; here we translate the pair into a
    ``REPLACE_LINE_RANGE`` PatchBlock pinned to the current file's
    sha256. Layer 1 is preferred when present because the fix is
    authored by the rule itself.

    Layer 2 — local rule table. For absence-based rules whose authors
    never shipped an autofix template (``missing-user``,
    ``missing-workdir``, ``missing-healthcheck``, …),
    ``harness.security_fix_rules`` looks up the rule_id in
    ``harness/security_fix_rules.yaml`` (with per-workspace overrides)
    and emits an ``INSERT_AT_LINE`` patch with the deterministic fix.

    Either layer's miss returns ``None`` so the diagnostic continues to
    the LLM repair loop — never blocks a finding from being fixed.

    ``rule_id`` is kept for parity with the other fix dispatchers; the
    rule-table lookup uses the diag's ``error_code`` instead so it can
    handle the scanner-specific normalisation in one place.
    """
    del rule_id  # rule-table lookup re-extracts from diag.error_code
    file = str(diag.get("file", "") or "")
    if not file:
        return None
    rel_file = _relative_to_workspace(file, workspace_path)
    if rel_file is None:
        return None
    file_abs = os.path.join(workspace_path, rel_file)
    if not os.path.isfile(file_abs):
        return None

    # --- Layer 1 — scanner-suggested fix --------------------------------
    fix = diag.get("fix")
    if isinstance(fix, str) and fix:
        # Skip Layer-1 if an earlier autofix in THIS loop already mutated
        # the file: the diagnostic's start_line/end_line were captured
        # before that mutation and are now stale. The hash gate is no
        # protection — sha256_file_bytes() below captures the POST-mutation
        # bytes, so the gate would pass while writing to the wrong lines.
        if mutated_files and rel_file in mutated_files:
            logger.debug(
                "[autofix] Skipping semgrep Layer-1 for %s: file already mutated this round.",
                rel_file,
            )
        else:
            try:
                start_line = int(diag.get("line", 0) or 0)
                end_line = int(diag.get("end_line", 0) or 0)
            except (TypeError, ValueError):
                start_line = end_line = 0
            if start_line >= 1 and end_line >= start_line:
                from harness.patcher import sha256_file_bytes
                file_hash = sha256_file_bytes(file_abs) or ""
                return PatchBlock(
                    operation=OperationType.REPLACE_LINE_RANGE,
                    file=rel_file,
                    line=start_line,
                    end_line=end_line,
                    content=fix.rstrip("\n"),
                    expected_file_hash=file_hash,
                )

    # --- Layer 2 — local rule table -------------------------------------
    try:
        from harness.security_fix_rules import try_rule_table_fix
        layer2 = try_rule_table_fix(diag, workspace_path, scanner="SEMGREP")
        if layer2 is not None:
            return layer2
    except Exception as exc:  # noqa: BLE001 — rule table must not break autofix
        logger.warning(
            "[autofix] Layer-2 rule lookup raised %r — falling through to LLM.",
            exc,
        )

    return None


_SECURITY_FIX_TABLE: dict[str, Any] = {
    "BANDIT": _fix_bandit,
    "GITLEAKS": _fix_gitleaks,
    "GITLEAKS-FALLBACK": _fix_gitleaks,
    "TRIVY": _fix_trivy,
    "SEMGREP": _fix_semgrep,
}


# ---------------------------------------------------------------------------
# R6 — Web asset reference fix dispatcher
# ---------------------------------------------------------------------------

WEB_ASSET_ERROR_CODE = "WEB_ASSET_REF"


def _try_asset_reference_fix(
    diag: dict[str, Any],
    workspace_path: str,
) -> Optional[PatchBlock]:
    """Rewrite a broken local asset reference to its suggested path.

    Triggered by lintgate's web-asset scanner via error_code WEB_ASSET_REF.
    Two-step safety:
      1. A suggested_path must exist (the scanner only attaches one when
         the basename match is unique in the workspace).
      2. The raw_reference must appear exactly once in the referring file,
         so REPLACE_BLOCK has an unambiguous anchor.

    Returns None when either condition fails — the LLM repair loop then
    gets the diagnostic with full file context and can choose between
    fixing the path or creating the missing asset.
    """
    if str(diag.get("error_code", "")) != WEB_ASSET_ERROR_CODE:
        return None

    raw_ref = diag.get("raw_reference") or ""
    suggested = diag.get("suggested_path") or ""
    if not raw_ref or not suggested:
        return None
    if raw_ref == suggested:
        # Scanner shouldn't suggest itself, but guard against pathological
        # inputs that would produce a no-op patch.
        return None

    file = str(diag.get("file") or "")
    if not file:
        return None
    rel_file = _relative_to_workspace(file, workspace_path)
    if rel_file is None:
        return None
    file_path = os.path.join(workspace_path, rel_file)
    if not os.path.isfile(file_path):
        return None

    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
            source = fh.read()
    except OSError:
        return None

    # Demand a unique occurrence of raw_ref so the rewrite is unambiguous.
    # If the string appears multiple times (e.g. one HTML referencing the
    # same broken path in two <link> tags) we punt to the LLM rather than
    # risk rewriting the wrong one.
    if source.count(raw_ref) != 1:
        return None

    return PatchBlock(
        operation=OperationType.REPLACE_BLOCK,
        file=rel_file,
        search=raw_ref,
        replace=suggested,
    )


def web_asset_diagnostics_to_standard(
    web_asset_errors: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert lintgate's web_asset_errors dicts to the standard diagnostic
    shape consumed by apply_autofixes.

    Called from the bridge in repair_node so R6 sees these alongside compiler
    diagnostics in the same dispatcher loop.
    """
    out: list[dict[str, Any]] = []
    for err in web_asset_errors or []:
        out.append({
            "file": err.get("referring_file", ""),
            "line": err.get("line", 0),
            "column": err.get("column", 0),
            "error_code": WEB_ASSET_ERROR_CODE,
            "message": (
                f"unresolved asset reference '{err.get('raw_reference', '')}'"
                + (f" (did you mean '{err['suggested_path']}'?)"
                   if err.get("suggested_path") else "")
            ),
            "severity": "error",
            "raw_reference": err.get("raw_reference", ""),
            "suggested_path": err.get("suggested_path"),
        })
    return out
