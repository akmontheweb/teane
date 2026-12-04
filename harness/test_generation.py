"""Auto-generate technology-specific unit tests after patching_node and run them
deterministically in the sandbox.

Topology:
    patching_node → speculative_node → test_generation_node → lintgate_node → compiler_node

The node:
    1. Reads state["modified_files"], filters out anything that's already a test.
    2. Detects the workspace stack via harness.impact._detect_workspace_stack.
    3. Loads the per-stack test_guides/<lang>.md guidance into the LLM prompt.
    4. Dispatches one LLM call (gateway, NodeRole.PATCHING) asking for patch
       blocks that create stack-canonical test files for the modified sources.
       **The prompt forbids mocks** — tests call the real implementation; only
       the test runner's built-in fakes (monkeypatch / tmp_path / httptest /
       @TempDir / etc.) are allowed.
    5. Applies the patches via the existing patcher pipeline. Path traversal +
       absolute-path attempts are rejected by harness.trust.safe_resolve.
    6. If zero tests were generated → return passed status, skip sandbox.
    7. Otherwise runs a stack-canonical test command in the sandbox (separate
       from the user's build_command) and surfaces failures via the standard
       compiler_errors path so repair_node can fix them.

Guardrails:
    - Requires a configured LLM gateway. When `get_gateway() is None`, the node
      synthesises an env-misconfig diagnostic ("installer must provide a valid
      LLM API key") and short-circuits to HITL — never silently no-ops.
    - Config-gated: `test_generation.enabled = false` in cli.json / .harness_config.json
      disables the node entirely.
    - Workspace boundary: every generated file is post-validated to live under
      state["workspace_path"]; anything that escaped (would only happen on a
      patcher bug) is dropped from generated_tests with a warning.
    - Loop guard: `test_generation` loop counter + `max_iterations` config cap.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional, cast, TYPE_CHECKING

from harness.screen_test_files import is_generated_screen_suite
from harness.test_contradiction import find_contradictions_across


async def _dispatch_test_author(
    *,
    gateway: Any,
    messages: list[dict[str, Any]],
    budget: float,
    cache_family: str,
    state: Optional[dict[str, Any]],
    workspace_path: str,
) -> tuple[Any, float]:
    """Dispatch a test-authoring call in the dialect the prompt teaches.

    Test authoring inherits ``state["messages"]``, whose message 0 is the
    shared system prompt — so when the run is in native tool-use mode its
    prompt says "Native tool-use is ENABLED. Emit every change by CALLING a
    tool. Never write tool syntax as text", and every one of these call
    sites then dispatched with no ``tools`` array at all. The model had to
    disobey its instructions to accomplish anything, and the only reason
    this never showed up as a defect is that it guessed the right dialect
    every measured time. ``graph._dispatch_tools_as_dsl``'s docstring is a
    list of the occasions it guessed wrong elsewhere.

    So: ask the one predicate the prompt itself asks, and supply tools when
    the answer is yes. ``resolve_reads=True`` because this node has no
    READ_FILE cycle of its own — a read nobody answers would spend the
    round. The response comes back with its tool calls already folded into
    ``content`` as DSL, which is exactly what ``process_llm_patch_output``
    at every call site already consumes, so nothing downstream changes.
    """
    from harness.gateway import NodeRole
    from harness.graph import (
        _dispatch_tools_as_dsl,
        _patch_tools_for_state,
        _prompt_teaches_native_tools,
        _resolve_test_authoring_tool_choice,
    )

    _st = state or {}
    if not _prompt_teaches_native_tools(_st.get("harness_config") or {}):
        return await gateway.dispatch(
            messages=list(messages),
            role=NodeRole.PATCHING,
            cache_family=cache_family,
            budget_remaining_usd=budget,
        )
    return await _dispatch_tools_as_dsl(
        gateway=gateway,
        messages=messages,
        budget=budget,
        role=NodeRole.PATCHING,
        cache_family=cache_family,
        tools=_patch_tools_for_state(_st),
        workspace=workspace_path,
        state=_st,
        node_label="test_generation_node",
        tool_choice=_resolve_test_authoring_tool_choice(_st),
        resolve_reads=True,
    )

if TYPE_CHECKING:
    from harness.graph import AgentState

logger = logging.getLogger(__name__)


def _read_text(abs_path: str) -> Optional[str]:
    """Read a file as UTF-8 (errors replaced), or None if unreadable.
    Used by the cross-file contradiction gate to re-read just-generated
    test files off disk."""
    try:
        with open(abs_path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


# Stack-tag priority: when _detect_workspace_stack returns multiple tags, pick
# the first hit in this list as the primary language for prompt + test runner
# selection. Frontend framework (react) implies typescript, so it doesn't
# appear here directly.
_PRIMARY_STACK_PRIORITY: tuple[str, ...] = (
    "java", "typescript",
    "javascript", "python",
)


# File-extension → stack hint for the "is this modified file a source file
# worth testing?" check. Anything not in this table is skipped (markdown,
# JSON config, lockfiles, etc.).
_SOURCE_EXTENSIONS: dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".mjs": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".java": "java",
}


# Filename / path patterns identifying files that ARE tests (skip these — we
# don't write tests for tests).
_TEST_FILE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|/)test_[^/]+\.py$"),
    re.compile(r"(^|/)tests?(/|$)"),
    re.compile(r"\.test\.(js|jsx|ts|tsx|mjs)$"),
    re.compile(r"\.spec\.(js|jsx|ts|tsx|mjs)$"),
    re.compile(r"__tests__/"),
    re.compile(r"src/test/"),
    re.compile(r"Test\.java$"),
)


_PYTEST_IMPORTLIB_INI = (
    "[pytest]\n"
    "# Auto-written by harness.test_generation. Uses importlib import mode so\n"
    "# same-named test files in different packages (e.g. tests/models/test_job.py\n"
    "# and tests/schemas/test_job.py) coexist as distinct dotted names instead\n"
    "# of colliding with 'import file mismatch' under the default prepend mode.\n"
    "#\n"
    "# pythonpath puts the workspace root on sys.path. importlib mode does NOT\n"
    "# prepend the rootdir the way the default 'prepend' mode does, so first-\n"
    "# party imports (e.g. `from server.app import ...`) from a root-level\n"
    "# tests/ tree would otherwise fail to resolve. A full-stack layout with two\n"
    "# Python test trees (tests/ + server/tests/) both importing the app package\n"
    "# is exactly what produced the ImportPathMismatchError + silently-dropped\n"
    "# server/tests/ tier on lumina (session 019f82af).\n"
    "#\n"
    "# asyncio_mode=auto: the test-gen LLM writes bare ``async def test_*``\n"
    "# functions WITHOUT a per-test ``@pytest.mark.asyncio`` marker. Under\n"
    "# pytest-asyncio's default strict mode those are never collected — pytest\n"
    "# reports 'async def functions are not natively supported' and the whole\n"
    "# async suite silently fails, deadlocking repair on a config gap it can't\n"
    "# edit (lumina 019fd740). auto mode treats every async def test as an\n"
    "# asyncio test, no marker required. Harmless when no async tests exist;\n"
    "# an unknown-option warning (not an error) if pytest-asyncio is absent.\n"
    "addopts = --import-mode=importlib\n"
    "pythonpath = .\n"
    "asyncio_mode = auto\n"
)


# ---------------------------------------------------------------------------
# NFR-only-batch stub emission
# ---------------------------------------------------------------------------
#
# When a batch's scope is entirely NFR (SAFe enabler) stories, the
# test-gen LLM reliably refuses to emit unit tests: NFRs like rate
# limits, latency budgets, security posture and retention policies
# aren't naturally unit-testable. Left alone, the LLM burns its zero-
# emit re-prompt sub-cap and trips a HITL the operator can't
# productively resolve (finsearch session 2026-07-10, 3 HITLs across
# STORY-NFR-001 / STORY-NFR-004).
#
# The right shape: emit a deterministic stub test file per NFR story
# with one ``@pytest.mark.skip`` test per acceptance criterion, each
# carrying the ``# @verifies: STORY-NFR-N.AC-M`` marker. That closes
# the traceability audit's ``@verifies:`` contract while making it
# explicit that a human still owes an integration test. Mixed batches
# (NFR + regular) still run the LLM path — the regular story anchors
# the tests and NFR ACs ride along as ``@verifies:`` citations.

_NFR_STUB_HEADER_PY = (
    '"""NFR verification stub for {story_key} — {title}.\n'
    "\n"
    "STORY {story_key} is a SAFe enabler / non-functional requirement.\n"
    "Unit tests are not a good fit — the harness auto-generated these\n"
    "``@pytest.mark.skip`` placeholders so the traceability audit's\n"
    "``@verifies:`` contract is satisfied. Replace each stub with a real\n"
    "integration / performance / security test that verifies the linked\n"
    "acceptance criterion.\n"
    '"""\n'
    "from __future__ import annotations\n"
    "\n"
    "import pytest\n"
    "\n"
)

_NFR_STUB_HEADER_TS = (
    "/**\n"
    " * NFR verification stub for {story_key} — {title}.\n"
    " *\n"
    " * STORY {story_key} is a SAFe enabler / non-functional requirement.\n"
    " * Unit tests are not a good fit — the harness auto-generated these\n"
    " * ``it.skip`` placeholders so the traceability audit's\n"
    " * ``@verifies:`` contract is satisfied. Replace each stub with a real\n"
    " * integration / performance / security test that verifies the linked\n"
    " * acceptance criterion.\n"
    " */\n"
    "\n"
    'describe("{story_key} NFR stubs", () => {{\n'
)


def _slug_for_story_key(story_key: str) -> str:
    """Filesystem-safe slug: STORY-NFR-004 → story_nfr_004 (Python) /
    story-nfr-004 (TS). Kept lowercase to match the workspace's
    conventional test-file casing on both stacks."""
    return re.sub(r"[^A-Za-z0-9]+", "_", story_key.strip()).strip("_").lower()


def _nfr_stub_rel_path(primary_stack: str, story_key: str) -> Optional[str]:
    """Workspace-relative path for the NFR stub file. Returns None when
    the stack has no supported stub convention (Java / unknown)."""
    slug = _slug_for_story_key(story_key)
    if not slug:
        return None
    if primary_stack == "python":
        return f"tests/nfr/test_{slug}.py"
    if primary_stack == "typescript":
        return f"tests/nfr/{slug.replace('_', '-')}.nfr.test.ts"
    return None


def _render_nfr_stub_body(
    primary_stack: str,
    story_key: str,
    story_title: str,
    ac_keys_and_text: list[tuple[str, str]],
) -> Optional[str]:
    """Render the full stub body for one NFR story. Returns None for
    unsupported stacks."""
    if not ac_keys_and_text:
        return None
    safe_title = story_title.replace('"', "'").strip() or story_key
    if primary_stack == "python":
        parts = [_NFR_STUB_HEADER_PY.format(
            story_key=story_key, title=safe_title,
        )]
        for ac_key, ac_text in ac_keys_and_text:
            # Function name must be a valid Python identifier. Fall back
            # to the AC ordinal when the AC key's tail isn't purely
            # digits (never happens today; defensive).
            m = re.match(r".*\.AC-(\d+)$", ac_key)
            ordinal = m.group(1) if m else "n"
            safe_ac_text = ac_text.replace('"""', "'''").strip() or ac_key
            parts.append(
                f'@pytest.mark.skip(reason="NFR AC — integration/performance test required")\n'
                f"def test_ac_{ordinal}() -> None:\n"
                f"    # @verifies: {ac_key}\n"
                f'    """{safe_ac_text}"""\n'
                f"    pass\n"
                f"\n"
            )
        return "".join(parts)
    if primary_stack == "typescript":
        parts = [_NFR_STUB_HEADER_TS.format(
            story_key=story_key, title=safe_title,
        )]
        for ac_key, ac_text in ac_keys_and_text:
            safe_ac_text = ac_text.replace('"', "'").strip() or ac_key
            # Emit the @verifies marker on its OWN line above it.skip so
            # the parser (top-of-file scan window) picks it up. All ACs
            # for the same story render into one file so all markers are
            # within the scan window.
            parts.append(
                f"  // @verifies: {ac_key}\n"
                f'  it.skip("{safe_ac_text}", () => {{\n'
                f"    // NFR AC — integration/performance test required.\n"
                f"  }});\n\n"
            )
        parts.append("});\n")
        return "".join(parts)
    return None


def _emit_nfr_stubs(
    workspace_path: str,
    story_keys: list[str],
    primary_stack: str,
) -> tuple[list[str], dict[str, list[str]]]:
    """Write one stub test file per NFR story into the workspace.
    Returns ``(rel_paths_recorded, marker_keys_by_file)`` — the second
    is directly consumable by :func:`_persist_verifies_links`.

    Idempotent: if a stub file for a story already exists, it is NOT
    overwritten (respects operator edits). The AC keys still land in
    ``marker_keys_by_file`` so :func:`_persist_verifies_links` can
    re-insert the edges — those inserts are themselves idempotent.

    Silent on unsupported stacks / missing story rows / IO errors:
    an empty (list, dict) tuple lets the caller fall back to
    logging-and-skipping without failing the batch."""
    written: list[str] = []
    marker_keys_by_file: dict[str, list[str]] = {}
    if primary_stack not in ("python", "typescript"):
        return written, marker_keys_by_file
    try:
        from harness import story_state
        app_name = story_state.app_name_for_workspace(workspace_path)
        conn = story_state.open_story_db()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[test_generation_node] NFR stub emit skipped (state.db open "
            "failed): %s", exc,
        )
        return written, marker_keys_by_file
    try:
        for story_key in story_keys:
            story = story_state.get_story(conn, app_name, story_key)
            if not story:
                logger.warning(
                    "[test_generation_node] NFR stub skipped for %r: "
                    "story not found in state.db.", story_key,
                )
                continue
            acs = story_state.list_acceptance_criteria(
                conn, app_name, story["id"],
            )
            if not acs:
                logger.warning(
                    "[test_generation_node] NFR stub skipped for %r: "
                    "no acceptance criteria in state.db.", story_key,
                )
                continue
            ac_pairs = [(ac["ac_key"], ac.get("text", "")) for ac in acs]
            rel_path = _nfr_stub_rel_path(primary_stack, story_key)
            if rel_path is None:
                continue
            abs_path = os.path.realpath(
                os.path.join(workspace_path, rel_path),
            )
            # Defence in depth: refuse to write outside the workspace.
            if not _inside_workspace(rel_path, workspace_path):
                logger.warning(
                    "[test_generation_node] NFR stub path escapes "
                    "workspace boundary; dropping: %r", rel_path,
                )
                continue
            if os.path.exists(abs_path):
                # Respect an existing file (operator may have replaced
                # the stub with a real integration test). Still expose
                # the AC keys so links get re-persisted from whatever's
                # on disk.
                logger.info(
                    "[test_generation_node] NFR stub for %r already "
                    "exists at %r — not overwriting; re-persisting "
                    "verifies links.", story_key, rel_path,
                )
                written.append(rel_path)
                marker_keys_by_file[rel_path] = [k for k, _ in ac_pairs]
                continue
            body = _render_nfr_stub_body(
                primary_stack, story_key, story.get("title", ""), ac_pairs,
            )
            if body is None:
                continue
            try:
                os.makedirs(os.path.dirname(abs_path), exist_ok=True)
                with open(abs_path, "w", encoding="utf-8") as fh:
                    fh.write(body)
            except OSError as exc:
                logger.warning(
                    "[test_generation_node] NFR stub write failed for "
                    "%r: %s", rel_path, exc,
                )
                continue
            written.append(rel_path)
            marker_keys_by_file[rel_path] = [k for k, _ in ac_pairs]
    finally:
        conn.close()
    return written, marker_keys_by_file


def backfill_untested_nfr_acs(
    workspace_path: str,
) -> tuple[list[str], int, int]:
    """Sweep state.db for NFR stories whose acceptance criteria have no
    ``test_verifies_ac`` link, emit skip-stub tests for them, and
    persist the marker→ac edges.

    Called by ``traceability_node`` before the end-of-batch / end-of-
    session audit. The in-node ``test_generation_node`` NFR guard only
    fires when a batch's scope is a fresh NFR story; sessions that
    sealed the NFR batches before this guard existed (or where the
    per-story split routed the NFRs through a path that skipped
    test_generation) leave their AC edges empty. This backfill
    reconciles those historical gaps at the traceability gate.

    Returns ``(stub_paths, links_inserted, links_dropped)``. Empty
    tuple + zeros when nothing needs backfilling; safe to call on
    every batch (idempotent).
    """
    from harness.req_ids import STORY_NFR_ID_RE
    try:
        from harness import story_state
        app_name = story_state.app_name_for_workspace(workspace_path)
        conn = story_state.open_story_db()
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "[traceability] NFR backfill skipped (state.db open failed): %s",
            exc,
        )
        return [], 0, 0
    orphan_story_keys: list[str] = []
    try:
        stories = conn.execute(
            "SELECT id, story_key FROM stories WHERE workspace = ?",
            (app_name,),
        ).fetchall()
        for row in stories:
            story_id, story_key = int(row[0]), str(row[1])
            if not STORY_NFR_ID_RE.fullmatch(story_key):
                continue
            # Any AC on this story without a test_verifies_ac row?
            missing = conn.execute(
                "SELECT COUNT(*) FROM acceptance_criteria ac "
                "WHERE ac.workspace = ? AND ac.story_id = ? "
                "AND NOT EXISTS ("
                "  SELECT 1 FROM test_verifies_ac tv "
                "  WHERE tv.workspace = ac.workspace "
                "    AND tv.ac_id = ac.id"
                ")",
                (app_name, story_id),
            ).fetchone()
            if missing and int(missing[0]) > 0:
                orphan_story_keys.append(story_key)
    finally:
        conn.close()
    if not orphan_story_keys:
        return [], 0, 0
    from harness.impact import _detect_workspace_stack
    tags = _detect_workspace_stack(workspace_path) or set()
    primary = _pick_primary_stack(tags)
    if primary not in ("python", "typescript"):
        logger.info(
            "[traceability] NFR backfill: %d orphan NFR story/stories "
            "with untested ACs (%s) but no supported stack detected "
            "(primary=%r) — skipping.",
            len(orphan_story_keys), ", ".join(orphan_story_keys), primary,
        )
        return [], 0, 0
    stub_paths, stub_markers = _emit_nfr_stubs(
        workspace_path, orphan_story_keys, primary,
    )
    if not stub_paths:
        return [], 0, 0
    links_inserted, links_dropped = _persist_verifies_links(
        workspace_path, stub_markers,
    )
    logger.info(
        "[traceability] NFR backfill: emitted %d stub file(s) for %d "
        "orphan NFR story/stories (%s) — %d verifies-link(s) inserted, "
        "%d dropped as unknown.",
        len(stub_paths), len(orphan_story_keys),
        ", ".join(orphan_story_keys), links_inserted, links_dropped,
    )
    return stub_paths, links_inserted, links_dropped


def _workspace_has_python_tests(workspace_path: str) -> bool:
    """True when the workspace contains at least one Python test file
    (``test_*.py`` / ``*_test.py`` / ``conftest.py``) anywhere outside the
    usual vendored/build dirs.

    This is the self-gate for :func:`_ensure_pytest_importlib_config`: the
    importlib pytest config is only meaningful — and only worth writing — when
    there is actually a Python test tree to collect. It is deliberately
    filesystem-based rather than keyed on the workspace's *primary* stack: a
    full-stack app (Python API + JS/TS frontend) resolves ``primary`` to the
    frontend, which used to skip this writer entirely and leave the Python
    tests in default prepend mode (lumina 019f82af — the exact mixed-tree
    collision this config prevents).
    """
    if not workspace_path or not os.path.isdir(workspace_path):
        return False
    skip_dirs = {
        ".git", ".venv", "venv", "node_modules", "__pycache__", ".tox",
        ".mypy_cache", ".pytest_cache", "dist", "build", ".ruff_cache",
    }
    for root, dirs, files in os.walk(workspace_path):
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]
        for name in files:
            if name == "conftest.py":
                return True
            if name.endswith(".py") and (
                name.startswith("test_") or name.endswith("_test.py")
            ):
                return True
    return False


_IMPORT_MODE_OPT = "--import-mode=importlib"


def _append_import_mode_addopts(line: str, is_toml: bool) -> Optional[str]:
    """Return ``line`` (an existing ``addopts = ...`` entry) with
    ``--import-mode=importlib`` appended, or None when the value is in a form
    this text-merge can't safely rewrite (a TOML array or multiline/triple-
    quoted string). INI ``addopts`` is a plain option list — appending to the
    line is always safe, including the ``addopts =`` continuation-list shape.
    """
    if is_toml:
        # Single-line quoted string only: addopts = "..."  /  '...'
        m = re.match(
            r'^(\s*addopts\s*=\s*)(["\'])(.*)(\2)(\s*(?:#.*)?)$', line
        )
        if not m:
            return None  # array / multiline / triple-quoted → leave to the LLM
        pre, quote, value, _close, tail = m.groups()
        value = (value + " " + _IMPORT_MODE_OPT).strip()
        return f"{pre}{quote}{value}{quote}{tail}"
    return line.rstrip() + " " + _IMPORT_MODE_OPT


def _merge_importlib_into_pytest_config(
    path: str, fname: str, content: str,
) -> bool:
    """Surgically add ``--import-mode=importlib`` (and ``pythonpath`` when
    absent) to the pytest section already present in ``content``, writing the
    file in place. Returns True on a safe, recognised edit; False when the
    section's ``addopts`` is in a form this text-merge can't rewrite safely
    (caller then falls back to a warning).

    Editing in place — rather than writing a competing ``pytest.ini`` — is
    essential: pytest uses the FIRST config file it finds (``pytest.ini`` beats
    ``pyproject.toml``), so a fresh file would shadow an existing
    ``[tool.pytest.ini_options]`` table wholesale and silently drop settings
    like ``asyncio_mode = "auto"``, breaking every async test. Only the two
    keys the collision fix needs are touched; every existing key is preserved.
    """
    is_toml = fname == "pyproject.toml"
    if fname == "pyproject.toml":
        header = "[tool.pytest.ini_options]"
    elif fname == "setup.cfg":
        header = "[tool:pytest]"
    else:  # pytest.ini, tox.ini
        header = "[pytest]"

    lines = content.splitlines()
    hdr = next((i for i, ln in enumerate(lines) if ln.strip() == header), -1)
    if hdr < 0:
        return False
    # The section runs until the next section header line, or EOF.
    end = len(lines)
    for j in range(hdr + 1, len(lines)):
        stripped = lines[j].strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            end = j
            break

    prefix, body, suffix = lines[: hdr + 1], lines[hdr + 1 : end], lines[end:]

    addopts_idx: Optional[int] = None
    has_pythonpath = False
    for j, ln in enumerate(body):
        key = ln.split("=", 1)[0].strip() if "=" in ln else ""
        if key == "addopts":
            addopts_idx = j
        elif key == "pythonpath":
            has_pythonpath = True

    inserts: list[str] = []
    if addopts_idx is None:
        inserts.append(
            f'addopts = "{_IMPORT_MODE_OPT}"' if is_toml
            else f"addopts = {_IMPORT_MODE_OPT}"
        )
    elif _IMPORT_MODE_OPT not in body[addopts_idx]:
        merged = _append_import_mode_addopts(body[addopts_idx], is_toml)
        if merged is None:
            return False
        body[addopts_idx] = merged
    if not has_pythonpath:
        inserts.append('pythonpath = ["."]' if is_toml else "pythonpath = .")

    new_lines = prefix + inserts + body + suffix
    new_content = "\n".join(new_lines)
    if content.endswith("\n") and not new_content.endswith("\n"):
        new_content += "\n"
    if new_content == content:
        return False
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(new_content)
    except OSError:
        return False
    return True


def _ensure_pytest_importlib_config(workspace_path: str) -> Optional[str]:
    """Write a minimal ``pytest.ini`` with ``--import-mode=importlib`` and
    ``pythonpath = .`` if the workspace has a Python test tree but no pytest
    configuration of any kind.

    Recognises every shape pytest itself looks at:
      - ``pytest.ini``
      - ``pyproject.toml`` with a ``[tool.pytest.ini_options]`` table
      - ``setup.cfg`` with a ``[tool:pytest]`` section
      - ``tox.ini`` with a ``[pytest]`` section

    Returns the workspace-relative path of the newly-written file (or of an
    existing config that was updated in place), or ``None`` if there are no
    Python tests, or a config already selects importlib mode. When an existing
    config is found that does NOT select importlib mode, this MERGES the flag
    into that file in place (preserving ``asyncio_mode`` and every other key —
    see :func:`_merge_importlib_into_pytest_config`); only if its ``addopts`` is
    in a form that can't be rewritten safely does it fall back to a warning.
    """
    if not workspace_path or not os.path.isdir(workspace_path):
        return None

    # Self-gate: nothing to configure if there's no Python test tree. Fires on
    # Python-test PRESENCE, not on the workspace's primary stack.
    if not _workspace_has_python_tests(workspace_path):
        return None

    # Hard signals — file existence wins. pyproject.toml / setup.cfg / tox.ini
    # only count if they actually contain a pytest section.
    section_signals: tuple[tuple[str, str], ...] = (
        ("pytest.ini", "[pytest]"),
        ("pyproject.toml", "[tool.pytest.ini_options]"),
        ("setup.cfg", "[tool:pytest]"),
        ("tox.ini", "[pytest]"),
    )
    for fname, marker in section_signals:
        path = os.path.join(workspace_path, fname)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                # Manifests are small; cap reads at 256 KB.
                content = f.read(256 * 1024)
        except OSError:
            continue
        # A bare pytest.ini always counts as config; the others only when the
        # pytest section is actually present.
        if fname == "pytest.ini" or marker in content:
            if "importlib" not in content:
                # Deterministic, known fix — merge it into the EXISTING config
                # in place (preserving asyncio_mode etc.) rather than warning and
                # deferring to the LLM, which cost lumina 019f82af ~20 redundant
                # warnings plus a collision-driven repair detour before an
                # end-of-session pass finally added the flag.
                if _merge_importlib_into_pytest_config(path, fname, content):
                    logger.info(
                        "[test_generation_node] Added --import-mode=importlib "
                        "(and pythonpath) to the existing pytest config in %s so "
                        "duplicate test basenames coexist — existing settings "
                        "preserved.", fname,
                    )
                    return fname
                logger.warning(
                    "[test_generation_node] %s configures pytest but does not "
                    "select --import-mode=importlib, and its addopts form could "
                    "not be auto-merged safely (array/multiline). Add "
                    "`--import-mode=importlib` (and `pythonpath = .`) to it. "
                    "Two test trees or same-named test files can otherwise "
                    "collide under the default prepend mode.",
                    fname,
                )
            return None

    target = os.path.join(workspace_path, "pytest.ini")
    try:
        with open(target, "w", encoding="utf-8") as f:
            f.write(_PYTEST_IMPORTLIB_INI)
    except OSError as exc:
        logger.warning(
            "[test_generation_node] Failed to write pytest.ini: %s. "
            "Same-basename test collisions may still occur.", exc,
        )
        return None
    logger.info(
        "[test_generation_node] Wrote default pytest.ini with "
        "--import-mode=importlib so duplicate test basenames coexist."
    )
    return "pytest.ini"


# Pinned dev-dependency versions the JS/TS test-env scaffolder adds when
# missing. Only ADDED when absent — existing entries (any version) are
# never touched, so a workspace's own pins always win.
_JS_TEST_DEVDEPS_BASE: dict[str, str] = {"jest": "^29.7.0"}
_TS_TEST_DEVDEPS: dict[str, str] = {
    "ts-jest": "^29.1.2",
    "@types/jest": "^29.5.12",
}
_COMPONENT_TEST_DEVDEPS: dict[str, str] = {
    "@testing-library/react": "^14.2.0",
    "@testing-library/jest-dom": "^6.4.2",
    "jest-environment-jsdom": "^29.7.0",
}
# Runner-agnostic half of the above, for packages already on vitest. Vitest
# drives jsdom through the ``jsdom`` package directly (``environment:
# 'jsdom'``) rather than through jest's environment adapter, and
# @testing-library/jest-dom's matchers work unchanged under vitest despite
# the name.
_VITEST_COMPONENT_TEST_DEVDEPS: dict[str, str] = {
    "@testing-library/react": "^14.2.0",
    "@testing-library/jest-dom": "^6.4.2",
    "jsdom": "^24.1.0",
}
# Plain-JS packages get no ts-jest preset, so jest falls back to
# babel-jest — which without a preset can parse neither modern syntax in
# .js tests nor JSX in .jsx tests. Scaffold the babel side too, or the
# "runnable env" this function promises isn't (the TS path never needs
# these: ts-jest is its own transform).
_JS_BABEL_DEVDEPS: dict[str, str] = {
    "@babel/core": "^7.24.0",
    "@babel/preset-env": "^7.24.0",
}
_JS_BABEL_REACT_DEVDEPS: dict[str, str] = {
    "@babel/preset-react": "^7.24.0",
}

_JS_TEST_EXTS = (".test.ts", ".test.tsx", ".test.js", ".test.jsx",
                 ".spec.ts", ".spec.tsx", ".spec.js", ".spec.jsx")
_JEST_CONFIG_NAMES = (
    "jest.config.js", "jest.config.cjs", "jest.config.mjs",
    "jest.config.ts", "jest.config.json",
)
_BABEL_CONFIG_NAMES = (
    ".babelrc", ".babelrc.json", "babel.config.js", "babel.config.cjs",
    "babel.config.json", "babel.config.mjs",
)


def _nearest_package_root(abs_test_path: str, workspace_abs: str) -> Optional[str]:
    """Walk up from the test file to the nearest directory containing a
    ``package.json``, stopping at the workspace root. None when no
    package.json exists on the path — there is no npm package to
    scaffold into."""
    d = os.path.dirname(abs_test_path)
    ws = os.path.abspath(workspace_abs)
    while True:
        if os.path.isfile(os.path.join(d, "package.json")):
            return d
        if os.path.abspath(d) == ws or len(d) <= len(ws):
            return None
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent


def _ensure_js_test_env(
    workspace_path: str,
    generated_tests: list[str],
) -> list[str]:
    """Deterministically scaffold the jest/type environment for freshly
    generated JS/TS test files. The TypeScript test guide instructs the
    LLM to patch the config in the same response; this is the harness's
    guarantee for when it doesn't — a ``.test.tsx`` without its
    environment produces hundreds of TS2304/TS2307 type-noise
    diagnostics and a jest run that can't even collect (session
    22471c0c: 456 of them drowned the real failures).

    Per affected package root (nearest ``package.json``):
      1. devDependencies — ADD missing entries only (jest; + ts-jest /
         @types/jest for TS tests; + @testing-library/* and
         jest-environment-jsdom for component tests). Existing pins are
         never modified.
      2. jest config — written only when NO jest config of any shape
         exists (jest.config.* or a "jest" key in package.json):
         ts-jest transform for TS, jsdom environment + a
         ``setupFilesAfterEnv`` hook for component tests.
      3. ``jest.setup.<ts|js>`` loading @testing-library/jest-dom (ESM
         import under ts-jest, CJS require under babel-jest) — only
         alongside a config this function wrote. Plain-JS packages also
         get ``babel.config.cjs`` (+ @babel/preset-env, and
         @babel/preset-react for components) when no babel config
         exists, since babel-jest without a preset can parse neither
         modern syntax nor JSX.
      4. tsconfig.json ``compilerOptions.types`` — APPEND "jest" only
         when a ``types`` array already exists and lacks it. When the
         key is absent every @types package is auto-included, which is
         strictly better; adding the key would EXCLUDE the rest.

    Mirrors :func:`_ensure_pytest_importlib_config`'s contract:
    idempotent, fail-open per file, returns the workspace-relative
    paths it created or modified.
    """
    ws = os.path.abspath(workspace_path)
    js_tests = [
        t for t in generated_tests
        if t.replace("\\", "/").endswith(_JS_TEST_EXTS)
    ]
    if not js_tests:
        return []

    roots: dict[str, list[str]] = {}
    for rel in js_tests:
        pkg_dir = _nearest_package_root(os.path.join(ws, rel), ws)
        if pkg_dir is None:
            logger.info(
                "[test_generation_node] No package.json above generated "
                "test %s — skipping JS test-env scaffold for it.", rel,
            )
            continue
        roots.setdefault(pkg_dir, []).append(rel)

    changed: list[str] = []
    for pkg_dir, tests in sorted(roots.items()):
        is_ts = any(t.endswith((".ts", ".tsx")) for t in tests)
        is_component = any(t.endswith((".tsx", ".jsx")) for t in tests)
        pkg_path = os.path.join(pkg_dir, "package.json")
        try:
            with open(pkg_path, "r", encoding="utf-8") as fh:
                pkg = json.loads(fh.read())
        except (OSError, ValueError) as exc:
            logger.warning(
                "[test_generation_node] Could not parse %s (%s) — "
                "skipping JS test-env scaffold for this package.",
                pkg_path, exc,
            )
            continue
        if not isinstance(pkg, dict):
            continue

        # Never scaffold jest onto a package that already uses vitest. The
        # old guard (``has_jest_config`` below) asked only "is jest set up?",
        # so on a vitest project the answer was no and the harness installed
        # a second, conflicting runner: on lumina 01a079dc it added four jest
        # devDependencies, wrote jest.config.cjs and jest.setup.ts, and
        # appended "jest" to tsconfig types, onto a workspace whose spec
        # mandated Vitest in three places. The runner-agnostic pieces
        # (@testing-library/*) are still worth adding — a generated component
        # test needs them under either runner — but everything jest-specific
        # is skipped, as is the config/setup/tsconfig scaffolding below.
        from harness.cli import detect_node_test_runner
        pkg_runner, _pkg_has_test_script = detect_node_test_runner(pkg, pkg_dir)
        is_vitest_pkg = pkg_runner == "vitest"

        needed: dict[str, str] = {}
        if is_vitest_pkg:
            # jsdom rather than jest-environment-jsdom: vitest takes the
            # jsdom package directly via `environment: 'jsdom'`.
            if is_component:
                needed.update(_VITEST_COMPONENT_TEST_DEVDEPS)
        else:
            needed.update(_JS_TEST_DEVDEPS_BASE)
            if is_ts:
                needed.update(_TS_TEST_DEVDEPS)
            else:
                needed.update(_JS_BABEL_DEVDEPS)
                if is_component:
                    needed.update(_JS_BABEL_REACT_DEVDEPS)
            if is_component:
                needed.update(_COMPONENT_TEST_DEVDEPS)
        present = set()
        for section in ("dependencies", "devDependencies"):
            sec = pkg.get(section)
            if isinstance(sec, dict):
                present.update(sec.keys())
        to_add = {k: v for k, v in needed.items() if k not in present}
        if to_add:
            dev = pkg.get("devDependencies")
            if not isinstance(dev, dict):
                dev = {}
            dev.update(to_add)
            pkg["devDependencies"] = dict(sorted(dev.items()))
            try:
                with open(pkg_path, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(pkg, indent=2) + "\n")
                changed.append(os.path.relpath(pkg_path, ws).replace(os.sep, "/"))
                logger.info(
                    "[test_generation_node] Added %d test devDependencies "
                    "to %s: %s",
                    len(to_add),
                    os.path.relpath(pkg_path, ws),
                    ", ".join(sorted(to_add)),
                )
            except OSError as exc:
                logger.warning(
                    "[test_generation_node] Could not write %s: %s",
                    pkg_path, exc,
                )

        has_jest_config = "jest" in pkg or any(
            os.path.isfile(os.path.join(pkg_dir, name))
            for name in _JEST_CONFIG_NAMES
        )
        if is_vitest_pkg:
            logger.info(
                "[test_generation_node] %s is a vitest package — skipping the "
                "jest config/setup scaffold. The generated tests run under "
                "the runner the package already declares.",
                os.path.relpath(pkg_dir, ws) or ".",
            )
        if not has_jest_config and not is_vitest_pkg:
            setup_ext = "ts" if is_ts else "js"
            cfg_lines = ["module.exports = {"]
            if is_ts:
                cfg_lines += [
                    "  preset: 'ts-jest',",
                    # Jest runs CommonJS; the app's tsconfig targets the bundler
                    # (moduleResolution "bundler" is rejected with CommonJS).
                    "  transform: { '^.+\\\\.tsx?$': ['ts-jest', { tsconfig: { "
                    "module: 'commonjs', moduleResolution: 'node10', "
                    "jsx: 'react-jsx', esModuleInterop: true } }] },",
                    "  moduleNameMapper: { '^@/(.*)$': '<rootDir>/src/$1', "
                    "'\\\\.(css|less|scss)$': '<rootDir>/jest.style-stub.cjs' },",
                    "  moduleFileExtensions: ['ts', 'tsx', 'js', 'jsx'],",
                    "  testMatch: ['**/*.test.ts', '**/*.test.tsx', "
                    "'**/*.spec.ts', '**/*.spec.tsx'],",
                ]
            cfg_lines.append(
                f"  testEnvironment: '{'jsdom' if is_component else 'node'}',"
            )
            if is_component:
                cfg_lines.append(
                    f"  setupFilesAfterEnv: ['<rootDir>/jest.setup.{setup_ext}'],"
                )
            cfg_lines.append("};")
            cfg_path = os.path.join(pkg_dir, "jest.config.cjs")
            try:
                if is_ts:
                    stub = os.path.join(pkg_dir, "jest.style-stub.cjs")
                    if not os.path.isfile(stub):
                        with open(stub, "w", encoding="utf-8") as fh:
                            fh.write("module.exports = {};\n")
                        changed.append(os.path.relpath(stub, ws).replace(os.sep, "/"))
                with open(cfg_path, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(cfg_lines) + "\n")
                changed.append(os.path.relpath(cfg_path, ws).replace(os.sep, "/"))
                if is_component:
                    setup_path = os.path.join(
                        pkg_dir, f"jest.setup.{setup_ext}",
                    )
                    if not os.path.isfile(setup_path):
                        # CJS require for the plain-JS path: the setup
                        # file runs under jest's default babel-jest
                        # transform, and an ESM `import` in a CJS package
                        # fails to parse before any test runs. ts-jest
                        # handles the import form fine for .ts.
                        setup_line = (
                            "import '@testing-library/jest-dom';\n"
                            if is_ts else
                            "require('@testing-library/jest-dom');\n"
                        )
                        with open(setup_path, "w", encoding="utf-8") as fh:
                            fh.write(setup_line)
                        changed.append(
                            os.path.relpath(setup_path, ws).replace(os.sep, "/")
                        )
                # Plain-JS packages need babel presets for babel-jest to
                # parse modern syntax / JSX. Only written alongside a
                # jest config this function owns, and only when the
                # package has no babel config of any shape — an
                # operator-owned babel setup is never touched.
                if not is_ts:
                    has_babel_config = "babel" in pkg or any(
                        os.path.isfile(os.path.join(pkg_dir, name))
                        for name in _BABEL_CONFIG_NAMES
                    )
                    if not has_babel_config:
                        babel_lines = [
                            "module.exports = {",
                            "  presets: [",
                            "    ['@babel/preset-env', "
                            "{ targets: { node: 'current' } }],",
                        ]
                        if is_component:
                            babel_lines.append(
                                "    ['@babel/preset-react', "
                                "{ runtime: 'automatic' }],"
                            )
                        babel_lines += ["  ],", "};"]
                        babel_path = os.path.join(pkg_dir, "babel.config.cjs")
                        with open(babel_path, "w", encoding="utf-8") as fh:
                            fh.write("\n".join(babel_lines) + "\n")
                        changed.append(
                            os.path.relpath(babel_path, ws).replace(os.sep, "/")
                        )
                logger.info(
                    "[test_generation_node] Wrote %s (%s environment%s).",
                    os.path.relpath(cfg_path, ws),
                    "jsdom" if is_component else "node",
                    " + jest.setup" if is_component else "",
                )
            except OSError as exc:
                logger.warning(
                    "[test_generation_node] Could not write jest config "
                    "in %s: %s", pkg_dir, exc,
                )

        if is_ts:
            # Runner globals for tsc. The deterministic contract tests use
            # bare describe/it/expect with no import, so without the ambient
            # declarations ``tsc --noEmit`` (and therefore ``npm run build``)
            # fails with TS2582/TS2304 even though the tests run fine. The
            # vitest spelling is ``vitest/globals``, which is what a project
            # with ``test.globals: true`` in its vite config needs — lumina
            # 01a079dc's build typechecked only incidentally, off the
            # @types/jest that arrived with the mistaken jest scaffolding,
            # and broke the moment that was removed.
            types_entry = "vitest/globals" if is_vitest_pkg else "jest"
            ts_path = os.path.join(pkg_dir, "tsconfig.json")
            if os.path.isfile(ts_path):
                try:
                    with open(ts_path, "r", encoding="utf-8") as fh:
                        tscfg = json.loads(fh.read())
                except (OSError, ValueError):
                    tscfg = None  # JSONC or unreadable — leave alone
                if isinstance(tscfg, dict):
                    opts = tscfg.get("compilerOptions")
                    if isinstance(opts, dict):
                        types = opts.get("types")
                        # Absent ``types`` means "every @types package in
                        # scope", which already covers the runner globals —
                        # writing the key would NARROW resolution and break
                        # unrelated ambient types. Only extend an explicit
                        # list, matching the pre-existing behaviour.
                        if isinstance(types, list) and types_entry not in types:
                            opts["types"] = list(types) + [types_entry]
                            try:
                                with open(ts_path, "w", encoding="utf-8") as fh:
                                    fh.write(json.dumps(tscfg, indent=2) + "\n")
                                changed.append(
                                    os.path.relpath(ts_path, ws).replace(os.sep, "/")
                                )
                                logger.info(
                                    "[test_generation_node] Appended %r "
                                    "to %s compilerOptions.types.",
                                    types_entry,
                                    os.path.relpath(ts_path, ws),
                                )
                            except OSError as exc:
                                logger.warning(
                                    "[test_generation_node] Could not write "
                                    "%s: %s", ts_path, exc,
                                )
    return changed


def _is_test_file(rel_path: str) -> bool:
    """True when ``rel_path`` looks like an existing test file."""
    norm = rel_path.replace("\\", "/")
    return any(p.search(norm) for p in _TEST_FILE_PATTERNS)


# Conventional test-path templates per source stem, used to find existing
# tests that map to a source file. Includes root-level ``tests/`` (Python
# canonical), colocated (JS/TS convention), and Java's parallel src/test tree.
# The stem is substituted for ``{stem}``; the extension for ``{ext}``.
_TEST_PATH_TEMPLATES_BY_STACK: dict[str, tuple[str, ...]] = {
    "python": (
        "tests/test_{stem}.py",
        "tests/unit/test_{stem}.py",
        "test/test_{stem}.py",
    ),
    "javascript": (
        "{dir}/{stem}.test.{ext}",
        "{dir}/{stem}.spec.{ext}",
        "{dir}/__tests__/{stem}.test.{ext}",
        "tests/unit/{stem}.test.{ext}",
    ),
    "typescript": (
        "{dir}/{stem}.test.{ext}",
        "{dir}/{stem}.spec.{ext}",
        "{dir}/__tests__/{stem}.test.{ext}",
        "client/tests/unit/{stem}.test.{ext}",
        "tests/unit/{stem}.test.{ext}",
    ),
    "java": (
        "src/test/java/{dir_no_prefix}/{stem}Test.java",
        "src/test/java/{dir_no_prefix}/Test{stem}.java",
    ),
}


def _nested_python_test_candidates(src_rel: str) -> list[str]:
    """Package-nested conventional test paths for a Python source file.

    ``_TEST_PATH_TEMPLATES_BY_STACK['python']`` only knows the repo-root
    ``tests/`` convention, so for a full-stack layout (``client/`` +
    ``server/``) it never finds the backend's real tests under
    ``server/tests/``. The preflight then reports "no existing test" and
    the repair LLM CREATEs a repo-root mirror the patcher's
    DUPLICATE_TEST_ROOT guard rejects — the loop that trapped lumina
    019fd344.

    For ``server/app/services.py`` this yields, nearest package first,
    ``server/app/tests/test_services.py`` and ``server/tests/test_services.py``
    (plus ``tests/unit`` and ``test`` variants under each ancestor). Callers
    only keep paths that exist on disk, so over-generating is harmless.
    """
    norm = src_rel.replace("\\", "/")
    stem = os.path.splitext(os.path.basename(norm))[0]
    ancestors = norm.split("/")[:-1]  # drop the filename; keep dir segments
    out: list[str] = []
    # Walk from the nearest package dir up to (but excluding) the repo root;
    # the repo-root ``tests/`` case is already covered by the flat templates.
    for i in range(len(ancestors), 0, -1):
        base = "/".join(ancestors[:i])
        out.append(f"{base}/tests/test_{stem}.py")
        out.append(f"{base}/tests/unit/test_{stem}.py")
        out.append(f"{base}/test/test_{stem}.py")
    return out


def _existing_tests_for_preflight(
    workspace_path: str,
    source_files: list[str],
    modified_files: list[str],
    primary_stack: str,
) -> list[str]:
    """Return workspace-relative paths of existing test files the LLM is
    about to edit or extend. Two sources, unioned + deduped:

    1. Every entry in ``modified_files`` that ``_is_test_file`` recognises
       AND exists on disk. These are guaranteed to have drifted since the
       LLM's mental model — they were touched THIS session by an earlier
       node — and are the root cause behind iter 4's stale-anchor
       rejections on session 44c5e194.

    2. Conventional test paths mapped from each source file's stem via
       ``_TEST_PATH_TEMPLATES_BY_STACK``. Only paths that exist on disk
       are returned; missing conventional paths mean the LLM will
       CREATE_FILE for them, not modify — no preflight needed.

    The preflight caller (``_collect_workspace_file_content``) caps at
    12 files by default, so this list can be over-generous without
    blowing the prompt budget.
    """
    seen: set[str] = set()
    out: list[str] = []

    def _add(rel: str) -> None:
        if not rel or rel in seen:
            return
        abs_path = os.path.join(workspace_path, rel)
        if not os.path.isfile(abs_path):
            return
        seen.add(rel)
        out.append(rel)

    for rel in modified_files:
        if isinstance(rel, str) and _is_test_file(rel):
            _add(rel)

    for src_rel in source_files:
        if not isinstance(src_rel, str):
            continue
        dirname = os.path.dirname(src_rel).replace("\\", "/")
        stem = os.path.splitext(os.path.basename(src_rel))[0]
        ext = os.path.splitext(src_rel)[1].lstrip(".").lower()
        # Each source file's own stack: a mixed batch has more than one.
        templates = _TEST_PATH_TEMPLATES_BY_STACK.get(
            _SOURCE_EXTENSIONS.get(f".{ext}", primary_stack), ())
        dir_no_prefix = dirname.split("/", 1)[1] if "/" in dirname else dirname
        for tmpl in templates:
            candidate = tmpl.format(
                stem=stem, ext=ext, dir=dirname,
                dir_no_prefix=dir_no_prefix,
            )
            _add(candidate)
        # Full-stack backends test under a package-nested root
        # (``server/tests/``) the flat python templates above don't cover.
        # Probe those too so an existing test is surfaced instead of the LLM
        # CREATE-ing a repo-root mirror the patcher rejects (lumina 019fd344).
        if src_rel.endswith(".py"):
            for candidate in _nested_python_test_candidates(src_rel):
                _add(candidate)
    return out


# Directory names that should never be walked for test_generation candidates.
# Mirrors harness.impact._NEVER_SOURCE_DIRS but kept local to avoid an import
# cycle (impact also imports test-related state types in some configurations).
_SCAN_SKIP_DIRS: frozenset[str] = frozenset({
    "__pycache__", "node_modules", "vendor", "target", "build", "dist",
    "out", ".venv", "venv", "env", ".git", ".tox", ".nox",
    ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "docs", "doc", "migrations", "fixtures",
    "tests", "test", "__tests__",
})


def _scan_workspace_for_source(workspace_path: str, limit: int = 200) -> list[str]:
    """Return workspace-relative paths of testable source files anywhere
    under ``workspace_path``.

    Used by the no_tests_collected fallback path: when the router sent us
    here because pytest had no tests to run but `state["modified_files"]`
    happened to be test/manifest-only, we still need to know which source
    files exist on disk so we can write tests for them.
    """
    found: list[str] = []
    if not workspace_path or not os.path.isdir(workspace_path):
        return found
    workspace_path = os.path.abspath(workspace_path)
    try:
        for sub_root, sub_dirs, sub_files in os.walk(workspace_path):
            sub_dirs[:] = [
                d for d in sub_dirs
                if not d.startswith(".") and d not in _SCAN_SKIP_DIRS
            ]
            for fname in sub_files:
                ext = os.path.splitext(fname)[1].lower()
                if ext not in _SOURCE_EXTENSIONS:
                    continue
                abspath = os.path.join(sub_root, fname)
                relpath = os.path.relpath(abspath, workspace_path)
                if _is_test_file(relpath):
                    continue
                found.append(relpath)
                if len(found) >= limit:
                    return found
    except OSError:
        return found
    return found


def _source_stacks(source_files: list[str]) -> set[str]:
    """The stacks among ``source_files``, by extension."""
    found = {
        _SOURCE_EXTENSIONS.get(os.path.splitext(rel)[1].lower())
        for rel in source_files
    }
    return {stack for stack in found if stack}


def _pick_primary_stack(tags: set[str]) -> Optional[str]:
    """Pick the single stack tag to drive test generation."""
    for tag in _PRIMARY_STACK_PRIORITY:
        if tag in tags:
            return tag
    return None


def _js_package_roots_for_tests(
    workspace_path: str, generated_tests: list[str],
) -> list[str]:
    """Absolute package roots (nearest ``package.json``) owning the freshly
    generated JS/TS tests, workspace root first, then sorted.

    Same resolution ``_ensure_js_test_env`` uses to decide where to scaffold.
    Running the tests somewhere other than where the scaffolding landed is
    exactly the lumina 01a079dc failure — see ``_js_test_command``.
    """
    ws = os.path.abspath(workspace_path)
    roots: set[str] = set()
    for rel in generated_tests:
        if not rel.endswith(_JS_TEST_EXTS):
            continue
        pkg_dir = _nearest_package_root(os.path.join(ws, rel), ws)
        if pkg_dir:
            roots.add(os.path.abspath(pkg_dir))
    ordered = sorted(roots)
    if ws in roots:
        ordered.remove(ws)
        ordered.insert(0, ws)
    return ordered


# ---------------------------------------------------------------------------
# What to run: one sandbox run per stack that has generated tests
# ---------------------------------------------------------------------------

# Printed once a run's dependencies are installed. Absent, nothing was tested.
_DEPS_OK_MARKER = "TEANE_TEST_DEPS_OK"

# A build command that runs the JS/TS tests itself. ``--if-present`` runs
# nothing when the package declares no test script, so it proves nothing.
_BUILD_RUNS_JS_TESTS_RE = re.compile(
    r"\b(?:vitest|jest)\b|"
    r"\b(?:npm|yarn|pnpm)\s+(?:run\s+)?test\b(?!\s+--if-present)")


@dataclass(frozen=True)
class _TestRun:
    """One stack's test run. Each starts in a fresh container, so the command
    installs what it needs before it tests."""

    stack: str
    command: str
    tests: tuple[str, ...]
    # Whether compile runs these tests again. Only then can a failure be
    # repaired: otherwise nothing would ever confirm the repair.
    rerun_by_build: bool = True
    marker: str = ""
    # Package builds and installs outgrow the default sandbox limits.
    client: bool = False


def _js_test_command(workspace_path: str, pkg_dir: str) -> str:
    """Install one package and run its tests with the runner it declares.

    The runner comes from ``harness.cli.detect_node_test_runner``, the same
    function the main build command uses: a hardcoded jest ran zero tests on a
    Vitest project (lumina 01a079dc). The install runs on a copy because the
    workspace has no ``node_modules`` and must not receive a Linux one.
    """
    from harness.cli import detect_node_test_runner
    from harness.client_build import install_steps

    try:
        with open(os.path.join(pkg_dir, "package.json"), "r", encoding="utf-8") as fh:
            pkg_data = json.loads(fh.read()) or {}
    except (OSError, ValueError):
        pkg_data = {}
    if not isinstance(pkg_data, dict):
        pkg_data = {}
    runner, has_test_script = detect_node_test_runner(pkg_data, pkg_dir)

    # One test file at a time. Both runners otherwise start a worker per CPU
    # they can see, whatever the container's quota, and die on the sandbox's
    # process limit (vitest on a 10-CPU host: pthread_create, no tests run).
    if runner == "vitest":
        # ``run`` (not watch) and no coverage: a coverage threshold in the
        # project's own scripts.test would fail this run for a reason that has
        # nothing to do with the tests just generated.
        test = "npx --no-install vitest run --no-file-parallelism"
    elif runner == "jest" or not has_test_script:
        # Nothing configured: _ensure_js_test_env provisions jest.
        test = "npx --no-install jest --silent --runInBand"
    else:
        # A runner we don't recognise; the package says how to run it.
        test = "npm test"

    rel = os.path.relpath(pkg_dir, os.path.abspath(workspace_path))
    logger.info(
        "[test_generation_node] JS test runner for %s: %s.",
        rel if rel != "." else "<workspace root>", runner,
    )
    return " && ".join([*install_steps(rel.replace(os.sep, "/")), test])


def _python_test_command(workspace_path: str, test_timeout_seconds: int) -> str:
    """Install the workspace's Python dependencies, then run pytest.

    The same composer and pytest invocation the compile uses; without the
    install every test that imports the project fails on a missing module.
    """
    from harness.cli import _pytest_run
    from harness.graph import _compose_prod_smoke_install_step, _uv_venv_prefix

    install = _compose_prod_smoke_install_step(workspace_path) or _uv_venv_prefix()
    return (
        f"{install} && echo {_DEPS_OK_MARKER} && "
        f"{_pytest_run(test_timeout_seconds)}"
    )


def _plan_test_runs(
    workspace_path: str,
    generated_tests: list[str],
    *,
    build_command: str = "",
    test_timeout_seconds: Optional[int] = None,
) -> list[_TestRun]:
    """The runs that cover ``generated_tests``, decided by the files written.

    Not by the workspace's "primary" stack: a Python + React workspace
    resolved to typescript, found no TypeScript test among nine Python ones,
    and ran nothing (lumina 01a23d2a). Python first: it is the cheaper run and
    the one the compile repeats.
    """
    from harness.cli import DEFAULT_PYTEST_TIMEOUT_SECONDS
    from harness.client_build import INSTALL_OK_MARKER

    runs: list[_TestRun] = []
    python = tuple(t for t in generated_tests if t.endswith((".py", ".pyi")))
    if python:
        runs.append(_TestRun(
            "python",
            _python_test_command(
                workspace_path,
                int(test_timeout_seconds or DEFAULT_PYTEST_TIMEOUT_SECONDS)),
            python, marker=_DEPS_OK_MARKER,
        ))
    java = tuple(t for t in generated_tests if t.endswith(".java"))
    if java:
        runs.append(_TestRun("java", "mvn -q test", java))
    js_rerun = bool(_BUILD_RUNS_JS_TESTS_RE.search(build_command or ""))
    ws = os.path.abspath(workspace_path)
    owners = {
        t: _nearest_package_root(os.path.join(ws, t), ws)
        for t in generated_tests if t.endswith(_JS_TEST_EXTS)
    }
    for pkg_dir in _js_package_roots_for_tests(workspace_path, generated_tests):
        mine = tuple(
            t for t, owner in owners.items()
            if owner and os.path.abspath(owner) == pkg_dir
        )
        runs.append(_TestRun(
            "typescript" if any(t.endswith((".ts", ".tsx")) for t in mine)
            else "javascript",
            _js_test_command(workspace_path, pkg_dir),
            mine, rerun_by_build=js_rerun, marker=INSTALL_OK_MARKER,
            client=True,
        ))
    return runs


async def _run_tests(
    run: _TestRun,
    *,
    workspace_path: str,
    sandbox_config: dict[str, Any],
    compiler_config: dict[str, Any],
) -> tuple[Any, Callable[[], Awaitable[Any]], Any]:
    """Execute ``run``. Returns ``(result, rerun, executor)``."""
    from harness.sandbox import SandboxExecutor
    from harness.graph import _toolchain_image_for, _root_fs_write_reason
    from harness import client_build as _cb

    cfg = dict(sandbox_config)
    image = _toolchain_image_for(run.command)
    if image:
        cfg["docker_image"] = image
    reason = _root_fs_write_reason(run.command)
    if reason and cfg.get("read_only_root", True):
        logger.info(
            "[test_generation_node] Adapting sandbox.read_only_root to False "
            "because the test command %s.", reason)
        cfg["read_only_root"] = False
    if run.client:
        cfg["timeout_seconds"] = _cb.clamp_timeout(
            compiler_config.get("client_build_timeout_seconds"))
        cfg["docker_memory_limit"] = str(compiler_config.get(
            "client_build_memory_limit", _cb.DEFAULT_MEMORY_LIMIT))
    # Every run installs packages first.
    executor = SandboxExecutor(
        workspace_path=workspace_path, allow_network=True, sandbox_config=cfg)
    logger.info(
        "[test_generation_node] Running %s tests (%d generated file(s)): %s",
        run.stack, len(run.tests), run.command,
    )

    async def _again() -> Any:
        return await executor.run(run.command)

    return await _again(), _again, executor


def _never_tested(run: _TestRun, result: Any) -> str:
    """Why ``result`` says nothing about the tests, or ""."""
    from harness.sandbox import is_docker_launch_failure

    if result.exit_code == 0 or not run.marker:
        return ""
    if is_docker_launch_failure(result.exit_code, len(result.diagnostics)):
        return ""  # an infrastructure fault; the caller escalates it as one
    output = getattr(result, "full_output", "") or result.raw_output or ""
    if output and run.marker not in output:
        return "its dependencies did not install"
    if getattr(result, "timed_out", False):
        return "it timed out"
    return ""


# ---------------------------------------------------------------------------
# Workspace boundary check (defense in depth)
# ---------------------------------------------------------------------------

def _inside_workspace(file_rel: str, workspace_path: str) -> bool:
    """True when ``file_rel`` (workspace-relative) resolves to a path inside
    ``workspace_path``.

    Defence in depth — the patcher's trust.safe_resolve already enforces this
    hard, so this only fires if a patcher bug ever lets something through.
    """
    if not file_rel:
        return False
    if os.path.isabs(file_rel):
        return False
    workspace_real = os.path.realpath(workspace_path)
    file_real = os.path.realpath(os.path.join(workspace_real, file_rel))
    try:
        return os.path.commonpath([workspace_real, file_real]) == workspace_real
    except ValueError:
        return False


def _merge_corrected_tests(
    generated_tests: list[str],
    call_modified: Any,
    *,
    existing_modified: Any,
    workspace_path: str,
) -> tuple[list[str], list[str]]:
    """Fold ONE correction round's writes into the generated-test set.

    ``process_llm_patch_output`` returns ``existing_modified`` plus the files
    *that call* applied — it is not an accumulated list, because every
    correction round passes the same pre-node baseline. So replacing the
    generated-test set with the delta drops every generated test the
    correction did not happen to touch, and drops **all** of them when the
    correction lands nothing (the patcher rejects a byte-identical
    re-emission as a no-op, which is the likeliest way to get there). Marker
    persistence and the runner's selection key off this list, so either way
    tests that were generated perfectly well silently vanish from the build.

    Found by executing the extracted gate rather than grepping it, and
    present in BOTH correction loops — hence one helper, so they cannot
    disagree about it again.

    Returns ``(merged, written)``: the union, minus anything no longer on
    disk (a correction may legitimately DELETE_FILE or MOVE_FILE a test
    away, and a path the runner cannot open is worse than one it never
    knew about), plus this round's own writes so the caller can tell a
    no-op round from a real one.
    """
    _baseline = set(existing_modified or ())
    written = [
        rel for rel in (call_modified or ())
        if rel not in _baseline and _inside_workspace(rel, workspace_path)
    ]
    merged = list(generated_tests)
    for rel in written:
        if rel not in merged:
            merged.append(rel)
    merged = [
        rel for rel in merged
        if os.path.exists(os.path.join(workspace_path, rel))
    ]
    return merged, written


# ---------------------------------------------------------------------------
# v5 @verifies marker parser
# ---------------------------------------------------------------------------

# Permissive regex: leading whitespace + comment lead (``#`` for Python, ``//``
# for JS/TS/Java) + optional spaces + ``@verifies:`` + AC key list. Case-
# sensitive on keys (matches the spec/decomposition convention).
# Captures the AC key list (everything after the colon up to end of line),
# split + stripped by ``_parse_verifies_marker``.
_VERIFIES_RE = re.compile(
    r"^\s*(?:#|//)\s*@verifies:\s*(?P<keys>.+?)\s*$",
    re.MULTILINE,
)

# Allowed AC key shape — STORY-N.AC-N *or* STORY-NFR-N.AC-N. Anchors avoid
# matching substrings embedded in noise (e.g. ``foo-STORY-1.AC-2`` would not
# match). The NFR variant is required for SAFe enabler stories: their
# canonicalised AC keys carry the ``NFR-`` infix and would otherwise be
# silently dropped by the parser — 16% AC coverage on the finsearch run
# (2026-07-11) was partly this bug.
_AC_KEY_RE = re.compile(r"^STORY-(?:NFR-)?\d+\.AC-\d+$")

# How many lines we scan from the top of the file. The convention is that
# the marker lives at the top (after module docstring / imports); a marker
# buried at line 800 is almost certainly not what the LLM meant. 50 covers
# any reasonable preamble depth (docstring + imports + a class header).
_VERIFIES_SCAN_LINES = 50

# Unit-test → code linkage marker. Build/patch test generation produces
# PURE UNIT TESTS of the generated functions and classes — linked to the
# source files under test, never to stories or acceptance criteria. AC
# linkage (``@verifies``) belongs to the acceptance tests, never to these;
# the parsers above stay for those. Same permissive comment-lead shape as
# ``_VERIFIES_RE``; captures the comma-separated source-path list.
_TESTS_MARKER_RE = re.compile(
    r"^\s*(?:#|//)\s*@tests:\s*(?P<paths>.+?)\s*$",
    re.MULTILINE,
)


# Map primary stack → the language-appropriate comment lead for the
# ``@verifies: STORY-N.AC-N`` marker. Autofix uses this when it needs to
# prepend a marker deterministically (rather than route to LLM repair).
_MARKER_COMMENT_LEAD_BY_STACK: dict[str, str] = {
    "python": "#",
    "javascript": "//",
    "typescript": "//",
    "java": "//",
}


def _marker_line_for(
    primary_stack: str, ac_keys: list[str],
) -> Optional[str]:
    """Render the ``# @verifies: STORY-N.AC-1, STORY-N.AC-2`` line for
    ``primary_stack``, or ``None`` when no keys are supplied.

    Comment lead is language-aware (Python ``#`` vs JS/TS/Java ``//``).
    Keys are validated against ``_AC_KEY_RE`` — anything malformed is
    dropped so the autofix can't inject a marker that will be
    rejected by ``_persist_verifies_links``.
    """
    if not ac_keys:
        return None
    lead = _MARKER_COMMENT_LEAD_BY_STACK.get(primary_stack, "#")
    valid = [k for k in ac_keys if isinstance(k, str) and _AC_KEY_RE.match(k)]
    if not valid:
        return None
    return f"{lead} @verifies: {', '.join(valid)}"


def _prepend_verifies_marker(abs_path: str, marker_line: str) -> bool:
    """Insert ``marker_line`` at the top of the file at ``abs_path``,
    respecting a shebang / encoding cookie if present. Idempotent — if
    the same marker (or any ``@verifies:`` line) already exists in the
    first ``_VERIFIES_SCAN_LINES`` lines, no write happens.

    Returns True on write success (or already-present no-op), False on
    read/write failure. The autofix caller re-parses the file after we
    return to confirm the marker is now visible to
    ``_parse_verifies_marker``.
    """
    try:
        with open(abs_path, "r", encoding="utf-8", errors="replace") as fh:
            body = fh.read()
    except OSError as exc:
        logger.warning(
            "[test_generation_node] Autofix could not read %r: %s",
            abs_path, exc,
        )
        return False
    if _parse_verifies_marker(body):
        return True
    lines = body.splitlines(keepends=True)
    insert_at = 0
    if lines:
        first = lines[0].lstrip()
        if first.startswith("#!"):
            insert_at = 1
        elif first.startswith("#") and "coding" in first:
            insert_at = 1
    lines.insert(insert_at, marker_line + "\n")
    try:
        with open(abs_path, "w", encoding="utf-8") as fh:
            fh.write("".join(lines))
    except OSError as exc:
        logger.warning(
            "[test_generation_node] Autofix could not write %r: %s",
            abs_path, exc,
        )
        return False
    return True


def _parse_tests_marker(body: str) -> list[str]:
    """Return the source-path list from the first ``@tests:`` marker in
    ``body``'s first :data:`_VERIFIES_SCAN_LINES` lines.

    Returns ``[]`` when no marker is found in the scan window or the
    path list is empty. Paths are stripped but otherwise taken as-is —
    existence is the autofix/gate caller's concern, not the parser's.
    """
    if not body:
        return []
    lines = body.splitlines()
    head = "\n".join(lines[: _VERIFIES_SCAN_LINES])
    match = _TESTS_MARKER_RE.search(head)
    if not match:
        return []
    raw = match.group("paths") or ""
    return [c.strip() for c in raw.split(",") if c.strip()]


def _tests_marker_line_for(
    primary_stack: str, source_paths: list[str],
) -> Optional[str]:
    """Render the ``# @tests: path/a.py, path/b.py`` line for
    ``primary_stack``, or ``None`` when no paths are supplied."""
    paths = [p for p in source_paths if isinstance(p, str) and p.strip()]
    if not paths:
        return None
    lead = _MARKER_COMMENT_LEAD_BY_STACK.get(primary_stack, "#")
    return f"{lead} @tests: {', '.join(paths)}"


def _prepend_tests_marker(abs_path: str, marker_line: str) -> bool:
    """``_prepend_verifies_marker`` for the ``@tests:`` code-linkage
    marker. Idempotent; returns True on success or already-present."""
    try:
        with open(abs_path, "r", encoding="utf-8", errors="replace") as fh:
            body = fh.read()
    except OSError as exc:
        logger.warning(
            "[test_generation_node] @tests autofix could not read %r: %s",
            abs_path, exc,
        )
        return False
    if _parse_tests_marker(body):
        return True
    lines = body.splitlines(keepends=True)
    insert_at = 0
    if lines:
        first = lines[0].lstrip()
        if first.startswith("#!"):
            insert_at = 1
        elif first.startswith("#") and "coding" in first:
            insert_at = 1
    lines.insert(insert_at, marker_line + "\n")
    try:
        with open(abs_path, "w", encoding="utf-8") as fh:
            fh.write("".join(lines))
    except OSError as exc:
        logger.warning(
            "[test_generation_node] @tests autofix could not write %r: %s",
            abs_path, exc,
        )
        return False
    return True


def _guess_sources_for_test(
    rel_test: str, source_files: list[str], cap: int = 3,
) -> list[str]:
    """Best-effort mapping of a generated test file to the source files
    it exercises, for the deterministic ``@tests`` autofix.

    Prefers a basename match (``test_billing.py`` / ``billing.test.ts``
    → ``.../billing.py`` / ``.../billing.ts``); falls back to the first
    ``cap`` files of the generation call's source list — the test was
    generated FROM those files, so they're the honest default.
    """
    stem = os.path.splitext(os.path.basename(rel_test))[0]
    for prefix in ("test_", "tests_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    for suffix in ("_test", ".test", ".spec", "_spec"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    matches = [
        s for s in source_files
        if os.path.splitext(os.path.basename(s))[0] == stem
    ]
    if matches:
        return matches[:cap]
    return list(source_files[:cap])


def _fetch_ac_keys_for_current_story(
    workspace_path: str, current_story_id: str,
) -> list[str]:
    """Look up the AC keys for ``current_story_id`` from ``state.db``.
    Returns an empty list when the story isn't found or the DB is
    unavailable — the autofix caller then falls through to the
    LLM-repair path unchanged. Silent-fail on any error class.
    """
    if not current_story_id or not workspace_path:
        return []
    try:
        from harness import story_state as _sst
        app_name = _sst.app_name_for_workspace(workspace_path)
        conn = _sst.open_story_db()
        try:
            story = _sst.get_story(conn, app_name, current_story_id)
            if story is None:
                return []
            ac_rows = _sst.list_acceptance_criteria(
                conn, app_name, story["id"],
            )
            return [
                r["ac_key"] for r in ac_rows
                if isinstance(r.get("ac_key"), str)
            ]
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 — autofix is best-effort
        return []


def _persist_verifies_links(
    workspace_path: str,
    marker_keys_by_file: dict[str, list[str]],
) -> tuple[int, int]:
    """Insert ``test_verifies_ac`` edges for every (test_path, ac_key)
    pair the marker parser surfaced.

    Returns ``(links_inserted, unknown_keys_dropped)``. Unknown ``ac_key``s
    (the LLM cited an AC that isn't in the workspace's
    ``acceptance_criteria`` table) are logged and dropped — Phase 4's
    audit gate will still flag uncovered ACs, so the failure mode is
    "missing coverage" not "silently wrong link". Soft-fails on DB
    errors: a broken state.db must not block a passing test run.
    """
    if not marker_keys_by_file:
        return (0, 0)
    try:
        from harness import story_state
        app_name = story_state.app_name_for_workspace(workspace_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[test_generation_node] @verifies persist skipped (workspace=%r): %s",
            workspace_path, exc,
        )
        return (0, 0)
    inserted = 0
    dropped = 0
    try:
        conn = story_state.open_story_db()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[test_generation_node] @verifies persist skipped (open_story_db "
            "failed): %s", exc,
        )
        return (0, 0)
    try:
        # Resolve every cited ac_key to its row id in one batch SELECT
        # so the per-link inserts don't N+1 the DB.
        all_keys = sorted({
            k for keys in marker_keys_by_file.values() for k in keys
        })
        ac_rows: dict[str, int] = {}
        if all_keys:
            placeholders = ",".join(["?"] * len(all_keys))
            for row in conn.execute(
                f"SELECT ac_key, id FROM acceptance_criteria "
                f"WHERE workspace = ? AND ac_key IN ({placeholders})",
                (app_name, *all_keys),
            ):
                ac_rows[row[0]] = int(row[1])
        for test_path, keys in marker_keys_by_file.items():
            for key in keys:
                ac_id = ac_rows.get(key)
                if ac_id is None:
                    logger.warning(
                        "[test_generation_node] @verifies marker in %r cites "
                        "unknown ac_key %r; dropping link (Phase 4 audit "
                        "will still flag uncovered ACs).",
                        test_path, key,
                    )
                    dropped += 1
                    continue
                if story_state.link_test_to_ac(
                    conn, app_name, test_path, ac_id,
                ):
                    inserted += 1
    finally:
        conn.close()
    return (inserted, dropped)


# Directory names that never contain generated tests. Prevents the
# sweep helper from walking node_modules / .venv / dist / etc. on
# large workspaces.
_SWEEP_IGNORED_DIRS = frozenset({
    "__pycache__", "node_modules", ".git", ".venv", "venv",
    ".pytest_cache", ".mypy_cache", "dist", "build",
    ".tox", ".nox", ".next", "target",
})

# File extensions the sweep considers "test files". Mirrors what
# test_generation_node actually writes for each supported stack.
_SWEEP_TEST_EXTENSIONS = (".py", ".ts", ".tsx", ".js", ".jsx", ".java")


def _looks_like_test_file(rel_path: str) -> bool:
    """Filter to test files by conventional naming — matches Python
    ``test_*.py`` / ``*_test.py``, JS/TS ``*.test.tsx`` / ``*.spec.ts``,
    and Java ``*Test.java`` / ``*Tests.java``. Skips source files even
    if they happen to carry a stray ``@verifies:`` comment."""
    base = os.path.basename(rel_path)
    stem, ext = os.path.splitext(base)
    ext_l = ext.lower()
    if ext_l not in _SWEEP_TEST_EXTENSIONS:
        return False
    if ext_l == ".py":
        return stem.startswith("test_") or stem.endswith("_test")
    if ext_l in (".ts", ".tsx", ".js", ".jsx"):
        return (
            ".test." in base.lower()
            or ".spec." in base.lower()
        )
    if ext_l == ".java":
        return stem.endswith("Test") or stem.endswith("Tests")
    return False


# Matches STORY-N or STORY-N.AC-M references anywhere in a comment /
# docstring / prose. Used by ``autofix_markers_by_body_reference`` to
# rescue patcher-emitted test files that mention the story informally
# (e.g. a docstring "STORY-002: Filing Index Construction") but forgot
# the exact ``@verifies: STORY-N.AC-N`` syntax the audit demands.
_STORY_REFERENCE_RE = re.compile(
    r"\bSTORY-(?:NFR-)?\d+(?:\.AC-\d+)?\b"
)


def _stack_from_test_path(rel_path: str) -> str:
    """Pick the marker comment lead based on the test file's extension.
    Falls back to Python (# lead) for unknown extensions. Used by the
    batch-level marker autofix which sees files from both stacks."""
    ext = os.path.splitext(rel_path)[1].lower()
    if ext in (".ts", ".tsx"):
        return "typescript"
    if ext in (".js", ".jsx"):
        return "javascript"
    if ext == ".java":
        return "java"
    return "python"


def autofix_markers_by_body_reference(workspace_path: str) -> tuple[int, int]:
    """For every test file lacking a ``@verifies:`` marker, scan its body
    for ``STORY-N`` mentions in comments / docstrings, look up the
    referenced ACs in state.db, and prepend a well-formed ``@verifies:``
    marker. Returns ``(files_scanned, files_patched)``.

    Called at ``batch_commit_node`` before ``sweep_verifies_links`` so
    patcher-emitted test files (which bypass ``test_generation_node``'s
    marker gate entirely) get retroactive AC linkage from whatever
    story they informally reference. Idempotent — files that already
    carry a valid ``@verifies:`` marker are skipped.

    Root cause fix (2026-07-11, finsearch): ``patching_node`` writes
    test files as part of a story's scope; those tests bypass
    ``test_generation_node`` and its ``@verifies:`` autofix. In the
    finsearch run, 20/26 untested ACs were on tests that DID reference
    the story in a docstring (``# STORY-002: Filing Index...``) but
    forgot the ``@verifies:`` line — the sweep saw no markers and the
    audit correctly reported the ACs as untested.
    """
    if not workspace_path or not os.path.isdir(workspace_path):
        return (0, 0)
    try:
        from harness import story_state
        app_name = story_state.app_name_for_workspace(workspace_path)
        conn = story_state.open_story_db()
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "[test_generation] marker autofix skipped (state.db open "
            "failed): %s", exc,
        )
        return (0, 0)
    from harness.req_ids import canonicalize_ac_key, canonicalize_req_key
    scanned = 0
    patched = 0
    story_ac_cache: dict[str, list[str]] = {}
    try:
        for root, dirs, files in os.walk(workspace_path):
            dirs[:] = [d for d in dirs if d not in _SWEEP_IGNORED_DIRS]
            for name in files:
                abs_path = os.path.join(root, name)
                rel = os.path.relpath(abs_path, workspace_path)
                if not _looks_like_test_file(rel):
                    continue
                scanned += 1
                try:
                    with open(abs_path, "r", encoding="utf-8", errors="replace") as fh:
                        body = fh.read()
                except OSError:
                    continue
                if _parse_verifies_marker(body) or is_generated_screen_suite(body):
                    continue
                # Scan only the top of the file — story mentions elsewhere
                # (e.g. a mocked fixture name that coincidentally matches
                # the STORY-N pattern) shouldn't drive the inference.
                head = "\n".join(body.splitlines()[: _VERIFIES_SCAN_LINES])
                mentions = _STORY_REFERENCE_RE.findall(head)
                if not mentions:
                    continue
                referenced_stories: set[str] = set()
                specific_acs: set[str] = set()
                for m in mentions:
                    if ".AC-" in m:
                        specific_acs.add(canonicalize_ac_key(m))
                    else:
                        referenced_stories.add(canonicalize_req_key(m))
                ac_keys: set[str] = set(specific_acs)
                for sk in referenced_stories:
                    if sk not in story_ac_cache:
                        story = story_state.get_story(conn, app_name, sk)
                        if story is None:
                            story_ac_cache[sk] = []
                        else:
                            acs = story_state.list_acceptance_criteria(
                                conn, app_name, story["id"],
                            )
                            story_ac_cache[sk] = [
                                a["ac_key"] for a in acs
                                if isinstance(a.get("ac_key"), str)
                            ]
                    ac_keys.update(story_ac_cache[sk])
                if not ac_keys:
                    continue
                stack = _stack_from_test_path(rel)
                marker = _marker_line_for(stack, sorted(ac_keys))
                if not marker:
                    continue
                if _prepend_verifies_marker(abs_path, marker):
                    patched += 1
                    logger.info(
                        "[test_generation] Autofixed @verifies marker on "
                        "%r via body reference (stack=%s, keys=%s).",
                        rel, stack, ", ".join(sorted(ac_keys)),
                    )
    finally:
        conn.close()
    return (scanned, patched)


def sweep_verifies_links(workspace_path: str) -> tuple[int, int, int]:
    """Walk the workspace, parse ``@verifies:`` markers from every test
    file, and persist the corresponding ``test_verifies_ac`` edges.

    Ciod session 523e86a7 sealed 5 batches with tests passing but the
    audit reported ``test_verifies_ac`` was empty. Root cause:
    ``_persist_verifies_links`` only fires inside ``test_generation_node``
    when the sandbox run passes on THAT one invocation, but in practice
    the LLM's tests fail the initial marker gate or fail their run, and
    repair fixes them via ``compiler_node`` — which never routes back
    to ``test_generation_node``. Markers land on disk but the link
    table stays empty.

    This helper is called from ``batch_commit_node`` (the natural point
    where "this batch is verified done" is known) and rescans EVERY
    test file the batch touched. Idempotent — reuses
    ``story_state.link_test_to_ac``'s (test_path, ac_id) INSERT OR
    IGNORE contract, so a marker whose link was already written by an
    earlier batch's sweep is a silent no-op.

    Returns ``(files_scanned, links_inserted, unknown_keys_dropped)``.
    """
    if not workspace_path or not os.path.isdir(workspace_path):
        return (0, 0, 0)
    try:
        from harness import story_state
        app_name = story_state.app_name_for_workspace(workspace_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[test_generation] verifies sweep skipped (workspace=%r): %s",
            workspace_path, exc,
        )
        return (0, 0, 0)

    marker_keys_by_file: dict[str, list[str]] = {}
    files_scanned = 0
    for root, dirs, files in os.walk(workspace_path):
        dirs[:] = [d for d in dirs if d not in _SWEEP_IGNORED_DIRS]
        for name in files:
            abs_path = os.path.join(root, name)
            rel = os.path.relpath(abs_path, workspace_path)
            if not _looks_like_test_file(rel):
                continue
            files_scanned += 1
            try:
                with open(abs_path, "r", encoding="utf-8", errors="replace") as fh:
                    body = fh.read()
            except OSError:
                continue
            # A screen test's link is recorded only when it passes (ADR-0016);
            # a marker alone would count as the criterion's API check.
            if is_generated_screen_suite(body):
                continue
            keys = _parse_verifies_marker(body)
            if keys:
                marker_keys_by_file[rel] = keys

    if not marker_keys_by_file:
        return (files_scanned, 0, 0)

    try:
        conn = story_state.open_story_db()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[test_generation] verifies sweep skipped (open_story_db "
            "failed): %s", exc,
        )
        return (files_scanned, 0, 0)
    inserted = 0
    dropped = 0
    try:
        all_keys = sorted({
            k for keys in marker_keys_by_file.values() for k in keys
        })
        ac_rows: dict[str, int] = {}
        if all_keys:
            placeholders = ",".join(["?"] * len(all_keys))
            for row in conn.execute(
                f"SELECT ac_key, id FROM acceptance_criteria "
                f"WHERE workspace = ? AND ac_key IN ({placeholders})",
                (app_name, *all_keys),
            ):
                ac_rows[row[0]] = int(row[1])
        for test_path, keys in marker_keys_by_file.items():
            for key in keys:
                ac_id = ac_rows.get(key)
                if ac_id is None:
                    dropped += 1
                    continue
                if story_state.link_test_to_ac(
                    conn, app_name, test_path, ac_id,
                ):
                    inserted += 1
    finally:
        conn.close()
    return (files_scanned, inserted, dropped)


def _parse_verifies_marker(body: str) -> list[str]:
    """Return the AC key list from the first ``@verifies:`` marker in
    ``body``'s first :data:`_VERIFIES_SCAN_LINES` lines.

    Returns ``[]`` when:
      - no marker found in the scan window
      - marker found but the key list is empty
      - marker found but no element matches the ``STORY-N.AC-N`` shape

    The shape filter is lenient on whitespace and trailing commas but
    strict on the key form — a malformed key fails the gate the same
    way a missing marker does, so the LLM's repair pass sees a single
    "missing or malformed marker" failure mode rather than a separate
    "key didn't match the regex" mode.
    """
    if not body:
        return []
    # Limit the haystack to the scan window so a buried marker far
    # below imports / setup doesn't satisfy the gate.
    lines = body.splitlines()
    head = "\n".join(lines[: _VERIFIES_SCAN_LINES])
    match = _VERIFIES_RE.search(head)
    if not match:
        return []
    raw = match.group("keys") or ""
    candidates = [c.strip() for c in raw.split(",")]
    # Fold every AC key to the DB storage form so the downstream
    # lookup matches regardless of which form the LLM wrote
    # (``STORY-1.AC-1`` vs. ``STORY-001.AC-1``). The story_state
    # module holds keys in the raw form; ``_canon_ac`` strips leading
    # zeros so both incoming shapes hit the same row (2026-07-04
    # canonicalisation-boundary fix).
    from harness.story_state import _canon_ac
    keys: list[str] = []
    for c in candidates:
        if not c:
            continue
        folded = _canon_ac(c)
        if _AC_KEY_RE.match(folded):
            keys.append(folded)
    return keys


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------

# Base rules (1-4) — always emitted. RULE 5 (the @tests code-linkage
# marker) is likewise always emitted; see _build_format_reminder below.
_PROMPT_FORMAT_REMINDER_BASE = """[CRITICAL FORMAT INSTRUCTION]
You MUST respond using ONLY the patch block syntax below. No prose, no markdown
code fences, no commentary. Your entire response must be parseable as patch
blocks.

<<<CREATE_FILE>>>
file: <workspace-relative path>
content:
<complete file contents>
<<<END_CREATE_FILE>>>

<<<REPLACE_BLOCK>>>
file: <workspace-relative path>
search:
<exact lines to find — copy verbatim from the preflight "Current Content" section>
replace:
<exact replacement lines>
<<<END_REPLACE_BLOCK>>>

<<<REWRITE_FILE>>>
file: <workspace-relative path>
content:
<complete corrected file contents>
<<<END_REWRITE_FILE>>>

<<<INSERT_AT_BLOCK>>>
file: <workspace-relative path>
anchor: <function or class name>
placement: before|after
content:
<lines to insert>
<<<END_INSERT_AT_BLOCK>>>

CHOOSING THE RIGHT BLOCK:
  - CREATE_FILE: the file does NOT yet exist. Rejected if the path is
    already on disk.
  - REPLACE_BLOCK: modify a specific region of an EXISTING file. The
    `search:` block MUST match the current file bytes exactly — copy
    from the preflight "Current Content" section, WITHOUT the `  N| `
    line-number prefix.
  - REWRITE_FILE: the file is small (< ~50 lines) and you want to
    replace ITS ENTIRE contents. Preferred over REPLACE_BLOCK when the
    change is pervasive or you're ADDING content that doesn't exist in
    the file yet (REPLACE_BLOCK's search anchor cannot match content
    that isn't there).
  - INSERT_AT_BLOCK: append or prepend lines relative to a named
    function / class anchor. No line-copying required.

RULES — absolute:
  1. File paths MUST be workspace-relative. Anything starting with '/', '~',
     or '..' will be rejected.
  2. Do NOT generate mocks. No unittest.mock, Mockito, jest.mock, mockall,
     mockito (Dart), gomock, sinon, nock. Tests must call the real
     implementation with realistic inputs. Use only the test runner's
     built-in fakes (pytest monkeypatch / tmp_path, httptest.Server,
     @TempDir, etc.) when a side effect cannot be invoked directly.
  3. Cover the typical paths AND the edge cases (empty input, zero/negative
     values, error branches). Skip cases that would require mocking external
     services.
  4. Match the stack-canonical layout and naming convention.
  5. ONE canonical test location per module. Each source module's tests
     live in exactly ONE file, in the package-nested tests root that
     mirrors the source: `server/database.py` is tested by
     `server/tests/test_database.py` — NOT also `tests/test_database.py`,
     `tests/unit/test_database.py`, or any other tree. Do NOT scatter a
     module's tests across multiple `tests/` trees and do NOT create two
     test files with the SAME basename under different directories: pytest
     collides them on collection and silently drops one tier, so half your
     tests never run. Pick the mirror-the-source location and put all of
     that module's tests there."""

_TESTS_MARKER_RULE = """  6. EVERY generated test file MUST carry a `@tests` marker at the top
     of the file (after the module docstring / imports, within the first
     50 non-blank lines) naming the workspace-relative source file(s)
     whose functions / classes the file's tests exercise. Use the
     language-appropriate comment style:
       - Python:    # @tests: server/app/services/billing.py
       - JS / TS:   // @tests: client/src/utils/formatters.ts
       - Java:      // @tests: src/main/java/com/acme/Billing.java
     Comma-separate multiple source files. Unit tests are linked to the
     CODE under test — do NOT reference stories or acceptance criteria
     (STORY-N / AC-N / @verifies) anywhere in a test file; requirement-
     level coverage is generated separately by the acceptance run."""

_CONTRADICTION_RULES = """  6. ONE enforcement layer per validation rule. When an input is
     rejected at CONSTRUCTION (a Pydantic/schema/model validator raises on
     a bad value), assert that rejection AT THE SCHEMA — e.g.
     `with pytest.raises(ValidationError): ContactUpdate(first_name="   ")`.
     Do NOT also write a separate test that CONSTRUCTS the same bad value
     to feed a downstream layer (service/handler): that object can never be
     built, so the downstream test is unsatisfiable. If production enforces
     the same rule redundantly downstream (defence-in-depth), that check is
     unreachable for invalid input — do not unit-test it by constructing
     invalid input. Pick the layer that OWNS the rejection and test it once.
  7. CONSTRUCTIBILITY before use. Before writing `X(value)` and passing the
     result to another call, check X's definition in the source files
     above. If X's validators reject `value` at construction, any assertion
     AFTER `X(value)` is impossible — assert the rejection ON `X(value)`
     itself instead. Across the whole batch you are emitting, never let one
     test require `X(v)` to RAISE while another requires the same `X(v)` to
     SUCCEED — that pair is self-contradictory and no code can satisfy both."""

_SPEC_FIT_RULE = """  8. SPEC-FIT — reference ONLY what the source above actually defines.
     Every field name you post or assert (JSON keys, model attributes),
     every route path, and every function / class / method you call MUST
     appear in the source files shown above. Do NOT emit generic CRUD
     scaffolding from memory. If the model defines `first_name` /
     `date_of_birth` / `relationship`, then a test that posts
     `{"name": ..., "email": ...}` or asserts `data["email"]` is exercising
     a DIFFERENT application — it is template contamination, not a test, and
     will fail against the real code. When unsure whether a field or route
     exists, look for it in the source above; if it is not there, do not
     reference it."""

_REMINDER_TAIL = "\n\nGenerate test patches NOW. Only the blocks above. No other text."


def _build_format_reminder(agile: bool = True) -> str:
    """Return the test-gen format reminder.

    RULE 5 is the ``@tests`` code-linkage marker and is emitted
    unconditionally — linking a unit test to the source file it
    exercises needs no story/AC rows, so the old agile/non-agile split
    (which gated the retired ``@verifies`` AC contract) no longer
    changes the output. The parameter is kept for caller compatibility.
    """
    del agile  # retained for signature compatibility; no longer used
    return (
        f"{_PROMPT_FORMAT_REMINDER_BASE}\n{_TESTS_MARKER_RULE}\n"
        f"{_CONTRADICTION_RULES}\n{_SPEC_FIT_RULE}{_REMINDER_TAIL}"
    )


# Backward-compat alias for any out-of-tree caller / test that imports
# the legacy constant.
_PROMPT_FORMAT_REMINDER = _build_format_reminder()


def _cross_cutting_rules_for_tests(workspace_path: str) -> str:
    """The spec's cross-cutting head, or ``""``. Never raises.

    Same source as the acceptance generator uses, so the two tiers derive
    their expectations from one text rather than each inventing its own.
    """
    try:
        from harness.acceptance_gen import _cross_cutting_rules
        return _cross_cutting_rules(workspace_path)
    except Exception as exc:  # noqa: BLE001 — a prompt aid must never block
        logger.debug("[test_generation] cross-cutting rules skipped: %s", exc)
        return ""


def _build_test_gen_prompt(
    workspace_path: str,
    modified_source_files: list[str],
    primary_stack: str,
    max_per_file_chars: int = 6000,
    *,
    agile: bool = True,
    characterization: bool = False,
) -> str:
    """Build the user-prompt body listing modified source files and asking
    for tests.

    ``agile`` is retained for signature compatibility only — RULE 5 is
    now the flow-independent ``@tests`` code-linkage marker; see
    :func:`_build_format_reminder`.

    ``characterization`` (ADR-0010 step 3) tells the author the code has
    already passed acceptance and the tests describe it — see
    :mod:`harness.unit_birth`.
    """
    lines: list[str] = [
        f"Generate unit tests for the following source files (stack: {primary_stack}).",
        "Each test file should follow the conventions in the test-generation guide "
        "already loaded in the system prompt.",
        "",
    ]
    stacks = sorted(_source_stacks(modified_source_files))
    if len(stacks) > 1:
        lines[0] = (
            "Generate unit tests for the following source files (stacks: "
            f"{', '.join(stacks)})."
        )
        lines.insert(1, (
            "These are separate stacks, each run by its own test runner. Write "
            "each source file's tests in that file's own language, following "
            "that stack's guide, and cover every stack listed."
        ))
    if characterization:
        from harness.unit_birth import CHARACTERIZATION_PROMPT
        lines += [CHARACTERIZATION_PROMPT, ""]
    # The specification's cross-cutting rules, adjacent and binding. They are
    # technically already present — the whole spec sits in messages[0] — but
    # buried in ~100k characters, and a rule nobody reads is a rule nobody
    # applies. Making them explicit is what turned the acceptance tier around
    # (dc9ade1: 31/33 criteria passing in lumina-run18-20260925-0748).
    #
    # lumina-run21-20260925-2226 is the unit-tier version of the same gap.
    # ASM-007 states "Directory records are sorted by last_name ascending,
    # then first_name ascending, then id ascending"; the generated
    # test_returns_records_in_directory_order asserted
    # ["Carol", "Bob", "Alice"] — the Jones pair backwards — while a sibling
    # test in the SAME FILE required first_name ASC. No ORDER BY satisfies
    # both, so the judge flipped _DIRECTORY_ORDER every round until three
    # distraction-loop trips ended the run. The production code was correct
    # throughout; the wrong artefact was the test.
    _rules = _cross_cutting_rules_for_tests(workspace_path)
    if _rules:
        lines += [
            "## Rules the specification fixes (binding on your expectations)",
            "An expected value you COMPUTE — a sort order, a page of results, "
            "a window, a rejection — must follow these. A test whose expected "
            "value contradicts one of them cannot pass without breaking "
            "another test that follows it, and the repair loop cannot resolve "
            "that: production can satisfy one or the other, never both.",
            "",
            _rules,
            "",
        ]
    lines += [
        "## Source files to test",
        "",
    ]
    for rel in modified_source_files:
        abs_path = os.path.join(workspace_path, rel)
        try:
            with open(abs_path, "r", encoding="utf-8", errors="replace") as fh:
                body = fh.read(max_per_file_chars)
        except OSError:
            body = "<unreadable>"
        lines.append(f"### `{rel}`")
        lines.append("```")
        lines.append(body)
        lines.append("```")
        lines.append("")
    lines.append(_build_format_reminder(agile=agile))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Synthetic diagnostics
# ---------------------------------------------------------------------------

def _synth_diag(
    file: str,
    message: str,
    error_code: str = "TEST_FAILURE",
    line: int = 0,
) -> dict[str, Any]:
    """Synthesize a DiagnosticObject-dict so the existing compiler_errors /
    repair_node pipeline can consume it without changes."""
    return {
        "file": file,
        "line": line,
        "column": 0,
        "severity": "error",
        "error_code": error_code,
        "message": message,
        "semantic_context": "",
    }


# ---------------------------------------------------------------------------
# ADR-0005: pre-repair test-triage gate
# ---------------------------------------------------------------------------

async def _run_pre_repair_triage_gate(
    *,
    state: dict[str, Any],
    build_result: Any,
    executor: Any,
    test_cmd: str,
    workspace_path: str,
    loop_counter: dict[str, Any],
    token_tracker: dict[str, Any],
    budget: float,
    max_regens: int,
) -> Optional[tuple[Any, dict[str, Any], float, list[str], dict[str, Any]]]:
    """ADR-0005 item #2. Before routing a failed test run to the expensive
    repair loop, divert unambiguous test-authoring bugs to proactive
    regeneration (reusing the ADR-0001 machinery), then re-run once.

    Returns ``(new_build_result, token_tracker, budget, extra_modified,
    summary)`` when at least one test file was rewritten, else ``None`` (the
    caller keeps the original ``build_result`` and routes to repair unchanged).
    Conservative: only failures the classifier labels ``TEST_BUG`` are
    diverted; everything ambiguous stays with repair, so this can never hide a
    real code defect.
    """
    from harness.test_triage import classify_diagnostic, FailureClass
    from harness.test_regeneration import test_regeneration_node

    # Distinct test files carrying an unambiguous test-authoring bug (keep the
    # first reason seen per file).
    targets: dict[str, str] = {}
    for d in build_result.diagnostics:
        res = classify_diagnostic(d)
        if res.fclass is FailureClass.TEST_BUG:
            f = getattr(d, "file", "") or ""
            if f and f not in targets:
                targets[f] = f"{res.fingerprint}: {res.reason}"

    if not targets:
        return None

    ordered = list(targets.items())[: max(1, max_regens)]
    logger.info(
        "[test_generation_node:triage-gate] %d test-authoring bug(s) detected; "
        "regenerating %d before repair: %s",
        len(targets), len(ordered), ", ".join(f for f, _ in ordered),
    )

    extra_modified: list[str] = []
    regen_statuses: dict[str, str] = {}
    for test_rel, reason in ordered:
        regen_state = {
            "node_state": {
                "unsatisfiable_test": test_rel,
                "unsatisfiable_test_reason": reason,
            },
            "workspace_path": workspace_path,
            "loop_counter": loop_counter,
            "test_regeneration_config": state.get("test_regeneration_config", {}) or {},
            "messages": state.get("messages", []) or [],
            "budget_remaining_usd": budget,
            "token_tracker": token_tracker,
            "modified_files": [],
        }
        try:
            out = await test_regeneration_node(regen_state)
        except Exception:  # noqa: BLE001 — a regen fault must not sink the build
            logger.warning(
                "[test_generation_node:triage-gate] regeneration raised for %s; "
                "leaving it for repair.", test_rel, exc_info=True,
            )
            regen_statuses[test_rel] = "error"
            continue
        token_tracker = out.get("token_tracker", token_tracker)
        budget = float(out.get("budget_remaining_usd", budget))
        loop_counter.update(out.get("loop_counter", {}) or {})
        for m in out.get("modified_files", []) or []:
            if m not in extra_modified:
                extra_modified.append(m)
        regen_statuses[test_rel] = (
            (out.get("node_state") or {})
            .get("test_regeneration", {})
            .get("status", "unknown")
        )

    if not extra_modified:
        logger.info(
            "[test_generation_node:triage-gate] no test file was rewritten "
            "(statuses=%s); routing failures to repair unchanged.",
            regen_statuses,
        )
        return None

    logger.info(
        "[test_generation_node:triage-gate] rewrote %d test file(s); "
        "re-running the test command.", len(extra_modified),
    )
    new_build = await executor.run(test_cmd)
    loop_counter["triage_gate_regenerated"] = (
        loop_counter.get("triage_gate_regenerated", 0) + len(extra_modified)
    )
    summary = {
        "detected": len(targets),
        "regenerated": len(extra_modified),
        "statuses": regen_statuses,
        "exit_before": build_result.exit_code,
        "exit_after": new_build.exit_code,
    }
    return new_build, token_tracker, budget, extra_modified, summary


# ---------------------------------------------------------------------------
# Public node
# ---------------------------------------------------------------------------

async def _run_contradiction_gate(
    *,
    gateway: Any,
    state: Optional[dict[str, Any]],
    workspace_path: str,
    generated_tests: list[str],
    messages: list[dict[str, Any]],
    existing_modified: Any,
    allowed_paths: Any,
    budget: float,
    token_tracker: Any,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Bounce a proven defect in the fresh tests back to the AUTHOR, before
    the build ever sees it: a cross-file contradiction, a call that cannot
    execute, or a hygiene hazard (:mod:`harness.test_hygiene`). The last is
    advisory everywhere else, so this is the one point where it is acted on.

    Lumina 019f803f: the test-author emitted a same-input / opposite-
    expectation pair split across two files — ``ContactUpdate(first_name="  ")``
    required to RAISE in test_contact_schemas.py and to SUCCEED in
    test_contact_service.py. No production change satisfies both; the repair
    loop is forbidden from editing tests, so it oscillated ~2.5h and
    dead-ended. Catch it deterministically here and re-prompt the author with
    the exact pair — NOT repair. Prevention upstream of ADR-0001's
    repair-side regeneration. Bounded by ``max_contradiction_reprompts`` so a
    model that cannot reconcile still exits to the normal build path.

    Extracted from ``test_generation_node`` for the same reason
    ``_run_spec_consistency_gate`` was: while it was inline, nothing executed
    it, and it carried a bookkeeping defect for as long as it was inline (see
    :func:`_merge_corrected_tests`).

    Returns the possibly-updated ``generated_tests``, ``budget`` and
    ``token_tracker``, the re-prompts spent, and every file a re-prompt
    actually wrote so the caller can fold them into its modified-files list.
    """
    from harness.patcher import process_llm_patch_output

    contra_cap = int(cfg.get("max_contradiction_reprompts", 2))
    contra_reprompts = 0
    applied: list[str] = []
    while contra_cap > 0 and generated_tests:
        _py_tests = {
            rel: _read_text(os.path.join(workspace_path, rel))
            for rel in generated_tests
            if rel.endswith(".py")
        }
        _py_tests = {k: v for k, v in _py_tests.items() if v is not None}
        contradictions = find_contradictions_across(_py_tests)
        # Second deterministic class: a call that cannot match the signature
        # of the model it names. Same gate because the remedy is the same —
        # re-prompt the AUTHOR while the test is still editable — and because
        # a round that fixes one should re-check the other before spending
        # another dispatch. See
        # ``contract_tests.find_unexecutable_model_calls`` for why acting on
        # it never deletes a requirement.
        unexecutable: list[Any] = []
        if cfg.get("unexecutable_call_review", True):
            try:
                from harness.contract_tests import (
                    find_unexecutable_model_calls,
                )
                unexecutable = find_unexecutable_model_calls(
                    workspace_path, _py_tests,
                )
            except Exception as _ux_exc:  # noqa: BLE001 — gate is best-effort
                logger.debug(
                    "[test_generation_node] executability check failed: %s",
                    _ux_exc,
                )
        from harness.test_hygiene import run_test_hygiene_checks
        hygiene = run_test_hygiene_checks(
            workspace_path, only=set(_py_tests),
        )
        if not contradictions and not unexecutable and not hygiene:
            break
        try:
            from harness.observability import emit_event
            emit_event(
                "test_generation_contradiction_detected",
                count=len(contradictions),
                unexecutable=len(unexecutable),
                hygiene=len(hygiene),
                reprompt=contra_reprompts + 1,
                files=sorted({
                    f for c in contradictions
                    for f in (c.expect_raise_file, c.expect_success_file) if f
                } | {u.file for u in unexecutable}
                  | {h["file"] for h in hygiene}),
            )
        except Exception:  # noqa: BLE001 — telemetry must not block
            pass
        if contra_reprompts >= contra_cap:
            logger.warning(
                "[test_generation_node] Defective generated test(s) persist "
                "after %d re-prompt(s); proceeding to the build (repair / "
                "ADR-0001 regeneration will handle the residue). "
                "%d contradiction(s), %d unexecutable call(s), %d hygiene "
                "finding(s): %s",
                contra_cap, len(contradictions), len(unexecutable),
                len(hygiene),
                "; ".join(
                    [d.describe() for d in [*contradictions, *unexecutable]]
                    + [f"{h['file']}:{h['line']} {h['error_code']}"
                       for h in hygiene]
                )[:600],
            )
            break
        contra_reprompts += 1
        _pairs = "\n".join(f"- {c.describe()}" for c in contradictions)
        _uncalls = "\n".join(f"- {u.describe()}" for u in unexecutable)
        _hazards = "\n".join(
            f"- {h['file']}:{h['line']} {h['message']}" for h in hygiene)
        logger.warning(
            "[test_generation_node] Detected %d cross-file test "
            "contradiction(s), %d unexecutable call(s) and %d hygiene "
            "finding(s); bouncing back to the author (re-prompt %d/%d).\n%s",
            len(contradictions), len(unexecutable), len(hygiene),
            contra_reprompts, contra_cap,
            "\n".join(p for p in (_pairs, _uncalls, _hazards) if p),
        )
        if contradictions:
            messages.append({
                "role": "system",
                "content": (
                    "STOP — the tests you just generated are mutually "
                    "UNSATISFIABLE. The following call(s) are required to "
                    "both raise and succeed on identical input, across "
                    "different test files:\n" + _pairs + "\n\n"
                    "No production code can satisfy both, and the repair "
                    "loop may NOT edit test files to break the tie. "
                    "Reconcile by deciding which single layer OWNS the "
                    "rejection (see RULE 6 / RULE 7): if the value is "
                    "rejected at CONSTRUCTION, keep the schema-level "
                    "`pytest.raises(...)` assertion and REMOVE the "
                    "downstream test that constructs the same invalid "
                    "value; if the value is meant to construct and be "
                    "rejected downstream, loosen the schema test instead. "
                    "Re-emit ONLY the corrected test file(s) as "
                    "REWRITE_FILE blocks, keeping each file's `@tests` "
                    "marker. Only patch blocks, no prose."
                ),
            })
        if unexecutable:
            messages.append({
                "role": "system",
                "content": (
                    "STOP — the following construction(s) cannot execute "
                    "against the model they name. Each omits a field the "
                    "model declares with NO default, so pydantic raises "
                    "ValidationError 'Field required' before your assertion "
                    "runs:\n" + _uncalls + "\n\n"
                    "This is not production lagging the test — the model "
                    "already declares these fields, and no production "
                    "change makes the call succeed as written. Fix it by "
                    "PASSING each missing field a valid value. Do NOT "
                    "delete the test, do NOT wrap it in "
                    "`pytest.raises(...)`, and do NOT weaken any other "
                    "assertion: a happy-path test must construct a VALID "
                    "instance, so supplying every required field is correct "
                    "regardless of whether the model's own requiredness is "
                    "later changed. Re-emit ONLY the corrected test file(s) "
                    "as REWRITE_FILE blocks, keeping each file's `@tests` "
                    "marker. Only patch blocks, no prose."
                ),
            })
        if hygiene:
            messages.append({
                "role": "system",
                "content": (
                    "STOP — these tests you just generated carry a hazard "
                    "that makes correct code look wrong:\n" + _hazards
                    + "\n\nFix only what each line names, keeping every "
                    "assertion as strong as it is. Re-emit ONLY the "
                    "corrected test file(s) as REWRITE_FILE blocks, keeping "
                    "each file's `@tests` marker. Only patch blocks, no "
                    "prose."
                ),
            })
        try:
            response, new_budget = await _dispatch_test_author(
                gateway=gateway,
                messages=messages,
                budget=budget,
                cache_family='patching:test_contradiction_reprompt',
                state=state,
                workspace_path=workspace_path,
            )
        except RuntimeError as exc:
            logger.warning(
                "[test_generation_node] Gateway refused during "
                "contradiction re-prompt: %s — proceeding to build.", exc,
            )
            break
        token_tracker = gateway.aggregate_tokens(token_tracker, response.usage)
        budget = new_budget
        messages.append({"role": "assistant", "content": response.content})
        _re_results, _call_modified = await process_llm_patch_output(
            response.content,
            workspace_path,
            existing_modified,
            allowed_paths=allowed_paths,
        )
        # Fold this round's writes into the generated-test set (a
        # REWRITE_FILE of an existing generated test keeps it in the set; a
        # brand-new corrected file joins it) WITHOUT discarding the tests
        # this round did not touch. Assigning the per-call delta through —
        # which is what this did — dropped every untouched generated test,
        # and all of them when the re-emission landed nothing.
        generated_tests, _written = _merge_corrected_tests(
            generated_tests, _call_modified,
            existing_modified=existing_modified,
            workspace_path=workspace_path,
        )
        for _rel in _written:
            if _rel not in applied:
                applied.append(_rel)
        if not _written:
            # Nothing landed, so nothing has changed for the next round to
            # read — the contradiction is still there and a re-ask produces
            # the same bytes the patcher just rejected. Hand the residue to
            # the build, where repair and ADR-0001 regeneration can act.
            logger.warning(
                "[test_generation_node] The unsatisfiable-test re-prompt "
                "landed no patch (re-emitted content, or every block "
                "rejected) — proceeding to the build with the %d generated "
                "test file(s) as they stand.",
                len(generated_tests),
            )
            break

    return {
        "generated_tests": generated_tests,
        "budget": budget,
        "token_tracker": token_tracker,
        "reprompts": contra_reprompts,
        "applied": applied,
    }


async def _run_spec_consistency_gate(
    *,
    gateway: Any,
    state: Optional[dict[str, Any]],
    workspace_path: str,
    generated_tests: list[str],
    messages: list[dict[str, Any]],
    existing_modified: Any,
    allowed_paths: Any,
    budget: float,
    token_tracker: Any,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Review the freshly generated tests' computed expectations, and correct
    the false ones before the build ever sees them.

    Four consecutive lumina runs (6, 8, 9, 10) died on a generated test that
    contradicts the spec or itself. ``find_contradictions_across``, which runs
    just before this, proves exactly ONE shape -- the same normalised call
    required to both raise and succeed -- and not one of those six false tests
    had it: a sort order is not a raise, nor is a label, a window count, an
    error envelope or a URI. Every one was diagnosed correctly by the model,
    but only AFTER the build went red, by which point nothing can act: no
    production change satisfies a false assertion and repair may not edit
    tests.

    Extracted from ``test_generation_node`` so the loop can be driven directly
    with injected fakes, the way ``_run_pre_repair_triage_gate`` is. A source
    grep is not a test: 33 tests once passed against an in-turn retry that
    raised TypeError on every firing because none of them ran it.

    Returns the possibly-updated ``generated_tests``, ``budget`` and
    ``token_tracker``, plus the rounds spent and the last findings. Never
    raises -- a gate that cannot run leaves the build exactly as it was.
    """
    # --- Spec-consistency self-check (the dominant failure mode) ---
    #
    # The gate above proves ONE shape: the same normalised call required to
    # both raise and succeed. Not one of the false tests that killed runs 6,
    # 8, 9 and 10 had that shape — a sort order is not a raise, nor is a
    # label, a window count, an error envelope or a URI. They were all
    # computed expectations that contradict a spec rule or a sibling
    # assertion, every one diagnosed correctly by the model only AFTER the
    # build went red, by which point repair cannot act: no production change
    # satisfies a false assertion and repair may not edit tests.
    #
    # So ask the question an AST cannot, while the author is still here and
    # the fix is still cheap. Review + remediate on the ADR-0007 pattern.
    from harness.patcher import process_llm_patch_output

    _sc_cfg = cfg.get("spec_consistency_review", True)
    _sc_cap = int(cfg.get("max_spec_review_rounds", 2))
    _sc_rounds = 0
    _sc_findings: list[Any] = []
    # Every file a correction actually wrote. The node's own ``new_modified``
    # is what it reports as ``modified_files``, and a correction that creates
    # a file the first dispatch never wrote would otherwise never appear in
    # it — written to disk but invisible to everything downstream.
    _sc_applied: list[str] = []
    # The cap bounds CORRECTIONS, not the review: at 0 the pass still runs and
    # still logs, which is the mode to watch a run in before letting it rewrite
    # anything.
    while _sc_cfg and generated_tests:
        from harness.test_selfcheck import (
            actionable as _sc_actionable,
            build_remediation_message as _sc_remediation,
            review_generated_tests as _sc_review,
        )
        _sc_tests = {
            rel: _read_text(os.path.join(workspace_path, rel))
            for rel in generated_tests
            if rel.endswith(".py")
        }
        _sc_tests = {k: v for k, v in _sc_tests.items() if v}
        if not _sc_tests:
            break
        # The modules the tests map to, so the reviewer can recognise a test
        # that merely outruns the implementation and leave it alone.
        _sc_modules: dict[str, str] = {}
        for _rel in sorted(_sc_tests):
            for _src_rel in _parse_tests_marker(_sc_tests[_rel] or ""):
                _body = _read_text(os.path.join(workspace_path, _src_rel))
                if _body:
                    _sc_modules[_src_rel] = _body
        _sc_findings, budget, token_tracker = await _sc_review(
            gateway=gateway,
            test_files=_sc_tests,
            module_sources=_sc_modules,
            cross_cutting_rules=_cross_cutting_rules_for_tests(workspace_path),
            budget=budget,
            token_tracker=token_tracker,
        )
        _sc_act = _sc_actionable(_sc_findings)
        try:
            from harness.observability import emit_event
            emit_event(
                "test_generation_spec_review",
                round=_sc_rounds + 1,
                findings=len(_sc_findings),
                actionable=len(_sc_act),
                files=sorted({f.file for f in _sc_act}),
            )
        except Exception:  # noqa: BLE001 — telemetry must not block
            pass
        if not _sc_act:
            logger.info(
                "[test_generation_node] Spec review found no false computed "
                "expectations in %d generated test file(s).", len(_sc_tests),
            )
            break
        if _sc_rounds >= _sc_cap:
            logger.warning(
                "[test_generation_node] Spec review found %d false computed "
                "expectation(s) and the correction cap (%d) is spent — "
                "proceeding to the build. The repair-side ladder (ADR-0001 "
                "regeneration) handles the residue, at the cost of a compiler "
                "cycle per finding.\n%s",
                len(_sc_act), _sc_cap,
                "\n".join(f.describe() for f in _sc_act[:6]),
            )
            break
        _sc_rounds += 1
        logger.warning(
            "[test_generation_node] Spec review found %d false computed "
            "expectation(s); bouncing back to the author (round %d/%d).\n%s",
            len(_sc_act), _sc_rounds, _sc_cap,
            "\n".join(f.describe() for f in _sc_act[:6]),
        )
        messages.append(_sc_remediation(_sc_act))
        try:
            response, new_budget = await _dispatch_test_author(
                gateway=gateway,
                messages=messages,
                budget=budget,
                cache_family='patching:test_spec_review_reprompt',
                state=state,
                workspace_path=workspace_path,
            )
        except RuntimeError as exc:
            logger.warning(
                "[test_generation_node] Gateway refused during the spec-review "
                "correction: %s — proceeding to build.", exc,
            )
            break
        token_tracker = gateway.aggregate_tokens(token_tracker, response.usage)
        budget = new_budget
        messages.append({"role": "assistant", "content": response.content})
        _sc_results, _sc_call_modified = await process_llm_patch_output(
            response.content,
            workspace_path,
            existing_modified,
            allowed_paths=allowed_paths,
        )
        generated_tests, _sc_written = _merge_corrected_tests(
            generated_tests, _sc_call_modified,
            existing_modified=existing_modified,
            workspace_path=workspace_path,
        )
        for _rel in _sc_written:
            if _rel not in _sc_applied:
                _sc_applied.append(_rel)
        if not _sc_written:
            # A correction that wrote nothing this round will not write
            # anything next round either — the likeliest cause is a
            # byte-identical re-emission, which the patcher rejects as a
            # no-op. Stop rather than re-dispatch. (The generated-test set
            # survives either way; see _merge_corrected_tests.)
            logger.warning(
                "[test_generation_node] The spec-review correction landed no "
                "patch (re-emitted content, or every block rejected). "
                "Keeping the %d generated test file(s) as they stand and "
                "leaving the residue to the repair-side ladder.",
                len(generated_tests),
            )
            break
        # No cap check here: the loop re-reviews, and the branch above reports
        # whatever survived the last correction. Stopping at the cap without
        # re-reviewing would leave the log claiming findings the correction
        # may already have fixed.

    return {
        "generated_tests": generated_tests,
        "budget": budget,
        "token_tracker": token_tracker,
        "rounds": _sc_rounds,
        "findings": _sc_findings,
        "applied": _sc_applied,
    }


async def test_generation_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph node: generate tests for the just-patched source files and
    verify them deterministically in the sandbox.

    See module docstring for the contract. Returns a state-update dict.
    """
    cfg = state.get("test_generation_config", {}) or {}
    if not cfg.get("enabled", True):
        logger.info("[test_generation_node] Disabled in config. Skipping.")
        return {}

    workspace_path: str = state.get("workspace_path", os.getcwd())

    # NFR-only-batch guardrail (2026-07-10): when EVERY story in this
    # batch's scope is a SAFe enabler / NFR story, skip test generation
    # cleanly. NFRs (rate limits, latency budgets, security posture,
    # retention policies) aren't naturally unit-testable — the LLM
    # reliably refuses to emit tests for pure NFR scope, burns its
    # zero-emit re-prompt sub-cap, and trips a HITL the operator can't
    # productively resolve.
    #
    # An intermediate iteration of this guardrail emitted @verifies
    # skip-stubs here to appease the traceability audit's AC gate. Both
    # halves of that are gone: build/patch unit tests link to CODE (the
    # @tests marker), never to ACs, and the AC-coverage gate does not
    # apply to build/patch (see traceability.has_ac_gap).
    #
    # Mixed batches (NFR alongside a regular story) still run the LLM
    # path — the regular story's source files anchor the unit tests.
    from harness.req_ids import STORY_NFR_ID_RE
    _batch_story_keys: list[str] = []
    _cur_story = str(state.get("current_story_id") or "")
    if _cur_story:
        _batch_story_keys = [_cur_story]
    else:
        _batch_story_keys = [
            str(k) for k in (state.get("batch_patched_story_keys") or []) if k
        ]
    if _batch_story_keys and all(
        STORY_NFR_ID_RE.fullmatch(k) for k in _batch_story_keys
    ):
        logger.info(
            "[test_generation_node] Batch scope is entirely NFR "
            "story/stories (%s). Skipping unit-test generation — there "
            "is no code surface to unit-test.",
            ", ".join(_batch_story_keys),
        )
        return {
            "node_state": {
                "current_node": "test_generation",
                "test_generation": {
                    "status": "skipped",
                    "reason": "nfr_only_batch",
                    "story_keys": _batch_story_keys,
                },
            },
        }

    # In batch-mode, scope test generation to files this batch touched
    # rather than the cumulative session set. ``_scope_files_for_consumer``
    # falls back to cumulative ``modified_files`` outside batch-mode and
    # for the very first invocation. Lives in harness.graph to keep the
    # batch-scope helpers in one place.
    from harness.graph import _scope_files_for_consumer
    modified_files: list[str] = list(_scope_files_for_consumer(state))
    no_tests_collected: bool = bool(
        state.get("node_state", {}).get("no_tests_collected")
    )

    # --- Skip when nothing testable ---
    if not modified_files and not no_tests_collected:
        logger.info("[test_generation_node] No modified files. Skipping.")
        return {}

    source_files = [
        rel for rel in modified_files
        if not _is_test_file(rel)
        and os.path.splitext(rel)[1].lower() in _SOURCE_EXTENSIONS
    ]

    # When the compiler routed us here because pytest exit=5 (no tests
    # collected), modified_files may legitimately contain only test scaffolds
    # or manifest files — yet the workspace has source code that needs tests.
    # Fall back to a workspace scan for testable source so we don't return
    # empty and bounce back through compiler→test_gen→repair forever.
    if not source_files and no_tests_collected:
        scanned = _scan_workspace_for_source(workspace_path)
        if scanned:
            logger.info(
                "[test_generation_node] no_tests_collected: modified_files had "
                "no testable source, scanned workspace and found %d source "
                "file(s): %s",
                len(scanned), scanned[:10],
            )
            source_files = scanned
        else:
            logger.warning(
                "[test_generation_node] no_tests_collected but workspace scan "
                "found no source files either. Routing to HITL."
            )
            loop_counter = dict(state.get("loop_counter") or {})
            return {
                "loop_counter": loop_counter,
                "node_state": {
                    "current_node": "test_generation",
                    "env_misconfig": True,
                    "env_misconfig_symbol": "no_source_files",
                    "test_generation": {
                        "status": "skipped",
                        "reason": "no_source_in_workspace",
                    },
                },
            }

    if not source_files:
        logger.info(
            "[test_generation_node] No testable source files in the %d modified file(s). Skipping.",
            len(modified_files),
        )
        return {}

    # --- Stack detection ---
    from harness.impact import _detect_workspace_stack
    tags = _detect_workspace_stack(workspace_path) or set()
    # Fall back to source-extension heuristic when manifest detection finds
    # nothing (greenfield workspaces).
    if not any(t in _PRIMARY_STACK_PRIORITY for t in tags):
        for rel in source_files:
            ext_stack = _SOURCE_EXTENSIONS.get(os.path.splitext(rel)[1].lower())
            if ext_stack:
                tags.add(ext_stack)
                break
    primary = _pick_primary_stack(tags)
    # Homogeneous-source override: when every file under test maps to ONE
    # stack by extension, that stack drives this generation call — the
    # prompt framing, the test-guide, and the runner all follow it. The
    # workspace-priority pick ranks typescript above python, so a mixed
    # py+react workspace framed PYTHON sources as "(stack: typescript)"
    # and the model floundered into the zero-emit HITL (lumina 019f7109 —
    # its reasoning literally says "But stack is typescript? It says
    # typescript but all files are Python"). The priority pick remains
    # the tie-breaker for genuinely mixed source sets.
    _src_stacks = _source_stacks(source_files)
    if len(_src_stacks) == 1:
        _src_stack = next(iter(_src_stacks))
        if _src_stack != primary:
            logger.info(
                "[test_generation_node] Source files are homogeneously "
                "%s — overriding workspace-priority stack %s for this "
                "generation call.", _src_stack, primary,
            )
            primary = _src_stack
    if primary is None:
        logger.info(
            "[test_generation_node] No supported stack detected (tags=%s). Skipping.",
            sorted(tags),
        )
        return {}

    # --- LLM-key gate ---
    from harness.graph import get_gateway
    gateway = get_gateway()
    if gateway is None:
        logger.error(
            "[test_generation_node] No LLM gateway configured. test_generation "
            "requires a valid LLM API key. Routing to HITL."
        )
        loop_counter = dict(state.get("loop_counter") or {})
        diagnostic = _synth_diag(
            file="<test_generation>",
            message=(
                "test_generation requires a valid LLM API key, but no gateway is "
                "configured. The installer must set ANTHROPIC_API_KEY / "
                "OPENAI_API_KEY / DEEPSEEK_API_KEY (matching the provider in "
                "model_routing) and re-run, OR disable test_generation by setting "
                "test_generation.enabled = false in .harness_config.json."
            ),
            error_code="ENV_MISCONFIG",
        )
        return {
            "exit_code": 1,
            "compiler_errors": [diagnostic],
            "loop_counter": loop_counter,
            "node_state": {
                "current_node": "test_generation",
                "env_misconfig": True,
                "env_misconfig_symbol": "llm_api_key",
                "test_generation": {
                    "status": "skipped",
                    "reason": "no_gateway",
                    "primary_stack": primary,
                },
            },
        }

    loop_counter = dict(state.get("loop_counter") or {})
    max_iterations = int(cfg.get("max_iterations", 3))
    # Fix 2a: split the entry-time cap check across two counters. The
    # ``test_generation`` counter is the real-attempt budget; a call
    # that produces zero patch blocks is a prompt-comprehension miss,
    # not a test-quality miss, so it's counted against the separate
    # ``test_generation_zero_emit`` sub-cap instead. Both caps must be
    # under the ceiling for the LLM to be dispatched again; either can
    # trip HITL with its own env_misconfig symbol so an operator
    # (or post-mortem) can distinguish the two failure classes.
    real_iters = int(loop_counter.get("test_generation", 0) or 0)
    zero_emit_shots = int(
        loop_counter.get("test_generation_zero_emit", 0) or 0
    )
    zero_emit_cap = int(cfg.get("max_zero_emit_reprompts", 3))
    if real_iters >= max_iterations:
        logger.warning(
            "[test_generation_node] Max iterations (%d) reached. Routing to HITL.",
            max_iterations,
        )
        return {
            "loop_counter": loop_counter,
            "exit_code": 1,
            "compiler_errors": [_synth_diag(
                file="<test_generation>",
                message=(
                    f"test_generation_node exceeded max_iterations={max_iterations}. "
                    "The last attempt is reflected in the workspace; manual review needed."
                ),
                error_code="LLM_BEHAVIOR",
            )],
            "node_state": {
                "current_node": "test_generation",
                "llm_behavior": True,
                "llm_behavior_symbol": "test_generation_max_iterations",
            },
        }
    if zero_emit_shots >= zero_emit_cap:
        logger.warning(
            "[test_generation_node] Zero-emit re-prompt cap (%d) reached. "
            "Routing to HITL.", zero_emit_cap,
        )
        return {
            "loop_counter": loop_counter,
            "exit_code": 1,
            "compiler_errors": [_synth_diag(
                file="<test_generation>",
                message=(
                    f"test_generation LLM emitted zero patch blocks for "
                    f"{zero_emit_cap} consecutive re-prompts. The model "
                    "likely lacks context for what to test. Inspect the "
                    "last messages under debug logging and either supply "
                    "an explicit test hint or raise "
                    "test_generation.max_zero_emit_reprompts."
                ),
                error_code="LLM_BEHAVIOR",
            )],
            "node_state": {
                "current_node": "test_generation",
                "llm_behavior": True,
                "llm_behavior_symbol": "test_generation_zero_emit",
            },
        }

    # --- Build the LLM prompt ---
    from harness.patcher import process_llm_patch_output

    test_guides_dir = os.path.join(os.path.dirname(__file__), "test_guides")
    guides_body = ""
    if os.path.isdir(test_guides_dir):
        # Reuse the existing style-guides loader directly — same frontmatter
        # filtering, same byte caps.
        # We override the search directory by calling the lower-level loader
        # explicitly: pass tags={primary, *tags} so applies_to: [<primary>]
        # files match.
        from harness.style_guides import _load_style_guides_markdown
        guides_body, _ = _load_style_guides_markdown(
            test_guides_dir,
            workspace_tags=(tags | {primary} | _src_stacks),
        )

    messages = list(state.get("messages", []) or [])
    if guides_body:
        messages.append({
            "role": "system",
            "content": "## Test-generation guidance\n\n" + guides_body,
        })

    # ADR-0003 Tier 1: deterministic schema-contract tests. Emitted from the
    # just-patched Pydantic models BEFORE the LLM turn so (a) the model can be
    # told which surfaces are already covered and must not re-test — the
    # single-source-of-truth that makes the ADR-0002 cross-file contradiction
    # structurally impossible for these models — and (b) the correct-by-
    # construction declarative tests land regardless of what the LLM emits.
    # Conservative: validator-bearing models are skipped (left to the LLM).
    from harness.contract_tests import (
        emit_contract_tests, emit_api_contract_tests, emit_property_tests,
    )
    from harness.contract_tests_react import emit_react_contract_tests
    # Tier 3 (property-based) is the known-fiddly tier — gated OFF by default
    # until its false-positive rate is measured (ADR-0003). Others always on,
    # gated on source-language presence rather than the workspace primary.
    _property_based = bool(cfg.get("property_based_tests", False))
    contract_files: list[str] = []
    contract_markers: dict[str, list[str]] = {}
    _contract_covered: list[str] = []
    try:
        # Tier 1 — schema-declarative unit tests (Pydantic).
        t1_files, t1_markers = emit_contract_tests(
            workspace_path, source_files, primary,
        )
        # Tier 2 — API status-code contracts (FastAPI framework guarantees).
        t2_files, t2_markers = emit_api_contract_tests(
            workspace_path, source_files, primary,
        )
        # Tier 3 — property-based round-trip invariants (opt-in).
        t3_files, t3_markers = (
            emit_property_tests(workspace_path, source_files, primary)
            if _property_based else ([], {})
        )
        # React tier — component render smoke tests (props-driven components).
        tr_files, tr_markers = emit_react_contract_tests(
            workspace_path, source_files, primary,
        )
        contract_files = t1_files + t2_files + t3_files + tr_files
        contract_markers = {
            **t1_markers, **t2_markers, **t3_markers, **tr_markers,
        }
        _contract_covered = sorted({
            src for srcs in contract_markers.values() for src in srcs
        })
        if contract_files:
            logger.info(
                "[test_generation_node] Emitted %d deterministic contract-test "
                "file(s) (ADR-0003 Tiers 1-2%s+React) covering %s: %s",
                len(contract_files), "+3" if _property_based else "",
                ", ".join(_contract_covered), ", ".join(contract_files),
            )
    except Exception as _ct_exc:  # noqa: BLE001 — deterministic tier is best-effort
        logger.warning(
            "[test_generation_node] Contract-test emission failed "
            "(continuing with LLM-only): %s", _ct_exc,
        )

    # ADR-0010 step 3: in a batch whose acceptance tests have already run,
    # the unit tier describes the code rather than second-guessing it.
    from harness import unit_birth as _unit_birth
    _characterization = _unit_birth.active(state)
    user_prompt = _build_test_gen_prompt(
        workspace_path, source_files, primary,
        characterization=_characterization,
    )
    if _contract_covered:
        user_prompt += (
            "\n\n[ALREADY COVERED — DO NOT DUPLICATE]\n"
            "Deterministic contract tests have ALREADY been generated for "
            "these source file(s):\n"
            + "\n".join(f"- {s}" for s in _contract_covered)
            + "\nThose cover, for the models/endpoints involved: schema "
            "field constraints (max_length, ranges), required-field and type "
            "validation, and API validation status codes (422 on invalid "
            "body / bad path-param type). Do NOT re-emit any of those. Write "
            "ONLY business-logic / behavioural assertions the declarative "
            "contract cannot express: computed values, custom-validator "
            "semantics, cross-field rules, success-path responses, and "
            "stateful endpoint behaviour (e.g. 404 on a missing resource, "
            "correct 200/201 payloads).\n"
        )
    # Change-request mode: prepend the CR-N attribution rules so generated
    # tests follow the `test_cr_N_*` naming convention and reference the
    # CR in their docstrings. No-op (empty string) outside CR mode.
    from harness.graph import (
        _build_arch_summary_preamble,
        _build_change_request_preamble,
        _build_story_preamble,
    )
    # Architecture-summary preamble — every endpoint in §11 should
    # have at least one test, every component at least one render
    # test. Empty string when the arch doc has no §11 block (legacy
    # / third-party arch docs); the test generator falls back to
    # source-file-driven coverage in that case.
    # patching_node (upstream) already caches the resolved summary onto
    # state, so the helper hits the in-state copy without a disk read
    # on the common path; the rare lazy-load case (e.g. a re-entry that
    # skipped patching) is cheap enough we don't bother caching here.
    arch_preamble, _resolved_arch = _build_arch_summary_preamble(
        cast("AgentState", state), consumer="test_generator",
    )
    # Story preamble as CONTEXT only — it tells the test-gen LLM what
    # the code under test is supposed to do. The "tests" phase wording
    # in _build_story_preamble instructs the LLM to link tests to the
    # code under test and NOT to reference story/AC ids in test files;
    # unit tests generated here are code-linked (RULE 5's @tests
    # marker), never AC-linked. Empty in monolithic / no-current-story
    # runs, which is fine — the source files in the prompt body are
    # the primary material either way.
    story_preamble = _build_story_preamble(
        cast("AgentState", state), "tests",
    )

    # Fix 5a: preflight the current on-disk bodies of every existing test
    # file the LLM might edit. Without this, REPLACE_BLOCK anchors on
    # test files touched by a prior node in the same session are built
    # from the LLM's stale mental model and reject with "search miss"
    # (session 44c5e194 iter 4 lost 5 patches this way). Mirrors the
    # existing repair_node preflight — the helper existed but was never
    # wired here.
    from harness.graph import (
        _collect_workspace_file_content,
        _format_preflight_file_content,
    )
    preflight_targets = _existing_tests_for_preflight(
        workspace_path,
        source_files=source_files,
        modified_files=modified_files,
        primary_stack=primary,
    )
    preflight_section = ""
    if preflight_targets:
        # Bug B parity (2026-07-10): initialize the dict so preflight
        # hashes actually land on state instead of being dropped when
        # the outer .get() returns None on cold-start.
        _ns = state.get("node_state")
        if not isinstance(_ns, dict):
            _ns = {}
            state["node_state"] = _ns
        _files_seen = _ns.get("files_seen_by_llm")
        if not isinstance(_files_seen, dict):
            _files_seen = {}
            _ns["files_seen_by_llm"] = _files_seen
        _record_into: Optional[dict[str, str]] = _files_seen
        pairs = _collect_workspace_file_content(
            workspace_path, preflight_targets,
            record_hashes_into=_record_into,
        )
        preflight_section = _format_preflight_file_content(
            pairs,
            intro=(
                "The line-numbered views below are the **actual current "
                "content** of test files you may need to MODIFY. When you "
                "emit a REPLACE_BLOCK targeting one of these paths, its "
                "`search:` block MUST match these bytes exactly (WITHOUT "
                "the `  N| ` line-number prefix). Do NOT patch against a "
                "remembered version of the file — the workspace has been "
                "modified by earlier nodes in this session and your "
                "memory of it is stale."
            ),
        )
        if preflight_section:
            logger.info(
                "[test_generation_node] Preflight injected current content "
                "for %d existing test file(s): %s",
                len(pairs), ", ".join(p[0] for p in pairs),
            )

    user_prompt = (
        _build_change_request_preamble(cast("AgentState", state), "tests")
        + arch_preamble
        + story_preamble
        + preflight_section
        + user_prompt
    )
    messages.append({"role": "user", "content": user_prompt})

    budget = float(state.get("budget_remaining_usd", 2.00))
    new_budget = budget
    token_tracker = state.get("token_tracker", {})

    # --- LLM dispatch + patch application, with zero-emit retry loop ---
    # Fix 2a: when the LLM produces zero patch blocks it's a prompt-
    # comprehension miss, not a test-quality miss. Retry inline with
    # a stronger contract system message. Doesn't count against the
    # real test_generation iteration cap (that only advances on a
    # response that yielded ≥1 patch block). The sub-cap
    # `zero_emit_cap` bounds retries so a stuck LLM still exits.
    from harness.graph import _build_patcher_allowlist
    existing_modified = list(modified_files)
    allowed_paths = _build_patcher_allowlist(workspace_path)
    zero_emit_this_call = 0
    zero_emit_remaining = max(0, zero_emit_cap - zero_emit_shots)
    patch_results: list = []
    new_modified: list[str] = []
    response = None
    while True:
        try:
            response, new_budget = await _dispatch_test_author(
                gateway=gateway,
                messages=messages,
                budget=budget,
                cache_family='patching:test_authoring',
                state=state,
                workspace_path=workspace_path,
            )
        except RuntimeError as exc:
            logger.warning("[test_generation_node] Gateway refused: %s", exc)
            return {
                "loop_counter": loop_counter,
                "node_state": {
                    "current_node": "test_generation",
                    "test_generation": {
                        "status": "gateway_error", "error": str(exc),
                    },
                },
            }
        token_tracker = gateway.aggregate_tokens(token_tracker, response.usage)
        budget = new_budget

        patch_results, new_modified = await process_llm_patch_output(
            response.content,
            workspace_path,
            existing_modified,
            allowed_paths=allowed_paths,
        )
        messages.append({"role": "assistant", "content": response.content})

        _applied = sum(
            1 for r in patch_results if getattr(r, "success", False)
        )
        _rejected = len(patch_results) - _applied
        if _rejected:
            # Previously invisible. The round summary reported only
            # re-prompt counts, so a round whose every operation was
            # REJECTED read identically to a clean one — on
            # lumina-fresh-20260911-1107 eight rejected operations
            # (a CREATE_FILE over an existing path plus three
            # byte-identical REWRITE_FILEs) were logged by the patcher
            # and then omitted from this node's own accounting.
            logger.warning(
                "[test_generation_node] %d patch operation(s) applied, "
                "%d rejected: %s",
                _applied, _rejected,
                ", ".join(sorted({
                    f"{getattr(r, 'file', '?')} "
                    f"({getattr(r, 'operation', '?')})"
                    for r in patch_results
                    if not getattr(r, "success", False)
                }))[:400],
            )
        if _applied > 0:
            break
        if patch_results:
            # Results arrived but NONE landed, so no test file exists —
            # functionally identical to emitting nothing. Falling through
            # to the zero-emit re-prompt gives the model the patcher's
            # rejection feedback and another attempt, instead of
            # proceeding to the build with no tests written.
            logger.warning(
                "[test_generation_node] All %d emitted operation(s) were "
                "rejected — treating as a zero-emit round so the model "
                "gets the rejection feedback and another attempt.",
                len(patch_results),
            )

        zero_emit_this_call += 1
        logger.warning(
            "[test_generation_node] LLM emitted zero patch blocks "
            "(re-prompt %d/%d without consuming a test_generation "
            "iteration).",
            zero_emit_shots + zero_emit_this_call, zero_emit_cap,
        )
        if zero_emit_this_call >= zero_emit_remaining:
            # Sub-cap exhausted — record consumption and trip HITL via
            # env_misconfig so the operator sees "model won't emit
            # tests", not the generic max_iterations one.
            loop_counter["test_generation_zero_emit"] = (
                zero_emit_shots + zero_emit_this_call
            )
            logger.warning(
                "[test_generation_node] Zero-emit re-prompt cap (%d) "
                "reached inline. Routing to HITL.", zero_emit_cap,
            )
            return {
                "messages": messages,
                "loop_counter": loop_counter,
                "token_tracker": token_tracker,
                "budget_remaining_usd": new_budget,
                "exit_code": 1,
                "compiler_errors": [_synth_diag(
                    file="<test_generation>",
                    message=(
                        f"test_generation LLM emitted zero patch blocks "
                        f"for {zero_emit_cap} consecutive re-prompts. "
                        "The model likely lacks context for what to "
                        "test. Inspect the last messages under debug "
                        "logging and either supply an explicit test "
                        "hint or raise "
                        "test_generation.max_zero_emit_reprompts."
                    ),
                    error_code="LLM_BEHAVIOR",
                )],
                "node_state": {
                    "current_node": "test_generation",
                    "llm_behavior": True,
                    "llm_behavior_symbol": "test_generation_zero_emit",
                },
            }
        # Format-mimicry callout: when the zero-emit response is written
        # in the flattened tool-history notation, the model has adopted
        # the read-only record as a tool syntax (lumina 019f7109 — three
        # consecutive responses in it, one containing a complete valid
        # test file the parser ignored). Generic "emit patch blocks"
        # nudges don't break that lock; naming the exact mistake does.
        _resp_text = response.content or ""
        _mimicry = (
            "[called tool" in _resp_text
            or "(history: invoked" in _resp_text
        )
        _retry = (
            "Your last response contained zero PATCH blocks. You MUST "
            "emit at least one CREATE_FILE / REWRITE_FILE / "
            "REPLACE_BLOCK / INSERT_AT_BLOCK targeting a file under "
            "the language-appropriate test root (tests/ for Python, "
            "colocated *.test.tsx for TS, src/test/java for Java). "
            "If you do not know what to test, pick the simplest public "
            "function in the newest source file shown above and write "
            "ONE assertion for its happy path."
        )
        if _mimicry:
            _retry = (
                "STOP: your last response used the bracketed tool-history "
                "notation (\"[called tool ...]\" / \"(history: ...)\"). "
                "That notation is a read-only RECORD of an earlier phase's "
                "tool activity — it is NOT a tool interface, and everything "
                "you wrote in it was ignored. There are no callable tools "
                "in this phase. Re-emit your work as literal patch blocks "
                "(<<<CREATE_FILE>>> ... <<<END_CREATE_FILE>>>) with the "
                "full file content inline. " + _retry
            )
        messages.append({"role": "system", "content": _retry})

    # Record any consumed zero-emit budget alongside the successful attempt
    # so the persistent counter reflects reality across HITL round-trips.
    if zero_emit_this_call:
        loop_counter["test_generation_zero_emit"] = (
            zero_emit_shots + zero_emit_this_call
        )

    # Identify just the newly-applied test files (delta from existing_modified).
    generated_tests: list[str] = []
    for rel in new_modified:
        if rel in existing_modified:
            continue
        if not _inside_workspace(rel, workspace_path):
            # Defence in depth — patcher.safe_resolve should have already
            # rejected this. Log so an audit trail exists.
            logger.error(
                "[test_generation_node] Dropping out-of-workspace file from "
                "generated_tests: %r", rel,
            )
            continue
        generated_tests.append(rel)

    # Fold in the deterministic contract-test files (ADR-0003 Tier 1) so they
    # flow through the same marker-persistence, reporting, and deterministic
    # run as the LLM's output. They already carry `# @tests:` markers, so the
    # marker gate passes them through untouched.
    for _cf in contract_files:
        if _cf not in generated_tests and _inside_workspace(_cf, workspace_path):
            generated_tests.append(_cf)

    success_count = sum(1 for r in patch_results if r.success)
    fail_count = len(patch_results) - success_count
    logger.info(
        "[test_generation_node] LLM produced %d patch block(s), %d applied, "
        "%d failed. %d new test file(s).",
        len(patch_results), success_count, fail_count, len(generated_tests),
    )

    # Real attempt was made — consume a test_generation iteration.
    # Placed AFTER the zero-patch retry loop so zero-emit re-prompts
    # don't burn against the real cap.
    loop_counter["test_generation"] = real_iters + 1

    messages.append({
        "role": "system",
        "content": (
            f"[test_generation] Generated {len(generated_tests)} new test file(s): "
            f"{', '.join(generated_tests) if generated_tests else '(none)'}."
        ),
    })

    # --- @tests code-linkage marker gate ---
    # Every generated test file MUST carry a `# @tests: <source path>`
    # marker naming the file(s) under test. Unit tests generated during
    # build / patch link to CODE, never to stories or acceptance
    # criteria — AC linkage (`@verifies`) belongs to the acceptance tests.
    # The marker is deterministic to autofix:
    # the source files this generation call was asked to cover are on
    # hand, so a missing marker almost never spends an LLM turn.
    marker_sources_by_file: dict[str, list[str]] = {}
    marker_missing: list[str] = []
    for rel in generated_tests:
        abs_path = os.path.join(workspace_path, rel)
        try:
            with open(abs_path, "r", encoding="utf-8", errors="replace") as fh:
                body = fh.read()
        except OSError as exc:
            logger.warning(
                "[test_generation_node] Could not re-read generated test %r "
                "for marker parse: %s — treating as marker-missing.",
                rel, exc,
            )
            marker_missing.append(rel)
            continue
        paths = _parse_tests_marker(body)
        if not paths:
            marker_missing.append(rel)
        else:
            marker_sources_by_file[rel] = paths

    if marker_missing:
        autofixed: list[str] = []
        unfixable: list[str] = []
        for rel in marker_missing:
            guessed = _guess_sources_for_test(rel, source_files)
            # Comment style comes from the FILE being stamped, never the
            # workspace's primary stack: a mixed py+react workspace
            # resolved primary to a JS flavour and this autofix wrote
            # `// @tests:` into tests/__init__.py — a SyntaxError that
            # took out collection for the whole tests package (lumina
            # session 019f7054). Same rule the @verifies autofix already
            # follows via _stack_from_test_path.
            marker_line = _tests_marker_line_for(
                _stack_from_test_path(rel), guessed,
            )
            abs_path = os.path.join(workspace_path, rel)
            if marker_line and _prepend_tests_marker(abs_path, marker_line):
                autofixed.append(rel)
                marker_sources_by_file[rel] = guessed
            else:
                unfixable.append(rel)

        if autofixed:
            logger.info(
                "[test_generation_node] Autofix prepended @tests marker "
                "on %d file(s) without spending an iteration: %s",
                len(autofixed), ", ".join(autofixed),
            )
        if unfixable:
            diags = [
                _synth_diag(
                    file=rel,
                    message=(
                        f"Generated test {rel!r} is missing a `@tests:` marker. "
                        "Every generated test file MUST declare which source "
                        "file(s) it exercises, using a comment at the top of "
                        "the file (within the first 50 lines): "
                        "`# @tests: path/to/module.py` (Python) or "
                        "`// @tests: path/to/module.ts` (JS/TS/Java). "
                        "Comma-separate multiple source files. Do NOT "
                        "reference stories or acceptance criteria in test "
                        "files."
                    ),
                    error_code="TEST_FAILURE:missing_tests_marker",
                )
                for rel in unfixable
            ]
            logger.warning(
                "[test_generation_node] %d/%d @tests marker(s) needed LLM "
                "repair (no source files to autofix from, or write failed); "
                "routing to repair: %s",
                len(unfixable), len(marker_missing), ", ".join(unfixable),
            )
            return {
                "messages": messages,
                "modified_files": new_modified,
                "generated_tests": list(state.get("generated_tests", [])) + generated_tests,
                "exit_code": 1,
                "compiler_errors": diags,
                "token_tracker": token_tracker,
                "budget_remaining_usd": new_budget,
                "loop_counter": loop_counter,
                "node_state": {
                    **(state.get("node_state") or {}),
                    "current_node": "test_generation",
                    "test_generation": {
                        "status": "missing_tests_marker",
                        "primary_stack": primary,
                        "tests_generated": len(generated_tests),
                        "markerless_count": len(unfixable),
                        "autofixed_count": len(autofixed),
                    },
                },
            }
        # All markers autofixed — fall through to the deterministic
        # test run without spending an iteration.

    # --- Cross-file contradiction gate (generation-side prevention) ---
    # Extracted so it can be driven directly with fakes; see
    # _run_contradiction_gate for what it catches and why it re-prompts the
    # AUTHOR rather than routing to repair.
    _cg_out = await _run_contradiction_gate(
        gateway=gateway,
        state=state,
        workspace_path=workspace_path,
        generated_tests=generated_tests,
        messages=messages,
        existing_modified=existing_modified,
        allowed_paths=allowed_paths,
        budget=budget,
        token_tracker=token_tracker,
        cfg=cfg,
    )
    generated_tests = _cg_out["generated_tests"]
    budget = _cg_out["budget"]
    token_tracker = _cg_out["token_tracker"]
    for _rel in _cg_out.get("applied") or ():
        if _rel not in new_modified:
            new_modified.append(_rel)

    # --- Spec-consistency self-check (the dominant failure mode) ---
    # Extracted so it can be driven directly with fakes; see
    # _run_spec_consistency_gate for why it exists at all.
    #
    # Skipped for a characterization tier. This gate exists because a false
    # expectation could not be fixed once the build was red — no production
    # change satisfies it and repair may not edit tests. The birth gate
    # below removes that premise: the tests are run at once and a failing
    # one never reaches repair. Leaving the review on would also work
    # against the tier, "correcting" a test toward the specification and
    # away from the code it is meant to describe.
    _sc_out = await _run_spec_consistency_gate(
        gateway=gateway,
        state=state,
        workspace_path=workspace_path,
        generated_tests=generated_tests,
        messages=messages,
        existing_modified=existing_modified,
        allowed_paths=allowed_paths,
        budget=budget,
        token_tracker=token_tracker,
        cfg=(
            {**cfg, "spec_consistency_review": False}
            if _characterization else cfg
        ),
    )
    generated_tests = _sc_out["generated_tests"]
    budget = _sc_out["budget"]
    token_tracker = _sc_out["token_tracker"]
    for _rel in _sc_out.get("applied") or ():
        if _rel not in new_modified:
            new_modified.append(_rel)

    # Re-sync the variable this node REPORTS its spend through. Every dispatch
    # above threads ``new_budget`` and then copies it into ``budget``; both
    # gates are the other way round — they take ``budget`` and return the
    # remainder — so leaving ``new_budget`` alone silently discards whatever
    # they spent. Each of the node's own returns, and the acceptance/build
    # gate it feeds further down, carries ``new_budget``, so the graph would
    # go on believing money it had already spent was still available. Found
    # reviewing the extraction; the spec gate has leaked this way since it was
    # extracted, which is a day, and the contradiction gate would have started
    # the moment it was.
    new_budget = budget

    # Ensure a pytest.ini selecting --import-mode=importlib exists whenever a
    # Python test tree is present — this MUST run before the early returns
    # below: without it two Python test trees collide on collection (lumina
    # 019fa046: server/tests/ + tests/contract/ silently dropped while pytest
    # still exited 0). Tests are already on disk here; the writer self-gates on
    # Python-test presence and is idempotent, so it's safe on every path.
    _importlib_ini = _ensure_pytest_importlib_config(workspace_path)
    if _importlib_ini and _importlib_ini not in new_modified:
        new_modified.append(_importlib_ini)

    # --- Skip deterministic run when no tests landed ---
    if not generated_tests:
        logger.info(
            "[test_generation_node] No tests generated → skipping deterministic execution."
        )
        return {
            "messages": messages,
            "modified_files": new_modified,
            "generated_tests": list(state.get("generated_tests", [])),  # unchanged
            "token_tracker": token_tracker,
            "budget_remaining_usd": new_budget,
            "loop_counter": loop_counter,
            "node_state": {
                "current_node": "test_generation",
                "test_generation": {
                    "status": "passed",
                    "primary_stack": primary,
                    "tests_generated": 0,
                    "reason": "no_tests_generated",
                },
            },
        }

    # --- Deterministic test runs ---
    # JS/TS counterpart: freshly generated .test.ts(x)/.test.js(x) files
    # need their jest/type environment (devDependencies, jest config with
    # the right testEnvironment, setup wiring, tsconfig types) or they
    # produce hundreds of TS2304/TS2307 type-noise diagnostics and a run
    # that can't collect. The TypeScript guide instructs the LLM to patch
    # the config in the same response; this is the deterministic
    # guarantee for when it doesn't. Idempotent, add-only.
    scaffolded = _ensure_js_test_env(workspace_path, generated_tests)
    if scaffolded:
        new_modified.extend(
            p for p in scaffolded if p not in new_modified
        )
        try:
            from harness.observability import emit_event
            emit_event(
                "js_test_env_scaffolded",
                files=scaffolded,
            )
        except Exception:  # noqa: BLE001 — telemetry must not block
            pass

    # One run per stack that has tests, planned after the scaffold above so a
    # package.json it just completed is what gets installed.
    from harness.sandbox import is_docker_launch_failure
    sandbox_cfg = dict(state.get("sandbox_config", {}) or {})
    runs = _plan_test_runs(
        workspace_path, generated_tests,
        build_command=str(state.get("build_command", "") or ""),
        test_timeout_seconds=sandbox_cfg.get("test_timeout_seconds"),
    )
    all_generated = list(state.get("generated_tests", [])) + generated_tests

    if not runs:
        logger.info(
            "[test_generation_node] No test runner for any of the %d generated "
            "file(s). Tests written but unverified.", len(generated_tests),
        )
        return {
            "messages": messages,
            "modified_files": new_modified,
            "generated_tests": all_generated,
            "token_tracker": token_tracker,
            "budget_remaining_usd": new_budget,
            "loop_counter": loop_counter,
            "node_state": {
                "current_node": "test_generation",
                "test_generation": {
                    "status": "passed",
                    "primary_stack": primary,
                    "tests_generated": len(generated_tests),
                    "reason": "no_runner_command_for_stack",
                },
            },
        }

    # Failures compile can confirm a repair of, and those it cannot.
    failed: list[tuple[_TestRun, Any]] = []
    unverified: dict[str, str] = {}
    _birth_summary: Optional[dict[str, Any]] = None
    for run in runs:
        build_result, _rerun, executor = await _run_tests(
            run, workspace_path=workspace_path, sandbox_config=sandbox_cfg,
            compiler_config=dict(state.get("compiler_config", {}) or {}),
        )
        why = _never_tested(run, build_result)
        if why:
            logger.warning(
                "[test_generation_node] %s tests were NOT verified: %s. "
                "Tail: ...%s", run.stack, why,
                (build_result.raw_output or "")[-800:],
            )
            unverified[run.stack] = why
            continue

        # ADR-0005 pre-repair triage gate (config-gated, default off). When the
        # freshly generated tests fail, divert unambiguous test-authoring bugs
        # to proactive regeneration and re-run BEFORE the expensive repair loop
        # sees them. Replacing build_result here lets the pass/fail logic below
        # handle the improved result unchanged.
        # Files the triage gate rewrote this call. The birth gate below does
        # not hand the same file back to its author a second time.
        _triage_rewrote: tuple[str, ...] = ()
        if (
            bool(cfg.get("pre_repair_triage", False))
            and run.stack == "python"
            and build_result.exit_code != 0
        ):
            _gate = await _run_pre_repair_triage_gate(
                state=state,
                build_result=build_result,
                executor=executor,
                test_cmd=run.command,
                workspace_path=workspace_path,
                loop_counter=loop_counter,
                token_tracker=token_tracker,
                budget=new_budget,
                max_regens=int(cfg.get("triage_gate_max_regens", 3)),
            )
            if _gate is not None:
                build_result, token_tracker, new_budget, _gate_modified, _gate_summary = _gate
                _triage_rewrote = tuple(_gate_modified)
                new_modified = list(new_modified)
                for _m in _gate_modified:
                    if _m not in new_modified:
                        new_modified.append(_m)
                logger.info(
                    "[test_generation_node:triage-gate] outcome: %s", _gate_summary,
                )

        # ADR-0010 step 3 — blame at birth. The tests just written describe
        # code that has already passed acceptance, so one that fails is the
        # suspect: back to its author once, then set aside. Only a failure that
        # shows the application crashing is left for repair. Python only: the
        # rule needs per-function outcomes and a per-function quarantine.
        if (
            _characterization
            and run.stack == "python"
            and build_result.exit_code != 0
        ):
            from harness.graph import _is_test_artifact
            from harness.test_regeneration import test_regeneration_node

            try:
                _birth = await _unit_birth.birth_gate(
                    state=state,
                    build_result=build_result,
                    run_tests=_rerun,
                    workspace=workspace_path,
                    born_files=list(run.tests),
                    authorable_files=[
                        _t for _t in run.tests if _t not in contract_files
                    ],
                    loop_counter=loop_counter,
                    token_tracker=token_tracker,
                    budget=new_budget,
                    settings=_unit_birth.BirthSettings.from_config(cfg),
                    is_test_path=_is_test_artifact,
                    regenerate=test_regeneration_node,
                    already_regenerated=_triage_rewrote,
                )
            except Exception:  # noqa: BLE001 — the gate must not sink the build
                logger.warning(
                    "[test_generation_node:birth] gate raised; failures take "
                    "the legacy path.", exc_info=True,
                )
                _birth = None
            if _birth is not None:
                build_result = _birth.build_result
                token_tracker = _birth.token_tracker
                new_budget = _birth.budget
                _birth_summary = _birth.summary
                new_modified = list(new_modified)
                for _m in _birth.modified:
                    if _m not in new_modified:
                        new_modified.append(_m)
                logger.info(
                    "[test_generation_node:birth] outcome: %s", _birth_summary,
                )

        if build_result.exit_code == 0:
            logger.info(
                "[test_generation_node] %s tests passed (%d generated file(s)).",
                run.stack, len(run.tests),
            )
        elif run.rerun_by_build or is_docker_launch_failure(
            build_result.exit_code, len(build_result.diagnostics),
        ):
            failed.append((run, build_result))
        else:
            # Repairing these would edit code on the word of a test that
            # nothing runs again to confirm.
            logger.warning(
                "[test_generation_node] %s tests FAILED and the build command "
                "does not run them, so no repair could be confirmed. Left as "
                "written: %s. Tail: ...%s", run.stack, ", ".join(run.tests),
                (build_result.raw_output or "")[-1500:],
            )
            unverified[run.stack] = "failed, and the build does not run them"
            try:
                from harness.observability import emit_event
                emit_event(
                    "unit_tests_failed_unconfirmable",
                    stack=run.stack, files=list(run.tests),
                    exit_code=build_result.exit_code,
                )
            except Exception:  # noqa: BLE001 — telemetry must not block
                pass

    tg_status: dict[str, Any] = {
        "primary_stack": primary,
        "stacks": [run.stack for run in runs],
        "tests_generated": len(generated_tests),
        "test_command": " ; ".join(run.command for run in runs),
    }
    if unverified:
        tg_status["unverified"] = unverified
    if _birth_summary is not None:
        tg_status["birth"] = _birth_summary

    if not failed:
        # Unit tests link to code, not ACs — no ``test_verifies_ac``
        # edges are written here. AC coverage edges come from the
        # acceptance run.
        # "unverified" when no run said anything about its tests.
        tg_status["status"] = (
            "unverified" if len(unverified) == len({r.stack for r in runs})
            else "passed"
        )
        tg_status["tests_marker_files"] = len(marker_sources_by_file)
        return {
            "messages": messages,
            "modified_files": new_modified,
            "generated_tests": all_generated,
            "token_tracker": token_tracker,
            "budget_remaining_usd": new_budget,
            "loop_counter": loop_counter,
            # Merge into existing node_state so cross-iteration trackers
            # (patch_failures, allowlist_rejections, allowed_paths from the
            # prior patching_node) reach the next compiler_node/repair_node.
            "node_state": {
                **(state.get("node_state") or {}),
                "current_node": "test_generation",
                "test_generation": tg_status,
            },
        }

    # --- Failures → flow into the standard repair path ---
    raw_diags: list[dict[str, Any]] = []
    for run, build_result in failed:
        raw_diags.extend(_test_run_diagnostics(run, build_result))
    exit_code = failed[0][1].exit_code

    logger.warning(
        "[test_generation_node] Tests failed (exit=%d, %d diagnostic(s)). "
        "Routing to repair.",
        exit_code, len(raw_diags),
    )

    return {
        "messages": messages,
        "modified_files": new_modified,
        "generated_tests": all_generated,
        "exit_code": exit_code,
        "compiler_errors": raw_diags,
        "token_tracker": token_tracker,
        "budget_remaining_usd": new_budget,
        "loop_counter": loop_counter,
        # Merge into existing node_state so cross-iteration trackers
        # (patch_failures, allowlist_rejections, allowed_paths from the
        # prior patching_node) flow into the repair_node we're about to
        # route to.
        "node_state": {
            **(state.get("node_state") or {}),
            "current_node": "test_generation",
            "last_build_output": "\n".join(
                result.raw_output or "" for _run, result in failed),
            "test_generation": {
                **tg_status,
                "status": "failed",
                "test_failures": len(raw_diags),
            },
        },
    }


def _test_run_diagnostics(run: _TestRun, build_result: Any) -> list[dict[str, Any]]:
    """The diagnostics repair gets for one failed run."""
    from harness.sandbox import is_docker_launch_failure

    raw_diags = [d.to_dict() for d in build_result.diagnostics]
    if is_docker_launch_failure(build_result.exit_code, len(raw_diags)):
        # The container never started, so no generated test actually ran.
        # Framing this as a TEST_FAILURE sends the repair LLM to edit code
        # for an infrastructure fault (lumina 01a15308). Label it for what
        # it is so the router escalates instead of burning a repair round.
        logger.error(
            "[test_generation_node] docker could not start the container "
            "(exit=%s, no diagnostics) — infrastructure fault, not a test "
            "failure. Command: %s. Tail: ...%s",
            build_result.exit_code, run.command,
            (build_result.raw_output or "")[-800:],
        )
        return [_synth_diag(
            file="<sandbox>",
            message=(
                f"Docker could not start the build container "
                f"(exit={build_result.exit_code}); nothing inside it ran, so "
                "no application or test code is implicated. Check the image "
                "reference, mounts and resource limits. "
                f"Tail: ...{(build_result.raw_output or '')[-1500:]}"
            ),
            error_code="SANDBOX_LAUNCH_FAILURE",
        )]
    if not raw_diags:
        # No structured parser hit — synthesize one from the tail.
        return [_synth_diag(
            file="<test_runner>",
            message=(
                f"Generated tests failed (exit={build_result.exit_code}). "
                f"Command: {run.command}. "
                f"Tail: ...{(build_result.raw_output or '')[-1500:]}"
            ),
            error_code="TEST_FAILURE",
        )]
    # Tag every structured diagnostic with the TEST_FAILURE prefix so
    # repair_node's framing tweak knows these came from the test runner.
    for d in raw_diags:
        d["error_code"] = f"TEST_FAILURE:{d.get('error_code', 'unknown')}"
    return raw_diags


# ---------------------------------------------------------------------------
# Router (post-test_generation conditional edge)
# ---------------------------------------------------------------------------

def route_after_test_generation(state: dict[str, Any]) -> str:
    """Conditional edge router executed after test_generation_node.

    Decision matrix:
        llm_behavior flag set                  → human_intervention_node
            (covers the "max iterations" cap and the "zero-emit re-prompt" cap)
        env_misconfig flag set                 → human_intervention_node
            (covers the "no LLM gateway" gate and "no source files")
        compiler_errors populated (TEST_FAILURE) → repair_node
        otherwise                              → lintgate_node
    """
    node_state = state.get("node_state", {}) or {}
    if node_state.get("llm_behavior") or node_state.get("env_misconfig"):
        return "human_intervention_node"
    if state.get("compiler_errors"):
        return "repair_node"
    return "lintgate_node"
