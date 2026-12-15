"""Regression tests for the repair-loop robustness pass triggered by
session 7c30bce2:

  - Tier 1A: ``_compose_node_build_command`` installs subdir deps when
    root delegates via ``cd X && npm run build``.
  - Tier 1B: ``_diagnostics_look_like_install_failure`` flags missing-
    module dominated diagnostics so the reflection prompt can bias the
    judge toward an install/build fix.
  - Tier 2A: REPLACE_BLOCK matcher tolerates single ↔ double quote drift.
  - Tier 2B: REPLACE_BLOCK matcher tolerates leading-whitespace drift
    (tabs vs spaces).
  - Tier 2C: idempotency no-op detection survives whitespace drift in
    the LLM's re-emitted ``replace`` text.
  - Tier 3A: judge-ignored gate treats an attempted-but-failed patch on
    a judge-named file as compliance, not distraction.
  - Tier 3B: no_progress accounting does not tick on the first round
    that produces real diagnostics after an empty prior reading.
  - Tier 3C: patcher rollup log carries a per-file reason classifier.
"""

from __future__ import annotations

import pytest

import asyncio
import json
from pathlib import Path

from harness.cli import (
    _compose_node_build_command,
    _extract_delegate_subdirs,
)
from harness.graph import (
    _RE_WS_SOURCE_PATH,
    _prove_oscillation_contradiction,
    _detect_state_reverts,
    _workspace_imports_of,
    _diagnostics_look_like_install_failure,
    _missing_module_matches_workspace_source,
)
from harness.patcher import (
    TextPatcher,
    _classify_patch_failure,
    _quote_normalize,
    _whitespace_tolerant_match,
)


# ---------------------------------------------------------------------------
# Tier 1A — _compose_node_build_command handles root-delegating-to-subdir
# ---------------------------------------------------------------------------


def _write_pkg(path: Path, data: dict) -> str:
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_compose_node_build_command_installs_delegated_subdirs(tmp_path):
    """When root scripts.build is ``cd client && npm run build`` and
    ``client/package.json`` exists, the composed command MUST run
    ``cd client && npm install`` before the root install. Without this,
    the subdir's deps never materialise and the build fails with 100+
    missing-module errors (session 7c30bce2 root cause)."""
    (tmp_path / "client").mkdir()
    _write_pkg(tmp_path / "client" / "package.json", {"name": "client"})
    root_pkg = _write_pkg(tmp_path / "package.json", {
        "name": "root",
        "scripts": {
            "build": "cd client && npm run build",
            "dev": "concurrently \"cd client && npm run dev\"",
        },
        "devDependencies": {"concurrently": "^8.0.0"},
    })
    cmd = _compose_node_build_command(root_pkg)
    assert "(cd client && npm install)" in cmd
    # Subdir install runs FIRST so the root build (which cds in) finds
    # node_modules populated.
    assert cmd.index("(cd client && npm install)") < cmd.index("npm install &&")


def test_compose_node_build_command_skips_workspaces(tmp_path):
    """When the root package.json declares ``workspaces``, npm itself
    installs subdir deps — we must NOT emit redundant ``cd X && npm
    install`` steps."""
    (tmp_path / "packages" / "app").mkdir(parents=True)
    _write_pkg(tmp_path / "packages" / "app" / "package.json", {"name": "app"})
    root_pkg = _write_pkg(tmp_path / "package.json", {
        "name": "root",
        "workspaces": ["packages/*"],
        "scripts": {"build": "cd packages/app && npm run build"},
    })
    cmd = _compose_node_build_command(root_pkg)
    assert "(cd packages/app && npm install)" not in cmd


def test_compose_node_build_command_skips_missing_subdir(tmp_path):
    """A stale ``cd <name>`` reference in a script with no matching
    package.json on disk must NOT inject a doomed ``cd``. Without this
    guard the build dies with ``No such file or directory`` and traps
    the repair loop on a non-bug."""
    root_pkg = _write_pkg(tmp_path / "package.json", {
        "name": "root",
        "scripts": {"build": "cd ghost && npm run build"},
    })
    cmd = _compose_node_build_command(root_pkg)
    assert "cd ghost" not in cmd


def test_extract_delegate_subdirs_rejects_unsafe_names():
    """Subdir names containing bash metacharacters must be dropped so
    we never inject a shell-injection primitive into the build cmd."""
    scripts = {
        "build": "cd ; rm -rf / && npm run build",  # semicolon
        "test": "cd $EVIL && npm test",             # variable
    }
    assert _extract_delegate_subdirs(scripts) == []


def test_extract_delegate_subdirs_dedups_and_orders():
    scripts = {
        "build": "cd client && npm run build",
        "dev": "cd client && npm run dev",
        "test": "cd server && npm test",
    }
    out = _extract_delegate_subdirs(scripts)
    assert out == ["client", "server"]


# ---------------------------------------------------------------------------
# Tier 1B — install-failure heuristic flags the right pattern
# ---------------------------------------------------------------------------


def test_install_failure_heuristic_flags_ts2307_dominated_set():
    """The session 7c30bce2 pattern: a wall of TS2307 missing-module
    errors → heuristic returns True so the judge prompt gets the hint."""
    diags = [
        {"error_code": "TS2307", "message": "Cannot find module 'react'"},
        {"error_code": "TS2307", "message": "Cannot find module 'axios'"},
        {"error_code": "TS2307", "message": "Cannot find module 'vitest'"},
        {"error_code": "TS17004", "message": "Cannot use JSX without a flag"},
    ]
    assert _diagnostics_look_like_install_failure(diags) is True


def test_install_failure_heuristic_ignores_pure_code_errors():
    """A failing-set of real type errors → False; we don't want the
    install-failure hint contaminating a legitimate code repair."""
    diags = [
        {"error_code": "TS2322", "message": "Type 'string' is not assignable"},
        {"error_code": "TS2345", "message": "Argument of type 'number'"},
        {"error_code": "TS2554", "message": "Expected 2 arguments, got 1"},
    ]
    assert _diagnostics_look_like_install_failure(diags) is False


def test_install_failure_heuristic_handles_python_imports():
    """Python ModuleNotFoundError / ImportError patterns also flag."""
    diags = [
        {"error_code": "ModuleNotFoundError", "message": "No module named 'fastapi'"},
        {"error_code": "ImportError", "message": "cannot import name 'X'"},
    ]
    assert _diagnostics_look_like_install_failure(diags) is True


def test_install_failure_heuristic_empty_input():
    assert _diagnostics_look_like_install_failure([]) is False


def test_install_failure_heuristic_flags_pytest_asyncio_missing():
    """Session 116667f5 pattern: pytest collector raises
    ``AssertionError: Failed: async def functions are not natively
    supported.`` for every async test when pytest-asyncio is missing
    from ``requirements.txt`` or ``asyncio_mode`` isn't set. The error
    code is a bare ``AssertionError`` — none of the code prefixes
    match — so only the message-fragment path can flip the heuristic
    and point the judge at the manifest instead of the test source."""
    diags = [
        {
            "error_code": "AssertionError",
            "message": (
                "Failed: async def functions are not natively supported."
            ),
        },
        {
            "error_code": "AssertionError",
            "message": (
                "Failed: async def functions are not natively supported."
            ),
        },
        {"error_code": "OperationalError", "message": "OperationalError"},
        {
            "error_code": "RuntimeError",
            "message": "RuntimeError: Database connection failed",
        },
    ]
    # Half the set (2/4) matches — the majority threshold `matched * 2 >=
    # len(diagnostics)` is satisfied (2*2 == 4), so the hint fires.
    assert _diagnostics_look_like_install_failure(diags) is True


# ---------------------------------------------------------------------------
# Tier 1D — reflection-prompt escape-hatch gates on file:line availability
# and the parser strips any leftover ``<file>`` placeholder. Session
# 116667f5: repair #2 resolved the only prior error (SyntaxError) and
# introduced 4 new AssertionError/OperationalError/RuntimeError entries
# with no file:line. ``top_persisted_diagnostics`` was empty; the judge
# reasoned into the "insufficient data" branch but had no <file> to
# substitute, so it shipped the literal placeholder back. The verdict
# then contaminated the next repair round's prompt and logs.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tier 1C — path-wiring vs install-failure disambiguation. Session
# 3193a24f: pytest ran with CWD=`server/` (subdir detector's fault) and
# `server/tests/conftest.py` imported `from server.app...`. Pytest
# reported `ModuleNotFoundError: No module named 'server'` and returned
# exit 4 (usage error, because conftest failed at rootdir discovery).
# The install-failure heuristic matched on shape and the judge steered
# repair toward adding `server` to requirements.txt — nonsensical, since
# `server/` was a scaffolded source directory. Three rounds burned.
# ---------------------------------------------------------------------------


def test_missing_module_returns_workspace_source_dir(tmp_path):
    """When the missing name IS a workspace source dir, return it — the
    caller uses this to override the install-failure hint."""
    (tmp_path / "server").mkdir()
    diags = [{
        "error_code": "ModuleNotFoundError",
        "message": "ModuleNotFoundError: No module named 'server'",
    }]
    assert _missing_module_matches_workspace_source(diags, str(tmp_path)) == "server"


def test_missing_module_handles_dotted_paths(tmp_path):
    """`No module named 'server.app'` also resolves to the top-level
    package — sys.path resolution keys on the leading segment."""
    (tmp_path / "server").mkdir()
    diags = [{
        "error_code": "ModuleNotFoundError",
        "message": "No module named 'server.app.config'",
    }]
    assert _missing_module_matches_workspace_source(diags, str(tmp_path)) == "server"


def test_missing_module_returns_none_when_not_workspace_source(tmp_path):
    """`No module named 'fastapi'` — fastapi is not a workspace dir, so
    the classic install-failure path stays in charge."""
    diags = [{
        "error_code": "ModuleNotFoundError",
        "message": "No module named 'fastapi'",
    }]
    assert _missing_module_matches_workspace_source(diags, str(tmp_path)) is None


def test_missing_module_returns_none_for_pure_code_errors(tmp_path):
    """Non-missing-module diagnostics never trip this heuristic."""
    (tmp_path / "server").mkdir()
    diags = [
        {"error_code": "AssertionError", "message": "assert 3 == 2"},
        {"error_code": "TypeError", "message": "unexpected argument"},
    ]
    assert _missing_module_matches_workspace_source(diags, str(tmp_path)) is None


def test_missing_module_handles_ts2307(tmp_path):
    """TS2307's ``Cannot find module 'client'`` form also matches when
    the name is a workspace source dir (monorepo React case)."""
    (tmp_path / "client").mkdir()
    diags = [{
        "error_code": "TS2307",
        "message": "Cannot find module 'client'",
    }]
    assert _missing_module_matches_workspace_source(diags, str(tmp_path)) == "client"


# ---------------------------------------------------------------------------
# Tier 2A — quote-style tolerance
# ---------------------------------------------------------------------------


def test_quote_normalize_collapses_both_quote_chars():
    """The normalizer reduces both kinds of quote to the same char so a
    rstrip-tolerant comparison can match across quote-style drift."""
    a = _quote_normalize("import X from 'lib';")
    b = _quote_normalize('import X from "lib";')
    assert a == b


def test_whitespace_tolerant_match_with_quote_normalize_finds_single_match():
    """Search uses single quotes; file uses double quotes — the
    quote-aware normalizer yields a single byte-offset match."""
    original = 'import X from "lib";\n'
    search = "import X from 'lib';"
    matches = _whitespace_tolerant_match(
        original, search, normalize=_quote_normalize,
    )
    assert len(matches) == 1
    assert matches[0] == 0


# ---------------------------------------------------------------------------
# Tier 2B — leading-whitespace tolerance
# ---------------------------------------------------------------------------


def test_whitespace_tolerant_match_default_rejects_indent_drift():
    """The default rstrip-only normaliser must NOT match across leading
    tab-vs-space drift — that would be unsafe (e.g. matching code at the
    wrong block nesting level)."""
    original = "build:\n\trm -rf out\n"  # tab-indented
    search = "build:\n    rm -rf out\n"  # space-indented
    assert _whitespace_tolerant_match(original, search) == []


def test_whitespace_tolerant_match_full_strip_handles_indent_drift():
    """With ``normalize=str.strip`` the matcher tolerates leading
    whitespace drift — Tier 2B's indent-tolerant fallback in
    replace_block uses this for Makefile / Python / YAML."""
    original = "build:\n\trm -rf out\n"
    search = "build:\n    rm -rf out\n"
    matches = _whitespace_tolerant_match(original, search, normalize=str.strip)
    assert len(matches) == 1


# ---------------------------------------------------------------------------
# Tier 2C — idempotency no-op detection survives whitespace drift
# ---------------------------------------------------------------------------


def test_replace_block_no_op_detected_under_whitespace_drift(tmp_path):
    """LLM re-emits a patch whose ``replace`` text matches the file's
    current content modulo whitespace — must be classified as no-op so
    the repair loop doesn't trip on a non-bug."""
    target = tmp_path / "Makefile"
    target.write_text("build:\n\trm -rf out\n", encoding="utf-8")  # tabs
    engine = TextPatcher(str(tmp_path))
    # LLM emits a "replace" that the file already matches, with spaces
    # where the file has tabs. Search picks the (no-longer-present)
    # pre-patch shape so exact-byte search misses.
    result = asyncio.run(engine.replace_block(
        "Makefile",
        search="build:\n\techo hi\n",           # pre-patch shape, gone
        replace="build:\n    rm -rf out\n",     # already at target (spaces)
    ))
    assert result.success is True
    assert getattr(result, "no_op", False) is True


# ---------------------------------------------------------------------------
# Tier 3A — judge-ignored gate considers attempted patches
# ---------------------------------------------------------------------------


class _StubResult:
    """Minimal PatchResult shape for the gate's getattr inspection."""
    def __init__(self, file, success, no_op=False):
        self.file = file
        self.success = success
        self.no_op = no_op


# ---------------------------------------------------------------------------
# Tier 3C — patcher failure-reason classifier
# ---------------------------------------------------------------------------


def test_classify_patch_failure_recognises_search_miss():
    err = "Search block not found in foo.py. Your search did not match..."
    assert _classify_patch_failure(err) == "search miss"


def test_classify_patch_failure_recognises_allowlist():
    err = "Patch to .env rejected: not in skill allowlist."
    assert _classify_patch_failure(err) == "allowlist denied"


def test_classify_patch_failure_recognises_ambiguous():
    err = "Search block matched 3 regions in Makefile under whitespace-tolerant comparison."
    assert _classify_patch_failure(err) == "ambiguous match"


def test_classify_patch_failure_recognises_missing_file():
    err = "File not found: foo.py. Use CREATE_FILE for new files."
    assert _classify_patch_failure(err) == "file missing"


def test_classify_patch_failure_falls_back_for_unknown():
    assert _classify_patch_failure("disk full") == "error"
    assert _classify_patch_failure("") == "unknown"


# ---------------------------------------------------------------------------
# Fix D — low-signal escalation. Session 116667f5 spun for six repair
# rounds because pytest's bare AssertionError diagnostics gave the judge
# nothing to localize; it kept returning the ``insufficient data`` sentinel
# and the loop treated that as "hold the counter steady" — silently
# spinning until the total_repairs ceiling. The escalation gates on a
# NEW counter (``consecutive_low_signal_rounds``) so a streak of low-
# signal verdicts widens the repair prompt with the raw build-output
# tail without polluting the distraction circuit-breaker.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tier 2D — indent-tolerant tier re-anchors the REPLACEMENT indentation
# ---------------------------------------------------------------------------


def test_indent_tolerant_replace_reanchors_python_indentation(tmp_path):
    """When the LLM's whole block is uniformly outdented (method emitted
    at column 0 while the file has it at column 4), the strip tier
    matches — but the replacement must land at the FILE's indentation,
    not the LLM's, or the patch corrupts Python."""
    target = tmp_path / "svc.py"
    target.write_text(
        "class Svc:\n"
        "    def score(self):\n"
        "        return 1\n",
        encoding="utf-8",
    )
    engine = TextPatcher(str(tmp_path))
    result = asyncio.run(engine.replace_block(
        "svc.py",
        search="def score(self):\n    return 1\n",      # outdented by 4
        replace="def score(self):\n    return 2\n",     # same drift
    ))
    assert result.success is True
    body = target.read_text(encoding="utf-8")
    assert "    def score(self):\n        return 2\n" in body, (
        f"replacement landed at the wrong indentation:\n{body}"
    )


def test_indent_reanchor_helper_handles_strip_direction(tmp_path):
    """Delta in the other direction: the LLM over-indented relative to
    the file — the common prefix is removed from the replacement."""
    from harness.patcher import _reindent_replace_for_match
    original = "def f():\n    return 1\n"
    search = "    def f():\n        return 1\n"      # over-indented by 4
    replace = "    def f():\n        return 2\n"
    fixed = _reindent_replace_for_match(original, search, replace, 0)
    assert fixed == "def f():\n    return 2\n"


def test_indent_reanchor_falls_back_verbatim_on_ragged_delta():
    from harness.patcher import _reindent_replace_for_match
    original = "  a\n      b\n"
    search = "a\n  b\n"  # deltas differ per line (2 vs 4) — inconsistent
    replace = "c\n"
    assert _reindent_replace_for_match(original, search, replace, 0) == "c\n"


# ---------------------------------------------------------------------------
# Tier 2E — elided-middle ("...") matching
# ---------------------------------------------------------------------------


def test_elided_middle_replaces_anchors_and_preserves_middle(tmp_path):
    target = tmp_path / "mod.py"
    target.write_text(
        "def top():\n"
        "    return 'old-top'\n"
        "\n"
        "def middle():\n"
        "    return 'untouched'\n"
        "\n"
        "def bottom():\n"
        "    return 'old-bottom'\n",
        encoding="utf-8",
    )
    engine = TextPatcher(str(tmp_path))
    result = asyncio.run(engine.replace_block(
        "mod.py",
        search=(
            "def top():\n"
            "    return 'old-top'\n"
            "...\n"
            "def bottom():\n"
            "    return 'old-bottom'\n"
        ),
        replace=(
            "def top():\n"
            "    return 'new-top'\n"
            "...\n"
            "def bottom():\n"
            "    return 'new-bottom'\n"
        ),
    ))
    assert result.success is True
    body = target.read_text(encoding="utf-8")
    assert "new-top" in body and "new-bottom" in body
    assert "return 'untouched'" in body, "elided middle must be preserved"
    assert "old-top" not in body and "old-bottom" not in body


def test_elided_middle_refuses_ambiguous_anchor():
    from harness.patcher import _elided_match_replace
    original = "x = 1\ny = 2\nx = 1\nz = 3\n"
    # First anchor "x = 1" appears twice — must refuse, not guess.
    assert _elided_match_replace(
        original, "x = 1\n...\nz = 3\n", "x = 9\n...\nz = 9\n",
    ) is None


def test_elided_middle_requires_matching_marker_counts():
    from harness.patcher import _elided_match_replace
    original = "a\nb\nc\n"
    # Search has one marker, replace has none — shape mismatch.
    assert _elided_match_replace(original, "a\n...\nc\n", "a2\nc2\n") is None


def test_elided_middle_ignored_when_no_marker():
    from harness.patcher import _elided_match_replace
    assert _elided_match_replace("a\nb\n", "a\nb\n", "a\nc\n") is None


# ---------------------------------------------------------------------------
# Revert / oscillation detection (lumina-run3-20260914-1330).
#
# Over six repair rounds the judge alternated between `default=1` and
# `default=lambda: 1` on one SQLAlchemy column, and the model applied every
# reversal:
#
#     0028  1 -> lambda: 1      0035  lambda: 1 -> 1
#     0031  lambda: 1 -> 1      0037  1 -> lambda: 1
#     0033  1 -> lambda: 1      0039  lambda: 1 -> 1
#
# Seven edits, net effect zero, twelve consecutive DISTRACTION verdicts, and
# the run died on the auto-resume cap. Both spellings are equivalent —
# SQLAlchemy applies `default=` at flush time either way — so neither could
# satisfy an assertion on a freshly constructed instance.
#
# Every existing counter read this as progress, because each patch applied
# cleanly. This is the only signal that sees the cycle.
# ---------------------------------------------------------------------------


def _write(ws, rel, text):
    import os
    p = os.path.join(ws, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(text)


class TestRevertDetection:

    def test_a_b_a_cycle_is_flagged(self, tmp_path):
        ws, rel, lc = str(tmp_path), "app/models/birthday.py", {}
        _write(ws, rel, "default=1")
        assert _detect_state_reverts(ws, [rel], lc) == []      # A, first sight
        _write(ws, rel, "default=lambda: 1")
        assert _detect_state_reverts(ws, [rel], lc) == []      # B, new state
        _write(ws, rel, "default=1")
        assert _detect_state_reverts(ws, [rel], lc) == [rel]   # A again

    def test_forward_progress_is_never_flagged(self, tmp_path):
        """Three genuinely different states in a row are convergence, not a
        cycle — the detector must stay silent."""
        ws, rel, lc = str(tmp_path), "app/m.py", {}
        for text in ("v1", "v2", "v3", "v4"):
            _write(ws, rel, text)
            assert _detect_state_reverts(ws, [rel], lc) == []

    def test_repeated_observation_of_a_stable_file_is_never_a_revert(
        self, tmp_path,
    ):
        """``modified_files`` is CUMULATIVE across the session, so every
        repair round re-hashes every file ever touched. Recording each
        sighting made a stable file's history grow [A, A, A...] and it then
        matched its own earlier copy.

        lumina-run4-20260914-1608 flagged 17 files per round on this —
        .gitignore and Makefile among them — which would have drowned the
        real signal and told the judge it was cycling when it was not.
        Recording transitions rather than observations is the fix.
        """
        ws, rel, lc = str(tmp_path), "app/m.py", {}
        _write(ws, rel, "stable")
        for _ in range(8):
            assert _detect_state_reverts(ws, [rel], lc) == []
        # One state recorded, not eight.
        assert lc["file_state_history"][rel] == lc["file_state_history"][rel][:1]

    def test_a_revert_still_fires_after_many_stable_observations(
        self, tmp_path,
    ):
        """Suppressing repeats must not suppress the real signal."""
        ws, rel, lc = str(tmp_path), "app/m.py", {}
        _write(ws, rel, "A")
        for _ in range(5):
            _detect_state_reverts(ws, [rel], lc)
        _write(ws, rel, "B")
        for _ in range(5):
            _detect_state_reverts(ws, [rel], lc)
        _write(ws, rel, "A")
        assert _detect_state_reverts(ws, [rel], lc) == [rel]

    def test_unchanged_content_is_not_a_revert(self, tmp_path):
        """Writing the same bytes again is a no-op, which the patcher
        already reports. Double-counting it here would fire on every
        idempotent re-emission."""
        ws, rel, lc = str(tmp_path), "app/m.py", {}
        _write(ws, rel, "same")
        _detect_state_reverts(ws, [rel], lc)
        assert _detect_state_reverts(ws, [rel], lc) == []

    def test_the_lumina_six_round_oscillation(self, tmp_path):
        """Replay the real sequence and count how early it is caught."""
        ws, rel, lc = str(tmp_path), "server/app/models/birthday.py", {}
        seq = ["default=1", "default=lambda: 1", "default=1",
               "default=lambda: 1", "default=1", "default=lambda: 1",
               "default=1"]
        first_catch = None
        for i, text in enumerate(seq):
            _write(ws, rel, text)
            if _detect_state_reverts(ws, [rel], lc) and first_catch is None:
                first_catch = i
        # Caught on the third write — the first return to a prior state —
        # not after seven.
        assert first_catch == 2

    def test_per_file_isolation(self, tmp_path):
        ws, lc = str(tmp_path), {}
        _write(ws, "a.py", "x")
        _write(ws, "b.py", "y")
        _detect_state_reverts(ws, ["a.py", "b.py"], lc)
        _write(ws, "a.py", "z")
        _write(ws, "b.py", "y2")
        _detect_state_reverts(ws, ["a.py", "b.py"], lc)
        _write(ws, "a.py", "x")          # a reverts, b does not
        _write(ws, "b.py", "y3")
        assert _detect_state_reverts(ws, ["a.py", "b.py"], lc) == ["a.py"]

    def test_history_is_bounded(self, tmp_path):
        ws, rel, lc = str(tmp_path), "app/m.py", {}
        for i in range(40):
            _write(ws, rel, f"v{i}")
            _detect_state_reverts(ws, [rel], lc, keep=5)
        assert len(lc["file_state_history"][rel]) <= 5

    def test_missing_file_is_skipped(self, tmp_path):
        assert _detect_state_reverts(str(tmp_path), ["gone.py"], {}) == []

    def test_empty_input_is_safe(self, tmp_path):
        assert _detect_state_reverts(str(tmp_path), [], {}) == []
        assert _detect_state_reverts(str(tmp_path), ["", None], {}) == []


class TestWorkspaceImportResolution:
    """`_workspace_imports_of` is the downstream half of the widened
    evidence: the modules a failing file imports, which is where the wiring
    that shapes its output lives."""

    def _mk(self, tmp_path):
        import os
        for rel, body in [
            ("server/app/main.py", "x = 1\n"),
            ("server/app/db.py", "y = 2\n"),
            ("server/tests/test_api.py",
             "import pytest\n"
             "from fastapi.testclient import TestClient\n"
             "from server.app.main import create_app\n"
             "from server.app.db import get_db\n"),
        ]:
            p = os.path.join(str(tmp_path), rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w").write(body)
        return str(tmp_path)

    def test_resolves_workspace_modules(self, tmp_path):
        ws = self._mk(tmp_path)
        out = _workspace_imports_of(ws, ["server/tests/test_api.py"])
        assert "server/app/main.py" in out
        assert "server/app/db.py" in out

    def test_third_party_imports_are_skipped(self, tmp_path):
        """Naming pytest or fastapi as the blocker would be worse than
        naming nothing."""
        ws = self._mk(tmp_path)
        out = _workspace_imports_of(ws, ["server/tests/test_api.py"])
        assert not any("pytest" in f or "fastapi" in f for f in out)

    def test_capped(self, tmp_path):
        ws = self._mk(tmp_path)
        assert len(_workspace_imports_of(
            ws, ["server/tests/test_api.py"], cap=1)) == 1

    def test_missing_file_is_safe(self, tmp_path):
        assert _workspace_imports_of(str(tmp_path), ["nope.py"]) == []

    def test_relative_imports_are_skipped(self, tmp_path):
        import os
        p = os.path.join(str(tmp_path), "m.py")
        open(p, "w").write("from . import sibling\nfrom .pkg import thing\n")
        assert _workspace_imports_of(str(tmp_path), ["m.py"]) == []


# ---------------------------------------------------------------------------
# The judge's named blocker is prefetched (lumina-run5-20260914-2120).
#
# The import prefetch is one hop from the failing test and capped at 6,
# filled in iteration order. The judge named server/app/api/birthdays.py
# every round and the model asked to read it twice, but it was never
# inlined: the file is TWO hops out (the test imports server.app.main;
# main.py registers the router from api/birthdays.py), so the one-hop walk
# never reached it while earlier imports consumed the cap. The prompt
# mentioned that path 13 times and carried its source zero times.
# ---------------------------------------------------------------------------

class TestJudgeNamedPathExtraction:
    """Ordering the prefetch depends on pulling paths out of judge prose.
    Over-matching would inline noise and crowd out the real blocker."""

    def test_extracts_paths_from_a_real_blocker_sentence(self):
        text = (
            "The endpoint at server/app/api/birthdays.py:66 raises the right "
            "error but server/app/main.py overwrites the message"
        )
        assert _RE_WS_SOURCE_PATH.findall(text) == [
            "server/app/api/birthdays.py", "server/app/main.py",
        ]

    @pytest.mark.parametrize("text", [
        "the service layer sorts by first_name rather than last_name",
        "the birthdays module is fine",
        "check the config",
        "version is None instead of 1",
    ])
    def test_prose_without_paths_yields_nothing(self, text):
        assert _RE_WS_SOURCE_PATH.findall(text) == []

    def test_a_bare_filename_is_not_a_path(self):
        """Needs a directory separator — 'main.py' alone is ambiguous and
        would resolve to the wrong file in a multi-package workspace."""
        assert _RE_WS_SOURCE_PATH.findall("the bug is in main.py") == []

    @pytest.mark.parametrize("ext", ["py", "ts", "tsx", "js", "go", "rs", "java"])
    def test_common_source_extensions(self, ext):
        assert _RE_WS_SOURCE_PATH.findall(f"see src/thing.{ext} for it") == [
            f"src/thing.{ext}",
        ]

    def test_non_source_extensions_are_ignored(self):
        """A .md or .lock path in a verdict is not code to inline."""
        assert _RE_WS_SOURCE_PATH.findall("see docs/notes.md and yarn.lock") == []

    def test_line_suffix_does_not_leak_into_the_path(self):
        assert _RE_WS_SOURCE_PATH.findall("at a/b/c.py:66 the call fails") == [
            "a/b/c.py",
        ]


class TestPerFileRevertCounts:
    """A GLOBAL streak is diluted by progress elsewhere.

    lumina-run6-20260914-1230: server/app/config.py reverted SEVEN times
    while the global streak never exceeded 3, because other files kept
    advancing and clearing it. One file cycling is a complete signal on its
    own, regardless of what the rest of the round achieved.
    """

    def _w(self, ws, rel, text):
        import os
        p = os.path.join(ws, rel)
        os.makedirs(os.path.dirname(p) or ws, exist_ok=True)
        open(p, "w").write(text)

    def test_one_file_cycling_accumulates_while_another_advances(self, tmp_path):
        ws, lc = str(tmp_path), {}
        self._w(ws, "cycler.py", "A")
        self._w(ws, "mover.py", "v0")
        _detect_state_reverts(ws, ["cycler.py", "mover.py"], lc)
        for i in range(3):
            self._w(ws, "cycler.py", "B")
            self._w(ws, "mover.py", f"v{i}a")
            _detect_state_reverts(ws, ["cycler.py", "mover.py"], lc)
            self._w(ws, "cycler.py", "A")
            self._w(ws, "mover.py", f"v{i}b")
            _detect_state_reverts(ws, ["cycler.py", "mover.py"], lc)
        counts = lc["file_revert_counts"]
        assert counts.get("cycler.py", 0) >= 2
        assert "mover.py" not in counts

    def test_a_genuinely_new_state_clears_that_file(self, tmp_path):
        ws, lc = str(tmp_path), {}
        self._w(ws, "a.py", "A")
        _detect_state_reverts(ws, ["a.py"], lc)
        self._w(ws, "a.py", "B")
        _detect_state_reverts(ws, ["a.py"], lc)
        self._w(ws, "a.py", "A")
        _detect_state_reverts(ws, ["a.py"], lc)
        assert lc["file_revert_counts"].get("a.py", 0) >= 1
        self._w(ws, "a.py", "C")          # never seen before
        _detect_state_reverts(ws, ["a.py"], lc)
        assert "a.py" not in lc["file_revert_counts"]

    def test_counts_are_independent_per_file(self, tmp_path):
        ws, lc = str(tmp_path), {}
        for rel in ("x.py", "y.py"):
            self._w(ws, rel, "A")
        _detect_state_reverts(ws, ["x.py", "y.py"], lc)
        self._w(ws, "x.py", "B")
        self._w(ws, "y.py", "B")
        _detect_state_reverts(ws, ["x.py", "y.py"], lc)
        self._w(ws, "x.py", "A")
        self._w(ws, "y.py", "C")
        _detect_state_reverts(ws, ["x.py", "y.py"], lc)
        assert "x.py" in lc["file_revert_counts"]
        assert "y.py" not in lc["file_revert_counts"]


# ---------------------------------------------------------------------------
# Cross-artifact contradiction (lumina-run6-20260914-1230).
#
# harness.test_contradiction proves contradictions WITHIN one test file from
# its AST. It cannot see the contradiction that actually killed run 6, which
# is cross-artifact and only visible over time: server/tests/test_config.py:29
# requires MANAGEMENT_KEY to raise when unset, while the harness's own
# PROD_IMPORT_SMOKE check requires the module to import without it. No value
# of that setting satisfies both. config.py reverted seven times and every
# signal said "you are cycling" without anyone able to say WHY.
# ---------------------------------------------------------------------------

class TestProveOscillationContradiction:

    def _lc(self, states, diags):
        return {"file_state_history": {"config.py": states},
                "file_state_diags": diags}

    def test_the_run6_shape_is_proved(self):
        out = _prove_oscillation_contradiction(
            self._lc(["A", "B", "A"], {
                "A": ["PROD_IMPORT_SMOKE::MANAGEMENT_KEY required at import"],
                "B": ["AssertionError::test_config expects RuntimeError"],
            }),
            ["config.py"],
        )
        assert out is not None
        assert out["file"] == "config.py"
        assert out["only_a"] and out["only_b"]

    def test_a_strict_subset_is_not_a_contradiction(self):
        """One state's failures being a subset of the other's means that
        state is simply BETTER — recommending a change there is valid, so
        calling it a contradiction would wrongly forbid the right fix."""
        assert _prove_oscillation_contradiction(
            self._lc(["A", "B", "A"], {"A": ["X::1", "Y::2"], "B": ["X::1"]}),
            ["config.py"],
        ) is None

    def test_identical_diagnostics_are_not_a_contradiction(self):
        """Both states failing identically is a no-op cycle, not a conflict
        of requirements."""
        assert _prove_oscillation_contradiction(
            self._lc(["A", "B", "A"], {"A": ["X::1"], "B": ["X::1"]}),
            ["config.py"],
        ) is None

    def test_missing_diagnostics_yield_no_proof(self):
        """Unrecorded state means the cycle stays merely reported — never
        claim a proof from absent evidence."""
        assert _prove_oscillation_contradiction(
            self._lc(["A", "B", "A"], {"A": ["X::1"]}), ["config.py"],
        ) is None

    def test_a_single_state_cannot_contradict_itself(self):
        assert _prove_oscillation_contradiction(
            self._lc(["A"], {"A": ["X::1"]}), ["config.py"],
        ) is None

    def test_malformed_counters_are_safe(self):
        for lc in ({}, {"file_state_history": "nope"},
                   {"file_state_diags": None, "file_state_history": {}}):
            assert _prove_oscillation_contradiction(lc, ["config.py"]) is None
