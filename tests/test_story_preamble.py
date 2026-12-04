"""Unit tests for harness.graph._build_story_preamble (step 5)."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness import story_state
from harness.graph import _build_story_preamble


@pytest.fixture
def workspace(tmp_path: Path) -> str:
    ws_dir = tmp_path / "preamble-ws"
    ws_dir.mkdir()
    ws = str(ws_dir)
    app = story_state.app_name_for_workspace(ws)
    conn = story_state.open_story_db()
    try:
        story_state.create_features(conn, app, [
            {"feature_key": "auth", "name": "Auth"},
        ])
        story_state.create_stories(conn, app, [{
            "title": "Add /register endpoint",
            "feature": "auth",
            "description": "POST /register creates a user.",
            "acceptance_criteria": [
                "POST /register with valid payload returns 201",
                "Duplicate email returns 409",
            ],
            "scope_files": ["src/auth/register.py"],
            "external_ref": None,
        }, {
            "title": "CR-bridged story",
            "feature": "auth",
            "acceptance_criteria": ["Some criterion"],
            "external_ref": "CR-7",
        }])
    finally:
        conn.close()
    return ws


# ---------------------------------------------------------------------------
# No story → empty preamble (the default — preserves today's flow)
# ---------------------------------------------------------------------------

def test_no_active_story_returns_empty():
    state = {"workspace_path": "/tmp/nowhere", "current_story_id": ""}
    assert _build_story_preamble(state, "patching") == ""


def test_missing_workspace_returns_empty():
    state = {"current_story_id": "STORY-1"}
    assert _build_story_preamble(state, "patching") == ""


def test_unknown_story_id_returns_empty(workspace: str):
    state = {
        "workspace_path": workspace,
        "current_story_id": "STORY-999",
    }
    assert _build_story_preamble(state, "patching") == ""


# ---------------------------------------------------------------------------
# Active story → preamble includes scope + acceptance criteria + markers
# ---------------------------------------------------------------------------

def test_preamble_includes_key_title_and_criteria(workspace: str):
    state = {
        "workspace_path": workspace,
        "current_story_id": "STORY-1",
        "story_scope_files": ["src/auth/register.py"],
    }
    preamble = _build_story_preamble(state, "patching")
    assert "STORY-1" in preamble
    assert "Add /register endpoint" in preamble
    assert "POST /register with valid payload returns 201" in preamble
    assert "Duplicate email returns 409" in preamble
    assert "src/auth/register.py" in preamble


def test_preamble_no_acs_avoids_contradiction(tmp_path: Path):
    # A story with NO recorded acceptance criteria must NOT tell the model to
    # "focus on the acceptance criteria below" and then show "(none recorded)"
    # — that self-contradiction sent the model hunting the spec for criteria
    # the block implied were missing (lumina 019fff37 empty patching output).
    ws_dir = tmp_path / "noac-ws"
    ws_dir.mkdir()
    ws = str(ws_dir)
    app = story_state.app_name_for_workspace(ws)
    conn = story_state.open_story_db()
    try:
        story_state.create_features(conn, app, [{"feature_key": "f", "name": "F"}])
        story_state.create_stories(conn, app, [{
            "title": "Display upcoming birthdays dashboard",
            "feature": "f",
            "acceptance_criteria": [],
            "scope_files": ["src/dashboard.py"],
            "external_ref": None,
        }])
    finally:
        conn.close()
    state = {"workspace_path": ws, "current_story_id": "STORY-1"}
    p = _build_story_preamble(state, "patching")
    assert "Display upcoming birthdays dashboard" in p     # title still shown
    assert "(none recorded)" not in p                      # no misleading bullet
    assert "Focus on the acceptance criteria below" not in p
    assert "Implement the behaviour its title describes" in p
    assert "Do NOT go hunting" in p                        # counters the hunt


def test_preamble_reconciles_build_everything_with_one_story(workspace: str):
    # Prompt defect #3: the standing "build the software" task must be
    # reconciled with per-turn scoping so the model doesn't try to build the
    # whole spec in one story turn.
    state = {"workspace_path": workspace, "current_story_id": "STORY-1"}
    p = _build_story_preamble(state, "patching")
    assert "delivered INCREMENTALLY, one story per turn" in p
    assert "this turn does NOT build the whole spec" in p
    # Must NOT assert earlier code is present (false when earlier gen failed /
    # the workspace is still empty — the model correctly distrusts it and loops
    # re-listing the workspace; lumina 01a00022).
    assert "earlier stories are already on disk" not in p
    assert "MAY STILL BE EMPTY OR SPARSE" in p
    assert "CREATE it" in p


def test_preamble_marker_contract_for_patching(workspace: str):
    state = {
        "workspace_path": workspace,
        "current_story_id": "STORY-1",
    }
    preamble = _build_story_preamble(state, "patching")
    assert "# STORY-1: " in preamble
    assert "// STORY-1: " in preamble
    # Not the test naming rule on the patching phase.
    assert "test_story_1_" not in preamble


def test_preamble_tests_phase_forbids_story_linkage_in_tests(workspace: str):
    """Unit-test model: the tests-phase preamble instructs the LLM to
    link tests to the CODE under test and explicitly forbids story/AC
    ids in test files — the old `test_story_1_*` naming convention is
    retired."""
    state = {
        "workspace_path": workspace,
        "current_story_id": "STORY-1",
    }
    preamble = _build_story_preamble(state, "tests")
    assert "test_story_1_" not in preamble
    assert "never to stories or" in preamble
    assert "acceptance run" in preamble


def test_preamble_emits_dual_markers_for_cr_bridged_story(workspace: str):
    state = {
        "workspace_path": workspace,
        "current_story_id": "STORY-2",
    }
    preamble = _build_story_preamble(state, "patching")
    assert "STORY-2" in preamble
    assert "CR-7" in preamble
    assert "BOTH" in preamble


def test_preamble_uses_state_scope_files_over_db_when_set(workspace: str):
    """The state's story_scope_files takes precedence; this lets
    story_loop_node override per-resume edits."""
    state = {
        "workspace_path": workspace,
        "current_story_id": "STORY-1",
        "story_scope_files": ["override/path.py"],
    }
    preamble = _build_story_preamble(state, "patching")
    assert "override/path.py" in preamble
    assert "src/auth/register.py" not in preamble


def test_preamble_warns_about_cross_story_coupling(workspace: str):
    state = {
        "workspace_path": workspace,
        "current_story_id": "STORY-1",
        "story_scope_files": ["src/auth/register.py"],
    }
    preamble = _build_story_preamble(state, "patching")
    assert "cross-story coupling" in preamble.lower() or "TRACEABILITY.md" in preamble


def test_a_ui_story_is_given_the_application_root(workspace: str):
    state = {
        "workspace_path": workspace, "flow": "build",
        "current_story_id": "STORY-1",
        "story_scope_files": ["client/src/pages/Register.tsx"],
    }
    preamble = _build_story_preamble(state, "patching")
    assert "client/src/App.tsx" in preamble
    assert "mount there every page" in preamble
    # Test generation is not asked to change the application.
    assert "client/src/App.tsx" not in _build_story_preamble(state, "tests")
