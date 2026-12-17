"""Tests for the workspace-status + CR-DEFECT file-serving module.

``workspace_file_payload`` serves one kind of file to an operator: a change
request ``teane test`` wrote. A loose check would let them read any file of the
workspace, or of the machine through ``..``.
"""

from __future__ import annotations

import json

import pytest


# ---------------------------------------------------------------------------
# CR-DEFECT file serving
# ---------------------------------------------------------------------------


@pytest.fixture
def workspace_with_defect(tmp_path):
    """What ``teane test`` leaves, among files that are not its own."""
    ws = tmp_path / "ws"
    crs = ws / "change_requests"
    (crs / "applied").mkdir(parents=True)
    (crs / "CR-DEFECT-STORY-001-AC-1.md").write_text("badge is missing\n")
    (crs / "CR-7.md").write_text("the operator's own")
    (crs / "CR-DEFECT-evil.sh").write_text("rm -rf /\n")
    (crs / "applied" / "CR-DEFECT-STORY-002-AC-1.md").write_text("old")
    (ws / ".env").write_text("API_KEY=hunter2")
    (crs / "CR-DEFECT-link.md").symlink_to(ws / ".env")
    return ws


def test_workspace_file_payload_serves_a_defect(workspace_with_defect):
    from harness.dashboard_workspace import workspace_file_payload
    status, ctype, body = workspace_file_payload(
        str(workspace_with_defect), "change_requests/CR-DEFECT-STORY-001-AC-1.md")
    assert status == 200
    assert ctype.startswith("text/")
    assert b"badge is missing" in body


@pytest.mark.parametrize("relpath", [
    "change_requests/CR-7.md", "change_requests/CR-DEFECT-evil.sh",
    "change_requests/applied/CR-DEFECT-STORY-002-AC-1.md",
    "change_requests/CR-DEFECT-link.md", "change_requests", ".env",
])
def test_workspace_file_payload_serves_nothing_else(workspace_with_defect, relpath):
    from harness.dashboard_workspace import workspace_file_payload
    assert workspace_file_payload(str(workspace_with_defect), relpath)[0] == 404


def test_workspace_file_payload_rejects_traversal_with_dotdot(
    workspace_with_defect,
):
    """The classic ``../../etc/passwd`` escape attempt — the realpath
    check must catch this even before the basename allowlist."""
    from harness.dashboard_workspace import workspace_file_payload
    status, ctype, body = workspace_file_payload(
        str(workspace_with_defect),
        "../../../etc/passwd",
    )
    assert status == 404


def test_workspace_file_payload_rejects_absolute_relpath(
    workspace_with_defect,
):
    """Operator query parameter must be relative — absolute paths land
    outside the workspace and are rejected outright."""
    from harness.dashboard_workspace import workspace_file_payload
    status, ctype, body = workspace_file_payload(
        str(workspace_with_defect),
        "/etc/passwd",
    )
    assert status == 404


def test_workspace_file_payload_rejects_missing_workspace(tmp_path):
    from harness.dashboard_workspace import workspace_file_payload
    status, ctype, body = workspace_file_payload(
        str(tmp_path / "does-not-exist"),
        "change_requests/CR-DEFECT-x/narrative.txt",
    )
    assert status == 404


# ---------------------------------------------------------------------------
# Workspace status widget
# ---------------------------------------------------------------------------


def test_render_workspace_status_widget_lists_three_flow_tiles(tmp_path):
    """The widget renders one tile per tracked flow + the test-gate
    tile. With no markers yet they all render the "no clean
    completion" empty-state but the structure stays consistent."""
    from harness.dashboard_workspace import render_workspace_status_widget
    ws = tmp_path / "ws"
    ws.mkdir()
    html = render_workspace_status_widget(str(ws))
    assert "Workspace status" in html
    assert "Build" in html and "Patch" in html and "Deploy" in html
    assert "Test" in html
    # No markers → muted state, no run-test button.
    assert "Run test" not in html


def test_render_workspace_status_widget_renders_completed_marker(tmp_path):
    """When a marker file exists, the corresponding tile shows the
    session id + completion timestamp instead of the empty-state."""
    from harness.dashboard_workspace import render_workspace_status_widget
    ws = tmp_path / "ws"
    teane_dir = ws / ".teane"
    teane_dir.mkdir(parents=True)
    (teane_dir / "last_build.json").write_text(json.dumps({
        "flow": "build",
        "session_id": "abc123",
        "completed_at": "2026-06-30T12:00:00Z",
        "exit_code": 0,
    }))
    html = render_workspace_status_widget(str(ws))
    assert "abc123" in html
    assert "2026-06-30" in html
