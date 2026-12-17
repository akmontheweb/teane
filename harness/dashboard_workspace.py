"""Workspace-scoped views for the operator dashboard.

Three concerns live here:

1. **Workspace status widget** — three tiles reading the flow-completion
   markers at ``<workspace>/.teane/last_{build,patch,deploy}.json``
   (written by :mod:`harness.flow_state`) plus a "Run test" gate driven
   by :func:`harness.flow_state.check_test_prereqs`.
2. **CR-DEFECT file serving** — a path-traversal-safe endpoint that
   serves the change requests ``teane test`` writes, so the operator can
   read them from the session-detail page.
3. **Standalone traceability page** — ``/workspaces/<app>/traceability``
   linked from the dashboards landing for operators who want the
   workspace audit without opening a specific session.

Read-only; no writes land through this module.
"""

from __future__ import annotations

import html
import logging
import mimetypes
import os
from typing import Any, Optional
from urllib.parse import quote

logger = logging.getLogger(__name__)


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


# ---------------------------------------------------------------------------
# Workspace status widget
# ---------------------------------------------------------------------------

_TRACKED_FLOWS = ("build", "patch", "deploy")


def render_workspace_status_widget(workspace_path: str) -> str:
    """Render the per-workspace status card.

    Reads ``<workspace>/.teane/last_{build,patch,deploy}.json`` via
    :func:`harness.flow_state.read_flow_completion` and renders three
    tiles with the last session id + completion time. The Test tile
    consults :func:`harness.flow_state.check_test_prereqs` and either
    surfaces the prereq gap (linking to /run/deploy) or a "Ready"
    button linking to /run/test.

    Returns an empty string when the workspace path isn't usable so the
    session-detail page doesn't accumulate an empty card on fresh runs.
    """
    if not workspace_path or not os.path.isdir(workspace_path):
        return ""

    try:
        from harness.flow_state import check_test_prereqs, read_flow_completion
    except ImportError:
        return ""

    tiles: list[str] = []
    for flow in _TRACKED_FLOWS:
        record = read_flow_completion(workspace_path, flow)
        tiles.append(_render_flow_tile(flow, record))
    tiles.append(_render_test_gate_tile(workspace_path, check_test_prereqs))

    return (
        "<div class='card'><h2>Workspace status</h2>"
        f"<p class='muted'>{_esc(workspace_path)}</p>"
        "<div class='workspace-status-grid'>"
        + "".join(tiles) +
        "</div></div>"
    )


def _render_flow_tile(flow: str, record: Optional[dict[str, Any]]) -> str:
    if not record:
        return (
            "<div class='tile tile--muted'>"
            f"<h3>{_esc(flow.title())}</h3>"
            "<p class='muted'>No clean completion recorded.</p>"
            "</div>"
        )
    sid = record.get("session_id") or ""
    completed_at = record.get("completed_at") or ""
    exit_code = record.get("exit_code")
    return (
        "<div class='tile'>"
        f"<h3>{_esc(flow.title())}</h3>"
        f"<p>Session: <code>{_esc(sid)}</code></p>"
        f"<p>Completed: {_esc(completed_at)}</p>"
        f"<p>Exit: <code>{_esc(exit_code)}</code></p>"
        "</div>"
    )


def _render_test_gate_tile(workspace_path: str, check_fn) -> str:
    try:
        ok, reason = check_fn(workspace_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[workspace-status] prereq check failed: %s", exc)
        return (
            "<div class='tile tile--muted'>"
            "<h3>Test</h3>"
            "<p class='muted'>Could not evaluate prerequisites.</p>"
            "</div>"
        )
    if ok:
        ws_q = quote(workspace_path, safe="")
        return (
            "<div class='tile tile--green'>"
            "<h3>Test</h3>"
            "<p>Prerequisites met.</p>"
            f"<p><a href='/run/test?workspace={ws_q}' "
            "class='bx--btn bx--btn--primary bx--btn--sm'>"
            "Run test</a></p>"
            "</div>"
        )
    return (
        "<div class='tile tile--muted'>"
        "<h3>Test</h3>"
        f"<p class='muted'>Blocked: {_esc(reason)}</p>"
        "<p><a href='/run/deploy' class='bx--btn bx--btn--tertiary bx--btn--sm'>"
        "Deploy first</a></p>"
        "</div>"
    )


# ---------------------------------------------------------------------------
# Standalone traceability page (Phase 3.2 finish)
# ---------------------------------------------------------------------------

def render_workspace_traceability_page(workspace_path: str) -> str:
    """Standalone per-workspace traceability page.

    Wraps the same ``render_traceability_card`` used on the
    session-detail page so the workspace-keyed view and the in-session
    view stay in lock-step.
    """
    if not workspace_path:
        return (
            "<div class='card'><p class='muted'>"
            "Pass <code>?path=&lt;workspace&gt;</code> to render the audit "
            "for a specific workspace.</p></div>"
        )
    try:
        from harness.dashboard_v5views import render_traceability_card
    except ImportError:
        return "<div class='card'><p class='muted'>Traceability views unavailable.</p></div>"
    card = render_traceability_card(workspace_path)
    if not card:
        return (
            "<div class='card'><p class='muted'>"
            "Workspace not found or audit unavailable.</p></div>"
        )
    return card


# ---------------------------------------------------------------------------
# CR-DEFECT file serving (Phase 4.4)
# ---------------------------------------------------------------------------

def workspace_file_payload(
    workspace_path: str, relpath: str, *, change_requests_dir: str = "change_requests",
) -> tuple[int, str, bytes]:
    """Return ``(status, content_type, body)`` for the workspace-file
    GET endpoint.

    Serves only the change requests ``teane test`` writes: the resolved
    target must lie directly in the workspace's change request folder and be named
    as :mod:`harness.test_defects` names them.

    Returns ``(404, "text/plain", b"...")`` for any rejection so a
    malicious caller can't distinguish "file missing" from "denied".
    """
    if not workspace_path or not relpath:
        return 404, "text/plain", b"not found\n"
    ws_root = os.path.realpath(os.path.expanduser(workspace_path))
    if not os.path.isdir(ws_root):
        return 404, "text/plain", b"not found\n"

    # Reject literal absolute relpaths; we want the operator-supplied
    # query parameter to always join under the workspace root.
    if os.path.isabs(relpath):
        return 404, "text/plain", b"not found\n"

    target = os.path.realpath(os.path.join(ws_root, relpath))
    cr_root = os.path.realpath(os.path.join(ws_root, change_requests_dir))
    from harness.test_defects import FILE_RE

    basename = os.path.basename(target)
    if os.path.dirname(target) != cr_root or not FILE_RE.match(basename):
        return 404, "text/plain", b"not found\n"

    # All checks passed; serve the file.
    if not os.path.isfile(target):
        return 404, "text/plain", b"not found\n"
    try:
        with open(target, "rb") as fh:
            data = fh.read()
    except OSError:
        return 404, "text/plain", b"not found\n"
    ctype, _ = mimetypes.guess_type(basename)
    return 200, ctype or "application/octet-stream", data
