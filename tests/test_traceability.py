"""Tests for the v5 SQL-backed traceability audit.

Replaces the legacy filesystem text-grep audit (Phase 4 of the
schema-v5 plan). Each test seeds the per-workspace state.db with
requirements / stories / ACs / link rows, then asserts what
``audit_workspace`` and ``format_report`` produce.

The conftest autouse fixture redirects ``TEANE_STATE_DB`` into a
per-test tmpdir so these tests never touch the operator's real DB.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from harness import story_state
from harness.traceability import (
    TraceabilityReport,
    UntestedCriterion,
    UntracedRequirement,
    audit_workspace,
    format_report,
)


@pytest.fixture
def workspace(tmp_path: Path) -> str:
    """Workspace dir. Its basename is the app name used to scope
    state.db rows."""
    ws = tmp_path / "trace-ws"
    ws.mkdir()
    return str(ws)


@pytest.fixture
def app(workspace: str) -> str:
    return story_state.app_name_for_workspace(workspace)


def _seed_story_with_ac(
    app: str, *, title: str = "S", ac: list[str] | None = None,
) -> int:
    """Seed one story with optional AC strings; return its story_id."""
    conn = story_state.open_story_db()
    try:
        story_state.ensure_feature(conn, app, "f", name="F")
        keys = story_state.create_stories(conn, app, [{
            "title": title, "feature": "f",
            "acceptance_criteria": list(ac or []),
        }])
        return story_state.get_story(conn, app, keys[0])["id"]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# audit_workspace — empty / vacuous cases
# ---------------------------------------------------------------------------

def test_invalid_workspace_returns_none():
    assert audit_workspace("") is None
    assert audit_workspace("/nonexistent/path/xyz") is None


def test_empty_db_returns_clean_report(workspace: str):
    """No requirements + no ACs = vacuously clean (legacy workspace
    pre-v5 ingest)."""
    report = audit_workspace(workspace)
    assert report is not None
    assert report.total_reqs == 0
    assert report.total_acs == 0
    assert report.req_coverage_pct == 100.0
    assert report.ac_coverage_pct == 100.0
    assert report.untraced == []
    assert report.untested_acs == []
    assert report.has_failures() is False


# ---------------------------------------------------------------------------
# audit_workspace — requirement-coverage gaps
# ---------------------------------------------------------------------------

def test_all_requirements_satisfied_has_no_failures(workspace: str, app: str):
    conn = story_state.open_story_db()
    try:
        story_state.create_requirements(conn, app, [
            {"req_key": "FR-001", "kind": "fr", "title": "Login"},
            {"req_key": "FR-002", "kind": "fr", "title": "Logout"},
        ])
    finally:
        conn.close()
    sid = _seed_story_with_ac(app, title="Auth flows")
    conn = story_state.open_story_db()
    try:
        story_state.link_story_to_requirements(
            conn, app, sid, ["FR-001", "FR-002"],
        )
    finally:
        conn.close()

    report = audit_workspace(workspace)
    assert report.total_reqs == 2
    assert report.traced_reqs == 2
    assert report.req_coverage_pct == 100.0
    assert report.untraced == []
    assert report.has_failures() is False


def test_unsatisfied_requirement_surfaces_as_untraced(workspace: str, app: str):
    conn = story_state.open_story_db()
    try:
        story_state.create_requirements(conn, app, [
            {"req_key": "FR-001", "kind": "fr", "title": "covered"},
            {"req_key": "FR-002", "kind": "fr", "title": "gap"},
        ])
    finally:
        conn.close()
    sid = _seed_story_with_ac(app)
    conn = story_state.open_story_db()
    try:
        story_state.link_story_to_requirements(conn, app, sid, ["FR-001"])
    finally:
        conn.close()

    report = audit_workspace(workspace)
    assert report.total_reqs == 2
    assert report.traced_reqs == 1
    assert report.req_coverage_pct == 50.0
    assert [u.req_id for u in report.untraced] == ["FR-002"]
    assert report.untraced[0].kind == "fr"
    assert report.has_failures() is True


# ---------------------------------------------------------------------------
# Hierarchical coverage rollup (lumina 019f82af)
#
# A parent requirement is satisfied when a descendant is. The parent chain is
# read from the requirements' own bodies (a story names its **Parent
# feature:**, a feature its **Parent epic:**), so a feature whose child
# stories are covered is covered — even when no DIRECT story→feature link was
# ever written. lumina left FEAT-001/FEAT-002 falsely untraced and blocked the
# build though five stories covered them.
# ---------------------------------------------------------------------------
def test_feature_covered_via_child_story_rollup(workspace: str, app: str):
    conn = story_state.open_story_db()
    try:
        story_state.create_requirements(conn, app, [
            {"req_key": "FEAT-001", "kind": "feat", "title": "Covered feature",
             "body": "**Parent epic:** EPIC-001"},
            {"req_key": "FEAT-002", "kind": "feat", "title": "Empty feature",
             "body": "**Parent epic:** EPIC-001"},
            # the child story is itself a requirement row (SAFe convention),
            # covered only by its identity link — never a direct FEAT link.
            {"req_key": "STORY-001", "kind": "safe_story", "title": "Add thing",
             "body": "**Parent feature:** FEAT-001"},
        ])
    finally:
        conn.close()
    sid = _seed_story_with_ac(app, title="Add thing")
    conn = story_state.open_story_db()
    try:
        story_state.link_story_to_requirements(conn, app, sid, ["STORY-001"])
    finally:
        conn.close()

    report = audit_workspace(workspace)
    # FEAT-001 rolls up from its covered child STORY-001; FEAT-002 has no
    # covered descendant and stays untraced.
    assert [u.req_id for u in report.untraced] == ["FEAT-002"]


def test_epic_rollup_is_transitive(workspace: str, app: str):
    conn = story_state.open_story_db()
    try:
        story_state.create_requirements(conn, app, [
            {"req_key": "EPIC-001", "kind": "epic", "title": "Epic"},
            {"req_key": "FEAT-001", "kind": "feat", "title": "Feature",
             "body": "**Parent epic:** EPIC-001"},
            {"req_key": "STORY-001", "kind": "safe_story", "title": "Story",
             "body": "**Parent feature:** FEAT-001"},
        ])
    finally:
        conn.close()
    sid = _seed_story_with_ac(app, title="Story")
    conn = story_state.open_story_db()
    try:
        story_state.link_story_to_requirements(conn, app, sid, ["STORY-001"])
    finally:
        conn.close()

    # story → feature → epic all roll up from the single identity link.
    assert audit_workspace(workspace).untraced == []


def test_rollup_parent_marker_is_case_insensitive(workspace: str, app: str):
    conn = story_state.open_story_db()
    try:
        story_state.create_requirements(conn, app, [
            {"req_key": "FEAT-001", "kind": "feat", "title": "Feature"},
            {"req_key": "STORY-001", "kind": "safe_story", "title": "Story",
             "body": "**Parent Feature:** FEAT-001"},  # capital F
        ])
    finally:
        conn.close()
    sid = _seed_story_with_ac(app, title="Story")
    conn = story_state.open_story_db()
    try:
        story_state.link_story_to_requirements(conn, app, sid, ["STORY-001"])
    finally:
        conn.close()

    assert audit_workspace(workspace).untraced == []


def test_nfr_and_cr_synthetic_kinds_preserved(workspace: str, app: str):
    conn = story_state.open_story_db()
    try:
        story_state.create_requirements(conn, app, [
            {"req_key": "NFR-SEC-001", "kind": "nfr", "title": "TLS"},
            {"req_key": "CR-7", "kind": "cr_synthetic", "title": "CR 7"},
        ])
    finally:
        conn.close()
    report = audit_workspace(workspace)
    assert {(u.req_id, u.kind) for u in report.untraced} == {
        ("NFR-SEC-001", "nfr"),
        ("CR-7", "cr_synthetic"),
    }


# ---------------------------------------------------------------------------
# audit_workspace — AC-coverage gaps
# ---------------------------------------------------------------------------

def test_all_acs_verified_has_no_ac_failures(workspace: str, app: str):
    sid = _seed_story_with_ac(app, ac=["AC-a", "AC-b"])
    conn = story_state.open_story_db()
    try:
        acs = story_state.list_acceptance_criteria(conn, app, sid)
        story_state.link_test_to_ac(conn, app, "tests/test_a.py", acs[0]["id"])
        story_state.link_test_to_ac(conn, app, "tests/test_b.py", acs[1]["id"])
    finally:
        conn.close()

    report = audit_workspace(workspace)
    assert report.total_acs == 2
    assert report.verified_acs == 2
    assert report.ac_coverage_pct == 100.0
    assert report.untested_acs == []


def test_unverified_ac_surfaces_grouped_by_story(workspace: str, app: str):
    s1 = _seed_story_with_ac(app, title="S1", ac=["a", "b"])
    _seed_story_with_ac(app, title="S2", ac=["c"])
    conn = story_state.open_story_db()
    try:
        # Verify only the first AC of S1.
        acs = story_state.list_acceptance_criteria(conn, app, s1)
        story_state.link_test_to_ac(conn, app, "tests/test_s1.py", acs[0]["id"])
    finally:
        conn.close()

    report = audit_workspace(workspace)
    assert report.total_acs == 3
    assert report.verified_acs == 1
    keys = [(u.story_key, u.ac_key) for u in report.untested_acs]
    # Ordered by story_id then ordinal — S1.AC-2 before S2.AC-1.
    assert keys == [
        ("STORY-001", "STORY-001.AC-2"),
        ("STORY-002", "STORY-002.AC-1"),
    ]
    assert report.has_failures() is True


def test_ac_text_truncated_at_200_chars(workspace: str, app: str):
    long_text = "X" * 500
    _seed_story_with_ac(app, ac=[long_text])
    report = audit_workspace(workspace)
    assert len(report.untested_acs) == 1
    # Cap is 200 chars; the original was 500.
    assert len(report.untested_acs[0].text) == 200


# ---------------------------------------------------------------------------
# format_report — rendering
# ---------------------------------------------------------------------------

def test_format_report_empty_when_no_failures():
    report = TraceabilityReport(
        spec_path="docs/SPEC_REQUIREMENTS.md",
        total_reqs=2, traced_reqs=2, untraced=[],
        total_acs=2, verified_acs=2, untested_acs=[],
    )
    assert format_report(report) == ""


def test_format_report_includes_both_sections_when_both_fail():
    report = TraceabilityReport(
        spec_path="docs/SPEC_REQUIREMENTS.md",
        total_reqs=2, traced_reqs=1,
        untraced=[UntracedRequirement(req_id="FR-002", kind="fr")],
        total_acs=2, verified_acs=1,
        untested_acs=[UntestedCriterion(
            ac_key="STORY-001.AC-2", story_key="STORY-001", text="some criterion",
        )],
    )
    out = format_report(report)
    assert "Untraced requirements (1)" in out
    assert "Untested acceptance criteria (1)" in out
    assert "FR-002" in out
    assert "STORY-001.AC-2" in out
    assert "some criterion" in out
    # Coverage percentages render with %0.f
    assert "50% coverage" in out


def test_format_report_groups_untraced_by_kind():
    report = TraceabilityReport(
        spec_path="docs/SPEC_REQUIREMENTS.md",
        total_reqs=3, traced_reqs=0,
        untraced=[
            UntracedRequirement(req_id="FR-001", kind="fr"),
            UntracedRequirement(req_id="NFR-SEC-001", kind="nfr"),
            UntracedRequirement(req_id="CR-7", kind="cr_synthetic"),
        ],
        total_acs=0, verified_acs=0, untested_acs=[],
    )
    out = format_report(report)
    assert "Functional Requirements" in out
    assert "Non-Functional Requirements" in out
    assert "Change Requests" in out


# ---------------------------------------------------------------------------
# Backward-compat alias surface
# ---------------------------------------------------------------------------

def test_legacy_coverage_pct_aliases_req_coverage(workspace: str, app: str):
    """Old call sites referenced ``coverage_pct``, ``total_ids``, and
    ``traced_ids``. Keep them working pointing at the req metrics."""
    conn = story_state.open_story_db()
    try:
        story_state.create_requirements(conn, app, [
            {"req_key": "FR-001", "kind": "fr", "title": "x"},
            {"req_key": "FR-002", "kind": "fr", "title": "y"},
        ])
    finally:
        conn.close()
    sid = _seed_story_with_ac(app)
    conn = story_state.open_story_db()
    try:
        story_state.link_story_to_requirements(conn, app, sid, ["FR-001"])
    finally:
        conn.close()
    report = audit_workspace(workspace)
    assert report.total_ids == 2
    assert report.traced_ids == 1
    assert report.coverage_pct == report.req_coverage_pct == 50.0


# ---------------------------------------------------------------------------
# TRACEABILITY.md render — Requirements + AC coverage sections
# ---------------------------------------------------------------------------

class TestTraceabilityMdCoverageSections:
    """Phase 4b: regenerate_markdown_views emits new Requirements and
    Acceptance-criteria coverage sections when v5 ingest has run."""

    def test_legacy_workspace_omits_v5_sections(self, workspace: str, app: str):
        """No requirements, no ACs → byte-identical to pre-v5 output
        (no v5 sections rendered)."""
        story_state.ensure_feature(
            story_state.open_story_db(), app, "f", name="F",
        )
        conn = story_state.open_story_db()
        try:
            story_state.regenerate_markdown_views(conn, workspace)
        finally:
            conn.close()
        import os
        with open(os.path.join(workspace, "docs", "TRACEABILITY.md")) as f:
            body = f.read()
        assert "Requirements coverage" not in body
        assert "Acceptance-criteria coverage" not in body

    def test_render_includes_requirements_table(self, workspace: str, app: str):
        conn = story_state.open_story_db()
        try:
            story_state.create_requirements(conn, app, [
                {"req_key": "FR-001", "kind": "fr", "title": "Login"},
                {"req_key": "FR-002", "kind": "fr", "title": "Gap"},
            ])
        finally:
            conn.close()
        sid = _seed_story_with_ac(app, title="Login", ac=["AC text"])
        conn = story_state.open_story_db()
        try:
            story_state.link_story_to_requirements(conn, app, sid, ["FR-001"])
            story_state.regenerate_markdown_views(conn, workspace)
        finally:
            conn.close()
        import os
        with open(os.path.join(workspace, "docs", "TRACEABILITY.md")) as f:
            body = f.read()
        assert "## Requirements coverage" in body
        assert "`FR-001`" in body
        assert "`FR-002`" in body
        assert "— (gap)" in body  # FR-002 has no story

    def test_render_includes_ac_table_with_gap(self, workspace: str, app: str):
        sid = _seed_story_with_ac(app, ac=["covered", "uncovered"])
        conn = story_state.open_story_db()
        try:
            acs = story_state.list_acceptance_criteria(conn, app, sid)
            story_state.link_test_to_ac(
                conn, app, "tests/test_x.py", acs[0]["id"],
            )
            story_state.regenerate_markdown_views(conn, workspace)
        finally:
            conn.close()
        import os
        with open(os.path.join(workspace, "docs", "TRACEABILITY.md")) as f:
            body = f.read()
        assert "## Acceptance-criteria coverage" in body
        assert "`STORY-001.AC-1`" in body
        assert "`STORY-001.AC-2`" in body
        assert "`tests/test_x.py`" in body
        assert "— (gap)" in body  # STORY-001.AC-2 has no test


# ---------------------------------------------------------------------------
# ADR-0004 #4 — embedded NFR constraints are first-class ACs in the gate,
# and the report attributes them to their policy.
# ---------------------------------------------------------------------------
def test_embedded_nfr_ac_counted_and_policy_annotated(workspace: str, app: str):
    _seed_story_with_ac(app, title="Create contact", ac=[
        "Given valid data, a contact is created",
        "[NFR:NFR-002] submitting a script tag is stored literally and rendered escaped",
    ])
    report = audit_workspace(workspace)
    # First-class in the coverage gate: counted and flagged untested (no
    # verifying test yet), exactly like any other AC.
    assert report.total_acs == 2
    assert any(u.text.startswith("[NFR:NFR-002]") for u in report.untested_acs)
    # The report attributes the embedded constraint to its shared policy.
    out = format_report(report)
    assert "(NFR policy NFR-002)" in out


# ---------------------------------------------------------------------------
# Foundation criteria (ADR-0019 item 7): no acceptance test by design
# ---------------------------------------------------------------------------

def _two_stories_first_is_foundation(workspace: str, app: str, monkeypatch):
    """STORY-001 is a foundation story, STORY-002 an interface story."""
    from harness import layering

    s1 = _seed_story_with_ac(app, title="Base", ac=["a", "b"])
    s2 = _seed_story_with_ac(app, title="Api", ac=["c", "d"])
    monkeypatch.setattr(
        layering, "layer_of_story",
        lambda ws, key: layering.FOUNDATION if key == "STORY-001" else layering.INTERFACE)
    return s1, s2


def test_foundation_criteria_are_not_untested(workspace: str, app: str, monkeypatch):
    _two_stories_first_is_foundation(workspace, app, monkeypatch)

    report = audit_workspace(workspace)

    assert [u.ac_key for u in report.foundation_covered] == [
        "STORY-001.AC-1", "STORY-001.AC-2"]
    assert [u.ac_key for u in report.untested_acs] == [
        "STORY-002.AC-1", "STORY-002.AC-2"]
    # Coverage is measured over the criteria that can have an acceptance test.
    assert report.total_acs == 2
    assert report.verified_acs == 0


def test_a_verified_interface_criterion_still_counts(workspace: str, app: str, monkeypatch):
    _s1, s2 = _two_stories_first_is_foundation(workspace, app, monkeypatch)
    conn = story_state.open_story_db()
    try:
        acs = story_state.list_acceptance_criteria(conn, app, s2)
        story_state.link_test_to_ac(conn, app, "tests/test_api.py", acs[0]["id"])
    finally:
        conn.close()

    report = audit_workspace(workspace)

    assert (report.verified_acs, report.total_acs) == (1, 2)
    assert report.ac_coverage_pct == 50.0
    assert [u.ac_key for u in report.untested_acs] == ["STORY-002.AC-2"]


def test_only_foundation_criteria_open_means_no_failure(workspace: str, app: str, monkeypatch):
    from harness import layering

    _seed_story_with_ac(app, title="Base", ac=["a", "b"])
    monkeypatch.setattr(layering, "layer_of_story", lambda ws, key: layering.FOUNDATION)

    report = audit_workspace(workspace)

    assert report.has_failures() is False
    assert report.has_ac_gap() is False
    assert report.total_acs == 0
    assert report.ac_coverage_pct == 100.0
    assert len(report.foundation_covered) == 2


def test_report_lists_foundation_criteria_apart(workspace: str, app: str, monkeypatch):
    _two_stories_first_is_foundation(workspace, app, monkeypatch)

    text = format_report(audit_workspace(workspace))

    assert "Foundation criteria**: 2 covered by unit tests only" in text
    assert "### Foundation criteria covered by unit tests only (2)" in text
    untested_part = text.split("### Untested acceptance criteria")[1].split("### Foundation")[0]
    assert "STORY-002.AC-1" in untested_part
    assert "STORY-001" not in untested_part
    assert "nothing independent has verified them" in text


def test_a_workspace_without_layers_is_unchanged(workspace: str, app: str):
    """No requirements document, so no layer: every criterion counts as before."""
    _seed_story_with_ac(app, title="S", ac=["a", "b"])

    report = audit_workspace(workspace)

    assert report.foundation_covered == []
    assert report.total_acs == 2
    assert len(report.untested_acs) == 2
