"""SQL-backed requirement and acceptance-criterion traceability audit.

Phase 4 of the schema-v5 traceability plan: replaces the legacy
text-grep audit that walked the workspace looking for ``FR-NNN``
tokens in source/test/doc files. With the v5 schema, requirements
and acceptance criteria are first-class rows in ``state.db`` linked
to stories (``story_satisfies_req``) and tests
(``test_verifies_ac``), so the audit collapses to two SQL queries:

  1. Requirements with no satisfying story — the planner forgot
     to cover the spec requirement (or rejected it without operator
     consent).
  2. Acceptance criteria with no verifying test — no acceptance or
     screen test of it has passed, so it ships unverified. A foundation
     story's criteria are the exception (ADR-0019 item 7): they never get an
     acceptance test, by design, so they are reported on their own as covered
     by unit tests, not as untested.

The audit returns a :class:`TraceabilityReport` carrying both gap
sets plus per-bucket coverage percentages. Render via
:func:`format_report` for the end-of-session console block.

Configuration toggle: the end-of-session caller can disable
hard-blocking via ``traceability.enforce = false`` in
``cli.json`` / ``.harness_config.json``; that switch is read in
``harness/graph.py``, not here — this module is a pure query layer.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UntracedRequirement:
    """A requirement row with no satisfying story.

    Attributes:
        req_id: The literal identifier (``FR-007``, ``US-03-02``,
            ``NFR-SEC-001``, ``CR-7``).
        kind: One of ``fr``, ``us``, ``nfr``, ``cr_synthetic`` —
            mirrors ``requirements.kind`` and lets the report
            group findings by family.
    """
    req_id: str
    kind: str


@dataclass(frozen=True)
class UntestedCriterion:
    """An acceptance criterion with no verifying test.

    Attributes:
        ac_key: The criterion identifier (``STORY-003.AC-2``).
        story_key: The owning story (``STORY-003``).
        text: The criterion's text body, capped at 200 chars in
            the report so the console block stays readable.
    """
    ac_key: str
    story_key: str
    text: str


@dataclass(frozen=True)
class TraceabilityReport:
    """Aggregate result of one SQL traceability audit pass.

    Attributes:
        spec_path: Workspace-relative path of the spec the
            requirements_ingest parsed (informational; the audit
            itself queries the DB, not the file).
        total_reqs: Count of ``requirements`` rows for this workspace.
        traced_reqs: Subset that has at least one row in
            ``story_satisfies_req`` (i.e. at least one story
            satisfies the requirement).
        untraced: List of :class:`UntracedRequirement` records —
            the requirement-side gaps to surface to the operator.
        total_acs: Count of the criteria that can have an independent
            test: the workspace's ``acceptance_criteria`` rows less
            ``foundation_covered``. Coverage is measured against this.
        verified_acs: Subset whose every needed check has passed
            (``test_verifies_ac`` rows).
        untested_acs: List of :class:`UntestedCriterion` records —
            the AC-side gaps.
        foundation_covered: Criteria of foundation stories that no acceptance
            test verifies, by design (ADR-0019 item 7: unit tests only). They
            are neither verified nor a gap, so they are in no other count.
    """
    spec_path: str
    total_reqs: int
    traced_reqs: int
    untraced: list[UntracedRequirement]
    total_acs: int = 0
    verified_acs: int = 0
    untested_acs: list[UntestedCriterion] = field(default_factory=list)
    foundation_covered: list[UntestedCriterion] = field(default_factory=list)

    @property
    def req_coverage_pct(self) -> float:
        """Percentage of declared requirements with at least one
        satisfying story. ``100.0`` when no requirements exist
        (vacuously complete — pre-v5 workspace or empty spec)."""
        if self.total_reqs == 0:
            return 100.0
        return 100.0 * self.traced_reqs / self.total_reqs

    @property
    def ac_coverage_pct(self) -> float:
        """Percentage of acceptance criteria with at least one
        verifying test. ``100.0`` when no ACs exist."""
        if self.total_acs == 0:
            return 100.0
        return 100.0 * self.verified_acs / self.total_acs

    # Backward-compat alias for the pre-v5 single coverage metric.
    # Old call sites that referenced ``coverage_pct`` (and the
    # ``total_ids`` / ``traced_ids`` fields) get the requirement-
    # coverage view, which is the closest 1:1 match for what the
    # text-grep audit measured.
    @property
    def coverage_pct(self) -> float:
        return self.req_coverage_pct

    @property
    def total_ids(self) -> int:
        return self.total_reqs

    @property
    def traced_ids(self) -> int:
        return self.traced_reqs

    def has_failures(self) -> bool:
        """True when either gap set is non-empty. Retained for callers
        that report both gap classes together; the end-of-session gate
        splits them via :meth:`has_req_gap` / :meth:`has_ac_gap`.
        """
        return bool(self.untraced or self.untested_acs)

    def has_req_gap(self) -> bool:
        """True when at least one requirement lacks a satisfying story.

        Gated in every build and patch — an untraced
        requirement means the story-planner never covered it, and no
        later test pass can close the gap.
        """
        return bool(self.untraced)

    def has_ac_gap(self) -> bool:
        """True when at least one acceptance criterion lacks a linked
        test in ``test_verifies_ac``.

        Only ``teane test`` enforces it. A build or patch cannot always
        close it — an unmet dependency, or a screen that cannot be tested
        (ADR-0016) — and blocking those flows on it creates
        an unfixable auto-resume loop (finsearch session 156032347 hit this:
        25/124 ACs untested at end-of-build, headless resume ping-pongs
        through ``traceability_node`` with no way to add markers).
        """
        return bool(self.untested_acs)


def audit_workspace(
    workspace_path: str,
    *,
    spec_relpath: str = "docs/SPEC_REQUIREMENTS.md",
) -> Optional[TraceabilityReport]:
    """Run the SQL traceability audit for ``workspace_path``.

    Args:
        workspace_path: Project root. The workspace's basename is
            used to scope ``state.db`` rows (the standard teane
            convention — see ``story_state.app_name_for_workspace``).
        spec_relpath: Recorded in the report for display; the
            audit itself joins on the ``requirements`` table and
            does NOT re-read the spec file.

    Returns:
        A :class:`TraceabilityReport`, or ``None`` when the
        workspace path is invalid or the audit could not open the
        state DB. An empty workspace (no requirements, no ACs)
        returns a report with both ``has_failures()`` and the gap
        lists empty — vacuously clean.
    """
    if not workspace_path or not os.path.isdir(workspace_path):
        return None
    try:
        from harness import story_state
        app_name = story_state.app_name_for_workspace(workspace_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[traceability] audit skipped (workspace=%r): %s",
                       workspace_path, exc)
        return None

    try:
        conn = story_state.open_story_db()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[traceability] audit skipped (open_story_db failed): %s", exc,
        )
        return None
    try:
        all_reqs = story_state.list_requirements(conn, app_name)
        untraced_rows = story_state.requirements_without_satisfying_story(
            conn, app_name,
        )
        untraced = [
            UntracedRequirement(req_id=r["req_key"], kind=r["kind"])
            for r in untraced_rows
        ]
        total_acs = conn.execute(
            "SELECT COUNT(*) FROM acceptance_criteria "
            "WHERE workspace = ? AND manual = ''",
            (app_name,),
        ).fetchone()[0]
        untested_rows = story_state.acs_without_verifying_test(conn, app_name)
    finally:
        conn.close()

    # A foundation story's criteria have no acceptance test by design
    # (ADR-0019 item 7), so they are not "untested": they are reported on
    # their own. Decided by the story's layer, never by the deferral text.
    from harness import layering
    untested: list[UntestedCriterion] = []
    foundation: list[UntestedCriterion] = []
    for r in untested_rows:
        criterion = UntestedCriterion(
            ac_key=r["ac_key"],
            story_key=r["story_key"],
            text=(r["text"] or "")[:200],
        )
        if layering.layer_of_story(workspace_path, r["story_key"]) == layering.FOUNDATION:
            foundation.append(criterion)
        else:
            untested.append(criterion)

    total_reqs = len(all_reqs)
    return TraceabilityReport(
        spec_path=spec_relpath,
        total_reqs=total_reqs,
        traced_reqs=total_reqs - len(untraced),
        untraced=untraced,
        total_acs=int(total_acs) - len(foundation),
        verified_acs=int(total_acs) - len(foundation) - len(untested),
        untested_acs=untested,
        foundation_covered=foundation,
    )


def foundation_line(report: TraceabilityReport) -> str:
    """One line for the criteria no acceptance test covers by design."""
    return (
        f"- **Foundation criteria**: {len(report.foundation_covered)} covered "
        f"by unit tests only (not independently verified, not counted above)."
    )


def format_report(report: TraceabilityReport) -> str:
    """Render the report as a human-readable Markdown block.

    Returns the empty string when both gap sets are empty (saves
    the operator from a noisy "everything is fine" line in the
    end-of-session output).
    """
    if not report.has_failures():
        return ""

    lines: list[str] = [
        "## Requirement & Acceptance-Criterion Traceability Audit",
        f"_Spec: {report.spec_path}_",
        "",
        (
            f"- **Requirements**: {report.traced_reqs}/{report.total_reqs} "
            f"with a satisfying story ({report.req_coverage_pct:.0f}% coverage)."
        ),
        (
            f"- **Acceptance criteria**: {report.verified_acs}/{report.total_acs} "
            f"with a verifying test ({report.ac_coverage_pct:.0f}% coverage)."
        ),
    ]
    if report.foundation_covered:
        lines.append(foundation_line(report))
    lines.append("")

    if report.untraced:
        lines.append(
            f"### Untraced requirements ({len(report.untraced)})"
        )
        lines.append(
            "These requirement IDs are declared in the spec but no "
            "story satisfies them — codegen has not covered the "
            "intent. Add a story that cites the requirement_key "
            "or revise the spec."
        )
        by_kind: dict[str, list[str]] = {}
        for item in report.untraced:
            by_kind.setdefault(item.kind, []).append(item.req_id)
        kind_labels = {
            "fr": "Functional Requirements",
            "us": "User Stories",
            "nfr": "Non-Functional Requirements",
            "cr_synthetic": "Change Requests",
        }
        for kind in ("fr", "us", "nfr", "cr_synthetic"):
            ids = by_kind.get(kind)
            if not ids:
                continue
            lines.append(f"\n#### {kind_labels.get(kind, kind)}")
            for req_id in sorted(ids):
                lines.append(f"- `{req_id}`")

    if report.untested_acs:
        lines.append("")
        lines.append(
            f"### Untested acceptance criteria ({len(report.untested_acs)})"
        )
        lines.append(
            "No passing acceptance or screen test verifies these "
            "acceptance criteria. Either the test was never written, it "
            "failed, or it is waiting on something not built yet."
        )
        # ADR-0004 #4 — attribute embedded NFR constraints to their policy so
        # an under-verified shared constraint (e.g. sanitisation) is legible in
        # the report, not buried as an anonymous AC on one functional story.
        try:
            from harness.decomposition import _nfr_policy_id_of
        except Exception:  # noqa: BLE001
            _nfr_policy_id_of = lambda _t: None  # noqa: E731
        by_story: dict[str, list[UntestedCriterion]] = {}
        for ac in report.untested_acs:
            by_story.setdefault(ac.story_key, []).append(ac)
        for story_key in sorted(by_story):
            lines.append(f"\n#### {story_key}")
            for ac in by_story[story_key]:
                snippet = ac.text or "(no text)"
                pid = _nfr_policy_id_of(ac.text or "")
                tag = f" _(NFR policy {pid})_" if pid else ""
                lines.append(f"- `{ac.ac_key}`{tag} — {snippet}")

    if report.foundation_covered:
        lines.append("")
        lines.append(
            f"### Foundation criteria covered by unit tests only "
            f"({len(report.foundation_covered)})"
        )
        lines.append(
            "A foundation story has no acceptance test by design "
            "(ADR-0019): its unit tests are the only check, and they pin what "
            "the code does, not what the specification says. They are not "
            "counted above, and nothing independent has verified them."
        )
        by_story = {}
        for ac in report.foundation_covered:
            by_story.setdefault(ac.story_key, []).append(ac)
        for story_key in sorted(by_story):
            lines.append(f"\n#### {story_key}")
            for ac in by_story[story_key]:
                lines.append(f"- `{ac.ac_key}` — {ac.text or '(no text)'}")

    return "\n".join(lines) + "\n"
