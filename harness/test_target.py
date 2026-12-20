"""``teane test``: run the build's screen tests against the deployed image
(FR-073, ADR-0016 decision 8).

It calls no model, writes no specification and changes no application code. It
reads which image the last deploy put in place, runs ``tests/screen/`` against
that image (:mod:`harness.screen_suite`), records what each criterion did, and
writes a change request for each defect. ``teane patch`` is left to the
operator: ``teane test || teane patch``.

Exit codes are the CLI's own: 0 every criterion is verified; 1 something failed
or is still unverified; 2 there is nothing to test yet; 4 the machine could not
run the check.
"""

from __future__ import annotations

import logging
from typing import Any

from harness import flow_state, screen_suite, screen_tests, test_defects

logger = logging.getLogger(__name__)

REASON_OK = "ok"
REASON_PREREQ_FAILED = "prereq_failed"
REASON_DEFECTS = "defects"
REASON_UNVERIFIED = "unverified"
REASON_NOT_RUN = "not_run"

EVENT = "teane_test"


async def run(workspace: str, config: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """``(exit code, what to report)``. An outage raises (ADR-0011)."""
    from harness.cli import (
        EXIT_CLEAN, EXIT_CONFIG_ERROR, EXIT_INFRASTRUCTURE_FAILURE, EXIT_PARTIAL_SUCCESS,
    )

    ok, why = flow_state.check_test_prereqs(workspace)
    if not ok:
        return EXIT_CONFIG_ERROR, {"reason": REASON_PREREQ_FAILED, "detail": why}

    from harness.cli import _resolve_change_requests_dir
    from harness.graph import _apply_toolchain_adaptation

    image = flow_state.deployed_image(workspace)
    # The container a build runs these tests in: its command is `make`.
    sandbox = _apply_toolchain_adaptation("make test", config.get("sandbox") or {}, True)[0]
    result = await screen_suite.run(
        workspace, image, acceptance_config=config.get("acceptance") or {},
        sandbox_config=sandbox)
    screen_suite.record(
        workspace, result, reopen=True,
        limit=screen_tests.TestSettings.from_config(
            config.get("acceptance") or {}).failure_detail_chars)
    checked = {c.ac_key for c, _ in (*result.passed, *result.failed)}
    defects = test_defects.write(
        workspace, result.failed, checked=checked, image=image,
        directory=_resolve_change_requests_dir(workspace, config.get("change_requests_dir")))

    gap = _unverified(workspace, config)
    report: dict[str, Any] = {**screen_suite.as_event(result), "defects": defects,
                              "unverified": gap["open"], "criteria": gap["total"],
                              "foundation": gap["foundation"]}
    if result.problem:
        return EXIT_INFRASTRUCTURE_FAILURE, {
            **report, "reason": REASON_NOT_RUN, "detail": result.problem}
    if result.failed:
        return EXIT_PARTIAL_SUCCESS, {**report, "reason": REASON_DEFECTS}
    if result.unchecked or result.unproven or (gap["open"] and gap["enforced"]):
        return EXIT_PARTIAL_SUCCESS, {**report, "reason": REASON_UNVERIFIED}
    return EXIT_CLEAN, {**report, "reason": REASON_OK}


def _unverified(workspace: str, config: dict[str, Any]) -> dict[str, Any]:
    """The criteria, of every kind, that nothing has verified (FR-081)."""
    from harness.traceability import audit_workspace

    cfg = config.get("traceability") or {}
    enforced = bool(cfg.get("enforce_acs", cfg.get("enforce", True)))
    audit = audit_workspace(workspace)
    if audit is None:
        # No story database to ask: nothing here shows the criteria are met.
        return {"open": {"(all)": "this workspace has no record of its criteria"},
                "foundation": [], "total": 0, "enforced": enforced}
    return {"open": {u.ac_key: u.text for u in audit.untested_acs},
            "foundation": sorted(u.ac_key for u in audit.foundation_covered),
            "total": audit.total_acs, "enforced": enforced}


def format_report(report: dict[str, Any]) -> str:
    reason = report["reason"]
    if reason == REASON_PREREQ_FAILED:
        return f"teane test: nothing was tested — {report['detail']}."
    lines = ["", f"===== teane test: image {report['image']} ====="]
    if reason == REASON_NOT_RUN:
        lines.append(f"NOTHING WAS TESTED: {report['detail']}")
    lines.append(
        f"Screen tests: {len(report['passed'])} passed, {len(report['failed'])} failed, "
        f"{len(report.get('unproven', []))} unproven, "
        f"{len(report['unchecked'])} not run, {len(report['untested'])} without a test.")
    if report["flaky"]:
        lines.append(f"Passed only on a retry: {', '.join(report['flaky'])}")
    for key in report["failed"]:
        lines.append(f"  FAILED   {key}")
    for key in report.get("unproven", []):
        lines.append(
            f"  UNPROVEN {key}: failed, and its test has never passed — the test "
            f"may be the wrong one, so no change request was written")
    for key, why in sorted(report["unchecked"].items()):
        lines.append(f"  NOT RUN  {key}: {why}")
    for key, why in sorted(report["untested"].items()):
        lines.append(f"  NO TEST  {key}: {why}")
    other = [k for k in report["unverified"]
             if k not in report["failed"] and k not in report["untested"]
             and k not in report["unchecked"]]
    if other:
        lines.append(
            f"Criteria of any kind that nothing has verified, besides those above: "
            f"{len(other)} of {report['criteria']}")
        lines += [f"  {k}: {str(report['unverified'][k])[:100]}" for k in other[:20]]
        if len(other) > 20:
            lines.append(f"  … and {len(other) - 20} more")
    if report.get("foundation"):
        lines.append(
            f"Foundation criteria covered by unit tests only: "
            f"{len(report['foundation'])} (no acceptance test by design; not "
            f"independently verified, and not counted as unverified).")
    if report["defects"]:
        lines.append("Change requests written; `teane patch` will fix them:")
        lines += [f"  {p}" for p in report["defects"]]
    if reason == REASON_OK:
        lines.append(("Every criterion that has an acceptance test is verified."
                      if report.get("foundation")
                      else "Every acceptance criterion is verified.")
                     if not report["unverified"] else
                     "Nothing failed. Unverified criteria are not enforced "
                     "(traceability.enforce_acs=false).")
    lines.append("=" * 46)
    return "\n".join(lines)


def deployed_by(final_state: dict[str, Any]) -> dict[str, str]:
    """The image a run put in place and the source it holds, for the deploy
    marker; empty when the run deployed nothing. Read from
    ``deployment_status``: later nodes replace ``node_state``."""
    found = final_state.get("deployment_status") or {}
    if not found.get("success") or found.get("verified_only"):
        return {}
    return {k: str(found.get(k) or "") for k in ("image", "source")}
