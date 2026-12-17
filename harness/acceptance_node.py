"""In-build acceptance graph node (ADR-0006, Phase 1).

Spliced between a green compile and code review. Per batch, it:

  1. gathers the batch's stories + acceptance criteria,
  2. generates API scenarios and records which checks each criterion needs
     (Phase-0 generator; LLM or fallback; ADR-0016),
  3. writes them + a ``client`` conftest into the workspace,
  4. runs them in the sandbox and triages each failure
     (:mod:`harness.acceptance_run`),
  5. records passes with ``build`` provenance (a criterion that also needs the
     screen stays unverified), persists deferrals for re-queue,
     and — for *attributable* failures under a per-batch cap — feeds the repair
     loop; over-cap residue parks as a deferral and the batch proceeds.

Then, unless a repair is already pending, every screen of the built app is
opened in a browser with no model (:mod:`harness.screen_probe`, ADR-0016);
what fails there goes to repair under its own per-batch cap. With the screens
opening cleanly, the screen criteria that can be tested get browser tests
(:mod:`harness.screen_tests`), repaired under a cap of their own.

Safety invariants (ADR-0006 + the finsearch-156032347 lesson):
  * ``acceptance.enabled=false`` → the node is a pure pass-through no-op; the
    graph behaves exactly as before this node existed.
  * The node NEVER hard-fails the batch. Attributable failures drive repair only
    within ``max_repair_rounds_per_batch``; everything else defers. Any harness
    error (no gateway, sandbox crash, no app discovered) defers, never fails.

``route_after_acceptance`` reads the flags this node sets in ``node_state``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import Any, Optional

from harness import acceptance_birth as abirth
from harness import acceptance_gen as ag
from harness import acceptance_run as ar
from harness import contract_probe as cp
from harness import infra
from harness import layering
from harness import screen_criteria
from harness import screen_probe as sp
from harness import screen_tests
from harness import spec_criteria
from harness import story_state

#: How many per-story scenario-generation dispatches may be in flight at once.
#: Config: ``acceptance.scenario_gen_concurrency``. Four is a batch's typical
#: story count, so the common case collapses to one call's latency without
#: opening an unbounded number of 32k-token requests at one provider.
_DEFAULT_SCENARIO_GEN_CONCURRENCY = 4

logger = logging.getLogger(__name__)


def _passthrough(
    state: dict, *, reason: str,
    unverifiable: Optional[dict[str, tuple[str, str]]] = None,
) -> dict[str, Any]:
    """Skip acceptance for this batch, reporting whatever was in scope.

    ``unverifiable`` names criteria no in-build test can decide. Passing
    through without them was how a batch whose whole scope was ui criteria
    reported nothing at all — see :func:`_unverifiable_in_build`.
    """
    logger.info("[acceptance] %s — passing through.", reason)
    _ns: dict[str, Any] = {
        **(state.get("node_state") or {}),
        "current_node": "acceptance",
        "skipped": True,
        "acceptance_attributable": False,
    }
    if unverifiable:
        _result = ar.AcceptanceRunResult(
            ran=False, outcomes=ar.unverifiable_outcomes(unverifiable),
        )
        _ns["acceptance_summary"] = ar.summarize(_result)
        logger.info(
            "[acceptance] %d criterion/criteria were in scope and cannot be "
            "verified in-build (%s) — reported unverified, not omitted.",
            len(unverifiable), ", ".join(sorted(unverifiable)),
        )
    return {"node_state": _ns}


async def acceptance_node(state: "dict") -> dict[str, Any]:  # AgentState at runtime
    result = await _verify_criteria(state)
    result = await _probe_screens(state, result)
    return await screen_tests.run(state, result)


async def _probe_screens(state: dict, result: dict[str, Any]) -> dict[str, Any]:
    """Open the app's screens after the API checks (ADR-0016 decision 5).

    A fault is the application's and goes to repair, at most
    ``screen_repair_rounds_per_batch`` times; after that it is recorded for the
    end-of-build report and the batch moves on. Anything the harness could not
    check is recorded as unverified and blamed on nothing.
    """
    cfg = state.get("acceptance_config", {}) or {}
    node_state = result.get("node_state") or {}
    if "screen_probe_status" in node_state:     # left by an earlier pass
        node_state = {k: v for k, v in node_state.items() if k != "screen_probe_status"}
        result = {**result, "node_state": node_state}
    if not cfg.get("enabled", False) or node_state.get("acceptance_attributable"):
        return result
    settings = sp.ProbeSettings.from_config(cfg)
    if not settings.enabled:
        return result
    workspace = state.get("workspace_path", os.getcwd())
    try:
        shape, why = sp.applicability(workspace)
        if shape is None:
            logger.info("[screen-probe] skipped: %s.", why)
            return result
        digest = sp.source_hash(workspace)
        last = sp.load_state(workspace)
        if last.get("source_hash") == digest and last.get("status") == sp.STATUS_PASSED:
            logger.info("[screen-probe] app unchanged since its screens passed — skipping.")
            return result
        install_step = _provision(state, workspace).install_step
        if not install_step:
            logger.info("[screen-probe] skipped: no Python manifest to install.")
            return result
        probe = await sp.run_screen_probe(
            workspace, shape, install_step=install_step, settings=settings,
            sandbox_config=dict(state.get("sandbox_config", {}) or {}),
        )
    except Exception as exc:  # noqa: BLE001 — a probe bug must never fail a batch
        logger.warning("[screen-probe] skipped: %s", exc)
        return result
    session_id = str(state.get("session_id", ""))
    sp.save_state(workspace, session_id, digest, probe)

    batch_id = int(state.get("current_batch_id") or 0)
    loop_counter = dict(result.get("loop_counter") or state.get("loop_counter") or {})
    rounds = (
        int(loop_counter.get("screen_repair", 0))
        if loop_counter.get("screen_repair_batch") == batch_id else 0
    )
    try:
        from harness.observability import emit_event
        emit_event("screen_probe", batch=batch_id, round=rounds, **probe.as_event())
    except Exception:  # noqa: BLE001 — telemetry must not block
        pass
    node_state = {**node_state, "screen_probe_status": probe.status}
    out = {**result, "node_state": node_state}

    if probe.status == sp.STATUS_UNVERIFIED:
        logger.warning(
            "[screen-probe] screens NOT checked (%s): %s",
            probe.stage, probe.detail[-600:])
        return out
    logger.info(
        "[screen-probe] %s: %d screen(s) opened (%s), peak %d MB / %d processes.",
        probe.status, len(probe.screens), ", ".join(probe.screens) or "none",
        probe.peak_memory_mb, probe.peak_pids)
    if probe.skipped:
        logger.warning(
            "[screen-probe] %d screen(s) not opened — over "
            "acceptance.screen_probe_max_pages: %s",
            len(probe.skipped), ", ".join(probe.skipped))
    if probe.status not in sp.FAULT_STATUSES:
        return out
    if rounds >= settings.repair_rounds:
        logger.warning(
            "[screen-probe] still failing after %d repair round(s) — recorded, "
            "moving on: %s", rounds, sp.describe(probe))
        return out
    loop_counter["screen_repair"] = rounds + 1
    loop_counter["screen_repair_batch"] = batch_id
    logger.warning(
        "[screen-probe] broken screen(s) → repair (round %d/%d): %s",
        rounds + 1, settings.repair_rounds, sp.describe(probe))
    diagnostics = list(result.get("compiler_errors", state.get("compiler_errors")) or [])
    diagnostics.extend(sp.to_diagnostics(workspace, probe))
    return {
        **out,
        "compiler_errors": diagnostics,
        "loop_counter": loop_counter,
        "node_state": {
            **node_state, "current_node": "acceptance",
            "skipped": False, "acceptance_attributable": True,
        },
    }


async def _verify_criteria(state: dict) -> dict[str, Any]:
    cfg = state.get("acceptance_config", {}) or {}
    if not cfg.get("enabled", False):
        return _passthrough(state, reason="acceptance.enabled is false")

    workspace = state.get("workspace_path", os.getcwd())
    batch_id = int(state.get("current_batch_id") or 0)
    budget = float(state.get("budget_remaining_usd", 0.0) or 0.0)
    loop_counter = dict(state.get("loop_counter") or {})
    max_repair = int(cfg.get("max_repair_rounds_per_batch", 2))
    # The budget is PER BATCH, as the config key and this module's docstring
    # both say — so the counter has to be scoped to the batch that spent it.
    # It was a bare session-wide scalar that nothing ever reset, so the first
    # batch to use its two rounds exhausted the budget for the whole run and
    # every later batch parked its attributable failures without a single
    # repair attempt. lumina 01a15406 (2026-10-19): batch 71 used rounds 1/2
    # and 2/2, then batch 72 parked 9 verified, code-attributed failures with
    # zero attempts and batch 73 would have done the same.
    #
    # Scoped by remembering which batch the count belongs to rather than by
    # making the counter a dict: the scalar survives checkpoint JSON
    # round-trips unchanged, and a batch revisit correctly continues its own
    # count instead of starting over.
    _counted_batch = loop_counter.get("acceptance_repair_batch")
    try:
        _counted_batch = int(_counted_batch) if _counted_batch is not None else None
    except (TypeError, ValueError):
        _counted_batch = None
    repair_rounds = (
        int(loop_counter.get("acceptance_repair", 0))
        if _counted_batch == batch_id else 0
    )
    scenario_source = str(cfg.get("scenario_source", "fallback"))
    integ_dir_rel = str(cfg.get("integration_dir", "tests/acceptance"))

    # --- 1. resolve the batch's stories + their API scenarios ------------------
    # The by-hand marks (ADR-0017) come from the spec; have them before
    # deciding what to write.
    spec_criteria.sync_workspace(workspace)
    try:
        app_name = story_state.app_name_for_workspace(workspace)
        conn = story_state.open_story_db(workspace_path=workspace)
    except Exception as exc:  # noqa: BLE001
        return _passthrough(state, reason=f"story DB unavailable ({exc})")

    try:
        if batch_id:
            story_keys = story_state.story_keys_for_batch(conn, app_name, batch_id)
        else:
            story_keys = list(state.get("batch_patched_story_keys") or [])
        already_passed = story_state.acs_verified_with_provenance(conn, app_name, "build")
        screen_passed = story_state.acs_verified_with_provenance(conn, app_name, "screen")
        # Where nothing but a screen check was ever needed, and it has passed,
        # no API scenario is owed.
        already_passed |= {
            ac["ac_key"]
            for story in story_state.list_stories(conn, app_name)
            for ac in story_state.list_acceptance_criteria(conn, app_name, story["id"])
            if ac["ac_key"] in screen_passed
            and ac.get("checks") == {screen_criteria.CHECK_SCREEN}
        }
        # Criteria of any story that wait for something to be built, or whose
        # suite could not be collected. They are tried again below.
        waiting = {
            d["ac_key"]: d["status"]
            for d in story_state.list_acceptance_deferrals(conn, app_name)
            if d["status"] in (
                ar.STATUS_DEFERRED_DEP, ar.STATUS_DEFERRED_COLLECTION,
            )
        }
        batch_criteria: set[str] = set()
        criterion_texts: dict[str, str] = {}
        for story in story_state.list_stories(conn, app_name):
            for ac in story_state.list_acceptance_criteria(conn, app_name, story["id"]):
                if ac.get("manual"):
                    continue
                criterion_texts[ac["ac_key"]] = (
                    f"{ac.get('text') or ''}\n{ac.get('detail') or ''}")
                if story["story_key"] in story_keys:
                    batch_criteria.add(ac["ac_key"])
    finally:
        _close(conn)

    if not story_keys:
        return _passthrough(state, reason="no stories in batch scope")

    if all(layering.layer_of_story(workspace, k) == layering.FOUNDATION for k in story_keys):
        # ADR-0019: a batch of foundation stories is verified by its unit
        # tests. No scenario is written and the application's contract is not
        # probed: the layers above it are not built, so a probe would send the
        # repair loop after what is meant to be missing.
        covered: dict[str, str] = {}
        for sk in story_keys:
            ctx = ag.gather_story_acceptance_context(
                workspace, sk, stack={"backend": "fastapi"},
                suite_dir=os.path.join(workspace, integ_dir_rel))
            for a in (ctx.acceptance_criteria if ctx else []):
                if a.get("ac_key") not in already_passed:
                    covered[str(a["ac_key"])] = layering.FOUNDATION_COVERED
        _persist_not_runtime_deferrals(workspace, app_name, covered)
        return _passthrough(
            state, reason="every story of the batch is in the foundation layer",
            unverifiable=_unverifiable_in_build(set(), covered))

    gateway = None
    if scenario_source == "llm":
        from harness.graph import get_gateway  # lazy
        gateway = get_gateway()

    # Resolve DB isolation ONCE, before generation. The scenario prompt and the
    # rendered conftest must agree: a generator told it has a fresh database
    # writes collection-total assertions, and if the conftest then hands it a
    # suite-wide shared DB those tests can never pass no matter what the repair
    # loop does to the production code (lumina session 01a079dc → zero-patch HITL).
    db_override = _resolve_db_override(workspace, cfg)
    # An injectable clock makes date-dependent criteria provable instead of
    # calendar-dependent (lumina-run17-20260924-2351: a leap-day scenario
    # asserted a February birthday was visible through a 30-day window, in
    # September). Resolved BEFORE generation so the prompt and the rendered
    # conftest agree about whether freeze_today exists — the same contract
    # the db_isolated flag has.
    clock_override = ag.discover_clock_override(workspace)
    # NEVER withdraw a capability the already-written tests depend on. The
    # conftest is re-rendered on every acceptance pass while the per-story
    # test files persist, so a discovery that fails once would delete
    # `freeze_today` from under tests generated in an earlier batch — which
    # is how lumina-run18-20260925-0748 ended: repair was asked to add a
    # method back to a generated file it would lose again on the next pass.
    if clock_override is None:
        clock_override = _remembered_clock(state, workspace, integ_dir_rel)
    if clock_override:
        _remember_clock(state, clock_override)
        logger.info(
            "[acceptance] clock freeze available via %s.%s — scenarios may "
            "pin today's date.",
            clock_override["module"], clock_override["symbol"],
        )

    # The credential the app requires, resolved once for the same reason: the
    # prompt promises the `client` fixture is authenticated, and the rendered
    # conftest has to keep that promise. Discovery reads the app's source
    # deterministically, so unlike the clock it does not need remembering.
    auth_contract = ag.discover_auth_contract(workspace)
    if auth_contract is not None:
        logger.info(
            "[acceptance] the client fixture authenticates every request via "
            "%s (credential set through %s); scenarios use client.anonymous() "
            "for missing-credential criteria.",
            auth_contract.header, auth_contract.env_var,
        )
    else:
        logger.info(
            "[acceptance] no credential mechanism discovered — the client "
            "fixture sends none and scenarios are told not to invent one.",
        )

    # --- 1b. the app's infrastructure contract (ADR-0013) ----------------------
    # Before a single scenario is generated: does the app keep the contract the
    # harness's conftest relies on? A violation here would otherwise surface as
    # a dozen failing acceptance tests that read like product defects.
    if bool(cfg.get("contract_probes", True)):
        _contract_findings = _check_app_contract(
            state, workspace, cfg, integ_dir_rel,
            db_override=db_override, clock_override=clock_override,
            auth=auth_contract,
        )
        if _contract_findings:
            _cap = cp.clamp_repair_rounds(cfg.get("contract_probe_repair_rounds"))
            _c_batch = loop_counter.get("contract_repair_batch")
            try:
                _c_batch = int(_c_batch) if _c_batch is not None else None
            except (TypeError, ValueError):
                _c_batch = None
            _c_rounds = (
                int(loop_counter.get("contract_repair", 0))
                if _c_batch == batch_id else 0
            )
            try:
                from harness.observability import emit_event
                emit_event(
                    "acceptance_contract_probe", batch=batch_id,
                    round=_c_rounds + 1, cap=_cap,
                    findings=[f.as_event() for f in _contract_findings],
                )
            except Exception:  # noqa: BLE001 — telemetry must not block
                pass
            if _c_rounds < _cap:
                diags = list(state.get("compiler_errors") or [])
                diags.extend(cp.to_diagnostics(_contract_findings))
                loop_counter["contract_repair"] = _c_rounds + 1
                loop_counter["contract_repair_batch"] = batch_id
                logger.warning(
                    "[acceptance] app contract violated (%s) — repairing the "
                    "application before generating scenarios (round %d/%d).",
                    ", ".join(sorted({f.probe for f in _contract_findings})),
                    _c_rounds + 1, _cap,
                )
                return {
                    "compiler_errors": diags,
                    "loop_counter": loop_counter,
                    "budget_remaining_usd": budget,
                    "node_state": {
                        **(state.get("node_state") or {}),
                        "current_node": "acceptance", "skipped": False,
                        "acceptance_attributable": True,
                        "acceptance_contract": True,
                    },
                }
            logger.warning(
                "[acceptance] app contract still violated after %d repair "
                "round(s) (%s) — continuing; expect acceptance failures that "
                "trace back to it.", _cap,
                ", ".join(sorted({f.probe for f in _contract_findings})),
            )

    # A criterion that already has a test is judged by that test. A new one for
    # the same text costs a dispatch and moves the target repair was aiming at.
    routes = ag.discover_routes(workspace)
    planned = _planned_endpoints(workspace)
    standing, others = _standing_scenarios(
        workspace, integ_dir_rel, batch_criteria - already_passed,
        {k: v for k, v in waiting.items() if k not in already_passed},
        {k: v for k, v in criterion_texts.items() if k not in already_passed},
        routes, planned)
    scenarios, not_runtime, declared, budget = await _generate_batch_scenarios(
        workspace, story_keys, cfg, gateway=gateway, budget=budget,
        db_isolated=db_override is not None,
        clock_available=clock_override is not None,
        auth=auth_contract,
        # Criteria verified in an earlier pass need no new scenario: they are
        # filtered out of ``runnable`` below and never written to the suite,
        # so generating them was pure waste — about half of run 11's wall
        # clock. See _generate_batch_scenarios.
        already_passed=already_passed,
        has_test={s.verifies for s in standing},
    )
    scenarios = standing + scenarios
    for s in standing + others:
        declared.setdefault(s.verifies, set()).add(screen_criteria.CHECK_API)
    # A criterion that needs the screen stays unverified whatever its API
    # scenario reports. Those with no scenario at all — screen only, or already
    # passed through the API — are parked here (ADR-0016).
    # An earlier batch's criterion tried again here is held to its screen too.
    earlier = {s.verifies for s in standing + others} - batch_criteria
    screen_acs = screen_criteria.sync_checks(
        workspace, declared=declared,
        story_keys={*story_keys, *(k.split(".")[0] for k in earlier)},
    ) & (batch_criteria | earlier)
    # The screen requirement holds whatever the model answered, including
    # "not-runtime" for a criterion that describes a page.
    for ac_key in sorted(screen_acs & set(not_runtime)):
        logger.warning(
            "[acceptance] %s was called not-runtime but describes the screen "
            "— kept as a screen criterion.", ac_key,
        )
    not_runtime = {k: v for k, v in not_runtime.items() if k not in screen_acs}
    _with_scenario = {s.verifies for s in scenarios + others}
    screen_owed = screen_acs - screen_passed
    _screen_only = screen_owed - _with_scenario - already_passed
    _persist_screen_deferrals(
        workspace, app_name, screen_owed - (_with_scenario - already_passed),
    )
    _persist_not_runtime_deferrals(workspace, app_name, not_runtime)
    _unverifiable = _unverifiable_in_build(_screen_only, not_runtime)
    _unverifiable.update(_persist_untested(
        workspace, app_name,
        batch_criteria - already_passed - _with_scenario - _screen_only
        - set(not_runtime)))

    runnable = ar.select_runnable(scenarios, already_passed=already_passed)
    # Include re-queued dependency-blocked ACs whose scenario is in this set.
    if not runnable and not others:
        # A batch of nothing but ui criteria is not a batch with nothing in
        # it, and this path used to report exactly that.
        return _passthrough(
            state, reason="no runnable API scenarios this batch",
            unverifiable=_unverifiable,
        )

    # Optional schema-typed baseline seed (applied to the isolated DB in conftest).
    seed_dict, budget = await _generate_seed(workspace, cfg, gateway=gateway, budget=budget)

    # --- 2. write conftest + integration files ---------------------------------
    written = _write_integration_suite(
        workspace, integ_dir_rel, runnable + others, cfg, seed=seed_dict,
        db_override=db_override, clock_override=clock_override,
        auth=auth_contract, criterion_texts=criterion_texts,
    )
    if not written:
        return _passthrough(state, reason="could not write integration suite / no app client")

    # --- 3. run in the sandbox + triage ---------------------------------------
    runner = _make_sandbox_runner(state, integ_dir_rel)
    result = ar.run_acceptance(
        runnable, written, workspace, runner=runner, story_keys=story_keys,
        already_passed=already_passed, unverifiable=_unverifiable,
        routes=routes, planned=planned, others=others,
    )
    def _report(r: ar.AcceptanceRunResult) -> dict[str, Any]:
        return ar.summarize(ar.hold_for_screen(r, screen_owed))

    logger.info("[acceptance] batch %s: %s", batch_id, _report(result))

    # --- 3b. birth check -------------------------------------------------------
    # These scenarios were written by a model that could not run them and have
    # just met the app for the first time. A failure the failure itself proves
    # is the TEST's — a broken import, a seed the schema rejects, a method the
    # client does not have, a 401 expected from an authenticated client — is
    # regenerated once with that evidence, then the suite is re-run. Ordinary
    # assertion mismatches are left to repair. See harness/acceptance_birth.py.
    _written_box = [written]
    _budget_box = [budget]

    def _rerun_suite(new_runnable):
        _w = _write_integration_suite(
            workspace, integ_dir_rel, new_runnable + others, cfg, seed=seed_dict,
            db_override=db_override, clock_override=clock_override,
            auth=auth_contract, criterion_texts=criterion_texts,
        )
        if not _w:
            return None
        _written_box[0] = _w
        return ar.run_acceptance(
            new_runnable, _w, workspace, runner=runner, story_keys=story_keys,
            already_passed=already_passed, unverifiable=_unverifiable,
            routes=routes, planned=planned, others=others,
        )

    async def _regenerate_defects(defects):
        _repl, _budget_box[0] = await _regenerate_birth_defects(
            workspace, defects, cfg, gateway=gateway, budget=_budget_box[0],
            db_isolated=db_override is not None,
            clock_available=clock_override is not None,
            auth=auth_contract,
            suite_dir=os.path.join(workspace, integ_dir_rel),
        )
        return _repl

    if gateway is not None:
        _birth = await abirth.run_birth_check(
            result, runnable, auth=auth_contract,
            rounds=abirth.clamp_birth_rounds(
                cfg.get("birth_check_rounds", abirth.DEFAULT_BIRTH_ROUNDS)),
            max_criteria=abirth.clamp_birth_max_criteria(
                cfg.get("birth_check_max_criteria",
                        abirth.DEFAULT_BIRTH_MAX_CRITERIA)),
            regenerate=_regenerate_defects, rerun=_rerun_suite,
        )
        if _birth.defects:
            result, runnable, written = (
                _birth.result, _birth.runnable, _written_box[0])
            budget = _budget_box[0]
            logger.warning(
                "[acceptance] birth check: %d scenario(s) failed as broken "
                "TESTS (%s); regenerated %d, %d no longer fail that way%s. "
                "Now: %s",
                len(_birth.defects),
                ", ".join(sorted({d.kind for d in _birth.defects})),
                len(_birth.regenerated), len(_birth.recovered),
                (f"; {len(_birth.skipped)} left alone over "
                 "acceptance.birth_check_max_criteria"
                 if _birth.skipped else ""),
                _report(result),
            )
            try:
                from harness.observability import emit_event
                emit_event(
                    "acceptance_birth_check",
                    defects=[
                        {"ac": d.ac_key, "kind": d.kind,
                         "evidence": d.evidence[:160]}
                        for d in _birth.defects
                    ],
                    regenerated=_birth.regenerated,
                    recovered=_birth.recovered, skipped=_birth.skipped,
                )
            except Exception:  # noqa: BLE001 — telemetry must not block
                pass

    # --- 4. record outcomes ----------------------------------------------------
    _record_outcomes(workspace, app_name, result, integ_dir_rel, runnable + others,
                     screen_acs=screen_owed)
    _unquarantine_passed(result, written)
    _hold_until_built(result, written)

    # --- 5. route --------------------------------------------------------------
    attributable = result.attributable()
    node_state_base = {
        **(state.get("node_state") or {}),
        "current_node": "acceptance",
        "skipped": False,
        "acceptance_summary": _report(result),
    }

    if attributable and repair_rounds < max_repair:
        diags = list(state.get("compiler_errors") or [])
        diags.extend(_acceptance_diagnostics(attributable, written))
        loop_counter["acceptance_repair"] = repair_rounds + 1
        loop_counter["acceptance_repair_batch"] = batch_id
        logger.info(
            "[acceptance] %d attributable failure(s) → repair (round %d/%d)",
            len(attributable), repair_rounds + 1, max_repair,
        )
        return {
            "compiler_errors": diags,
            "loop_counter": loop_counter,
            "budget_remaining_usd": budget,
            "node_state": {**node_state_base, "acceptance_attributable": True},
        }

    if attributable:
        # Over cap → park as a defect and proceed (complete_with_blocks territory).
        logger.warning(
            "[acceptance] %d attributable failure(s) remain after %d/%d repair "
            "round(s) for batch %s — parking as deferred defects and "
            "proceeding.",
            len(attributable), repair_rounds, max_repair, batch_id,
        )
        _park_over_cap(workspace, app_name, attributable, written)

    return {
        "loop_counter": loop_counter,
        "budget_remaining_usd": budget,
        "node_state": {**node_state_base, "acceptance_attributable": False},
    }


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def _planned_endpoints(workspace: str) -> list[dict[str, Any]]:
    """The endpoints the architecture's contract lists (ADR-0018), if any."""
    from harness import api_contract

    try:
        return api_contract.endpoints(api_contract.block_in_workspace(workspace))
    except Exception as exc:  # noqa: BLE001 — a document without one is normal
        logger.debug("[acceptance] no API contract to read: %s", exc)
        return []


def _standing_scenarios(
    workspace: str, integ_dir_rel: str, batch_criteria: set[str],
    waiting: dict[str, str], texts: dict[str, str],
    routes: list[dict[str, str]], planned: list[dict[str, Any]],
) -> tuple[list[ag.AcceptanceScenario], list[ag.AcceptanceScenario]]:
    """The tests on disk for the criteria not verified yet (``texts``), unless
    the criterion was reworded since: those this pass answers for, and the rest.

    This pass answers for those of the batch, and for those of ``waiting``
    (criterion → its deferral), whichever batch they came from, once the routes
    they ask for exist. The marker that held such a test back
    (:func:`_hold_until_built`) comes off, so that it counts again. The rest run
    too, and one that passes verifies its criterion.
    """
    suite = os.path.join(workspace, integ_dir_rel)
    written_from = ag.load_criterion_texts(suite)
    wanted = batch_criteria | set(waiting)
    mine: list[ag.AcceptanceScenario] = []
    others: list[ag.AcceptanceScenario] = []
    for story in sorted({k.split(".")[0] for k in texts}):
        path = os.path.join(suite, ag.suite_file_name(story))
        try:
            with open(path, encoding="utf-8") as fh:
                source = fh.read()
        except OSError:
            continue
        tests: dict[str, list[ag.AcceptanceScenario]] = {}
        for sc in ag.scenarios_in(source):
            if sc.verifies in texts and (
                    written_from.get(sc.verifies) == ag.text_digest(texts[sc.verifies])):
                tests.setdefault(sc.verifies, []).append(sc)
        released = source
        for key, held in tests.items():
            take = key in wanted
            if waiting.get(key) == ar.STATUS_DEFERRED_DEP:
                if not any(ag.requests_unbuilt_route(sc.body, routes, planned)
                           for sc in held):
                    released = ag.unquarantine_criterion(released, key) or released
                elif key not in batch_criteria:
                    take = False
            if take and key not in batch_criteria:
                logger.info(
                    "[acceptance] %s was deferred in an earlier batch — trying "
                    "it again.", key)
            (mine if take else others).extend(held)
        if released != source:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(released)
    return mine, others


async def _regenerate_birth_defects(
    workspace: str,
    defects: list[abirth.BirthDefect],
    cfg: dict[str, Any],
    *,
    gateway: Any,
    budget: float,
    db_isolated: bool,
    clock_available: bool,
    auth: Optional[ag.AuthContract],
    suite_dir: str,
) -> tuple[dict[str, ag.AcceptanceScenario], float]:
    """Regenerate the criteria whose scenarios failed provably as tests.

    The evidence is recorded as scenario feedback BEFORE the context is
    gathered, so the generator sees why the earlier attempt was ruled wrong
    (and so does every later generation of that criterion). One dispatch per
    story, bounded by ``acceptance.scenario_gen_concurrency`` exactly like the
    first generation. Returns replacements by criterion key and the budget
    left; a criterion the generator now calls screen-only or not-runtime, or
    returns nothing for, is simply absent and keeps its original scenario.
    """
    wanted = {d.ac_key for d in defects}
    for d in defects:
        ag.record_scenario_feedback(suite_dir, d.ac_key, d.feedback)
    by_story: dict[str, set[str]] = {}
    for d in defects:
        by_story.setdefault(d.ac_key.rsplit(".AC", 1)[0], set()).add(d.ac_key)

    jobs: list[ag.StoryAcceptanceContext] = []
    for story, keys in sorted(by_story.items()):
        ctx = ag.gather_story_acceptance_context(
            workspace, story, stack={"backend": "fastapi"}, suite_dir=suite_dir,
        )
        if ctx is None:
            continue
        ctx.acceptance_criteria = [
            a for a in ctx.acceptance_criteria if a.get("ac_key") in keys
        ]
        if ctx.acceptance_criteria:
            jobs.append(ctx)

    conc = max(1, int(
        cfg.get("scenario_gen_concurrency", _DEFAULT_SCENARIO_GEN_CONCURRENCY)
    ))
    sem = asyncio.Semaphore(conc)

    async def _one(ctx: ag.StoryAcceptanceContext) -> Any:
        async with sem:
            return await ag.generate_acceptance_scenarios(
                ctx, gateway=gateway, budget_remaining_usd=budget, config=cfg,
                db_isolated=db_isolated, clock_available=clock_available,
                auth=auth,
            )

    results = await asyncio.gather(
        *(_one(c) for c in jobs), return_exceptions=True,
    )
    replacements: dict[str, ag.AcceptanceScenario] = {}
    spent = 0.0
    for ctx, res in zip(jobs, results):
        if isinstance(res, BaseException):
            infra.raise_if_not_a_failure(res)
            logger.warning(
                "[acceptance] birth-check regeneration failed for %s: %s",
                ctx.story_key, res,
            )
            continue
        spent += max(0.0, budget - float(res.budget_remaining_usd))
        for sc in res.scenarios:
            if sc.verifies in wanted:
                replacements[sc.verifies] = sc
    return replacements, max(0.0, budget - spent)


def _remember_clock(state: dict, clock: dict[str, Any]) -> None:
    """Keep this run's clock discovery so a later pass cannot lose it."""
    try:
        ns = state.setdefault("node_state", {})
        ns["acceptance_clock_override"] = dict(clock)
    except Exception:  # noqa: BLE001 — memory of a discovery is best-effort
        pass


def _remembered_clock(
    state: dict, workspace: str, integ_dir_rel: str,
) -> Optional[dict[str, Any]]:
    """The run's earlier clock discovery, when tests still depend on it.

    Reused ONLY when both halves still hold: some generated test calls
    ``freeze_today`` or ``freeze_now``, and every remembered module still
    declares its symbol.
    Rendering an import for a symbol the app has deleted would turn every
    acceptance test into a collection error — a worse failure than the one
    this guards against.
    """
    prev = (state.get("node_state") or {}).get("acceptance_clock_override")
    if not isinstance(prev, dict) or not prev.get("module"):
        return None
    out_dir = os.path.join(workspace, integ_dir_rel)
    try:
        used = any(
            re.search(r"\bfreeze_(today|now)\b",
                      open(os.path.join(out_dir, f), encoding="utf-8",
                           errors="replace").read())
            for f in os.listdir(out_dir)
            if f.startswith("test_") and f.endswith(".py")
        )
    except OSError:
        return None
    if not used:
        return None
    for seam in prev.get("seams") or [prev]:
        module, symbol = str(seam.get("module", "")), str(seam.get("symbol", ""))
        mod_path = os.path.join(workspace, *module.split(".")) + ".py"
        try:
            with open(mod_path, "r", encoding="utf-8", errors="replace") as fh:
                if symbol in fh.read():
                    continue
        except OSError:
            return None
        logger.warning(
            "[acceptance] remembered clock %s is gone from %s — not reusing "
            "it; tests calling freeze_today will fail honestly rather than "
            "on an import error.", symbol, module,
        )
        return None
    logger.info(
        "[acceptance] clock discovery found nothing this pass; reusing this "
        "run's earlier %s.%s so the conftest does not withdraw freeze_today "
        "from tests already written against it.",
        prev["module"], prev.get("symbol"),
    )
    return prev


def _resolve_db_override(
    workspace: str, cfg: dict[str, Any],
) -> Optional[ag.DbOverride]:
    """Decide how (or whether) each acceptance test gets its own database.

    Operator override (``acceptance.db_path_env``) wins; otherwise auto-discover
    from the app's pydantic-settings class. Returns None when isolation cannot be
    arranged — and says so at WARNING, because that silently degrades every
    acceptance criterion that depends on a known-empty database.
    """
    forced = str(cfg.get("db_path_env", "") or "")
    if forced:
        return ag.DbOverride(forced, ag._override_kind_for_name(forced))
    found = ag.discover_db_override(workspace)
    if found is None:
        logger.warning(
            "[acceptance] no DB override env var discovered — acceptance tests "
            "will SHARE one database across the whole suite. Scenarios will be "
            "generated under the shared-DB contract (no collection-total "
            "assertions). Set `acceptance.db_path_env` to the env var that "
            "re-points this app's database to restore per-test isolation.",
        )
    else:
        logger.info(
            "[acceptance] per-test DB isolation via %s (%s-valued).",
            found.env_var, found.kind,
        )
    return found


async def _generate_batch_scenarios(
    workspace: str,
    story_keys: list[str],
    cfg: dict[str, Any],
    *,
    gateway: Any,
    budget: float,
    db_isolated: bool = False,
    clock_available: bool = False,
    auth: Optional[ag.AuthContract] = None,
    already_passed: Optional[set[str]] = None,
    has_test: Optional[set[str]] = None,
) -> tuple[
    list[ag.AcceptanceScenario], dict[str, str], dict[str, set[str]], float,
]:
    """Generate scenarios for the criteria in this batch that still need one.

    Also returns the not-runtime criteria (AC key → rationale), which have
    no scenarios to carry that answer, and the checks the model says each
    criterion needs (AC key → ``api`` / ``screen``).

    ``already_passed`` names criteria verified in an earlier pass. They are
    SKIPPED, as are those in ``has_test``, which the suite already tests, and
    a story with nothing left to write costs no dispatch at all. A criterion the
    generator returns no usable test for is asked for once more. This used to generate every criterion of every story on every
    entry, and the node is re-entered on every green build, so the work was
    redone from scratch each time and then thrown away:
    :func:`acceptance_run.select_runnable` filtered by ``already_passed``
    only AFTER generation, and ``_write_integration_suite`` writes only the
    runnable set, so a passed criterion's scenario was generated, discarded,
    and never written.

    Measured on lumina run 11, batch 94: 4 acceptance entries, 19
    scenario-gen dispatches, 13 of them over 300s — **roughly 75-90 of the
    batch's 164 minutes, about half its wall clock**, spent regenerating
    scenarios for criteria that had already passed. Four stories took 2h45m;
    sixteen at that rate is about eleven hours, which is the real reason no
    run has ever finished. Nothing was behaving incorrectly, which is why it
    stayed invisible for ten runs.
    """
    all_scen: list[ag.AcceptanceScenario] = []
    not_runtime: dict[str, str] = {}
    declared: dict[str, set[str]] = {}
    _passed = set(already_passed or ()) | set(has_test or ())
    use_llm = str(cfg.get("scenario_source", "fallback")) == "llm" and gateway is not None
    _skipped_stories = 0
    _skipped_criteria = 0

    # --- Phase 1: assemble the work, sequentially ---------------------------
    # Context gathering is local file + sqlite reads measured in milliseconds
    # against a 300-SECOND dispatch, and concurrent sqlite readers on one
    # connection are a hazard for no gain. So only the dispatch goes wide.
    _jobs: list[tuple[str, ag.StoryAcceptanceContext]] = []
    for sk in story_keys:
        ctx = ag.gather_story_acceptance_context(
            workspace, sk, stack={"backend": "fastapi"},
            suite_dir=os.path.join(
                workspace, str(cfg.get("integration_dir", "tests/acceptance"))),
        )
        if ctx is None:
            continue
        if not ctx.acceptance_criteria:
            continue  # every criterion is checked by hand (ADR-0017)
        if _passed:
            _before = len(ctx.acceptance_criteria)
            # Same shape as the regeneration path, which has always narrowed
            # the context to the criteria it is actually asking about.
            ctx.acceptance_criteria = [
                a for a in ctx.acceptance_criteria
                if a.get("ac_key") not in _passed
            ]
            _skipped_criteria += _before - len(ctx.acceptance_criteria)
            if not ctx.acceptance_criteria:
                _skipped_stories += 1
                logger.info(
                    "[acceptance] %s: every criterion already verified or "
                    "already tested — no scenario generation needed.", sk,
                )
                continue
        if layering.layer_of_story(workspace, sk) == layering.FOUNDATION:
            # ADR-0019: the foundation is verified by its unit tests. Decided
            # by the layer, not by a model.
            for a in ctx.acceptance_criteria:
                not_runtime[str(a.get("ac_key"))] = layering.FOUNDATION_COVERED
            logger.info(
                "[acceptance] %s is in the foundation layer: its %d criteria are "
                "covered by unit tests, no scenario is written.",
                sk, len(ctx.acceptance_criteria))
            continue
        _jobs.append((sk, ctx))

    # --- Phase 2: dispatch concurrently ------------------------------------
    # This loop was the single largest cost in the harness. Measured across
    # lumina runs 11 and 12, the `planning` role was 66% then 72% of ALL LLM
    # time at ~300s and ~18,000 output tokens per call -- and 96% / 95% of
    # each run's wall clock was time inside LLM calls. Four stories ran
    # strictly one after another, so an acceptance pass cost 4 x 300s even
    # though the per-story contexts share nothing and the results are only
    # appended. Concurrency turns the pass into roughly one call's latency.
    #
    # Bounded by ``scenario_gen_concurrency`` so a wide batch cannot open an
    # unbounded number of 32k-token requests at one provider.
    async def _dispatch(_jobs: list[tuple[str, ag.StoryAcceptanceContext]]) -> list[Any]:
        if not use_llm:
            return [ag.fallback_acceptance_scenarios(c) for _sk, c in _jobs]
        _conc = max(1, int(
            cfg.get("scenario_gen_concurrency", _DEFAULT_SCENARIO_GEN_CONCURRENCY)
        ))
        _sem = asyncio.Semaphore(_conc)

        async def _one(_ctx: ag.StoryAcceptanceContext) -> Any:
            async with _sem:
                return await ag.generate_acceptance_scenarios(
                    _ctx, gateway=gateway, budget_remaining_usd=budget,
                    config=cfg, db_isolated=db_isolated,
                    clock_available=clock_available, auth=auth,
                )

        logger.info(
            "[acceptance] Generating scenarios for %d story/stories with "
            "concurrency %d (sequentially this cost ~%d min at ~300s/call).",
            len(_jobs), _conc, (len(_jobs) * 300) // 60,
        )
        # gather preserves INPUT order, so the scenario list — and therefore
        # the rendered suite — does not depend on which call finished first.
        return await asyncio.gather(
            *(_one(c) for _sk, c in _jobs), return_exceptions=True,
        )

    for _ask in range(2):
        if not _jobs:
            break
        # Budget is summed from per-call DELTAS rather than chained: every
        # concurrent call is handed the same starting figure, so the remainder
        # one of them reports is not the remainder after all of them.
        _spent = 0.0
        _again: list[tuple[str, ag.StoryAcceptanceContext]] = []
        for (sk, _ctx), res in zip(_jobs, await _dispatch(_jobs)):
            if isinstance(res, BaseException):
                infra.raise_if_not_a_failure(res)
                # One story's failure must not cost the batch the others.
                logger.warning(
                    "[acceptance] scenario generation failed for %s (%s) — "
                    "continuing with the rest of the batch.", sk, res,
                )
                _again.append((sk, _ctx))
                continue
            all_scen.extend(res.scenarios)
            not_runtime.update(res.not_runtime)
            for ac_key, checks in res.checks.items():
                declared.setdefault(ac_key, set()).update(checks)
            for sc in res.scenarios:
                declared.setdefault(sc.verifies, set()).add(screen_criteria.CHECK_API)
            _spent += max(0.0, budget - float(res.budget_remaining_usd))
            _answered = ({s.verifies for s in res.scenarios} | set(res.not_runtime)
                         | {k for k, c in res.checks.items()
                            if c == {screen_criteria.CHECK_SCREEN}})
            _silent = [a for a in _ctx.acceptance_criteria
                       if a.get("ac_key") not in _answered]
            if _silent:
                _ctx.acceptance_criteria = _silent
                for d in res.dropped:
                    logger.info("[acceptance] a scenario for %s was refused: %s",
                                d["verifies"], d["reason"])
                    _ctx.scenario_feedback.setdefault(d["verifies"], []).append(
                        f"refused before it was run: {d['reason']}")
                _again.append((sk, _ctx))
        budget = max(0.0, budget - _spent)
        # The fallback gives the same answer however often it is asked.
        _jobs = _again if use_llm else []
        if _jobs and _ask == 0:
            logger.warning(
                "[acceptance] no usable scenario for %s — asking once more.",
                sorted(str(a.get("ac_key")) for _sk, c in _jobs
                       for a in c.acceptance_criteria))
    if _skipped_criteria or _skipped_stories:
        logger.info(
            "[acceptance] Scenario generation skipped %d verified or already "
            "tested criterion/criteria and %d whole story/stories. Each skipped "
            "story is one LLM dispatch not made; in run 11 those ran 5-6 "
            "minutes each.", _skipped_criteria, _skipped_stories,
        )
        try:
            from harness.observability import emit_event
            emit_event(
                "acceptance_scenario_gen_skipped",
                criteria=_skipped_criteria, stories=_skipped_stories,
            )
        except Exception:  # noqa: BLE001 — telemetry must not block
            pass
    return all_scen, not_runtime, declared, budget


async def _generate_seed(
    workspace: str, cfg: dict[str, Any], *, gateway: Any, budget: float,
) -> tuple[dict[str, Any], float]:
    """Generate schema-typed baseline seed rows (LLM). Empty when not enabled.

    Only the LLM seed generator produces useful rows; the ``test_data_gen``
    fallback is a stub, so ``seed_source != 'llm'`` (or no gateway) yields no
    seed and the conftest relies on self-contained scenarios.
    """
    if str(cfg.get("seed_source", "fallback")) != "llm" or gateway is None:
        return {"tables": {}}, budget
    try:
        ctx = ag.gather_seed_context(workspace)
        res = await ag.generate_seed_data_llm(
            ctx, gateway=gateway, budget_remaining_usd=budget, config=cfg)
        return res.seed, res.budget_remaining_usd
    except Exception as exc:  # noqa: BLE001 — seeding is best-effort
        logger.warning("[acceptance] seed generation failed: %s — no seed.", exc)
        return {"tables": {}}, budget


# ---------------------------------------------------------------------------
# Writing the suite
# ---------------------------------------------------------------------------


def _write_conftest(
    out_dir: str, discovery: dict[str, str], *, db_env_var: Optional[str],
    db_value_kind: str, seed: bool, clock: Optional[dict[str, Any]],
    auth: Optional[ag.AuthContract],
) -> None:
    """Render the acceptance conftest into ``out_dir`` (shared with the contract probe)."""
    conftest = ag.render_acceptance_conftest(
        discovery, db_env_var=db_env_var, db_value_kind=db_value_kind,
        seed=seed, clock=clock, auth=auth)
    with open(os.path.join(out_dir, "conftest.py"), "w", encoding="utf-8") as fh:
        fh.write(conftest)


def _write_integration_suite(
    workspace: str, integ_dir_rel: str, runnable: list[ag.AcceptanceScenario],
    cfg: dict[str, Any], *, seed: Optional[dict[str, Any]] = None,
    db_override: Optional[ag.DbOverride] = None,
    clock_override: Optional[dict[str, Any]] = None,
    auth: Optional[ag.AuthContract] = None,
    criterion_texts: Optional[dict[str, str]] = None,
) -> list[str]:
    """Write one pytest module per story + a shared conftest. Return abs paths.

    A module keeps its tests for the story's other criteria, and a scenario
    that is already ``on_disk`` is left as it stands there.

    Returns [] when no app client can be built (no ``client`` fixture ⇒ nothing
    can run ⇒ the caller safely passes through rather than emitting failures).
    ``db_override`` is the isolation decision made before generation (see
    :func:`_resolve_db_override`) so the conftest matches the contract the
    scenarios were written against; it is re-resolved here only when the caller
    passed nothing. When ``seed`` carries rows AND the DB can be isolated,
    ``seed.json`` is written and the conftest applies it to each fresh database.
    """
    discovery = ag.discover_app_factory(workspace)
    if discovery is None:
        logger.info("[acceptance] no FastAPI app discovered — cannot build client fixture.")
        return []

    if db_override is None:
        db_override = _resolve_db_override(workspace, cfg)
    db_env_var = db_override.env_var if db_override else None
    db_value_kind = db_override.kind if db_override else ag.DB_VALUE_PATH
    seed_rows = bool((seed or {}).get("tables"))
    apply_seed = seed_rows and bool(db_env_var)

    out_dir = os.path.join(workspace, integ_dir_rel)
    try:
        os.makedirs(out_dir, exist_ok=True)
        _write_conftest(
            out_dir, discovery, db_env_var=db_env_var,
            db_value_kind=db_value_kind, seed=apply_seed,
            clock=clock_override, auth=auth)
        if apply_seed:
            import json as _json
            with open(os.path.join(out_dir, "seed.json"), "w", encoding="utf-8") as fh:
                _json.dump(seed, fh, indent=2, sort_keys=True)
        elif seed_rows:
            logger.info("[acceptance] seed generated but DB not isolatable — skipping seed apply.")
    except OSError as exc:
        logger.warning("[acceptance] could not write conftest: %s", exc)
        return []

    by_story: dict[str, list[ag.AcceptanceScenario]] = {}
    for sc in runnable:
        by_story.setdefault(sc.verifies.split(".")[0], []).append(sc)

    new = [sc for sc in runnable if not sc.on_disk]
    replaced = {sc.verifies for sc in new}
    modules: dict[str, str] = {}
    taken: set[str] = set()
    for fname in sorted(os.listdir(out_dir)):
        if fname.startswith("test_") and fname.endswith(".py"):
            try:
                with open(os.path.join(out_dir, fname), encoding="utf-8") as fh:
                    modules[fname] = fh.read()
            except (OSError, UnicodeDecodeError):
                continue
            taken |= {fn for fn, (ac, _f, _l)
                      in ag.verifies_by_function(modules[fname]).items()
                      if ac not in replaced}
    ag.claim_function_names(new, taken)

    written: list[str] = []
    for story, scen in by_story.items():
        fname = ag.suite_file_name(story)
        path = os.path.join(out_dir, fname)
        fresh = [sc for sc in scen if not sc.on_disk]
        try:
            if fresh:
                content = ag.merge_integration_scenarios(
                    modules.get(fname, ""), story, fresh)
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(content)
            written.append(path)
        except OSError as exc:
            logger.warning("[acceptance] could not write %s: %s", path, exc)
            continue
        for sc in fresh:
            sc.on_disk = True
    try:
        ag.record_criterion_texts(
            out_dir, {k: v for k, v in (criterion_texts or {}).items() if k in replaced})
    except OSError as exc:
        logger.warning("[acceptance] could not note the criteria's texts: %s", exc)
    return written


# ---------------------------------------------------------------------------
# Sandbox runner
# ---------------------------------------------------------------------------


# Shell markers echoed between the provisioning steps so a single sandbox
# run can tell WHICH step failed: install → app-import preflight → pytest.
# Unique tokens that never appear in pytest's own output and never parse as
# a test-summary line.
_INSTALL_OK_MARKER = "__ACCEPTANCE_INSTALL_OK__"
_IMPORT_OK_MARKER = "__ACCEPTANCE_APP_IMPORT_OK__"


def _auth_anchor_file(workspace: str) -> str:
    """Where repair should look for the credential check: the file that reads
    it, else the usual places."""
    schemes = ag.find_auth_schemes(workspace)
    if schemes:
        return schemes[0].file
    for cand in ("server/app/api/deps.py", "server/app/security.py",
                 "app/api/deps.py", "app/security.py", "api/deps.py", "security.py"):
        if os.path.isfile(os.path.join(workspace, cand)):
            return cand
    return ""


def _check_app_contract(
    state: dict, workspace: str, cfg: dict[str, Any], integ_dir_rel: str, *,
    db_override: Optional[ag.DbOverride], clock_override: Optional[dict[str, Any]],
    auth: Optional[ag.AuthContract],
) -> list[cp.Finding]:
    """Static checks always; the behavioural auth probe when the app declares a credential."""
    try:
        findings = cp.run_static_checks(
            workspace, db_override=db_override, clock=clock_override,
            tables=ag.discover_db_tables(workspace),
            max_sites=cp.clamp_max_sites(cfg.get("contract_probe_max_sites")),
            auth=auth,
        )
    except Exception as exc:  # noqa: BLE001 — a probe bug must never fail a batch
        logger.warning("[acceptance] contract static checks skipped: %s", exc)
        findings = []
    if auth is not None:
        findings.extend(_run_auth_probe(
            state, workspace, cfg, db_override=db_override,
            clock_override=clock_override, auth=auth,
        ))
    return findings


def _run_auth_probe(
    state: dict, workspace: str, cfg: dict[str, Any], *,
    db_override: Optional[ag.DbOverride], clock_override: Optional[dict[str, Any]],
    auth: ag.AuthContract,
) -> list[cp.Finding]:
    """Real requests against the real app, through the real acceptance ``client``.

    Written to an ephemeral directory, run in the sandbox and deleted: the
    probe is the harness's, never part of the product's tests. Best effort — a
    sandbox, install or import problem is the acceptance run's own to report,
    so it yields no finding here.
    """
    import shutil

    discovery = ag.discover_app_factory(workspace)
    if discovery is None:
        return []
    routes = cp.choose_probe_routes(
        ag.discover_routes(workspace),
        max_routes=cp.clamp_max_routes(cfg.get("contract_probe_max_routes")),
    )
    if not routes:
        return []
    rel = os.path.join("tests", "_contract_probe")
    probe_dir = os.path.join(workspace, rel)
    try:
        os.makedirs(probe_dir, exist_ok=True)
        _write_conftest(
            probe_dir, discovery,
            db_env_var=db_override.env_var if db_override else None,
            db_value_kind=db_override.kind if db_override else ag.DB_VALUE_PATH,
            seed=False, clock=clock_override, auth=auth,
        )
        with open(os.path.join(probe_dir, "test_contract_auth.py"), "w", encoding="utf-8") as fh:
            fh.write(cp.render_auth_probe(routes, auth))

        from harness.sandbox import SandboxExecutor

        prov = _provision(state, workspace)
        cmd = prov.command(
            f"python -m pytest {rel} -rA --tb=short -p no:cacheprovider -q")
        executor = SandboxExecutor(
            workspace_path=workspace, allow_network=prov.allow_network,
            sandbox_config=dict(state.get("sandbox_config", {}) or {}),
        )
        result = _await(executor.run(cmd))
        raw = getattr(result, "full_output", "") or getattr(result, "raw_output", "") or ""
        if (prov.install_step and _INSTALL_OK_MARKER not in raw) or (
            prov.app_module and prov.app_symbol and _IMPORT_OK_MARKER not in raw
        ):
            logger.info(
                "[acceptance] contract probe could not provision the app — "
                "left to the acceptance run to report.")
            return []
        return cp.findings_from_outcomes(
            ar.parse_pytest_outcomes(raw),
            security_file=_auth_anchor_file(workspace),
        )
    except Exception as exc:  # noqa: BLE001 — an outage is BaseException (ADR-0011) and passes through
        logger.warning("[acceptance] contract auth probe skipped: %s", exc)
        return []
    finally:
        shutil.rmtree(probe_dir, ignore_errors=True)


class _Provision:
    """The sandbox provisioning every acceptance-side pytest run shares."""

    def __init__(
        self, install_step: Optional[str], app_module: Optional[str],
        app_symbol: Optional[str], allow_network: bool,
    ) -> None:
        self.install_step = install_step
        self.app_module = app_module
        self.app_symbol = app_symbol
        self.allow_network = allow_network

    def command(self, pytest_cmd: str) -> str:
        parts: list[str] = []
        if self.install_step:
            parts.append(self.install_step)
            parts.append(f"echo {_INSTALL_OK_MARKER}")
        if self.app_module and self.app_symbol:
            parts.append(f'python -c "from {self.app_module} import {self.app_symbol}"')
            parts.append(f"echo {_IMPORT_OK_MARKER}")
        parts.append(pytest_cmd)
        return " && ".join(parts)


def _provision(state: dict, workspace: str) -> _Provision:
    """Install step + app-import preflight, as the acceptance runner composes them.

    Fix B1 — each sandbox invocation is an ephemeral container, so an install
    activated during compile does NOT persist here: without re-installing,
    pytest collection-errors on the conftest's imports even though the same
    import was green seconds earlier. Reuse the prod-import smoke check's
    install composer and force network on for it. Fix B2/B4 — replicate the
    conftest's app import exactly so a probe failure is a real collection
    failure, and a wrong or unbuilt entrypoint is reported as such.
    """
    install_step: Optional[str] = None
    try:
        from harness.graph import _compose_prod_smoke_install_step
        install_step = _compose_prod_smoke_install_step(workspace)
    except Exception as exc:  # noqa: BLE001 — provisioning is best-effort
        logger.debug("[acceptance] install-step compose skipped: %s", exc)
    discovery = ag.discover_app_factory(workspace)
    app_module = discovery.get("module") if discovery else None
    app_symbol = discovery.get("symbol") if discovery else None
    allow_network = True if install_step else bool(state.get("allow_network", False))
    return _Provision(install_step, app_module, app_symbol, allow_network)


def _make_sandbox_runner(state: dict, integ_dir_rel: str) -> ar.AcceptanceRunner:
    """Build the sandbox runner closure the engine calls to execute the suite.

    The composed command runs, in one ephemeral sandbox:
      1. (B1) install the workspace's Python deps + a marker, so the run has
         the same environment the compiler proved importable;
      2. (B2/B4) an import preflight that replicates the conftest's app
         import (``from <module> import <symbol>``) + a marker, so a bad or
         unbuilt entrypoint is pinpointed and the expensive seeded run is
         skipped when the app can't even import;
      3. the pytest suite itself.
    Missing markers in the output localise the failure to the install step
    or the app import; either raises :class:`ar.AcceptanceCollectionError`
    with a precise message, keeping a "the suite could not run" outcome
    honestly distinct from "a prerequisite isn't built yet".
    """

    def _run(paths: list[str], workspace: str) -> list[ar.TestOutcome]:
        from harness.sandbox import SandboxExecutor

        sandbox_cfg = dict(state.get("sandbox_config", {}) or {})
        pytest_cmd = (
            f"python -m pytest {integ_dir_rel} "
            "-rA --tb=short -p no:cacheprovider -q"
        )

        prov = _provision(state, workspace)
        install_step, app_module, app_symbol = (
            prov.install_step, prov.app_module, prov.app_symbol)
        allow_network = prov.allow_network
        cmd = prov.command(pytest_cmd)

        executor = SandboxExecutor(
            workspace_path=workspace,
            allow_network=allow_network,
            sandbox_config=sandbox_cfg,
        )
        try:
            build_result = _await(executor.run(cmd))
        except Exception as exc:  # noqa: BLE001
            logger.warning("[acceptance] sandbox run failed: %s — deferring.", exc)
            return []
        raw = getattr(build_result, "full_output", "") or getattr(build_result, "raw_output", "")
        tail = (raw or "").strip()[-400:]

        # B1 — the install step failed and short-circuited before anything ran.
        if install_step and _INSTALL_OK_MARKER not in raw:
            logger.warning(
                "[acceptance] dependency provisioning failed in the "
                "acceptance sandbox — recording as collection-error, not "
                "blocked-by-dependency. Tail:\n%s", tail,
            )
            raise ar.AcceptanceCollectionError(
                f"acceptance dependency install failed: {tail}"
            )
        # B4 — the discovered app entrypoint (or a dep it needs) did not
        # import; the conftest would fail identically at collection.
        if app_module and app_symbol and _IMPORT_OK_MARKER not in raw:
            logger.warning(
                "[acceptance] discovered app entrypoint '%s:%s' did not "
                "import in the acceptance sandbox — recording as "
                "collection-error. Tail:\n%s", app_module, app_symbol, tail,
            )
            raise ar.AcceptanceCollectionError(
                f"discovered app entrypoint '{app_module}:{app_symbol}' did "
                f"not import in the acceptance sandbox: {tail}"
            )
        # B3 — the app imported cleanly but the suite still didn't run (a
        # test-file or conftest-only import problem, or a collection banner).
        outcomes = ar.parse_pytest_outcomes(raw)
        if ar.is_collection_error(raw) or not outcomes:
            logger.warning(
                "[acceptance] suite did not run (collection error) despite a "
                "clean app import — likely a generated test-file import "
                "issue. Recording as collection-error. Tail:\n%s", tail,
            )
            raise ar.AcceptanceCollectionError(
                tail or "acceptance suite produced no test outcomes"
            )
        return outcomes

    return _run


def _await(coro):
    """Run ``coro`` to completion from sync code, whether or not a loop is live.

    ``acceptance_node`` is async (already inside the graph's loop), but the
    engine's runner seam is sync. We run the sandbox coroutine on a dedicated
    thread's event loop to avoid ``asyncio.run`` inside a running loop.
    """
    import asyncio
    import concurrent.futures

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(lambda: asyncio.run(coro)).result()


# ---------------------------------------------------------------------------
# Recording outcomes
# ---------------------------------------------------------------------------


def _record_outcomes(
    workspace: str,
    app_name: str,
    result: ar.AcceptanceRunResult,
    integ_dir_rel: str,
    runnable: list[ag.AcceptanceScenario],
    *,
    screen_acs: Optional[set[str]] = None,
) -> None:
    """Persist passes (build provenance) + deferrals; clear resolved deferrals.

    A criterion whose test is held back keeps the deferral that says why.

    A pass on a criterion in ``screen_acs`` is recorded, so it is not run
    again, and the criterion stays parked until its screen is checked.
    """
    func_by_ac = {s.verifies: ag.integration_function_name(s) for s in runnable}
    try:
        conn = story_state.open_story_db(workspace_path=workspace)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[acceptance] cannot open DB to record outcomes: %s", exc)
        return
    try:
        on_record = {d["ac_key"] for d in
                     story_state.list_acceptance_deferrals(conn, app_name)}
        for o in result.outcomes:
            ac = story_state.get_ac_by_key(conn, app_name, o.ac_key)
            if ac is None or (o.status == ar.STATUS_DEFERRED_QUARANTINED
                              and o.ac_key in on_record):
                continue
            ac_id = int(ac["id"])
            if o.status == ar.STATUS_PASSED:
                test_path = os.path.join(
                    integ_dir_rel, ag.suite_file_name(o.ac_key.split(".")[0]))
                story_state.link_test_to_ac(
                    conn, app_name, test_path, ac_id,
                    test_function_name=func_by_ac.get(o.ac_key, ""),
                    provenance="build",
                )
                if o.ac_key in (screen_acs or ()):
                    story_state.record_acceptance_deferral(
                        conn, app_name, ac_id, ar.STATUS_DEFERRED_SCREEN,
                        _SCREEN_UNCHECKED)
                else:
                    story_state.clear_acceptance_deferral(conn, app_name, ac_id)
            elif o.is_deferred:
                story_state.record_acceptance_deferral(
                    conn, app_name, ac_id, o.status, o.detail)
    finally:
        _close(conn)


_SCREEN_UNCHECKED = "needs a screen check; no screen test has passed yet"


def _unverifiable_in_build(
    screen_only: set[str], not_runtime: dict[str, str],
) -> dict[str, tuple[str, str]]:
    """``{ac_key: (status, detail)}`` for every criterion in this batch's
    scope that no in-build test can decide.

    Screen-only criteria have no API scenario; not-runtime criteria are about
    the repository or process. Deferring both is right. Leaving them out of the
    run result — which is where ``summarize`` and node_state's
    ``acceptance_summary`` come from — is what made batch 88 report
    ``total:10`` for 17 criteria and let STORY-003 seal ``done`` with 0 of 4
    verified, silently.
    """
    out: dict[str, tuple[str, str]] = {}
    for ac_key in sorted(screen_only):
        out[ac_key] = (ar.STATUS_DEFERRED_SCREEN, _SCREEN_UNCHECKED)
    for ac_key, why in sorted(not_runtime.items()):
        out[ac_key] = (
            ar.STATUS_DEFERRED_NOT_RUNTIME,
            f"not-runtime: {why}" if why else "not-runtime",
        )
    return out


def _persist_screen_deferrals(
    workspace: str, app_name: str, ac_keys: set[str],
) -> None:
    """Park criteria awaiting a screen check. A recorded failure stays one."""
    if not ac_keys:
        return
    logger.info(
        "[acceptance] %d criterion/criteria need a screen check — parked until "
        "their screen test passes: %s",
        len(ac_keys), sorted(ac_keys),
    )
    try:
        conn = story_state.open_story_db(workspace_path=workspace)
    except Exception:  # noqa: BLE001
        return
    try:
        failed = {
            d["ac_key"] for d in story_state.list_acceptance_deferrals(conn, app_name)
            if d["status"] == ar.STATUS_ATTRIBUTABLE
        }
        for ac_key in sorted(ac_keys - failed):
            ac = story_state.get_ac_by_key(conn, app_name, ac_key)
            if ac is not None:
                story_state.record_acceptance_deferral(
                    conn, app_name, int(ac["id"]),
                    ar.STATUS_DEFERRED_SCREEN, _SCREEN_UNCHECKED)
    finally:
        _close(conn)


def _persist_untested(
    workspace: str, app_name: str, ac_keys: set[str],
) -> dict[str, tuple[str, str]]:
    """Record criteria no test could be written for, and return them for the
    batch's result. Nothing said so before: they were in no count at all."""
    if not ac_keys:
        return {}
    why = "no usable test could be written for this criterion"
    logger.warning("[acceptance] %s: %s", why, sorted(ac_keys))
    try:
        conn = story_state.open_story_db(workspace_path=workspace)
        try:
            for ac_key in sorted(ac_keys):
                ac = story_state.get_ac_by_key(conn, app_name, ac_key)
                if ac is not None:
                    story_state.record_acceptance_deferral(
                        conn, app_name, int(ac["id"]), ar.STATUS_DEFERRED_NO_TEST, why)
        finally:
            _close(conn)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[acceptance] could not record untested criteria: %s", exc)
    return {k: (ar.STATUS_DEFERRED_NO_TEST, why) for k in sorted(ac_keys)}


def _persist_not_runtime_deferrals(
    workspace: str, app_name: str, not_runtime: dict[str, str],
) -> None:
    """Record not-runtime ACs as deferrals carrying what would verify them."""
    if not not_runtime:
        return
    logger.info(
        "[acceptance] %d criterion/criteria are about the repository or "
        "process, not the running app — deferred, no runtime test: %s",
        len(not_runtime), sorted(not_runtime),
    )
    try:
        conn = story_state.open_story_db(workspace_path=workspace)
    except Exception:  # noqa: BLE001
        return
    try:
        for ac_key, why in not_runtime.items():
            ac = story_state.get_ac_by_key(conn, app_name, ac_key)
            if ac is not None:
                story_state.record_acceptance_deferral(
                    conn, app_name, int(ac["id"]),
                    ar.STATUS_DEFERRED_NOT_RUNTIME,
                    f"not-runtime: {why}" if why else "not-runtime")
    finally:
        _close(conn)


def _park_over_cap(
    workspace: str, app_name: str, attributable: list[ar.ACOutcome],
    written: Optional[list[str]] = None,
) -> None:
    """Park over-cap attributable failures as deferrals (complete_with_blocks),
    and QUARANTINE their tests so the next batch does not re-pay for them.

    Recording the deferral was only half the job. The failing test stayed
    live, so the next batch collected it, failed it, and spent its own repair
    rounds on a defect already written down: batch 89 burnt 6 empty rounds
    and 2 resumes on batch 88's ``STORY-004.AC-1``. Sealing on an
    attributable failure is ADR-0006 Phase 1 working as designed; inheriting
    it is not.

    The quarantine is self-clearing — see
    :func:`acceptance_gen.quarantine_criterion` and the XPASS handling in
    ``parse_pytest_outcomes`` — so a criterion that later starts passing
    reports a real pass and :func:`_unquarantine_passed` strips the marker.
    """
    try:
        conn = story_state.open_story_db(workspace_path=workspace)
    except Exception:  # noqa: BLE001
        return
    try:
        for o in attributable:
            ac = story_state.get_ac_by_key(conn, app_name, o.ac_key)
            if ac is not None:
                story_state.record_acceptance_deferral(
                    conn, app_name, int(ac["id"]), ar.STATUS_ATTRIBUTABLE,
                    f"over repair cap: {o.detail}")
    finally:
        _close(conn)
    for o in attributable:
        _rewrite_suite(
            o.ac_key, written or [],
            lambda src, key=o.ac_key, detail=o.detail: ag.quarantine_criterion(
                src, key, detail,
            ),
            action="quarantined",
        )


def _hold_until_built(
    result: ar.AcceptanceRunResult, written: Optional[list[str]],
) -> None:
    """Carry a test that asks for a route of a later story as an expected
    failure, so that it does not turn the next build red. It is released once
    the route is there (:func:`_standing_scenarios`)."""
    for o in result.outcomes:
        if o.waits_for_route:
            _rewrite_suite(
                o.ac_key, written or [],
                lambda src, key=o.ac_key: ag.quarantine_criterion(
                    src, key, "waits for a route that is not built yet"),
                action="held back",
            )


def _unquarantine_passed(
    result: ar.AcceptanceRunResult, written: Optional[list[str]],
) -> None:
    """Strip the quarantine marker from every criterion that now passes.

    A stale marker is worse than none: a later regression would report XFAIL
    — "quarantined, not verified" — instead of the attributable failure it
    is, so the marker meant to stop a batch inheriting a defect would start
    hiding one.
    """
    for o in result.outcomes:
        if o.status != ar.STATUS_PASSED:
            continue
        _rewrite_suite(
            o.ac_key, written or [],
            lambda src, key=o.ac_key: ag.unquarantine_criterion(src, key),
            action="un-quarantined",
        )


def _rewrite_suite(
    ac_key: str, written: list[str], edit: Any, *, action: str,
) -> None:
    """Apply ``edit`` to the suite file holding ``ac_key``, if it changes it.

    ``edit`` returns None for "nothing to do", which is the common case on
    both paths (already quarantined / never was), so the file is left
    untouched rather than rewritten with identical bytes.
    """
    path, _line = _locate_ac_test(ac_key, written)
    if not path or not os.path.isfile(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as fh:
            src = fh.read()
        new = edit(src)
        if not new or new == src:
            return
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(new)
    except OSError as exc:
        logger.warning(
            "[acceptance] could not %s %s in %s: %s",
            action, ac_key, path, exc,
        )
        return
    logger.info("[acceptance] %s %s in %s", action, ac_key, path)


def _acceptance_diagnostics(
    attributable: list[ar.ACOutcome], written: list[str],
) -> list[dict[str, Any]]:
    """Synthesise repair-loop diagnostics for attributable acceptance failures.

    Points at the acceptance test file for location context; the message directs
    repair at the PRODUCTION behaviour (repair is barred from editing tests, so it
    fixes the code, not the oracle — exactly the intended flow).
    """
    # Locate each criterion's OWN test. This used to be ``written[0]``, line
    # 0, for every criterion — the first suite file in the batch, whichever
    # story it belonged to — so the diagnostic pointed at the wrong file and
    # no test, and a proved contradiction built on it could not name its side.
    out: list[dict[str, Any]] = []
    for o in attributable:
        test_path, line = _locate_ac_test(o.ac_key, written)
        out.append({
            "file": test_path,
            "line": line,
            "severity": "error",
            "error_code": "ACCEPTANCE_GAP",
            "message": (
                f"Acceptance criterion {o.ac_key} is not satisfied by the current "
                f"production code (in-process acceptance test failed): {o.detail}. "
                f"Fix the application code so the criterion holds; do not weaken the test."
            ),
        })
    return out


def _locate_ac_test(ac_key: str, written: list[str]) -> tuple[str, int]:
    """``(file, def_line)`` of the generated test verifying ``ac_key``."""
    story = ac_key.rsplit(".AC", 1)[0]
    fname = ag.suite_file_name(story)
    candidates = [p for p in written if os.path.basename(p) == fname] or list(written)
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                src = fh.read()
        except OSError:
            continue
        for key, first, _last in ag.verifies_by_function(src).values():
            if key == ac_key:
                # The def sits on the line after its @verifies marker.
                return path, first + 1
    return (candidates[0] if candidates else "tests/acceptance"), 0


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def route_after_acceptance(state: dict) -> str:
    """Attributable-under-cap → repair; otherwise → code review (unchanged tail)."""
    ns = state.get("node_state", {}) or {}
    if ns.get("acceptance_attributable"):
        return "repair_node"
    return "code_review_node"


def _close(conn: Any) -> None:
    try:
        conn.close()
    except Exception:  # noqa: BLE001
        pass


__all__ = ["acceptance_node", "route_after_acceptance"]
