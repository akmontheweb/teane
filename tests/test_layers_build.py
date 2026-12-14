"""ADR-0019: what the layers change in the build, apart from the module itself
(``tests/test_layering.py``): storing, planning, stopping, prompts, tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from harness import layering, spec_reconciler, spec_source, story_loop, story_state
from tests.test_layering import _doc

DOC = _doc()


def _write_spec(ws: Path, text: str = DOC) -> Path:
    (ws / "docs").mkdir(exist_ok=True)
    path = ws / "docs" / "SPEC_REQUIREMENTS.md"
    path.write_text(text)
    return path


def _app(ws: Path) -> str:
    return story_state.app_name_for_workspace(str(ws))


def _store(ws: Path, stories: list[dict[str, Any]]) -> None:
    conn = story_state.open_story_db()
    try:
        for f in sorted({s.setdefault("feature", "FEAT-001") for s in stories}):
            story_state.ensure_feature(conn, _app(ws), f, name=f)
        story_state.create_stories(conn, _app(ws), stories)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _gateway_config(node_throttle):
    from harness.gateway import ModelSpec, create_gateway_from_config, register_model

    register_model("stub:layers", ModelSpec(
        provider="stub", model_id="layers", context_window=64_000,
        input_cost_per_1m=0.1, output_cost_per_1m=0.2, api_base_url="", api_key="x"))
    gw = create_gateway_from_config({
        "model_routing": {"planning_primary": "stub:layers", "patching_primary": "stub:layers",
                          "repair_primary": "stub:layers"},
        "node_throttle": node_throttle})
    return gw.config


def test_the_new_settings_have_defaults_and_clamps():
    from harness.gateway import GatewayConfig

    base = GatewayConfig()
    assert base.spec_layering_rewrite_passes == 2 and base.layer_outline_chars == 6000
    high = _gateway_config({"spec_layering_rewrite_passes": 99, "layer_outline_chars": 10**9})
    assert (high.spec_layering_rewrite_passes, high.layer_outline_chars) == (3, 60000)
    low = _gateway_config({"spec_layering_rewrite_passes": -4, "layer_outline_chars": -1})
    assert (low.spec_layering_rewrite_passes, low.layer_outline_chars) == (0, 0)
    assert _gateway_config({}).spec_layering_rewrite_passes == 2


def test_the_shipped_config_names_the_new_settings():
    cfg = json.loads(Path("config/config.json").read_text())
    assert cfg["node_throttle"]["spec_layering_rewrite_passes"] == 2
    assert cfg["node_throttle"]["layer_outline_chars"] == 6000
    assert cfg["agile_defaults"]["foundation_batch_size"] == 2
    help_text = Path("config/config_help.md").read_text()
    for name in ("spec_layering_rewrite_passes", "layer_outline_chars", "foundation_batch_size"):
        assert name in help_text


def test_the_fingerprint_records_layers_so_older_documents_regenerate(tmp_path):
    fp = spec_source.fingerprint("product", {})
    assert fp["layers"] == 1
    spec_source.write(str(tmp_path), {k: v for k, v in fp.items() if k != "layers"}, complete=True)
    assert "layers" in spec_source.stale_reason(str(tmp_path), fp)
    spec_source.write(str(tmp_path), fp, complete=True)
    assert spec_source.stale_reason(str(tmp_path), fp) == ""


# ---------------------------------------------------------------------------
# The last check, the stop and the report
# ---------------------------------------------------------------------------


def test_a_sound_document_passes_the_check_and_leaves_no_report(tmp_path):
    _write_spec(tmp_path)
    assert layering.check(str(tmp_path), generated=True) == []
    assert not (tmp_path / layering.REPORT_PATH).exists()


def test_findings_are_reported_and_the_build_goes_on(tmp_path):
    _write_spec(tmp_path, _doc(uses=False, logging=False))
    assert layering.check(str(tmp_path), generated=True) == []
    report = (tmp_path / layering.REPORT_PATH).read_text()
    assert "no `**Uses:**`" in report and "logging and tracing" in report


def test_a_feature_with_no_layer_stops_the_run(tmp_path):
    _write_spec(tmp_path, DOC.replace("**Layer:** experience\n", ""))
    for generated in (True, False):
        stop = layering.check(str(tmp_path), generated=generated)
        assert "FEAT-004 has no layer" in stop and "STORY-005 has no layer" in stop


def test_a_generated_document_with_no_layers_stops_but_an_older_one_builds_as_before(tmp_path):
    plain = ("## Epic: EPIC-001 — X\n### Feature: FEAT-001 — Y\n**Parent epic:** EPIC-001\n"
             "#### Story: STORY-001 — A\n**Parent feature:** FEAT-001\n")
    _write_spec(tmp_path, plain)
    assert layering.check(str(tmp_path), generated=True) == ["the requirements declare no layer at all"]
    assert layering.check(str(tmp_path), generated=False) == []
    assert layering.check(str(tmp_path / "missing"), generated=True) == []


def test_the_instruction_is_the_skill_s_layers_section_and_gate():
    text = layering.instruction()
    assert text.startswith("### Layers") and "### Gate 10" in text
    assert "foundation" in text and "**Uses:**" in text


def test_progress_counts_each_layer_by_its_stories(tmp_path):
    _write_spec(tmp_path)
    keys = [("STORY-001", "A"), ("STORY-002", "B"), ("STORY-003", "C"),
            ("STORY-004", "D"), ("STORY-005", "E")]
    _store(tmp_path, [{"title": t, "story_key": k, "feature": "FEAT-001"} for k, t in keys])
    conn = story_state.open_story_db()
    try:
        for k in ("STORY-001", "STORY-002", "STORY-003"):
            story_state.mark_done(conn, _app(tmp_path), k)
    finally:
        conn.close()
    assert layering.progress(str(tmp_path)) == [
        ("foundation", "completed", 2, 2), ("interface", "partial", 1, 2),
        ("experience", "not started", 0, 1)]
    assert layering.progress(str(tmp_path / "none")) == []


def test_the_layers_report_marks_the_run_partial_only_when_one_is_incomplete(tmp_path, capsys):
    from harness import cli

    _write_spec(tmp_path)
    _store(tmp_path, [{"title": t, "story_key": f"STORY-00{i}", "feature": "FEAT-001"}
                      for i, t in enumerate("ABCDE", 1)])
    state: dict[str, Any] = {"node_state": {}}
    cli._report_layers(state, str(tmp_path), "build")
    assert state["node_state"]["layers_incomplete"] is True
    assert "Layers built" in capsys.readouterr().out
    assert cli._resolve_cli_exit_code(graph_exit_code=0, final_state=state) == cli.EXIT_PARTIAL_SUCCESS
    conn = story_state.open_story_db()
    try:
        for i in range(1, 6):
            story_state.mark_done(conn, _app(tmp_path), f"STORY-00{i}")
    finally:
        conn.close()
    done: dict[str, Any] = {"node_state": {}}
    cli._report_layers(done, str(tmp_path), "build")
    assert "layers_incomplete" not in done["node_state"]
    cli._report_layers(state, str(tmp_path), "deploy")  # not a build flow: quiet


# ---------------------------------------------------------------------------
# The requirements rewrite
# ---------------------------------------------------------------------------


def test_a_regrouping_rewrite_may_change_epics_but_nothing_else():
    from harness import graph

    before = _doc()
    regrouped = before.replace("EPIC-002 — Records tracker", "EPIC-009 — Birthdays")
    assert graph._rewrite_losses(before, regrouped, "REQUIREMENTS")  # strict: epic id gone
    assert graph._rewrite_losses(before, regrouped, "REQUIREMENTS", regroup=True) == []
    lost_story = regrouped.replace("STORY-005", "STORY-050")
    assert "it drops STORY-005" in graph._rewrite_losses(before, lost_story, "REQUIREMENTS", regroup=True)
    lost_feature = regrouped.replace("FEAT-004", "FEAT-044")
    assert any("FEAT-004" in x for x in graph._rewrite_losses(before, lost_feature, "REQUIREMENTS", regroup=True))


def _passes(monkeypatch, tmp_path, replies, *, passes=2):
    """Run ``_layering_passes`` with ``replies`` as the model's answers."""
    from harness import graph

    path = _write_spec(tmp_path, replies[0])
    calls: list[str] = []
    queue = list(replies[1:])

    async def fake(gateway, messages, gate, budget, cfg, *, label, findings_path=None):
        calls.append(messages[-1]["content"])
        return (queue.pop(0) if queue else None), budget - 0.01, None

    monkeypatch.setattr(graph, "_dispatch_rewrite", fake)
    monkeypatch.setattr(
        graph, "_review_setting",
        lambda name, default: passes if name == "spec_layering_rewrite_passes" else default)
    result: dict[str, Any] = {"token_usage_list": [], "revised": False}
    budget = asyncio.run(graph._layering_passes(
        str(path), result, product_spec_block="", gateway=None, budget=5.0,
        llm_dispatch_config=None, review_path=""))
    return path, result, calls, budget


def test_a_pass_that_closes_findings_is_written(monkeypatch, tmp_path):
    flawed, good = _doc(uses=False), _doc(uses=True)
    path, result, calls, _ = _passes(monkeypatch, tmp_path, [flawed, good])
    assert path.read_text() == good
    assert result["revised"] is True and result["layering_gaps"] == []
    assert len(calls) == 1 and "no `**Uses:**`" in calls[0] and "### Layers" in calls[0]


def test_no_pass_runs_when_nothing_is_wrong(monkeypatch, tmp_path):
    _, result, calls, _ = _passes(monkeypatch, tmp_path, [_doc()])
    assert calls == [] and result["layering_gaps"] == [] and result["revised"] is False


def test_a_pass_that_closes_nothing_or_loses_a_story_is_not_written(monkeypatch, tmp_path):
    flawed = _doc(uses=False)
    path, result, _, _ = _passes(monkeypatch, tmp_path, [flawed, flawed])
    assert path.read_text() == flawed and result["revised"] is False
    assert result["layering_gaps"]

    lost = _doc(uses=True).replace("STORY-004", "STORY-040")
    path, result, _, _ = _passes(monkeypatch, tmp_path, [flawed, lost])
    assert path.read_text() == flawed and result["revised"] is False


def test_passes_are_capped_and_zero_only_reports(monkeypatch, tmp_path):
    flawed = _doc(uses=False)
    _, _, calls, _ = _passes(monkeypatch, tmp_path, [flawed, flawed, flawed, flawed], passes=2)
    assert len(calls) == 1  # a refused pass stops the rest
    _, result, calls, _ = _passes(monkeypatch, tmp_path, [flawed, _doc()], passes=0)
    assert calls == [] and result["layering_gaps"]


# ---------------------------------------------------------------------------
# Storing the stories
# ---------------------------------------------------------------------------


def test_features_are_stored_by_layer_and_stories_wait_for_the_layers_below(tmp_path):
    # An outcome epic first and the foundation last: the text's order must not decide.
    foundation, rest = DOC.split("## Epic: EPIC-002")
    text = "## Epic: EPIC-002" + rest + "\n" + foundation
    spec = _write_spec(tmp_path, text)
    docs = tmp_path / "docs"
    (docs / "SPEC_ARCHITECTURE.md").write_text(
        "```json\n" + json.dumps({"files": [
            {"path": "server/app/db.py"}, {"path": "server/app/logging.py"},
            {"path": "server/app/api/records.py"},
            {"path": "client/src/components/RecordsList.tsx"}]}) + "\n```\n")
    app = _app(tmp_path)
    from harness.decomposition import _ingest_requirements

    conn = story_state.open_story_db()
    try:
        # The planner said the experience story comes first and the foundation
        # waits for it: the layers overrule both.
        _store(tmp_path, [
            {"title": "Show the records", "story_key": "STORY-005", "feature": "FEAT-004",
             "scope_files": ["client/src/components/RecordsList.tsx"]},
            {"title": "Persist records in a relational database", "story_key": "STORY-001",
             "feature": "FEAT-001", "depends_on": ["STORY-005"]},
        ])
    finally:
        conn.close()
    _ingest_requirements(app, app, text)
    conn = story_state.open_story_db()
    try:
        summary = spec_reconciler.reconcile_workspace_from_spec(conn, app, str(spec))
        features = [f["feature_key"] for f in story_state.list_features(conn, app)]
        stories = {s["story_key"]: s for s in story_state.list_stories(conn, app)}
    finally:
        conn.close()
    assert summary["stories_written"] == 5
    assert features == ["FEAT-001", "FEAT-002", "FEAT-003", "FEAT-004"]
    assert stories["STORY-001"]["depends_on"] == []          # upward edge dropped
    assert stories["STORY-003"]["depends_on"] == ["STORY-001", "STORY-002"]
    assert set(stories["STORY-005"]["depends_on"]) == {
        "STORY-001", "STORY-002", "STORY-003", "STORY-004"}
    assert "server/app/db.py" in stories["STORY-001"]["scope_files"]
    assert "server/app/logging.py" in stories["STORY-002"]["scope_files"]
    assert stories["STORY-005"]["scope_files"] == ["client/src/components/RecordsList.tsx"]
    assert "server/app/api/records.py" in stories["STORY-003"]["scope_files"]  # an interface file, a domain match


def test_an_unlayered_document_is_stored_as_it_always_was(tmp_path):
    plain = ("## Epic: EPIC-001 — X\n### Feature: FEAT-002 — B\n**Parent epic:** EPIC-001\n"
             "#### Story: STORY-002 — B1\n**Parent feature:** FEAT-002\n"
             "### Feature: FEAT-001 — A\n**Parent epic:** EPIC-001\n"
             "#### Story: STORY-001 — A1\n**Parent feature:** FEAT-001\n")
    spec = _write_spec(tmp_path, plain)
    conn = story_state.open_story_db()
    try:
        spec_reconciler.reconcile_workspace_from_spec(conn, _app(tmp_path), str(spec))
        assert [f["feature_key"] for f in story_state.list_features(conn, _app(tmp_path))] == [
            "FEAT-002", "FEAT-001"]
        assert all(s["depends_on"] == [] for s in story_state.list_stories(conn, _app(tmp_path)))
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Planning, stopping
# ---------------------------------------------------------------------------


def _layered_workspace(tmp_path: Path, n_foundation: int = 3) -> Path:
    """A layered spec whose foundation has ``n_foundation`` stories in one feature."""
    parts = ["## Epic: EPIC-001 — Platform foundation", "**Layer:** foundation", "",
             "### Feature: FEAT-001 — Base", "**Parent epic:** EPIC-001", ""]
    for i in range(1, n_foundation + 1):
        parts += [f"#### Story: STORY-00{i} — Base {i}", "**Parent feature:** FEAT-001", ""]
    parts += ["## Epic: EPIC-002 — App", "", "### Feature: FEAT-002 — API", "**Parent epic:** EPIC-002",
              "**Layer:** interface", "",
              f"#### Story: STORY-00{n_foundation + 1} — Endpoint", "**Parent feature:** FEAT-002", ""]
    _write_spec(tmp_path, "\n".join(parts))
    _store(tmp_path, [
        *[{"title": f"Base {i}", "story_key": f"STORY-00{i}", "feature": "FEAT-001"}
          for i in range(1, n_foundation + 1)],
        {"title": "Endpoint", "story_key": f"STORY-00{n_foundation + 1}", "feature": "FEAT-002"}])
    return tmp_path


def _plan(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    return story_loop.batch_planner_node({
        "workspace_path": str(tmp_path), "session_id": "s", "story_batch_size": 5,
        "story_foundation_batch_size": 2, **extra})


def test_a_foundation_batch_is_small_and_other_layers_use_the_normal_size(tmp_path):
    _layered_workspace(tmp_path, 3)
    out = _plan(tmp_path)
    assert out["node_state"]["story_keys"] == ["STORY-001", "STORY-002"]
    assert _plan(tmp_path, story_foundation_batch_size=1)["node_state"]["batch_size"] == 1
    conn = story_state.open_story_db()
    try:
        for k in ("STORY-001", "STORY-002", "STORY-003"):
            story_state.mark_done(conn, _app(tmp_path), k)
    finally:
        conn.close()
    assert _plan(tmp_path)["node_state"]["story_keys"] == ["STORY-004"]


def test_without_layers_the_batch_size_is_the_normal_one(tmp_path):
    _store(tmp_path, [{"title": f"t{i}"} for i in range(4)])
    assert _plan(tmp_path)["node_state"]["batch_size"] == 4


def _seal(tmp_path: Path, blocked: list[str]) -> dict[str, Any]:
    planned = _plan(tmp_path)
    conn = story_state.open_story_db()
    try:
        for k in blocked:
            story_state.mark_blocked(conn, _app(tmp_path), k)
    finally:
        conn.close()
    return story_loop.batch_commit_node({
        "workspace_path": str(tmp_path), "session_id": "s",
        "current_batch_id": planned["current_batch_id"],
        "batch_modified_files": ["server/app/db.py"]})


def test_a_blocked_foundation_story_stops_the_run_at_the_seal(tmp_path, caplog):
    _layered_workspace(tmp_path, 3)
    with caplog.at_level("ERROR"):
        out = _seal(tmp_path, ["STORY-002"])
    assert out["node_state"]["foundation_blocked_keys"] == ["STORY-002"]
    assert out["exit_code"] == 1
    assert story_loop.route_after_batch_commit(out) == "traceability_node"
    message = " ".join(r.getMessage() for r in caplog.records)
    assert "STOPPING THE RUN" in message and "STORY-002" in message and "2 other stories" in message


def test_a_blocked_story_of_a_higher_layer_does_not_stop_the_run(tmp_path):
    _layered_workspace(tmp_path, 1)
    conn = story_state.open_story_db()
    try:
        story_state.mark_done(conn, _app(tmp_path), "STORY-001")
    finally:
        conn.close()
    out = _seal(tmp_path, ["STORY-002"])
    assert out["node_state"]["foundation_blocked_keys"] == []
    assert "exit_code" not in out
    assert story_loop.route_after_batch_commit(out) == "batch_planner_node"


# ---------------------------------------------------------------------------
# Prompts and tests
# ---------------------------------------------------------------------------


def _preamble(tmp_path: Path, key: str, phase: str) -> str:
    from harness import graph

    return graph._build_story_preamble(
        {"workspace_path": str(tmp_path), "current_story_id": key}, phase)


def test_a_story_is_told_its_layer_and_what_is_already_built(tmp_path):
    _layered_workspace(tmp_path, 1)
    first = _preamble(tmp_path, "STORY-002", "patching")
    assert "### Layer" in first and "INTERFACE layer" in first
    assert "Already built (earlier stories" not in first
    (tmp_path / "server/app").mkdir(parents=True)
    (tmp_path / "server/app/db.py").write_text("def get_session(): ...\n")
    second = _preamble(tmp_path, "STORY-002", "patching")
    assert "Already built (earlier stories" in second and "get_session" in second
    unit = _preamble(tmp_path, "STORY-001", "tests")
    assert "LAYER: foundation" in unit and "no browser and no HTTP" in unit
    assert "FOUNDATION layer" in _preamble(tmp_path, "STORY-001", "patching")


def test_an_unlayered_story_gets_no_layer_block(tmp_path):
    _store(tmp_path, [{"title": "A"}])
    assert "### Layer" not in _preamble(tmp_path, "STORY-001", "patching")


def test_the_outline_size_setting_cuts_the_prompt(tmp_path, monkeypatch):
    from harness import graph

    _layered_workspace(tmp_path, 1)
    (tmp_path / "server/app").mkdir(parents=True)
    (tmp_path / "server/app/db.py").write_text("def get_session(): ...\n")
    monkeypatch.setattr(graph, "_review_setting",
                        lambda name, default: 0 if name == "layer_outline_chars" else default)
    assert "Already built (earlier stories" not in _preamble(tmp_path, "STORY-002", "patching")


def test_foundation_criteria_get_no_scenario_and_are_recorded_as_not_runtime(tmp_path, monkeypatch):
    from harness import acceptance_gen as ag
    from harness import acceptance_node as an

    _write_spec(tmp_path)
    _store(tmp_path, [
        {"title": "Persist records in a relational database", "story_key": "STORY-001",
         "feature": "FEAT-001", "acceptance_criteria": ["Records are stored"]},
        {"title": "Create a record", "story_key": "STORY-003", "feature": "FEAT-003",
         "acceptance_criteria": ["A record is created"]}])
    seen: list[str] = []

    def fake_context(workspace, sk, **kw):
        seen.append(sk)
        return ag.StoryAcceptanceContext(
            story_key=sk, title=sk, description="",
            acceptance_criteria=[{"ac_key": f"{sk}.AC-1", "text": "t"}])

    monkeypatch.setattr(ag, "gather_story_acceptance_context", fake_context)
    scenarios, not_runtime, _declared, _budget = asyncio.run(an._generate_batch_scenarios(
        str(tmp_path), ["STORY-001", "STORY-003"], {"scenario_source": "fallback"},
        gateway=None, budget=5.0, db_isolated=True, clock_available=True, auth=None,
        already_passed=set()))
    assert not_runtime == {"STORY-001.AC-1": layering.FOUNDATION_COVERED}
    assert {s.verifies for s in scenarios} == {"STORY-003.AC-1"}
    assert seen == ["STORY-001", "STORY-003"]


def test_the_scenario_prompt_carries_the_layer_note():
    from harness import acceptance_gen as ag

    ctx = ag.StoryAcceptanceContext(
        story_key="STORY-003", title="Create", description="",
        layer_note=layering.acceptance_note("interface"))
    assert "## Layer\nLAYER: interface." in ag.build_user_prompt(ctx, max_scenarios=3)
    bare = ag.StoryAcceptanceContext(story_key="STORY-003", title="Create", description="")
    assert "## Layer" not in ag.build_user_prompt(bare, max_scenarios=3)


def test_the_screen_floor_follows_the_layer(tmp_path, monkeypatch):
    from harness import screen_criteria as sc

    _write_spec(tmp_path)
    (tmp_path / "client/src/components").mkdir(parents=True)
    (tmp_path / "client/src/components/A.tsx").write_text("export const A = () => null\n")
    _store(tmp_path, [
        {"title": "Persist records", "story_key": "STORY-001", "feature": "FEAT-001",
         "acceptance_criteria": ["The dashboard shows the stored records"]},
        {"title": "Create a record", "story_key": "STORY-003", "feature": "FEAT-003",
         "acceptance_criteria": ["The page displays the new record"]},
        {"title": "Show the records", "story_key": "STORY-005", "feature": "FEAT-004",
         "acceptance_criteria": ["Records are listed"]}])
    monkeypatch.setattr(sc, "app_has_screens", lambda *a, **k: True)
    screen = sc.sync_checks(str(tmp_path), declared={"STORY-001.AC-1": {"screen"}})
    # Words that name a screen do not make a foundation or interface criterion a
    # screen one; every criterion of an experience story is.
    assert screen == {"STORY-005.AC-1"}


def test_an_application_without_screens_has_no_screen_criteria_whatever_the_layer(tmp_path, monkeypatch):
    from harness import screen_criteria as sc

    _write_spec(tmp_path)
    _store(tmp_path, [{"title": "Show the records", "story_key": "STORY-005", "feature": "FEAT-004",
                       "acceptance_criteria": ["Records are listed"]}])
    monkeypatch.setattr(sc, "app_has_screens", lambda *a, **k: False)
    assert sc.sync_checks(str(tmp_path)) == set()


# ---------------------------------------------------------------------------
# The review itself
# ---------------------------------------------------------------------------


def test_the_review_hands_the_layering_findings_to_the_rewrite_and_lets_epics_move(tmp_path):
    from tests.test_spec_drop_detection import _run, _Sequence

    flawed = _doc(uses=False)
    fixed = _doc(uses=True).replace("EPIC-002 — Records tracker", "EPIC-009 — Birthdays")
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text(flawed)
    gw = _Sequence(json.dumps({"followup_questions": []}), [fixed])
    result = _run(gw, str(spec), "REQUIREMENTS")
    assert result["revised"] is True and spec.read_text().strip() == fixed.strip()
    assert result["layering_gaps"] == []
    from harness.gateway import NodeRole

    prompt = [str(m[-1]["content"]) for role, m in gw.calls if role == NodeRole.PLANNING][0]
    assert "Requirements layering:" in prompt and "no `**Uses:**`" in prompt
    assert "You MAY create the foundation epic" in prompt and "### Layers" in prompt


def test_a_well_layered_document_adds_nothing_to_the_review(tmp_path):
    from tests.test_spec_drop_detection import _run, _Sequence

    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text(_doc())
    gw = _Sequence(json.dumps({"followup_questions": []}), [_doc() + "\n- one more line\n"])
    result = _run(gw, str(spec), "REQUIREMENTS")
    from harness.gateway import NodeRole

    prompt = [str(m[-1]["content"]) for role, m in gw.calls if role == NodeRole.PLANNING][0]
    assert "Requirements layering" not in prompt and "You MAY create the foundation epic" not in prompt
    assert result["layering_gaps"] == []


def test_a_batch_of_foundation_stories_skips_acceptance_and_records_why(tmp_path, monkeypatch):
    from harness import acceptance_node as an

    _write_spec(tmp_path)
    _store(tmp_path, [
        {"title": "Persist records", "story_key": "STORY-001", "feature": "FEAT-001",
         "acceptance_criteria": ["Records are stored", "Rows survive a restart"]},
        {"title": "Logging", "story_key": "STORY-002", "feature": "FEAT-002",
         "acceptance_criteria": ["Lines carry the request id"]}])
    conn = story_state.open_story_db()
    try:
        bid = story_state.start_batch(conn, _app(tmp_path), "s", ["STORY-001", "STORY-002"])
    finally:
        conn.close()

    def boom(*a, **k):
        raise AssertionError("no probe and no generation for a foundation batch")

    monkeypatch.setattr(an, "_check_app_contract", boom)
    monkeypatch.setattr(an, "_generate_batch_scenarios", boom)
    state = {"workspace_path": str(tmp_path), "current_batch_id": bid, "budget_remaining_usd": 5.0,
             "acceptance_config": {"enabled": True, "scenario_source": "fallback"}}
    out = asyncio.run(an._verify_criteria(state))
    assert out["node_state"]["skipped"] is True
    summary = out["node_state"]["acceptance_summary"]
    assert summary["total"] == 3
    conn = story_state.open_story_db()
    try:
        rows = story_state.list_acceptance_deferrals(conn, _app(tmp_path))
    finally:
        conn.close()
    assert {r["ac_key"] for r in rows} == {"STORY-001.AC-1", "STORY-001.AC-2", "STORY-002.AC-1"}
    assert all(r["status"] == "deferred:not-runtime" and "covered by unit tests" in r["detail"]
               for r in rows)


# ---------------------------------------------------------------------------
# Faults found by the independent review
# ---------------------------------------------------------------------------

_PLAIN = ("## Epic: EPIC-001 — Records\n### Feature: FEAT-001 — Records\n"
          "**Parent epic:** EPIC-001\n"
          "#### Story: STORY-001 — Persist records in a relational database\n"
          "**Parent feature:** FEAT-001\n"
          "#### Story: STORY-002 — Show the records\n**Parent feature:** FEAT-001\n")


def test_a_layered_rewrite_of_an_unlayered_document_is_written_even_with_leftovers(monkeypatch, tmp_path):
    # One finding ("no layers") became two small ones: the structure was fixed.
    leftovers = _doc(uses=False, logging=False)
    assert len(layering.divergences(leftovers)) == 2
    path, result, _calls, _ = _passes(monkeypatch, tmp_path, [_PLAIN, leftovers], passes=1)
    assert path.read_text() == leftovers and result["revised"] is True
    assert layering.NO_LAYERS_PREFIX not in " ".join(result["layering_gaps"])


def test_the_standalone_entry_layers_without_a_reviewer(monkeypatch, tmp_path):
    from harness import graph

    path = _write_spec(tmp_path, _doc(uses=False))
    replies = [_doc(uses=True)]

    async def fake(gateway, messages, gate, budget, cfg, *, label, findings_path=None):
        return replies.pop(0), budget - 0.01, None

    monkeypatch.setattr(graph, "_dispatch_rewrite", fake)
    monkeypatch.setattr(graph, "_review_setting", lambda n, d: 2 if n == "spec_layering_rewrite_passes" else d)
    left = asyncio.run(graph.settle_layering(str(path), gateway=None, budget=1.0))
    assert path.read_text() == _doc(uses=True) and left == pytest.approx(0.99)


def test_a_foundation_story_parked_by_the_seal_itself_stops_the_run(tmp_path):
    # A batch that delivered no files is parked by the seal, not before it.
    _layered_workspace(tmp_path, 2)
    planned = _plan(tmp_path)
    out = story_loop.batch_commit_node({
        "workspace_path": str(tmp_path), "session_id": "s",
        "current_batch_id": planned["current_batch_id"], "batch_modified_files": []})
    assert out["node_state"]["blocked_count"] == 2
    assert out["node_state"]["foundation_blocked_keys"] == ["STORY-001", "STORY-002"]
    assert story_loop.route_after_batch_commit(out) == "traceability_node"


def test_the_logging_and_tracing_seam_is_asked_for_only_with_layers():
    from harness import api_contract

    assert "observability" not in api_contract.SEAMS_INSTRUCTION
    assert "X-Request-ID" in api_contract.OBSERVABILITY_INSTRUCTION


def test_a_foundation_batch_size_that_is_not_a_number_is_a_config_error():
    from harness import cli

    assert cli._TYPE_SCHEMA["agile_defaults.foundation_batch_size"] == (int,)


@pytest.mark.parametrize("path, layer", [
    ("server/app/models.py", "foundation"), ("server/app/repositories.py", "foundation"),
    ("server/app/schemas.py", "interface"), ("server/app/services.py", "interface"),
    ("server/app/routes.py", "interface"), ("server/app/api/errors.py", "foundation"),
    ("client/src/hooks/useRecords.ts", "experience"), ("client/src/store/records.ts", "experience"),
    ("src/api/client.ts", "foundation"), ("server/app/main.py", None)])
def test_files_in_flat_and_client_layouts_have_layers(path, layer):
    assert layering.layer_of_path(path) == layer


def test_a_decorated_layer_word_and_a_uses_list_are_read():
    text = _doc().replace("**Layer:** interface", "**Layer:** **Interface**", 1).replace(
        "**Uses:** STORY-003, STORY-004", "**Uses:**\n- STORY-003\n- STORY-004")
    s = layering.parse(text)
    assert {f.key: f.layer for f in s.features}["FEAT-003"] == "interface"
    assert [x.uses for x in s.stories if x.key == "STORY-005"] == [["STORY-003", "STORY-004"]]
    assert layering.divergences(text) == []


def test_logging_is_asked_of_an_interface_whose_contracts_are_only_in_its_steps():
    text = _doc(logging=False).replace("- **Contract:** `POST /api/v1/records → 201`", "").replace(
        "- **Contract:** `GET /api/v1/records/{id} → 200`", "")
    assert any("logging and tracing" in d for d in layering.divergences(text))
    unrelated = _doc(logging=False).replace(
        "Configuration loading", "Configuration loading").replace(
        "Given a thing", "Given a thing that logs", 1)
    assert any("logging and tracing" in d for d in layering.divergences(unrelated))
