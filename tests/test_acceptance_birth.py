"""A scenario that fails at birth as a broken TEST gets one more try.

Generated acceptance scenarios are written by a model that cannot run them.
The triage in ``acceptance_run`` dropped a ``test-bug`` without a retry and
deferred every unrecognised failure shape until a later batch happened to
regenerate it; lumina run 01a226da spent its tail on failures of exactly this
family (a suite whose scenarios disagreed about how to authenticate).

What must hold, and what these tests pin:

* A failure counts as a birth defect only on EVIDENCE IN THE FAILURE. An
  acceptance test is anchored on the spec and the code may simply be behind,
  so an ordinary assertion mismatch is never the test's fault by default.
* A defect is regenerated with the failure shown to the generator, the suite
  is re-run, and the run carries on with the new result.
* It is bounded (rounds, width) and fail-soft: a generator or runner that
  fails changes nothing.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib

import pytest

from harness import acceptance_birth as ab
from harness import acceptance_gen as ag
from harness import acceptance_node as an
from harness import acceptance_run as ar

AUTH = ag.AuthContract("BIRTHDAY_TRACKER_TOKEN", "Authorization", "Bearer ")


def _sc(ac: str, body: str = "resp = client.get('/x')\nassert resp.status_code == 200, resp.text",
        name: str | None = None) -> ag.AcceptanceScenario:
    return ag.AcceptanceScenario(
        ac, name or f"test_{ac.replace('.', '_').replace('-', '_').lower()}",
        ag.ALTITUDE_INTEGRATION, ag.CLASS_BACKEND, body,
    )


def _result(*pairs: tuple[str, str, str]) -> ar.AcceptanceRunResult:
    return ar.AcceptanceRunResult(
        outcomes=[ar.ACOutcome(ac, status, detail=detail) for ac, status, detail in pairs],
    )


def _kinds(result, scenarios, auth=None) -> dict[str, str]:
    return {
        d.ac_key: d.kind
        for d in ab.find_birth_defects(result, scenarios, auth=auth)
    }


S1, S2 = "STORY-001.AC-1", "STORY-001.AC-2"


class TestWhatCountsAsABirthDefect:
    def test_the_classifiers_own_test_bug(self):
        r = _result((S1, ar.STATUS_TEST_BUG, "NameError: name 'uuid' is not defined"))
        assert _kinds(r, [_sc(S1)]) == {S1: ab.KIND_TEST_BUG}

    def test_a_seed_the_schema_rejects(self):
        # The helper's own message names the real columns: proof.
        detail = (
            "RuntimeError: client.seed: table 'birthdays' has no column(s) "
            "nickname. Its real columns are: id, name"
        )
        r = _result((S1, ar.STATUS_DEFERRED_DEP, detail))
        assert _kinds(r, [_sc(S1)]) == {S1: ab.KIND_SEED_SCHEMA}

    @pytest.mark.parametrize("detail", [
        "RuntimeError: client.seed: this test's database has no table 'x'. It has: y()",
        "RuntimeError: client.seed could not insert into 'x': NOT NULL constraint",
    ])
    def test_other_seed_schema_messages(self, detail):
        r = _result((S1, ar.STATUS_ATTRIBUTABLE, detail))
        assert _kinds(r, [_sc(S1)]) == {S1: ab.KIND_SEED_SCHEMA}

    def test_a_seed_that_could_not_isolate_a_database_is_not_the_tests_fault(self):
        # No rewrite of the test gives the harness a database to seed.
        detail = "RuntimeError: client.seed needs a per-test database, and this conftest"
        r = _result((S1, ar.STATUS_DEFERRED_DEP, detail))
        assert _kinds(r, [_sc(S1)]) == {}

    def test_a_method_the_harness_client_does_not_have(self):
        detail = "AttributeError: '_Client' object has no attribute 'freeze_today'"
        r = _result((S1, ar.STATUS_DEFERRED_DEP, detail))
        assert _kinds(r, [_sc(S1)]) == {S1: ab.KIND_FIXTURE_CAPABILITY}

    def test_an_attribute_error_on_anything_else_is_not_evidence(self):
        # The application's own object missing an attribute is the app's.
        r = _result((S1, ar.STATUS_ATTRIBUTABLE,
                     "AttributeError: 'Birthday' object has no attribute 'nick'"))
        assert _kinds(r, [_sc(S1)]) == {}

    def test_an_ordinary_assertion_mismatch_is_left_to_repair(self):
        # THE rule. The spec says 201; the code returns 200; red is correct.
        r = _result((S1, ar.STATUS_ATTRIBUTABLE, "AssertionError: assert 200 == 201"))
        assert _kinds(r, [_sc(S1)], AUTH) == {}

    def test_a_server_error_is_left_to_repair(self):
        r = _result((S1, ar.STATUS_ATTRIBUTABLE, "assert 500 == 200"))
        assert _kinds(r, [_sc(S1)], AUTH) == {}

    def test_a_passed_scenario_is_not_a_defect(self):
        r = _result((S1, ar.STATUS_PASSED, ""))
        assert _kinds(r, [_sc(S1)], AUTH) == {}

    def test_a_deferral_that_is_not_about_the_test_is_left_alone(self):
        r = _result(
            (S1, ar.STATUS_DEFERRED_UI, "'_Client' object has no attribute 'x'"),
            (S2, ar.STATUS_DEFERRED_COLLECTION, "'_Client' object has no attribute 'x'"),
        )
        assert _kinds(r, [_sc(S1), _sc(S2)]) == {}

    def test_an_outcome_with_no_scenario_is_ignored(self):
        r = _result(("STORY-009.AC-1", ar.STATUS_TEST_BUG, "SyntaxError"))
        assert _kinds(r, [_sc(S1)]) == {}


class TestAuthMisuse:
    EXPECTS_401 = (
        "resp = client.get('/x')\n"
        "assert resp.status_code == 401, resp.text"
    )
    DETAIL = "AssertionError: {\"ok\": true}\nassert 200 == 401"

    def _r(self):
        return _result((S1, ar.STATUS_ATTRIBUTABLE, self.DETAIL))

    def test_an_authenticated_client_cannot_see_a_401(self):
        assert _kinds(self._r(), [_sc(S1, self.EXPECTS_401)], AUTH) == {
            S1: ab.KIND_AUTH_MISUSE,
        }

    def test_it_needs_a_discovered_credential(self):
        # Without a contract the client carries none, so a 200 where 401 was
        # expected is the APP lacking authentication — a real defect.
        assert _kinds(self._r(), [_sc(S1, self.EXPECTS_401)], None) == {}

    def test_the_anonymous_client_is_the_right_tool(self):
        body = (
            "resp = client.anonymous().get('/x')\n"
            "assert resp.status_code == 401, resp.text"
        )
        assert _kinds(self._r(), [_sc(S1, body)], AUTH) == {}

    def test_a_scenario_that_supplies_its_own_credential_is_a_different_problem(self):
        body = (
            "resp = client.get('/x', headers={'Authorization': 'Bearer bad'})\n"
            "assert resp.status_code == 401, resp.text"
        )
        assert _kinds(self._r(), [_sc(S1, body)], AUTH) == {}

    def test_a_scenario_that_never_expected_a_rejection_is_not_misuse(self):
        body = "resp = client.get('/x')\nassert resp.status_code == 200, resp.text"
        r = _result((S1, ar.STATUS_ATTRIBUTABLE, "assert 200 == 401"))
        assert _kinds(r, [_sc(S1, body)], AUTH) == {}

    def test_it_needs_a_success_where_a_rejection_was_expected(self):
        # 500 == 401 is a server error, not a fixture the test misused.
        r = _result((S1, ar.STATUS_ATTRIBUTABLE, "assert 500 == 401"))
        assert _kinds(r, [_sc(S1, self.EXPECTS_401)], AUTH) == {}


class TestTheFeedbackNamesTheFailure:
    def test_each_kind_tells_the_generator_what_was_wrong(self):
        r = _result(
            (S1, ar.STATUS_TEST_BUG, "NameError: name 'uuid' is not defined"),
            (S2, ar.STATUS_DEFERRED_DEP, "AttributeError: '_Client' object has no attribute 'login'"),
        )
        by_ac = {d.ac_key: d for d in ab.find_birth_defects(r, [_sc(S1), _sc(S2)])}
        assert "uuid" in by_ac[S1].feedback
        assert "client.login" in by_ac[S2].feedback


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


def _run(coro):
    return asyncio.run(coro)


class _Harness:
    """Fake generator + fake sandbox for ``run_birth_check``."""

    def __init__(self, *, fix: bool = True, replace: dict | None = None):
        self.regen_calls: list[list[str]] = []
        self.rerun_calls: list[list[str]] = []
        self.fix = fix
        self.replace = replace

    async def regenerate(self, defects):
        self.regen_calls.append([d.ac_key for d in defects])
        if self.replace is not None:
            return self.replace
        return {d.ac_key: _sc(d.ac_key, "FIXED") for d in defects}

    def rerun(self, scenarios):
        self.rerun_calls.append([s.verifies for s in scenarios])
        outs = []
        for s in scenarios:
            if "FIXED" in s.body and self.fix:
                outs.append(ar.ACOutcome(s.verifies, ar.STATUS_PASSED))
            else:
                outs.append(ar.ACOutcome(
                    s.verifies, ar.STATUS_TEST_BUG, "NameError: name 'q' is not defined"))
        return ar.AcceptanceRunResult(outcomes=outs)


def _broken(*acs) -> tuple[ar.AcceptanceRunResult, list[ag.AcceptanceScenario]]:
    return (
        _result(*[(a, ar.STATUS_TEST_BUG, "NameError: name 'q' is not defined") for a in acs]),
        [_sc(a) for a in acs],
    )


def _birth(h, result, runnable, **kw):
    base = dict(auth=None, rounds=1, max_criteria=12,
                regenerate=h.regenerate, rerun=h.rerun)
    base.update(kw)
    return _run(ab.run_birth_check(result, runnable, **base))


class TestTheLoop:
    def test_a_defective_scenario_is_regenerated_and_the_suite_re_run(self):
        h = _Harness()
        result, runnable = _broken(S1, S2)
        rep = _birth(h, result, runnable)
        assert h.regen_calls == [[S1, S2]]
        assert len(h.rerun_calls) == 1
        assert {o.status for o in rep.result.outcomes} == {ar.STATUS_PASSED}
        assert sorted(rep.recovered) == [S1, S2] and rep.rounds_run == 1
        assert all("FIXED" in s.body for s in rep.runnable)

    def test_a_scenario_with_no_defect_is_untouched(self):
        h = _Harness()
        result = _result(
            (S1, ar.STATUS_TEST_BUG, "NameError: name 'q' is not defined"),
            (S2, ar.STATUS_PASSED, ""),
        )
        runnable = [_sc(S1), _sc(S2, "ORIGINAL")]
        rep = _birth(h, result, runnable)
        assert h.regen_calls == [[S1]]
        assert [s.body for s in rep.runnable if s.verifies == S2] == ["ORIGINAL"]

    def test_a_clean_run_costs_nothing(self):
        h = _Harness()
        result = _result((S1, ar.STATUS_PASSED, ""),
                         (S2, ar.STATUS_ATTRIBUTABLE, "assert 200 == 201"))
        rep = _birth(h, result, [_sc(S1), _sc(S2)])
        assert h.regen_calls == [] and h.rerun_calls == []
        assert rep.result is result and rep.defects == []

    def test_zero_rounds_is_off(self):
        h = _Harness()
        result, runnable = _broken(S1)
        rep = _birth(h, result, runnable, rounds=0)
        assert h.regen_calls == [] and rep.result is result

    def test_a_criterion_is_regenerated_once_however_many_rounds(self):
        # The new scenario is still broken: a second regeneration of the same
        # criterion would be the loop the rest of this harness spent months on.
        h = _Harness(fix=False)
        result, runnable = _broken(S1)
        rep = _birth(h, result, runnable, rounds=3)
        assert h.regen_calls == [[S1]]
        assert rep.recovered == []

    def test_the_width_is_bounded_and_the_rest_reported(self):
        h = _Harness()
        acs = [f"STORY-001.AC-{i}" for i in range(1, 6)]
        result, runnable = _broken(*acs)
        rep = _birth(h, result, runnable, max_criteria=2)
        assert h.regen_calls == [acs[:2]]
        assert rep.skipped == acs[2:]

    def test_nothing_usable_from_the_generator_changes_nothing(self):
        h = _Harness(replace={})
        result, runnable = _broken(S1)
        rep = _birth(h, result, runnable)
        assert h.rerun_calls == []
        assert rep.result is result and rep.regenerated == []

    def test_a_generator_that_raises_changes_nothing(self):
        async def boom(defects):
            raise RuntimeError("gateway down")

        h = _Harness()
        result, runnable = _broken(S1)
        rep = _birth(h, result, runnable, regenerate=boom)
        assert rep.result is result and h.rerun_calls == []

    def test_a_suite_that_cannot_be_written_changes_nothing(self):
        h = _Harness()
        result, runnable = _broken(S1)
        rep = _birth(h, result, runnable, rerun=lambda s: None)
        assert rep.result is result
        assert [s.body for s in rep.runnable] == [s.body for s in runnable]

    def test_a_rerun_that_raises_changes_nothing(self):
        def boom(s):
            raise RuntimeError("sandbox down")

        h = _Harness()
        result, runnable = _broken(S1)
        rep = _birth(h, result, runnable, rerun=boom)
        assert rep.result is result

    @pytest.mark.parametrize(("raw", "want"), [
        (-1, 0), (0, 0), (2, 2), (9, 3), ("x", 1), (None, 1),
    ])
    def test_rounds_is_clamped(self, raw, want):
        assert ab.clamp_birth_rounds(raw) == want

    @pytest.mark.parametrize(("raw", "want"), [
        (-1, 1), (0, 1), (5, 5), (999, 200), ("x", 12), (None, 12),
    ])
    def test_width_is_clamped(self, raw, want):
        assert ab.clamp_birth_max_criteria(raw) == want


# ---------------------------------------------------------------------------
# The node's regeneration
# ---------------------------------------------------------------------------


class TestRegeneratingInTheNode:
    def _ctx(self, story, keys):
        return ag.StoryAcceptanceContext(
            story_key=story, title="t", description="",
            acceptance_criteria=[{"ac_key": k, "text": "x"} for k in keys],
        )

    def _install(self, monkeypatch, *, returns):
        seen = {"ctx": [], "kw": []}

        def _gather(workspace, story, **kw):
            seen["suite_dir"] = kw.get("suite_dir")
            return self._ctx(story, [f"{story}.AC-1", f"{story}.AC-2", f"{story}.AC-3"])

        async def _generate(ctx, **kw):
            seen["ctx"].append([a["ac_key"] for a in ctx.acceptance_criteria])
            seen["kw"].append(kw)
            return ag.AcceptanceGenResult(
                story_key=ctx.story_key,
                scenarios=[_sc(a["ac_key"], "FIXED") for a in ctx.acceptance_criteria]
                if returns else [],
                budget_remaining_usd=kw["budget_remaining_usd"] - 0.25,
            )

        monkeypatch.setattr(ag, "gather_story_acceptance_context", _gather)
        monkeypatch.setattr(ag, "generate_acceptance_scenarios", _generate)
        return seen

    def _defects(self, *acs):
        return [ab.BirthDefect(a, ab.KIND_TEST_BUG, "e", f"fb {a}") for a in acs]

    def test_only_the_defective_criteria_are_asked_for(self, monkeypatch, tmp_path):
        seen = self._install(monkeypatch, returns=True)
        repl, left = _run(an._regenerate_birth_defects(
            str(tmp_path), self._defects("STORY-001.AC-2"), {}, gateway=object(),
            budget=5.0, db_isolated=True, clock_available=False, auth=AUTH,
            suite_dir=str(tmp_path / "tests" / "acceptance"),
        ))
        assert seen["ctx"] == [["STORY-001.AC-2"]]
        assert list(repl) == ["STORY-001.AC-2"]
        assert left == pytest.approx(4.75)

    def test_the_evidence_is_recorded_for_the_generator_to_see(self, monkeypatch, tmp_path):
        self._install(monkeypatch, returns=True)
        suite = tmp_path / "tests" / "acceptance"
        _run(an._regenerate_birth_defects(
            str(tmp_path), self._defects("STORY-001.AC-2"), {}, gateway=object(),
            budget=5.0, db_isolated=True, clock_available=False, auth=None,
            suite_dir=str(suite),
        ))
        notes = ag.load_scenario_feedback(str(suite))
        assert notes["STORY-001.AC-2"] == ["fb STORY-001.AC-2"]

    def test_the_prompt_contract_is_the_same_as_first_generation(self, monkeypatch, tmp_path):
        seen = self._install(monkeypatch, returns=True)
        _run(an._regenerate_birth_defects(
            str(tmp_path), self._defects("STORY-001.AC-1"), {}, gateway=object(),
            budget=5.0, db_isolated=True, clock_available=True, auth=AUTH,
            suite_dir=str(tmp_path),
        ))
        kw = seen["kw"][0]
        assert kw["db_isolated"] is True and kw["clock_available"] is True
        assert kw["auth"] == AUTH

    def test_one_dispatch_per_story(self, monkeypatch, tmp_path):
        seen = self._install(monkeypatch, returns=True)
        _run(an._regenerate_birth_defects(
            str(tmp_path),
            self._defects("STORY-001.AC-1", "STORY-001.AC-2", "STORY-002.AC-1"),
            {}, gateway=object(), budget=5.0, db_isolated=False,
            clock_available=False, auth=None, suite_dir=str(tmp_path),
        ))
        assert sorted(map(tuple, seen["ctx"])) == [
            ("STORY-001.AC-1", "STORY-001.AC-2"), ("STORY-002.AC-1",),
        ]

    def test_nothing_from_the_generator_is_no_replacement(self, monkeypatch, tmp_path):
        self._install(monkeypatch, returns=False)
        repl, left = _run(an._regenerate_birth_defects(
            str(tmp_path), self._defects("STORY-001.AC-1"), {}, gateway=object(),
            budget=5.0, db_isolated=False, clock_available=False, auth=None,
            suite_dir=str(tmp_path),
        ))
        assert repl == {}

    def test_a_ui_only_reclassification_keeps_the_original_scenario(self, monkeypatch, tmp_path):
        # A regenerated criterion the generator now calls ui-only has no
        # integration scenario; it is simply absent from the replacements.
        self._install(monkeypatch, returns=False)

        async def _generate(ctx, **kw):
            return ag.AcceptanceGenResult(
                story_key=ctx.story_key, budget_remaining_usd=kw["budget_remaining_usd"],
                scenarios=[ag.AcceptanceScenario(
                    "STORY-001.AC-1", "x", ag.ALTITUDE_E2E, ag.CLASS_UI,
                    "await expect(page).toBeVisible()")],
            )

        monkeypatch.setattr(ag, "generate_acceptance_scenarios", _generate)
        repl, _ = _run(an._regenerate_birth_defects(
            str(tmp_path), self._defects("STORY-001.AC-1"), {}, gateway=object(),
            budget=5.0, db_isolated=False, clock_available=False, auth=None,
            suite_dir=str(tmp_path),
        ))
        assert repl == {}

    def test_a_failing_story_does_not_cost_the_others(self, monkeypatch, tmp_path):
        self._install(monkeypatch, returns=True)
        real = ag.generate_acceptance_scenarios

        async def _flaky(ctx, **kw):
            if ctx.story_key == "STORY-001":
                raise RuntimeError("provider 500")
            return await real(ctx, **kw)

        monkeypatch.setattr(ag, "generate_acceptance_scenarios", _flaky)
        repl, _ = _run(an._regenerate_birth_defects(
            str(tmp_path), self._defects("STORY-001.AC-1", "STORY-002.AC-1"), {},
            gateway=object(), budget=5.0, db_isolated=False,
            clock_available=False, auth=None, suite_dir=str(tmp_path),
        ))
        assert list(repl) == ["STORY-002.AC-1"]


# ---------------------------------------------------------------------------
# Through the whole node
# ---------------------------------------------------------------------------

APP = "def create_app():\n    return None\n"


@pytest.fixture
def node_ws(tmp_path):
    root = tmp_path / "lumina-birth"
    (root / "server" / "app").mkdir(parents=True)
    (root / "server" / "app" / "main.py").write_text(APP)
    return root


def _seed_story(ws) -> str:
    from harness import story_state

    app = story_state.app_name_for_workspace(str(ws))
    conn = story_state.open_story_db(workspace_path=str(ws))
    try:
        story_state.ensure_feature(conn, app, "f", name="F")
        (key,) = story_state.create_stories(conn, app, [{
            "title": "Create", "feature": "f",
            "acceptance_criteria": ["creates one", "lists it"],
        }])
        return key
    finally:
        conn.close()


def _fake_runner(written, workspace):
    """FIXED bodies pass; anything else fails as a broken test."""
    outs = []
    for path in written:
        text = pathlib.Path(path).read_text()
        for line in text.splitlines():
            if line.startswith("def test_"):
                func = line[4:line.index("(")]
                block = text[text.index(line):]
                nxt = block.find("\n# @verifies", 1)
                block = block if nxt < 0 else block[:nxt]
                ok = "FIXED" in block
                outs.append(ar.TestOutcome(
                    nodeid=f"{os.path.relpath(path, workspace)}::{func}",
                    passed=ok,
                    message="" if ok else "NameError: name 'uuid' is not defined",
                    pytest_status="PASSED" if ok else "FAILED",
                ))
    return outs


class TestThroughTheNode:
    def _state(self, ws, key, **cfg):
        acc = {
            "enabled": True, "scenario_source": "llm",
            "integration_dir": "tests/acceptance", "seed_source": "fallback",
            "max_repair_rounds_per_batch": 2,
        }
        acc.update(cfg)
        return {
            "acceptance_config": acc, "workspace_path": str(ws),
            "current_batch_id": 0, "batch_patched_story_keys": [key],
            "budget_remaining_usd": 5.0, "loop_counter": {}, "node_state": {},
            "sandbox_config": {},
        }

    def _install(self, monkeypatch, key):
        import harness.graph as graph

        calls = {"generate": 0}

        async def _generate(ctx, **kw):
            calls["generate"] += 1
            body = "FIXED" if calls["generate"] > 1 else "broken"
            return ag.AcceptanceGenResult(
                story_key=ctx.story_key, budget_remaining_usd=kw["budget_remaining_usd"],
                scenarios=[
                    _sc(a["ac_key"], f"resp = client.get('/x')\nassert resp.status_code == 200  # {body}")
                    for a in ctx.acceptance_criteria
                ],
            )

        monkeypatch.setattr(graph, "get_gateway", lambda: object())
        monkeypatch.setattr(ag, "generate_acceptance_scenarios", _generate)
        monkeypatch.setattr(an, "_make_sandbox_runner", lambda state, d: _fake_runner)
        return calls

    def test_a_broken_scenario_is_regenerated_inside_the_pass(self, monkeypatch, node_ws):
        key = _seed_story(node_ws)
        calls = self._install(monkeypatch, key)
        out = _run(an.acceptance_node(self._state(node_ws, key)))
        summary = out["node_state"]["acceptance_summary"]
        # Two criteria, both broken at birth, both fixed by one regeneration
        # and re-run inside the same pass — no repair round, no deferral.
        assert summary["counts"].get("passed") == 2, summary
        assert summary["counts"].get("test-bug") is None
        # One story: the first generation and one regeneration, each a single
        # dispatch (dispatches are per story, not per criterion).
        assert calls["generate"] == 2
        assert out["node_state"].get("acceptance_attributable") is not True

    def test_the_failure_is_recorded_for_later_generations(self, monkeypatch, node_ws):
        key = _seed_story(node_ws)
        self._install(monkeypatch, key)
        _run(an.acceptance_node(self._state(node_ws, key)))
        fb = json.loads(
            (node_ws / "tests" / "acceptance" / ag.SCENARIO_FEEDBACK_FILE).read_text()
        )
        assert f"{key}.AC-1" in fb and "uuid" in fb[f"{key}.AC-1"][0]

    def test_with_the_check_off_the_defect_stands(self, monkeypatch, node_ws):
        key = _seed_story(node_ws)
        calls = self._install(monkeypatch, key)
        out = _run(an.acceptance_node(self._state(node_ws, key, birth_check_rounds=0)))
        summary = out["node_state"]["acceptance_summary"]
        assert summary["counts"].get("test-bug") == 2, summary
        assert calls["generate"] == 1
