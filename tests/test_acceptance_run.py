"""Tests for the ADR-0006 Phase-1 acceptance-run engine (triage + orchestration).

Pure — the sandbox runner is a fake callable.
"""

from __future__ import annotations

from harness.acceptance_gen import AcceptanceScenario
import pytest

from harness import acceptance_run as ar
from harness.acceptance_run import (
    STATUS_ATTRIBUTABLE,
    STATUS_DEFERRED_DEP,
    STATUS_PASSED,
    STATUS_TEST_BUG,
    TestOutcome,
)


def _int_scen(ac: str, name: str) -> AcceptanceScenario:
    return AcceptanceScenario(ac, name, "    assert client.get('/').status_code == 200")


# ---------------------------------------------------------------------------
# classify_acceptance_failure
# ---------------------------------------------------------------------------


class TestClassify:
    def test_assertion_is_attributable(self):
        assert ar.classify_acceptance_failure(
            "E   AssertionError: assert 500 == 201") == STATUS_ATTRIBUTABLE

    def test_server_error_is_attributable(self):
        assert ar.classify_acceptance_failure("got 500 Internal Server Error") == STATUS_ATTRIBUTABLE

    def test_import_error_is_dependency_blocked(self):
        assert ar.classify_acceptance_failure(
            "ModuleNotFoundError: No module named 'app.reports'") == STATUS_DEFERRED_DEP

    def test_404_is_dependency_blocked(self):
        assert ar.classify_acceptance_failure(
            "assert response.status_code == 200\nE assert 404 == 200", route_missing=True) == STATUS_DEFERRED_DEP

    def test_missing_client_fixture_is_dependency_blocked(self):
        assert ar.classify_acceptance_failure("fixture 'client' not found") == STATUS_DEFERRED_DEP

    def test_undefined_name_is_test_bug(self):
        assert ar.classify_acceptance_failure("NameError: name 'foo' is not defined") == STATUS_TEST_BUG

    def test_unknown_defaults_to_deferred(self):
        assert ar.classify_acceptance_failure("something weird happened") == STATUS_DEFERRED_DEP

    def test_empty_defaults_to_deferred(self):
        assert ar.classify_acceptance_failure("") == STATUS_DEFERRED_DEP

    # Messages below are verbatim pytest 9.1 E-lines (-rA --tb=short), as
    # _extract_failure_messages joins them.

    def test_bare_assert_is_attributable(self):
        # pytest omits "AssertionError: " when no where-clause follows — a wrong
        # days_left must still reach repair, not be deferred as unknown.
        assert ar.classify_acceptance_failure("assert 1 == 0") == STATUS_ATTRIBUTABLE

    def test_bare_assert_on_404_stays_dependency_blocked(self):
        msg = "assert 404 == 201 +  where 404 = <Response [404 Not Found]>.status_code"
        assert ar.classify_acceptance_failure(msg, route_missing=True) == STATUS_DEFERRED_DEP

    def test_indexing_an_envelope_as_a_list_is_test_bug(self):
        # lumina run 11: body[0]['first_name'] against {"birthdays": [...], ...}
        assert ar.classify_acceptance_failure("KeyError: 0") == STATUS_TEST_BUG

    def test_iterating_an_envelope_as_a_list_is_test_bug(self):
        msg = "TypeError: string indices must be integers, not 'str'"
        assert ar.classify_acceptance_failure(msg) == STATUS_TEST_BUG

    def test_len_of_an_envelope_is_test_bug_not_attributable(self):
        msg = ("AssertionError: assert 4 == 1 +  where 4 = len({'birthdays': "
               "[{'first_name': 'Alice', 'days_left': 1}], 'total': 1, 'limit': 50, 'offset': 0})")
        assert ar.classify_acceptance_failure(msg) == STATUS_TEST_BUG

    def test_len_of_a_list_stays_attributable(self):
        msg = "AssertionError: assert 2 == 1 +  where 2 = len([{'first_name': 'Alice'}, {'first_name': 'Bob'}])"
        assert ar.classify_acceptance_failure(msg) == STATUS_ATTRIBUTABLE

    def test_a_field_the_response_lacks_is_the_apps_fault(self):
        # A missing field was filed as "a prerequisite is not built yet", so
        # nobody was ever asked to add it.
        assert ar.classify_acceptance_failure("KeyError: 'items'") == STATUS_ATTRIBUTABLE

    def test_an_attribute_the_response_object_lacks_is_the_tests_fault(self):
        assert ar.classify_acceptance_failure(
            "AttributeError: 'Response' object has no attribute 'data'") == STATUS_TEST_BUG

    def test_a_404_from_a_route_that_exists_is_the_apps_answer(self):
        msg = "assert 404 == 200 +  where 404 = <Response [404 Not Found]>.status_code"
        assert ar.classify_acceptance_failure(msg, route_missing=False) == STATUS_ATTRIBUTABLE

    def test_success_where_a_404_was_due_waits_for_nothing(self):
        msg = "AssertionError: assert 200 == 404 +  where 200 = <Response [200 OK]>.status_code"
        assert ar.classify_acceptance_failure(msg) == STATUS_ATTRIBUTABLE

    def test_dep_wins_over_assertion_when_both_present(self):
        # A 404 assertion must NOT be mistaken for an attributable code defect.
        msg = "AssertionError: assert 404 == 201"
        assert ar.classify_acceptance_failure(msg, route_missing=True) == STATUS_DEFERRED_DEP

    @pytest.mark.parametrize("msg", [
        "KeyError: 'id'", "KeyError: 0", "StopIteration",
        "AssertionError: assert False +  where False = <Response [404 Not Found]>.is_success",
        "AssertionError: assert {404} == {201}",
        "TypeError: string indices must be integers, not 'str'",
    ])
    def test_reading_the_404_of_a_missing_route_waits_for_the_route(self, msg):
        assert ar.classify_acceptance_failure(msg, route_missing=True) == STATUS_DEFERRED_DEP
        assert ar.classify_acceptance_failure(msg) != STATUS_DEFERRED_DEP

    def test_a_wrong_value_waits_for_nothing(self):
        assert ar.classify_acceptance_failure(
            "assert 1 == 2", route_missing=True) == STATUS_ATTRIBUTABLE


# ---------------------------------------------------------------------------
# select_runnable
# ---------------------------------------------------------------------------


class TestSelectRunnable:
    def test_excludes_already_passed(self):
        scen = [
            _int_scen("STORY-1.AC-1", "test_a"),
            _int_scen("STORY-1.AC-2", "test_b"),
        ]
        runnable = ar.select_runnable(scen, already_passed={"STORY-1.AC-1"})
        assert [s.verifies for s in runnable] == ["STORY-1.AC-2"]


# ---------------------------------------------------------------------------
# run_acceptance
# ---------------------------------------------------------------------------


def _runner(outcomes):
    def _r(paths, workspace):
        return outcomes
    return _r


class TestHoldForScreen:
    def test_an_api_pass_on_a_screen_criterion_is_not_reported_verified(self):
        result = ar.AcceptanceRunResult(outcomes=[
            ar.ACOutcome("STORY-1.AC-1", STATUS_PASSED),
            ar.ACOutcome("STORY-1.AC-2", STATUS_PASSED),
        ])

        held = ar.hold_for_screen(result, {"STORY-1.AC-2"})

        summary = ar.summarize(held)
        assert summary["passed_acs"] == ["STORY-1.AC-1"]
        assert summary["deferred_acs"] == [
            ("STORY-1.AC-2", ar.STATUS_DEFERRED_SCREEN),
        ]
        # The raw result still drives recording and quarantine removal.
        assert [o.status for o in result.outcomes] == [STATUS_PASSED] * 2

    def test_a_failure_is_reported_as_the_failure_it_is(self):
        result = ar.AcceptanceRunResult(outcomes=[
            ar.ACOutcome("STORY-1.AC-1", STATUS_ATTRIBUTABLE, "assert 1 == 2"),
        ])
        held = ar.hold_for_screen(result, {"STORY-1.AC-1"})
        assert held.outcomes[0].status == STATUS_ATTRIBUTABLE


class TestRunAcceptance:
    def test_pass_and_fail_mapping(self):
        scen = [_int_scen("STORY-1.AC-1", "test_add"), _int_scen("STORY-1.AC-2", "test_edit")]
        outcomes = [
            TestOutcome("tests/acceptance/test_s1.py::test_add", True),
            TestOutcome("tests/acceptance/test_s1.py::test_edit", False, "AssertionError: assert 500 == 200"),
        ]
        res = ar.run_acceptance(scen, ["tests/acceptance/test_s1.py"], "/ws",
                                runner=_runner(outcomes), story_keys=["STORY-1"])
        assert {o.ac_key: o.status for o in res.outcomes} == {
            "STORY-1.AC-1": STATUS_PASSED,
            "STORY-1.AC-2": STATUS_ATTRIBUTABLE,
        }
        assert res.has_attributable()

    def test_nodeid_with_parametrization_suffix_maps(self):
        scen = [_int_scen("STORY-1.AC-1", "test_add")]
        outcomes = [TestOutcome("f.py::test_add[case1]", True)]
        res = ar.run_acceptance(scen, ["f.py"], "/ws", runner=_runner(outcomes))
        assert res.passed()[0].ac_key == "STORY-1.AC-1"

    def test_uncollected_test_is_deferred(self):
        scen = [_int_scen("STORY-1.AC-1", "test_add")]
        res = ar.run_acceptance(scen, ["f.py"], "/ws", runner=_runner([]))
        assert res.outcomes[0].status == STATUS_DEFERRED_DEP
        assert "not collected" in res.outcomes[0].detail

    def test_runner_crash_defers_whole_batch(self):
        scen = [_int_scen("STORY-1.AC-1", "test_add")]

        def _boom(paths, ws):
            raise RuntimeError("sandbox exploded")

        res = ar.run_acceptance(scen, ["f.py"], "/ws", runner=_boom)
        assert all(o.status == STATUS_DEFERRED_DEP for o in res.outcomes)
        assert res.has_attributable() is False

    def test_collection_error_signal_defers_as_collection_error(self):
        # Fix B3: a runner that could not run the suite at all raises the
        # typed signal → every AC is recorded as deferred:collection-error
        # (its own honest bucket), NOT the misleading blocked-by-dependency.
        scen = [
            _int_scen("STORY-1.AC-1", "test_add"),
            _int_scen("STORY-1.AC-2", "test_edit"),
        ]

        def _collect_err(paths, ws):
            raise ar.AcceptanceCollectionError("ModuleNotFoundError: fastapi")

        res = ar.run_acceptance(scen, ["f.py"], "/ws", runner=_collect_err,
                                story_keys=["STORY-1"])
        assert {o.status for o in res.outcomes} == {
            ar.STATUS_DEFERRED_COLLECTION,
        }
        # Distinct from blocked-by-dependency, still a deferral (never a
        # hard failure), and the cause is preserved in the detail.
        assert res.outcomes[0].status != STATUS_DEFERRED_DEP
        assert all(o.is_deferred for o in res.outcomes)
        assert not res.has_attributable()
        assert "fastapi" in res.outcomes[0].detail

    def test_collection_error_status_is_a_deferral(self):
        # The new status must live in the deferred family so it never
        # manufactures a hard failure that stalls a headless run.
        o = ar.ACOutcome("STORY-1.AC-1", ar.STATUS_DEFERRED_COLLECTION)
        assert o.is_deferred is True

    def test_nothing_runnable_returns_not_ran(self):
        res = ar.run_acceptance([], [], "/ws", runner=_runner([]))
        assert res.ran is False
        assert res.outcomes == []

    def test_dependency_blocked_does_not_flag_attributable(self):
        scen = [_int_scen("STORY-1.AC-1", "test_add")]
        outcomes = [TestOutcome("f.py::test_add", False, "ModuleNotFoundError: no module named 'x'")]
        res = ar.run_acceptance(scen, ["f.py"], "/ws", runner=_runner(outcomes))
        assert res.outcomes[0].status == STATUS_DEFERRED_DEP
        assert res.has_attributable() is False


class TestParsePytestOutcomes:
    def test_parses_passed_and_failed_with_messages(self):
        out = """
============================= short test summary info ==============================
PASSED tests/acceptance/test_s1.py::test_add
FAILED tests/acceptance/test_s1.py::test_edit - AssertionError: assert 500 == 201
ERROR tests/acceptance/test_s1.py::test_del - fixture 'client' not found
======================== 1 passed, 1 failed, 1 error in 0.3s =======================
"""
        outcomes = ar.parse_pytest_outcomes(out)
        by = {o.nodeid.rsplit("::", 1)[-1]: o for o in outcomes}
        assert by["test_add"].passed is True
        assert by["test_edit"].passed is False
        assert "AssertionError" in by["test_edit"].message
        assert by["test_del"].passed is False
        assert "fixture 'client' not found" in by["test_del"].message

    def test_end_to_end_parse_then_run(self):
        scen = [_int_scen("STORY-1.AC-1", "test_add"), _int_scen("STORY-1.AC-2", "test_edit")]
        raw = (
            "PASSED tests/acceptance/test_s1.py::test_add\n"
            "FAILED tests/acceptance/test_s1.py::test_edit - AssertionError: assert 500 == 201\n"
        )
        outcomes = ar.parse_pytest_outcomes(raw)
        res = ar.run_acceptance(scen, ["tests/acceptance/test_s1.py"], "/ws",
                                runner=lambda p, w: outcomes)
        statuses = {o.ac_key: o.status for o in res.outcomes}
        assert statuses["STORY-1.AC-1"] == STATUS_PASSED
        assert statuses["STORY-1.AC-2"] == STATUS_ATTRIBUTABLE

    def test_xfail_does_not_count_as_passed(self):
        """Reverses the original ADR-0006 reading, which was that an xfail is
        "expected-fail, not a real failure" — true, and not the same thing as
        a pass. A PASSED outcome calls ``link_test_to_ac(provenance="build")``
        and clears the criterion's deferral, so counting an xfail as a pass
        recorded an unverified criterion as verified by a test that did not
        hold. It is carried as its own status instead: not a pass, not this
        batch's failure.
        """
        outcomes = ar.parse_pytest_outcomes("XFAIL f.py::test_known_gap")
        assert outcomes[0].passed is False
        assert outcomes[0].pytest_status == "XFAIL"

    def test_xpass_counts_as_passed(self):
        """The test ran and passed, so the criterion holds — and a quarantine
        that outlived its cause must clear rather than linger. This used to
        fall through as a failure with no matching fingerprint and land on
        ``deferred:blocked-by-dependency``: a genuine pass filed as blocked.
        """
        outcomes = ar.parse_pytest_outcomes("XPASS f.py::test_fixed_since")
        assert outcomes[0].passed is True
        assert outcomes[0].pytest_status == "XPASS"

    def test_a_strict_xpass_is_also_a_pass(self):
        """``strict=True`` markers surface the same event as a FAILED line."""
        outcomes = ar.parse_pytest_outcomes(
            "FAILED f.py::test_fixed_since - [XPASS(strict)] parked earlier"
        )
        assert outcomes[0].passed is True
        assert outcomes[0].pytest_status == "XPASS"

    def test_ignores_non_summary_lines(self):
        assert ar.parse_pytest_outcomes("random text\n=== 0 passed ===") == []

    def test_backfills_message_from_failures_section(self):
        # Summary line has NO "- message" (multi-line assertion); the message must
        # be recovered from the FAILURES block so triage can classify it.
        raw = (
            "=================================== FAILURES ===================================\n"
            "___________________________ test_add_valid_contact ___________________________\n"
            "    def test_add_valid_contact(client):\n"
            ">       assert resp.status_code == 201\n"
            'E       AssertionError: {"detail":"Host port is required"}\n'
            "E       assert 403 == 201\n"
            "=========================== short test summary info ============================\n"
            "FAILED tests/acceptance/test_s.py::test_add_valid_contact\n"
        )
        outcomes = ar.parse_pytest_outcomes(raw)
        assert len(outcomes) == 1
        assert outcomes[0].passed is False
        assert "AssertionError" in outcomes[0].message
        # and it must now triage as attributable, not defaulted-to-deferred
        assert ar.classify_acceptance_failure(outcomes[0].message) == STATUS_ATTRIBUTABLE

    def test_error_at_setup_message_extracted(self):
        raw = (
            "==================================== ERRORS ====================================\n"
            "_________________ ERROR at setup of test_edit_contact _________________\n"
            "E       fixture 'client' not found\n"
            "=========================== short test summary info ============================\n"
            "ERROR tests/acceptance/test_s.py::test_edit_contact\n"
        )
        outcomes = ar.parse_pytest_outcomes(raw)
        assert "fixture 'client' not found" in outcomes[0].message

    def test_collection_error_detected(self):
        assert ar.is_collection_error("ERROR collecting tests/acceptance/test_s1.py") is True
        assert ar.is_collection_error("1 passed in 0.1s") is False


class TestSummarize:
    def test_counts_and_lists(self):
        scen = [_int_scen("STORY-1.AC-1", "test_a"), _int_scen("STORY-1.AC-2", "test_b")]
        outcomes = [
            TestOutcome("f.py::test_a", True),
            TestOutcome("f.py::test_b", False, "AssertionError"),
        ]
        res = ar.run_acceptance(scen, ["f.py"], "/ws", runner=_runner(outcomes))
        s = ar.summarize(res)
        assert s["total"] == 2
        assert s["counts"][STATUS_PASSED] == 1
        assert s["counts"][STATUS_ATTRIBUTABLE] == 1
        assert s["passed_acs"] == ["STORY-1.AC-1"]


def test_a_cut_summary_row_is_read_from_the_full_message():
    raw = (
        "____ test_owners ____\n"
        "E   assert 404 == 200\n"
        "E    +  where 404 = <Response [404 Not Found]>.status_code\n"
        "____ test_chained ____\n"
        "E   ValueError: first\n"
        "E   KeyError: 'id'\n"
        "FAILED tests/acceptance/test_a.py::test_owners - assert 40...\n"
        "FAILED tests/acceptance/test_a.py::test_chained - KeyError: 'id'\n")
    owners, chained = ar.parse_pytest_outcomes(raw)
    assert owners.message.startswith("assert 404 == 200") and "where 404" in owners.message
    assert chained.message == "KeyError: 'id'"


def test_a_criterion_with_two_tests_needs_both():
    scen = [_int_scen("STORY-1.AC-1", "test_a"), _int_scen("STORY-1.AC-1", "test_b")]
    result = ar.run_acceptance(scen, ["x"], "/w", runner=lambda p, w: [
        ar.TestOutcome("t.py::test_a", True, pytest_status="PASSED"),
        ar.TestOutcome("t.py::test_b", False, "assert 1 == 2", "FAILED")])
    assert [(o.ac_key, o.status) for o in result.outcomes] == [
        ("STORY-1.AC-1", STATUS_ATTRIBUTABLE)]
