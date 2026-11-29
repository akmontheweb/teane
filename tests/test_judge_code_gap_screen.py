"""A confident judge must not divert a production defect into the test ladder.

The escape ladder's rungs are evidence-based — an AST contradiction, a
cross-file proof, an unparseable file. The judge's recommendation is the one
rung that is PROSE: ``_verdict_demands_test_edit`` regex-matches the verdict's
wording for "edit <test file>", and the only corroboration is
``_file_in_failing_set``, which asks whether that file is still failing. That
is a staleness check, not a correctness one.

So a confidently-worded verdict could route a real code gap to the
test-author ladder, whose only tool is rewriting a test that was already
right. lumina run 11 died of exactly this. Both terminal blockers were
production defects the judge reported as test edits:

  * ``STORY-008.AC-2`` — ``AssertionError: {"detail":"Method Not Allowed"}``.
    The PATCH endpoint did not exist; that body is Starlette's own 405.
  * ``STORY-006.AC-3`` — asserted 404 for another owner's record and got 200
    with the record. An authorization hole: the handler's docstring promised
    owner scoping the code never implemented.

Regeneration rewrote both tests, correctly, from their criteria — so they kept
demanding the right behaviour, kept failing, and charged ``unsatisfiable_test``
until the class cap terminated the run at 4/16 with $7 of $10 unspent. Repair,
the one component that could have closed either gap, was diverted away from
them every round.

Two halves here: the screen that refuses the diversion
(:class:`TestTheScreen`), and the judge-prompt clauses that stop the verdict
being produced in the first place (:class:`TestTheJudgeIsWarned`).
"""

from __future__ import annotations


import harness.graph as g

TEST_FILE = "tests/acceptance/test_story_008_acceptance.py"


class TestTheJudgeIsWarned:
    """Prevention: the verdict should not be produced in the first place.

    The prompt already states that a list-order difference is not evidence a
    test is wrong — the same house pattern of naming the shapes that do not
    convict a test. Run 11's two shapes were missing from it.
    """

    def _prompt(self) -> str:
        return g._build_repair_reflection_prompt(
            prior_diagnostics_count=3,
            current_diagnostics_count=3,
            resolved_fingerprints=[],
            persisted_fingerprints=["f1"],
            new_fingerprints=[],
            top_persisted_diagnostics=[{
                "file": TEST_FILE, "line": 56,
                "message": 'AssertionError: {"detail":"Method Not Allowed"}',
                "error_code": "PYTEST_ASSERT",
            }],
        )

    def test_the_framework_default_body_clause_is_present(self):
        p = self._prompt()
        assert "FRAMEWORK DEFAULT ERROR BODY IS NOT EVIDENCE" in p
        assert "Method Not Allowed" in p
        assert "endpoint does not exist yet" in p

    def test_the_success_versus_rejection_clause_is_present(self):
        p = self._prompt()
        assert "SUCCEEDING WHERE THE TEST EXPECTED A " in p
        assert "ownership or permission scoping" in p

    def test_both_clauses_tell_it_to_name_an_impl_module(self):
        """The hint's whole mechanism is ``impl_file``; a warning that does
        not redirect leaves the judge with nowhere to go."""
        p = self._prompt()
        at = p.index("FRAMEWORK DEFAULT ERROR BODY")
        window = p[at:at + 1800]
        assert "impl_file" in window or "Name the module" in window

    def test_the_existing_list_order_clause_still_stands(self):
        """Guards against clobbering the sibling rule these were modelled on."""
        p = self._prompt()
        assert "DIFFERENCE IN LIST ORDER" in p
