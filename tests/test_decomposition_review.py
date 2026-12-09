"""Tests for the ADR-0007 decomposition-quality review (Phase 1).

Deterministic tier is pure; the LLM tier uses a fake gateway.
"""

from __future__ import annotations

import json
import os

import pytest

from harness import decomposition_review as dr


def _story(key, title="T", *, deps=None, scope=None, acs=("does a thing",), desc=""):
    return {
        "story_key": key, "title": title, "description": desc,
        "feature_key": "FEAT-001",
        "depends_on": list(deps or []), "scope_files": list(scope or []),
        "acceptance_criteria": list(acs),
    }


# ---------------------------------------------------------------------------
# Deterministic tier
# ---------------------------------------------------------------------------


class TestDeterministic:
    def test_clean_decomposition_no_findings(self):
        stories = [_story("STORY-1"), _story("STORY-2", deps=["STORY-1"])]
        assert dr.deterministic_findings(stories) == []

    def test_dangling_dependency(self):
        f = dr.deterministic_findings([_story("STORY-1", deps=["STORY-9"])])
        assert len(f) == 1
        assert f[0]["dimension"] == "dependency" and f[0]["severity"] == "high"
        assert "STORY-9" in f[0]["problem"]

    def test_circular_dependency(self):
        stories = [
            _story("STORY-1", deps=["STORY-2"]),
            _story("STORY-2", deps=["STORY-1"]),
        ]
        f = dr.deterministic_findings(stories)
        cyc = [x for x in f if "circular" in x["problem"]]
        assert len(cyc) == 1

    def test_zero_ac_story(self):
        f = dr.deterministic_findings([_story("STORY-1", acs=())])
        assert any(x["dimension"] == "ac_quality" and "no acceptance" in x["problem"] for x in f)

    def test_empty_ac(self):
        f = dr.deterministic_findings([_story("STORY-1", acs=("real one", "   "))])
        assert any("empty/blank" in x["problem"] for x in f)

    def test_duplicate_story_same_title_and_scope(self):
        stories = [
            _story("STORY-1", title="Add a contact", scope=["api/contacts.py"]),
            _story("STORY-2", title="Add a contact!", scope=["api/contacts.py"]),
        ]
        f = dr.deterministic_findings(stories)
        dup = [x for x in f if x["dimension"] == "overlap"]
        assert len(dup) == 1 and dup[0]["suggested_action"] == "merge"

    def test_same_title_disjoint_scope_not_duplicate(self):
        stories = [
            _story("STORY-1", title="Setup", scope=["a.py"]),
            _story("STORY-2", title="Setup", scope=["b.py"]),
        ]
        # different scope → not flagged (avoid false positives)
        assert not [x for x in dr.deterministic_findings(stories) if x["dimension"] == "overlap"]

    def test_cycle_detection_no_false_positive_on_dag(self):
        stories = [
            _story("STORY-1"),
            _story("STORY-2", deps=["STORY-1"]),
            _story("STORY-3", deps=["STORY-1", "STORY-2"]),
        ]
        assert not [x for x in dr.deterministic_findings(stories) if "circular" in x["problem"]]


# ---------------------------------------------------------------------------
# LLM tier
# ---------------------------------------------------------------------------


class _Resp:
    def __init__(self, content):
        self.content = content
        self.usage = {}


class _FakeGateway:
    def __init__(self, content="", *, has_model=True, raise_exc=None):
        self._content, self._has, self._raise = content, has_model, raise_exc

    def select_model(self, role):
        return "some:model" if self._has else ""

    #: How the specification check's confirming reading answers a rewrite.
    confirms = True

    async def dispatch(self, *, messages, role, budget_remaining_usd, **kw):
        if self._raise:
            raise self._raise
        if str(messages[-1].get("content", "")).startswith("Decide whether one example"):
            return _Resp(json.dumps({"follows_rules": self.confirms,
                                     "tests_title": True, "working": "w"})), \
                budget_remaining_usd - 0.01
        return _Resp(self._content), budget_remaining_usd - 0.01


@pytest.mark.asyncio
class TestLLMReview:
    async def test_parses_and_filters_findings(self):
        stories = [_story("STORY-1"), _story("STORY-2")]
        payload = json.dumps([
            {"story_key": "STORY-1", "dimension": "right_sizing", "severity": "high",
             "problem": "too big", "suggested_action": "split"},
            {"story_key": "STORY-9", "dimension": "overlap", "severity": "low",
             "problem": "bogus key", "suggested_action": "merge"},  # dropped: unknown key
            {"story_key": "STORY-2", "dimension": "nonsense", "severity": "high",
             "problem": "bad dim", "suggested_action": "split"},  # dropped: bad dimension
        ])
        gw = _FakeGateway(payload)
        findings, budget = await dr.review_decomposition_quality(gw, stories, 1.0)
        assert [f["story_key"] for f in findings] == ["STORY-1"]
        assert findings[0]["source"] == "llm"
        assert budget == pytest.approx(0.99)

    async def test_no_reviewer_model_skips(self):
        gw = _FakeGateway(has_model=False)
        findings, budget = await dr.review_decomposition_quality(gw, [_story("STORY-1")], 1.0)
        assert findings == [] and budget == 1.0

    async def test_non_json_is_fail_open(self):
        gw = _FakeGateway("not json at all")
        findings, _ = await dr.review_decomposition_quality(gw, [_story("STORY-1")], 1.0)
        assert findings == []

    async def test_dispatch_error_is_fail_open(self):
        gw = _FakeGateway(raise_exc=RuntimeError("boom"))
        findings, budget = await dr.review_decomposition_quality(gw, [_story("STORY-1")], 1.0)
        assert findings == [] and budget == 1.0

    async def test_bad_severity_and_action_defaulted(self):
        payload = json.dumps([{"story_key": "STORY-1", "dimension": "ac_quality",
                               "severity": "catastrophic", "problem": "x",
                               "suggested_action": "explode"}])
        findings, _ = await dr.review_decomposition_quality(_FakeGateway(payload), [_story("STORY-1")], 1.0)
        assert findings[0]["severity"] == "medium"  # invalid -> medium
        assert findings[0]["suggested_action"] == "resize"  # invalid -> resize


# ---------------------------------------------------------------------------
# Node guard + doc rendering
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestNode:
    async def test_disabled_is_passthrough(self):
        out = await dr.decomposition_quality_review_node(
            {"decomposition_config": {"quality_review": False}})
        assert out["node_state"]["skipped"] is True
        assert "exit_code" not in out


class TestRouting:
    def test_gap_routes_to_end(self):
        from langgraph.graph import END
        assert dr.route_after_decomposition_quality(
            {"node_state": {"decomposition_quality_gap": True}}) == END

    def test_clean_routes_to_gate(self):
        assert dr.route_after_decomposition_quality({"node_state": {}}) == "human_gatekeeper_node"


class TestDoc:
    def test_renders_table_with_findings(self):
        findings = [dr._finding("STORY-1", "right_sizing", "high", "too big", "split", source="llm")]
        doc = dr.render_review_doc(findings, 3)
        assert "Decomposition Quality Review" in doc
        assert "STORY-1" in doc and "right_sizing" in doc and "split" in doc

    def test_renders_clean(self):
        assert "well-formed" in dr.render_review_doc([], 5)


# ---------------------------------------------------------------------------
# ADR-0004 fan-out vs. the overlap dimension.
#
# The embedder attaches one non-functional policy to every story it
# constrains, tagging each copy ``[NFR:<policy>]``. A reviewer that has not
# internalised that reads the repeated criteria as duplication and
# recommends merging stories ADR-0004 requires to stay separate — two
# harness features contradicting each other with the operator left to
# arbitrate.
#
# lumina-fresh-20260911-1107 produced four of these in one pass:
#   STORY-001 [overlap/high]: STORY-001 and STORY-002 both contain
#   identical NFR-002 security ACs for POST /api/birthdays -> merge
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestNfrFanoutIsNotOverlap:

    async def test_the_lumina_overlap_finding_is_dropped(self):
        stories = [_story("STORY-001"), _story("STORY-002")]
        payload = json.dumps([{
            "story_key": "STORY-001", "dimension": "overlap",
            "severity": "high",
            "problem": (
                "STORY-001 and STORY-002 both contain identical NFR-002 "
                "security ACs for POST /api/birthdays, duplicating the same "
                "behavior across stories."
            ),
            "suggested_action": "merge",
        }])
        findings, _ = await dr.review_decomposition_quality(
            _FakeGateway(payload), stories, 1.0,
        )
        assert findings == []

    async def test_bracket_tag_form_is_dropped(self):
        stories = [_story("STORY-001")]
        payload = json.dumps([{
            "story_key": "STORY-001", "dimension": "overlap",
            "severity": "high",
            "problem": "Shared [NFR:NFR-002] criterion appears in 5 stories.",
            "suggested_action": "merge",
        }])
        findings, _ = await dr.review_decomposition_quality(
            _FakeGateway(payload), stories, 1.0,
        )
        assert findings == []

    async def test_genuine_overlap_still_reported(self):
        """The filter is narrow — an overlap finding that does not rest on
        NFR fan-out must survive, or the dimension becomes useless."""
        stories = [_story("STORY-001"), _story("STORY-002")]
        payload = json.dumps([{
            "story_key": "STORY-001", "dimension": "overlap",
            "severity": "high",
            "problem": "Both stories implement the same delete endpoint.",
            "suggested_action": "merge",
        }])
        findings, _ = await dr.review_decomposition_quality(
            _FakeGateway(payload), stories, 1.0,
        )
        assert len(findings) == 1
        assert findings[0]["dimension"] == "overlap"

    async def test_other_dimensions_are_untouched_by_the_filter(self):
        """An ac_quality finding ABOUT an NFR criterion is legitimate — the
        criterion came from a real NFR story and may genuinely be vague.
        Only the overlap dimension is filtered."""
        stories = [_story("STORY-001")]
        payload = json.dumps([{
            "story_key": "STORY-001", "dimension": "ac_quality",
            "severity": "high",
            "problem": "NFR-002 criterion 'is secure' has no observable outcome.",
            "suggested_action": "rewrite_ac",
        }])
        findings, _ = await dr.review_decomposition_quality(
            _FakeGateway(payload), stories, 1.0,
        )
        assert len(findings) == 1
        assert findings[0]["dimension"] == "ac_quality"


def test_rubric_states_the_nfr_exception():
    """The deterministic filter is a safety net; the rubric is the fix.

    Without this line the reviewer has no way to tell deliberate ADR-0004
    fan-out from planner sloppiness.
    """
    assert "[NFR:<policy>]" in dr._QUALITY_RUBRIC
    assert "NEVER report overlap" in dr._QUALITY_RUBRIC


# ---------------------------------------------------------------------------
# Phase 2 — bounded AC remediation (ADR-0007).
#
# `quality_enforce` is binary: discard every finding, or fail the build with
# exit_code=1 and a "revise the spec by hand" message.
# lumina-fresh-20260911-1107 produced 13 ac_quality/high findings on an
# ordinary spec, so enforcing would have bricked the run at decomposition —
# strictly worse than ignoring them. They were ignored, and the vague
# criteria they named went on to feed test generation.
#
# The safety contract is the point of these tests: rewriting AC text must
# not disturb anything that currently works.
# ---------------------------------------------------------------------------

def _finding_rewrite(story_key: str, sev: str = "high") -> dict:
    return dr._finding(
        story_key, "ac_quality", sev,
        "AC 'Dashboard handles no upcoming birthdays' is not testable.",
        "rewrite_ac", source="llm",
    )


class TestRemediableSelection:
    """AC rewrites at any configured severity qualify. Structural
    recommendations would reshape the decomposition and invalidate story keys
    downstream nodes have already committed to, so they never do.

    This used to require ``high`` as well, which made the selection empty in
    practice: the reviewer prompt gives the model no rubric tying ``high`` to
    a dimension, and it reserves ``high`` for the structural dimensions that
    are excluded here. lumina 01a15308 (2026-10-19) produced 9
    ac_quality/medium rewrite_ac findings and 8 high findings that were all
    structural, so remediation ran and rewrote nothing. See
    ``dr._REMEDIABLE_SEVERITIES_DEFAULT``.
    """

    def test_high_ac_quality_rewrite_qualifies(self):
        assert dr._remediable_findings([_finding_rewrite("STORY-001")])

    def test_medium_ac_quality_rewrite_qualifies(self):
        # The severity the reviewer actually assigns to AC-wording problems.
        assert dr._remediable_findings(
            [_finding_rewrite("STORY-001", sev="medium")]
        )

    def test_medium_can_still_be_excluded_by_config(self):
        assert not dr._remediable_findings(
            [_finding_rewrite("STORY-001", sev="medium")], ("high",)
        )

    def test_low_does_not_qualify_by_default(self):
        assert not dr._remediable_findings(
            [_finding_rewrite("STORY-001", sev="low")]
        )

    @pytest.mark.parametrize("dim,action", [
        ("right_sizing", "split"),
        ("overlap", "merge"),
        ("dependency", "add_dependency"),
        ("balance", "resize"),
        ("ac_quality", "split_ac"),
    ])
    def test_structural_dimensions_are_never_auto_applied(self, dim, action):
        f = dr._finding("STORY-001", dim, "high", "x", action, source="llm")
        assert not dr._remediable_findings([f])


class TestNfrCriteriaAreNeverRewritten:
    """ADR-0004 owns `[NFR:...]` text and fans identical copies across every
    story a policy constrains. Rewriting one copy desynchronises the rest
    and breaks the single-ownership the tag exists to express."""

    def test_tagged_criterion_is_excluded(self):
        assert not dr._ac_is_remediable(
            "[NFR:NFR-002] Input is validated before persistence"
        )

    def test_untagged_criterion_is_included(self):
        assert dr._ac_is_remediable("POST /api/birthdays returns 201")

    def test_tag_must_be_a_prefix_not_a_mention(self):
        """A criterion that merely mentions NFR-002 in passing is ordinary
        text and stays remediable."""
        assert dr._ac_is_remediable("Latency meets the NFR-002 budget")


SPEC = """# Requirements

### Story: STORY-001 — View upcoming birthdays

**Acceptance Criteria:**

```gherkin
Scenario: Dashboard handles no upcoming birthdays
  Given no contacts exist
  When the dashboard loads
  Then it says nothing is coming up

Scenario: Invalid sort parameter
  Given I request sort=unknown
  When the API processes the request
  Then the response returns HTTP 400 with error code "invalid_sort"
```

---
"""

NEW_STEPS = ('Given no contacts exist\nWhen the dashboard loads\n'
             'Then it shows the text "No upcoming birthdays"')


def _seeded(tmp_path, spec=SPEC):
    """A spec and a story DB reconciled from it."""
    from harness import spec_reconciler, story_state
    ws = str(tmp_path / "app")
    os.makedirs(os.path.join(ws, "docs"))
    path = os.path.join(ws, "docs", "SPEC_REQUIREMENTS.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(spec)
    app = story_state.app_name_for_workspace(ws)
    conn = story_state.open_story_db(workspace_path=ws)
    spec_reconciler.reconcile_workspace_from_spec(conn, app, path)
    return ws, app, conn, path


def _acs(conn, app):
    from harness import story_state
    story = story_state.list_stories(conn, app)[0]
    return story_state.list_acceptance_criteria(conn, app, int(story["id"]))


async def _remediate(gateway, ws, app, conn, findings=None):
    return await dr.remediate_acceptance_criteria(
        gateway, conn, app, [{"story_key": "STORY-001"}],
        [_finding_rewrite("STORY-001")] if findings is None else findings,
        1.0, workspace_path=ws,
    )


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _reply(text, key="STORY-001.AC-1"):
    return _FakeGateway(json.dumps([{"ac_key": key, "text": text}]))


@pytest.mark.asyncio
class TestRemediationWritePath:

    async def test_steps_change_in_spec_and_db_and_the_title_stays(self, tmp_path):
        ws, app, conn, path = _seeded(tmp_path)
        before = _acs(conn, app)[0]
        finding = _finding_rewrite("STORY-001")

        n, _ = await _remediate(_reply(NEW_STEPS), ws, app, conn, [finding])

        assert n == 1 and finding["remediated"]
        after = _acs(conn, app)[0]
        assert after["detail"] == NEW_STEPS
        assert (after["text"], after["id"], after["ordinal"]) == (
            before["text"], before["id"], before["ordinal"])
        assert 'Scenario: Dashboard handles no upcoming birthdays\n  Given' in _read(path)
        assert 'Then it shows the text "No upcoming birthdays"' in _read(path)
        conn.close()

    async def test_a_rewrite_survives_the_next_reconcile(self, tmp_path):
        from harness import spec_reconciler, story_state
        ws, app, conn, path = _seeded(tmp_path)
        await _remediate(_reply(NEW_STEPS), ws, app, conn)

        spec_reconciler.reconcile_workspace_from_spec(conn, app, path)

        assert _acs(conn, app)[0]["detail"] == NEW_STEPS
        body = story_state.get_requirement_by_key(conn, app, "STORY-001")["body"]
        assert "No upcoming birthdays" in body
        conn.close()

    async def test_a_vaguer_rewrite_is_refused(self, tmp_path):
        """The lumina case: the spec already said 400 and invalid_sort."""
        ws, app, conn, path = _seeded(tmp_path)
        finding = _finding_rewrite("STORY-001")
        n, _ = await _remediate(
            _reply("Given an invalid sort\nThen an error response is returned",
                   "STORY-001.AC-2"), ws, app, conn, [finding])
        assert n == 0 and not finding.get("remediated")
        assert _read(path) == SPEC
        conn.close()

    async def test_a_one_line_criterion_is_rewritten_in_both(self, tmp_path):
        spec = ("### Story: STORY-001 — View upcoming birthdays\n\n"
                "**Acceptance Criteria:**\n\n- handles an empty list\n\n---\n")
        ws, app, conn, path = _seeded(tmp_path, spec)
        before = _acs(conn, app)[0]

        n, _ = await _remediate(
            _reply("an empty list returns 200 with []"), ws, app, conn)

        after = _acs(conn, app)[0]
        assert n == 1 and after["id"] == before["id"]
        assert after["text"] == "an empty list returns 200 with []"
        assert "- an empty list returns 200 with []\n" in _read(path)
        conn.close()

    async def test_nfr_criterion_is_left_alone(self, tmp_path):
        from harness import story_state
        ws, app, conn, path = _seeded(tmp_path)
        story = story_state.list_stories(conn, app)[0]
        story_state.create_acceptance_criteria(conn, app, int(story["id"]), [{
            "ac_key": "STORY-001.AC-3", "ordinal": 2,
            "text": "[NFR:NFR-002] Input is validated before persistence"}])

        n, _ = await _remediate(
            _reply("rewritten", "STORY-001.AC-3"), ws, app, conn)

        assert n == 0
        assert _acs(conn, app)[2]["text"].startswith("[NFR:NFR-002]")
        conn.close()

    async def test_a_rewrite_may_not_forge_an_nfr_tag(self, tmp_path):
        ws, app, conn, _ = _seeded(tmp_path)
        n, _ = await _remediate(_reply("[NFR:NFR-009] forged"), ws, app, conn)
        assert n == 0
        conn.close()

    async def test_without_a_spec_nothing_is_rewritten(self, tmp_path):
        ws, app, conn, path = _seeded(tmp_path)
        os.remove(path)
        gateway = _reply(NEW_STEPS)
        assert await _remediate(gateway, ws, app, conn) == (0, 1.0)
        conn.close()

    async def test_no_findings_means_no_dispatch(self, tmp_path):
        ws, app, conn, _ = _seeded(tmp_path)
        assert await _remediate(_FakeGateway("[]"), ws, app, conn, []) == (0, 1.0)
        conn.close()

    @pytest.mark.parametrize("content", [
        "I think these look fine actually",
        json.dumps([{"ac_key": "STORY-999.AC-1", "text": "Then x"}]),
        json.dumps([{"ac_key": "STORY-001.AC-1", "text":
                     "Given no contacts exist\nWhen the dashboard loads\n"
                     "Then it says nothing is coming up"}]),
    ])
    async def test_nothing_usable_leaves_the_spec_untouched(self, tmp_path, content):
        ws, app, conn, path = _seeded(tmp_path)
        n, _ = await _remediate(_FakeGateway(content), ws, app, conn)
        assert n == 0 and _read(path) == SPEC
        conn.close()

    async def test_dispatch_failure_is_fail_open(self, tmp_path):
        ws, app, conn, _ = _seeded(tmp_path)
        gw = _FakeGateway("", raise_exc=RuntimeError("upstream 503"))
        assert await _remediate(gw, ws, app, conn) == (0, 1.0)
        conn.close()


class TestReviewerReadsTheWholeCriterion:

    def test_prompt_shows_steps_under_each_title(self, tmp_path):
        _, app, conn, _ = _seeded(tmp_path)
        prompt = dr._build_quality_prompt(
            dr._gather_stories(conn, app), max_stories=60)
        assert "- AC: Invalid sort parameter" in prompt
        assert 'error code "invalid_sort"' in prompt
        conn.close()

    def test_no_criterion_is_cut_off(self):
        story = _story("STORY-1", acs=[f"criterion {i}" for i in range(30)])
        assert "criterion 29" in dr._build_quality_prompt([story], max_stories=60)


@pytest.mark.asyncio
async def test_remediation_preserves_a_real_verification_edge(tmp_path):
    """`test_verifies_ac` rows point at `acceptance_criteria.id`. If a rewrite
    deleted and recreated the row, the edge would cascade away and
    `teane audit` — which gates CI — would report a tested AC as untested."""
    from harness import story_state
    ws, app, conn, _ = _seeded(tmp_path)
    ac = _acs(conn, app)[0]
    assert story_state.link_test_to_ac(
        conn, app, "server/tests/test_dashboard.py", int(ac["id"]),
        test_function_name="test_empty_dashboard",
    )

    n, _ = await _remediate(_reply(NEW_STEPS), ws, app, conn)

    assert n == 1
    assert conn.execute(
        "SELECT COUNT(*) FROM test_verifies_ac WHERE ac_id = ?", (int(ac["id"]),)
    ).fetchone()[0] == 1
    conn.close()


class TestZeroAcFindingIsNotRemediable:
    """`_VALID_ACTIONS` has no "create" member, so the zero-AC check must
    report `rewrite_ac` while its actual remedy is to WRITE criteria that
    do not exist. Remediation then selected it, found nothing to rewrite,
    and dispatched an LLM call that could only no-op — correct outcome,
    accidental mechanism. Now excluded explicitly.
    """

    def test_zero_ac_finding_is_flagged_non_remediable(self):
        findings = dr.deterministic_findings([{
            "story_key": "STORY-NFR-001", "title": "Latency budget",
            "description": "", "feature_key": "nfr",
            "depends_on": [], "scope_files": [], "acceptance_criteria": [],
        }])
        zero = [f for f in findings if "no acceptance criteria" in f["problem"]]
        assert zero and zero[0]["remediable"] is False

    def test_it_is_not_selected_for_remediation(self):
        f = dr._finding(
            "STORY-NFR-001", "ac_quality", "high",
            "story has no acceptance criteria — nothing to test or verify",
            "rewrite_ac", source="deterministic", remediable=False,
        )
        assert dr._remediable_findings([f]) == []

    def test_an_ordinary_rewrite_finding_is_still_selected(self):
        f = dr._finding(
            "STORY-001", "ac_quality", "high", "not testable",
            "rewrite_ac", source="llm",
        )
        assert dr._remediable_findings([f]) == [f]

    def test_findings_default_to_remediable(self):
        """Only the zero-AC case opts out; nothing else should regress."""
        f = dr._finding("S", "ac_quality", "high", "x", "rewrite_ac",
                        source="llm")
        assert f["remediable"] is True


class TestSeverityRubric:
    """The prompt used to offer high|medium|low with no rubric.

    Models consistently reserved "high" for the structural dimensions
    (right_sizing / overlap / dependency) and rated every AC-wording problem
    "medium". That was not a model quirk to work around — it made the
    remediation filter's `ac_quality AND high` an empty intersection, so the
    Phase-2 pass ran and rewrote nothing on lumina 01a15308 and 01a15406
    (9 and 10 eligible findings respectively, all medium).
    """

    def test_prompt_decouples_severity_from_dimension(self):
        prompt = dr._REVIEW_PROMPT if hasattr(dr, "_REVIEW_PROMPT") else ""
        if not prompt:
            import inspect
            prompt = inspect.getsource(dr)
        assert "judge IMPACT, never the dimension" in prompt

    def test_prompt_states_an_ac_quality_finding_can_be_high(self):
        import inspect
        src = inspect.getsource(dr)
        low = src.lower()
        assert "ac_quality finding is high" in low
        # And the inverse, so "high" doesn't just migrate wholesale.
        assert "right_sizing finding is low" in low

    def test_prompt_defines_all_three_severities(self):
        import inspect
        src = inspect.getsource(dr)
        for level in ("- high:", "- medium:", "- low:"):
            assert level in src, level

    def test_rubric_matches_what_the_filter_accepts(self):
        # The guard against this regressing in either direction: the prompt
        # must admit high AND medium for ac_quality, and the filter's default
        # must accept exactly those.
        assert set(dr._REMEDIABLE_SEVERITIES_DEFAULT) == {"high", "medium"}


# ---------------------------------------------------------------------------
# Each finding is fixed with the criteria it names (lumina 01a255c8)
# ---------------------------------------------------------------------------

TWO_STORIES = """# Requirements

## Product decisions

| R1 | A request for a contact that does not exist returns 404. |

### Story: STORY-001 — Delete a contact

**Acceptance Criteria:**

```gherkin
Scenario: Delete a missing contact
  Given no contact with id "6f1c2a9e-0000-4000-8000-000000000000" exists
  When the client sends DELETE /api/contacts/6f1c2a9e-0000-4000-8000-000000000000
  Then the response status is 400

Scenario: Delete confirmation
  Given a contact Alice Wonder
  When the user deletes her
  Then the prompt says Are you sure you want to delete Alice Wonder?
```

---

### Story: STORY-002 — Read a contact

**Acceptance Criteria:**

```gherkin
Scenario: Read a missing contact
  Given no contact with id "6f1c2a9e-0000-4000-8000-000000000000" exists
  When the client sends GET /api/contacts/6f1c2a9e-0000-4000-8000-000000000000
  Then the response status is 404
```

---
"""

FIXED_404 = ('Given no contact with id "6f1c2a9e-0000-4000-8000-000000000000" exists\n'
             "When the client sends DELETE /api/contacts/6f1c2a9e-0000-4000-8000-000000000000\n"
             "Then the response status is 404")
QUOTED = ("Given a contact Alice Wonder\nWhen the user deletes her\n"
          'Then the prompt says "Are you sure you want to delete Alice Wonder?"')


class _RecordingGateway(_FakeGateway):
    def __init__(self, content):
        super().__init__(content)
        self.messages = None

    async def dispatch(self, *, messages, role, budget_remaining_usd, **kw):
        self.messages = messages
        return await super().dispatch(messages=messages, role=role,
                                      budget_remaining_usd=budget_remaining_usd, **kw)


def _conflict_finding(**kw):
    kw.setdefault("conflicts_with", ["STORY-002"])
    return dr._finding(
        "STORY-001", "ac_quality", "high",
        "'Delete a missing contact' expects 400 while STORY-002 expects 404 "
        "for a missing record.", "rewrite_ac", source="llm", **kw)


@pytest.mark.asyncio
class TestRemediationIsScopedToTheFinding:

    async def test_only_the_named_criterion_and_the_cited_story_are_sent(self, tmp_path):
        ws, app, conn, _ = _seeded(tmp_path, TWO_STORIES)
        gateway = _RecordingGateway("[]")
        await _remediate(gateway, ws, app, conn,
                         [_conflict_finding(criteria=["Delete a missing contact"])])

        payload = gateway.messages[1]["content"]
        findings = json.loads(payload.split("# Findings\n", 1)[1])
        assert [c["title"] for c in findings[0]["criteria"]] == ["Delete a missing contact"]
        assert findings[0]["other_stories"][0]["story"].startswith("STORY-002")
        assert "Read a missing contact" in payload
        assert "returns 404" in payload.split("# Findings")[0]  # the shared rules
        conn.close()

    async def test_without_named_criteria_the_title_in_the_problem_decides(self, tmp_path):
        ws, app, conn, _ = _seeded(tmp_path, TWO_STORIES)
        gateway = _RecordingGateway("[]")
        await _remediate(gateway, ws, app, conn, [_conflict_finding()])

        findings = json.loads(gateway.messages[1]["content"].split("# Findings\n", 1)[1])
        assert [c["title"] for c in findings[0]["criteria"]] == ["Delete a missing contact"]
        conn.close()

    async def test_a_conflict_with_another_story_may_correct_the_result(self, tmp_path):
        ws, app, conn, path = _seeded(tmp_path, TWO_STORIES)
        finding = _conflict_finding(criteria=["Delete a missing contact"])
        reply = json.dumps([{"finding": "F1", "ac_key": "STORY-001.AC-1", "text": FIXED_404}])

        n, _ = await _remediate(_FakeGateway(reply), ws, app, conn, [finding])

        assert n == 1 and finding["remediated"]
        assert finding["remediation"] == "rewrote STORY-001.AC-1"
        assert "DELETE /api/contacts/6f1c2a9e-0000-4000-8000-000000000000\n  Then the response status is 404" in _read(path)
        assert _acs(conn, app)[0]["detail"] == FIXED_404
        conn.close()

    async def test_without_a_cited_story_a_result_may_not_change(self, tmp_path):
        ws, app, conn, path = _seeded(tmp_path, TWO_STORIES)
        finding = dr._finding("STORY-001", "ac_quality", "high",
                              "'Delete a missing contact' should return not found.",
                              "rewrite_ac", source="llm")
        reply = json.dumps([{"finding": "F1", "ac_key": "STORY-001.AC-1", "text": FIXED_404}])

        n, _ = await _remediate(_FakeGateway(reply), ws, app, conn, [finding])

        assert n == 0 and not finding.get("remediated")
        assert finding["remediation"].startswith("not addressed: rewrite refused")
        assert _read(path) == TWO_STORIES
        conn.close()

    async def test_a_rewrite_of_a_criterion_the_finding_does_not_name_is_ignored(self, tmp_path):
        ws, app, conn, path = _seeded(tmp_path, TWO_STORIES)
        finding = _conflict_finding(criteria=["Delete a missing contact"])
        reply = json.dumps([{"finding": "F1", "ac_key": "STORY-001.AC-2", "text": QUOTED}])

        n, _ = await _remediate(_FakeGateway(reply), ws, app, conn, [finding])

        assert n == 0 and not finding.get("remediated")
        assert finding["remediation"] == "not addressed: the model proposed no change for it"
        assert _read(path) == TWO_STORIES
        conn.close()


def test_the_reviewer_is_asked_to_name_the_criteria():
    assert '"criteria": ["<title of each criterion' in dr._QUALITY_RUBRIC


@pytest.mark.asyncio
async def test_the_reviewer_s_named_criteria_are_kept():
    payload = json.dumps([{
        "story_key": "STORY-1", "dimension": "ac_quality", "severity": "high",
        "problem": "x", "suggested_action": "rewrite_ac", "criteria": ["A title"]}])
    findings, _ = await dr.review_decomposition_quality(
        _FakeGateway(payload), [_story("STORY-1")], 1.0)
    assert findings[0]["criteria"] == ["A title"]


def test_the_review_doc_shows_each_finding_s_outcome():
    f = dr._finding("STORY-001", "ac_quality", "high", "p", "rewrite_ac", source="llm")
    f["remediation"] = "not addressed: the model proposed no change for it"
    doc = dr.render_review_doc([f], 1)
    assert "| Remediation |" in doc and "proposed no change" in doc


# lumina 01a25661: 13 of 21 eligible findings said a criterion "bundles" the
# outcomes of one action; the one-for-one rewrite rightly changed none.


def test_several_outcomes_of_one_action_are_one_behaviour():
    rubric = dr._QUALITY_RUBRIC
    assert "ATOMIC means one scenario: one setup and one action" in rubric
    assert "NOT a finding, however many Then/And lines it has" in rubric
    assert 'Its remedy is "split_ac"' in rubric


@pytest.mark.asyncio
async def test_a_split_ac_finding_is_kept_and_advisory():
    payload = json.dumps([{
        "story_key": "STORY-1", "dimension": "ac_quality", "severity": "medium",
        "problem": "covers Call, Message and Email", "suggested_action": "split_ac",
        "criteria": ["A title"]}])
    findings, _ = await dr.review_decomposition_quality(
        _FakeGateway(payload), [_story("STORY-1")], 1.0)
    assert findings[0]["suggested_action"] == "split_ac"
    assert dr._remediable_findings(findings) == []


def test_the_review_doc_says_structural_findings_are_advisory():
    rewrite = dr._finding("STORY-001", "ac_quality", "high", "p", "rewrite_ac", source="llm")
    rewrite["remediation"] = "rewrote STORY-001.AC-1"
    split = dr._finding("STORY-002", "ac_quality", "medium", "q", "split_ac", source="llm")
    doc = dr.render_review_doc([rewrite, split], 2)
    row = next(line for line in doc.splitlines() if line.startswith("| STORY-002"))
    assert row.endswith("| advisory: not applied automatically |")


# Review of 2026-12-08: remediation findings.


def _crit(title, key="STORY-001.AC-1"):
    return {"ac_key": key, "text": title, "detail": ""}


class TestNamedCriteria:
    EDITABLE = [_crit("Delete a missing contact"), _crit("Delete confirmation", "STORY-001.AC-2")]
    TAGGED = _crit("[NFR:NFR-002] Response time under 200 ms", "STORY-001.AC-3")

    def test_named_criteria_are_picked(self):
        f = {"criteria": ["Delete confirmation"], "problem": "x"}
        assert dr._named_criteria(f, self.EDITABLE, self.EDITABLE + [self.TAGGED]) == (
            [self.EDITABLE[1]], "", True)

    def test_a_named_criterion_remediation_may_not_rewrite_is_not_replaced_by_all(self):
        f = {"criteria": [self.TAGGED["text"]], "problem": "x"}
        picked, why, _ = dr._named_criteria(f, self.EDITABLE, self.EDITABLE + [self.TAGGED])
        assert picked == [] and "not ones remediation may rewrite" in why

    def test_a_criterion_the_story_does_not_have_picks_nothing(self):
        f = {"criteria": ["A title nobody wrote"], "problem": "vague"}
        picked, why, _ = dr._named_criteria(f, self.EDITABLE, self.EDITABLE)
        assert picked == [] and "not among the story's criteria" in why

    def test_a_paraphrased_name_falls_back_to_the_title_in_the_problem(self):
        f = {"criteria": ["Deleting a missing one"],
             "problem": "'Delete confirmation' is vague"}
        assert dr._named_criteria(f, self.EDITABLE, self.EDITABLE)[0] == [self.EDITABLE[1]]

    def test_with_nothing_named_or_quoted_every_editable_criterion_is_sent(self):
        f = {"problem": "the criteria are vague"}
        assert dr._named_criteria(f, self.EDITABLE, self.EDITABLE) == (self.EDITABLE, "", False)


@pytest.mark.asyncio
async def test_a_finding_naming_no_criterion_of_the_story_is_not_sent(tmp_path):
    ws, app, conn, path = _seeded(tmp_path, TWO_STORIES)
    gateway = _RecordingGateway("[]")
    finding = dr._finding("STORY-001", "ac_quality", "high", "vague", "rewrite_ac",
                          source="llm", criteria=["A title nobody wrote"])

    n, _ = await _remediate(gateway, ws, app, conn, [finding])

    assert n == 0 and gateway.messages is None
    assert finding["remediation"] == (
        "not addressed: the criteria it names are not among the story's criteria")
    conn.close()


@pytest.mark.asyncio
async def test_of_two_rewrites_of_one_criterion_the_cross_story_one_is_used(tmp_path):
    ws, app, conn, path = _seeded(tmp_path, TWO_STORIES)
    plain = dr._finding("STORY-001", "ac_quality", "high",
                        "'Delete a missing contact' should return not found.",
                        "rewrite_ac", source="llm", criteria=["Delete a missing contact"])
    cross = _conflict_finding(criteria=["Delete a missing contact"])
    reply = json.dumps([
        {"finding": "F1", "ac_key": "STORY-001.AC-1", "text": FIXED_404},
        {"finding": "F2", "ac_key": "STORY-001.AC-1", "text": FIXED_404},
    ])

    n, _ = await _remediate(_FakeGateway(reply), ws, app, conn, [plain, cross])

    # Under the plain finding's rule the correction would have been refused.
    assert n == 1 and cross["remediated"]
    assert not plain.get("remediated")
    assert plain["remediation"].startswith(
        "not addressed: STORY-001.AC-1 was rewritten for the finding \"'Delete a missing")
    assert "not written" not in plain["remediation"]
    assert _acs(conn, app)[0]["detail"] == FIXED_404
    conn.close()


class TestUnremediatedFindingsSayWhy:
    def _f(self, sev="high", **kw):
        return dr._finding("STORY-001", "ac_quality", sev, "p", "rewrite_ac",
                           source="llm", **kw)

    def test_each_reason(self):
        low, fixed, kept = self._f("low"), self._f(remediable=False), self._f()
        done = self._f()
        done["remediation"] = "rewrote STORY-001.AC-1"
        dr._explain_unremediated([low, fixed, kept, done], True, ("high", "medium"))
        assert "severity low is outside decomposition.remediable_severities" in low["remediation"]
        assert "the specification must be changed" in fixed["remediation"]
        assert "stopped before it reached" in kept["remediation"]
        assert done["remediation"] == "rewrote STORY-001.AC-1"

    def test_when_remediation_did_not_run(self):
        f = self._f()
        dr._explain_unremediated([f], False, ("high",))
        assert "remediation did not run" in f["remediation"]
        doc = dr.render_review_doc([f], 1)
        assert "remediation did not run" in doc


# ---------------------------------------------------------------------------
# Review of cf14b7b
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_story_only_mentioned_allows_no_correction(tmp_path):
    # "unlike the style in STORY-002" let a 400 become a 200.
    ws, app, conn, path = _seeded(tmp_path, TWO_STORIES)
    finding = dr._finding(
        "STORY-001", "ac_quality", "high",
        "'Delete a missing contact' is worded unlike STORY-002.", "rewrite_ac",
        source="llm", criteria=["Delete a missing contact"])
    reply = json.dumps([{"finding": "F1", "ac_key": "STORY-001.AC-1", "text": FIXED_404}])
    gateway = _RecordingGateway(reply)

    n, _ = await _remediate(gateway, ws, app, conn, [finding])

    assert n == 0 and finding["remediation"].startswith("not addressed: rewrite refused")
    assert _read(path) == TWO_STORIES
    conn.close()


@pytest.mark.asyncio
async def test_a_rewrite_the_confirming_reading_finds_wrong_is_not_written(tmp_path):
    ws, app, conn, path = _seeded(tmp_path, TWO_STORIES)
    finding = _conflict_finding(criteria=["Delete a missing contact"])
    gateway = _FakeGateway(json.dumps(
        [{"finding": "F1", "ac_key": "STORY-001.AC-1", "text": FIXED_404}]))
    gateway.confirms = False

    n, budget = await _remediate(gateway, ws, app, conn, [finding])

    assert n == 0 and not finding.get("remediated")
    assert "a second reading found it does not follow the rules" in finding["remediation"]
    assert _read(path) == TWO_STORIES
    # The remediation call and the confirming reading were both paid for.
    assert budget == pytest.approx(0.98)
    conn.close()


@pytest.mark.asyncio
async def test_a_second_scenario_is_not_written(tmp_path):
    # lumina 01a25661, STORY-010.
    ws, app, conn, path = _seeded(tmp_path, TWO_STORIES)
    finding = dr._finding("STORY-001", "ac_quality", "high",
                          "'Delete a missing contact' is vague", "rewrite_ac",
                          source="llm", criteria=["Delete a missing contact"])
    two = FIXED_404.replace("404", "400") + (
        "\nGiven a contact with id \"6f1c2a9e-0000-4000-8000-000000000001\" exists"
        "\nWhen the client sends DELETE /api/contacts/6f1c2a9e-0000-4000-8000-000000000001"
        "\nThen the response status is 204")
    reply = json.dumps([{"finding": "F1", "ac_key": "STORY-001.AC-1", "text": two}])

    n, _ = await _remediate(_FakeGateway(reply), ws, app, conn, [finding])

    assert n == 0 and "more than one scenario" in finding["remediation"]
    conn.close()


@pytest.mark.asyncio
async def test_a_finding_is_fixed_only_when_every_criterion_it_names_is(tmp_path):
    ws, app, conn, path = _seeded(tmp_path, TWO_STORIES)
    finding = dr._finding(
        "STORY-001", "ac_quality", "high", "both are vague", "rewrite_ac", source="llm",
        criteria=["Delete a missing contact", "Delete confirmation"])
    reply = json.dumps([{"finding": "F1", "ac_key": "STORY-001.AC-2", "text": (
        "Given a contact Alice Wonder\nWhen the user deletes her\n"
        "Then the prompt says Are you sure you want to delete Alice Wonder?\n"
        "And the contact is still listed")}])

    n, _ = await _remediate(_FakeGateway(reply), ws, app, conn, [finding])

    assert n == 1 and not finding.get("remediated")
    assert finding["remediation"] == (
        "partly addressed: rewrote STORY-001.AC-2; STORY-001.AC-1 not rewritten")
    conn.close()


@pytest.mark.asyncio
async def test_quote_marks_alone_do_not_fix_a_finding(tmp_path):
    ws, app, conn, path = _seeded(tmp_path, TWO_STORIES)
    finding = dr._finding("STORY-001", "ac_quality", "high", "vague", "rewrite_ac",
                          source="llm", criteria=["Delete confirmation"])
    reply = json.dumps([{"finding": "F1", "ac_key": "STORY-001.AC-2", "text": QUOTED}])

    n, _ = await _remediate(_FakeGateway(reply), ws, app, conn, [finding])

    assert n == 0 and "only quote marks" in finding["remediation"]
    conn.close()


@pytest.mark.asyncio
async def test_a_rewrite_settles_its_open_row_and_keeps_the_check_stamp(tmp_path):
    from harness import spec_check, spec_criteria
    row = spec_criteria.HandCheck("STORY-001", "Delete a missing contact",
                                  spec_criteria.OPEN_CONTRADICTION, "400 vs 404")
    spec = spec_criteria.write_hand_checks(TWO_STORIES, [row])
    ws, app, conn, path = _seeded(tmp_path, spec)
    stamp = spec_check._Stamp(spec_check._sha(spec), spec_check._sha(""), "resolve", True)
    report = os.path.join(ws, "docs", "SPEC_CHECK.md")
    with open(report, "w", encoding="utf-8") as fh:
        fh.write(stamp.line() + "\n# Specification check\n")
    finding = _conflict_finding(criteria=["Delete a missing contact"])
    reply = json.dumps([{"finding": "F1", "ac_key": "STORY-001.AC-1", "text": FIXED_404}])

    n, _ = await _remediate(_FakeGateway(reply), ws, app, conn, [finding])

    assert n == 1
    text = _read(path)
    assert row not in spec_criteria.parse_hand_checks(text)
    assert spec_check._read_stamp(report).spec == spec_check._sha(text)
    conn.close()


@pytest.mark.asyncio
async def test_an_error_after_a_paid_call_still_counts_the_spend(tmp_path, monkeypatch):
    ws, app, conn, path = _seeded(tmp_path, TWO_STORIES)
    finding = _conflict_finding(criteria=["Delete a missing contact"])
    reply = json.dumps([{"finding": "F1", "ac_key": "STORY-001.AC-1", "text": FIXED_404}])

    def boom(*a, **kw):
        raise RuntimeError("disk full")

    monkeypatch.setattr(dr, "_confirm_rewrites", boom)
    n, budget = await _remediate(_FakeGateway(reply), ws, app, conn, [finding])

    assert n == 0 and budget == pytest.approx(0.99)
    assert "remediation failed (disk full)" in finding["remediation"]
    conn.close()


@pytest.mark.asyncio
async def test_a_failed_remediation_call_says_so(tmp_path):
    ws, app, conn, _ = _seeded(tmp_path, TWO_STORIES)
    finding = _conflict_finding(criteria=["Delete a missing contact"])
    await _remediate(_FakeGateway("", raise_exc=RuntimeError("503")), ws, app, conn, [finding])

    assert finding["remediation"] == "not addressed: the remediation call failed (503)"
    conn.close()


@pytest.mark.asyncio
async def test_a_failed_review_is_not_reported_as_clean():
    failures: list[str] = []
    findings, _ = await dr.review_decomposition_quality(
        _FakeGateway("not json"), [_story("STORY-1")], 1.0, failures=failures)

    assert findings == [] and failures == ["the reviewer's reply was not JSON"]
    doc = dr.render_review_doc([], 1, failures=failures)
    assert "did not finish" in doc and "well-formed" not in doc


@pytest.mark.asyncio
async def test_every_story_is_reviewed_past_the_per_call_limit(caplog):
    calls = []

    class Counting(_FakeGateway):
        async def dispatch(self, *, messages, **kw):
            calls.append(messages[-1]["content"])
            return await super().dispatch(messages=messages, **kw)

    stories = [_story(f"STORY-{n:03d}") for n in range(1, 6)]
    await dr.review_decomposition_quality(Counting("[]"), stories, 1.0, max_stories=2)

    assert len(calls) == 3
    assert all(any(f"STORY-{n:03d}:" in c for c in calls) for n in range(1, 6))
    assert "overlap between stories of different calls is not judged" in caplog.text


@pytest.mark.asyncio
async def test_story_keys_are_matched_whatever_their_form():
    payload = json.dumps([{"story_key": "story-1", "dimension": "ac_quality",
                           "severity": "high", "problem": "p", "suggested_action": "rewrite_ac",
                           "conflicts_with": ["STORY-002", "story-1"]}])
    findings, _ = await dr.review_decomposition_quality(
        _FakeGateway(payload), [_story("STORY-001"), _story("STORY-002")], 1.0)

    assert findings[0]["story_key"] == "STORY-001"
    assert findings[0]["conflicts_with"] == ["STORY-002"]


@pytest.mark.asyncio
async def test_an_overlap_of_untagged_criteria_that_mentions_a_policy_is_kept():
    stories = [_story("STORY-001", acs=("Export a CSV", "[NFR:NFR-002] Fields are masked")),
               _story("STORY-002", acs=("Export a CSV",))]
    real = {"story_key": "STORY-001", "dimension": "overlap", "severity": "high",
            "problem": "Both export a CSV under the NFR-002 masking rule",
            "suggested_action": "merge", "criteria": ["Export a CSV"]}
    shared = {**real, "criteria": ["[NFR:NFR-002] Fields are masked"]}
    findings, _ = await dr.review_decomposition_quality(
        _FakeGateway(json.dumps([real, shared])), stories, 1.0)

    assert [f["criteria"] for f in findings] == [["Export a CSV"]]


def test_a_blank_criterion_is_not_remediable():
    f = dr.deterministic_findings([_story("STORY-1", acs=("real one", "  "))])
    blank = next(x for x in f if "blank" in x["problem"])
    assert blank["remediable"] is False


def test_the_rubric_asks_which_story_a_criterion_contradicts_and_allows_low():
    assert '"conflicts_with"' in dr._QUALITY_RUBRIC
    assert 'Do not report "low"' not in dr._QUALITY_RUBRIC
    assert "never add a second given/when/then" in dr._REMEDIATION_PROMPT.lower()


def test_a_structural_only_doc_still_says_why_nothing_was_applied():
    f = dr._finding("STORY-1", "right_sizing", "medium", "too big", "split", source="llm")
    doc = dr.render_review_doc([f], 1)
    assert "| Remediation |" in doc and "advisory: not applied automatically" in doc


def test_the_system_prompt_gets_the_rewritten_specification():
    from harness.spec_slice import slim_spec_for_prompt
    before = TWO_STORIES
    after = TWO_STORIES.replace("status is 400", "status is 404")
    messages = [{"role": "system", "content": "contract\n" + slim_spec_for_prompt(before)},
                {"role": "user", "content": "go"}]

    out = dr._with_rewritten_spec(messages, before, after)

    assert "status is 404" in out[0]["content"] and "status is 400" not in out[0]["content"]
    assert out[1] is messages[1]
    assert dr._with_rewritten_spec(messages, before, before) is None


# Review of the cf14b7b review fixes.


@pytest.mark.asyncio
async def test_a_criterion_taken_over_by_another_finding_is_not_missing(tmp_path):
    ws, app, conn, path = _seeded(tmp_path, TWO_STORIES)
    vague = dr._finding(
        "STORY-001", "ac_quality", "medium", "both are vague", "rewrite_ac", source="llm",
        criteria=["Delete a missing contact", "Delete confirmation"])
    conflict = _conflict_finding(criteria=["Delete a missing contact"])
    reply = json.dumps([
        {"finding": "F1", "ac_key": "STORY-001.AC-1", "text": FIXED_404.replace(
            "status is 404", "status is 400 for the missing contact")},
        {"finding": "F1", "ac_key": "STORY-001.AC-2", "text": (
            "Given a contact Alice Wonder\nWhen the user deletes her\n"
            "Then the prompt says Are you sure you want to delete Alice Wonder?\n"
            "And the contact is still listed")},
        {"finding": "F2", "ac_key": "STORY-001.AC-1", "text": FIXED_404},
    ])

    await _remediate(_FakeGateway(reply), ws, app, conn, [vague, conflict])

    assert vague.get("remediated"), vague["remediation"]
    assert "STORY-001.AC-1 rewritten for the finding" in vague["remediation"]
    assert conflict.get("remediated")
    conn.close()


@pytest.mark.asyncio
async def test_a_failure_after_the_write_puts_the_spec_back(tmp_path, monkeypatch):
    from harness import spec_criteria
    ws, app, conn, path = _seeded(tmp_path, TWO_STORIES)
    before = _read(path)
    real = spec_criteria.sync_from_spec
    calls = []

    def _sync(*a, **kw):
        calls.append(1)
        if len(calls) == 2:  # the first brings the database up to the spec
            raise RuntimeError("database is locked")
        return real(*a, **kw)

    monkeypatch.setattr(spec_criteria, "sync_from_spec", _sync)
    reply = json.dumps([{"finding": "F1", "ac_key": "STORY-001.AC-1", "text": FIXED_404}])

    n, _ = await _remediate(_FakeGateway(reply), ws, app, conn, [_conflict_finding()])

    assert n == 0 and _read(path) == before and len(calls) == 3
    conn.close()


def test_the_prompt_is_refreshed_for_a_crlf_spec(tmp_path):
    from harness.spec_slice import slim_spec_for_prompt
    path = tmp_path / "SPEC_REQUIREMENTS.md"
    path.write_bytes(TWO_STORIES.replace("\n", "\r\n").encode())
    before = dr._read_text(str(path))
    after = before.replace("status is 400", "status is 404")
    messages = [{"role": "system", "content": "contract\n" + slim_spec_for_prompt(before)}]
    out = dr._with_rewritten_spec(messages, before, after)
    assert out and "status is 404" in out[0]["content"]
    (tmp_path / "bad.md").write_bytes(b"# Spec \xff\n")
    assert dr._read_text(str(tmp_path / "bad.md")).startswith("# Spec")


@pytest.mark.asyncio
async def test_a_failure_after_a_rename_puts_the_old_title_back(tmp_path, monkeypatch):
    from harness import story_state
    spec = ("### Story: STORY-001 — View upcoming birthdays\n\n"
            "**Acceptance Criteria:**\n\n- handles an empty list\n\n---\n")
    ws, app, conn, path = _seeded(tmp_path, spec)

    def boom(*a, **kw):
        raise RuntimeError("views are locked")

    monkeypatch.setattr(story_state, "regenerate_markdown_views", boom)
    n, _ = await _remediate(_reply("an empty list returns 200 with []"), ws, app, conn)

    assert n == 0 and _read(path) == spec
    assert [a["text"] for a in _acs(conn, app)] == ["handles an empty list"]
    conn.close()


@pytest.mark.asyncio
async def test_a_criterion_checked_by_hand_is_not_rewritten(tmp_path):
    from harness import spec_criteria
    spec = ("### Story: STORY-001 — View upcoming birthdays\n\n"
            "**Acceptance Criteria:**\n\n- the page is nice looking\n\n---\n")
    row = spec_criteria.HandCheck("STORY-001", "the page is nice looking", "human-participants", "needs eyes")
    ws, app, conn, path = _seeded(tmp_path, spec_criteria.write_hand_checks(spec, [row]))
    finding = _finding_rewrite("STORY-001")
    n, _ = await _remediate(_reply("the page uses the product colours"), ws, app, conn, [finding])
    assert n == 0 and "no criterion it may rewrite" in finding["remediation"]
    conn.close()


def test_a_review_row_with_newlines_stays_one_line():
    finding = dr._finding("STORY-001", "ac_quality", "high", "line one\nline two | x", "rewrite_ac", source="llm")
    finding["remediation"] = "a\nb"
    doc = dr.render_review_doc([finding], 1)
    row = next(ln for ln in doc.splitlines() if "STORY-001" in ln and "line one" in ln)
    assert "line two \\| x" in row and row.endswith("|")


def _dep_conn(tmp_path):
    ws, app, conn, path = _seeded(tmp_path, TWO_STORIES)
    from harness import story_state
    return ws, app, conn, story_state.list_stories(conn, app)


def test_a_missing_dependency_is_declared_when_it_closes_no_cycle(tmp_path):
    from harness import decomposition_review as dr, story_state
    ws, app, conn, stories = _dep_conn(tmp_path)
    a, b = stories[0]["story_key"], stories[1]["story_key"]
    findings = [dr._finding(b, "dependency", "high", "uses a's module", "add_dependency",
                            source="llm", needs=[a])]
    assert dr.apply_dependencies(conn, app, stories, findings) == 1
    assert findings[0]["remediated"] is True
    now = {s["story_key"]: s["depends_on"] for s in story_state.list_stories(conn, app)}
    assert now[b] == [a]
    # The same finding again changes nothing; the reverse edge would close a cycle.
    stories = story_state.list_stories(conn, app)
    again = [dr._finding(b, "dependency", "high", "x", "add_dependency", source="llm", needs=[a])]
    assert dr.apply_dependencies(conn, app, stories, again) == 0
    reverse = [dr._finding(a, "dependency", "high", "x", "add_dependency", source="llm", needs=[b])]
    assert dr.apply_dependencies(conn, app, stories, reverse) == 0
    assert "cycle" in reverse[0]["remediation"]
    conn.close()


def test_the_review_reads_the_stories_a_finding_needs():
    from harness import decomposition_review as dr
    stories = [{"story_key": "STORY-001", "depends_on": [], "title": "a", "criteria": []},
               {"story_key": "STORY-002", "depends_on": [], "title": "b", "criteria": []}]
    found = dr._parse_findings([{
        "story_key": "STORY-002", "dimension": "dependency", "severity": "high",
        "problem": "uses the date module", "suggested_action": "add_dependency",
        "needs": ["story-1", "STORY-002", "STORY-099"]}], stories)
    assert found[0]["needs"] == ["STORY-001"]
