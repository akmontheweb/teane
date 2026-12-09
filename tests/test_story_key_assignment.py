"""A story keeps its planner key, so it stays attached to its own spec entry.

lumina 01a255c8: the planner listed STORY-013 fourth. create_stories numbered
stories in arrival order, so the planner's STORY-013 was stored as STORY-004,
its STORY-004 as STORY-005, and so on; the spec reconciler, matching on key,
then gave each spec story the files of the story before it (Quick Insights
got the import service and wrote it).
"""
from __future__ import annotations

import pytest

from harness import story_state
from harness.spec_reconciler import _match_llm_to_spec


@pytest.fixture
def conn(isolated_state_db):
    c = story_state.open_story_db()
    story_state.ensure_feature(c, "ws", "F", name="F")
    yield c
    c.close()


def _story(key: str, title: str, **extra) -> dict:
    return {"story_key": key, "title": title, "feature": "F", **extra}


class TestPlannerKeysAreKept:
    def test_an_out_of_order_plan_keeps_every_key(self, conn):
        keys = story_state.create_stories(conn, "ws", [
            _story("STORY-001", "Today"),
            _story("STORY-013", "Quick Insights", scope_files=["Dashboard.tsx"]),
            _story("STORY-004", "Create record", scope_files=["birthdays.py"]),
        ])
        assert keys == ["STORY-001", "STORY-013", "STORY-004"]
        row = story_state.get_story(conn, "ws", "STORY-013")
        assert row["title"] == "Quick Insights"
        assert row["scope_files"] == ["Dashboard.tsx"]

    def test_raw_and_nfr_keys_are_stored_canonical(self, conn):
        keys = story_state.create_stories(conn, "ws", [
            _story("STORY-7", "A"), _story("STORY-NFR-2", "B"),
        ])
        assert keys == ["STORY-007", "STORY-NFR-002"]

    def test_placeholders_get_the_next_free_key_and_depends_on_follows(self, conn):
        story_state.create_stories(conn, "ws", [_story("STORY-002", "Existing")])
        keys = story_state.create_stories(conn, "ws", [
            _story("STORY-NEW-1", "New A"),
            _story("STORY-NEW-2", "New B", depends_on=["STORY-NEW-1", "STORY-2"]),
        ])
        assert keys == ["STORY-003", "STORY-004"]
        row = story_state.get_story(conn, "ws", "STORY-004")
        assert row["depends_on"] == ["STORY-003", "STORY-002"]

    def test_a_key_already_in_use_is_not_taken_over(self, conn):
        story_state.create_stories(conn, "ws", [_story("STORY-001", "Built")])
        keys = story_state.create_stories(conn, "ws", [
            _story("STORY-001", "Clash"),
            _story("STORY-005", "Other", depends_on=["STORY-001"]),
        ])
        assert keys == ["STORY-006", "STORY-005"]
        # The planner was shown the built STORY-001; a dependency on it means
        # that story, not the clashing new one.
        assert story_state.get_story(conn, "ws", "STORY-005")["depends_on"] == [
            "STORY-001"]

    def test_a_duplicate_key_in_one_call_keeps_the_first(self, conn):
        keys = story_state.create_stories(conn, "ws", [
            _story("STORY-001", "First"), _story("STORY-001", "Second"),
        ])
        assert keys == ["STORY-001", "STORY-002"]

    def test_allocation_skips_past_nfr_keys(self, conn):
        # The old allocator read the last row's number: after STORY-NFR-004
        # it handed out STORY-005 even when STORY-005 existed.
        story_state.create_stories(conn, "ws", [
            _story("STORY-005", "Five"), _story("STORY-NFR-004", "Nfr"),
        ])
        assert story_state.create_stories(conn, "ws", [{"title": "X", "feature": "F"}]) \
            == ["STORY-006"]


class TestReconcilerKeyMatchNeedsTheTitle:
    _SPEC = [
        {"story_key": "STORY-004", "title": "Create birthday record"},
        {"story_key": "STORY-013", "title": "View Quick Insights zone"},
    ]

    def test_a_story_under_another_storys_key_is_matched_by_title(self, caplog):
        stored = [
            {"story_key": "STORY-004", "title": "View Quick Insights zone"},
            {"story_key": "STORY-013", "title": "Create birthday record"},
        ]
        matches = _match_llm_to_spec(self._SPEC, stored)
        assert matches["STORY-004"]["title"] == "Create birthday record"
        assert matches["STORY-013"]["title"] == "View Quick Insights zone"
        assert "not matched by key" in caplog.text

    def test_a_paraphrased_title_under_its_own_key_still_matches(self):
        stored = [
            {"story_key": "STORY-004", "title": "Add a new birthday entry"},
            {"story_key": "STORY-013", "title": "Dashboard insights panel"},
        ]
        matches = _match_llm_to_spec(self._SPEC, stored)
        assert matches["STORY-004"]["story_key"] == "STORY-004"
        assert matches["STORY-013"]["story_key"] == "STORY-013"

    def test_a_reworded_title_closer_to_another_spec_story_keeps_its_key(self, caplog):
        # lumina 01a25661 review: the planner's own STORY-006, reworded, is a
        # little closer to spec STORY-008's title than to its own, but not
        # close enough to be STORY-008's, and STORY-008 has its own story.
        spec = [
            {"story_key": "STORY-006",
             "title": "Update an existing record and refresh dashboard data"},
            {"story_key": "STORY-008", "title": "View individual record details"},
        ]
        stored = [
            {"story_key": "STORY-006", "title": "Edit a birthday record"},
            {"story_key": "STORY-008", "title": "View individual record details"},
        ]
        matches = _match_llm_to_spec(spec, stored)
        assert matches["STORY-006"]["title"] == "Edit a birthday record"
        assert matches["STORY-008"]["story_key"] == "STORY-008"
        assert "not matched by key" not in caplog.text

    def test_a_closer_spec_story_that_has_its_own_match_does_not_take_it(self):
        spec = [
            {"story_key": "STORY-001", "title": "Change a birthday record"},
            {"story_key": "STORY-002", "title": "Edit a birthday record inline"},
        ]
        stored = [
            {"story_key": "STORY-001", "title": "Edit a birthday record in place"},
            {"story_key": "STORY-002", "title": "Edit a birthday record inline"},
        ]
        from harness.spec_reconciler import _title_similarity as sim
        hit = stored[0]["title"]
        assert sim(spec[1]["title"], hit) > max(sim(spec[0]["title"], hit), 0.55)
        matches = _match_llm_to_spec(spec, stored)
        assert matches["STORY-001"]["story_key"] == "STORY-001"
        assert matches["STORY-002"]["story_key"] == "STORY-002"


    def test_a_key_match_is_kept_when_the_closer_spec_story_keeps_its_own(self, caplog):
        # Review of cf14b7b: stored STORY-006 is closer to spec STORY-008's
        # title than to its own, so it was un-matched from STORY-006; spec
        # STORY-008 then matched its own stored story anyway, and STORY-006
        # was left with no files and logged as drift.
        spec = [
            {"story_key": "STORY-006", "title": "Update an existing birthday record"},
            {"story_key": "STORY-008", "title": "View a birthday record"},
        ]
        stored = [
            {"story_key": "STORY-006", "title": "Edit a birthday record"},
            {"story_key": "STORY-008", "title": "Record detail page"},
        ]
        from harness.spec_reconciler import _title_similarity as sim
        assert sim(spec[1]["title"], stored[0]["title"]) > max(
            sim(spec[0]["title"], stored[0]["title"]), 0.55)
        matches = _match_llm_to_spec(spec, stored)
        assert matches["STORY-006"]["story_key"] == "STORY-006"
        assert matches["STORY-008"]["story_key"] == "STORY-008"
        assert "not matched by key" not in caplog.text
        assert "SPEC DRIFT" not in caplog.text

    def test_a_stored_story_under_a_free_key_goes_to_its_title(self):
        # Only STORY-001 was stored, and it is STORY-002's story.
        spec = [
            {"story_key": "STORY-001", "title": "Create birthday record"},
            {"story_key": "STORY-002", "title": "View Quick Insights zone"},
        ]
        stored = [{"story_key": "STORY-001", "title": "View Quick Insights zone"}]
        matches = _match_llm_to_spec(spec, stored)
        assert "STORY-001" not in matches
        assert matches["STORY-002"]["title"] == "View Quick Insights zone"

    def test_raw_keys_match_canonical_ones(self):
        spec = [{"story_key": "STORY-004", "title": "Create birthday record"}]
        stored = [{"story_key": "STORY-4", "title": "Add an entry"}]
        assert _match_llm_to_spec(spec, stored)["STORY-004"]["story_key"] == "STORY-4"


def test_max_weight_assignment_finds_the_best_total():
    from harness.spec_reconciler import _max_weight_assignment
    # Greedy would take (0, 0)=0.9 and leave row 1 with nothing.
    assert sorted(_max_weight_assignment([[0.9, 0.8], [0.85, 0.0]])) == [(0, 1), (1, 0)]
    assert _max_weight_assignment([]) == []
    assert _max_weight_assignment([[0.0, 0.0]]) == []
    assert sorted(_max_weight_assignment([[0.5], [0.7], [0.1]])) == [(1, 0)]


def test_a_legacy_raw_key_counts_as_taken(conn):
    # Review of 2026-12-08: keys in use were compared raw, so a row stored as
    # STORY-1 did not stop a new STORY-001.
    conn.execute(
        "INSERT INTO stories(workspace, story_key, feature_id, title, depends_on,"
        " scope_files, status, build_kind, created_at) SELECT 'ws', 'STORY-1', id,"
        " 'Legacy', '[]', '[]', 'done', 'greenfield', '2026-01-01' FROM features"
        " WHERE workspace='ws'")
    keys = story_state.create_stories(conn, "ws", [
        _story("STORY-001", "New"), _story("STORY-009", "Other", depends_on=["STORY-001"]),
    ])
    assert keys == ["STORY-010", "STORY-009"]
    # A dependency on the legacy story's key still names that story.
    assert story_state.get_story(conn, "ws", "STORY-009")["depends_on"] == ["STORY-001"]


def test_a_fence_of_the_other_kind_does_not_close_a_block():
    from harness.spec_reconciler import story_spans

    text = ("### STORY-001 — A\n~~~\n```\n~~~\nafter\n```gherkin\n# c\n```\n"
            "still A\n## Trace\n")
    (_key, _title, start, end), = story_spans(text)
    assert "still A" in text[start:end] and "## Trace" not in text[start:end]
