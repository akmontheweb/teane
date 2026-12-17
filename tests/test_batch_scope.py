"""Tests for the per-batch scope helpers in harness/graph.py.

Covers:
- ``_extend_batch_scope``: appends newly-touched files to
  ``batch_modified_files`` only when ``current_batch_id`` is non-zero.
- ``_scope_files_for_consumer``: routes consumer nodes (code_review,
  test_generation) to the batch list or to the cumulative session list,
  depending on whether we're in batch-mode.
- ``create_initial_state`` seeds ``batch_modified_files`` as an empty
  list so the TypedDict channel layer doesn't drop it.
"""

from __future__ import annotations

from typing import Any


from harness.graph import (
    _changed_files,
    _extend_batch_scope,
    _scope_files_for_consumer,
    create_initial_state,
)
from harness.patcher import OperationType, PatchResult


def _state(**overrides: Any) -> dict[str, Any]:
    """Build a minimal state-like dict for the helpers under test."""
    base: dict[str, Any] = {
        "modified_files": [],
        "batch_modified_files": [],
        "current_batch_id": 0,
    }
    base.update(overrides)
    return base


class TestExtendBatchScope:
    def test_non_batch_mode_returns_existing_unchanged(self):
        st = _state(modified_files=["a.py"], batch_modified_files=["b.py"])
        # current_batch_id = 0 → not in batch-mode; existing batch list
        # is returned without modification.
        assert _extend_batch_scope(st, ["a.py", "c.py"]) == ["b.py"]

    def test_batch_mode_appends_the_changed_files_in_order(self):
        st = _state(batch_modified_files=["x.py", "b.py"], current_batch_id=3)
        assert _extend_batch_scope(st, ["z.py", "b.py", "a.py"]) == [
            "x.py", "b.py", "z.py", "a.py"]

    def test_a_file_of_an_earlier_batch_edited_now_is_in_scope(self):
        # It was left out, so nobody reviewed, tested or committed the edit.
        st = _state(modified_files=["main.py"], current_batch_id=2)
        assert _extend_batch_scope(st, ["main.py"]) == ["main.py"]


class TestChangedFiles:
    def _result(self, file, success=True, no_op=False):
        return PatchResult(success, file, OperationType.REPLACE_BLOCK, no_op=no_op)

    def test_only_edits_that_changed_something(self):
        assert _changed_files([
            self._result("a.py"), self._result("b.py", success=False),
            self._result("c.py", no_op=True), self._result("a.py")]) == ["a.py"]

    def test_the_target_of_a_move_counts(self):
        assert _changed_files([self._result("old.py")], ["old.py"],
                              ["old.py", "new.py"]) == ["old.py", "new.py"]


class TestScopeFilesForConsumer:
    def test_non_batch_mode_returns_session_modified_files(self):
        st = _state(modified_files=["a.py", "b.py"], current_batch_id=0)
        assert _scope_files_for_consumer(st) == ["a.py", "b.py"]

    def test_batch_mode_returns_batch_list(self):
        st = _state(
            modified_files=["a.py", "b.py"],
            batch_modified_files=["c.py"],
            current_batch_id=5,
        )
        # In batch-mode the consumer sees the batch scope, NOT the
        # session cumulative list.
        assert _scope_files_for_consumer(st) == ["c.py"]

    def test_batch_mode_empty_batch_list_falls_back_to_session(self):
        # On the very first invocation in a fresh batch, batch list may
        # be empty even though current_batch_id is set. The consumer
        # falls back to session modified_files so it doesn't no-op.
        st = _state(
            modified_files=["seed.py"],
            batch_modified_files=[],
            current_batch_id=1,
        )
        assert _scope_files_for_consumer(st) == ["seed.py"]

    def test_returns_copies_not_aliases(self):
        st = _state(modified_files=["a.py"], current_batch_id=0)
        out = _scope_files_for_consumer(st)
        out.append("mutated.py")
        assert st["modified_files"] == ["a.py"]


class TestInitialState:
    def test_create_initial_state_seeds_batch_modified_files_empty(self):
        state = create_initial_state(
            workspace_path="/tmp/fake",
            initial_prompt="x",
            build_command="true",
        )
        assert state.get("batch_modified_files") == []

    def test_create_initial_state_seeds_modified_files_empty(self):
        state = create_initial_state(
            workspace_path="/tmp/fake",
            initial_prompt="x",
            build_command="true",
        )
        # Sanity check that the existing session-level list is also
        # seeded — we're verifying both lists coexist on initial state.
        assert state.get("modified_files") == []
