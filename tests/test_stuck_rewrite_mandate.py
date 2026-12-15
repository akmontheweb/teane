"""Unit tests for the stuck-target REWRITE recovery mandate.

The mandate is a strong prompt block injected by ``repair_node`` on the
recovery round — the one round the router hands back to repair before
escalating to HITL when a file has crossed the REPLACE_BLOCK stuck-target
limit for the first time in the current batch. Distinct from the softer
"REWRITE_FILE UNLOCKED" grant at >= 2 misses:

  * The grant is advisory — the LLM MAY use REWRITE_FILE.
  * The mandate is directive — the LLM MUST use REWRITE_FILE on the
    listed files and MUST NOT emit surgical ops against them this round.

Added post-finsearch-156032347 (5 of 10 uncovered HITL fires from that
session were stuck REPLACE_BLOCK).
"""

from __future__ import annotations

from harness.graph import (
    _format_stuck_rewrite_mandate,
)


class TestFormatStuckRewriteMandate:

    def test_empty_signal_returns_empty_string(self, tmp_path):
        """No signal paths → no injection. Caller can unconditionally
        concatenate the return value."""
        assert _format_stuck_rewrite_mandate([], str(tmp_path)) == ""

    def test_mandate_includes_full_disk_content(self, tmp_path):
        f = tmp_path / "target.py"
        body = "def foo():\n    return 42\n"
        f.write_text(body)

        out = _format_stuck_rewrite_mandate(["target.py"], str(tmp_path))

        # Directive markers — the LLM's next-round parser hunts for these.
        assert "Write these files whole" in out
        assert "REWRITE_FILE" in out
        # The file body must appear verbatim so the LLM doesn't have to
        # re-READ. This is the whole point of the mandate — save the
        # extra READ_FILE round-trip on the LAST-chance shot.
        assert body in out
        # The relative path (as provided) is what the LLM should key on.
        assert "`target.py`" in out

    def test_mandate_lists_every_signal_path(self, tmp_path):
        (tmp_path / "a.py").write_text("A = 1\n")
        (tmp_path / "b.py").write_text("B = 2\n")

        out = _format_stuck_rewrite_mandate(["a.py", "b.py"], str(tmp_path))

        assert "`a.py`" in out
        assert "`b.py`" in out
        assert "A = 1" in out
        assert "B = 2" in out

    def test_mandate_bans_surgical_ops_explicitly(self, tmp_path):
        (tmp_path / "x.py").write_text("pass\n")
        out = _format_stuck_rewrite_mandate(["x.py"], str(tmp_path))
        assert "Send no other kind of edit for them" in out

    def test_missing_file_falls_back_to_placeholder(self, tmp_path):
        """The caller can't guarantee the path exists on disk (e.g. a
        checkpoint was resumed after the file was renamed). The mandate
        must NOT crash — it must emit a placeholder and let the LLM
        decide what to do."""
        out = _format_stuck_rewrite_mandate(
            ["never_existed.py"], str(tmp_path),
        )
        assert "never_existed.py" in out
        assert "unable to read current content" in out

    def test_absolute_path_bypasses_workspace_join(self, tmp_path):
        """When the caller passes an absolute path (rare — normally the
        harness threads relative paths — but should be tolerated),
        os.path.join must not double-anchor it into a garbage location."""
        f = tmp_path / "abs.py"
        f.write_text("ABS = True\n")
        out = _format_stuck_rewrite_mandate([str(f)], "/some/other/root")
        # Content is there → the abs-path branch worked.
        assert "ABS = True" in out

    def test_large_file_truncated_with_marker(self, tmp_path):
        """A 200 KB fixture would blow the context on the recovery round.
        Truncation must be signaled so the LLM doesn't preserve the
        truncation artifact in its REWRITE."""
        big = "line\n" * 20_000  # ~100 KB
        (tmp_path / "big.py").write_text(big)
        out = _format_stuck_rewrite_mandate(["big.py"], str(tmp_path))
        # The truncation marker is the contract with the LLM; without it
        # the model would faithfully write a file that ENDS mid-way.
        assert "truncated" in out
