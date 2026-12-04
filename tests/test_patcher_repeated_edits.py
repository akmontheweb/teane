"""A re-sent edit does not stack copies.

lumina 01a23d2a: repair sent the same "append a helper after this function"
edit twice. The search text still matched after the first, so the second added
another copy, and by 00:30 one module held three definitions of it.
"""

from __future__ import annotations

import asyncio

import pytest

from harness.patcher import (
    HybridPatcher,
    OperationType,
    PatchBlock,
    _added_redefinition,
    _already_applied,
    _classify_patch_failure,
)

ORIGINAL = (
    "from clock import clock\n\n\n"
    "def local_today(tz):\n"
    "    now = clock()\n"
    "    return now.astimezone(tz).date()\n"
)
SEARCH = "    return now.astimezone(tz).date()"
APPEND = (
    SEARCH + "\n\n\n"
    "def local_today_from_utc(day, tz):\n"
    "    return day"
)


def _edit(search, replace, file="app.py"):
    return PatchBlock(
        file=file, operation=OperationType.REPLACE_BLOCK,
        search=search, replace=replace,
    )


def _apply(root, *blocks):
    return asyncio.run(HybridPatcher(str(root)).apply_all(list(blocks)))


class TestResentEdit:
    def test_the_second_send_changes_nothing_and_says_why(self, tmp_path):
        (tmp_path / "app.py").write_text(ORIGINAL)
        first, = _apply(tmp_path, _edit(SEARCH, APPEND))
        after_first = (tmp_path / "app.py").read_text()
        second, = _apply(tmp_path, _edit(SEARCH, APPEND))
        assert first.success
        assert not second.success and second.no_op
        assert "already contains your `replace` text" in second.error
        assert _classify_patch_failure(second.error) == "already applied"
        assert (tmp_path / "app.py").read_text() == after_first
        assert after_first.count("def local_today_from_utc") == 1

    def test_repeated_statements_are_caught_too(self, tmp_path):
        # No definition is duplicated, but the conversion would run twice.
        (tmp_path / "app.py").write_text(
            "def shift(d):\n    return d\n\n"
            "def f(day):\n    items = []\n    return items\n")
        edit = _edit("    items = []", "    items = []\n    day = shift(day)")
        _apply(tmp_path, edit)
        second, = _apply(tmp_path, edit)
        assert not second.success and second.no_op
        assert (tmp_path / "app.py").read_text().count("shift(day)") == 1

    def test_prepending_is_covered(self, tmp_path):
        (tmp_path / "a.txt").write_text("body\n")
        edit = _edit("body", "header\nbody", file="a.txt")
        _apply(tmp_path, edit)
        second, = _apply(tmp_path, edit)
        assert not second.success
        assert (tmp_path / "a.txt").read_text() == "header\nbody\n"

    @pytest.mark.parametrize("content,search,replace,expected", [
        ("x += 1\n", "x += 1", "x += 1\nx += 1", False),
        # Deliberately a third copy: the end state is not there yet.
        ("x += 1\nx += 1\n", "x += 1\nx += 1", "x += 1\nx += 1\nx += 1", False),
        # Another occurrence of search has not been extended.
        ("a\nb\n---\na\n", "a", "a\nb", False),
        ("a\nb\n", "a", "a\nb", True),
        # Not an extension of the search text.
        ("new\n", "old", "new", False),
        ("anything", "", "anything", False),
        # The new text only looks present inside a longer name.
        ("from m import Birth, PetOwner\n", "from m import Birth",
         "from m import Birth, Pet", False),
        ("from m import Birth, Pet\n", "from m import Birth",
         "from m import Birth, Pet", True),
        ("x = load.value\n", "value", "load.value", True),
        ("x = reload.value\n", "load.value", "load.value()", False),
    ])
    def test_only_a_provable_repeat(self, content, search, replace, expected):
        assert _already_applied(content, search, replace) is expected


class TestRedefinition:
    def test_an_unrelated_error_in_the_file_does_not_hide_it(self, tmp_path):
        (tmp_path / "app.py").write_text(
            "def f():\n    return missing\n\nX = 1\n")
        result, = _apply(tmp_path, _edit(
            "X = 1", "X = 2\n\ndef f():\n    return 0"))
        assert not result.success and "`f` would be defined" in result.error

    def test_a_reworded_copy_is_rolled_back(self, tmp_path):
        (tmp_path / "app.py").write_text(ORIGINAL)
        _apply(tmp_path, _edit(SEARCH, APPEND))
        before = (tmp_path / "app.py").read_text()
        reworded = APPEND.replace(
            "    return day", '    """Reworded."""\n    return day')
        result, = _apply(tmp_path, _edit(SEARCH, reworded))
        assert not result.success
        assert "`local_today_from_utc` would be defined 2 times" in result.error
        assert _classify_patch_failure(result.error) == "redefinition"
        assert (tmp_path / "app.py").read_text() == before

    def test_it_applies_to_methods_and_to_new_files(self, tmp_path):
        created, = _apply(tmp_path, PatchBlock(
            file="m.py", operation=OperationType.CREATE_FILE,
            content=("class A:\n    def run(self):\n        return 1\n"
                     "    def run(self):\n        return 2\n"),
        ))
        assert not created.success and "`A.run`" in created.error
        assert not (tmp_path / "m.py").exists()

    @pytest.mark.parametrize("post", [
        # Property setters, overloads and route handlers share names.
        ("class A:\n    @property\n    def v(self):\n        return 1\n"
         "    @v.setter\n    def v(self, x):\n        pass\n"),
        ("@router.get('/a')\ndef read():\n    return 1\n\n"
         "@router.get('/b')\ndef read():\n    return 2\n"),
        # Alternatives, not copies.
        ("try:\n    def f():\n        return 1\nexcept ImportError:\n"
         "    def f():\n        return 2\n"),
        "def a():\n    pass\n\nclass B:\n    def a(self):\n        pass\n",
    ])
    def test_legitimate_shared_names_pass(self, post):
        assert _added_redefinition("", post) is None

    def test_an_identical_decorated_copy_is_caught(self):
        route = "@router.get('/a')\ndef read():\n    return 1\n"
        assert _added_redefinition(route, route + "\n" + route)

    def test_a_duplicate_already_there_does_not_block_other_edits(
        self, tmp_path,
    ):
        dup = "def f():\n    return 1\n\ndef f():\n    return 2\n"
        (tmp_path / "app.py").write_text(dup + "\nX = 1\n")
        result, = _apply(tmp_path, _edit("X = 1", "X = 2"))
        assert result.success
        # And the model can remove it.
        result, = _apply(tmp_path, _edit("def f():\n    return 1\n\n", ""))
        assert result.success


class TestARefusalIsNotAMiss:
    def test_repair_counts_neither_a_miss_nor_a_claim_of_correctness(
        self, tmp_path,
    ):
        from harness import graph
        from harness.gateway import LLMResponse, TokenUsage

        (tmp_path / "app.py").write_text(ORIGINAL)
        _apply(tmp_path, _edit(SEARCH, APPEND))
        resent = (
            "<<<REPLACE_BLOCK>>>\n"
            "file: app.py\n"
            f"search:{SEARCH}\n"
            f"replace:{APPEND}\n"
            "<<<END_REPLACE_BLOCK>>>\n"
        )

        class _Gateway:
            class config:
                repair_fallback = ""
                planning_fallback = ""

            async def dispatch(self, *, budget_remaining_usd, **kwargs):
                return LLMResponse(
                    content=resent, usage=TokenUsage(), model="stub",
                ), budget_remaining_usd

            def aggregate_tokens(self, tracker, usage, role=None):
                return tracker or {}

        graph.set_gateway(_Gateway())
        lc: dict = {}
        try:
            for _ in range(3):
                out = asyncio.run(graph.repair_node({
                    "workspace_path": str(tmp_path), "messages": [],
                    "modified_files": [], "loop_counter": lc, "node_state": {},
                    "budget_remaining_usd": 5.0, "token_tracker": {},
                    "exit_code": 1, "compiler_errors": [{
                        "file": "app.py", "line": 6, "severity": "error",
                        "error_code": "AssertionError", "message": "assert 0",
                    }],
                }))
                lc = out["loop_counter"]
        finally:
            graph.set_gateway(None)

        assert (tmp_path / "app.py").read_text().count("def local_today_from_utc") == 1
        assert lc.get("replace_block_misses_per_file", {}) == {}
        assert not lc.get("asserted_correct_round")
        assert out.get("stuck_rewrite_signal_paths", []) == []
