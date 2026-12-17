"""A correct edit is applied, and a refused one is refused for a true reason.

Found reading the code base (2026-12-16). Each of these cost repair a round on
a working edit, or told it something about the files that was not so.
"""

import asyncio
import json

import pytest

from harness import graph
from harness.autofix import _try_missing_import
from harness.lintgate import _inject_missing_typing_imports
from harness.patcher import (
    OperationType, PatchBlock, _undefined_names, apply_patch_blocks, parse_read_blocks,
    sha256_file_bytes,
)
from harness.static_preflight import undefined_names
from harness.tool_schemas import tool_call_to_dsl


def _replace(path, search, replace):
    return PatchBlock(OperationType.REPLACE_BLOCK, path, search=search, replace=replace)


def _apply(ws, *blocks, **kwargs):
    return asyncio.run(apply_patch_blocks(list(blocks), str(ws), **kwargs))[0]


class TestEditsThatNeedEachOther:
    def test_the_import_may_come_after_the_use(self, tmp_path):
        (tmp_path / "a.py").write_text("import os\n\n\ndef f():\n    return 1\n")
        results = _apply(
            tmp_path, _replace("a.py", "    return 1", "    return json.dumps(os.name)"),
            _replace("a.py", "import os\n", "import json\nimport os\n"))
        assert [r.success for r in results] == [True, True]
        assert "json.dumps" in (tmp_path / "a.py").read_text()

    def test_a_rename_in_two_edits_lands(self, tmp_path):
        """Neither half leaves a working file by itself."""
        (tmp_path / "a.py").write_text("def old():\n    return 1\n\n\nX = old()\n")
        results = _apply(
            tmp_path, _replace("a.py", "def old():", "def new():"),
            _replace("a.py", "X = old()", "X = new()"))
        assert [r.success for r in results] == [True, True]
        assert (tmp_path / "a.py").read_text() == "def new():\n    return 1\n\n\nX = new()\n"

    def test_an_edit_that_stays_wrong_is_still_taken_back(self, tmp_path):
        before = "def a():\n    return 1\n\n\ndef b():\n    return 2\n"
        (tmp_path / "a.py").write_text(before)
        results = _apply(
            tmp_path, _replace("a.py", "    return 1", "    return missing"),
            _replace("a.py", "    return 2", "    return gone"))
        assert [(r.success, r.rolled_back) for r in results] == [(False, True)] * 2
        assert (tmp_path / "a.py").read_text() == before

    def test_the_good_edit_of_a_batch_is_kept(self, tmp_path):
        (tmp_path / "a.py").write_text("def a():\n    return 1\n\n\ndef b():\n    return 2\n")
        results = _apply(
            tmp_path, _replace("a.py", "    return 1", "    return missing"),
            _replace("a.py", "    return 2", "    return 3"))
        assert [r.success for r in results] == [False, True]
        assert (tmp_path / "a.py").read_text().endswith("return 3\n")


class TestQuotedNames:
    MODEL = (
        "from sqlalchemy.orm import Mapped, relationship\n\n\nclass Owner:\n"
        "    naïve = 'é'; pets: Mapped[list[\"Pet\"]] = relationship()\n")

    def test_a_relationship_is_not_an_undefined_name(self, tmp_path):
        assert _undefined_names(self.MODEL) is None
        (tmp_path / "owner.py").write_text(self.MODEL)
        assert undefined_names(str(tmp_path), ["owner.py"]) == []

    def test_a_bare_name_still_is(self, tmp_path):
        (tmp_path / "owner.py").write_text(self.MODEL.replace('"Pet"', "Pet"))
        (tmp_path / "f.py").write_text('def f():\n    return f"{Gone} x"\n')
        assert {(p, n) for p, _l, _c, n in undefined_names(
            str(tmp_path), ["owner.py", "f.py"])} == {("f.py", "Gone"), ("owner.py", "Pet")}


class TestDeletions:
    BEFORE = "a = 1\nlegacy = load_legacy()\nb = 2\n"

    def test_a_missed_deletion_is_not_called_done(self, tmp_path):
        """``replace`` is what stays, so it is in the file either way."""
        (tmp_path / "a.txt").write_text(self.BEFORE)
        (result,) = _apply(tmp_path, _replace(
            "a.txt", "a = 1\n\nlegacy = load_legacy()\n", "a = 1\n"))
        assert not result.success

    def test_a_deletion_made_before_is_done(self, tmp_path):
        (tmp_path / "a.txt").write_text("a = 1\nb = 2\n")
        (result,) = _apply(tmp_path, _replace(
            "a.txt", "a = 1\nlegacy = load_legacy()\n", "a = 1\n"))
        assert result.success and result.no_op

    @pytest.mark.parametrize("search, ok, after", [
        ("  legacy = load_legacy()  \n", True, "a = 1\nb = 2\n"),
        ("legacy = load_legacy()\nmore = load_more()\n", False, BEFORE),
        ("something_else()\n", True, BEFORE),
        ("legacy = load_legacy();\n", True, "a = 1\nb = 2\n"),
    ])
    def test_delete_block(self, tmp_path, search, ok, after):
        (tmp_path / "a.txt").write_text(self.BEFORE)
        (result,) = _apply(tmp_path, PatchBlock(
            OperationType.DELETE_BLOCK, "a.txt", search=search))
        assert result.success is ok
        assert (tmp_path / "a.txt").read_text() == after


    def test_a_line_a_formatter_requoted_is_deleted(self, tmp_path):
        (tmp_path / "a.tsx").write_text('import X from "./X"\nimport Y from "./Y"\n')
        (result,) = _apply(tmp_path, PatchBlock(
            OperationType.DELETE_BLOCK, "a.tsx", search="import X from './X';"))
        assert result.success and not result.no_op
        assert (tmp_path / "a.tsx").read_text() == 'import Y from "./Y"\n'


class TestImports:
    def test_a_name_from_elsewhere_is_not_imported_twice(self, tmp_path):
        f = tmp_path / "a.py"
        src = "from collections.abc import Generator\n\n\ndef g() -> Generator:\n    yield 1\n"
        f.write_text(src)
        assert _inject_missing_typing_imports(str(f)) == 0
        assert f.read_text() == src

    def test_an_import_inside_a_function_is_left_alone(self, tmp_path):
        f = tmp_path / "a.py"
        f.write_text("def g(x: Optional[int]):\n    from typing import Any\n    return Any, x\n")
        assert _inject_missing_typing_imports(str(f)) == 1
        compile(f.read_text(), "a.py", "exec")
        assert f.read_text().startswith("from typing import Optional\n")

    @pytest.mark.parametrize("use, stmt", [
        ("datetime.now()", "from datetime import datetime"),
        ("datetime.datetime.now()", "import datetime"),
        ("datetime.timedelta(1)", "import datetime"),
        ("datetime.date.today()", "import datetime"),
        ("datetime.date(2024, 1, 1)", "import datetime"),
        ("[datetime.now(), datetime.date(NOW)]", "from datetime import datetime"),
    ])
    def test_the_import_goes_under_the_docstring(self, tmp_path, use, stmt):
        f = tmp_path / "a.py"
        f.write_text(f'"""Doc."""\nfrom __future__ import annotations\n\nX = {use}\n')
        block = _try_missing_import({
            "file": "a.py", "line": 4, "error_code": "NameError",
            "message": "NameError: name 'datetime' is not defined"}, str(tmp_path))
        (result,) = _apply(tmp_path, block)
        assert result.success
        assert f.read_text().splitlines()[:3] == [
            '"""Doc."""', "from __future__ import annotations", stmt]


class TestWhatTheModelWasShown:
    def test_a_partial_read_is_not_drift(self, tmp_path):
        (tmp_path / "a.txt").write_text("".join(f"line {i}\n" for i in range(50)))
        seen: dict[str, str] = {}
        graph._note_file_shown(seen, str(tmp_path), str(tmp_path / "a.txt"))
        graph._note_file_shown(seen, str(tmp_path), "gone.txt")
        assert seen == {"a.txt": sha256_file_bytes(str(tmp_path / "a.txt"))}
        (result,) = _apply(
            tmp_path, _replace("a.txt", "line 3\n", "line three\n"),
            files_seen_by_llm=seen, enforce_read_before_edit=True)
        assert result.success
        (result,) = _apply(
            tmp_path, _replace("./a.txt", "line 4\n", "line four\n"),
            files_seen_by_llm={"a.txt": sha256_file_bytes(str(tmp_path / "a.txt"))},
            enforce_read_before_edit=True)
        assert result.success and result.file == "a.txt"

    def test_the_loop_keeps_what_the_prompt_showed(self, tmp_path):
        """The stored map, from an earlier turn, does not replace it."""
        (tmp_path / "a.txt").write_text("x\n" * 9)

        class _Gateway:
            calls = [[{"name": "read_file", "id": "1", "input": {
                "file_path": "a.txt", "start_line": 1, "end_line": 2}}], []]

            async def dispatch(self, **_kw):
                return type("R", (), {
                    "content": "", "tool_calls": self.calls.pop(0)})(), 1.0

        *_rest, seen = asyncio.run(graph._patching_tool_loop(
            gateway=_Gateway(), messages=[], budget=1.0, workspace=str(tmp_path),
            use_tools=True, tools=[], files_seen={"shown.py": "now"},
            state={"loop_counter": {"files_seen_by_llm": {"shown.py": "then"}}}))
        assert seen == {
            "shown.py": "now", "a.txt": sha256_file_bytes(str(tmp_path / "a.txt"))}

    @pytest.mark.parametrize("args, lines", [
        ({"start_line": 3}, " 3| c\n 4| d"),
        ({"end_line": 2}, " 1| a\n 2| b"),
        ({"start_line": 2, "end_line": 3}, " 2| b\n 3| c"),
    ])
    def test_a_read_from_a_line_goes_to_the_end(self, tmp_path, args, lines):
        (tmp_path / "a.txt").write_text("a\nb\nc\nd\n")
        dsl = tool_call_to_dsl({"name": "read_file", "input": {"file_path": "a.txt", **args}})
        shown = graph._resolve_read_blocks(parse_read_blocks(dsl), str(tmp_path))
        assert f"```\n{lines}\n```" in shown

    def test_an_empty_file_is_there(self, tmp_path):
        (tmp_path / "a.py").write_text("")
        shown = graph._resolve_read_blocks([("a.py", None)], str(tmp_path))
        assert "exists and is empty" in shown and "not found" not in shown


def test_what_a_story_still_has_to_write(tmp_path):
    from harness import app_shell

    (tmp_path / "done.py").write_text("x = 1\n")
    (tmp_path / "Form.tsx").write_text("x")
    (tmp_path / "shell.py").write_text("")
    (tmp_path / app_shell.MANIFEST).parent.mkdir()
    (tmp_path / app_shell.MANIFEST).write_text(
        json.dumps({"shell.py": app_shell._digest(str(tmp_path / "shell.py"))}))
    state = {"story_scope_files": [
        "done.py", "Form.jsx", "shell.py", "new.py", "tests/test_new.py"]}
    assert graph._planned_files_unwritten(state, str(tmp_path)) == ["shell.py", "new.py"]
    (tmp_path / "shell.py").write_text("y = 2\n")
    assert graph._planned_files_unwritten(state, str(tmp_path)) == ["new.py"]


def test_a_cap_on_findings_keeps_the_worst():
    found = [{"severity": s} for s in ("low", "medium", "Critical", "high", "low")]
    assert [f["severity"] for f in graph._worst_first(found)] == [
        "Critical", "high", "medium", "low", "low"]
