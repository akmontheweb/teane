"""Repair is shown lint findings that are so, at the moment it is shown them.

Found reading the code base (2026-12-16): files of stories not yet built were
reported missing, ``import App from "./App"`` unresolved beside ``App.tsx``,
and the list stayed as it was however repair changed the files.
"""

import asyncio

import pytest

from harness import lintgate, story_loop, story_state
from harness.patcher import sha256_file_bytes
from harness.web_asset_scan import scan_web_asset_references

ARCH = """# Architecture

```json
{"files": [{"path": "client/index.html", "kind": "html"},
 {"path": "client/src/Now.tsx", "kind": "tsx"}, {"path": "client/src/Form.jsx", "kind": "jsx"},
 {"path": "client/src/Later.tsx", "kind": "tsx"}]}
```
"""


@pytest.fixture
def ws(tmp_path):
    for path, text in {
        "index.html": "<html></html>\n", "client/index.html": "<html></html>\n", "client/src/Form.tsx": "export {}\n",
        "docs/SPEC_ARCHITECTURE.md": ARCH,
    }.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    return tmp_path


def _state(ws, **extra):
    return {"workspace_path": str(ws), "session_id": "s", "story_batch_size": 1, **extra}


def test_a_later_story_s_file_is_not_missing(ws):
    app = story_state.app_name_for_workspace(str(ws))
    conn = story_state.open_story_db()
    story_state.ensure_feature(conn, app, "f", name="f")
    story_state.create_stories(conn, app, [
        {"title": "now", "feature": "f",
         "scope_files": ["client/src/Now.tsx", "client/src/Form.jsx"]},
        {"title": "later", "feature": "f", "scope_files": ["client/src/Later.tsx"]}])
    conn.close()
    batch = story_loop.batch_planner_node(_state(ws))["current_batch_id"]
    found = asyncio.run(lintgate._run_inventory_post_patch_check(
        str(ws), _state(ws, current_batch_id=batch)))
    # ``Form.jsx`` was written as ``Form.tsx``.
    assert [d.file for d in found] == ["client/src/Now.tsx"]


def test_an_import_needs_no_extension(tmp_path):
    src = tmp_path / "src"
    (src / "pages").mkdir(parents=True)
    for name in ("App.tsx", "api.ts", "pages/index.ts"):
        (src / name).write_text("export {}\n")
    (src / "main.tsx").write_text(
        'import App from "./App"\nimport * as api from "./api.js"\n'
        'import { Home } from "./pages"\nimport Gone from "./Gone"\n')
    found = scan_web_asset_references(str(tmp_path), ["src/main.tsx"])
    assert [d.raw_reference for d in found] == ["./Gone"]


def test_a_repaired_finding_is_not_shown_again(ws):
    main, other = ws / "client/src/main.tsx", ws / "client/src/other.tsx"
    main.write_text('import Gone from "./Gone"\n')
    other.write_text("let x\n")
    files = ["client/src/main.tsx", "client/src/other.tsx"]
    gate = {"tool_errors": [
        {"file": f, "sha256": sha256_file_bytes(str(ws / f)), "text": f"{f}: prefer const"}
        for f in files]}
    state = _state(ws, modified_files=files, node_state={"lintgate": gate})

    texts, refs = asyncio.run(lintgate.errors_now(state))
    assert sum("prefer const" in t for t in texts) == 2
    assert [r["raw_reference"] for r in refs] == ["./Gone"]
    assert any("Now.tsx" in t for t in texts)

    main.write_text("const ok = 1\nexport default ok\n")
    (ws / "client/src/Now.tsx").write_text("export {}\n")
    (ws / "client/src/Later.tsx").write_text("export {}\n")
    texts, refs = asyncio.run(lintgate.errors_now(state))
    assert texts == ["client/src/other.tsx: prefer const"] and refs == []


def test_formatting_a_file_is_not_drift(tmp_path, monkeypatch):
    """The edit that follows is checked against the formatted file."""
    (tmp_path / "a.py").write_text("x = 1\n")

    async def _format(argv, **_kw):
        if "format" in argv:
            (tmp_path / "a.py").write_text("x = 2\n")
        return 0, b"", b"", False

    monkeypatch.setattr("harness.sandbox.run_subprocess_kill_on_timeout", _format)
    monkeypatch.setattr(lintgate, "is_tool_available", lambda _c: True)
    monkeypatch.setattr(
        lintgate, "_classify_files_by_git_status", lambda files, _ws: (set(files), set()))
    out = asyncio.run(lintgate.lintgate_node(_state(
        tmp_path, modified_files=["a.py"],
        loop_counter={"files_seen_by_llm": {"a.py": "before"}, "n": 1})))
    assert out["loop_counter"] == {
        "n": 1, "files_seen_by_llm": {"a.py": sha256_file_bytes(str(tmp_path / "a.py"))}}


def test_a_planned_stylesheet_is_not_its_component(tmp_path):
    from harness.lintgate import _same_file_other_extension

    (tmp_path / "App.tsx").write_text("x")
    assert _same_file_other_extension(str(tmp_path), "App.jsx")
    assert not _same_file_other_extension(str(tmp_path), "App.css")
