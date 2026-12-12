"""The empty application laid down before a new build's first story."""

from __future__ import annotations

import asyncio
import json
import types

import pytest

from harness import app_shell, appbuild, graph
from harness.patcher import TextPatcher

_APP = appbuild.APP_ROOT_FILE


def _architecture(*paths):
    return ("# Architecture\n\n```json\n"
            + json.dumps({"files": [{"path": p, "purpose": "x"} for p in paths]})
            + "\n```\n")


_BOTH = _architecture("server/app/main.py", _APP)


def test_the_shell_is_the_shape_the_harness_builds(tmp_path):
    written = app_shell.seed(str(tmp_path), _BOTH)
    shape, why = appbuild.detect_shape(str(tmp_path))
    assert shape is not None, why
    assert shape.is_factory and shape.has_client
    for path in ("server/app/clock.py", _APP, "client/src/main.tsx",
                 "client/index.html", "Dockerfile"):
        assert path in written
    assert app_shell.placeholders(str(tmp_path)) == ["server/app/main.py", _APP]
    # The merged manifest is what was recorded, not the stub.
    assert app_shell.untouched(str(tmp_path), "client/package.json")


def test_a_second_call_writes_nothing(tmp_path):
    assert app_shell.seed(str(tmp_path), _BOTH)
    assert app_shell.seed(str(tmp_path), _BOTH) == []


def test_the_shell_clock_is_one_the_tests_can_pin(tmp_path):
    from harness import acceptance_gen

    app_shell.seed(str(tmp_path), _BOTH)
    found = acceptance_gen.discover_clock_override(str(tmp_path))
    assert found["module"] == "server.app.clock"


@pytest.mark.parametrize("architecture, existing", [
    (_architecture("server/main.py", "client/src/index.tsx"), None),
    (_BOTH, ("server/api.py", "client/src/pages/Home.tsx")),
])
def test_another_layout_or_existing_code_is_left_alone(tmp_path, architecture, existing):
    for rel in existing or ():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1\n")
    assert app_shell.seed(str(tmp_path), architecture) == []


def test_create_file_replaces_only_an_untouched_file(tmp_path):
    app_shell.seed(str(tmp_path), _BOTH)
    patcher = TextPatcher(str(tmp_path))
    first = asyncio.run(patcher.create_file(
        "server/app/main.py", "def create_app():\n    return 1"))
    assert first.success, first.error
    assert "return 1" in (tmp_path / "server/app/main.py").read_text()
    assert app_shell.placeholders(str(tmp_path)) == [_APP]
    second = asyncio.run(patcher.create_file(
        "server/app/main.py", "import os\n\nVALUE = os.sep * 40\n"))
    assert not second.success


def test_pages_nobody_mounted_do_not_build_green(tmp_path):
    app_shell.seed(str(tmp_path), _BOTH)
    assert app_shell.unmounted(str(tmp_path)) == []
    page = tmp_path / "client/src/pages/Home.tsx"
    page.parent.mkdir(parents=True)
    page.write_text("export default function Home() { return null }\n")
    (found,) = asyncio.run(graph._client_build_gate(str(tmp_path), "", {}, {}, {}))
    assert found["error_code"] == "APP_NOT_MOUNTED" and "Home.tsx" in found["message"]
    (tmp_path / _APP).write_text("export default function App() { return null }\n")
    assert app_shell.unmounted(str(tmp_path)) == []


def test_an_unfilled_file_still_counts_as_missing(tmp_path):
    from harness import lintgate

    app_shell.seed(str(tmp_path), _BOTH)
    docs = tmp_path / "docs"
    docs.mkdir()
    layout = {"workspace_layout": {"roots": [{"path": "client", "stack": "react"}]}}
    (docs / "SPEC_ARCHITECTURE.md").write_text(
        _BOTH + "\n```json\n" + json.dumps(layout) + "\n```\n")
    found = asyncio.run(lintgate._run_inventory_post_patch_check(
        str(tmp_path), {"workspace_path": str(tmp_path)}))
    assert sorted(d.file for d in found) == [_APP, "server/app/main.py"]


def _state(tmp_path, **config):
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "SPEC_ARCHITECTURE.md").write_text(_BOTH)
    return {"workspace_path": str(tmp_path), "flow": "build",
            "harness_config": {"build": config}, "session_id": "s"}


@pytest.fixture
def sandbox(monkeypatch):
    ran: list[str] = []
    outcome = types.SimpleNamespace(exit_code=0, raw_output="", timed_out=False)

    class _Executor:
        def __init__(self, **_kwargs):
            pass

        async def run(self, command):
            ran.append(command)
            return outcome

    async def _locks(*_a, **_k):
        return []

    async def _gate(*_a, **_k):
        return []

    monkeypatch.setattr("harness.sandbox.SandboxExecutor", _Executor)
    monkeypatch.setattr(appbuild, "ensure_locks", _locks)
    monkeypatch.setattr(graph, "_client_build_gate", _gate)
    return ran, outcome


def test_the_shell_is_installed_and_started(tmp_path, sandbox):
    ran, _outcome = sandbox
    assert asyncio.run(graph._ensure_app_shell(_state(tmp_path))) == []
    (command,) = ran
    assert "create_app()" in command and "pip install" in command


def test_a_shell_that_does_not_start_is_reported_not_raised(tmp_path, sandbox):
    _ran, outcome = sandbox
    outcome.exit_code, outcome.raw_output = 1, "ModuleNotFoundError: fastapi"
    (problem,) = asyncio.run(graph._ensure_app_shell(_state(tmp_path)))
    assert "did not start" in problem


@pytest.mark.parametrize("change", [
    {"flow": "patch"}, {"harness_config": {}},
    {"harness_config": {"build": {"app_shell": False}}},
])
def test_when_no_shell_is_written(tmp_path, sandbox, change):
    state = {**_state(tmp_path), **change}
    asyncio.run(graph._ensure_app_shell(state))
    assert not (tmp_path / "server").exists()


# -- What an independent review found ------------------------------------------


def test_the_start_command_passes_the_command_validator():
    from harness.security import CommandValidator

    install = graph._uv_venv_prefix() + " && uv pip install -r server/requirements.lock"
    CommandValidator().validate_or_raise(f"{install} && {graph._START_SHELL_COMMAND}")


@pytest.mark.parametrize("path", [
    "client/src/main.tsx", "client/src/index.css", "client/index.html",
    "client/tailwind.theme.js",
])
def test_a_story_may_still_write_the_client_entry_files(tmp_path, path):
    app_shell.seed(str(tmp_path), _BOTH)
    result = asyncio.run(TextPatcher(str(tmp_path)).create_file(path, "/* mine */"))
    assert result.success, result.error


def test_the_shell_is_nobodys_work(tmp_path):
    from harness import screen_criteria, screen_probe

    app_shell.seed(str(tmp_path), _BOTH)
    ws = str(tmp_path)
    assert not graph._workspace_has_source_files(ws)
    assert screen_probe.applicability(ws) == (None, "no frontend yet")
    assert screen_criteria.missing_screen_files(ws, [_APP], []) == [_APP]
    scope = ["server/app/main.py", _APP]
    state = {"current_story_id": "STORY-1", "story_scope_files": scope}
    assert graph._story_scope_files_uncovered(state, ws, []) == scope
    assert "server/app/clock.py" in app_shell.files(ws)
    assert app_shell.MANIFEST in app_shell.files(ws)
    (tmp_path / _APP).write_text("export default function App() { return null }\n")
    assert graph._workspace_has_source_files(ws)
    assert graph._story_scope_files_uncovered(state, ws, []) == []


def test_a_batch_that_wrote_nothing_recovers_no_files(tmp_path):
    import sqlite3

    from harness import story_loop

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE batches (id INTEGER, started_at TEXT)")
    conn.execute("INSERT INTO batches VALUES (1, '2000-01-01T00:00:00Z')")
    app_shell.seed(str(tmp_path), _BOTH)
    assert story_loop._recover_batch_files(str(tmp_path), conn, 1) == []
    (tmp_path / "server/app/models.py").write_text("X = 1\n")
    assert story_loop._recover_batch_files(str(tmp_path), conn, 1) == [
        "server/app/models.py"]


def test_a_run_that_never_wrote_the_app_is_partial(tmp_path):
    from harness import cli

    app_shell.seed(str(tmp_path), _BOTH)
    final = {"node_state": {}}
    cli._report_unwritten_app(final, str(tmp_path), "build")
    assert final["node_state"]["app_unwritten"] == ["server/app/main.py", _APP]
    assert cli._resolve_cli_exit_code(
        graph_exit_code=0, final_state=final) == cli.EXIT_PARTIAL_SUCCESS


def test_a_test_helper_is_not_an_unmounted_page(tmp_path):
    app_shell.seed(str(tmp_path), _BOTH)
    (tmp_path / "client/src/test-utils.tsx").write_text("export const x = 1\n")
    assert app_shell.unmounted(str(tmp_path)) == []


@pytest.mark.parametrize("formatted", [
    "export default function App() {\n  return <main />;\n}\n",
    "export default function App() {\n    return <main />\n}\n",
])
def test_a_formatter_does_not_write_the_app(tmp_path, formatted):
    app_shell.seed(str(tmp_path), _BOTH)
    (tmp_path / _APP).write_text(formatted)
    assert _APP in app_shell.placeholders(str(tmp_path))


def test_shell_files_are_committed_but_not_counted_as_written(tmp_path):
    from harness import cli

    app_shell.seed(str(tmp_path), _BOTH)
    paths = cli._git_paths(["server/app/models.py"], str(tmp_path))
    assert {"server/app/models.py", _APP, "server/app/clock.py",
            app_shell.MANIFEST} <= set(paths)
    # So the story that writes App.tsx has it in its batch.
    state = {"current_batch_id": 2, "modified_files": ["server/app/models.py"]}
    assert graph._extend_batch_scope(state, [_APP]) == [_APP]


def test_what_a_story_still_has_to_write(tmp_path):
    from harness import screen_criteria

    app_shell.seed(str(tmp_path), _BOTH)
    ws = str(tmp_path)
    planned = "client/src/components/Shell.tsx"
    assert screen_criteria.missing_screen_files(
        ws, [planned], [app_shell.MANIFEST]) == [planned]
    state = {"current_story_id": "STORY-1",
             "story_scope_files": ["client/vite.config.ts", "client/src/Dash.tsx"]}
    assert graph._story_scope_files_uncovered(state, ws, []) != []
    # The shell's finished files are there to be used, not written again.
    state["story_scope_files"] = ["server/app/clock.py"]
    assert graph._story_scope_files_uncovered(state, ws, []) == []


def test_a_component_with_test_in_its_name_is_a_component(tmp_path):
    app_shell.seed(str(tmp_path), _BOTH)
    for name in ("LatestList.tsx", "SetupWizard.tsx"):
        (tmp_path / "client/src" / name).write_text("export const x = 1\n")
    assert app_shell.unmounted(str(tmp_path)) == [
        "client/src/LatestList.tsx", "client/src/SetupWizard.tsx"]


@pytest.mark.parametrize("scope, owed", [
    # A file the shell wrote does not stand in for the ones never written.
    (["server/requirements.txt", "server/app/models.py"], 2),
    (["server/app/__init__.py", "server/app/routes/items.py"], 1),
    (["client/package.json", "client/src/pages/Dashboard.tsx"], 2),
    (["server/requirements.txt"], 1),
    # The harness's own files are not the story's to write.
    (["Makefile"], 0),
    (["Dockerfile", ".dockerignore"], 0),
    (["client/vite.config.ts", "client/tailwind.config.js"], 0),
])
def test_a_story_that_wrote_nothing(tmp_path, scope, owed):
    app_shell.seed(str(tmp_path), _BOTH)
    state = {"current_story_id": "STORY-1", "story_scope_files": scope}
    assert len(graph._story_scope_files_uncovered(state, str(tmp_path), [])) == owed


def test_an_ignored_file_does_not_lose_the_commit(tmp_path):
    import subprocess

    from harness.security import GitGuardian

    def git(*args):
        return subprocess.run(["git", "-C", str(tmp_path), *args],
                              capture_output=True, text=True, check=True).stdout

    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    (tmp_path / ".gitignore").write_text(".teane/\n")
    app_shell.seed(str(tmp_path), _BOTH)
    guardian = GitGuardian(str(tmp_path))
    assert guardian.commit_all_changes("s", [".teane/shell.json", _APP], 0)
    assert _APP in git("show", "--name-only", "--format=", "HEAD")
    assert guardian.commit_all_changes("s", [".teane/shell.json"], 0)


def test_the_shells_entry_files_are_built(tmp_path):
    from harness import screen_criteria

    app_shell.seed(str(tmp_path), _BOTH)
    ws, main = str(tmp_path), "client/src/main.tsx"
    assert screen_criteria.missing_screen_files(ws, [main], []) == []
    assert screen_criteria.missing_screen_files(ws, [_APP], []) == [_APP]
    state = {"current_story_id": "STORY-1",
             "story_scope_files": [main, "client/src/index.css", "client/index.html"]}
    assert graph._story_scope_files_uncovered(state, ws, []) == []
