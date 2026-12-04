"""The client's entry files, and who owns the application root.

lumina 01a23d2a: story scopes named pages and components, never the shell, so
the first frontend build failed on a missing ``index.html``.
"""

from __future__ import annotations

import json

from harness import appbuild
from harness.graph import _story_app_root


def _client(tmp_path, **files):
    (tmp_path / "client" / "src").mkdir(parents=True, exist_ok=True)
    (tmp_path / "client" / "package.json").write_text(json.dumps({"name": "x"}))
    for rel, body in files.items():
        (tmp_path / "client" / rel.replace("__", "/")).write_text(body)


class TestSeeding:
    def test_missing_entry_files_are_written_but_not_the_app(self, tmp_path):
        _client(tmp_path)
        changed = appbuild.sync_client_files(str(tmp_path))
        assert set(appbuild.ENTRY_FILES) <= set(changed)
        assert not (tmp_path / appbuild.APP_ROOT_FILE).exists()
        assert appbuild.entry_files_present(str(tmp_path)) == list(appbuild.ENTRY_FILES)

    def test_they_are_the_applications_not_the_harness(self, tmp_path):
        _client(tmp_path)
        appbuild.sync_client_files(str(tmp_path))
        assert not set(appbuild.ENTRY_FILES) & set(appbuild.OWNED_PATHS)
        main = tmp_path / "client" / "src" / "main.tsx"
        main.write_text("// extended\n")
        appbuild.sync_client_files(str(tmp_path))
        assert main.read_text() == "// extended\n"

    def test_an_existing_entry_with_another_name_is_pointed_at(self, tmp_path):
        _client(tmp_path, **{"src__index.tsx": "export {}\n"})
        appbuild.sync_client_files(str(tmp_path))
        assert 'src="/src/index.tsx"' in (tmp_path / "client" / "index.html").read_text()
        assert not (tmp_path / "client" / "src" / "main.tsx").exists()

    def test_the_models_own_page_decides_what_else_is_needed(self, tmp_path):
        _client(tmp_path, **{
            "index.html": '<script type="module" src="./src/boot.ts"></script>'})
        appbuild.sync_client_files(str(tmp_path))
        assert not (tmp_path / "client" / "src" / "main.tsx").exists()
        assert not (tmp_path / "client" / "src" / "index.css").exists()

    def test_a_models_main_without_css_gets_none(self, tmp_path):
        _client(tmp_path, **{"src__main.tsx": "import './styles.css'\n"})
        appbuild.sync_client_files(str(tmp_path))
        assert not (tmp_path / "client" / "src" / "index.css").exists()


class TestApplicationRootOwnership:
    def _state(self, tmp_path, flow="build"):
        return {"workspace_path": str(tmp_path), "flow": flow}

    def test_a_ui_story_owns_it(self, tmp_path):
        root = _story_app_root(
            self._state(tmp_path), ["client/src/pages/Home.tsx"])
        assert root == appbuild.APP_ROOT_FILE

    def test_a_server_story_does_not(self, tmp_path):
        assert _story_app_root(self._state(tmp_path), ["server/app/main.py"]) == ""

    def test_not_in_a_repository_the_harness_did_not_build(self, tmp_path):
        state = self._state(tmp_path, flow="patch")
        assert _story_app_root(state, ["client/src/pages/Home.tsx"]) == ""
