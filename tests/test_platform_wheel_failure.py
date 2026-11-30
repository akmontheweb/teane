"""A dependency with no wheel for the sandbox is optional, not a version to re-pin.

lumina runs 01a22794 and 01a22868 (2026-11-29). The spec required encryption at
rest, so the generated app depended on ``sqlcipher3-binary``. The build sandbox
is a Linux container whose architecture is the host's — aarch64 on Apple
Silicon — and that release publishes x86_64 wheels only. ``uv pip install``
failed, no module imported, and every acceptance criterion was blocked by a
dependency. The repair model was shown uv's own message and the platform hint,
and spent rounds on versions and on files that were not the problem, because
nothing told it the answer: make the dependency optional and fall back.

Two layers, both pinned here:

* generation: ``skills/python_native_dependencies.md`` is loaded for Python
  workspaces, so the app is written with the optional pattern from the start;
* repair: the smoke check turns uv's resolver failure into one diagnostic that
  names the package, the sandbox platform and the remedy.
"""

from __future__ import annotations

import asyncio
import pathlib
import types

import pytest

from harness import graph

# Real uv output (from the run's debug dump).
UV_OUTPUT = """\
Using CPython 3.12.14
Creating virtual environment at: /tmp/teane-venv
Using Python 3.12.14 environment at: /tmp/teane-venv
  × No solution found when resolving dependencies:
  ╰─▶ Because sqlcipher3-binary==0.5.4 has no wheels with a matching
      platform tag (e.g., `manylinux_2_35_aarch64`) and you require
      sqlcipher3-binary==0.5.4, we can conclude that your requirements are
      unsatisfiable.

hint: Wheels are available for `sqlcipher3-binary` (v0.5.4) on the following platforms: `manylinux_2_17_x86_64`, `manylinux2014_x86_64`
"""

EMPTY_VERSION_SET = """\
  × No solution found when resolving dependencies:
  ╰─▶ Because you require pdfminer-six ∅ and you require
      pdfminer.six, we can conclude that your requirements are unsatisfiable.
"""


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "app"
    (root / "server" / "app").mkdir(parents=True)
    (root / "server" / "__init__.py").write_text("")
    (root / "server" / "app" / "__init__.py").write_text("")
    (root / "server" / "app" / "main.py").write_text("x = 1\n")
    (root / "server" / "requirements.txt").write_text(
        "fastapi>=0.110\n# encryption\nsqlcipher3-binary==0.5.4\nuvicorn\n"
    )
    return root


class TestTheDiagnostic:
    def test_it_names_the_package_the_platform_and_what_is_supported(self, ws):
        d = graph._platform_wheel_failure_diagnostic(UV_OUTPUT, str(ws))
        assert d["error_code"] == "DEPENDENCY_NO_PLATFORM_WHEEL"
        assert d["package"] == "sqlcipher3-binary" and d["version"] == "0.5.4"
        assert d["sandbox_platform"] == "manylinux_2_35_aarch64"
        assert "manylinux_2_17_x86_64" in d["message"]
        assert "manylinux2014_x86_64" in d["message"]

    def test_it_anchors_on_the_manifest_line_that_declares_it(self, ws):
        d = graph._platform_wheel_failure_diagnostic(UV_OUTPUT, str(ws))
        assert d["file"] == "server/requirements.txt" and d["line"] == 3
        assert "server/requirements.txt:3" in d["message"]

    def test_it_states_the_remedy_not_just_the_problem(self, ws):
        msg = graph._platform_wheel_failure_diagnostic(UV_OUTPUT, str(ws))["message"]
        assert "not a version-range problem" in msg
        assert "Do NOT leave `sqlcipher3-binary` as an unconditional requirement" in msg
        assert "try/except ImportError" in msg
        assert "`auto`" in msg and "`required`" in msg and "`off`" in msg
        assert "plain SQLite" in msg

    def test_a_missing_manifest_still_yields_a_diagnostic(self, tmp_path):
        d = graph._platform_wheel_failure_diagnostic(UV_OUTPUT, str(tmp_path))
        assert d is not None and d["package"] == "sqlcipher3-binary"
        assert d["line"] == 0

    def test_a_different_resolver_failure_is_not_claimed(self, ws):
        # uv's empty-version-set message has its own hint; this must not
        # swallow it.
        assert graph._platform_wheel_failure_diagnostic(EMPTY_VERSION_SET, str(ws)) is None

    @pytest.mark.parametrize("text", ["", "ModuleNotFoundError: No module named 'x'",
                                      "error: Failed to install foo  Permission denied"])
    def test_ordinary_failures_are_not_claimed(self, ws, text):
        assert graph._platform_wheel_failure_diagnostic(text, str(ws)) is None

    def test_the_abi_tag_variant_is_recognised(self, ws):
        text = UV_OUTPUT.replace("matching\n      platform tag", "matching\n      Python ABI tag")
        d = graph._platform_wheel_failure_diagnostic(text, str(ws))
        assert d is not None and d["package"] == "sqlcipher3-binary"


class _FakeExecutor:
    output = UV_OUTPUT

    def __init__(self, **kwargs):
        pass

    async def run(self, cmd):
        return types.SimpleNamespace(
            exit_code=1, raw_output=type(self).output, timed_out=False,
            elapsed_seconds=1.0,
        )


class TestThroughTheSmokeCheck:
    def _run(self, ws, monkeypatch, output):
        import harness.sandbox as sandbox

        _FakeExecutor.output = output
        monkeypatch.setattr(sandbox, "SandboxExecutor", _FakeExecutor)
        return asyncio.run(graph._run_prod_import_smoke_check(
            str(ws), {}, True, "uv pip install -r server/requirements.txt", "sess",
        ))

    def test_one_specific_diagnostic_replaces_the_coarse_catch_all(self, ws, monkeypatch):
        diags = self._run(ws, monkeypatch, UV_OUTPUT)
        assert [d["error_code"] for d in diags] == ["DEPENDENCY_NO_PLATFORM_WHEEL"]
        assert diags[0]["file"] == "server/requirements.txt"
        # uv's own text is still there for the model to read.
        assert "No solution found" in diags[0]["message"]

    def test_an_empty_version_set_still_gets_its_own_hint(self, ws, monkeypatch):
        diags = self._run(ws, monkeypatch, EMPTY_VERSION_SET)
        assert [d["error_code"] for d in diags] == ["UV_VERSION_CONSTRAINT_EMPTY"]

    def test_an_unrecognised_failure_is_still_the_coarse_diagnostic(self, ws, monkeypatch):
        diags = self._run(ws, monkeypatch, "error: something else went wrong")
        assert [d["error_code"] for d in diags] == ["PROD_IMPORT_SMOKE"]


class TestTheGenerationTimeRule:
    SKILL = pathlib.Path(graph.__file__).parent / "skills" / "python_native_dependencies.md"

    def test_it_loads_for_a_python_workspace(self):
        text = graph._load_skills_markdown(
            str(self.SKILL.parent), workspace_tags={"python", "fastapi"},
        )
        assert "native-extension dependencies must be optional" in text
        assert "platform_machine" in text and "try:" in text

    def test_it_does_not_load_for_a_workspace_with_no_python(self):
        text = graph._load_skills_markdown(
            str(self.SKILL.parent), workspace_tags={"node", "react"},
        )
        assert "native-extension dependencies must be optional" not in text

    def test_it_fits_the_per_file_cap_so_nothing_is_truncated(self):
        # _load_skills_markdown truncates at 4000 characters; the pattern at
        # the end is the part that matters most.
        body = self.SKILL.read_text()
        assert len(body) < 4000
        text = graph._load_skills_markdown(
            str(self.SKILL.parent), workspace_tags={"python"},
        )
        assert 'return create_engine(f"sqlite:///{path}")' in text

    def test_it_ships_in_the_wheel(self):
        pyproject = (pathlib.Path(graph.__file__).parents[1] / "pyproject.toml").read_text()
        assert '"skills/*.md"' in pyproject
