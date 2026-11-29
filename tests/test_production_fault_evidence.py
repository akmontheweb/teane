"""A failure the APPLICATION caused must never be declared an unsatisfiable test.

lumina 01a1de20 (run 16, 2026-11-15) ended 0/16 on ``unsatisfiable_test`` 6/6
against ``tests/acceptance/test_story_001_acceptance.py`` — a test that was
right. Two production defects were behind it:

* ``birthdays.py`` raised ``HTTPException(detail=<error envelope>)``, so the
  framework wrapped the envelope: ``{"detail":{"error":{...}}}``. The test read
  ``body["error"]`` per the contract and got ``KeyError: 'error'``.
* the route's ``except Exception`` turned a real crash into a generic
  ``{"code":"APP_ERROR","message":"Internal server error"}`` 500 and threw the
  traceback away, so repair had nothing to work from.

Repair declined the UNSATISFIABLE_TEST offer four times — correctly — and the
declined-offer floor declared the test unsatisfiable on its behalf anyway; the
judge's contradiction ruling did the same once. These tests pin both halves of
the fix: the evidence gate on every test-blaming path, and the plugin layer
that recovers the swallowed traceback.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from harness import graph as g
from harness import sandbox as sb




# --------------------------------------------------------------------------
# Plugin layer — the swallowed traceback reaches the diagnostic.
# --------------------------------------------------------------------------

APP = '''
class AppError(Exception):
    pass


def load(key):
    return {"a": 1}[key]


def route(key):
    try:
        return load(key)
    except ValueError:
        raise AppError("bad value")
    except Exception as exc:
        raise AppError("Internal server error") from exc


def narrow(text):
    try:
        return int(text)
    except ValueError:
        return -1


def tolerant(key):
    try:
        return load(key)
    except Exception:
        return None
'''

TESTS = '''
from app.svc import narrow, route, tolerant


def test_route():
    assert route("zzz") == 1


def test_narrow():
    assert narrow("q") == 5


def test_tolerant_passes():
    assert tolerant("zzz") is None
'''

PLUGIN_DIR = os.path.join(os.path.dirname(g.__file__), "pytest_plugins")

needs_monitoring = pytest.mark.skipif(
    not hasattr(sys, "monitoring"), reason="sys.monitoring needs Python 3.12+",
)


def _run_toy(tmp_path, **env):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "__init__.py").write_text("")
    (tmp_path / "app" / "svc.py").write_text(textwrap.dedent(APP))
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text(textwrap.dedent(TESTS))
    full_env = {
        **os.environ,
        "PYTHONPATH": f"{PLUGIN_DIR}{os.pathsep}{tmp_path}",
        "PYTEST_ADDOPTS": "",
        **env,
    }
    full_env.pop("TEANE_DIAGNOSTICS", None)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "teane_diagnostics",
         "-p", "no:cacheprovider", "-q", "--tb=long", "tests"],
        cwd=tmp_path, env=full_env, capture_output=True, text=True,
        timeout=120,
    )
    return proc.stdout + proc.stderr


@needs_monitoring
class TestThePluginRecoversTheSwallowedTraceback:
    def test_a_broad_catch_reports_the_real_exception(self, tmp_path):
        out = _run_toy(tmp_path)
        assert "exception swallowed by application code: KeyError: 'zzz'" in out
        assert "caught by broad `except Exception` at app/svc.py:" in out
        # The real raise site, which the response body never carried.
        assert 'File "app/svc.py", line 7, in load' in out

    def test_a_narrow_handler_is_not_reported(self, tmp_path):
        out = _run_toy(tmp_path)
        assert "ValueError" not in out.split("test_narrow", 1)[-1].split(
            "short test summary", 1)[0].replace("except ValueError", "")

    def test_a_passing_test_reports_nothing(self, tmp_path):
        out = _run_toy(tmp_path)
        assert out.count("exception swallowed by application code") == 1
        assert "2 failed, 1 passed" in out

    def test_zero_disables_it(self, tmp_path):
        out = _run_toy(tmp_path, TEANE_SWALLOWED_MAX="0")
        assert "exception swallowed by application code" not in out
        assert "2 failed, 1 passed" in out

    def test_the_traceback_cap_applies(self, tmp_path):
        out = _run_toy(tmp_path, TEANE_SWALLOWED_TB_LINES="3")
        assert "line(s) elided" in out



class TestTheCapsComeFromConfig:
    def test_sandbox_config_reaches_the_plugin_env(self, tmp_path):
        ex = sb.SandboxExecutor(
            str(tmp_path), backend=sb.BareBackend(),
            sandbox_config={
                "swallowed_exception_report_max": 4,
                "swallowed_exception_traceback_lines": 12,
            },
        )
        assert ex.extra_env["TEANE_SWALLOWED_MAX"] == "4"
        assert ex.extra_env["TEANE_SWALLOWED_TB_LINES"] == "12"

    def test_an_explicit_env_wins(self, tmp_path):
        ex = sb.SandboxExecutor(
            str(tmp_path), backend=sb.BareBackend(),
            extra_env={"TEANE_SWALLOWED_MAX": "1"},
            sandbox_config={"swallowed_exception_report_max": 4},
        )
        assert ex.extra_env["TEANE_SWALLOWED_MAX"] == "1"

    def test_the_keys_are_known_and_typed(self):
        from harness import cli
        assert "swallowed_exception_report_max" in cli._KNOWN_NESTED_KEYS["sandbox"]
        assert "swallowed_exception_traceback_lines" in cli._KNOWN_NESTED_KEYS["sandbox"]
