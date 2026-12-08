"""The app-contract checks (ADR-0013).

lumina's generated ``security.py`` accepted a missing token — and any non-empty
one — whenever the database path looked like an acceptance temp file, because
repair had bent production code to make a failing test pass. A test-suite run
cannot find that: the suite runs in exactly the mode the bypass is keyed on.
Nothing in the harness asked the app "do you reject a request with no
credential?" before generating scenarios against it.

These tests execute the real thing: the static scans against real source, and
the rendered behavioural probe in a real pytest process, through the real
acceptance conftest, against small FastAPI apps — a correct one, lumina's
bypass, and one that accepts any credential.
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from harness import acceptance_gen as ag
from harness import acceptance_node as an
from harness import acceptance_run as ar
from harness import contract_probe as cp

_APP_DEPS = ("fastapi", "httpx", "pydantic_settings", "pytest")


def _can_import(python: str) -> bool:
    code = "import " + ", ".join(_APP_DEPS)
    return subprocess.run([python, "-c", code], capture_output=True).returncode == 0


@pytest.fixture(scope="session")
def fastapi_python() -> str:
    """An interpreter that can run a small FastAPI app (the harness venv cannot).

    The probe is behaviour against a real app, so it has to run for real. Built
    once into a cached venv; skipped, not faked, when it cannot be built.
    """
    if _can_import(sys.executable):
        return sys.executable
    venv = pathlib.Path(os.environ.get(
        "TEANE_TEST_APP_VENV", "~/.cache/teane-tests/contract-venv")).expanduser()
    py = str(venv / "bin" / "python")
    if not os.path.exists(py) or not _can_import(py):
        uv = shutil.which("uv")
        if not uv:
            pytest.skip("uv not available to build the FastAPI test venv")
        venv.parent.mkdir(parents=True, exist_ok=True)
        r1 = subprocess.run([uv, "venv", "-q", str(venv)], capture_output=True, text=True)
        r2 = subprocess.run(
            [uv, "pip", "install", "-q", "--python", py, "fastapi", "httpx",
             "pydantic-settings", "pytest"], capture_output=True, text=True)
        if r1.returncode or r2.returncode or not _can_import(py):
            pytest.skip(f"could not build the FastAPI test venv: {r1.stderr}{r2.stderr}"[:300])
    return py


def _write(root: pathlib.Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


# ---------------------------------------------------------------------------
# Static: no test-mode branching in production code
# ---------------------------------------------------------------------------

# Verbatim shape of what lumina's repair produced.
LUMINA_BYPASS = '''
import os, tempfile

def _is_test_environment() -> bool:
    db_path = os.environ.get("BIRTHDAY_DB_PATH", "")
    return db_path.startswith(os.path.join(tempfile.gettempdir(), "acc_"))

def verify_bearer_token(token: str) -> bool:
    if _is_test_environment():
        return bool(token)
    return token == "real"
'''


class TestTestModeBranching:
    def test_lumina_s_real_bypass_is_found(self, tmp_path):
        _write(tmp_path, "server/app/security.py", LUMINA_BYPASS)
        (f,) = cp.scan_test_mode_branching(str(tmp_path))
        assert f.error_code == cp.CODE_TEST_MODE
        assert f.file == "server/app/security.py" and f.line == 4  # the helper that asks
        assert "bypass" in f.message

    @pytest.mark.parametrize("snippet", [
        "if os.environ.get('PYTEST_CURRENT_TEST'): ...",
        "if 'pytest' in sys.modules: ...",
        "if is_testing(): ...",
        "if os.environ.get('TESTING') == '1': ...",
        "if running_under_tests(): ...",
    ])
    def test_each_way_of_asking_is_found(self, tmp_path, snippet):
        _write(tmp_path, "app/auth.py", f"import os, sys\n{snippet}\n")
        assert len(cp.scan_test_mode_branching(str(tmp_path))) == 1

    def test_ordinary_code_is_not_flagged(self, tmp_path):
        _write(tmp_path, "app/auth.py",
               "import hmac\ndef ok(a, b):\n    return hmac.compare_digest(a, b)\n"
               "# a docstring that says testing and pytest in passing\n")
        assert cp.scan_test_mode_branching(str(tmp_path)) == []

    def test_tests_themselves_are_not_scanned(self, tmp_path):
        _write(tmp_path, "tests/test_x.py", "if 'pytest' in sys.modules: pass\n")
        _write(tmp_path, "app/conftest.py", "if 'pytest' in sys.modules: pass\n")
        _write(tmp_path, "app/test_y.py", "if 'pytest' in sys.modules: pass\n")
        assert cp.scan_test_mode_branching(str(tmp_path)) == []


# ---------------------------------------------------------------------------
# Static: authentication exists, so the credential must be suppliable
# ---------------------------------------------------------------------------

# The shape of lumina's deps.py: header parsed by hand, no settings field.
LUMINA_DEPS = '''
from fastapi import Header

def require_token(authorization: str | None = Header(default=None)) -> str:
    """Validate the bearer token."""
    if not authorization or not authorization.startswith("Bearer "):
        raise ValueError("no")
    return authorization[len("Bearer "):]
'''


class TestAuthConfigurable:
    def test_authentication_with_no_env_credential_is_reported(self, tmp_path):
        _write(tmp_path, "server/app/api/deps.py", LUMINA_DEPS)
        (f,) = cp.check_auth_configurable(str(tmp_path), None)
        assert f.error_code == cp.CODE_AUTH_ENV
        # Anchored where the credential is read: the Authorization parameter.
        assert f.file == "server/app/api/deps.py" and f.line == 4
        assert "`Authorization` header" in f.message
        assert "environment value take precedence" in f.message

    def test_a_discovered_contract_is_fine(self, tmp_path):
        _write(tmp_path, "server/app/api/deps.py", LUMINA_DEPS)
        assert cp.check_auth_configurable(str(tmp_path), ag.AuthContract("APP_API_TOKEN")) == []

    def test_a_docstring_that_says_bearer_is_not_authentication(self, tmp_path):
        _write(tmp_path, "app/x.py", '''"""Validates the bearer token."""\nx = 1\n''')
        assert cp.check_auth_configurable(str(tmp_path), None) == []

    def test_an_app_with_no_authentication_has_nothing_to_supply(self, tmp_path):
        _write(tmp_path, "app/main.py", "from fastapi import FastAPI\napp = FastAPI()\n")
        assert cp.check_auth_configurable(str(tmp_path), None) == []

    def test_it_is_part_of_the_static_run(self, tmp_path):
        _write(tmp_path, "server/app/api/deps.py", LUMINA_DEPS)
        codes = [f.error_code for f in cp.run_static_checks(
            str(tmp_path), db_override=None, clock=None, tables={}, auth=None)]
        assert codes == [cp.CODE_AUTH_ENV]


# ---------------------------------------------------------------------------
# Static: database location
# ---------------------------------------------------------------------------

class TestDbConfigurable:
    def test_tables_without_an_env_settable_location_are_reported(self, tmp_path):
        _write(tmp_path, "server/app/config.py", "x = 1\n")
        (f,) = cp.check_db_configurable(str(tmp_path), None, {"birthdays": ["id"]})
        assert f.error_code == cp.CODE_DB and f.file == "server/app/config.py"
        assert "db_path" in f.message and "database_url" in f.message

    def test_a_discovered_override_is_fine(self, tmp_path):
        assert cp.check_db_configurable(
            str(tmp_path), ag.DbOverride("APP_DB_PATH"), {"t": ["id"]}) == []

    def test_no_tables_means_nothing_to_isolate(self, tmp_path):
        assert cp.check_db_configurable(str(tmp_path), None, {}) == []


# ---------------------------------------------------------------------------
# Static: time through one helper
# ---------------------------------------------------------------------------

class TestTimeReads:
    SERVICE = (
        "from datetime import date, datetime\n"
        "def upcoming():\n"
        "    return date.today()\n"
        "def stamp():\n"
        "    return datetime.now()\n"
    )

    def test_direct_reads_in_the_logic_layer_are_reported_with_sites(self, tmp_path):
        _write(tmp_path, "server/app/services/birthday_service.py", self.SERVICE)
        (f,) = cp.scan_direct_time_reads(str(tmp_path), None)
        assert f.error_code == cp.CODE_TIME
        assert "birthday_service.py:3 date.today()" in f.message
        assert "birthday_service.py:5 datetime.now()" in f.message
        assert "Add one clock helper" in f.message

    def test_with_a_helper_the_message_points_at_it(self, tmp_path):
        _write(tmp_path, "server/app/services/s.py", self.SERVICE)
        clock = {"module": "server.app.clock", "symbol": "today"}
        (f,) = cp.scan_direct_time_reads(str(tmp_path), clock)
        assert "server.app.clock.today" in f.message

    def test_the_helper_module_itself_may_read_the_clock(self, tmp_path):
        _write(tmp_path, "server/app/services/clock.py", self.SERVICE)
        clock = {"module": "server.app.services.clock", "symbol": "today"}
        assert cp.scan_direct_time_reads(str(tmp_path), clock) == []

    def test_other_layers_are_not_business_logic(self, tmp_path):
        _write(tmp_path, "server/app/models/audit.py", self.SERVICE)
        assert cp.scan_direct_time_reads(str(tmp_path), None) == []

    def test_the_listing_is_bounded(self, tmp_path):
        body = "from datetime import date\n" + "".join(
            f"def f{i}():\n    return date.today()\n" for i in range(9))
        _write(tmp_path, "server/app/services/s.py", body)
        (f,) = cp.scan_direct_time_reads(str(tmp_path), None, max_sites=3)
        assert "+6 more" in f.message


# ---------------------------------------------------------------------------
# The rendered probe and its plumbing
# ---------------------------------------------------------------------------

class TestRouteChoiceAndRendering:
    def test_only_parameterless_gets_are_probed_shortest_first(self):
        routes = [
            {"method": "GET", "path": "/api/v1/birthdays/{id}"},
            {"method": "POST", "path": "/api/v1/birthdays"},
            {"method": "GET", "path": "/api/v1/birthdays"},
            {"method": "GET", "path": "/health"},
            {"method": "GET", "path": "/api/v1/settings"},
        ]
        assert cp.choose_probe_routes(routes, max_routes=2) == [
            "/health", "/api/v1/birthdays"]

    def test_the_probe_is_valid_python_and_carries_the_contract(self):
        src = cp.render_auth_probe(["/a"], ag.AuthContract("APP_TOKEN"))
        ast.parse(src)
        assert "'Authorization'" in src and "Bearer wrong-credential" in src

    def test_limits_are_clamped(self):
        assert cp.clamp_max_routes("x") == cp.DEFAULT_MAX_ROUTES
        assert cp.clamp_max_routes(10_000) == 50
        assert cp.clamp_repair_rounds(0) == 0 and cp.clamp_repair_rounds(99) == 5


# ---------------------------------------------------------------------------
# Behavioural: real apps, real conftest, real pytest
# ---------------------------------------------------------------------------

CONFIG = '''
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_", extra="ignore")
    api_token: str | None = None
    db_path: str = "/nonexistent/app.db"

def get_settings() -> Settings:
    return Settings()
'''

MAIN = '''
import hmac, os
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from server.app.config import get_settings

_bearer = HTTPBearer(auto_error=False)

def require_auth(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)):
{AUTH}

def create_app() -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    def health():
        return {{"ok": True}}

    @app.get("/api/things", dependencies=[Depends(require_auth)])
    def things():
        return {{"items": []}}

    return app
'''

CORRECT = '''    expected = get_settings().api_token or ""
    if creds is None or not hmac.compare_digest(creds.credentials, expected):
        raise HTTPException(status_code=401, detail="unauthorized")'''

# lumina's shape: relaxed whenever the DB path is an acceptance temp path.
BYPASS = '''    if "acc_" in os.environ.get("APP_DB_PATH", ""):
        return
    expected = get_settings().api_token or ""
    if creds is None or not hmac.compare_digest(creds.credentials, expected):
        raise HTTPException(status_code=401, detail="unauthorized")'''

# Rejects a missing credential, accepts any value that is present.
ANY_VALUE = '''    if creds is None or not creds.credentials:
        raise HTTPException(status_code=401, detail="unauthorized")'''


def _app(tmp_path: pathlib.Path, auth_body: str) -> pathlib.Path:
    root = tmp_path / "ws"
    _write(root, "server/__init__.py", "")
    _write(root, "server/app/__init__.py", "")
    _write(root, "server/app/config.py", CONFIG)
    _write(root, "server/app/main.py", MAIN.format(AUTH=auth_body))
    return root


def _probe(root: pathlib.Path, python: str) -> list[cp.Finding]:
    """Exactly what acceptance_node does, minus the Docker sandbox."""
    ws = str(root)
    auth = ag.discover_auth_contract(ws)
    assert auth is not None, "the fixture app must declare a credential mechanism"
    db = ag.discover_db_override(ws)
    clock = ag.discover_clock_override(ws)
    discovery = ag.discover_app_factory(ws)
    routes = cp.choose_probe_routes(ag.discover_routes(ws), max_routes=6)
    out = root / "tests" / "_contract_probe"
    out.mkdir(parents=True)
    an._write_conftest(
        str(out), discovery, db_env_var=db.env_var if db else None,
        db_value_kind=db.kind if db else ag.DB_VALUE_PATH, seed=False,
        clock=clock, auth=auth)
    (out / "test_contract_auth.py").write_text(cp.render_auth_probe(routes, auth))
    proc = subprocess.run(
        [python, "-m", "pytest", "tests/_contract_probe", "-rA",
         "--tb=short", "-p", "no:cacheprovider", "-q"],
        cwd=ws, capture_output=True, text=True, timeout=120,
    )
    outcomes = ar.parse_pytest_outcomes(proc.stdout + proc.stderr)
    assert outcomes, f"the probe did not run:\n{proc.stdout}\n{proc.stderr}"
    return cp.findings_from_outcomes(outcomes, security_file="server/app/main.py")


class TestBehaviouralAuthProbe:
    def test_a_correct_app_passes(self, tmp_path, fastapi_python):
        assert _probe(_app(tmp_path, CORRECT), fastapi_python) == []

    def test_lumina_s_bypass_is_caught_by_behaviour(self, tmp_path, fastapi_python):
        findings = _probe(_app(tmp_path, BYPASS), fastapi_python)
        assert [f.error_code for f in findings] == [cp.CODE_AUTH_OPEN]
        assert "does not enforce it" in findings[0].message
        assert "Do not relax the check for tests" in findings[0].message

    def test_an_app_that_accepts_any_credential_is_caught(self, tmp_path, fastapi_python):
        findings = _probe(_app(tmp_path, ANY_VALUE), fastapi_python)
        assert [f.error_code for f in findings] == [cp.CODE_AUTH_ANY]
        assert "/api/things" in findings[0].message

    def test_an_app_that_ignores_the_configured_credential_is_caught(
            self, tmp_path, fastapi_python):
        # Its own generated key wins over the environment (a key file):
        # anonymous and wrong are rejected, but so is the conftest's credential.
        own_key = CORRECT.replace('get_settings().api_token or ""', '"generated-at-install"')
        findings = _probe(_app(tmp_path, own_key), fastapi_python)
        assert [f.error_code for f in findings] == [cp.CODE_AUTH_VALID]
        assert "take precedence" in findings[0].message

    def test_an_x_api_key_header_parameter_is_probed(self, tmp_path, fastapi_python):
        root = _app(tmp_path, CORRECT)
        (root / "server/app/main.py").write_text(MAIN.replace(
            "from fastapi import Depends, FastAPI, HTTPException",
            "from fastapi import Depends, FastAPI, Header, HTTPException").replace(
            "_bearer = HTTPBearer(auto_error=False)\n", "").replace(
            "def require_auth(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)):",
            "def require_auth(x_api_key: str | None = Header(default=None, alias=\"X-Api-Key\")):",
        ).format(AUTH='''    expected = get_settings().api_token or ""
    if x_api_key is None or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="unauthorized")'''))
        assert ag.discover_auth_contract(str(root)) == ag.AuthContract(
            "APP_API_TOKEN", "X-Api-Key", "")
        assert _probe(root, fastapi_python) == []

    def test_the_bypass_is_also_found_statically_when_the_branch_is_explicit(self, tmp_path):
        root = _app(tmp_path, BYPASS.replace(
            '"acc_" in os.environ.get("APP_DB_PATH", "")', "_is_test_environment()"))
        (root / "server/app/helpers.py").write_text(
            "def _is_test_environment():\n    return True\n")
        assert cp.scan_test_mode_branching(str(root))

    def test_the_probe_leaves_no_trace_when_run_by_the_node(self, tmp_path, monkeypatch):
        """_run_auth_probe deletes its directory even when the sandbox fails."""
        root = _app(tmp_path, CORRECT)
        auth = ag.discover_auth_contract(str(root))

        class _Boom:
            def __init__(self, *a, **k):
                pass

            async def run(self, cmd):
                raise RuntimeError("sandbox crashed")

        import harness.sandbox as sandbox
        monkeypatch.setattr(sandbox, "SandboxExecutor", _Boom)
        out = an._run_auth_probe(
            {}, str(root), {}, db_override=ag.discover_db_override(str(root)),
            clock_override=None, auth=auth)
        assert out == []
        assert not (root / "tests" / "_contract_probe").exists()


# ---------------------------------------------------------------------------
# Through the node
# ---------------------------------------------------------------------------

APP = "def create_app():\n    return None\n"


@pytest.fixture
def node_ws(tmp_path):
    root = tmp_path / "lumina-contract"
    (root / "server" / "app").mkdir(parents=True)
    (root / "server" / "app" / "main.py").write_text(APP)
    return root


def _seed_story(ws) -> str:
    from harness import story_state

    app = story_state.app_name_for_workspace(str(ws))
    conn = story_state.open_story_db(workspace_path=str(ws))
    try:
        story_state.ensure_feature(conn, app, "f", name="F")
        (key,) = story_state.create_stories(conn, app, [{
            "title": "Create", "feature": "f", "acceptance_criteria": ["creates one"],
        }])
        return key
    finally:
        conn.close()


def _state(ws, key, *, loop_counter=None, **cfg):
    acc = {
        "enabled": True, "scenario_source": "fallback",
        "integration_dir": "tests/acceptance", "max_repair_rounds_per_batch": 2,
    }
    acc.update(cfg)
    return {
        "acceptance_config": acc, "workspace_path": str(ws),
        "current_batch_id": 0, "batch_patched_story_keys": [key],
        "budget_remaining_usd": 5.0, "loop_counter": dict(loop_counter or {}),
        "node_state": {}, "sandbox_config": {}, "compiler_errors": [],
    }


FINDING = cp.Finding("test_mode_branch", cp.CODE_TEST_MODE, "server/app/security.py", 9, "m")


class TestThroughTheNode:
    def _run(self, coro):
        import asyncio
        return asyncio.run(coro)

    def test_a_violation_goes_to_repair_before_any_scenario_is_generated(self, monkeypatch, node_ws):
        key = _seed_story(node_ws)
        monkeypatch.setattr(an, "_check_app_contract", lambda *a, **k: [FINDING])

        async def _no_generation(*a, **k):
            raise AssertionError("scenarios must not be generated against a broken contract")

        monkeypatch.setattr(an, "_generate_batch_scenarios", _no_generation)
        out = self._run(an.acceptance_node(_state(node_ws, key)))
        assert out["node_state"]["acceptance_attributable"] is True
        assert out["node_state"]["acceptance_contract"] is True
        (d,) = out["compiler_errors"]
        assert d["error_code"] == cp.CODE_TEST_MODE and d["file"] == "server/app/security.py"
        assert out["loop_counter"]["contract_repair"] == 1
        assert out["loop_counter"]["contract_repair_batch"] == 0
        assert an.route_after_acceptance({"node_state": out["node_state"]}) == "repair_node"

    def test_once_the_rounds_are_spent_the_batch_continues(self, monkeypatch, node_ws):
        key = _seed_story(node_ws)
        monkeypatch.setattr(an, "_check_app_contract", lambda *a, **k: [FINDING])
        reached = {"n": 0}

        async def _generation(*a, **k):
            reached["n"] += 1
            raise RuntimeError("stop here — generation was reached")

        monkeypatch.setattr(an, "_generate_batch_scenarios", _generation)
        st = _state(node_ws, key, loop_counter={"contract_repair": 2, "contract_repair_batch": 0})
        with pytest.raises(RuntimeError, match="generation was reached"):
            self._run(an.acceptance_node(st))
        assert reached["n"] == 1

    def test_the_round_count_belongs_to_its_batch(self, monkeypatch, node_ws):
        key = _seed_story(node_ws)
        monkeypatch.setattr(an, "_check_app_contract", lambda *a, **k: [FINDING])
        st = _state(node_ws, key, loop_counter={"contract_repair": 2, "contract_repair_batch": 3})
        out = self._run(an.acceptance_node(st))
        assert out["loop_counter"]["contract_repair"] == 1  # a new batch starts over

    def test_zero_rounds_reports_and_continues(self, monkeypatch, node_ws):
        key = _seed_story(node_ws)
        monkeypatch.setattr(an, "_check_app_contract", lambda *a, **k: [FINDING])

        async def _generation(*a, **k):
            raise RuntimeError("stop here — generation was reached")

        monkeypatch.setattr(an, "_generate_batch_scenarios", _generation)
        with pytest.raises(RuntimeError, match="generation was reached"):
            self._run(an.acceptance_node(
                _state(node_ws, key, contract_probe_repair_rounds=0)))

    def test_the_probes_can_be_switched_off(self, monkeypatch, node_ws):
        key = _seed_story(node_ws)

        def _must_not_run(*a, **k):
            raise AssertionError("contract_probes=false must not run the checks")

        monkeypatch.setattr(an, "_check_app_contract", _must_not_run)

        async def _generation(*a, **k):
            raise RuntimeError("stop here — generation was reached")

        monkeypatch.setattr(an, "_generate_batch_scenarios", _generation)
        with pytest.raises(RuntimeError, match="generation was reached"):
            self._run(an.acceptance_node(_state(node_ws, key, contract_probes=False)))

    def test_a_probe_bug_never_fails_the_batch(self, monkeypatch, node_ws):
        key = _seed_story(node_ws)
        monkeypatch.setattr(cp, "run_static_checks",
                            lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
        out = an._check_app_contract(
            _state(node_ws, key), str(node_ws), {}, "tests/acceptance",
            db_override=None, clock_override=None, auth=None)
        assert out == []

    def test_the_conftest_helper_is_what_the_suite_writer_uses(self, node_ws, tmp_path):
        d = ag.discover_app_factory(str(node_ws))
        out = tmp_path / "c"
        out.mkdir()
        an._write_conftest(str(out), d, db_env_var=None, db_value_kind=ag.DB_VALUE_PATH,
                           seed=False, clock=None, auth=None)
        assert "AUTO-GENERATED acceptance conftest" in (out / "conftest.py").read_text()


# ---------------------------------------------------------------------------
# The conventions
# ---------------------------------------------------------------------------

SKILLS = pathlib.Path(an.__file__).parent / "skills"
CONTRACT_SKILLS = ["contract_auth", "contract_database", "contract_time", "contract_app_shape"]


class TestConventions:
    @pytest.mark.parametrize("name", CONTRACT_SKILLS)
    def test_each_loads_for_a_fastapi_workspace_untruncated(self, name):
        from harness import graph
        body = (SKILLS / f"{name}.md").read_text()
        assert len(body) < 4000, "_load_skills_markdown truncates at 4000 characters"
        loaded = graph._load_skills_markdown(
            str(SKILLS), workspace_tags={"python", "fastapi"})
        assert body.split("\n", 4)[-1].strip()[:60] in loaded

    @pytest.mark.parametrize("name", CONTRACT_SKILLS)
    def test_none_loads_for_a_workspace_without_fastapi(self, name):
        from harness import graph
        loaded = graph._load_skills_markdown(
            str(SKILLS), workspace_tags={"node", "react"})
        assert "App contract" not in loaded

    def test_the_conventions_say_what_the_discovery_looks_for(self):
        """A model that follows the text produces a contract discovery can find."""
        auth = (SKILLS / "contract_auth.md").read_text()
        assert "HTTPBearer" in auth and "api_token" in auth and "BaseSettings" in auth
        db = (SKILLS / "contract_database.md").read_text()
        assert "db_path" in db and "database_url" in db
        time = (SKILLS / "contract_time.md").read_text()
        assert "today()" in time and "get_clock" in time

    def test_the_followed_pattern_is_discovered_and_passes_the_probe(self, tmp_path):
        """Closing the loop: code written exactly as the skill's pattern shows is
        found by the existing discovery and accepted by the probe."""
        root = _app(tmp_path, CORRECT)
        auth = ag.discover_auth_contract(str(root))
        assert auth is not None and auth.env_var == "APP_API_TOKEN"
        assert ag.discover_db_override(str(root)).env_var == "APP_DB_PATH"

    def test_the_ships_in_the_wheel_glob_covers_them(self):
        pyproject = (SKILLS.parents[1] / "pyproject.toml").read_text()
        assert '"skills/*.md"' in pyproject


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestConfig:
    def test_the_shipped_config_declares_and_validates_the_keys(self):
        from harness import cli
        raw = json.load(open("config/config.json"))
        raw.pop("_help", None)
        cli.validate_config_strict(raw, source="config.json")
        acc = raw["acceptance"]
        assert acc["contract_probes"] is True
        assert acc["contract_probe_repair_rounds"] == 2

    def test_a_misspelt_key_is_rejected(self):
        from harness import cli
        raw = json.load(open("config/config.json"))
        raw.pop("_help", None)
        raw["acceptance"]["contract_probe"] = True
        with pytest.raises(cli.ConfigError):
            cli.validate_config_strict(raw, source="config.json")

    def test_every_key_is_documented_in_config_help(self):
        text = open("config/config_help.md").read()
        for key in ("contract_probes", "contract_probe_max_routes",
                    "contract_probe_max_sites", "contract_probe_repair_rounds"):
            assert f"acceptance.{key}" in text or f"**`{key}`**" in text


def test_the_error_codes_are_distinct():
    codes = [cp.CODE_TEST_MODE, cp.CODE_DB, cp.CODE_TIME, cp.CODE_AUTH_OPEN,
             cp.CODE_AUTH_ANY, cp.CODE_AUTH_ENV]
    assert len(set(codes)) == len(codes)
    assert all(os.path.basename(c) == c for c in codes)
