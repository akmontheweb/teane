"""lumina run 01a226da (2026-11-29): three defects, one run.

The run sealed 3 of 16 stories, verified 4 of 20 of their criteria, and ended
at $3.86 of $12 with eight stories never attempted.

1. **The generated acceptance suite had no authentication contract.** The app
   required a bearer token on every endpoint (the spec's NFR); the conftest
   provisioned none; every scenario invented its own credential — an
   environment lookup with a ``test-token`` fallback, a hard-coded
   ``Bearer test-token``, or nothing. 23 tests failed with ``UNAUTHORIZED``
   and repair bent production toward a token that matched none of them.
2. **``all_allowlist_rejected`` fired on rounds with no allowlist rejection.**
   ``0 allowlist rejections == 0 non-successes`` held for a round whose every
   patch was a resume-safe no-op, so 13 trips charged the wrong class and told
   the model its paths were outside the layout.
3. **The blocker park refused 23 tests that shared one cause**, because it
   counted tests rather than independent causes. Covered in
   ``test_blocker_parking.TestSharedCauseIsOneBlocker``.
"""

from __future__ import annotations

import os
import sys
import types

import pytest

from harness import acceptance_gen as ag
from harness.patcher import OperationType, PatchResult


# ---------------------------------------------------------------------------
# 2. The allowlist trigger needs an allowlist rejection
# ---------------------------------------------------------------------------


def _op() -> OperationType:
    return next(iter(OperationType))


def _noop(f="server/app/security.py") -> PatchResult:
    return PatchResult(success=True, file=f, operation=_op(), no_op=True)


def _landed(f="server/app/a.py") -> PatchResult:
    return PatchResult(success=True, file=f, operation=_op())


def _refused(f="elsewhere/x.py") -> PatchResult:
    return PatchResult(
        success=False, file=f, operation=_op(),
        error=f"{f} not in skill allowlist",
    )


def _failed(f="server/app/a.py") -> PatchResult:
    return PatchResult(
        success=False, file=f, operation=_op(), error="Search block not found",
    )


def _rejections(results):
    return [
        {"file": r.file, "operation": r.operation, "reason": r.error}
        for r in results
        if not r.success and isinstance(r.error, str)
        and "not in skill allowlist" in r.error
    ]


def _all_rejected(results) -> bool:
    from harness.graph import _round_all_rejected_by_allowlist

    real = sum(1 for r in results if r.success and not r.no_op)
    return _round_all_rejected_by_allowlist(results, _rejections(results), real)


class TestAllowlistTriggerNeedsAnAllowlistRejection:
    def test_a_round_of_only_no_ops_is_not_an_allowlist_rejection(self):
        # The run's shape: ``patches=1 succeed=0 no_op=1 fail=0`` on a file
        # well inside the allowlist. ``0 == 0`` used to class it as rejected.
        assert _all_rejected([_noop()]) is False

    def test_several_no_ops_are_not_an_allowlist_rejection(self):
        assert _all_rejected([_noop(), _noop("b.py")]) is False

    def test_real_allowlist_refusals_are_still_caught(self):
        assert _all_rejected([_refused(), _refused("y/z.py")]) is True

    def test_a_no_op_beside_a_refusal_is_still_an_allowlist_stop(self):
        # Nothing landed, and the only thing that was REFUSED was refused by
        # the allowlist.
        assert _all_rejected([_noop(), _refused()]) is True

    def test_an_ordinary_patcher_failure_is_not_the_allowlist(self):
        assert _all_rejected([_refused(), _failed()]) is False

    def test_a_landed_patch_is_progress(self):
        assert _all_rejected([_landed(), _refused()]) is False

    def test_an_empty_round_is_not_a_rejection(self):
        assert _all_rejected([]) is False

    def test_a_no_op_round_is_a_zero_patch_loop_not_an_allowlist_trip(self):
        # What the router should say instead. The no-op rounds still count
        # toward ``consecutive_zero_patch_rounds`` (real_success == 0), which
        # is the class that describes them.
        from harness.graph import _infer_hitl_trigger

        lc = {
            "consecutive_zero_patch_rounds": 2,
            "consecutive_all_allowlist_rejected_rounds": 0,
        }
        out = _infer_hitl_trigger(
            {"exit_code": 1, "loop_counter": lc, "node_state": {},
             "budget_remaining_usd": 5.0, "security_scan_config": {}},
            max_repair=5,
        )
        assert out.startswith("zero_patch_loop")

    def test_the_old_miscount_would_have_produced_the_wrong_label(self):
        # The same round, but with the counter the buggy check wrote.
        from harness.graph import _infer_hitl_trigger

        lc = {
            "consecutive_zero_patch_rounds": 2,
            "consecutive_all_allowlist_rejected_rounds": 2,
        }
        out = _infer_hitl_trigger(
            {"exit_code": 1, "loop_counter": lc, "node_state": {},
             "budget_remaining_usd": 5.0, "security_scan_config": {}},
            max_repair=5,
        )
        assert out.startswith("all_allowlist_rejected")


# ---------------------------------------------------------------------------
# 1. The suite owns the credential
# ---------------------------------------------------------------------------

CONFIG_PY = '''\
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BIRTHDAY_TRACKER_")

    database_url: str = "sqlite:///./x.db"
    token: str = ""
    rate_limit_per_minute: int = 100
    jwt_secret: str = "s"
    token_ttl: int = 3
'''

SECURITY_PY = '''\
from fastapi.security import HTTPBearer

_bearer_scheme = HTTPBearer(auto_error=False)
'''


def _write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def app_ws(tmp_path):
    root = tmp_path / "lumina"
    _write(root, "server/app/config.py", CONFIG_PY)
    _write(root, "server/app/security.py", SECURITY_PY)
    _write(root, "server/app/main.py", "def create_app():\n    return None\n")
    return root


class TestDiscoveringTheCredential:
    def test_the_run_01a226da_app(self, app_ws):
        found = ag.discover_auth_contract(str(app_ws))
        assert found == ag.AuthContract(
            "BIRTHDAY_TRACKER_TOKEN", "Authorization", "Bearer ",
        )

    def test_secrets_the_app_keeps_for_itself_are_not_the_credential(
        self, tmp_path,
    ):
        root = tmp_path / "w"
        _write(root, "app/config.py", '''\
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    jwt_secret: str = ""
    csrf_token_secret: str = ""
    refresh_token: str = ""
    token_ttl: int = 3
    rate_limit_per_minute: int = 100
''')
        _write(root, "app/security.py", SECURITY_PY)
        assert ag.discover_auth_contract(str(root)) is None

    def test_a_scheme_without_a_credential_source_is_not_a_contract(
        self, tmp_path,
    ):
        # Half a contract would promise authentication the fixture cannot give.
        root = tmp_path / "w"
        _write(root, "app/security.py", SECURITY_PY)
        assert ag.discover_auth_contract(str(root)) is None

    def test_a_credential_source_without_a_scheme_is_not_a_contract(
        self, tmp_path,
    ):
        root = tmp_path / "w"
        _write(root, "app/config.py", CONFIG_PY)
        assert ag.discover_auth_contract(str(root)) is None

    def test_an_api_key_header_is_presented_without_a_scheme(self, tmp_path):
        root = tmp_path / "w"
        _write(root, "app/config.py", '''\
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    api_key: str = ""
''')
        _write(root, "app/security.py", '''\
from fastapi.security import APIKeyHeader

_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)
''')
        assert ag.discover_auth_contract(str(root)) == ag.AuthContract(
            "API_KEY", "X-API-Key", "",
        )

    def test_a_literal_environment_read_is_a_credential_source(self, tmp_path):
        root = tmp_path / "w"
        _write(root, "app/security.py", '''\
import os
from fastapi.security import HTTPBearer

TOKEN = os.environ.get("SERVICE_API_TOKEN")
_bearer = HTTPBearer()
''')
        assert ag.discover_auth_contract(str(root)).env_var == "SERVICE_API_TOKEN"

    def test_a_settings_file_mid_edit_still_declares_its_credential(
        self, tmp_path,
    ):
        # The model is partway through editing the file when the suite is
        # rendered; a SyntaxError must not make the contract vanish.
        root = tmp_path / "w"
        _write(root, "app/config.py", CONFIG_PY + "\ndef broken(:\n")
        _write(root, "app/security.py", SECURITY_PY)
        assert ag.discover_auth_contract(str(root)).env_var == (
            "BIRTHDAY_TRACKER_TOKEN"
        )

    # lumina 01a25661's architecture puts X-Api-Key on every route; an app
    # may read it without APIKeyHeader, and discovery saw none of these.

    @pytest.mark.parametrize("security", [
        # A Header parameter with an alias.
        '''from fastapi import Header

def require_key(key: str | None = Header(default=None, alias="X-Api-Key")):
    return key
''',
        # A Header parameter whose name is the header.
        '''from fastapi import Header

def require_key(x_api_key: str | None = Header(default=None)):
    return x_api_key
''',
        # Annotated.
        '''from typing import Annotated
from fastapi import Header

def require_key(key: Annotated[str | None, Header(alias="X-Api-Key")] = None):
    return key
''',
        # Middleware reading the request.
        '''async def check(request, call_next):
    if request.headers.get("X-Api-Key") is None:
        raise ValueError("no")
    return await call_next(request)
''',
    ])
    def test_an_api_key_header_read_any_way_is_a_scheme(self, tmp_path, security):
        root = tmp_path / "w"
        _write(root, "app/config.py", '''\
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BIRTHDAY_TRACKER_")
    api_key: str | None = None
    api_key_file: str = "./data/local_api_key"
''')
        _write(root, "app/deps.py", security)
        found = ag.discover_auth_contract(str(root))
        assert found is not None and found.env_var == "BIRTHDAY_TRACKER_API_KEY"
        assert found.header.lower() == "x-api-key" and found.scheme == ""

    def test_a_bearer_read_from_the_authorization_header_is_a_scheme(self, tmp_path):
        root = tmp_path / "w"
        _write(root, "app/config.py", CONFIG_PY)
        _write(root, "app/deps.py", '''from fastapi import Header

def require(authorization: str | None = Header(default=None)):
    return authorization.removeprefix("Bearer ")
''')
        assert ag.discover_auth_contract(str(root)) == ag.AuthContract(
            "BIRTHDAY_TRACKER_TOKEN", "Authorization", "Bearer ")

    def test_the_credential_named_like_the_header_is_chosen(self, tmp_path):
        root = tmp_path / "w"
        _write(root, "app/config.py", '''\
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    github_token: str = ""
    api_key: str = ""
''')
        _write(root, "app/deps.py", '''from fastapi.security import APIKeyHeader

scheme = APIKeyHeader(name="X-API-Key")
''')
        assert ag.discover_auth_contract(str(root)).env_var == "API_KEY"

    def test_a_docstring_that_mentions_bearer_is_not_a_scheme(self, tmp_path):
        root = tmp_path / "w"
        _write(root, "app/config.py", CONFIG_PY)
        _write(root, "app/x.py", '''"""Accepts a bearer token one day."""\nx = 1\n''')
        assert ag.discover_auth_contract(str(root)) is None

    def test_a_csrf_header_is_not_a_credential(self, tmp_path):
        root = tmp_path / "w"
        _write(root, "app/config.py", CONFIG_PY)
        _write(root, "app/x.py", '''def f(request):
    return request.headers.get("X-CSRF-Token")
''')
        assert ag.discover_auth_contract(str(root)) is None

    def test_tests_are_not_scanned(self, tmp_path):
        root = tmp_path / "w"
        _write(root, "tests/config.py", CONFIG_PY)
        _write(root, "tests/security.py", SECURITY_PY)
        assert ag.discover_auth_contract(str(root)) is None


CONTRACT = ag.AuthContract("BIRTHDAY_TRACKER_TOKEN", "Authorization", "Bearer ")
DISC = {"module": "server.app.main", "symbol": "create_app", "kind": "factory"}


class _StubClient:
    """A TestClient stand-in: the conftest's behaviour, not Starlette's."""

    def __init__(self, app, base_url="", raise_server_exceptions=True):
        self.app = app
        self.headers: dict[str, str] = {}

    def request(self, method, url, **kwargs):  # pragma: no cover
        return (method, url, kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _exec_conftest(src: str, monkeypatch, tmp_path):
    """Run a rendered conftest against stub fastapi/pytest and a real package.

    The isolated variant purges and re-imports the app's modules on every
    build, so the app has to be importable from disk, not stubbed in
    ``sys.modules`` (a purged stub is simply gone).
    """
    fastapi = types.ModuleType("fastapi")
    testclient = types.ModuleType("fastapi.testclient")
    testclient.TestClient = _StubClient
    fastapi.testclient = testclient
    pytest_stub = types.ModuleType("pytest")
    pytest_stub.fixture = lambda f: f
    pkg = tmp_path / "stubapp"
    _write(pkg, "server/__init__.py", "")
    _write(pkg, "server/app/__init__.py", "")
    _write(pkg, "server/app/main.py", "def create_app():\n    return object()\n")
    monkeypatch.syspath_prepend(str(pkg))
    for name in [m for m in sys.modules if m == "server" or m.startswith("server.")]:
        monkeypatch.delitem(sys.modules, name)
    for name, mod in {
        "fastapi": fastapi, "fastapi.testclient": testclient,
        "pytest": pytest_stub,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delenv("BIRTHDAY_TRACKER_TOKEN", raising=False)
    ns: dict = {"__name__": "conftest"}
    exec(compile(src, "<conftest>", "exec"), ns)  # noqa: S102 — rendered by us
    return ns


class TestTheConftestOwnsTheCredential:
    @pytest.mark.parametrize("isolated", [True, False])
    def test_the_client_carries_the_credential_on_every_request(
        self, monkeypatch, tmp_path, isolated,
    ):
        src = ag.render_acceptance_conftest(
            DISC, db_env_var="BIRTHDAY_TRACKER_DATABASE_URL" if isolated else None,
            db_value_kind=ag.DB_VALUE_URL, auth=CONTRACT,
        )
        ns = _exec_conftest(src, monkeypatch, tmp_path)
        gen = ns["client"]()
        c = next(gen)
        assert c.headers["Authorization"] == f"Bearer {ag.ACCEPTANCE_CREDENTIAL}"
        gen.close()

    @pytest.mark.parametrize("isolated", [True, False])
    def test_the_app_is_given_the_credential_before_it_is_imported(
        self, monkeypatch, tmp_path, isolated,
    ):
        # Settings read the environment when their module is imported, so the
        # variable must exist by then. The non-isolated variant imports the app
        # at conftest import time, which is the case that can get this wrong.
        seen: dict = {}
        src = ag.render_acceptance_conftest(
            DISC, db_env_var="X_DB" if isolated else None, auth=CONTRACT,
        )
        ns = _exec_conftest(src, monkeypatch, tmp_path)
        if not isolated:
            assert os.environ["BIRTHDAY_TRACKER_TOKEN"] == ag.ACCEPTANCE_CREDENTIAL
            assert src.index("os.environ[_ACCEPTANCE_AUTH_ENV]") < src.index(
                "from server.app.main import create_app"
            )
        else:
            gen = ns["client"]()
            next(gen)
            seen["token"] = os.environ.get("BIRTHDAY_TRACKER_TOKEN")
            gen.close()
            assert seen["token"] == ag.ACCEPTANCE_CREDENTIAL

    def test_anonymous_is_the_same_app_with_no_credential(
        self, monkeypatch, tmp_path,
    ):
        src = ag.render_acceptance_conftest(
            DISC, db_env_var="X_DB", auth=CONTRACT,
        )
        ns = _exec_conftest(src, monkeypatch, tmp_path)
        gen = ns["client"]()
        c = next(gen)
        anon = c.anonymous()
        assert anon.app is c.app
        assert "Authorization" not in anon.headers
        assert anon._acceptance_db == c._acceptance_db
        gen.close()

    def test_a_suite_without_a_credential_is_unchanged(self, monkeypatch):
        # No contract → nothing about authentication in the conftest at all,
        # so apps with no auth render exactly what they did before.
        src = ag.render_acceptance_conftest(DISC, db_env_var="X_DB")
        assert "_ACCEPTANCE_AUTH" not in src and "anonymous" not in src
        assert "Authorization" not in src

    def test_the_contract_reads_back_from_the_conftest(self):
        src = ag.render_acceptance_conftest(DISC, db_env_var="X_DB", auth=CONTRACT)
        assert ag.auth_contract_from_conftest(src) == CONTRACT
        api = ag.AuthContract("API_KEY", "X-API-Key", "")
        assert ag.auth_contract_from_conftest(
            ag.render_acceptance_conftest(DISC, auth=api)
        ) == api

    def test_a_conftest_with_no_credential_reads_back_as_none(self):
        assert ag.auth_contract_from_conftest(
            ag.render_acceptance_conftest(DISC, db_env_var="X_DB")
        ) is None
        assert ag.auth_contract_from_conftest("") is None

    def test_the_real_app_accepts_the_fixture_and_rejects_the_rest(self, tmp_path):
        # End to end against a real FastAPI app shaped like lumina's: valid
        # via the fixture, rejected when anonymous, rejected when wrong,
        # accepted when the test reads the credential from the environment.
        pytest.importorskip("fastapi")
        pytest.importorskip("httpx")
        pytest.importorskip("pydantic_settings")
        import subprocess
        import textwrap

        root = tmp_path / "app"
        _write(root, "server/__init__.py", "")
        _write(root, "server/app/__init__.py", "")
        _write(root, "server/app/config.py", CONFIG_PY)
        _write(root, "server/app/main.py", textwrap.dedent('''\
            import hmac
            from fastapi import Depends, FastAPI, HTTPException
            from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
            from server.app.config import Settings

            settings = Settings()
            bearer = HTTPBearer(auto_error=False)


            def auth(c: HTTPAuthorizationCredentials | None = Depends(bearer)):
                if not c or not settings.token or not hmac.compare_digest(
                    c.credentials, settings.token
                ):
                    raise HTTPException(status_code=401, detail="UNAUTHORIZED")


            def create_app():
                app = FastAPI()

                @app.get("/ping")
                def ping(_=Depends(auth)):
                    return {"ok": True}

                return app
        '''))
        contract = ag.discover_auth_contract(str(root))
        assert contract is not None
        _write(root, "tests/acceptance/conftest.py", ag.render_acceptance_conftest(
            ag.discover_app_factory(str(root)),
            db_env_var="BIRTHDAY_TRACKER_DATABASE_URL",
            db_value_kind=ag.DB_VALUE_URL, auth=contract,
        ))
        _write(root, "tests/acceptance/test_a.py", textwrap.dedent('''\
            import os


            def test_valid(client):
                r = client.get("/ping")
                assert r.status_code == 200, r.text


            def test_missing(client):
                r = client.anonymous().get("/ping")
                assert r.status_code == 401, r.text


            def test_invalid(client):
                r = client.get("/ping", headers={"Authorization": "Bearer wrong"})
                assert r.status_code == 401, r.text


            def test_env_style(client):
                t = os.environ.get("BIRTHDAY_TRACKER_TOKEN") or "test-token"
                r = client.get("/ping", headers={"Authorization": "Bearer " + t})
                assert r.status_code == 200, r.text
        '''))
        out = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/acceptance", "-q",
             "-p", "no:cacheprovider", "-p", "no:randomly"],
            cwd=root, capture_output=True, text=True, timeout=120,
        )
        assert out.returncode == 0, out.stdout + out.stderr
        assert "4 passed" in out.stdout


class TestTheScenarioGeneratorIsToldTheTruth:
    def test_it_is_told_the_client_is_authenticated(self):
        prompt = _flat(ag.build_system_prompt(db_isolated=True, auth=CONTRACT))
        assert "ALREADY carries a valid credential" in prompt
        assert "client.anonymous()" in prompt
        assert "`Authorization` header" in prompt
        assert '{"Authorization": "Bearer wrong"}' in prompt
        assert "{auth_header}" not in prompt and "{auth_rule}" not in prompt

    def test_an_api_key_app_is_told_its_own_header(self):
        prompt = _flat(ag.build_system_prompt(
            db_isolated=True, auth=ag.AuthContract("K", "X-API-Key", ""),
        ))
        assert "`X-API-Key` header" in prompt
        assert '{"X-API-Key": "wrong"}' in prompt

    def test_without_a_credential_it_is_told_not_to_invent_one(self):
        prompt = _flat(ag.build_system_prompt(db_isolated=True))
        assert "No credential mechanism was found" in prompt
        assert "client.anonymous()" not in prompt
        assert "{auth_rule}" not in prompt

    def test_the_two_contracts_do_not_share_a_cache_prefix(self):
        a = ag.build_system_prompt(db_isolated=True, auth=CONTRACT)
        b = ag.build_system_prompt(db_isolated=True)
        assert a != b


def _flat(text: str) -> str:
    """The prompt with its wrapped-line indentation collapsed."""
    return " ".join(text.split())


def _scenario(body: str) -> ag.AcceptanceScenario:
    return ag.AcceptanceScenario(
        "STORY-001.AC-1", "test_x", 
        body,
    )


def _ctx() -> ag.StoryAcceptanceContext:
    return ag.StoryAcceptanceContext(
        story_key="STORY-001", title="t", description="",
        acceptance_criteria=[{"ac_key": "STORY-001.AC-1", "text": "x"}],
    )


def _kept(body: str, auth=CONTRACT) -> bool:
    kept, _dropped = ag.validate_scenarios([_scenario(body)], _ctx(), auth=auth)
    return bool(kept)


LITERAL = (
    "resp = client.get('/x', headers={'Authorization': 'Bearer test-token'})\n"
    "assert resp.status_code == 200, resp.text"
)


class TestAScenarioMayNotSupplyItsOwnCredential:
    def test_a_hard_coded_credential_expecting_success_is_rejected(self):
        # Story 007 in run 01a226da. It sends a WRONG credential and asserts
        # success; it cannot pass and reads as a production defect.
        kept, dropped = ag.validate_scenarios(
            [_scenario(LITERAL)], _ctx(), auth=CONTRACT,
        )
        assert kept == []
        assert "already carries the valid credential" in dropped[0]["reason"]

    def test_the_same_scenario_is_untouched_when_the_app_has_no_credential(self):
        assert _kept(LITERAL, auth=None)

    def test_a_credential_read_from_the_environment_is_fine(self):
        # The fixture sets that variable, so this is the right credential.
        assert _kept(
            "tok = os.environ.get('BIRTHDAY_TRACKER_TOKEN') or 'test-token'\n"
            "resp = client.get('/x', headers={'Authorization': 'Bearer ' + tok})\n"
            "assert resp.status_code == 200, resp.text"
        )

    def test_a_deliberately_invalid_credential_expecting_rejection_is_fine(self):
        assert _kept(
            "resp = client.get('/x', headers={'Authorization': 'Bearer bad'})\n"
            "assert resp.status_code == 401, resp.text"
        )

    def test_the_anonymous_client_is_fine(self):
        assert _kept(
            "resp = client.anonymous().get('/x')\n"
            "assert resp.status_code == 401, resp.text"
        )

    def test_a_scenario_that_sends_nothing_extra_is_fine(self):
        assert _kept(
            "resp = client.get('/x')\nassert resp.status_code == 200, resp.text"
        )

    def test_the_header_name_is_the_contracts_not_a_fixed_one(self):
        api = ag.AuthContract("K", "X-API-Key", "")
        body = (
            "resp = client.get('/x', headers={'X-API-Key': 'nope'})\n"
            "assert resp.status_code == 200, resp.text"
        )
        assert not _kept(body, auth=api)
        assert _kept(body, auth=CONTRACT)


class TestTheContractReachesTheSuite:
    def test_the_written_conftest_carries_it(self, app_ws):
        from harness import acceptance_node as an

        scenario = _scenario(
            "resp = client.get('/x')\nassert resp.status_code == 200, resp.text"
        )
        written = an._write_integration_suite(
            str(app_ws), "tests/acceptance", [scenario], {},
            db_override=None, clock_override=None, auth=CONTRACT,
        )
        assert written
        text = (app_ws / "tests/acceptance/conftest.py").read_text()
        assert ag.auth_contract_from_conftest(text) == CONTRACT

    def test_generation_is_handed_the_contract(self, monkeypatch):
        import asyncio

        from harness import acceptance_node as an

        seen: list = []

        def _gather(workspace, story_key, **kw):
            return _ctx()

        async def _generate(ctx, **kw):
            seen.append(kw.get("auth"))
            return ag.AcceptanceGenResult(
                story_key=ctx.story_key, budget_remaining_usd=1.0,
            )

        monkeypatch.setattr(ag, "gather_story_acceptance_context", _gather)
        monkeypatch.setattr(ag, "generate_acceptance_scenarios", _generate)
        asyncio.run(an._generate_batch_scenarios(
            "/w", ["STORY-001"],
            {"scenario_source": "llm", "integration_dir": "tests/acceptance"},
            gateway=object(), budget=1.0, auth=CONTRACT,
        ))
        assert seen == [CONTRACT]

    def test_regeneration_reads_the_contract_off_the_conftest(self):
        # The regeneration path has no discovery of its own; it must agree
        # with the suite it is rewriting.
        src = ag.render_acceptance_conftest(DISC, db_env_var="X_DB", auth=CONTRACT)
        assert ag.auth_contract_from_conftest(src) == CONTRACT
        import inspect

        from harness import test_regeneration as tr

        source = inspect.getsource(tr)
        assert "auth_contract_from_conftest(conftest)" in source
        assert "auth=auth_contract" in source
