"""Deterministic build and deploy (ADR-0015).

Before this, deploy asked a model for an architecture blueprint and preferred
the model's Dockerfile; the Node template ran ``npm run build || true``; images
floated; nothing was locked; and the image deployed was not the one tested.

The end-to-end behaviour (image build, throwaway stack, promotion) was checked
against real Docker when this was written. These tests pin the decisions.
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import os
import pathlib
import stat

import pytest

from harness import appbuild as ab
from harness import appdeploy as ad
from harness import cli
from harness import deploy as dp


@pytest.fixture(autouse=True)
def _fresh_config():
    saved = ab._config
    ab._config = ab.BuildConfig()
    yield
    ab._config = saved


def _write(root, rel, text):
    p = pathlib.Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def _app(root, *, client=True, reqs="fastapi\n", main="def create_app():\n    return None\n",
         tests=True, package=None):
    _write(root, "server/app/main.py", main)
    _write(root, "server/requirements.txt", reqs)
    if client:
        _write(root, "client/package.json", json.dumps(package or {
            "dependencies": {"react-router-dom": "^6"},
            "devDependencies": {"vite": "^7.0.0", "tailwindcss": "^4.0.0"},
            "scripts": {"build": "echo nope || true", "test": "vitest run"},
        }))
    if tests:
        _write(root, "tests/test_x.py", "def test_x():\n    pass\n")
    return str(root)


# ---------------------------------------------------------------------------
# Shape
# ---------------------------------------------------------------------------

class TestShape:
    def test_factory_and_module_app_are_both_supported(self, tmp_path):
        shape, why = ab.detect_shape(_app(tmp_path))
        assert why == "" and shape.is_factory and shape.entrypoint_symbol == "create_app"
        other = tmp_path / "o"
        shape, _ = ab.detect_shape(_app(other, main="from fastapi import FastAPI\napp = FastAPI()\n"))
        assert not shape.is_factory and shape.entrypoint_symbol == "app"

    @pytest.mark.parametrize("kw,reason", [
        ({"main": "x = 1\n"}, "neither create_app"),
        ({"reqs": ""}, "no server/requirements.txt"),
    ])
    def test_anything_else_says_why(self, tmp_path, kw, reason):
        shape, why = ab.detect_shape(_app(tmp_path, **kw))
        assert shape is None and reason in why

    def test_backing_services_come_from_the_declared_libraries(self, tmp_path):
        shape, _ = ab.detect_shape(_app(tmp_path, reqs="fastapi\npsycopg[binary]\nredis==5\n"))
        assert shape.services == ("postgres", "redis")
        shape, _ = ab.detect_shape(_app(tmp_path / "s", reqs="fastapi\nredis-om\n"))
        assert "postgres" not in shape.services


# ---------------------------------------------------------------------------
# Owned files and manifests
# ---------------------------------------------------------------------------

class TestSync:
    def test_the_toolchain_is_forced_and_the_models_libraries_are_kept(self, tmp_path):
        ws = _app(tmp_path)
        ab.sync_build_files(ws)
        pkg = json.loads((tmp_path / "client/package.json").read_text())
        assert pkg["dependencies"]["react-router-dom"] == "^6"
        assert pkg["devDependencies"]["vite"].startswith("^5")
        assert pkg["devDependencies"]["tailwindcss"].startswith("^3")
        assert {"postcss", "autoprefixer"} <= set(pkg["devDependencies"])
        assert pkg["scripts"]["build"] == "tsc --noEmit -p tsconfig.build.json && vite build"
        assert pkg["scripts"]["test"] == "vitest run" and pkg["type"] == "module"

    def test_what_the_entrypoint_needs_is_declared(self, tmp_path):
        ws = _app(tmp_path, reqs="fastapi==0.115.0\n")
        ab.sync_build_files(ws)
        assert (tmp_path / "server/requirements.txt").read_text() == "fastapi==0.115.0\nuvicorn\n"

    def test_a_second_sync_changes_nothing(self, tmp_path):
        ws = _app(tmp_path)
        assert ab.sync_build_files(ws)
        assert ab.sync_build_files(ws) == []

    def test_the_theme_is_the_models_and_survives(self, tmp_path):
        ws = _app(tmp_path)
        _write(ws, "client/tailwind.theme.js", "export default { colors: { brand: '#123' } }\n")
        ab.sync_build_files(ws)
        assert "brand" in (tmp_path / "client/tailwind.theme.js").read_text()
        cfg = (tmp_path / "client/tailwind.config.js").read_text()
        assert "import theme from './tailwind.theme.js'" in cfg

    def test_vitest_gets_a_test_block_and_its_setup_file(self, tmp_path):
        ws = _app(tmp_path, package={"devDependencies": {"vitest": "^2"}})
        _write(ws, "client/src/test-setup.ts", "")
        ab.sync_build_files(ws)
        vite = (tmp_path / "client/vite.config.ts").read_text()
        assert "setupFiles: ['./src/test-setup.ts']" in vite and 'types="vitest"' in vite
        assert "jsdom" in json.loads((tmp_path / "client/package.json").read_text())["devDependencies"]

    def test_jest_projects_get_their_types_and_the_build_ignores_tests(self, tmp_path):
        ws = _app(tmp_path, package={"devDependencies": {
            "jest": "^29", "@types/jest": "^29", "@testing-library/jest-dom": "^6"}})
        ab.sync_build_files(ws)
        tsconfig = (tmp_path / "client/tsconfig.json").read_text()
        types = json.loads(tsconfig.split("\n", 1)[1])["compilerOptions"]["types"]
        assert types == ["vite/client", "jest", "@testing-library/jest-dom"]
        build = (tmp_path / "client/tsconfig.build.json").read_text()
        assert "src/**/*.test.*" in build and "tsconfig.json" in build

    def test_competing_config_flavours_are_removed(self, tmp_path):
        ws = _app(tmp_path)
        _write(ws, "client/vite.config.js", "x")
        _write(ws, "compose.yaml", "x")
        ab.sync_build_files(ws)
        assert not (tmp_path / "client/vite.config.js").exists()
        assert not (tmp_path / "compose.yaml").exists()

    def test_a_broken_package_json_is_left_for_the_build_to_report(self, tmp_path):
        ws = _app(tmp_path)
        _write(ws, "client/package.json", "{not json")
        ab.sync_build_files(ws)
        assert (tmp_path / "client/package.json").read_text() == "{not json"


class TestOwnership:
    def _apply(self, ws, rel, content="x = 1\n"):
        from harness.patcher import HybridPatcher, OperationType, PatchBlock

        return asyncio.run(HybridPatcher(ws).apply_patch(
            PatchBlock(file=rel, operation=OperationType.CREATE_FILE, content=content)))

    @pytest.mark.parametrize("rel", [
        "Dockerfile", "Makefile", "client/vite.config.ts", "server/requirements.lock",
        ".teane/serve.py", ".teane/protected.json", "./client/tsconfig.json",
    ])
    def test_the_patcher_refuses_owned_files_even_before_they_exist(self, tmp_path, rel):
        ws = str(tmp_path)
        ab.protect(ws)
        os.remove(tmp_path / ab.PROTECTED_MANIFEST) if rel == "never" else None
        result = self._apply(ws, rel)
        assert not result.success and "[protected]" in result.error

    @pytest.mark.parametrize("rel", [
        "client/package.json", "client/tailwind.theme.js", "server/requirements.txt",
        "server/app/main.py",
    ])
    def test_what_the_model_owns_stays_editable(self, tmp_path, rel):
        ws = str(tmp_path)
        ab.protect(ws)
        assert self._apply(ws, rel, "{}\n").success

    def test_a_repository_the_harness_did_not_build_is_unaffected(self, tmp_path):
        assert self._apply(str(tmp_path), "Dockerfile", "FROM scratch\n").success

    def test_the_refusal_says_where_to_put_it_instead(self, tmp_path):
        ws = str(tmp_path)
        ab.protect(ws)
        assert "tailwind.theme.js" in ab.refusal_for(ws, "client/tailwind.config.js")
        assert "package.json" in ab.refusal_for(ws, "client/vite.config.ts")

    def test_autofix_obeys_the_same_rule(self, tmp_path):
        from harness import autofix
        from harness.patcher import OperationType, PatchBlock, TextPatcher

        ws = str(tmp_path)
        ab.protect(ws)
        r = asyncio.run(autofix._apply_block(TextPatcher(ws), PatchBlock(
            file="Makefile", operation=OperationType.CREATE_FILE, content="x")))
        assert not r.success and "[protected]" in r.error

    def test_who_is_managed(self, tmp_path):
        ws = str(tmp_path)
        assert ab.manages(ws, "build")
        assert not ab.manages(ws, "patch")          # brownfield, not ours
        ab.protect(ws)
        assert ab.manages(ws, "patch")              # ours: stays owned
        ab._config = dataclasses.replace(ab._config, managed=False)
        assert not ab.manages(ws, "build")          # Java backend

    def test_operator_deploy_files_are_respected(self, tmp_path):
        _write(tmp_path, "Dockerfile", "FROM alpine\n")
        assert ab.operator_owned_deploy_files(str(tmp_path)) == ["Dockerfile"]
        ab.protect(str(tmp_path))
        assert ab.operator_owned_deploy_files(str(tmp_path)) == []


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

class TestTemplates:
    def _shape(self, **kw):
        base = dict(entrypoint_module="server.app.main", entrypoint_symbol="create_app",
                    is_factory=True, has_client=True, has_tests=True, services=())
        return ab.AppShape(**{**base, **kw})

    def test_the_dockerfile_hides_no_failure_and_pins_everything(self):
        text = ab.render_dockerfile(self._shape(), ab.BuildConfig())
        assert "|| true" not in text
        assert text.count("@sha256:") == 3
        for stage in ("AS server-deps", "AS client-build", "AS test", "AS runtime"):
            assert stage in text
        assert "--require-hashes" in text and "npm ci" in text and "npm install" not in text
        assert "USER app" in text
        assert all(t in text for t in ab.TEST_TOOLS)

    def test_no_client_and_no_tests_drop_their_stages(self):
        text = ab.render_dockerfile(self._shape(has_client=False, has_tests=False), ab.BuildConfig())
        assert "client-build" not in text and "-m pytest" not in text

    def test_rendering_is_a_pure_function(self):
        shape = self._shape()
        assert ab.render_dockerfile(shape, ab.BuildConfig()) == ab.render_dockerfile(shape, ab.BuildConfig())

    @pytest.mark.parametrize("factory", [True, False])
    def test_the_entrypoint_is_valid_python(self, factory):
        src = ab.render_serve(self._shape(is_factory=factory))
        ast.parse(src)
        assert ("app = _factory()" in src) is factory
        assert "x-request-id" in src and "index.html" in src

    def test_compose_names_an_image_and_mounts_no_source(self, tmp_path):
        ws = _app(tmp_path)
        text = ab.render_compose(ws, self._shape(), ab.BuildConfig(), image="app:abc")
        assert "image: app:abc" in text and "build:" not in text
        assert "./" not in text.replace("path: .env", "")

    def test_the_database_is_pointed_at_a_volume_through_the_apps_setting(self, tmp_path):
        ws = _app(tmp_path)
        _write(ws, "server/app/config.py",
               "from pydantic_settings import BaseSettings\nclass Settings(BaseSettings):\n"
               "    db_path: str = 'x'\n")
        text = ab.render_compose(ws, self._shape(), ab.BuildConfig(), image="i")
        assert 'DB_PATH: "/data/app.db"' in text

    def test_postgres_is_added_with_a_generated_password(self, tmp_path):
        ws = _app(tmp_path, reqs="fastapi\npsycopg[binary]\n")
        _write(ws, "server/app/config.py",
               "from pydantic_settings import BaseSettings\nclass Settings(BaseSettings):\n"
               "    database_url: str = 'x'\n")
        shape = self._shape(services=("postgres",))
        text = ab.render_compose(ws, shape, ab.BuildConfig(), image="i")
        assert "postgresql+psycopg://app:${POSTGRES_PASSWORD}@postgres" in text
        assert ab.BuildConfig().postgres_image in text
        assert "POSTGRES_PASSWORD" in ab.secret_env_vars(ws, shape)


# ---------------------------------------------------------------------------
# Locks
# ---------------------------------------------------------------------------

class _Run:
    def __init__(self, exit_code, out=""):
        self.exit_code, self.full_output, self.raw_output = exit_code, out, out
        self.timed_out = False


def _fake_sandbox(monkeypatch, exit_code=0, out="", on_run=None):
    import harness.sandbox as sandbox

    seen = []

    class Fake:
        def __init__(self, **kw):
            pass

        async def run(self, cmd):
            seen.append(cmd)
            if on_run:
                on_run(cmd)
            return _Run(exit_code, out)

    monkeypatch.setattr(sandbox, "SandboxExecutor", Fake)
    return seen


class TestLocks:
    def _writer(self, ws):
        def on_run(cmd):
            if "uv pip compile" in cmd:
                _write(ws, "server/requirements.lock", "fastapi==1 --hash=sha256:a\n")
            else:
                _write(ws, "client/package-lock.json", "{}")
        return on_run

    def test_locks_are_made_once_and_again_only_when_a_manifest_changes(self, tmp_path, monkeypatch):
        ws = _app(tmp_path)
        seen = _fake_sandbox(monkeypatch, on_run=self._writer(ws))
        assert asyncio.run(ab.ensure_locks(ws)) == []
        assert len(seen) == 2 and "--generate-hashes" in seen[0] and "--package-lock-only" in seen[1]
        assert ab.python_lock_is_fresh(ws) and ab.node_lock_is_fresh(ws)
        asyncio.run(ab.ensure_locks(ws))
        assert len(seen) == 2
        _write(ws, "server/requirements.txt", "fastapi\nhttpx\n")
        asyncio.run(ab.ensure_locks(ws))
        assert len(seen) == 3 and "uv pip compile" in seen[2]

    def test_an_unresolvable_dependency_goes_to_repair_on_its_manifest(self, tmp_path, monkeypatch):
        ws = _app(tmp_path, client=False)
        _fake_sandbox(monkeypatch, exit_code=1, out="No solution found: nope==9")
        (d,) = asyncio.run(ab.ensure_locks(ws))
        assert d["error_code"] == "DEPENDENCY_LOCK_FAILED"
        assert d["file"] == "server/requirements.txt" and "nope==9" in d["message"]

    def test_locking_can_be_switched_off(self, tmp_path, monkeypatch):
        seen = _fake_sandbox(monkeypatch)
        ab._config = dataclasses.replace(ab._config, lock_dependencies=False)
        assert asyncio.run(ab.ensure_locks(_app(tmp_path))) == [] and seen == []

    def test_the_sandbox_installs_from_a_fresh_lock_only(self, tmp_path, monkeypatch):
        from harness import graph

        ws = _app(tmp_path, client=False)
        assert "-r server/requirements.txt" in graph._compose_prod_smoke_install_step(ws)
        _write(ws, "server/requirements.lock", "x\n")
        ab.stamp_python_lock(ws)
        assert "-r server/requirements.lock" in graph._compose_prod_smoke_install_step(ws)
        _write(ws, "server/requirements.txt", "changed\n")
        assert "-r server/requirements.txt" in graph._compose_prod_smoke_install_step(ws)

    def test_the_sandbox_test_tools_are_the_pinned_ones(self):
        from harness import graph
        assert all(t in graph._uv_venv_prefix() for t in ab.TEST_TOOLS)


# ---------------------------------------------------------------------------
# Image build, verification, promotion
# ---------------------------------------------------------------------------

class TestBuildAndVerify:
    def test_the_tag_follows_the_sources(self, tmp_path):
        ws = _app(tmp_path)
        first = ad.image_tag(ws)
        _write(ws, "client/node_modules/x.js", "ignored")
        assert ad.image_tag(ws) == first
        _write(ws, "server/app/main.py", "def create_app():\n    return 1\n")
        assert ad.image_tag(ws) != first
        assert ad.image_tag(ws, "linux/amd64").endswith("-linux-amd64")

    @pytest.mark.parametrize("stage,file", [
        ("server-deps", "server/requirements.txt"), ("test", "tests"),
        ("client-build", "client/package.json"),
    ])
    def test_a_failed_stage_names_where_to_look(self, stage, file):
        (d,) = ad.build_diagnostics(f"#9 [{stage} 2/3] RUN x\nERROR: failed to solve\n [{stage} 2/3]")
        assert d["file"] == file and d["error_code"] == "DEPLOYMENT_BUILD_FAILED"

    def test_frontend_type_errors_point_at_the_source_once(self):
        out = ("#12 [client-build 6/6] RUN npm run build\n"
               "#12 0.508 src/App.tsx(2,9): error TS2322: nope\nERROR: x\n"
               " > [client-build 6/6] RUN npm run build:\n0.508 src/App.tsx(2,9): error TS2322: nope\n")
        (d,) = ad.build_diagnostics(out)
        assert (d["file"], d["line"], d["error_code"]) == ("client/src/App.tsx", 2, "TS2322")

    OPENAPI = {"paths": {
        "/api/items/x": {"get": {"security": [{"HTTPBearer": []}]}},
        "/api/health": {"get": {}},
    }}

    def _fetch(self, anon=401, wrong=401, good=200, openapi=None):
        description = self.OPENAPI if openapi is None else openapi

        def fetch(url, headers):
            if url.endswith("/openapi.json"):
                return 200, "application/json", json.dumps(description)
            if url.endswith("/api/items/x"):
                auth = headers.get("Authorization", "")
                status = anon if not auth else (good if auth.endswith("real") else wrong)
                return status, "application/json", ""
            return 200, "text/html", "<html>"
        return fetch

    def _checks(self, declares_scheme=True, **kw):
        from harness.acceptance_gen import AuthContract

        shape = ab.AppShape("m", "create_app", True, True, False, ())
        return {c.name: c for c in ad.http_checks(
            "http://h", shape, auth=AuthContract("T"), token="real",
            declares_scheme=declares_scheme, fetch=self._fetch(**kw))}

    def test_a_correct_app_passes_every_check(self):
        checks = self._checks()
        assert all(c.ok for c in checks.values()) and len(checks) == 6

    @pytest.mark.parametrize("kw,failed", [
        ({"anon": 200, "wrong": 200}, "a request with no credential is rejected"),
        ({"wrong": 200}, "a request with a wrong credential is rejected"),
        ({"good": 401}, "the configured credential is accepted"),
    ])
    def test_each_auth_fault_fails_its_check(self, kw, failed):
        assert self._checks(**kw)[failed].ok is False

    def test_the_routes_probed_are_the_running_apps_secured_ones(self):
        any_secured, routes = ad.secured_routes({"paths": {
            "/api/items": {"get": {"security": [{"b": []}]}, "post": {}},
            "/api/items/{id}": {"get": {"security": [{"b": []}]}},
            "/api/search": {"get": {"security": [{"b": []}],
                                    "parameters": [{"in": "query", "required": True}]}},
            "/health": {"get": {}},
        }})
        assert any_secured and routes == ["/api/items"]

    def test_public_only_gets_do_not_fail_a_correct_app(self):
        doc = {"paths": {"/health": {"get": {}},
                         "/api/items": {"post": {"security": [{"b": []}]}}}}
        (check,) = [c for c in self._checks(openapi=doc).values() if c.name == "authentication"]
        assert check.ok and "not checked" in check.detail

    def test_a_scheme_that_no_route_requires_fails(self):
        doc = {"paths": {"/api/items": {"get": {}}}}
        assert self._checks(openapi=doc)["a request with no credential is rejected"].ok is False
        skipped = self._checks(openapi=doc, declares_scheme=False)["authentication"]
        assert skipped.ok

    def test_errors_in_the_logs_fail_even_when_checks_pass(self):
        logs = ('app-1 | {"level": "INFO"}\napp-1 | {"level": "ERROR", "status": 500}\n'
                "app-1 | Traceback (most recent call last):\n")
        assert len(ad.scan_logs(logs)) == 2
        assert ad.scan_logs('app-1 | INFO: "GET /error HTTP/1.1" 200 OK') == []


class TestPromotion:
    def _fake_docker(self, monkeypatch, *, fail=None):
        seen = []

        async def run_cmd(argv, *, cwd, timeout):
            line = " ".join(argv)
            seen.append(line)
            if fail and fail in line:
                return 1, "denied"
            if "image inspect" in line:
                return 0, '["reg.example/app@sha256:feed"]\n'
            if " ps " in f" {line} ":
                return 0, '{"Service":"app","State":"running","Health":"healthy"}\n'
            return 0, ""

        monkeypatch.setattr(ad, "run_cmd", run_cmd)
        return seen

    def _shape(self):
        return ab.AppShape("server.app.main", "create_app", True, False, False, ())

    def _promote(self, ws, env, name="prod"):
        base = {"platform": "", "registry": "", "docker_context": "", "env_file": ""}
        return asyncio.run(ad.promote(ws, "app:abc", self._shape(), name, {**base, **env}))

    def test_local_runs_the_tag_that_was_verified(self, tmp_path, monkeypatch):
        seen = self._fake_docker(monkeypatch)
        diags, info = self._promote(_app(tmp_path), {}, name="local")
        assert diags == [] and info["image"] == "app:abc"
        assert "image: app:abc" in (tmp_path / ab.COMPOSE_FILE).read_text()
        assert not any("docker build" in c or "push" in c for c in seen)

    def test_a_registry_deploy_runs_the_pushed_digest(self, tmp_path, monkeypatch):
        seen = self._fake_docker(monkeypatch)
        diags, info = self._promote(_app(tmp_path), {"registry": "reg.example/app"})
        assert diags == [] and info["image"] == "reg.example/app@sha256:feed"
        assert "docker push reg.example/app:abc" in seen

    def test_a_context_without_a_registry_receives_the_image(self, tmp_path, monkeypatch):
        seen = self._fake_docker(monkeypatch)
        self._promote(_app(tmp_path), {"docker_context": "devbox"})
        assert any(c.startswith("docker save") for c in seen)
        assert any(c.startswith("docker --context devbox load") for c in seen)
        assert any(c.startswith("docker --context devbox compose") and " up " in f"{c} " for c in seen)

    def test_a_push_refused_is_not_the_applications_fault(self, tmp_path, monkeypatch):
        self._fake_docker(monkeypatch, fail="push")
        diags, info = self._promote(_app(tmp_path), {"registry": "reg.example/app"})
        assert info == {} and "not the application" in diags[0]["message"]

    def test_clean_removes_volumes_only_when_asked(self, tmp_path, monkeypatch):
        seen = self._fake_docker(monkeypatch)
        self._promote(_app(tmp_path), {}, name="local")
        assert not any("--volumes" in c for c in seen)

    def test_the_env_file_is_created_private_and_never_overwritten(self, tmp_path):
        ws = _app(tmp_path)
        shape = ab.AppShape("m", "create_app", True, False, False, ("postgres",))
        assert ad.ensure_env_file(ws, shape) == ["POSTGRES_PASSWORD"]
        env = tmp_path / ".env"
        assert stat.S_IMODE(env.stat().st_mode) == 0o600
        first = env.read_text()
        assert ad.ensure_env_file(ws, shape) == [] and env.read_text() == first
        assert (tmp_path / ".env.example").read_text() == "POSTGRES_PASSWORD=\n"

    def test_a_missing_secret_is_added_and_other_lines_are_kept(self, tmp_path):
        ws = _app(tmp_path)
        _write(ws, ".env", "LOG_LEVEL=debug")
        _write(ws, ".env.example", "LOG_LEVEL=info\n")
        shape = ab.AppShape("m", "create_app", True, False, False, ("postgres",))
        assert ad.ensure_env_file(ws, shape) == ["POSTGRES_PASSWORD"]
        assert (tmp_path / ".env").read_text().startswith("LOG_LEVEL=debug\nPOSTGRES_PASSWORD=")
        assert (tmp_path / ".env.example").read_text() == "LOG_LEVEL=info\nPOSTGRES_PASSWORD=\n"

    @pytest.mark.parametrize("lib,driver", [
        ("psycopg[binary]", "psycopg"), ("psycopg2-binary", "psycopg2"), ("asyncpg", "asyncpg"),
    ])
    def test_the_database_url_names_the_listed_driver(self, tmp_path, lib, driver):
        ws = _app(tmp_path, reqs=f"fastapi\n{lib}\n")
        _write(ws, "server/app/config.py",
               "from pydantic_settings import BaseSettings\nclass Settings(BaseSettings):\n"
               "    database_url: str = 'x'\n")
        shape, _ = ab.detect_shape(ws)
        assert f"postgresql+{driver}://" in ab.render_compose(ws, shape, ab.BuildConfig(), image="i")

    def test_two_workspaces_of_one_name_do_not_share_a_project(self, tmp_path, monkeypatch):
        self._fake_docker(monkeypatch)
        a = self._promote(_app(tmp_path / "one" / "app"), {}, name="local")[1]["project"]
        b = self._promote(_app(tmp_path / "two" / "app"), {}, name="local")[1]["project"]
        assert a != b

    def test_environments(self):
        assert ad.environment("local") is not None and not ad.is_remote(ad.environment("local"))
        assert ad.environment("prod") is None
        cfg = ab.BuildConfig.from_dict({"environments": {"prod": {"registry": "r/a"}}})
        assert ad.is_remote(ad.environment("prod", cfg))


# ---------------------------------------------------------------------------
# The node
# ---------------------------------------------------------------------------

@pytest.fixture
def pipeline(monkeypatch):
    """deployment_node with Docker replaced; records what it did."""
    did = {"build": 0, "verify": 0, "promote": 0, "diags": {}, "verify_ok": True}

    async def locks(*a, **k):
        return did["diags"].get("lock", [])

    async def build(*a, **k):
        did["build"] += 1
        return did["diags"].get("build", [])

    async def verify(*a, **k):
        did["verify"] += 1
        ok = did["verify_ok"]
        return ad.Verification(ok=ok, checks=[ad.Check("x", ok, "d")])

    async def promote(ws, tag, shape, name, env, **k):
        did["promote"] += 1
        return did["diags"].get("promote", []), {"image": tag, "environment": name, "status": "ok"}

    monkeypatch.setattr(ab, "ensure_locks", locks)
    monkeypatch.setattr(ad, "build_image", build)
    monkeypatch.setattr(ad, "verify_stack", verify)
    monkeypatch.setattr(ad, "promote", promote)
    monkeypatch.setenv("HARNESS_AUTO_APPROVE", "true")
    return did


def _node(ws, **state):
    base = {"workspace_path": ws, "flow": "build", "dev_deployment": True,
            "loop_counter": {}, "node_state": {}, "messages": []}
    return asyncio.run(dp.deployment_node({**base, **state}))


def _result(out):
    return out["node_state"]["deployment"]


class TestTheNode:
    def test_a_build_verifies_and_promotes_nothing(self, tmp_path, pipeline):
        out = _node(_app(tmp_path), dev_deployment=False)
        assert _result(out)["verified_only"] and pipeline["verify"] == 1 and pipeline["promote"] == 0

    def test_a_deploy_builds_verifies_then_promotes(self, tmp_path, pipeline):
        out = _node(_app(tmp_path))
        assert _result(out)["success"] and (pipeline["build"], pipeline["verify"], pipeline["promote"]) == (1, 1, 1)
        assert out["compiler_errors"] == []
        # `teane deploy` never compiles: without this a good deploy exited 1.
        assert out["exit_code"] == 0

    def test_a_failed_verification_goes_to_repair_and_is_never_promoted(self, tmp_path, pipeline):
        pipeline["verify_ok"] = False
        out = _node(_app(tmp_path))
        assert out["compiler_errors"][0]["error_code"] == "DEPLOYMENT_VERIFICATION_FAILED"
        assert _result(out)["success"] is False and pipeline["promote"] == 0
        assert out["exit_code"] == 1
        assert out["loop_counter"]["deployment"] == 1

    @pytest.mark.parametrize("step", ["lock", "build"])
    def test_lock_and_build_failures_go_to_repair(self, tmp_path, pipeline, step):
        pipeline["diags"][step] = [{"error_code": "X_FAILED", "file": "f", "message": "m"}]
        out = _node(_app(tmp_path))
        assert out["compiler_errors"] and pipeline["promote"] == 0

    def test_a_promotion_failure_is_never_sent_to_a_model(self, tmp_path, pipeline):
        pipeline["diags"]["promote"] = [{"error_code": "DEPLOYMENT_PROMOTION_FAILED", "message": "denied"}]
        out = _node(_app(tmp_path))
        assert out["compiler_errors"] == [] and _result(out)["success"] is False
        from harness.graph import route_after_deployment
        assert route_after_deployment({**out}) == "__end__"

    def test_an_unknown_environment_stops_before_building(self, tmp_path, pipeline):
        out = _node(_app(tmp_path), deploy_environment="nowhere")
        assert _result(out)["reason"] == "unknown_environment" and pipeline["build"] == 0

    def test_a_remote_environment_needs_this_deploys_yes(self, tmp_path, pipeline):
        ab._config = dataclasses.replace(ab._config, environments={"prod": {"registry": "r/a"}})
        ws = _app(tmp_path)
        out = _node(ws, deploy_environment="prod")   # CI auto-approve is set: not enough
        assert _result(out)["skipped"] and pipeline["promote"] == 0
        out = _node(ws, deploy_environment="prod", confirm_promote=True)
        assert _result(out)["success"] and pipeline["promote"] == 1

    def test_a_local_deploy_without_consent_or_terminal_fails_closed(self, tmp_path, pipeline, monkeypatch):
        monkeypatch.delenv("HARNESS_AUTO_APPROVE")
        monkeypatch.delenv("CI", raising=False)
        out = _node(_app(tmp_path))
        assert _result(out)["skipped"] and pipeline["promote"] == 0

    def test_an_unpackageable_build_is_repaired_but_a_foreign_one_is_not(self, tmp_path, pipeline):
        ws = _app(tmp_path, main="x = 1\n")
        assert _node(ws)["compiler_errors"][0]["error_code"] == "DEPLOYMENT_UNSUPPORTED_SHAPE"
        out = _node(_app(tmp_path / "f", main="x = 1\n"), flow="deploy")
        assert out["compiler_errors"] == [] and _result(out)["reason"] == "unsupported_shape"

    def test_a_workspace_teane_did_not_build_is_not_touched_without_adopt(self, tmp_path, pipeline):
        ws = _app(tmp_path)
        before = (tmp_path / "client/package.json").read_text()
        out = _node(ws, flow="deploy")
        assert _result(out)["reason"] == "not_harness_built" and "--adopt" in _result(out)["detail"]
        assert (tmp_path / "client/package.json").read_text() == before
        assert not (tmp_path / "Dockerfile").exists() and not (tmp_path / ".teane").exists()
        assert pipeline["build"] == 0
        out = _node(ws, flow="deploy", adopt_build_files=True)
        assert _result(out)["success"] and (tmp_path / "Dockerfile").exists()

    def test_a_stack_teane_does_not_template_says_what_to_do(self, tmp_path, pipeline):
        ab._config = dataclasses.replace(ab._config, managed=False)
        out = _node(_app(tmp_path), flow="deploy")
        assert "own Dockerfile and docker-compose.yml" in _result(out)["detail"]
        assert not (tmp_path / "Dockerfile").exists()

    @pytest.mark.parametrize("state,reason", [
        ({"flow": "deploy"}, "not_harness_built"),
        ({"deploy_environment": "nowhere"}, "unknown_environment"),
    ])
    def test_a_refusal_ends_the_run_instead_of_reaching_hitl(self, tmp_path, pipeline, state, reason):
        """Headless HITL auto-resumed into compile → repair, which rewrote the
        refused repository's package.json."""
        from harness.graph import route_after_deployment

        out = _node(_app(tmp_path), **state)
        assert _result(out)["reason"] == reason and _result(out)["blocked"] is True
        assert out["exit_code"] == 1
        assert route_after_deployment(out) == "__end__"

    def test_the_outcome_is_recorded_where_later_nodes_cannot_erase_it(self, tmp_path, pipeline):
        pipeline["verify_ok"] = False
        out = _node(_app(tmp_path))
        assert out["deployment_status"] == {"success": False, "phase": "verification"}

    def test_written_files_are_reported_for_the_commit(self, tmp_path, pipeline):
        out = _node(_app(tmp_path), modified_files=["server/app/main.py"])
        assert {"server/app/main.py", "Dockerfile", ".teane/serve.py"} <= set(out["modified_files"])

    def test_a_remote_confirmation_is_used_up(self, tmp_path, pipeline):
        ab._config = dataclasses.replace(ab._config, environments={"prod": {"registry": "r/a"}})
        out = _node(_app(tmp_path), deploy_environment="prod", confirm_promote=True)
        assert out["confirm_promote"] is False

    def test_a_repository_with_its_own_files_is_run_as_written(self, tmp_path, pipeline, monkeypatch):
        ws = _app(tmp_path)
        _write(ws, "Dockerfile", "FROM alpine\n")
        _write(ws, "docker-compose.yml", "services: {}\n")
        seen = []

        async def run_cmd(argv, **k):
            seen.append(argv)
            return 0, ""

        async def healthy(*a, **k):
            return {"success": True, "healthy": ["app"]}

        monkeypatch.setattr(ad, "run_cmd", run_cmd)
        monkeypatch.setattr(dp, "health_check_loop", healthy)
        out = _node(ws, flow="deploy")
        assert _result(out)["success"] and "--build" in seen[0]
        assert (tmp_path / "Dockerfile").read_text() == "FROM alpine\n"
        assert pipeline["build"] == 0

    def test_disabled_is_skipped(self, tmp_path):
        out = _node(str(tmp_path), deployment_config={"enabled": False})
        assert _result(out)["skipped"]

    def test_no_model_is_involved(self):
        source = pathlib.Path(dp.__file__).read_text()
        for name in ("get_gateway", ".dispatch(", "synthesize_architecture"):
            assert name not in source


# ---------------------------------------------------------------------------
# Routing, flags, config
# ---------------------------------------------------------------------------

class TestRouting:
    def _route(self, ws, **state):
        from harness.graph import _resolve_post_eos_destination
        return _resolve_post_eos_destination({"workspace_path": ws, "node_state": {}, **state})

    def test_a_build_of_a_packageable_app_is_verified(self, tmp_path):
        assert self._route(_app(tmp_path), flow="build") == "deployment_node"

    def test_other_builds_end_as_before(self, tmp_path):
        assert self._route(str(tmp_path), flow="build") == "installation_doc_node"
        assert self._route(_app(tmp_path), flow="patch") == "installation_doc_node"
        ab._config = dataclasses.replace(ab._config, verify_image=False)
        assert self._route(_app(tmp_path), flow="build") == "installation_doc_node"

    def test_a_failed_verification_is_run_again_after_repair_up_to_the_cap(self, tmp_path):
        failed = {"deployment_status": {"success": False}}
        assert self._route(str(tmp_path), loop_counter={"deployment": 1}, **failed) == "deployment_node"
        assert self._route(str(tmp_path), loop_counter={"deployment": 3}, **failed) == "human_intervention_node"
        capped = self._route(
            str(tmp_path), loop_counter={"deployment": 1},
            deployment_config={"max_deployment_attempts": 1}, **failed)
        assert capped == "human_intervention_node"

    def test_the_security_scan_replacing_node_state_does_not_forget_a_failure(self, tmp_path):
        """security_scan_node returns node_state={"security_scan": ...}."""
        assert self._route(
            str(tmp_path), node_state={"security_scan": {"passed": True}},
            loop_counter={"deployment": 1}, deployment_status={"success": False},
        ) == "deployment_node"

    def test_a_real_graph_re_verifies_after_the_node_state_is_replaced(self, tmp_path):
        """Through LangGraph itself: the channel survives a node that replaces
        node_state, which a hand-built state dict cannot show."""
        from langgraph.graph import END, START, StateGraph

        from harness.graph import AgentState, _resolve_post_eos_destination

        seen = []
        g = StateGraph(AgentState)
        g.add_node("deploy", lambda s: {"deployment_status": {"success": False},
                                        "node_state": {"deployment": {"success": False}}})
        g.add_node("scan", lambda s: {"node_state": {"security_scan": {"passed": True}}})
        g.add_node("route", lambda s: seen.append(_resolve_post_eos_destination(s)) or {})
        g.add_edge(START, "deploy")
        g.add_edge("deploy", "scan")
        g.add_edge("scan", "route")
        g.add_edge("route", END)
        g.compile().invoke({"workspace_path": str(tmp_path), "loop_counter": {}})
        assert seen == ["deployment_node"]

    def test_an_owned_makefile_never_becomes_the_build_command(self, tmp_path):
        ws = _app(tmp_path)
        ab.sync_build_files(ws)
        assert (tmp_path / "Makefile").exists()
        cmd = cli.resolve_build_command({}, ws, is_greenfield=False)
        assert cmd != "make build" and "pytest" in cmd

    def test_a_python_web_attempt_with_the_wrong_shape_is_not_passed_over(self, tmp_path):
        assert self._route(_app(tmp_path, main="x = 1\n"), flow="build") == "deployment_node"

    def test_flow_deploy_starts_at_the_node(self):
        from harness.graph import route_after_start
        assert route_after_start({"flow": "deploy"}) == "deployment_node"


class TestFlagsAndConfig:
    @pytest.mark.parametrize("argv", [
        ["build", "--cd-discovery=true", "-w", "/x"],
        ["build", "--cd-discovery", "true", "-w", "/x"],
        ["build", "--cd-discovery", "-w", "/x"],
    ])
    def test_a_stored_retired_flag_is_dropped_not_fatal(self, argv):
        assert cli._drop_retired_flags(argv) == ["build", "-w", "/x"]

    def _raw(self):
        raw = json.load(open("config/config.json"))
        raw.pop("_help", None)
        return raw

    def test_the_shipped_build_section_is_valid_and_pinned(self):
        raw = self._raw()
        cli.validate_config_strict(raw, source="c")
        for key in ("python_image", "node_image", "postgres_image", "redis_image"):
            assert "@sha256:" in raw["build"][key]
        assert ab.BuildConfig.from_dict(raw["build"]).python_image == ab.BuildConfig().python_image

    def test_a_misspelt_key_is_rejected(self):
        raw = self._raw()
        raw["build"]["verify"] = True
        with pytest.raises(cli.ConfigError):
            cli.validate_config_strict(raw, source="c")

    def test_the_port_is_the_operators_network_policy_and_java_is_unmanaged(self):
        raw = self._raw()
        raw["deployment_defaults"]["network"]["public_http_port"] = 9100
        cli._init_build_config(raw)
        assert ab.get_config().host_port == 9100 and ab.get_config().managed
        raw["core_languages"] = {**raw["core_languages"], "backend_language": "Java"}
        cli._init_build_config(raw)
        assert ab.get_config().managed is False

    def test_every_build_key_is_documented(self):
        text = open("config/config_help.md").read()
        for key in self._raw()["build"]:
            assert f"**`{key}`**" in text, key
