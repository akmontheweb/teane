"""ADR-0016 decision 5 — every screen opened in a browser, with no model."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from pathlib import Path

import pytest

from harness import acceptance_node as an
from harness import screen_probe as sp
from harness import screen_probe_runner as runner


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def app(tmp_path: Path) -> Path:
    """A harness-built app with a frontend and token authentication."""
    _write(tmp_path, ".teane/serve.py", "app = None\n")
    _write(tmp_path, "server/app/main.py", "def create_app():\n    return None\n")
    _write(tmp_path, "server/requirements.txt", "fastapi\nuvicorn\n")
    _write(tmp_path, "server/app/config.py", (
        "from pydantic_settings import BaseSettings, SettingsConfigDict\n"
        "class Settings(BaseSettings):\n"
        "    model_config = SettingsConfigDict(env_prefix='APP_')\n"
        "    api_token: str | None = None\n"
        "    db_path: str = 'app.db'\n"
    ))
    _write(tmp_path, "server/app/security.py",
           "from fastapi.security import HTTPBearer\nbearer = HTTPBearer()\n")
    _write(tmp_path, "client/package.json", "{}\n")
    _write(tmp_path, "client/src/App.tsx", "export default function App() { return null; }\n")
    _write(tmp_path, "client/src/api/client.ts",
           "export const get = () => fetch('/api/x', {headers: {Authorization: ''}});\n")
    return tmp_path


# --- what there is to probe -------------------------------------------------

def test_routes_are_the_fixed_absolute_ones_the_router_declares(app: Path) -> None:
    _write(app, "client/src/routes.tsx", (
        'import { Route } from "react-router-dom";\n'
        '<Route path="/settings" element={<S/>} />\n'
        '<Route path="/people/:id" element={<P/>} />\n'
        '<Route path="child" element={<C/>} />\n'
        '<Route path="*" element={<N/>} />\n'
        'const r = [{ path: "/import" }];\n'
    ))
    _write(app, "client/src/api/other.ts", 'const q = { path: "/not-a-route" };\n')
    _write(app, "client/src/routes.test.tsx",
           'import {Route} from "react-router-dom";\n<Route path="/from-a-test"/>\n')
    assert sp.discover_screen_routes(str(app)) == ["/", "/settings", "/import"]


def test_an_app_without_a_router_has_the_root_screen(app: Path) -> None:
    assert sp.discover_screen_routes(str(app)) == ["/"]


def test_applicability(app: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    assert sp.applicability(str(app))[0] is not None
    assert sp.applicability(str(tmp_path_factory.mktemp("bare")))[1].startswith("not a harness-built")
    _write(app, "server/requirements.txt", "fastapi\nredis\n")
    shape, why = sp.applicability(str(app))
    assert shape is None and "redis" in why
    _write(app, "server/requirements.txt", "fastapi\n")
    os.remove(app / "client/src/App.tsx")
    assert sp.applicability(str(app))[1] == "no frontend yet"


def test_the_server_gets_what_production_gives_it_and_nothing_else(app: Path, tmp_path: Path) -> None:
    shape, _ = sp.applicability(str(app))
    config = sp.runner_config(str(app), shape, sp.ProbeSettings())
    assert config["env"] == {"APP_DB_PATH": "{data}/app.db"}
    assert config["secret_env"] == ["APP_API_TOKEN"]
    env, values = runner.app_environment("/x/app", str(tmp_path), config)
    assert env["APP_DB_PATH"] == f"{tmp_path}/data/app.db"
    assert env["APP_API_TOKEN"] == values[0] and len(values[0]) > 20
    # The value is made inside the container, never written to the config file.
    assert values[0] not in json.dumps(config)


def test_settings_come_from_config_and_are_clamped() -> None:
    s = sp.ProbeSettings.from_config({
        "screen_probes": False, "screen_pids_limit": 5, "screen_probe_max_pages": 10_000,
        "screen_memory_limit": "3g", "screen_repair_rounds_per_batch": 0,
    })
    assert (s.enabled, s.pids_limit, s.max_pages, s.memory_limit, s.repair_rounds) == (
        False, 100, 200, "3g", 0)
    assert sp.ProbeSettings.from_config(None) == sp.ProbeSettings()


# --- inside the container ---------------------------------------------------

def test_only_same_origin_pages_are_followed() -> None:
    origin = "http://127.0.0.1:9"
    assert runner.screen_path(f"{origin}/settings#top", origin) == "/settings"
    assert runner.screen_path(origin, origin) == "/"
    for href in (f"{origin}/api/v1/x", f"{origin}/health", f"{origin}/logo.png",
                 "https://example.com/a", "mailto:a@example.com"):
        assert runner.screen_path(href, origin) == "", href


def test_a_polling_failure_is_reported_once() -> None:
    one = {"screen": "/", "kind": "api", "method": "GET", "url": "/api/x",
           "status": 500, "detail": "a"}
    assert runner.distinct([one, {**one, "detail": "b"}]) == [one]


class _Request:
    def __init__(self, headers: dict) -> None:
        self.resource_type = "fetch"
        self.method = "GET"
        self.url = "http://h/api/x"
        self.headers = headers
        self.failure = None


class _Response:
    status = 401

    def __init__(self, headers: dict) -> None:
        self.url = "http://h/api/x"
        self.request = _Request(headers)

    def text(self) -> str:
        return '{"error": "no"}'


class _Page:
    def __init__(self, *, rendered=True, sign_in=False, error="", headers=None) -> None:
        self.handlers: dict = {}
        self.rendered, self.sign_in, self.error = rendered, sign_in, error
        self.headers = headers or {}

    def on(self, event, fn):
        self.handlers[event] = fn

    def set_default_timeout(self, _ms):
        pass

    def goto(self, *_a, **_k):
        self.handlers["response"](_Response(self.headers))
        if self.error:
            self.handlers["pageerror"](self.error)

    def wait_for_load_state(self, *_a, **_k):
        pass

    def wait_for_timeout(self, _ms):
        pass

    def evaluate(self, _js):
        return self.rendered

    def query_selector(self, _sel):
        return object() if self.sign_in else None

    def eval_on_selector_all(self, *_a):
        return ["http://h/next"]


class _Browser:
    def __init__(self, page: _Page) -> None:
        self.page = page

    def new_context(self):
        page = self.page
        return type("C", (), {"new_page": lambda _s: page, "close": lambda _s: None})()


def test_a_screen_reports_blank_errors_and_failed_calls() -> None:
    failures, links = runner.probe_screen(
        _Browser(_Page(rendered=False, error="boom")), "http://h", "/", 1000)
    assert [f["kind"] for f in failures] == ["blank", "pageerror", "api"]
    assert failures[-1]["status"] == 401 and failures[-1]["sent_credential"] is False
    assert links == ["/next"]


def test_a_sign_in_page_may_be_refused_before_the_user_signs_in() -> None:
    failures, _ = runner.probe_screen(_Browser(_Page(sign_in=True)), "http://h", "/", 1000)
    assert failures == []
    # ...but not once it did send a credential.
    failures, _ = runner.probe_screen(
        _Browser(_Page(sign_in=True, headers={"authorization": "x"})), "http://h", "/", 1000)
    assert [f["kind"] for f in failures] == ["api"]


def test_a_stalled_browser_step_is_cut_off() -> None:
    stalled: list = []
    done = threading.Event()

    def _on_stall(step: str, limit: float) -> None:
        stalled.append((step, limit))
        done.set()

    watchdog = runner.Watchdog(_on_stall)
    watchdog.beat("starting the browser", 0.1)
    watchdog.beat("opening /")
    assert done.wait(5)
    assert stalled == [("opening /", 0.1)]


def test_a_finished_probe_is_never_cut_off() -> None:
    stalled: list = []
    watchdog = runner.Watchdog(lambda *a: stalled.append(a))
    watchdog.beat("x", 0.1)
    watchdog.stop()
    time.sleep(0.8)
    assert stalled == []


@pytest.mark.parametrize("stage,code", [("client_install", 1), ("client_build", 0), ("browser", 0)])
def test_only_a_failed_download_is_a_failed_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, stage: str, code: int,
) -> None:
    """So the sandbox's infrastructure handling (ADR-0011) gets to see it."""
    from harness import infra

    detail = "npm error code ENOTFOUND\nnpm error getaddrinfo ENOTFOUND registry.npmjs.org"
    monkeypatch.setattr(runner, "probe", lambda _c: {
        "status": "unverified", "stage": stage, "detail": detail})
    _write(tmp_path, "config.json", "{}")
    assert runner.main(["runner", str(tmp_path / "config.json")]) == code
    out = capsys.readouterr().out
    assert sp.parse_result(out).stage == stage
    if code:
        assert infra.classify_output(out).kind == infra.KIND_NETWORK


def test_an_unchecked_run_does_not_clear_a_broken_screen(app: Path) -> None:
    unchecked = sp.ScreenProbeResult("unverified", stage="browser")
    sp.save_state(str(app), "s1", "a", _BROKEN)
    sp.save_state(str(app), "s1", "b", unchecked)
    assert sp.load_state(str(app))["status"] == "failed"
    sp.save_state(str(app), "s1", "c", sp.ScreenProbeResult("passed"))
    assert sp.load_state(str(app))["status"] == "passed"
    sp.save_state(str(app), "s2", "d", unchecked)
    assert sp.load_state(str(app))["status"] == "unverified"


# --- running ----------------------------------------------------------------

class _Run:
    def __init__(self, output: str, exit_code: int = 0, timed_out: bool = False) -> None:
        self.full_output = self.raw_output = output
        self.exit_code = exit_code
        self.timed_out = timed_out


def _fake_sandbox(monkeypatch: pytest.MonkeyPatch, run: _Run) -> dict:
    seen: dict = {}

    class _Executor:
        def __init__(self, workspace_path, allow_network, sandbox_config):
            seen.update(network=allow_network, config=sandbox_config, ws=workspace_path)

        async def run(self, command):
            seen["command"] = command
            seen["files"] = sorted(os.listdir(os.path.join(seen["ws"], sp.PROBE_DIR)))
            return run

    monkeypatch.setattr("harness.sandbox.SandboxExecutor", _Executor)
    return seen


def _run_probe(app: Path) -> sp.ScreenProbeResult:
    shape, _ = sp.applicability(str(app))
    return asyncio.run(sp.run_screen_probe(
        str(app), shape, install_step="uv pip install -r server/requirements.txt",
        settings=sp.ProbeSettings(), sandbox_config={"docker_memory_limit": "512m"}))


def test_the_probe_runs_with_its_own_limits_and_leaves_nothing(
    app: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    line = runner.RESULT_MARKER + json.dumps({
        "status": "passed", "screens": ["/"], "peak_memory_bytes": 300 * 1024 * 1024,
        "peak_pids": 90})
    seen = _fake_sandbox(monkeypatch, _Run(f"noise\n{line}\n"))
    result = _run_probe(app)
    assert (result.status, result.screens, result.peak_memory_mb, result.peak_pids) == (
        "passed", ["/"], 300, 90)
    assert seen["config"]["docker_memory_limit"] == "2g"
    assert seen["config"]["docker_pids_limit"] == 512
    assert seen["files"] == ["config.json", "runner.py"]
    assert seen["command"].startswith("uv pip install -r server/requirements.txt && ")
    assert not (app / sp.PROBE_DIR).exists()


@pytest.mark.parametrize("run,stage", [
    (_Run("resolver error", 1), "install"),
    (_Run("__SCREEN_INSTALL_OK__\nSegfault", 139), "probe"),
    (_Run("", -9, timed_out=True), "timeout"),
])
def test_a_probe_that_could_not_run_is_unverified(
    app: Path, monkeypatch: pytest.MonkeyPatch, run: _Run, stage: str,
) -> None:
    _fake_sandbox(monkeypatch, run)
    result = _run_probe(app)
    assert (result.status, result.stage) == ("unverified", stage)


def test_a_starved_probe_names_the_limit_it_hit(
    app: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    line = runner.RESULT_MARKER + json.dumps({
        "status": "unverified", "stage": "browser", "detail": "Target crashed",
        "peak_pids": 512})
    _fake_sandbox(monkeypatch, _Run(line))
    assert "screen_pids_limit=512" in _run_probe(app).detail


# --- diagnostics ------------------------------------------------------------

def test_a_page_with_no_credential_names_both_sides(app: Path) -> None:
    result = sp.ScreenProbeResult("failed", failures=[
        {"screen": s, "kind": "api", "method": "GET", "url": "/api/x", "status": 401,
         "detail": "", "sent_credential": False}
        for s in ("/", "/settings")
    ])
    diags = sp.to_diagnostics(str(app), result)
    assert [d["file"] for d in diags] == ["server/app/main.py", "client/src/api/client.ts"]
    assert {d["error_code"] for d in diags} == {sp.CODE_API}
    assert "/, /settings" in diags[0]["message"]
    assert "sent no credential" in diags[0]["message"]


def test_a_server_error_carries_the_server_log(app: Path) -> None:
    result = sp.ScreenProbeResult("failed", server_log="Traceback: KeyError", failures=[
        {"screen": "/", "kind": "api", "method": "GET", "url": "/api/x",
         "status": 500, "detail": "boom"}])
    (diag,) = sp.to_diagnostics(str(app), result)
    assert "Traceback: KeyError" in diag["message"]


def test_an_app_that_does_not_start(app: Path) -> None:
    (diag,) = sp.to_diagnostics(str(app), sp.ScreenProbeResult("app_failed", server_log="x"))
    assert diag["error_code"] == sp.CODE_APP_START
    assert sp.describe(sp.ScreenProbeResult("app_failed"))


# --- in the acceptance node -------------------------------------------------

def _state(app: Path, **extra) -> dict:
    return {
        "workspace_path": str(app), "acceptance_config": {"enabled": True},
        "session_id": "s1", "current_batch_id": 3, "loop_counter": {},
        "compiler_errors": [], **extra,
    }


def _stub_probe(monkeypatch: pytest.MonkeyPatch, result: sp.ScreenProbeResult) -> list:
    calls: list = []

    async def _run(*_a, **_k):
        calls.append(1)
        return result

    monkeypatch.setattr(sp, "run_screen_probe", _run)
    return calls


def _node(state: dict, previous: dict | None = None) -> dict:
    return asyncio.run(an._probe_screens(state, previous or {"node_state": {}}))


_BROKEN = sp.ScreenProbeResult("failed", screens=["/"], failures=[
    {"screen": "/", "kind": "blank", "detail": "the page shows nothing"}])


def test_a_broken_screen_goes_to_repair(app: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_probe(monkeypatch, _BROKEN)
    out = _node(_state(app))
    assert out["node_state"]["acceptance_attributable"] is True
    assert an.route_after_acceptance({**_state(app), **out}) == "repair_node"
    assert [d["error_code"] for d in out["compiler_errors"]] == [sp.CODE_BLANK]
    assert out["loop_counter"]["screen_repair"] == 1
    assert sp.load_state(str(app))["session_id"] == "s1"


def test_repair_rounds_are_per_batch(app: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_probe(monkeypatch, _BROKEN)
    spent = {"screen_repair": 2, "screen_repair_batch": 3}
    out = _node(_state(app, loop_counter=spent))
    assert not out["node_state"].get("acceptance_attributable")
    assert out["node_state"]["screen_probe_status"] == "failed"
    again = _node(_state(app, loop_counter=spent, current_batch_id=4))
    assert again["loop_counter"]["screen_repair"] == 1


def test_an_unverified_probe_blames_nothing(app: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_probe(monkeypatch, sp.ScreenProbeResult("unverified", stage="browser", detail="x"))
    out = _node(_state(app))
    assert not out["node_state"].get("acceptance_attributable")
    assert "compiler_errors" not in out


def test_screens_that_passed_are_not_reopened_until_the_app_changes(
    app: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stub_probe(monkeypatch, sp.ScreenProbeResult("passed", screens=["/"]))
    _node(_state(app))
    _node(_state(app))
    assert len(calls) == 1
    _write(app, "client/src/App.tsx", "export default function App() { return 1; }\n")
    _node(_state(app))
    assert len(calls) == 2


def test_no_probe_while_a_repair_is_pending_or_when_off(
    app: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stub_probe(monkeypatch, _BROKEN)
    pending = {"node_state": {"acceptance_attributable": True}}
    assert _node(_state(app), pending) is pending
    _node(_state(app, acceptance_config={"enabled": False}))
    _node(_state(app, acceptance_config={"enabled": True, "screen_probes": False}))
    assert calls == []


# --- the end-of-build report ------------------------------------------------

def test_a_run_that_leaves_a_screen_broken_is_partial(app: Path, capsys) -> None:
    from harness import cli

    sp.save_state(str(app), "s1", "digest", _BROKEN)
    other = {"session_id": "s2", "node_state": {}}
    cli._report_screen_probe(other, str(app))
    assert not other["node_state"].get("screens_broken")
    mine = {"session_id": "s1", "node_state": {}}
    cli._report_screen_probe(mine, str(app))
    assert mine["node_state"]["screens_broken"] is True
    assert "BROKEN SCREENS" in capsys.readouterr().out
    assert cli._resolve_cli_exit_code(
        graph_exit_code=0, final_state=mine) == cli.EXIT_PARTIAL_SUCCESS
