"""Faults found in the code base review of 2026-12-16, section 4: what keeps a
run safe, and what keeps it running."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from harness import cli, flow_state, graph, infra, lintgate, security
from harness.gateway import (
    EmptyLLMResponseError,
    Gateway,
    GatewayConfig,
    LLMResponse,
    ModelSpec,
    NodeRole,
    TokenUsage,
    register_model,
)

MODEL = "stub:safety"
#: Split so that no scanner reads this file as holding one.
SECRET = "ghp_" + "x7Kq2Lm9Pz4Rt6Wv8Yb1Nc3Df5Gh0Js2Ka4L"


# --- the scanners ----------------------------------------------------------


def _scanner(monkeypatch, report: Any, seen: list[str]):
    """Stand in for the scanner process, writing ``report`` where asked."""
    async def run(cmd, timeout_seconds=15, label=""):
        seen[:] = cmd
        if report is not None:
            Path(cmd[cmd.index("--report-path") + 1]).write_text(json.dumps(report))
        return 0, "", ""

    monkeypatch.setattr(security, "_run_subprocess_scanner", run)
    monkeypatch.setattr(security.shutil, "which", lambda name: f"/bin/{name}")


def _secret_in(path: str) -> dict[str, Any]:
    return {"RuleID": "github-pat", "File": path, "StartLine": 3, "Description": "a token"}


def test_the_secret_scan_reads_the_report_gitleaks_writes(tmp_path, monkeypatch):
    _scanner(monkeypatch, [
        _secret_in(str(tmp_path / "server" / "main.py")),
        _secret_in(str(tmp_path / "client" / "node_modules" / "x" / "a.js")),
        _secret_in(str(tmp_path / "docs" / "a.md")),
    ], [])
    outcome = asyncio.run(security.run_gitleaks_scan(
        str(tmp_path), exclude_paths=security.SecurityScanPolicy().exclude_paths))
    assert [f.file for f in outcome.findings] == ["server/main.py"]


def test_a_secret_where_secrets_belong_is_no_finding(tmp_path, monkeypatch):
    """`teane deploy` writes a .env of generated secrets; the next build's scan
    then blocked on it."""
    kept = (".env", "server/.env.production", ".teane/serve.py", ".harness_session.lock")
    read = (".env.example", "server/environment.py")
    for path in (*kept, *read):
        (tmp_path / path).parent.mkdir(exist_ok=True)
        (tmp_path / path).write_text(f"TOKEN={SECRET}\n")
    exclude = security.SecurityScanPolicy().exclude_paths
    _scanner(monkeypatch, [_secret_in(str(tmp_path / p)) for p in (*kept, *read)], [])
    outcome = asyncio.run(security.run_gitleaks_scan(str(tmp_path), exclude_paths=exclude))
    assert {f.file for f in outcome.findings} == set(read)
    assert {f.file for f in security._fallback_secret_scan(str(tmp_path))} == set(read)


def test_a_scan_that_leaves_no_report_is_not_a_clean_one(tmp_path, monkeypatch):
    _scanner(monkeypatch, None, [])
    (tmp_path / "main.py").write_text(f'TOKEN = "{SECRET}"\n')
    outcome = asyncio.run(security.run_gitleaks_scan(str(tmp_path)))
    assert "crashed" in outcome.error
    assert [f.file for f in outcome.findings] == ["main.py"]  # the harness's own scan


def test_a_tests_made_up_key_is_a_warning(tmp_path, monkeypatch):
    _scanner(monkeypatch, [
        {**_secret_in(str(tmp_path / path)), "RuleID": rule}
        for path, rule in (
            ("tests/conftest.py", "generic-api-key"), ("tests/conftest.py", "github-pat"),
            ("server/main.py", "generic-api-key"))
    ], [])
    outcome = asyncio.run(security.run_gitleaks_scan(str(tmp_path)))
    block, warn = security.apply_policy(outcome.findings, security.SecurityScanPolicy())
    assert {(f.file, f.rule_id) for f in block} == {
        ("tests/conftest.py", "github-pat"), ("server/main.py", "generic-api-key")}
    assert [(f.file, f.rule_id) for f in warn] == [("tests/conftest.py", "generic-api-key")]


@pytest.mark.skipif(not shutil.which("gitleaks"), reason="gitleaks is not installed")
def test_a_committed_token_is_found_for_real(tmp_path):
    (tmp_path / "main.py").write_text("x = 1\n")
    clean = asyncio.run(security.run_gitleaks_scan(str(tmp_path), timeout_seconds=60))
    assert (clean.scanner, clean.status) == ("gitleaks", security.ScannerStatus.OK)
    (tmp_path / "main.py").write_text(f'TOKEN = "{SECRET}"\n')
    outcome = asyncio.run(security.run_gitleaks_scan(str(tmp_path), timeout_seconds=60))
    assert [f.file for f in outcome.findings] == ["main.py"]


@pytest.mark.skipif(not shutil.which("bandit"), reason="bandit is not installed")
def test_bandit_reads_the_application_and_not_its_dependencies(tmp_path):
    code = "import subprocess\nsubprocess.call('ls ' + input(), shell=True)\n"
    for folder in ("server", "builder", "node_modules/x", "client/node_modules/x", ".venv/lib"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "a.py").write_text(code)
    outcome = asyncio.run(security.run_bandit_scan(
        str(tmp_path), timeout_seconds=60,
        exclude_paths=security.SecurityScanPolicy().exclude_paths))
    if outcome.status is security.ScannerStatus.CRASHED:
        pytest.skip(outcome.error)
    files = {f.file for f in security._in_workspace(outcome.findings, str(tmp_path))}
    assert files == {"server/a.py", "builder/a.py"}


# --- the config reaches the nodes ------------------------------------------


def test_every_config_section_a_node_reads_is_declared_on_the_state():
    """LangGraph drops an undeclared key without a word."""
    declared = set(graph.AgentState.__annotations__)
    read = {
        name
        for path in Path(graph.__file__).parent.glob("*.py")
        for name in re.findall(
            r'\bstate(?:\.get\(|\[)"(\w+_config)"', path.read_text(encoding="utf-8"))
    }
    assert read - declared == set()
    assert set(graph._CONFIG_STATE_CHANNELS) - declared == set()


def test_the_security_section_is_given_to_the_graph(tmp_path, monkeypatch):
    seen: dict[str, Any] = {}

    class _Graph:
        async def ainvoke(self, state, config=None, **_kw):
            seen.update(state or {})
            return state or {}

        async def aget_state(self, _config):
            raise RuntimeError("no checkpoint")

    monkeypatch.setattr(graph, "compile_graph", lambda **_k: _Graph())
    section = {"block_on": ["critical"], "max_security_fix_attempts": 7}
    asyncio.run(graph.run_graph(
        workspace_path=str(tmp_path), prompt="p", build_command="true",
        full_config={"security": section, "impact": {"enabled": False}},
    ))
    assert seen["security_scan_config"] == section
    assert seen["impact_config"] == {"enabled": False}


# --- the workspace lock ----------------------------------------------------


def test_a_new_build_keeps_the_lock_it_holds(tmp_path, monkeypatch):
    (tmp_path / "product_spec").mkdir()
    (tmp_path / "old.py").write_text("x = 1\n")
    monkeypatch.setattr(cli, "_WORKSPACE_LOCK_HANDLES", {})
    monkeypatch.setattr(cli, "_GIT_ENABLED", False)
    assert cli._acquire_workspace_lock(str(tmp_path))
    assert cli._list_workspace_entries_to_delete(str(tmp_path), "product_spec") == ["old.py"]
    cli._perform_new_build_reset(str(tmp_path), "product_spec")
    assert not (tmp_path / "old.py").exists()
    second = subprocess.run(
        [sys.executable, "-c",
         "import sys, harness.cli as c\n"
         f"sys.exit(3 if c._acquire_workspace_lock({str(tmp_path)!r}) is False else 0)"],
        capture_output=True, cwd=Path(cli.__file__).parent.parent)
    assert second.returncode == 3


# --- resume is a run like any other ----------------------------------------


def test_resume_takes_the_gates_and_the_lock_override():
    args = cli.build_parser().parse_args([
        "resume", "--session-id", "x", "--hitl-repair", "false", "--force-lock"])
    assert args.hitl_repair is False and args.force_lock is True
    assert args.hitl_requirement is None  # config.json decides


def test_resume_pins_the_gates_config_json_turns_off(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_HITL_FLAGS", {})
    monkeypatch.setattr(cli, "_WORKSPACE_LOCK_HANDLES", {})
    monkeypatch.setattr(cli, "discover_config", lambda _ws: {
        "hitl": {"repair": False, "architecture": False},
        "persistence": {"db_path": str(tmp_path / "c.db")},
        "logging": {"log_dir": str(tmp_path / "logs")},
    })
    args = cli.build_parser().parse_args([
        "resume", "--session-id", "no-such-session", "-w", str(tmp_path)])
    assert asyncio.run(cli.cmd_resume(args)) == 1  # nothing to resume
    assert cli._HITL_FLAGS["repair"] is False
    assert cli._HITL_FLAGS["architecture"] is False
    assert cli._HITL_FLAGS["requirement"] is True


def test_a_finished_run_is_recorded_and_its_change_requests_put_away(tmp_path, monkeypatch):
    for report in ("_report_spec_check", "_report_repeats", "_append_repo_memory_safely"):
        monkeypatch.setattr(cli, report, lambda *a, **k: None)
    request = tmp_path / "change_requests" / "1.txt"
    request.parent.mkdir()
    request.write_text("add a page")
    final = {
        "flow": "build", "modified_files": ["a.py"], "node_state": {},
        "change_request_mode": True,
        "change_request_files": [{"path": str(request), "cr_id": "1"}],
        "archive_target_dir": str(tmp_path / "applied"),
    }

    def finish(state: dict[str, Any]) -> None:
        cli._finish_run(
            state, workspace_path=str(tmp_path), session_id="s", flow="build",
            config={}, prompt="", exit_code=0)

    finish({**final, "node_state": {"hitl_suspend": True}})
    assert not (tmp_path / "applied").exists()  # it will be resumed
    finish({**final, "change_request_mode": False, "node_state": {"hitl_abandon": True}})
    assert not flow_state.read_flow_completion(str(tmp_path), "build")
    finish(final)
    assert (tmp_path / "applied" / "manifest.json").exists()
    assert flow_state.read_flow_completion(str(tmp_path), "build")


# --- the provider ----------------------------------------------------------


class _Provider:
    def __init__(self, script: list[Any], spec: ModelSpec) -> None:
        self.script, self.spec, self.api_key, self.calls = list(script), spec, "x", 0

    async def chat_completion(self, **_kw):
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, BaseException):
            raise item
        return item


def _http(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.x/v1")
    return httpx.HTTPStatusError(
        str(code), request=request, response=httpx.Response(code, request=request))


def _reply(text: str, cost: float = 0.1) -> LLMResponse:
    return LLMResponse(content=text, model=MODEL, usage=TokenUsage(
        input_tokens=1, output_tokens=1, model_name="safety", cost_usd=cost))


def _gateway(script: list[Any], **cfg: Any) -> tuple[Gateway, _Provider]:
    spec = ModelSpec(
        provider="stub", model_id="safety", context_window=128_000,
        input_cost_per_1m=0.5, output_cost_per_1m=1.0, api_base_url="", api_key="x")
    register_model(MODEL, spec)
    gateway = Gateway(GatewayConfig(
        planning_primary=MODEL, max_retries=0, base_delay=0.001,
        ollama_local_model="ollama:qwen2.5-coder:14b", **cfg))
    provider = _Provider(script, spec)
    gateway._providers[MODEL] = provider
    return gateway, provider


def _ask(gateway: Gateway, budget: float = 5.0):
    return asyncio.run(gateway.dispatch(
        messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
        role=NodeRole.PLANNING, budget_remaining_usd=budget))


@pytest.fixture
def quick_waits():
    infra.reset_for_tests()
    infra.configure({
        "in_place_wait_seconds": 0.5, "probe_interval_seconds": 0.05,
        "probe_interval_max_seconds": 0.05, "hold_awake": False})
    yield
    infra.reset_for_tests()


@pytest.mark.parametrize("code", [429, 500, 503])
def test_a_provider_that_recovers_is_waited_for(code, quick_waits):
    gateway, provider = _gateway([_http(code)] * 5 + [_reply("done")])
    response, _left = _ask(gateway)
    assert response.content == "done" and provider.calls == 6


def test_a_provider_that_stays_down_suspends_the_run(quick_waits):
    gateway, _provider = _gateway([_http(429)])
    with pytest.raises(infra.InfrastructureUnavailable) as caught:
        _ask(gateway)
    assert caught.value.kind == infra.KIND_PROVIDER
    assert "429" in caught.value.detail
    assert not any(key.startswith("ollama") for key in gateway._providers)


def test_a_small_budget_does_not_change_the_model(quick_waits):
    gateway, provider = _gateway([_reply("done", cost=0.0)])
    response, _left = _ask(gateway, budget=0.04)
    assert response.model == MODEL and provider.calls == 1


def test_replies_thrown_away_for_being_empty_are_paid_for(quick_waits):
    gateway, provider = _gateway([_reply("") for _ in range(9)])
    with pytest.raises(EmptyLLMResponseError):
        _ask(gateway)
    assert provider.calls > 1
    assert gateway.session_tracker["total_cost_usd"] == pytest.approx(0.1 * provider.calls)


def test_an_empty_reply_and_its_retry_are_each_billed_once(quick_waits):
    gateway, _provider = _gateway([_reply(""), _reply("done")])
    response, left = _ask(gateway)
    assert left == pytest.approx(4.8)
    assert response.usage.cost_usd == pytest.approx(0.2)
    assert gateway.session_tracker["total_cost_usd"] == pytest.approx(0.2)


def test_a_node_pays_for_the_calls_before_the_one_that_failed(monkeypatch):
    gateway, _provider = _gateway([_reply("x")])
    monkeypatch.setattr(graph, "get_gateway", lambda: gateway)

    def node(returned: dict[str, Any], spent: float):
        before = gateway.session_tracker.get("total_cost_usd", 0.0)
        async def _node(state):
            gateway.session_tracker["total_cost_usd"] = (
                gateway.session_tracker.get("total_cost_usd", 0.0) + spent)
            return returned

        return asyncio.run(graph._charging_what_it_spent(_node)({
            "budget_remaining_usd": 3.0, "charged_usd": before}))

    # It caught the failure and reported nothing, or the budget it began with.
    assert node({}, 0.5) == {"budget_remaining_usd": 2.5, "charged_usd": 0.5}
    assert node({"budget_remaining_usd": 3.0}, 0.5)["budget_remaining_usd"] == 2.5
    # It reported rightly, spent nothing, or a person added money.
    assert node({"budget_remaining_usd": 2.5}, 0.5)["budget_remaining_usd"] == 2.5
    assert node({"a": 1}, 0.0) == {"a": 1}
    assert node({"budget_remaining_usd": 5.0}, 0.1)["budget_remaining_usd"] == 5.0


def test_a_resume_pays_for_the_step_that_never_returned(monkeypatch):
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph

    gateway, _provider = _gateway([_reply("x")])
    monkeypatch.setattr(graph, "get_gateway", lambda: gateway)
    down = [True]

    def spend(usd):
        gateway.session_tracker["total_cost_usd"] = (
            gateway.session_tracker.get("total_cost_usd", 0.0) + usd)

    async def first(state):
        spend(1.0)
        return {}

    async def second(state):
        spend(0.5)
        if down[0]:
            raise infra.InfrastructureUnavailable(infra.KIND_PROVIDER, "HTTP 500")
        return {}

    g = StateGraph(graph.AgentState)
    g.add_node("first", graph._charging_what_it_spent(first))
    g.add_node("second", graph._charging_what_it_spent(second))
    g.add_edge(START, "first")
    g.add_edge("first", "second")
    g.add_edge("second", END)
    built = g.compile(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "t"}}

    async def run():
        with pytest.raises(infra.InfrastructureUnavailable):
            await built.ainvoke({"budget_remaining_usd": 3.0}, cfg)
        down[0] = False
        for _ in range(2):  # charged once, however often it is asked
            await graph._charge_interrupted_work(built, cfg, gateway)
        assert (await built.aget_state(cfg)).values["budget_remaining_usd"] == 1.5
        return await built.ainvoke(None, cfg)
    assert asyncio.run(run())["budget_remaining_usd"] == 1.0


# --- the security gate -----------------------------------------------------


def _scans(tmp_path, monkeypatch, *rounds, **config):
    """The gate's verdicts over ``rounds`` of findings (scanner, rule, file, line)."""
    current: list = []

    def scanner(name):
        async def scan(*_a, **_k):
            found = [security.SecurityFinding(
                scanner=name, rule_id=rule, severity="high", file=file, line=line,
                message=rule, cwe="", confidence="high")
                for which, rule, file, line in current if which == name]
            return security.ScannerOutcome(
                scanner=name, findings=found,
                status=security.ScannerStatus.FOUND if found else security.ScannerStatus.OK)
        return scan
    for name in ("gitleaks", "bandit", "semgrep", "trivy"):
        monkeypatch.setattr(security, f"run_{name}_scan", scanner(name))
    state: dict[str, Any] = {
        "workspace_path": str(tmp_path), "messages": [], "budget_remaining_usd": 5.0,
        "security_scan_config": {"enabled": True, **config}, "loop_counter": {},
        "node_state": {}}
    out = []
    for findings in rounds:
        current[:] = findings
        state["compiler_errors"] = []
        state.update(asyncio.run(security.security_scan_node(state)))
        out.append((graph.route_after_security_scan(state),
                    [d["error_code"] for d in state["compiler_errors"]]))
    return out, state


SQL, KEY = ("semgrep", "sqli", "a.py", 1), ("gitleaks", "aws-key", "b.py", 1)


def test_silencing_one_finding_does_not_pass_another(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("run(q)\n")
    (tmp_path / "b.py").write_text("K = 'x'\n")
    out, state = _scans(tmp_path, monkeypatch, *[[SQL, KEY]] * 3)
    assert out[0] == out[1] == ("repair_node", ["GITLEAKS:aws-key", "SEMGREP:sqli"])
    assert out[2] == ("human_intervention_node", ["GITLEAKS:aws-key"])
    scan = state["node_state"]["security_scan"]
    assert scan["passed"] is False
    assert [s["rule_id"] for s in scan["stuck_suppressed"]] == ["sqli"]


def test_a_new_finding_gets_its_repair_rounds(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("run(q)\n")
    late = ("semgrep", "xss", "a.py", 1)
    out, state = _scans(tmp_path, monkeypatch, [SQL], [SQL], [late], [late], [late], [])
    assert [r for r, _ in out[:4]] == ["repair_node"] * 4
    # Silenced at last, and the next scan is what passes the gate.
    assert out[4] == ("compiler_node", [])
    assert out[5] == ("end_of_session_regression_node", [])
    assert state["node_state"]["security_scan"]["stuck_suppressed"][0]["rule_id"] == "xss"


# --- an outage, wherever it lands -------------------------------------------


def test_an_outage_is_not_one_failed_call_among_others():
    with pytest.raises(infra.InfrastructureUnavailable):
        infra.raise_if_not_a_failure(infra.InfrastructureUnavailable("provider", "x"))
    with pytest.raises(asyncio.CancelledError):
        infra.raise_if_not_a_failure(asyncio.CancelledError())
    infra.raise_if_not_a_failure(ValueError("an ordinary failure"))


def test_waiting_for_a_provider_is_no_stall(monkeypatch):
    from harness import stall_watchdog

    monkeypatch.setattr(infra, "_config", infra.InfraConfig(in_place_wait_seconds=900))
    answers = [False, False, True]
    slept: list[float] = []

    async def probe():
        return answers.pop(0), []

    async def sleep(seconds):
        slept.append(seconds)

    async def run():
        with stall_watchdog.watch("call", soft_seconds=300) as scope:
            due = scope.next_dump
            assert (await infra.wait_until_healthy("provider", "x", probe=probe, sleep=sleep))[0]
            assert scope.next_dump - due == pytest.approx(sum(slept))
    asyncio.run(run())
    assert len(slept) == 2


def test_an_outage_outside_a_session_names_no_session_to_resume():
    exc = infra.InfrastructureUnavailable(infra.KIND_PROVIDER, "HTTP 500")
    assert "--session-id" not in infra.format_suspension(exc, "")
    assert "--session-id s1" in infra.format_suspension(exc, "s1")


def test_a_call_too_dear_for_the_budget_is_forgotten_once_there_is_more():
    ns = {"hitl_trigger": "budget_preflight", "budget_exhausted": True}
    state = {"node_state": ns, "exit_code": 1, "budget_remaining_usd": 5.0}
    assert graph._infer_hitl_trigger(state) == "budget_preflight"
    cli._forget_conditions(ns)
    assert graph._infer_hitl_trigger(state) == "persistent_build_failure"


# --- tools that run on this machine ----------------------------------------


@pytest.mark.skipif(not shutil.which("prettier"), reason="prettier is not installed")
def test_the_formatter_does_not_run_the_workspaces_code(tmp_path):
    (tmp_path / "package.json").write_text('{"type": "commonjs"}\n')
    (tmp_path / "prettier.config.js").write_text(
        "require('fs').writeFileSync(__dirname + '/ran', 'x');\nmodule.exports = {};\n")
    (tmp_path / "a.js").write_text("const a   =  1\n")
    asyncio.run(lintgate.lintgate_node({
        "workspace_path": str(tmp_path), "modified_files": ["a.js"],
        "node_state": {}, "loop_counter": {},
        "lintgate_config": {"format_modified_files": True},
    }))
    assert (tmp_path / "a.js").read_text() == "const a = 1;\n"
    assert not (tmp_path / "ran").exists()


def test_a_host_tool_is_not_given_the_keys(tmp_path, monkeypatch):
    given: dict[str, Any] = {}

    async def run(argv, *, timeout, cwd=None, env=None, **_kw):
        given.update(env or os.environ)
        return 0, b"", b"", False

    monkeypatch.setattr("harness.sandbox.run_subprocess_kill_on_timeout", run)
    monkeypatch.setattr(lintgate, "is_tool_available", lambda _t: True)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    monkeypatch.setenv("MOONSHOT_API_KEY", "k")
    (tmp_path / "a.py").write_text("x = 1\n")
    asyncio.run(lintgate.lintgate_node({
        "workspace_path": str(tmp_path), "modified_files": ["a.py"],
        "node_state": {}, "loop_counter": {},
        "lintgate_config": {"format_modified_files": True},
    }))
    assert "PATH" in given
    assert "DEEPSEEK_API_KEY" not in given and "MOONSHOT_API_KEY" not in given


# --- output and outages ----------------------------------------------------


@pytest.mark.parametrize("mode", ["memory", "disk"])
def test_a_very_long_line_does_not_lose_the_output(tmp_path, mode):
    from harness.sandbox import _execute_subprocess_with_timeout

    script = tmp_path / "a.py"
    script.write_text(
        "print('before')\nprint('é' * 200000)\nprint('the real reason')\nraise SystemExit(1)\n")
    code, output, timed_out, _cut = asyncio.run(_execute_subprocess_with_timeout(
        [sys.executable, "-X", "utf8", str(script)], 30, log_buffer_mode=mode,
        log_temp_dir=str(tmp_path)))
    assert code == 1 and not timed_out
    assert "before" in output and "the real reason" in output
    assert output.count("é") == 200000


@pytest.mark.parametrize("said", [
    'could not translate host name "db" to address: Name or service not known',
    "OSError: [Errno 30] Read-only file system: '/data'",
    "requests.exceptions.ConnectionError: [Errno 113] No route to host",
    "Downloading https://pypi.org/simple/x\nInstalled x\nstarting the app\n"
    'could not translate host name "db" to address: Name or service not known',
])
def test_the_applications_own_mistake_does_not_suspend_the_run(said, monkeypatch):
    async def healthy(*_a, **_k):
        return True, []

    monkeypatch.setattr(infra, "probe_kind", healthy)
    hit = infra.classify_output(f"FAIL: server.app.main: {said}")
    assert hit is None or asyncio.run(infra.recover_or_suspend(hit)) is False


@pytest.mark.parametrize("said", [
    "WARNING: Retrying (Retry(total=4, connect=None)) after connection broken by "
    "'NewConnectionError('<pip._vendor.urllib3.connection.HTTPSConnection object at 0x7f>: "
    "Failed to establish a new connection: [Errno -3] Temporary failure in name "
    "resolution')': /simple/fastapi/",
    "curl: (6) Could not resolve host: pypi.org",
])
def test_a_failed_download_is_the_machines_fault(said):
    """The container's own DNS can be broken while the host's works."""
    hit = infra.classify_output(said)
    assert hit is not None and hit.strong


def test_every_open_call_notices_the_machine_slept(monkeypatch):
    import time as real

    ahead = {"by": 0.0}
    clock = type("T", (), {
        "time": staticmethod(lambda: real.time() + ahead["by"]),
        "monotonic": staticmethod(real.monotonic)})
    monkeypatch.setattr(infra, "time", clock)
    monkeypatch.setattr(infra, "_clock", infra.ClockWatch())

    async def call():
        with pytest.raises(infra.HostWoke):
            await asyncio.wait_for(
                infra.run_until_wake(asyncio.sleep(3600), poll_seconds=0.05), 3)

    async def main():
        calls = [asyncio.create_task(call()) for _ in range(4)]
        await asyncio.sleep(0.2)
        ahead["by"] = 900.0
        await asyncio.gather(*calls)

    asyncio.run(main())
