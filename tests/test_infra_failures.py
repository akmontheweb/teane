"""Infrastructure failures are not code defects (ADR-0011).

lumina run 2026-11-30: the Mac's DNS died at ~17:36. ``uv pip install`` failed
with ``dns error``; the smoke check called it ``PROD_IMPORT_SMOKE``; the repair
model (also unreachable) returned nothing; the router sent the build to HITL;
auto-resume looped — thirteen times in 75 minutes — and one provider call hung
15 minutes on a dead socket. Nothing in the generated code was wrong.

These tests execute the real paths: the classifier against the real container
output, the sandbox facade, the gateway, the suspend/resume contract and the
sleep detector.
"""

from __future__ import annotations

import asyncio
import errno
import json
import sqlite3

import httpx
import pytest

from harness import infra
from harness.infra import (
    KIND_ACCOUNT, KIND_DISK, KIND_DOCKER, KIND_NETWORK,
    InfrastructureUnavailable, ProbeResult,
)

# Real output captured from the sandbox container during the outage.
UV_DNS_FAILURE = """\
Using Python 3.12.14 environment at: /tmp/v
error: Request failed after 3 retries in 27.9s
  Caused by: Failed to fetch: `https://files.pythonhosted.org/packages/50/b3/fastapi-0.115.12-py3-none-any.whl.metadata`
  Caused by: error sending request for url (https://files.pythonhosted.org/packages/50/b3/fastapi-0.115.12-py3-none-any.whl.metadata)
  Caused by: client error (Connect)
  Caused by: dns error
  Caused by: failed to lookup address information: Try again
"""

UV_BAD_PIN = """\
  × No solution found when resolving dependencies:
  ╰─▶ Because fastapi==9.9.9 was not found in the package registry and you
      require fastapi==9.9.9, we can conclude that your requirements are
      unsatisfiable.
"""

PYTEST_WITH_CONNECTION_REFUSED = """\
============================= test session starts ==============================
collected 3 items

tests/test_client.py F..                                                  [100%]

E   ConnectionRefusedError: [Errno 111] Connection refused
=========================== 1 failed, 2 passed in 0.41s ========================
"""


@pytest.fixture(autouse=True)
def _fresh(tmp_path):
    infra.reset_for_tests()
    infra.configure({
        "in_place_wait_seconds": 0.2, "probe_interval_seconds": 0.05,
        "probe_interval_max_seconds": 0.05, "probe_timeout_seconds": 0.5,
        "marker_dir": str(tmp_path / "suspended"), "max_in_place_recoveries": 2,
        "hold_awake": False,
    })
    yield
    infra.reset_for_tests()


def _probe_fn(*outcomes):
    """A probe whose successive answers are ``outcomes`` (last one repeats)."""
    calls = {"n": 0}

    async def probe(*_a, **_k):
        ok = outcomes[min(calls["n"], len(outcomes) - 1)]
        calls["n"] += 1
        return ok, [ProbeResult("t", ok, "ok" if ok else "DNS: down")]

    probe.calls = calls
    return probe


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestConfig:
    def test_values_are_clamped_not_trusted(self):
        c = infra.InfraConfig.from_dict({
            "in_place_wait_seconds": -5, "max_in_place_recoveries": 10_000,
            "suspend_exit_code": 999, "probe_hosts": "not-a-list",
        })
        assert c.in_place_wait_seconds == 0.0
        assert c.max_in_place_recoveries == 50
        assert c.suspend_exit_code == 255
        assert c.probe_hosts == infra.InfraConfig().probe_hosts

    def test_shipped_config_declares_a_valid_infra_section(self):
        from harness import cli
        raw = json.load(open("config/config.json"))
        raw.pop("_help", None)
        cli.validate_config_strict(raw, source="config.json")
        c = infra.InfraConfig.from_dict(raw["infra"])
        assert c.in_place_wait_seconds == 600 and c.suspend_exit_code == 75

    def test_an_unknown_infra_key_is_rejected_like_every_other_section(self):
        from harness import cli
        raw = json.load(open("config/config.json"))
        raw.pop("_help", None)
        raw["infra"]["bogus"] = 1
        with pytest.raises(cli.ConfigError):
            cli.validate_config_strict(raw, source="config.json")


# ---------------------------------------------------------------------------
# Classification — evidence, not guesses
# ---------------------------------------------------------------------------

class TestClassification:
    def test_the_real_dns_failure_is_unambiguous_network(self):
        hit = infra.classify_output(UV_DNS_FAILURE)
        assert hit and hit.kind == KIND_NETWORK and hit.strong

    def test_a_bad_version_pin_is_a_code_defect_not_infrastructure(self):
        assert infra.classify_output(UV_BAD_PIN) is None

    def test_a_test_that_exercises_connection_refused_is_not_infrastructure(self):
        assert infra.classify_output(PYTEST_WITH_CONNECTION_REFUSED) is None

    def test_a_weak_signature_alone_is_not_strong(self):
        hit = infra.classify_output("error: Failed to fetch: https://x/y.whl")
        assert hit and hit.kind == KIND_NETWORK and not hit.strong

    @pytest.mark.parametrize("text,kind", [
        ("OSError: [Errno 28] No space left on device: '/tmp/x'", KIND_DISK),
        ("sqlite3.OperationalError: database or disk is full", KIND_DISK),
        ("docker: Cannot connect to the Docker daemon at unix:///var/run/docker.sock."
         " Is the docker daemon running?", KIND_DOCKER),
        ("curl: (6) Could not resolve host: pypi.org", KIND_NETWORK),
        ("Temporary failure in name resolution", KIND_NETWORK),
    ])
    def test_strong_signatures(self, text, kind):
        hit = infra.classify_output(text)
        assert hit and hit.kind == kind and hit.strong

    @pytest.mark.parametrize("text", ["", "AssertionError: 1 != 2", "ruff: F401 unused import"])
    def test_ordinary_output_is_not_classified(self, text):
        assert infra.classify_output(text) is None


# ---------------------------------------------------------------------------
# Waiting in place, then deciding
# ---------------------------------------------------------------------------

class TestRecoverOrSuspend:
    def test_a_weak_signature_the_probe_does_not_corroborate_is_left_to_repair(self, monkeypatch):
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(True))
        hit = infra.classify_output("error: Failed to fetch: https://x/y.whl")
        assert asyncio.run(infra.recover_or_suspend(hit)) is False

    def test_a_weak_signature_with_a_failing_probe_is_infrastructure(self, monkeypatch):
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(False))
        hit = infra.classify_output("error: Failed to fetch: https://x/y.whl")
        with pytest.raises(InfrastructureUnavailable) as ei:
            asyncio.run(infra.recover_or_suspend(hit))
        assert ei.value.kind == KIND_NETWORK

    def test_an_outage_that_clears_inside_the_window_is_waited_out(self, monkeypatch):
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(False, False, True))
        hit = infra.classify_output(UV_DNS_FAILURE)
        assert asyncio.run(infra.recover_or_suspend(hit)) is True

    def test_an_outage_that_outlasts_the_window_suspends(self, monkeypatch):
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(False))
        hit = infra.classify_output(UV_DNS_FAILURE)
        with pytest.raises(InfrastructureUnavailable) as ei:
            asyncio.run(infra.recover_or_suspend(hit))
        assert ei.value.kind == KIND_NETWORK and "dns error" in ei.value.detail
        assert ei.value.probes and ei.value.probes[0]["ok"] is False

    def test_recoveries_that_do_not_help_end_in_a_suspend(self, monkeypatch):
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(True))
        hit = infra.classify_output(UV_DNS_FAILURE)
        with pytest.raises(InfrastructureUnavailable):
            asyncio.run(infra.recover_or_suspend(hit, attempt=2))  # max is 2

    def test_wait_for_infra_does_not_give_up_at_the_window(self, monkeypatch):
        infra.set_wait_forever(True)
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(*([False] * 12), True))
        hit = infra.classify_output(UV_DNS_FAILURE)
        # 12 failed probes at 0.05s is longer than the 0.2s window.
        assert asyncio.run(infra.recover_or_suspend(hit)) is True

    def test_disabled_means_the_old_behaviour(self, monkeypatch):
        infra.configure({"enabled": False})
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(False))
        hit = infra.classify_output(UV_DNS_FAILURE)
        assert asyncio.run(infra.recover_or_suspend(hit)) is False


# ---------------------------------------------------------------------------
# The sandbox facade — an outage never becomes a diagnostic
# ---------------------------------------------------------------------------

class _FakeBackend:
    name = "fake"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.runs = 0

    async def run(self, **_kw):
        out = self.outputs[min(self.runs, len(self.outputs) - 1)]
        self.runs += 1
        return out


from harness.sandbox import SandboxExecutor as _RealSandboxExecutor  # noqa: E402


def _executor(tmp_path, backend):
    return _RealSandboxExecutor(str(tmp_path), backend=backend, command_validator=None)


class TestSandbox:
    def test_a_dns_failure_that_never_clears_suspends_instead_of_producing_diagnostics(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(False))
        be = _FakeBackend([(2, UV_DNS_FAILURE, False, False)])
        with pytest.raises(InfrastructureUnavailable) as ei:
            asyncio.run(_executor(tmp_path, be).run("uv pip install -r requirements.txt"))
        assert ei.value.kind == KIND_NETWORK
        assert be.runs == 1  # no point re-running into a dead network

    def test_when_the_network_returns_the_command_is_simply_re_run(self, tmp_path, monkeypatch):
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(False, True))
        be = _FakeBackend([(2, UV_DNS_FAILURE, False, False), (0, "installed", False, False)])
        res = asyncio.run(_executor(tmp_path, be).run("uv pip install -r requirements.txt"))
        assert res.exit_code == 0 and be.runs == 2

    def test_a_bad_pin_still_goes_to_repair(self, tmp_path, monkeypatch):
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(False))
        be = _FakeBackend([(2, UV_BAD_PIN, False, False)])
        res = asyncio.run(_executor(tmp_path, be).run("uv pip install -r requirements.txt"))
        assert res.exit_code == 2 and be.runs == 1

    def test_failing_tests_that_mention_connection_refused_go_to_repair(self, tmp_path, monkeypatch):
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(False))
        be = _FakeBackend([(1, PYTEST_WITH_CONNECTION_REFUSED, False, False)])
        res = asyncio.run(_executor(tmp_path, be).run("pytest"))
        assert res.exit_code == 1 and be.runs == 1

    def test_a_full_disk_in_the_container_suspends(self, tmp_path, monkeypatch):
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(False))
        be = _FakeBackend([(1, "OSError: [Errno 28] No space left on device", False, False)])
        with pytest.raises(InfrastructureUnavailable) as ei:
            asyncio.run(_executor(tmp_path, be).run("make build"))
        assert ei.value.kind == KIND_DISK

    def test_the_exception_cannot_be_swallowed_by_a_node_level_except_exception(self, tmp_path, monkeypatch):
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(False))
        be = _FakeBackend([(2, UV_DNS_FAILURE, False, False)])

        async def node():
            try:
                await _executor(tmp_path, be).run("uv pip install x")
            except Exception:  # what every graph node does
                return "swallowed"

        with pytest.raises(InfrastructureUnavailable):
            asyncio.run(node())

    def test_the_smoke_check_no_longer_files_an_outage_as_a_code_diagnostic(self, tmp_path, monkeypatch):
        from harness import graph
        import harness.sandbox as sandbox

        monkeypatch.setattr(infra, "probe_kind", _probe_fn(False))
        monkeypatch.setattr(
            sandbox, "SandboxExecutor",
            lambda *_a, **_k: _executor(tmp_path, _FakeBackend([(2, UV_DNS_FAILURE, False, False)])),
        )
        (tmp_path / "server" / "app").mkdir(parents=True)
        (tmp_path / "server" / "__init__.py").write_text("")
        (tmp_path / "server" / "app" / "__init__.py").write_text("")
        (tmp_path / "server" / "app" / "main.py").write_text("x = 1\n")
        with pytest.raises(InfrastructureUnavailable):
            asyncio.run(graph._run_prod_import_smoke_check(
                str(tmp_path), {}, True, "uv pip install -r server/requirements.txt", "s",
            ))


# ---------------------------------------------------------------------------
# The gateway
# ---------------------------------------------------------------------------

MODEL = "stub:infra"


class _Provider:
    def __init__(self, script, spec):
        self.script = list(script)
        self.spec = spec
        self.api_key = "x"
        self.calls = 0

    async def chat_completion(self, **_kw):
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self):
        return None


def _gateway(script):
    from harness.gateway import (
        Gateway, GatewayConfig, ModelSpec, register_model,
    )
    spec = ModelSpec(
        provider="stub", model_id="infra", context_window=128_000,
        input_cost_per_1m=0.5, output_cost_per_1m=1.0, api_base_url="", api_key="x",
    )
    register_model(MODEL, spec)
    cfg = GatewayConfig(
        planning_primary=MODEL, planning_fallback=MODEL, max_retries=0,
        retry_network_cooloff_seconds=0.0, network_cooloff_attempts=0,
        base_delay=0.001, fallback_on_timeout=True,
    )
    gw = Gateway(cfg)
    prov = _Provider(script, spec)
    gw._providers[MODEL] = prov  # type: ignore[index]
    return gw, prov


def _ok_response():
    from harness.gateway import LLMResponse, TokenUsage
    return LLMResponse(content="done", usage=TokenUsage(input_tokens=1, output_tokens=1), model=MODEL)


def _dispatch(gw, budget=5.0):
    from harness.gateway import NodeRole
    return asyncio.run(gw.dispatch(
        messages=[{"role": "user", "content": "hi"}], role=NodeRole.PLANNING,
        budget_remaining_usd=budget,
    ))


class TestGateway:
    def test_a_dead_network_suspends_instead_of_returning_empty_content(self, monkeypatch):
        monkeypatch.setattr(infra, "probe_network", _probe_fn(False))
        gw, prov = _gateway([httpx.ConnectError("[Errno 8] nodename nor servname provided")])
        with pytest.raises(InfrastructureUnavailable) as ei:
            _dispatch(gw)
        assert ei.value.kind == KIND_NETWORK and ei.value.node == "llm:planning"

    def test_a_network_that_returns_lets_the_same_call_complete(self, monkeypatch):
        monkeypatch.setattr(infra, "probe_network", _probe_fn(False, True))
        gw, prov = _gateway([httpx.ConnectTimeout("t"), _ok_response()])
        resp, _ = _dispatch(gw)
        assert resp.content == "done" and prov.calls == 2

    def test_an_outage_that_keeps_coming_back_ends_in_a_suspend_not_a_loop(self, monkeypatch):
        monkeypatch.setattr(infra, "probe_network", _probe_fn(True))
        gw, prov = _gateway([httpx.ConnectError("refused")])
        with pytest.raises(InfrastructureUnavailable):
            _dispatch(gw)
        assert prov.calls == 1 + infra.get_config().max_in_place_recoveries

    def test_a_hung_read_on_a_dead_network_is_infrastructure_not_a_stuck_model(self, monkeypatch):
        monkeypatch.setattr(infra, "probe_network", _probe_fn(False))
        gw, _ = _gateway([httpx.ReadTimeout("total dispatch deadline exceeded")])
        with pytest.raises(InfrastructureUnavailable):
            _dispatch(gw)

    def test_a_read_timeout_on_a_healthy_network_is_still_the_models_problem(self, monkeypatch):
        from harness.gateway import EmptyLLMResponseError
        monkeypatch.setattr(infra, "probe_network", _probe_fn(True))
        gw, _ = _gateway([httpx.ReadTimeout("model silent")])
        with pytest.raises(EmptyLLMResponseError):
            _dispatch(gw)

    @pytest.mark.parametrize("status", [401, 402])
    def test_credentials_and_balance_suspend_the_session(self, status):
        req = httpx.Request("POST", "https://api.x/v1/chat")
        err = httpx.HTTPStatusError("x", request=req, response=httpx.Response(
            status, request=req, text="Insufficient Balance"))
        gw, _ = _gateway([err])
        with pytest.raises(InfrastructureUnavailable) as ei:
            _dispatch(gw)
        assert ei.value.kind == KIND_ACCOUNT

    def test_a_malformed_request_is_still_a_configuration_error(self):
        from harness.gateway import HarnessConfigError
        req = httpx.Request("POST", "https://api.x/v1/chat")
        err = httpx.HTTPStatusError("x", request=req, response=httpx.Response(
            404, request=req, text="model not found"))
        gw, _ = _gateway([err])
        with pytest.raises(HarnessConfigError):
            _dispatch(gw)

    def test_a_provider_front_door_503_is_infrastructure(self, monkeypatch):
        monkeypatch.setattr(infra, "probe_network", _probe_fn(False))
        req = httpx.Request("POST", "https://api.x/v1/chat")
        err = httpx.HTTPStatusError("x", request=req, response=httpx.Response(503, request=req))
        gw, _ = _gateway([err])
        with pytest.raises(InfrastructureUnavailable):
            _dispatch(gw)

    def test_the_provider_host_is_what_gets_probed(self):
        assert infra.provider_host("deepseek") == "api.deepseek.com"
        assert infra.provider_host("x", "https://llm.corp:8443/v1") == "llm.corp:8443"
        assert infra.provider_host("ollama", "http://localhost:11434") == ""


# ---------------------------------------------------------------------------
# Disk
# ---------------------------------------------------------------------------

class TestDisk:
    def test_enospc_and_friends_are_recognised(self):
        assert infra.disk_error_kind(OSError(errno.ENOSPC, "No space left")) == KIND_DISK
        assert infra.disk_error_kind(OSError(errno.EROFS, "Read-only")) == KIND_DISK
        assert infra.disk_error_kind(sqlite3.OperationalError("database or disk is full")) == KIND_DISK
        assert infra.disk_error_kind(OSError(errno.ENOENT, "missing")) is None
        assert infra.disk_error_kind(ValueError("x")) is None

    def test_a_low_disk_preflight_suspends_before_a_write_fails_halfway(self, tmp_path):
        infra.configure({"min_free_disk_mb": 10**9, "marker_dir": str(tmp_path)})
        with pytest.raises(InfrastructureUnavailable) as ei:
            infra.raise_if_disk_low(str(tmp_path), node="compiler_node")
        assert ei.value.kind == KIND_DISK and "below the floor" in ei.value.detail

    def test_plenty_of_space_is_silent(self, tmp_path):
        infra.configure({"min_free_disk_mb": 1, "marker_dir": str(tmp_path)})
        infra.raise_if_disk_low(str(tmp_path))

    def test_the_floor_can_be_switched_off(self, tmp_path):
        infra.configure({"min_free_disk_mb": 0, "marker_dir": str(tmp_path)})
        infra.raise_if_disk_low(str(tmp_path))

    def test_a_checkpoint_crash_from_a_full_disk_is_found_through_the_cause_chain(self, tmp_path):
        try:
            try:
                raise sqlite3.OperationalError("database or disk is full")
            except sqlite3.OperationalError as inner:
                raise RuntimeError("checkpoint write failed") from inner
        except RuntimeError as outer:
            found = infra.as_infrastructure(outer, workspace_path=str(tmp_path))
        assert found is not None and found.kind == KIND_DISK

    def test_an_ordinary_crash_is_not_infrastructure(self):
        assert infra.as_infrastructure(RuntimeError("bug")) is None

    def test_the_patchers_atomic_write_suspends_on_a_full_disk(self, tmp_path, monkeypatch):
        import tempfile
        from harness import patcher

        def boom(**_k):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(tempfile, "mkstemp", boom)
        fn = patcher._awrite
        with pytest.raises(InfrastructureUnavailable) as ei:
            asyncio.run(fn(str(tmp_path / "a.py"), "x = 1\n"))
        assert ei.value.kind == KIND_DISK and ei.value.node == "patching"


# ---------------------------------------------------------------------------
# Suspend / resume contract
# ---------------------------------------------------------------------------

def _exc(kind=KIND_NETWORK):
    return InfrastructureUnavailable(
        kind, "dns error: failed to lookup address", node="compiler_node",
        probes=[{"target": "pypi.org:443", "ok": False, "detail": "DNS: down"}],
    )


class TestSuspendResume:
    def test_the_message_names_cause_fix_resume_command_and_exit_code(self):
        msg = infra.format_suspension(_exc(), "sess-1", "/ws")
        assert "session suspended, not failed" in msg
        assert "network / DNS unavailable" in msg
        assert "teane resume --session-id sess-1 -w /ws" in msg
        assert "--wait-for-infra" in msg and "Exit code:  75" in msg
        assert "no repair round was spent" in msg
        assert "pypi.org:443" in msg

    def test_marker_round_trip(self):
        infra.write_marker("sess-1", _exc(), "/ws")
        m = infra.read_marker("sess-1")
        assert m["kind"] == KIND_NETWORK and m["node"] == "compiler_node"
        assert m["resume"].startswith("teane resume --session-id sess-1")
        assert [x["session_id"] for x in infra.list_markers()] == ["sess-1"]
        infra.clear_marker("sess-1")
        assert infra.read_marker("sess-1") is None

    def test_resume_without_a_marker_just_proceeds(self):
        ok, msg = asyncio.run(infra.preflight_resume("never-suspended"))
        assert ok and msg == ""

    def test_resume_refuses_while_the_cause_persists(self, monkeypatch):
        infra.write_marker("s", _exc(), "/ws")
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(False))
        ok, msg = asyncio.run(infra.preflight_resume("s"))
        assert not ok
        assert "NOT cleared" in msg and "--wait-for-infra" in msg
        assert infra.read_marker("s") is not None  # still suspended

    def test_resume_proceeds_and_clears_the_marker_once_it_clears(self, monkeypatch):
        infra.write_marker("s", _exc(), "/ws")
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(True))
        ok, msg = asyncio.run(infra.preflight_resume("s"))
        assert ok and "has cleared" in msg
        assert infra.read_marker("s") is None

    def test_wait_for_infra_resume_waits_it_out(self, monkeypatch):
        infra.write_marker("s", _exc(), "/ws")
        infra.set_wait_forever(True)
        monkeypatch.setattr(infra, "probe_kind", _probe_fn(*([False] * 8), True))
        ok, _ = asyncio.run(infra.preflight_resume("s"))
        assert ok

    def test_the_cli_suspend_commits_the_checkpoint_keeps_the_workspace_and_returns_the_exit_code(self):
        from harness import cli

        class _Conn:
            committed = closed = False

            async def commit(self):
                self.committed = True

            async def close(self):
                self.closed = True

        class _Saver:
            conn = _Conn()

        rc = asyncio.run(cli._suspend_for_infrastructure(
            _exc(), checkpointer=_Saver(), session_id="sess-9", workspace_path="/ws",
        ))
        assert rc == 75
        assert _Saver.conn.committed and _Saver.conn.closed
        assert infra.read_marker("sess-9")["kind"] == KIND_NETWORK

    def test_resume_exit_code_is_the_configured_one(self, tmp_path, monkeypatch):
        infra.configure({"suspend_exit_code": 99, "marker_dir": str(tmp_path / "m")})
        assert infra.get_config().suspend_exit_code == 99
        assert "Exit code:  99" in infra.format_suspension(_exc(), "s")

    def test_wait_for_infra_is_a_flag_on_build_and_resume(self):
        from harness import cli
        parser = cli.build_parser() if hasattr(cli, "build_parser") else None
        if parser is None:
            pytest.skip("no build_parser accessor")
        assert parser.parse_args(
            ["resume", "--session-id", "x", "--wait-for-infra"]).wait_for_infra is True


# ---------------------------------------------------------------------------
# Sleep / wake
# ---------------------------------------------------------------------------

class TestHostSleep:
    def test_a_wall_clock_jump_with_no_monotonic_jump_is_a_sleep(self, monkeypatch):
        t = {"wall": 1000.0, "mono": 50.0}
        monkeypatch.setattr(infra.time, "time", lambda: t["wall"])
        monkeypatch.setattr(infra.time, "monotonic", lambda: t["mono"])
        w = infra.ClockWatch()
        t["wall"] += 5
        t["mono"] += 5
        assert w.poll() == 0.0                      # ordinary time passing
        t["wall"] += 3600                            # an hour asleep: wall only
        assert w.poll() == pytest.approx(3600)
        assert w.woke_since(1000.0)

    def test_a_pause_shorter_than_the_threshold_is_ignored(self, monkeypatch):
        t = {"wall": 0.0, "mono": 0.0}
        monkeypatch.setattr(infra.time, "time", lambda: t["wall"])
        monkeypatch.setattr(infra.time, "monotonic", lambda: t["mono"])
        w = infra.ClockWatch()
        t["wall"] += 10
        assert w.poll(threshold=60) == 0.0

    def test_a_call_open_across_a_sleep_is_cancelled_and_reported(self, monkeypatch):
        calls = {"n": 0}

        def fake_poll(threshold=None):
            calls["n"] += 1
            # First call re-baselines (inside run_until_wake); the next reports a sleep.
            return 0.0 if calls["n"] == 1 else 1800.0

        monkeypatch.setattr(infra._clock, "poll", fake_poll)

        async def hang():
            await asyncio.sleep(30)

        async def run():
            with pytest.raises(infra.HostWoke):
                await infra.run_until_wake(hang(), poll_seconds=0.01)

        asyncio.run(asyncio.wait_for(run(), timeout=5))

    def test_a_call_that_finishes_is_returned_untouched(self):
        async def quick():
            return 42

        assert asyncio.run(infra.run_until_wake(quick(), poll_seconds=0.01)) == 42

    def test_a_sleep_during_a_provider_call_is_retried_as_a_connection_failure(self, monkeypatch):
        """End to end through the gateway: the dead socket is abandoned at once
        (not after a 15-minute read timeout) and the call is re-sent."""
        calls = {"n": 0}

        async def fake_run_until_wake(aw, **_k):
            calls["n"] += 1
            if calls["n"] == 1:
                aw.close()  # the abandoned coroutine
                raise infra.HostWoke("slept")
            return await aw

        monkeypatch.setattr(infra, "run_until_wake", fake_run_until_wake)
        monkeypatch.setattr(infra, "probe_network", _probe_fn(True))
        gw, prov = _gateway([_ok_response()])
        resp, _ = _dispatch(gw)
        assert resp.content == "done"
        assert calls["n"] == 2

    def test_hold_awake_is_a_no_op_off_macos_or_when_disabled(self, monkeypatch):
        infra.configure({"hold_awake": False})
        assert infra.hold_awake() is None
        infra.configure({"hold_awake": True})
        monkeypatch.setattr(infra.sys, "platform", "linux")
        assert infra.hold_awake() is None

    def test_the_watchdog_tick_polls_the_clock(self, monkeypatch):
        from harness import stall_watchdog
        seen = {"n": 0}
        monkeypatch.setattr(infra, "poll_clock", lambda: seen.__setitem__("n", seen["n"] + 1) or 0.0)
        stall_watchdog._tick()
        assert seen["n"] == 1


# ---------------------------------------------------------------------------
# The load-bearing assumption: a suspended run resumes at the interrupted node
# ---------------------------------------------------------------------------

class TestResumeSemantics:
    """Suspend only works if ``teane resume`` re-runs the node the outage
    interrupted — and nothing before it. Proven against the real LangGraph
    checkpointer, with the real exception."""

    def test_the_interrupted_node_reruns_and_earlier_nodes_do_not(self, tmp_path):
        from typing import TypedDict

        from langgraph.graph import END, START, StateGraph

        from harness.storage import HarnessAsyncSqliteSaver

        class S(TypedDict, total=False):
            log: list
            repairs: int

        runs = {"plan": 0, "build": 0}
        outage = {"on": True}

        def plan(state):
            runs["plan"] += 1
            return {"log": ["plan"], "repairs": 0}

        def build(state):
            runs["build"] += 1
            if outage["on"]:
                raise InfrastructureUnavailable(KIND_NETWORK, "dns error", node="build")
            return {"log": state["log"] + ["build"]}

        async def scenario():
            saver = await HarnessAsyncSqliteSaver.from_db_path(
                db_path=str(tmp_path / "cp.db"), ttl_days=30,
            )
            g = StateGraph(S)
            g.add_node("plan", plan)
            g.add_node("build", build)
            g.add_edge(START, "plan")
            g.add_edge("plan", "build")
            g.add_edge("build", END)
            compiled = g.compile(checkpointer=saver)
            cfg = {"configurable": {"thread_id": "t1"}}

            with pytest.raises(InfrastructureUnavailable):
                await compiled.ainvoke({"log": [], "repairs": 0}, cfg)
            await saver.conn.commit()  # what _suspend_for_infrastructure does

            snap = await compiled.aget_state(cfg)
            assert snap.next == ("build",)           # parked AT the interrupted node
            assert snap.values["log"] == ["plan"]    # earlier work is kept

            outage["on"] = False                      # the network is back
            final = await compiled.ainvoke(None, cfg)  # what `teane resume` does
            await saver.conn.close()
            return final

        final = asyncio.run(scenario())
        assert final["log"] == ["plan", "build"]
        assert runs == {"plan": 1, "build": 2}       # plan NOT re-run; build re-run
        assert final["repairs"] == 0                 # no repair round was consumed


def test_a_call_re_issued_after_an_outage_keeps_its_stable_prefix(monkeypatch):
    # Review of 2026-12-08: the re-issued call dropped ``stable_messages``, so
    # the drift check compared a different prefix than the caller declared.
    from harness.gateway import Gateway, NodeRole

    monkeypatch.setattr(infra, "probe_network", _probe_fn(False, True))
    gw, prov = _gateway([httpx.ConnectTimeout("t"), _ok_response()])
    seen: list[object] = []

    async def recording(**kw):
        seen.append(kw.get("stable_messages"))
        return await Gateway.dispatch(gw, **kw)

    gw.dispatch = recording  # type: ignore[method-assign]
    resp, _ = asyncio.run(gw.dispatch(
        messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}],
        role=NodeRole.PLANNING, budget_remaining_usd=5.0, stable_messages=1))
    assert resp.content == "done" and prov.calls == 2
    assert seen == [1, 1]
