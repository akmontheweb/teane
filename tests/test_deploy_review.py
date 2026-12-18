"""Faults found reviewing ``teane deploy``.

An outage while verifying the stack was reported as a fault of the application;
Docker's registry errors were not recognised as outages; a repository's own
compose file could never pass its health check; the commands a person is shown
did not address the stack that was started; the approval prompt showed the
wrong file; a failed promotion left nothing running; the generated secrets could
be committed; and the app listened on every interface.
"""

from __future__ import annotations

import asyncio
import json
import pathlib

import pytest

from harness import appbuild as ab
from harness import appdeploy as ad
from harness import deploy as dp
from harness import infra

SHAPE = ab.AppShape("server.app.main", "create_app", True, False, False, ("postgres",))
BASE_ENV = {"platform": "", "registry": "", "docker_context": "", "env_file": ""}


@pytest.fixture(autouse=True)
def _fresh_config():
    saved = ab._config
    ab._config = ab.BuildConfig()
    yield
    ab._config = saved


def _app(root):
    p = pathlib.Path(root)
    (p / "server/app").mkdir(parents=True, exist_ok=True)
    (p / "server/app/main.py").write_text("def create_app():\n    return None\n")
    (p / "server/requirements.txt").write_text("fastapi\npsycopg\n")
    return str(p)


# ---------------------------------------------------------------------------
# Outages are not the application's fault
# ---------------------------------------------------------------------------

REGISTRY_ERRORS = [
    'Error response from daemon: Get "https://registry-1.docker.io/v2/": dial tcp: '
    "lookup registry-1.docker.io on 192.168.65.7:53: no such host",
    "failed to resolve source metadata for docker.io/library/python:3.14-slim: "
    'failed to do request: Head "https://registry-1.docker.io/v2/library/python/manifests/3.14-slim": '
    "dial tcp 54.227.20.253:443: i/o timeout",
    "toomanyrequests: You have reached your unauthenticated pull rate limit.",
    "error pulling image configuration: download failed after attempts=6: dial tcp: i/o timeout",
]


@pytest.mark.parametrize("text", REGISTRY_ERRORS)
def test_docker_registry_failures_are_infrastructure(text):
    assert infra.classify_output(text) is not None


@pytest.mark.parametrize("text", [
    "ModuleNotFoundError: No module named 'app'",
    "pytest: 3 failed, 10 passed",
    "failed to solve: process \"/bin/sh -c npm run build\" did not complete successfully: exit code: 1",
])
def test_application_failures_are_not_infrastructure(text):
    assert infra.classify_output(text) is None


class TestRunWithRecovery:
    def _script(self, monkeypatch, results):
        calls = []

        async def run_cmd(argv, *, cwd, timeout):
            calls.append(argv)
            return results[min(len(calls), len(results)) - 1]

        monkeypatch.setattr(ad, "run_cmd", run_cmd)
        return calls

    def test_an_outage_that_does_not_clear_is_raised_not_returned(self, monkeypatch):
        self._script(monkeypatch, [(1, REGISTRY_ERRORS[0])])

        async def never(hit, **kw):
            raise infra.InfrastructureUnavailable(hit.kind, hit.evidence, node=kw.get("node", ""))

        monkeypatch.setattr(infra, "recover_or_suspend", never)
        with pytest.raises(infra.InfrastructureUnavailable):
            asyncio.run(ad.run_with_recovery(["docker", "pull", "x"], cwd=".", timeout=5))

    def test_a_recovered_outage_runs_the_command_again(self, monkeypatch):
        calls = self._script(monkeypatch, [(1, REGISTRY_ERRORS[0]), (0, "ok")])

        async def recovered(hit, **kw):
            return True

        monkeypatch.setattr(infra, "recover_or_suspend", recovered)
        assert asyncio.run(ad.run_with_recovery(["docker", "pull", "x"], cwd=".", timeout=5)) == (0, "ok")
        assert len(calls) == 2

    def test_an_ordinary_failure_is_returned_after_one_run(self, monkeypatch):
        calls = self._script(monkeypatch, [(1, "ModuleNotFoundError: No module named 'app'")])
        rc, out = asyncio.run(ad.run_with_recovery(["docker", "build"], cwd=".", timeout=5))
        assert rc == 1 and len(calls) == 1

    def test_docker_not_installed_is_an_outage(self, monkeypatch):
        self._script(monkeypatch, [(127, "docker: not found")])
        with pytest.raises(infra.InfrastructureUnavailable):
            asyncio.run(ad.run_with_recovery(["docker", "build"], cwd=".", timeout=5))


def test_a_registry_outage_while_verifying_never_reaches_repair(tmp_path, monkeypatch):
    ws = _app(tmp_path)

    async def run_cmd(argv, *, cwd, timeout):
        return (1, REGISTRY_ERRORS[0]) if "up" in argv else (0, "")

    async def never(hit, **kw):
        raise infra.InfrastructureUnavailable(hit.kind, hit.evidence, node="deployment")

    monkeypatch.setattr(ad, "run_cmd", run_cmd)
    monkeypatch.setattr(infra, "recover_or_suspend", never)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    with pytest.raises(infra.InfrastructureUnavailable):
        asyncio.run(ad.verify_stack(ws, "app:1", SHAPE, session_id="t"))


def test_a_promotion_outage_is_raised_too(tmp_path, monkeypatch):
    ws = _app(tmp_path)

    async def run_cmd(argv, *, cwd, timeout):
        return (1, REGISTRY_ERRORS[2]) if "push" in argv else (0, "")

    async def never(hit, **kw):
        raise infra.InfrastructureUnavailable(hit.kind, hit.evidence, node="deployment")

    monkeypatch.setattr(ad, "run_cmd", run_cmd)
    monkeypatch.setattr(infra, "recover_or_suspend", never)
    with pytest.raises(infra.InfrastructureUnavailable):
        asyncio.run(ad.promote(ws, "app:1", SHAPE, "prod", {**BASE_ENV, "registry": "r.example/app"}))


# ---------------------------------------------------------------------------
# A repository's own compose file
# ---------------------------------------------------------------------------

class TestOperatorHealthCheck:
    def _stub(self, monkeypatch, *, ps_ids, inspected):
        import harness.sandbox as sb

        async def kill_on_timeout(argv, timeout=10.0, cwd=None):
            if "ps" in argv:
                return 0, ps_ids.encode(), b"", False
            return 0, b"", b"", False

        async def inspect(target):
            inspected.append(target)
            return {"name": target, "status": "running", "health": "healthy",
                    "exit_code": 0, "running": True, "error": ""}

        async def services(ws, cf):
            return ["api"]

        monkeypatch.setattr(sb, "run_subprocess_kill_on_timeout", kill_on_timeout)
        monkeypatch.setattr(dp, "_run_docker_inspect", inspect)
        monkeypatch.setattr(dp, "_get_compose_services", services)

    def test_a_service_is_inspected_by_its_container_id_not_its_service_name(
        self, tmp_path, monkeypatch,
    ):
        inspected: list[str] = []
        self._stub(monkeypatch, ps_ids="a" * 12 + "\n", inspected=inspected)
        (tmp_path / "docker-compose.yml").write_text("services:\n  api: {image: x}\n")
        result = asyncio.run(dp.health_check_loop(
            str(tmp_path), "docker-compose.yml", interval_seconds=0.01, timeout_seconds=2))
        assert result["success"] and inspected == ["a" * 12]

    def test_a_service_with_no_container_yet_is_not_healthy(self, tmp_path, monkeypatch):
        inspected: list[str] = []
        self._stub(monkeypatch, ps_ids="", inspected=inspected)
        (tmp_path / "docker-compose.yml").write_text("services:\n  api: {image: x}\n")
        result = asyncio.run(dp.health_check_loop(
            str(tmp_path), "docker-compose.yml", interval_seconds=0.01, timeout_seconds=0.3))
        assert not result["success"] and inspected == []


# ---------------------------------------------------------------------------
# What a person is shown
# ---------------------------------------------------------------------------

class TestPrintedCommands:
    BLUEPRINT = {"services": {"app": {"build_context": ".", "ports": ["8000:8000"]}}}

    def test_the_operations_name_the_stack_that_was_started(self, tmp_path):
        prefix = ad.compose_command(str(tmp_path), ad.LOCAL, BASE_ENV)
        text = dp.render_access_hints(blueprint=self.BLUEPRINT, healthy=["app"], compose_prefix=prefix)
        assert f"{prefix} logs -f" in text and f"{prefix} down" in text
        assert "-p harness-" in prefix and "docker-compose " not in text

    def test_a_remote_host_and_an_environment_are_in_the_command(self, tmp_path):
        prefix = ad.compose_command(str(tmp_path), "prod", {**BASE_ENV, "docker_context": "devbox"})
        assert "--context devbox" in prefix and prefix.endswith("-prod")

    def test_an_operator_compose_file_is_named_in_the_command(self, tmp_path):
        assert ad.compose_command(str(tmp_path), ad.LOCAL, {}, "deploy/compose.yml").endswith(
            "-f deploy/compose.yml")

    def test_the_project_name_is_written_into_the_compose_file(self, tmp_path):
        ws = _app(tmp_path)
        text = ad.compose_text(ws, SHAPE, ab.BuildConfig(), image="app:1", env_name=ad.LOCAL, env=BASE_ENV)
        assert f"name: {ad.project_name(ws, ad.LOCAL)}" in text


class TestApprovalPreview:
    def test_the_compose_file_about_to_be_written_is_what_is_shown(self, tmp_path):
        (tmp_path / "Dockerfile").write_text("FROM x\n")
        (tmp_path / "docker-compose.yml").write_text("# STALE\n")
        text = dp._read_preview(str(tmp_path), ["Dockerfile"], {"docker-compose.yml": "# NEW\n"})
        assert "# NEW" in text and "# STALE" not in text and "FROM x" in text

    def test_the_first_deploy_shows_a_compose_file_that_does_not_exist_yet(self, tmp_path):
        (tmp_path / "Dockerfile").write_text("FROM x\n")
        text = dp._read_preview(str(tmp_path), ["Dockerfile"], {"docker-compose.yml": "# NEW\n"})
        assert "--- docker-compose.yml ---" in text

    def test_the_question_says_what_will_run(self, monkeypatch, capsys):
        asked = []

        class Channel:
            def is_interactive(self):
                return True

            def confirm(self, question, default=False):
                asked.append(question)
                return True

        import harness.hitl as hitl

        monkeypatch.setattr(hitl, "get_channel", lambda: Channel())
        assert asyncio.run(dp._prompt_deploy_approval("x", "Start this stack in 'local'?"))
        assert asked == ["Start this stack in 'local'?"]
        assert "LLM-generated" not in capsys.readouterr().err


# ---------------------------------------------------------------------------
# A failed promotion
# ---------------------------------------------------------------------------

class TestPromotionRollback:
    def _docker(self, monkeypatch, *, fail_up_for=None, health=(True, "ok")):
        seen: list[str] = []

        async def run_cmd(argv, *, cwd, timeout):
            line = " ".join(argv)
            seen.append(line)
            if fail_up_for and " up " in f" {line} ":
                compose = (pathlib.Path(cwd) / ab.COMPOSE_FILE).read_text()
                if fail_up_for in compose:
                    return 1, "boom"
            return 0, ""

        async def wait_healthy(compose, cwd, *, timeout):
            text = (pathlib.Path(cwd) / ab.COMPOSE_FILE).read_text()
            return (health[0] if "image: app:new" in text else True), health[1]

        monkeypatch.setattr(ad, "run_cmd", run_cmd)
        monkeypatch.setattr(ad, "_wait_healthy", wait_healthy)
        return seen

    def _promote(self, ws, tag):
        return asyncio.run(ad.promote(ws, tag, SHAPE, ad.LOCAL, BASE_ENV))

    def test_an_unhealthy_new_version_is_replaced_by_the_one_that_was_running(self, tmp_path, monkeypatch):
        ws = _app(tmp_path)
        self._docker(monkeypatch)
        assert self._promote(ws, "app:old")[0] == []
        self._docker(monkeypatch, health=(False, "app=exited/-"))
        diags, _ = self._promote(ws, "app:new")
        assert "previous version was started again" in diags[0]["message"]
        assert "image: app:old" in (tmp_path / ab.COMPOSE_FILE).read_text()

    def test_a_first_deploy_that_fails_is_stopped(self, tmp_path, monkeypatch):
        ws = _app(tmp_path)
        seen = self._docker(monkeypatch, health=(False, "app=exited/-"))
        diags, _ = self._promote(ws, "app:new")
        assert "nothing was running before" in diags[0]["message"]
        assert any(" down " in f" {c} " for c in seen)

    def test_a_stack_that_will_not_start_is_rolled_back_too(self, tmp_path, monkeypatch):
        ws = _app(tmp_path)
        self._docker(monkeypatch)
        self._promote(ws, "app:old")
        self._docker(monkeypatch, fail_up_for="image: app:new")
        diags, _ = self._promote(ws, "app:new")
        assert "previous version was started again" in diags[0]["message"]

    def test_a_compose_file_this_harness_did_not_write_is_not_restored(self, tmp_path, monkeypatch):
        ws = _app(tmp_path)
        (tmp_path / ab.COMPOSE_FILE).write_text("name: mine\nservices:\n  app:\n    image: theirs\n")
        self._docker(monkeypatch, health=(False, "x"))
        diags, _ = self._promote(ws, "app:new")
        assert "nothing was running before" in diags[0]["message"]

    def test_the_same_image_again_is_not_treated_as_a_previous_version(self, tmp_path, monkeypatch):
        ws = _app(tmp_path)
        self._docker(monkeypatch)
        self._promote(ws, "app:new")
        self._docker(monkeypatch, health=(False, "x"))
        diags, _ = self._promote(ws, "app:new")
        assert "nothing was running before" in diags[0]["message"]


# ---------------------------------------------------------------------------
# Secrets stay out of git; the port stays on this machine
# ---------------------------------------------------------------------------

class TestEnvFileAndGit:
    def test_a_generated_env_file_is_added_to_gitignore(self, tmp_path):
        ws = _app(tmp_path)
        ad.ensure_env_file(ws, SHAPE)
        assert ".env" in (tmp_path / ".gitignore").read_text().splitlines()

    def test_existing_ignore_lines_are_kept_and_nothing_is_listed_twice(self, tmp_path):
        ws = _app(tmp_path)
        (tmp_path / ".gitignore").write_text("node_modules")
        ad.ensure_env_file(ws, SHAPE)
        ad.ensure_env_file(ws, SHAPE)
        assert (tmp_path / ".gitignore").read_text().splitlines() == ["node_modules", ".env"]

    @pytest.mark.parametrize("line", [".env", "/.env", ".env*", ".env.*"])
    def test_a_file_the_ignore_file_already_covers_is_left_alone(self, tmp_path, line):
        ws = _app(tmp_path)
        (tmp_path / ".gitignore").write_text(f"{line}\n")
        ad.ensure_env_file(ws, SHAPE)
        assert (tmp_path / ".gitignore").read_text() == f"{line}\n"

    def test_an_env_file_outside_the_workspace_is_not_listed(self, tmp_path):
        ws = _app(tmp_path / "ws")
        (tmp_path / "secrets").mkdir()
        ad.ensure_env_file(ws, SHAPE, str(tmp_path / "secrets" / "prod.env"))
        assert not (tmp_path / "ws" / ".gitignore").exists()

    def test_the_secret_would_not_be_staged_by_git_add(self, tmp_path):
        import subprocess

        ws = _app(tmp_path)
        subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
        ad.ensure_env_file(ws, SHAPE)
        subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
        staged = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=ws,
                                capture_output=True, text=True, check=True).stdout.split()
        assert ".env" not in staged and ".env.example" in staged


class TestPublishedPort:
    def test_a_local_deploy_listens_on_this_machine_only(self, tmp_path):
        ws = _app(tmp_path)
        text = ad.compose_text(ws, SHAPE, ab.BuildConfig(), image="i", env_name=ad.LOCAL, env=BASE_ENV)
        assert '"127.0.0.1:8000:8000"' in text or "127.0.0.1:8000:8000" in text

    def test_the_address_and_port_are_configurable(self, tmp_path):
        cfg = ab.BuildConfig.from_dict({"bind_address": "0.0.0.0", "host_port": 9100})
        text = ad.compose_text(_app(tmp_path), SHAPE, cfg, image="i", env_name=ad.LOCAL, env=BASE_ENV)
        assert "0.0.0.0:9100:8000" in text

    def test_a_remote_docker_host_publishes_on_every_address(self, tmp_path):
        env = {**BASE_ENV, "docker_context": "devbox"}
        text = ad.compose_text(_app(tmp_path), SHAPE, ab.BuildConfig(), image="i", env_name="prod", env=env)
        assert "127.0.0.1" not in text and "8000:8000" in text

    def test_the_hints_still_find_the_port_when_it_has_an_address(self):
        blueprint = {"services": {"app": {"ports": ["127.0.0.1:9100:8000"]}}}
        assert "http://localhost:9100" in dp.render_access_hints(blueprint=blueprint, healthy=["app"])


# ---------------------------------------------------------------------------
# The image tag
# ---------------------------------------------------------------------------

def test_files_the_app_leaves_behind_do_not_change_the_image_tag(tmp_path):
    ws = _app(tmp_path)
    before = ad.image_tag(ws, "")
    (tmp_path / "server" / "app.db").write_text("rows")
    (tmp_path / "server" / "app" / ".mypy_cache").mkdir()
    (tmp_path / "server" / "app" / ".mypy_cache" / "x.json").write_text("{}")
    assert ad.image_tag(ws, "") == before
    (tmp_path / "server/app/main.py").write_text("def create_app():\n    return 1\n")
    assert ad.image_tag(ws, "") != before


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class TestConfiguration:
    def _raw(self):
        return json.load(open("config/config.json"))

    def test_the_unused_deployment_defaults_section_is_gone(self):
        from harness import cli

        raw = self._raw()
        assert "deployment_defaults" not in raw
        assert "deployment_defaults" not in open("config/config_help.md").read()
        assert not hasattr(cli, "load_deployment_defaults")

    def test_the_new_build_keys_are_valid_and_documented(self):
        from harness import cli

        raw = self._raw()
        assert raw["build"]["host_port"] == 8000 and raw["build"]["bind_address"] == "127.0.0.1"
        raw["build"]["verify"] = True  # a typo is still rejected
        with pytest.raises(cli.ConfigError):
            cli.validate_config_strict(raw, source="c")
        help_text = open("config/config_help.md").read()
        assert "`host_port`" in help_text and "`bind_address`" in help_text
