"""The frontend must build too (ADR-0014), and resume keeps its build command.

lumina: the generated app was ``server/`` beside ``client/``. Build-command
detection returned the backend manifest and stopped, so ``npm`` never ran. The
workspace's frontend did not build — ``postcss.config.js`` loaded
``tailwindcss``, which ``package.json`` never declared — and every gate had
passed it.

Separately, ``teane resume`` recomputed the build command without the
greenfield flag and announced ``make build``: the model's own Makefile, which a
new build deliberately ignores.
"""

from __future__ import annotations

import asyncio
import json
import pathlib

import pytest

from harness import cli
from harness import client_build as cb
from harness import infra

PKG = {
    "scripts": {"build": "tsc --noEmit && vite build"},
    "devDependencies": {"vite": "^5", "typescript": "^5"},
}

# Real output from building lumina's client in the sandbox.
LUMINA_VITE_FAILURE = """\
added 236 packages in 1m
__CLIENT_INSTALL_OK__
> birthday-tracker-client@0.1.0 build
> tsc --noEmit && vite build
vite v5.4.21 building for production...
transforming...
[Failed to load PostCSS config: Failed to load PostCSS config (searchPath: /tmp/teane-client): [Error] Loading PostCSS Plugin failed: Cannot find module 'tailwindcss'
Require stack:
- /tmp/teane-client/postcss.config.js
"""

TSC_FAILURE = """\
added 10 packages
__CLIENT_INSTALL_OK__
src/pages/Dashboard.tsx(12,7): error TS2322: Type 'string' is not assignable to type 'number'.
src/api/client.ts(3,1): error TS2307: Cannot find module './types' or its corresponding type declarations.
"""


def _client(root: pathlib.Path, directory="client", pkg=PKG, tsconfig=True):
    base = root / directory if directory != "." else root
    (base / "src").mkdir(parents=True, exist_ok=True)
    (base / "package.json").write_text(json.dumps(pkg) if isinstance(pkg, dict) else pkg)
    if tsconfig:
        (base / "tsconfig.json").write_text("{}")
    (base / "src" / "main.tsx").write_text("export const x = 1\n")
    return base


class TestWhichPackagesAreBuilt:
    def test_the_client_beside_a_backend_is_found(self, tmp_path):
        _client(tmp_path)
        (tmp_path / "server").mkdir()
        (tmp_path / "server" / "requirements.txt").write_text("fastapi\n")
        (p,) = cb.find_client_packages(
            str(tmp_path), "(cd server && uv pip install -r requirements.txt) && python3 -m pytest")
        assert p.manifest == "client/package.json"

    def test_the_backend_detector_still_leaves_it_out(self, tmp_path):
        """The reason the gate exists: detection stops at the backend manifest."""
        _client(tmp_path)
        (tmp_path / "server").mkdir()
        (tmp_path / "server" / "requirements.txt").write_text("fastapi\n")
        cmd = cli.resolve_build_command({}, str(tmp_path), is_greenfield=True)
        assert "npm" not in cmd

    @pytest.mark.parametrize("command", [
        "cd client && npm install && npm run build && npm test",
        "python3 -m pytest && cd client && npm run build",
    ])
    def test_a_package_the_command_already_builds_is_not_built_twice(self, tmp_path, command):
        _client(tmp_path)
        assert cb.find_client_packages(str(tmp_path), command) == []

    def test_building_another_directory_does_not_cover_this_one(self, tmp_path):
        _client(tmp_path)
        assert cb.find_client_packages(str(tmp_path), "cd client-admin && npm run build")

    def test_a_root_package_built_by_the_command_is_covered(self, tmp_path):
        _client(tmp_path, directory=".")
        assert cb.find_client_packages(str(tmp_path), "npm install && npm run build") == []

    def test_node_modules_and_nothing_to_build_are_ignored(self, tmp_path):
        _client(tmp_path, directory="node_modules")
        _client(tmp_path, directory="tools", pkg={"dependencies": {"left-pad": "1"}}, tsconfig=False)
        assert cb.find_client_packages(str(tmp_path)) == []

    def test_a_broken_manifest_is_still_built_so_it_gets_reported(self, tmp_path):
        _client(tmp_path, pkg="{not json")
        assert [p.manifest for p in cb.find_client_packages(str(tmp_path))] == ["client/package.json"]


class TestTheCommand:
    def _pkg(self, tmp_path, **kw):
        _client(tmp_path, **kw)
        return cb.find_client_packages(str(tmp_path))[0]

    def test_it_builds_a_copy_without_host_node_modules(self, tmp_path):
        cmd = cb.compose_command(self._pkg(tmp_path))
        assert "ignore_patterns('node_modules','dist','.git')" in cmd
        assert "cd /tmp/teane-client" in cmd and "npm install" in cmd
        assert cmd.index("npm install") < cmd.index(cb.INSTALL_OK_MARKER) < cmd.index("npm run build")

    def test_the_sandbox_validator_accepts_it(self, tmp_path):
        from harness.security import CommandValidator
        assert CommandValidator().validate(cb.compose_command(self._pkg(tmp_path))).allowed

    def test_tsc_is_added_only_when_the_build_script_does_not_run_it(self, tmp_path):
        assert "npx --no-install tsc" not in cb.compose_command(self._pkg(tmp_path))
        pkg = {"scripts": {"build": "vite build"}, "devDependencies": {"typescript": "5", "vite": "5"}}
        assert "npx --no-install tsc --noEmit" in cb.compose_command(self._pkg(tmp_path, pkg=pkg))

    def test_vite_without_a_build_script_is_built_directly(self, tmp_path):
        pkg = {"devDependencies": {"vite": "5"}}
        cmd = cb.compose_command(self._pkg(tmp_path, pkg=pkg, tsconfig=False))
        assert "npx --no-install vite build" in cmd


class TestDiagnostics:
    def _pkg(self):
        return cb.ClientPackage("client", PKG, True)

    def test_type_errors_become_one_diagnostic_each_in_workspace_paths(self):
        out = cb.diagnostics_from_output(TSC_FAILURE, self._pkg())
        assert [(d["file"], d["line"], d["error_code"]) for d in out] == [
            ("client/src/pages/Dashboard.tsx", 12, "TS2322"),
            ("client/src/api/client.ts", 3, "TS2307"),
        ]

    def test_lumina_s_real_failure_names_the_missing_module(self):
        (d,) = cb.diagnostics_from_output(LUMINA_VITE_FAILURE, self._pkg())
        assert d["error_code"] == cb.CODE_BUILD and d["file"] == "client/package.json"
        assert "Cannot find module 'tailwindcss'" in d["message"]
        assert "/tmp/teane-client" not in d["message"]
        assert "client/postcss.config.js" in d["message"]

    def test_a_bundler_error_is_anchored_on_the_source_it_names(self):
        text = ("__CLIENT_INSTALL_OK__\n"
                'Could not resolve "./Missing" from "src/App.tsx"\n')
        (d,) = cb.diagnostics_from_output(text, self._pkg())
        assert d["file"] == "client/src/App.tsx"

    def test_a_failed_install_is_reported_on_the_manifest(self):
        (d,) = cb.diagnostics_from_output(
            "npm error code E404\nnpm error 404 'nope@1' is not in this registry", self._pkg())
        assert d["error_code"] == cb.CODE_INSTALL and d["file"] == "client/package.json"


class TestRegistryOutagesAreInfrastructure:
    @pytest.mark.parametrize("text", [
        "npm error code EAI_AGAIN\nnpm error errno EAI_AGAIN",
        "npm error network request to https://registry.npmjs.org/vite failed, reason: getaddrinfo EAI_AGAIN registry.npmjs.org",
        "npm ERR! code ENOTFOUND",
    ])
    def test_dns_failures_are_strong(self, text):
        hit = infra.classify_output(text)
        assert hit and hit.kind == infra.KIND_NETWORK and hit.strong

    def test_a_timeout_is_weak_and_needs_the_probe(self):
        hit = infra.classify_output("npm error code ETIMEDOUT")
        assert hit and not hit.strong

    def test_a_missing_package_is_a_code_defect(self):
        assert infra.classify_output(
            "npm error code E404\nnpm error 404 Not Found - GET https://registry.npmjs.org/nope") is None

    def test_the_registry_is_probed(self):
        assert "registry.npmjs.org" in infra.InfraConfig().probe_hosts


# ---------------------------------------------------------------------------
# Through compiler_node's gate
# ---------------------------------------------------------------------------

class _Run:
    def __init__(self, exit_code, output="", timed_out=False):
        self.exit_code, self.full_output, self.raw_output = exit_code, output, output
        self.timed_out = timed_out


def _fake_sandbox(monkeypatch, *runs):
    import harness.sandbox as sandbox

    seen = {"commands": [], "configs": []}

    class Fake:
        def __init__(self, **kw):
            seen["configs"].append(kw)

        async def run(self, cmd):
            seen["commands"].append(cmd)
            item = runs[min(len(seen["commands"]) - 1, len(runs) - 1)]
            if isinstance(item, BaseException):
                raise item
            return item

    monkeypatch.setattr(sandbox, "SandboxExecutor", Fake)
    return seen


def _gate(ws, node_state=None, cfg=None, command="python3 -m pytest"):
    from harness import graph

    node_state = {} if node_state is None else node_state
    diags = asyncio.run(graph._client_build_gate(
        str(ws), command, cfg or {}, {}, node_state))
    return diags, node_state


class TestTheGate:
    def test_a_frontend_that_does_not_build_fails_the_compile(self, tmp_path, monkeypatch):
        _client(tmp_path)
        seen = _fake_sandbox(monkeypatch, _Run(1, LUMINA_VITE_FAILURE))
        diags, ns = _gate(tmp_path)
        assert [d["error_code"] for d in diags] == [cb.CODE_BUILD]
        assert "client_build_ok_hash" not in ns
        cfg = seen["configs"][0]
        assert cfg["allow_network"] is True
        assert cfg["sandbox_config"]["docker_memory_limit"] == "2g"
        assert cfg["sandbox_config"]["timeout_seconds"] == 600

    def test_an_unchanged_frontend_that_built_is_not_rebuilt(self, tmp_path, monkeypatch):
        base = _client(tmp_path)
        seen = _fake_sandbox(monkeypatch, _Run(0))
        diags, ns = _gate(tmp_path)
        assert diags == [] and ns["client_build_ok_hash"]
        _gate(tmp_path, ns)
        assert len(seen["commands"]) == 1
        (base / "src" / "main.tsx").write_text("export const x = 2\n")
        _gate(tmp_path, ns)
        assert len(seen["commands"]) == 2

    def test_a_timeout_is_neither_a_pass_nor_the_codes_fault(self, tmp_path, monkeypatch):
        _client(tmp_path)
        _fake_sandbox(monkeypatch, _Run(124, timed_out=True))
        diags, ns = _gate(tmp_path)
        assert diags == []
        assert ns["client_build_unverified"] == ["client/package.json"]
        assert "client_build_ok_hash" not in ns

    def test_a_registry_outage_passes_through_as_infrastructure(self, tmp_path, monkeypatch):
        _client(tmp_path)
        _fake_sandbox(monkeypatch, infra.InfrastructureUnavailable("network", "EAI_AGAIN"))
        with pytest.raises(infra.InfrastructureUnavailable):
            _gate(tmp_path)

    def test_it_can_be_switched_off(self, tmp_path, monkeypatch):
        _client(tmp_path)
        seen = _fake_sandbox(monkeypatch, _Run(1))
        diags, _ = _gate(tmp_path, cfg={"client_build_check": False})
        assert diags == [] and seen["commands"] == []

    def test_no_client_means_no_sandbox_run(self, tmp_path, monkeypatch):
        seen = _fake_sandbox(monkeypatch, _Run(1))
        assert _gate(tmp_path)[0] == [] and seen["commands"] == []

    def test_compiler_node_runs_it_only_after_a_green_backend(self):
        import inspect

        from harness import graph
        src = inspect.getsource(graph.compiler_node)
        gate = src.index("_client_build_gate(")
        assert "if exit_code == 0:" in src[gate - 200:gate]
        assert gate < src.index("_retire_stale_contradiction(")


class TestConfig:
    def test_the_shipped_config_validates_with_the_new_keys(self):
        raw = json.load(open("config/config.json"))
        raw.pop("_help", None)
        cli.validate_config_strict(raw, source="config.json")
        assert raw["compiler"]["client_build_check"] is True
        assert "registry.npmjs.org" in raw["infra"]["probe_hosts"]

    def test_the_timeout_is_clamped(self):
        assert cb.clamp_timeout("x") == 600 and cb.clamp_timeout(1) == 30
        assert cb.clamp_timeout(10**9) == 3600


# ---------------------------------------------------------------------------
# Resume keeps the session's build command
# ---------------------------------------------------------------------------

class TestResumeBuildCommand:
    def _ws(self, tmp_path):
        (tmp_path / "Makefile").write_text("build:\n\ttrue\n")
        (tmp_path / "requirements.txt").write_text("fastapi\n")
        return str(tmp_path)

    def test_the_saved_command_is_used_not_recomputed(self, tmp_path):
        cp = {"channel_values": {"build_command": "python3 -m pytest -q", "flow": "build"}}
        assert cli._resume_build_command(cp, {}, self._ws(tmp_path)) == "python3 -m pytest -q"

    def test_with_none_saved_a_new_build_still_ignores_the_makefile(self, tmp_path):
        cp = {"channel_values": {"flow": "build"}}
        cmd = cli._resume_build_command(cp, {}, self._ws(tmp_path))
        assert cmd != "make build" and "pytest" in cmd

    def test_a_brownfield_session_keeps_respecting_the_makefile(self, tmp_path):
        cp = {"channel_values": {"flow": "patch"}}
        assert cli._resume_build_command(cp, {}, self._ws(tmp_path)) == "make build"


# Real output of ``vite build`` 5.4 for each way a module can be missing.
def _vite_failure(line):
    return (
        "added 236 packages\n__CLIENT_INSTALL_OK__\nvite v5.4.21 building...\n"
        f"error during build:\n{line}\n    at getRollupError (file:///x.js:355:41)\n")


class TestUnresolvedModules:
    """lumina 01a23d2a: a missing ``index.html`` was anchored on
    ``client/package.json``, and repair spent 27 calls reading build configs."""

    def _diag(self, line):
        pkg = cb.ClientPackage("client", PKG, True)
        (d,) = cb.diagnostics_from_output(_vite_failure(line), pkg)
        return d

    def test_a_missing_entry_file_is_the_file_to_create(self):
        d = self._diag('Could not resolve entry module "index.html".')
        assert d["file"] == "client/index.html"
        assert "does not exist. Create it." in d["message"]

    def test_a_missing_relative_import_names_both_files(self):
        d = self._diag('Could not resolve "./App" from "src/main.tsx"')
        assert d["file"] == "client/src/main.tsx"
        assert "Create client/src/App.tsx (or .ts" in d["message"]

    def test_a_missing_package_belongs_to_the_manifest(self):
        d = self._diag(
            '[vite]: Rollup failed to resolve import "@scope/pad/sub" from '
            '"/tmp/teane-client/src/App.tsx".')
        assert d["file"] == "client/package.json"
        assert 'the package "@scope/pad" is not installed' in d["message"]
        assert "client/src/App.tsx" in d["message"]

    def test_a_missing_aliased_import(self):
        d = self._diag(
            "[vite:load-fallback] Could not load /tmp/teane-client/src/pages/Home "
            "(imported by src/App.tsx): ENOENT: no such file or directory, open 'x'")
        assert d["file"] == "client/src/App.tsx"
        assert "Create client/src/pages/Home.tsx" in d["message"]
