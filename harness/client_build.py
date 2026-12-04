"""The frontend must build too (ADR-0014).

Build-command detection returns the first BACKEND manifest it finds; the Node
command is only a fallback for frontend-only repositories. So in the layout the
harness itself produces — ``server/`` beside ``client/`` — the React app was
never installed or built, and an application whose frontend does not compile
passed every gate.

This module is the gate: after a green backend build, every Node package the
build command did not already build is installed, type-checked and built. It is
done on a COPY inside the container (``/tmp``), so a Linux ``node_modules`` is
never written into the workspace the operator opens on their own machine.

Pure functions plus one runner; the runner goes through ``SandboxExecutor``, so
a registry outage is classified as infrastructure (ADR-0011), not as a code
defect.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import posixpath
import re
from typing import Any, Optional

from harness.parser_registry import TypeScriptParser

logger = logging.getLogger(__name__)

BUILD_ROOT = "/tmp/teane-client"
INSTALL_OK_MARKER = "__CLIENT_INSTALL_OK__"
DEFAULT_TIMEOUT_SECONDS = 600
DEFAULT_MEMORY_LIMIT = "2g"

CODE_INSTALL = "CLIENT_INSTALL_FAILED"
CODE_BUILD = "CLIENT_BUILD_FAILED"

_SKIP_DIRS = {"node_modules", "dist", "build", "tests", "test", "docs", "venv", "target"}
_SAFE_DIR_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_OUTPUT_TAIL_CHARS = 3000


@dataclasses.dataclass(frozen=True)
class ClientPackage:
    directory: str          # workspace-relative; "." for the root
    package: dict[str, Any]
    has_tsconfig: bool

    @property
    def manifest(self) -> str:
        return "package.json" if self.directory == "." else f"{self.directory}/package.json"

    @property
    def deps(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key in ("dependencies", "devDependencies"):
            val = self.package.get(key)
            if isinstance(val, dict):
                out.update(val)
        return out

    @property
    def build_script(self) -> str:
        scripts = self.package.get("scripts")
        return str(scripts.get("build", "")) if isinstance(scripts, dict) else ""


def clamp_timeout(v: Any) -> int:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_SECONDS
    return min(max(n, 30), 3600)


def _already_built(directory: str, build_command: str) -> bool:
    """Did the main build command already run this package's ``npm run build``?"""
    cmd = build_command or ""
    if "npm run build" not in cmd:
        return False
    if directory == ".":
        return "cd " not in cmd.split("npm run build")[0]
    return re.search(rf"cd {re.escape(directory)}(?![\w.-])", cmd) is not None


def find_client_packages(workspace: str, build_command: str = "") -> list[ClientPackage]:
    """Node packages (root and first level) with something to build that the
    build command does not already build. An unreadable ``package.json`` is
    returned with an empty package so the build itself reports it."""
    try:
        entries = sorted(os.listdir(workspace))
    except OSError:
        return []
    out: list[ClientPackage] = []
    for entry in [".", *entries]:
        if entry != "." and (
            entry in _SKIP_DIRS or not _SAFE_DIR_RE.match(entry)
            or not os.path.isdir(os.path.join(workspace, entry))
        ):
            continue
        base = workspace if entry == "." else os.path.join(workspace, entry)
        manifest = os.path.join(base, "package.json")
        if not os.path.isfile(manifest) or _already_built(entry, build_command):
            continue
        broken = False
        try:
            with open(manifest, encoding="utf-8", errors="replace") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                data, broken = {}, True
        except (OSError, ValueError):
            data, broken = {}, True
        pkg = ClientPackage(entry, data, os.path.isfile(os.path.join(base, "tsconfig.json")))
        if broken or pkg.build_script or "vite" in pkg.deps or (
            pkg.has_tsconfig and "typescript" in pkg.deps
        ):
            out.append(pkg)
    return out


def install_steps(directory: str) -> list[str]:
    """Copy a package (without ``node_modules``/``dist``) and install it.

    Anything that runs a package's own tooling starts here: the workspace
    has no ``node_modules``. Written without ``;`` or ``|`` inside quotes: the
    sandbox's command validator splits on them. Every segment starts with an
    allow-listed binary. ``INSTALL_OK_MARKER`` is printed once installed, so
    a failed install is told apart from a failed build or test.
    """
    copy = (
        f"python3 -c \"__import__('shutil').copytree('{directory}', '{BUILD_ROOT}', "
        "ignore=__import__('shutil').ignore_patterns('node_modules','dist','.git'), "
        "dirs_exist_ok=True)\""
    )
    return [copy, f"cd {BUILD_ROOT}", "npm install --no-audit --no-fund",
            f"echo {INSTALL_OK_MARKER}"]


def compose_command(pkg: ClientPackage) -> str:
    """Install, type-check, build."""
    steps = install_steps(pkg.directory)
    script = pkg.build_script
    if pkg.has_tsconfig and "typescript" in pkg.deps and "tsc" not in script:
        steps.append("npx --no-install tsc --noEmit -p tsconfig.json")
    if script:
        steps.append("npm run build")
    elif "vite" in pkg.deps:
        steps.append("npx --no-install vite build")
    return " && ".join(steps)


def _relocate(path: str, directory: str) -> str:
    """A path from inside the build copy → workspace-relative."""
    p = path.strip().replace(BUILD_ROOT + "/", "")
    p = p[2:] if p.startswith("./") else p
    if directory == "." or p.startswith(directory + "/"):
        return p
    return f"{directory}/{p}"


_SOURCE_PATH_RE = re.compile(
    rf"(?:{re.escape(BUILD_ROOT)}/|\bfrom \"|\b)((?:src|public)/[\w./@-]+\.[A-Za-z]+)")


# Vite / Rollup name what they could not find, not a source line.
_ENTRY_MISSING_RE = re.compile(r'Could not resolve entry module "([^"]+)"')
_IMPORT_MISSING_RES = (
    re.compile(r'Could not resolve "([^"]+)" from "([^"]+)"'),
    re.compile(r'Rollup failed to resolve import "([^"]+)" from "([^"]+)"'),
)
# An aliased (``@/``) import arrives already resolved to a path.
_LOAD_MISSING_RE = re.compile(r"Could not load (\S+) \(imported by ([^)]+)\): ENOENT")
_MODULE_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".css", ".json", ".svg", ".png")


def _unresolved_module(
    text: str, pkg: ClientPackage, build_command: str,
) -> Optional[dict[str, Any]]:
    """An unresolved module, anchored on what has to change. Anchored on the
    manifest, as it was, repair spent a round reading build configs."""
    entry = _ENTRY_MISSING_RE.search(text)
    if entry:
        missing = _relocate(entry.group(1), pkg.directory)
        return _diag(
            missing, 0, CODE_BUILD,
            f"The frontend build failed: its entry file {missing} does not "
            "exist. Create it.", build_command)
    for pattern in _IMPORT_MISSING_RES:
        found = pattern.search(text)
        if not found:
            continue
        spec = found.group(1)
        importer = _relocate(found.group(2), pkg.directory)
        base = "" if pkg.directory == "." else pkg.directory + "/"
        if spec.startswith("."):
            target = posixpath.normpath(
                posixpath.join(posixpath.dirname(importer), spec))
        elif spec.startswith("@/"):
            target = f"{base}src/{spec[2:]}"
        elif spec.startswith("/"):
            target = f"{base}{spec.lstrip('/')}"
        else:
            package = "/".join(spec.split("/")[:2 if spec.startswith("@") else 1])
            return _diag(
                pkg.manifest, 0, CODE_BUILD,
                f'The frontend build failed: {importer} imports "{spec}", and '
                f'the package "{package}" is not installed. Add it to the '
                f"dependencies in {pkg.manifest}, or remove the import.",
                build_command)
        if not target.endswith(_MODULE_EXTENSIONS):
            target = f"{target}.tsx (or .ts, or an index file in that folder)"
        return _diag(
            importer, 0, CODE_BUILD,
            f'The frontend build failed: {importer} imports "{spec}", which '
            f"does not exist. Create {target}, or correct the import.",
            build_command)
    loaded = _LOAD_MISSING_RE.search(text)
    if loaded:
        importer = _relocate(loaded.group(2), pkg.directory)
        target = _relocate(loaded.group(1), pkg.directory)
        if not target.endswith(_MODULE_EXTENSIONS):
            target = f"{target}.tsx (or .ts, or an index file in that folder)"
        return _diag(
            importer, 0, CODE_BUILD,
            f"The frontend build failed: {importer} imports a module that does "
            f"not exist. Create {target}, or correct the import.", build_command)
    return None


def diagnostics_from_output(
    output: str, pkg: ClientPackage, *, build_command: str = "",
) -> list[dict[str, Any]]:
    """Structured errors from a failed client build.

    ``tsc`` lines become one diagnostic each. Anything else (install failure,
    a bundler error) becomes one diagnostic carrying the output tail, anchored
    on the file it names when it names one.
    """
    text = output or ""
    tail = text.strip()[-_OUTPUT_TAIL_CHARS:].replace(BUILD_ROOT, pkg.directory)
    if INSTALL_OK_MARKER not in text:
        return [_diag(
            pkg.manifest, 0, CODE_INSTALL,
            f"`npm install` failed for {pkg.manifest}, so the frontend cannot "
            f"be built. Fix the dependencies declared there.\n---\n{tail}\n---",
            build_command,
        )]
    parsed = [d for d in TypeScriptParser.parse_diagnostics(text) if d.severity == "error"]
    if parsed:
        return [_diag(
            _relocate(d.file, pkg.directory), d.line, d.error_code, d.message,
            build_command, column=d.column,
        ) for d in parsed]
    unresolved = _unresolved_module(text, pkg, build_command)
    if unresolved:
        return [unresolved]
    m = _SOURCE_PATH_RE.search(text)
    anchor = _relocate(m.group(1), pkg.directory) if m else pkg.manifest
    return [_diag(
        anchor, 0, CODE_BUILD,
        f"The frontend build failed ({pkg.manifest}).\n---\n{tail}\n---",
        build_command,
    )]


def _diag(
    file: str, line: int, code: str, message: str, build_command: str, *, column: int = 0,
) -> dict[str, Any]:
    return {
        "file": file, "line": line, "column": column, "severity": "error",
        "error_code": code, "message": message, "semantic_context": "",
        "missing_symbol": "", "build_command": build_command,
    }


_HASH_SKIP = {"node_modules", "dist", ".git", ".vite", "coverage"}


def source_hash(workspace: str, packages: list[ClientPackage]) -> str:
    """Fingerprint of everything the client build reads, so an unchanged
    frontend that already built is not reinstalled on every compile."""
    h = hashlib.sha256()
    for pkg in packages:
        base = workspace if pkg.directory == "." else os.path.join(workspace, pkg.directory)
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in _HASH_SKIP)
            for name in sorted(files):
                path = os.path.join(root, name)
                h.update(os.path.relpath(path, workspace).encode())
                try:
                    with open(path, "rb") as fh:
                        h.update(fh.read())
                except OSError:
                    h.update(b"?")
    return h.hexdigest()


@dataclasses.dataclass
class ClientBuildResult:
    diagnostics: list[dict[str, Any]]
    built: list[str]
    unverified: list[str]      # packages the harness could not check (timeout / sandbox error)

    @property
    def ok(self) -> bool:
        return not self.diagnostics and not self.unverified


async def run_client_build(
    workspace: str, packages: list[ClientPackage], *,
    sandbox_config: Optional[dict[str, Any]] = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
) -> ClientBuildResult:
    """Build each package in its own sandbox run."""
    from harness.sandbox import SandboxExecutor

    cfg = dict(sandbox_config or {})
    cfg["timeout_seconds"] = timeout_seconds
    if memory_limit:
        cfg["docker_memory_limit"] = memory_limit
    result = ClientBuildResult([], [], [])
    for pkg in packages:
        command = compose_command(pkg)
        try:
            executor = SandboxExecutor(
                workspace_path=workspace, allow_network=True, sandbox_config=cfg)
            run = await executor.run(command)
        except Exception as exc:  # noqa: BLE001 — an outage is BaseException (ADR-0011) and passes through
            logger.warning("[client-build] could not run for %s: %s", pkg.manifest, exc)
            result.unverified.append(pkg.manifest)
            continue
        if run.timed_out:
            logger.warning(
                "[client-build] %s timed out after %ds — NOT verified. Raise "
                "compiler.client_build_timeout_seconds.", pkg.manifest, timeout_seconds)
            result.unverified.append(pkg.manifest)
            continue
        if run.exit_code == 0:
            result.built.append(pkg.manifest)
            continue
        output = getattr(run, "full_output", "") or run.raw_output
        result.diagnostics.extend(
            diagnostics_from_output(output, pkg, build_command=command))
    return result
