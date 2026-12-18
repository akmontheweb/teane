"""
Deployment of a built application (ADR-0015).

No model is involved. :func:`deployment_node` brings the harness-owned build
files up to date (:mod:`harness.appbuild`), builds one image, verifies it as a
throwaway stack and promotes that same image (:mod:`harness.appdeploy`). A
repository that brings its own Dockerfile / compose file is run as written.

Also here: the workspace telemetry scanner used by reverse-engineering and
planning, health checks and teardown for compose stacks, the deploy approval
prompt and the post-deploy access hints.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time as time_module
from pathlib import Path
from typing import Any, Optional

from harness import learned_fixes

logger = logging.getLogger(__name__)




# Files we always show in the deploy preview (in this order).
_PREVIEW_FILES = ("docker-compose.yml", "Dockerfile")
# Max chars per file to display so the preview stays scannable.
_PREVIEW_MAX_CHARS = 4000


def _auto_approve_deploy() -> bool:
    """
    Return True if the user has explicitly authorized non-interactive
    deploys via env var. We do NOT auto-approve on non-TTY alone: a
    piped-in deploy must opt in, otherwise we fail closed.
    """
    return (
        os.environ.get("CI", "").lower() == "true"
        or os.environ.get("HARNESS_AUTO_APPROVE", "").lower() == "true"
    )


def _read_preview(
    workspace_path: str, generated_files: list[str],
    overrides: Optional[dict[str, str]] = None,
) -> str:
    """
    Build a human-readable preview of the deploy files: docker-compose.yml, the
    Dockerfile(s) and a Caddyfile if present. ``overrides`` maps a file to the
    text that is about to be written to it, shown instead of what is on disk.
    """
    seen: set[str] = set()
    sections: list[str] = []
    overrides = overrides or {}

    def _emit(rel: str) -> None:
        if rel in seen:
            return
        seen.add(rel)
        abs_path = os.path.join(workspace_path, rel)
        if rel in overrides:
            body = overrides[rel]
        elif not os.path.isfile(abs_path):
            return
        else:
            try:
                with open(abs_path, "r", encoding="utf-8") as f:
                    body = f.read()
            except OSError as e:
                sections.append(f"--- {rel} (read failed: {e}) ---")
                return
        if len(body) > _PREVIEW_MAX_CHARS:
            body = body[:_PREVIEW_MAX_CHARS] + f"\n... [truncated; full file is {len(body)} chars]"
        sections.append(f"--- {rel} ---\n{body}")

    # Predictable order first, then anything else generated.
    for name in _PREVIEW_FILES:
        _emit(name)
    for path in generated_files:
        rel = os.path.relpath(path, workspace_path) if os.path.isabs(path) else path
        # Show any Dockerfile.* variants too
        if rel not in seen and (rel.endswith(".yml") or rel.startswith("Dockerfile") or rel.endswith("Caddyfile")):
            _emit(rel)

    if not sections:
        return "(no deploy artifacts found to preview)"
    return "\n\n".join(sections)


async def _prompt_deploy_approval(
    preview: str, question: str = "Start these containers?",
) -> bool:
    """
    Show the deploy preview and require explicit confirmation before any
    container is started.

    Routing:
    - HARNESS_AUTO_APPROVE / CI → auto-approve (opt-in, logged as warning).
    - Non-TTY without opt-in → fail closed.
    - Interactive TTY → prompt via HitlChannel.
    """
    from harness.hitl import get_channel as _get_channel
    channel = _get_channel()

    print("\n" + "=" * 72, file=sys.stderr)
    print(" DEPLOY PREVIEW — containers about to be started", file=sys.stderr)
    print("=" * 72, file=sys.stderr)
    print(preview, file=sys.stderr)
    print("=" * 72, file=sys.stderr)

    if not channel.is_interactive():
        if _auto_approve_deploy():
            logger.warning(
                "[deployment_node] Auto-approving deploy preview (CI/HARNESS_AUTO_APPROVE set)."
            )
            return True
        logger.error(
            "[deployment_node] Refusing deploy: no TTY for interactive approval and "
            "HARNESS_AUTO_APPROVE is not set. Re-run interactively or set the env var."
        )
        return False

    return channel.confirm(question, default=False)


# ---------------------------------------------------------------------------
# Phase 1: Workspace Telemetry Scanner (Deterministic, Token-Free)
# ---------------------------------------------------------------------------

# Package manifest files to detect by language
_PACKAGE_MANIFESTS: dict[str, list[str]] = {
    "python": ["requirements.txt", "pyproject.toml", "setup.py", "setup.cfg", "Pipfile", "poetry.lock"],
    "node": ["package.json", "package-lock.json"],
    "java": ["pom.xml", "build.gradle", "settings.gradle"],
}

# Service/technology anchor keywords to search for in configs and source
_SERVICE_ANCHORS: dict[str, list[str]] = {
    "postgres": ["postgres", "postgresql", "psql", "PG_"],
    "mysql": ["mysql", "mariadb", "MYSQL_"],
    "redis": ["redis", "REDIS_"],
    "mongodb": ["mongodb", "mongo", "MONGO_"],
    "keycloak": ["keycloak", "KEYCLOAK_"],
    "caddy": ["caddy", "Caddyfile"],
    "nginx": ["nginx", "NGINX_"],
    "kafka": ["kafka", "KAFKA_"],
    "rabbitmq": ["rabbitmq", "RABBITMQ_", "amqp"],
    "elasticsearch": ["elasticsearch", "ELASTICSEARCH_"],
    "celery": ["celery", "CELERY_"],
}

# Framework signature files/directories
_FRAMEWORK_SIGNATURES: dict[str, list[str]] = {
    "django": ["manage.py"],
    "flask": ["app.py", "wsgi.py"],
    "fastapi": ["main.py"],  # heuristic — may also be flask
    "react": ["src/App.tsx", "src/App.jsx", "src/App.js"],
    "spring": ["src/main/java", "src/main/resources/application.properties"],
}


def _find_files(workspace: Path, patterns: list[str]) -> list[str]:
    """Find files in workspace matching any of the given patterns (shell-style globs)."""
    found: list[str] = []
    for pattern in patterns:
        try:
            matches = list(workspace.rglob(pattern))
            for m in matches[:5]:  # Limit per pattern
                if m.is_file() and ".git" not in str(m) and "node_modules" not in str(m):
                    rel = str(m.relative_to(workspace))
                    if rel not in found:
                        found.append(rel)
        except Exception:
            pass
    return found


def _find_dirs(workspace: Path, patterns: list[str]) -> list[str]:
    """Find directories matching any of the patterns."""
    found: list[str] = []
    for pattern in patterns:
        try:
            matches = list(workspace.rglob(pattern))
            for m in matches[:5]:
                if m.is_dir() and ".git" not in str(m) and "node_modules" not in str(m):
                    rel = str(m.relative_to(workspace))
                    if rel not in found:
                        found.append(rel)
        except Exception:
            pass
    return found


def _search_anchors_in_files(workspace: Path, keywords: list[str]) -> bool:
    """Search source/config files for service anchor keywords. Returns True if any found."""
    config_files = []
    for ext in ("*.env", "*.env.*", "*.yml", "*.yaml", "*.toml", "*.json", "*.py", "*.ts", "*.js"):
        config_files.extend(list(workspace.rglob(ext)))

    scanned = 0
    for fpath in config_files:
        if scanned > 100:
            break
        if ".git" in str(fpath) or "node_modules" in str(fpath):
            continue
        try:
            content = fpath.read_text(encoding="utf-8", errors="replace").lower()
            for kw in keywords:
                if kw.lower() in content:
                    return True
            scanned += 1
        except (OSError, UnicodeDecodeError):
            pass
    return False


def _extract_port_hints(workspace: Path) -> list[int]:
    """Extract port numbers from .env and common config files."""
    ports: set[int] = set()
    env_files = list(workspace.rglob("*.env*"))
    for fp in env_files[:10]:
        try:
            content = fp.read_text(encoding="utf-8", errors="replace")
            import re
            for match in re.finditer(r'(?:PORT|port)\s*[:=]\s*(\d{2,5})', content):
                port = int(match.group(1))
                if 1 < port < 65536:
                    ports.add(port)
        except (OSError, ValueError):
            pass

    # Also check docker-compose files
    for fp in list(workspace.rglob("docker-compose*.yml"))[:5]:
        try:
            content = fp.read_text(encoding="utf-8", errors="replace")
            import re
            for match in re.finditer(r'["\x27]?(\d{2,5}):\d{2,5}["\x27]?', content):
                port = int(match.group(1))
                if 1 < port < 65536:
                    ports.add(port)
        except (OSError, ValueError):
            pass

    return sorted(ports)[:10]


def scan_workspace_telemetry(workspace_path: str) -> dict[str, Any]:
    """
    Deterministic, token-free workspace scanner.

    Detects:
        - Package manifests by language
        - Database/service anchors (redis, postgres, mysql, etc.)
        - Web server frameworks (nginx, caddy)
        - Auth services (keycloak)
        - Framework signatures (django, flask, fastapi, react, spring)
        - Source directory structure
        - Port hints from .env and compose files

    Args:
        workspace_path: Absolute path to the project root.

    Returns:
        JSON telemetry dictionary with all structural findings.
    """
    workspace = Path(workspace_path)
    app_name = workspace.name

    # Scan manifests
    languages: list[str] = []
    manifests_found: dict[str, list[str]] = {}
    for lang, patterns in _PACKAGE_MANIFESTS.items():
        found = _find_files(workspace, patterns)
        if found:
            languages.append(lang)
            manifests_found[lang] = found

    # Scan service anchors
    databases_detected: list[str] = []
    web_servers_detected: list[str] = []
    auth_services_detected: list[str] = []
    queue_services_detected: list[str] = []

    for service, keywords in _SERVICE_ANCHORS.items():
        if _search_anchors_in_files(workspace, keywords):
            if service in ("postgres", "mysql", "mongodb", "elasticsearch"):
                databases_detected.append(service)
            elif service in ("caddy", "nginx"):
                web_servers_detected.append(service)
            elif service == "keycloak":
                auth_services_detected.append(service)
            elif service in ("kafka", "rabbitmq", "celery"):
                queue_services_detected.append(service)
            else:
                databases_detected.append(service)  # redis, etc.

    # Scan framework signatures
    frameworks_detected: list[str] = []
    for fw, signatures in _FRAMEWORK_SIGNATURES.items():
        found_files = _find_files(workspace, signatures)
        found_dirs = _find_dirs(workspace, signatures)
        if found_files or found_dirs:
            frameworks_detected.append(fw)

    # Scan source directories
    src_dirs: list[str] = []
    for candidate in ("src", "app", "api", "lib", "pkg", "cmd", "services", "packages", "frontend", "backend"):
        candidate_path = workspace / candidate
        if candidate_path.is_dir():
            src_dirs.append(candidate)

    # Port hints
    port_hints = _extract_port_hints(workspace)

    # Check for existing infrastructure files
    has_dockerfile = (workspace / "Dockerfile").exists()
    has_compose = (workspace / "docker-compose.yml").exists() or (workspace / "docker-compose.yaml").exists()
    has_caddyfile = (workspace / "Caddyfile").exists()

    telemetry = {
        "app_name": app_name,
        "workspace_path": workspace_path,
        "languages": languages,
        "package_manifests": manifests_found,
        "frameworks_detected": frameworks_detected,
        "databases_detected": databases_detected,
        "web_servers_detected": web_servers_detected,
        "auth_services_detected": auth_services_detected,
        "queue_services_detected": queue_services_detected,
        "src_directories": src_dirs,
        "port_hints": port_hints,
        "existing_infrastructure": {
            "dockerfile": has_dockerfile,
            "docker_compose": has_compose,
            "caddyfile": has_caddyfile,
        },
    }

    logger.info(
        "[deploy:telemetry] Scan complete: langs=%s, dbs=%s, fw=%s, ports=%s",
        languages, databases_detected, frameworks_detected, port_hints,
    )

    return telemetry


# ---------------------------------------------------------------------------
# Phase 4: Health Check & Deployment Orchestrator
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _compose_argv() -> tuple[str, ...]:
    """Return the argv prefix to invoke Docker Compose.

    Docker Compose V2 (``docker compose``, a Go plugin) has been the
    default since Docker Desktop 4.4+ / Engine 20.10+, and V1
    (``docker-compose``, Python) was end-of-lifed in July 2023 — many
    modern Linux distros and CI images no longer ship it. Prefer V2; only
    fall back to the legacy binary if the V2 plugin is not present.

    The detection runs once per process (lru_cache) so we don't probe
    Docker on every health-check / teardown call.
    """
    if shutil.which("docker"):
        try:
            result = subprocess.run(
                ["docker", "compose", "version"],
                capture_output=True,
                timeout=5.0,
                check=False,
            )
            if result.returncode == 0:
                return ("docker", "compose")
        except (subprocess.TimeoutExpired, OSError):
            pass
    if shutil.which("docker-compose"):
        logger.warning(
            "[deploy] Docker Compose V2 plugin not detected; falling back to "
            "legacy docker-compose binary (EOL since July 2023)."
        )
        return ("docker-compose",)
    # Neither resolves — return the V2 form so the eventual subprocess
    # error message is the modern one. The caller's error handling will
    # surface "command not found".
    return ("docker", "compose")


def _compose_project_name(workspace_path: str) -> str:
    """Derive a stable Docker-Compose project name from the workspace path.

    Without an explicit ``-p`` arg, Compose uses the cwd basename — so
    two workspaces both named ``app`` would share one Docker project
    namespace, with concurrent ``up``s racing and ``down --remove-orphans``
    accidentally killing the other's containers. Audit §2.4.

    We hash the workspace's realpath and prefix with ``harness-`` so the
    name is also a useful clue when listing ``docker ps``.
    """
    try:
        real = os.path.realpath(workspace_path)
    except Exception:  # noqa: BLE001
        real = workspace_path
    digest = hashlib.sha256((real or "").encode("utf-8")).hexdigest()[:12]
    return f"harness-{digest}"


def _compose_argv_for(workspace_path: str) -> tuple[str, ...]:
    """``_compose_argv`` plus a stable ``-p PROJECT`` derived from the workspace.

    All compose invocations should pass through this so up/down/logs/config
    all target the same project namespace per workspace. Audit §2.4.
    """
    return (*_compose_argv(), "-p", _compose_project_name(workspace_path))


async def _run_docker_inspect(container_name: str) -> dict[str, Any]:
    """Run docker inspect and return parsed status.

    Uses the shared kill-on-timeout helper so a Docker daemon lock-up
    doesn't leak one zombie ``docker inspect`` per service per 2-second
    health-poll tick (audit §2.13).
    """
    try:
        from harness.sandbox import run_subprocess_kill_on_timeout
        rc, stdout, stderr, timed_out = await run_subprocess_kill_on_timeout(
            ["docker", "inspect", container_name], timeout=10.0,
        )
        if timed_out:
            return {"name": container_name, "status": "error", "health": "none",
                    "exit_code": -1, "running": False, "error": "docker inspect timed out (killed)"}
        if rc != 0:
            return {"name": container_name, "status": "error", "health": "none", "exit_code": -1, "running": False, "error": stderr.decode("utf-8", errors="replace").strip()}

        data = json.loads(stdout.decode("utf-8"))
        if isinstance(data, list) and len(data) > 0:
            c = data[0]
            state = c.get("State", {})
            return {
                "name": container_name,
                "status": state.get("Status", "unknown"),
                "health": state.get("Health", {}).get("Status", "none"),
                "exit_code": state.get("ExitCode", 0),
                "running": state.get("Running", False),
                "error": "",
            }
        return {"name": container_name, "status": "not_found", "health": "none", "exit_code": -1, "running": False, "error": "Not found"}
    except Exception as exc:
        return {"name": container_name, "status": "error", "health": "none", "exit_code": -1, "running": False, "error": str(exc)}


async def _get_compose_services(workspace_path: str, compose_file: str) -> list[str]:
    """Get service names from docker-compose config.

    Uses kill-on-timeout (§2.3) and the per-workspace project name (§2.4).
    """
    compose_path = os.path.join(workspace_path, compose_file)
    if not os.path.isfile(compose_path):
        return []
    try:
        from harness.sandbox import run_subprocess_kill_on_timeout
        rc, stdout, _stderr, timed_out = await run_subprocess_kill_on_timeout(
            [*_compose_argv_for(workspace_path), "-f", compose_path, "config", "--services"],
            timeout=10.0,
            cwd=workspace_path,
        )
        if timed_out or rc != 0:
            return []
        return [line.strip() for line in stdout.decode("utf-8").splitlines() if line.strip()]
    except Exception:
        return []


async def _service_container(
    workspace_path: str, compose_file: str, service: str,
) -> str:
    """The id of ``service``'s container, which Compose names
    ``<project>-<service>-<n>`` (or whatever ``container_name`` says), so the
    service name alone is not something ``docker inspect`` can find. ``""`` when
    there is none yet."""
    from harness.sandbox import run_subprocess_kill_on_timeout

    try:
        rc, stdout, _stderr, timed_out = await run_subprocess_kill_on_timeout(
            [*_compose_argv_for(workspace_path), "-f", os.path.join(workspace_path, compose_file),
             "ps", "--all", "--quiet", service],
            timeout=15.0, cwd=workspace_path,
        )
    except Exception:  # noqa: BLE001
        return ""
    if timed_out or rc != 0:
        return ""
    ids = [ln.strip() for ln in stdout.decode("utf-8", errors="replace").splitlines()
           if re.fullmatch(r"[0-9a-f]{12,64}", ln.strip())]
    return ids[0] if ids else ""


async def _inspect_service(workspace_path: str, compose_file: str, service: str) -> dict[str, Any]:
    cid = await _service_container(workspace_path, compose_file, service)
    if not cid:
        return {"name": service, "status": "not_found", "health": "none", "exit_code": -1,
                "running": False, "error": "no container has been created for this service"}
    return {**await _run_docker_inspect(cid), "name": service}


async def health_check_loop(
    workspace_path: str,
    compose_file: str = "docker-compose.yml",
    interval_seconds: float = 2.0,
    timeout_seconds: float = 30.0,
) -> dict[str, Any]:
    """Poll docker inspect for all compose services. Returns success/failure with diagnostics."""
    services = await _get_compose_services(workspace_path, compose_file)
    if not services:
        return {"success": True, "healthy": [], "failed": [], "message": "No services found."}

    logger.info("[deploy:health] Polling %d service(s) every %.1fs for up to %.0fs.", len(services), interval_seconds, timeout_seconds)

    start = time_module.monotonic()
    failed: list[dict[str, Any]] = []
    last_status: dict[str, str] = {}

    while time_module.monotonic() - start < timeout_seconds:
        all_healthy = True
        current: dict[str, str] = {}

        for svc in services:
            result = await _inspect_service(workspace_path, compose_file, svc)
            if result.get("error"):
                all_healthy = False
                current[svc] = f"error: {result['error']}"
                continue

            status = result["status"]
            current[svc] = f"{status} (health={result['health']})"

            if status in ("exited", "dead", "removing") or (not result["running"] and status != "created"):
                failed.append(result)
                all_healthy = False
                break

            # Terminal-unhealthy short-circuit (audit §4.17): a container that
            # is "running" but has a healthcheck that has permanently flipped
            # to "unhealthy" will never recover — keep polling wastes the full
            # timeout and produces a misleading "timed out" diagnostic. Treat
            # it as a failure now.
            if status == "running" and result["health"] == "unhealthy":
                failed.append({**result, "error": "container is running but healthcheck reports unhealthy"})
                all_healthy = False
                break

            if status not in ("running",) and result["health"] not in ("healthy",):
                all_healthy = False

        if current != last_status:
            logger.info("[deploy:health] %s", "; ".join(f"{s}={v}" for s, v in current.items()))
            last_status = current

        if all_healthy:
            elapsed = time_module.monotonic() - start
            return {"success": True, "healthy": services, "failed": [], "elapsed_seconds": elapsed}

        if failed:
            break

        await asyncio.sleep(interval_seconds)

    # Capture logs on failure — kill-on-timeout (§2.3) + project name (§2.4).
    logs_output = ""
    compose_path = os.path.join(workspace_path, compose_file)
    if os.path.isfile(compose_path):
        try:
            from harness.sandbox import run_subprocess_kill_on_timeout
            _rc, stdout, stderr, _to = await run_subprocess_kill_on_timeout(
                [*_compose_argv_for(workspace_path), "-f", compose_path,
                 "logs", "--tail=100"],
                timeout=10.0,
                cwd=workspace_path,
            )
            logs_output = stdout.decode("utf-8", errors="replace") or stderr.decode("utf-8", errors="replace")
        except Exception:
            logs_output = "Failed to capture logs."

    diagnostics: list[dict[str, Any]] = []
    if failed:
        for fc in failed:
            diagnostics.append({
                "file": compose_file, "line": 0, "column": 0, "severity": "error",
                "error_code": "DEPLOYMENT_CONTAINER_EXITED",
                "message": f"[DEPLOYMENT FAULT]: Container '{fc['name']}' exited with code {fc['exit_code']}.",
                "semantic_context": f"Exit: {fc['exit_code']} | Error: {fc.get('error', '')}",
            })
    else:
        pending = [s for s in services if "running" not in last_status.get(s, "")]
        diagnostics.append({
            "file": compose_file, "line": 0, "column": 0, "severity": "error",
            "error_code": "DEPLOYMENT_HEALTHCHECK_TIMEOUT",
            "message": f"[DEPLOYMENT FAULT]: Health check timed out. {len(pending)} service(s) not healthy: {', '.join(pending[:5])}.",
            "semantic_context": f"Timeout: {timeout_seconds}s | Services: {', '.join(services)}",
        })

    return {
        "success": False,
        "healthy": [],
        "failed": [fc["name"] for fc in failed],
        "elapsed_seconds": time_module.monotonic() - start,
        "logs": logs_output,
        "diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------------
# The deployment node (ADR-0015)
# ---------------------------------------------------------------------------

def _build_hints_blueprint(shape: Any, cfg: Any) -> dict[str, Any]:
    """The service description :func:`render_access_hints` and the install doc read."""
    services: dict[str, Any] = {
        "app": {"build_context": ".", "ports": [f"{cfg.host_port}:8000"]},
    }
    if "postgres" in shape.services:
        services["postgres"] = {"base_image": cfg.postgres_image}
    if "redis" in shape.services:
        services["redis"] = {"base_image": cfg.redis_image}
    return {"services": services}


def _failure(
    state: dict[str, Any], diags: list[dict[str, Any]], *, phase: str,
) -> dict[str, Any]:
    """A failure the application can fix: diagnostics go to repair."""
    from harness.graph import _rotate_diag_fingerprints_delta

    _emit_deployment_outcome(outcome="failed", reason=diags[0]["error_code"].lower(), phase=phase)
    return {
        "exit_code": 1,
        "compiler_errors": diags,
        "loop_counter": _bump_deployment_counter(state),
        "node_state": {"deployment": {"success": False, "phase": phase}},
        **_rotate_diag_fingerprints_delta(state, diags),
    }


def _blocked(
    state: dict[str, Any], reason: str, *, phase: str, detail: str = "",
) -> dict[str, Any]:
    """A failure no model can fix (configuration, consent, environment,
    credentials). ``blocked`` ends the run: sending it to HITL let a headless
    auto-resume recompile and "repair" a repository the harness had just
    declined to touch (it rewrote that repository's package.json)."""
    _emit_deployment_outcome(outcome="failed", reason=reason, phase=phase, detail=detail[:300])
    logger.error("[deployment_node] %s: %s", reason, detail)
    return {
        "exit_code": 1,
        "compiler_errors": [],
        "loop_counter": _bump_deployment_counter(state),
        "node_state": {"deployment": {
            "success": False, "blocked": True,
            "reason": reason, "phase": phase, "detail": detail[:2000],
        }},
    }


def _skipped(reason: str, *, phase: str, **extra: Any) -> dict[str, Any]:
    """Nothing to do, or the operator said no."""
    _emit_deployment_outcome(outcome="skipped", reason=reason, phase=phase)
    return {
        "compiler_errors": [],
        "node_state": {"deployment": {"skipped": True, "reason": reason, "phase": phase, **extra}},
    }


def _deploy_gate_disabled() -> bool:
    """Has the operator turned the deployment approval off for this run?

    Only the explicit flag counts. Having no terminal is not consent: without
    the flag or CI opt-in, a non-interactive deploy still fails closed.
    """
    try:
        from harness.cli import _hitl_gate_enabled

        return not _hitl_gate_enabled("deployment")
    except Exception:  # noqa: BLE001 — when unsure, ask
        return False


async def _confirm_remote_promotion(state: dict[str, Any], env_name: str, image: str) -> bool:
    """Promoting beyond this machine needs a yes for THIS deploy. The blanket
    CI / auto-approve variables do not count."""
    if state.get("confirm_promote"):
        return True
    from harness.hitl import get_channel

    channel = get_channel()
    if not channel.is_interactive():
        logger.error(
            "[deployment_node] Environment '%s' is remote and no confirmation was "
            "given. Re-run with --confirm-promote.", env_name)
        return False
    return channel.confirm(f"Promote {image} to environment '{env_name}'?", default=False)


async def _deploy_operator_files(
    state: dict[str, Any], workspace_path: str, files: list[str],
) -> dict[str, Any]:
    """A repository that brings its own compose file is run as written."""
    deploy_cfg = state.get("deployment_config", {}) or {}
    compose_file = next(
        (f for f in files if f.endswith((".yml", ".yaml"))),
        deploy_cfg.get("compose_file", "docker-compose.yml"))
    if not os.path.isfile(os.path.join(workspace_path, compose_file)):
        return _blocked(
            state, "no_compose_file", phase="operator_files",
            detail=f"{', '.join(files)} present but no compose file to run.")
    if not await _prompt_deploy_approval(
        _read_preview(workspace_path, [compose_file, *files]),
        "Run `docker compose up --build -d` on these files, as written?",
    ):
        return _skipped("user_declined_preview", phase="preview_gate")
    if state.get("clean_deploy", False):
        await teardown_containers(workspace_path, compose_file, remove_volumes=True)

    from harness import appbuild as ab
    from harness import appdeploy as ad

    rc, output = await ad.run_cmd(
        [*_compose_argv_for(workspace_path), "-f", compose_file, "up", "--build", "-d"],
        cwd=workspace_path, timeout=ab.get_config().image_build_timeout_seconds)
    if rc != 0:
        return _failure(state, [{
            "file": compose_file, "line": 0, "column": 0, "severity": "error",
            "error_code": "DEPLOYMENT_BUILD_FAILED",
            "message": f"[DEPLOYMENT FAULT]: `docker compose up --build` failed (exit={rc}).",
            "semantic_context": output[-4000:],
        }], phase="docker_build")
    health = await health_check_loop(
        workspace_path, compose_file,
        deploy_cfg.get("health_check_interval_seconds", 2.0),
        deploy_cfg.get("health_check_timeout_seconds", 30.0))
    if not health["success"]:
        return _failure(state, health.get("diagnostics", []) or [{
            "file": compose_file, "line": 0, "column": 0, "severity": "error",
            "error_code": "DEPLOYMENT_HEALTHCHECK_TIMEOUT",
            "message": "[DEPLOYMENT FAULT]: Health check failed.",
        }], phase="health_check")
    _emit_deployment_outcome(outcome="success", reason="health_check_passed", phase="health_check")
    return {
        "exit_code": 0,
        "compiler_errors": [],
        "node_state": {"deployment": {
            "success": True, "healthy": health["healthy"],
            "operations": ad.compose_command(
                workspace_path, ad.LOCAL, {}, compose_file),
        }},
    }


async def deployment_node(state: dict[str, Any]) -> dict[str, Any]:
    """Run :func:`_deploy` and record its outcome where it survives.

    ``deployment_status`` is its own state channel because later nodes replace
    ``node_state`` wholesale, which silently dropped a failed attempt. Files the
    harness wrote are reported as modified (so a git run commits them), and a
    per-deploy remote confirmation is used up.
    """
    from harness import appbuild as ab

    out = await _deploy(state)
    result = (out.get("node_state") or {}).get("deployment") or {}
    out["deployment_status"] = {
        k: result[k] for k in (
            "success", "skipped", "reason", "phase", "image", "verified_only",
            "operations") if k in result
    }
    workspace_path = str(state.get("workspace_path", "") or "")
    if result.get("success") and result.get("image"):
        from harness.screen_probe import source_hash

        # What the image was made from, for `teane test` to compare with.
        out["deployment_status"]["source"] = source_hash(workspace_path)
    if workspace_path and ab.is_harness_owned(workspace_path):
        out["modified_files"] = sorted(
            set(state.get("modified_files") or []) | set(ab.owned_files_present(workspace_path)))
    if state.get("confirm_promote"):
        out["confirm_promote"] = False
    counters = dict(out.get("loop_counter") or state.get("loop_counter") or {})
    if result.get("success") and counters.get(learned_fixes.KEY):
        from harness.graph import learn_from_gate

        learn_from_gate(state, counters, learned_fixes.DEPLOYMENT)
        out["loop_counter"] = counters
    return out


async def _deploy(state: dict[str, Any]) -> dict[str, Any]:
    """Build one image, verify it as a stack, promote it (ADR-0015).

    No model is involved. With ``dev_deployment`` false the node stops after
    verification — the final gate of a build. Application failures return
    diagnostics for repair; configuration, consent, environment and credential
    failures are ``blocked`` and end the run with the reason.
    """
    from harness import appbuild as ab
    from harness import appdeploy as ad

    deploy_cfg = state.get("deployment_config", {}) or {}
    if not deploy_cfg.get("enabled", True):
        return _skipped("disabled", phase="entry")

    workspace_path = state.get("workspace_path", os.getcwd())
    cfg = ab.get_config()
    promote = bool(state.get("dev_deployment", True))
    greenfield = state.get("flow") == "build"

    operator_files = [] if greenfield else ab.operator_owned_deploy_files(workspace_path)
    if operator_files:
        if not promote:
            return _skipped("operator_owned_files", phase="entry")
        return await _deploy_operator_files(state, workspace_path, operator_files)

    if not cfg.managed:
        why = (
            "teane writes deploy files only for the FastAPI + React stack. Add your "
            "own Dockerfile and docker-compose.yml and they are run as written."
        )
        if not promote:
            return _skipped("unsupported_stack", phase="entry", detail=why)
        return _blocked(state, "unsupported_stack", phase="entry", detail=why)

    env_name = str(state.get("deploy_environment") or ad.LOCAL) if promote else ad.LOCAL
    env = ad.environment(env_name, cfg)
    if env is None:
        return _blocked(
            state, "unknown_environment", phase="entry",
            detail=f"'{env_name}' is not declared in build.environments "
                   f"(declared: {', '.join(cfg.environments) or 'none'}).")

    # Look before writing: nothing is touched in a workspace of the wrong shape.
    shape, why = ab.detect_shape(workspace_path)
    if shape is None:
        if not promote:
            logger.warning("[deployment_node] image verification skipped: %s", why)
            return _skipped("unsupported_shape", phase="shape", detail=why)
        if greenfield:
            return _failure(state, [{
                "file": "server/app/main.py", "line": 0, "column": 0, "severity": "error",
                "error_code": "DEPLOYMENT_UNSUPPORTED_SHAPE",
                "message": f"[DEPLOYMENT FAULT] The application cannot be packaged: {why}.",
            }], phase="shape")
        return _blocked(
            state, "unsupported_shape", phase="shape",
            detail=f"{why}. Or add your own Dockerfile and docker-compose.yml.")

    # Taking over a workspace the harness did not build rewrites files in it,
    # so it needs to be asked for.
    if not (greenfield or ab.is_harness_owned(workspace_path) or state.get("adopt_build_files")):
        return _blocked(
            state, "not_harness_built", phase="shape",
            detail=(
                "This workspace was not built by teane. Deploying it would write the "
                "Dockerfile, .dockerignore, Makefile and client toolchain configs, "
                "replace the scripts in client/package.json and add to the manifests. "
                "Run `teane deploy --adopt` to allow that, or add your own "
                "Dockerfile and docker-compose.yml."
            ))
    changed = ab.sync_build_files(workspace_path, cfg)
    if changed:
        logger.info("[deployment_node] harness-owned files updated: %s", ", ".join(changed))
    shape = ab.detect_shape(workspace_path)[0] or shape

    lock_diags = await ab.ensure_locks(
        workspace_path, sandbox_config=state.get("sandbox_config"), cfg=cfg)
    if lock_diags:
        return _failure(state, lock_diags, phase="lock")

    image = ad.image_tag(workspace_path, env["platform"])
    logger.info("[deployment_node] building %s.", image)
    build_diags = await ad.build_image(workspace_path, image, platform=env["platform"], cfg=cfg)
    if build_diags:
        return _failure(state, build_diags, phase="image_build")

    evidence = ""
    if cfg.verify_image:
        verification = await ad.verify_stack(
            workspace_path, image, shape, session_id=state.get("session_id", ""), cfg=cfg)
        evidence = verification.evidence_dir
        logger.info(
            "[deployment_node] verification %s: %s (evidence: %s)",
            "passed" if verification.ok else "FAILED", verification.summary()[:400], evidence)
        if not verification.ok:
            return _failure(state, ad.verification_diagnostics(verification), phase="verification")
        from harness import screen_suite

        await screen_suite.run_at_end_of_build(state, workspace_path, image)

    blueprint = _build_hints_blueprint(shape, cfg)
    if not promote:
        _emit_deployment_outcome(outcome="success", reason="image_verified", phase="verification")
        return {
            "exit_code": 0,
            "compiler_errors": [],
            "node_state": {"deployment": {
                "success": True, "verified_only": True, "image": image,
                "evidence": evidence, "blueprint": blueprint,
            }},
        }

    if ad.is_remote(env):
        approved = await _confirm_remote_promotion(state, env_name, image)
    elif _deploy_gate_disabled():
        approved = True  # --hitl-deployment false / hitl.deployment
    else:
        approved = await _prompt_deploy_approval(
            _read_preview(
                workspace_path, ["Dockerfile"],
                {ab.COMPOSE_FILE: ad.compose_text(
                    workspace_path, shape, cfg, image=image, env_name=env_name, env=env)}),
            f"Start this stack in '{env_name}' with `docker compose up -d`?")
    if not approved:
        return _skipped("user_declined_preview", phase="preview_gate", image=image)

    promote_diags, info = await ad.promote(
        workspace_path, image, shape, env_name, env,
        clean=bool(state.get("clean_deploy", False)), cfg=cfg)
    if promote_diags:
        return _blocked(
            state, "promotion_failed", phase="promotion", detail=promote_diags[0]["message"])

    _emit_deployment_outcome(
        outcome="success", reason="promoted", phase="promotion",
        services=len(blueprint["services"]))
    messages = list(state.get("messages", []))
    messages.append({
        "role": "system",
        "content": f"[Deployment] {info['image']} running in '{env_name}': {info['status']}.",
    })
    # A deploy-only run never compiles, so this is what the CLI's exit code reads.
    return {
        "exit_code": 0,
        "compiler_errors": [],
        "messages": messages,
        "node_state": {"deployment": {
            "success": True, "healthy": list(blueprint["services"]), "image": info["image"],
            "environment": env_name, "evidence": evidence, "blueprint": blueprint,
            "operations": ad.compose_command(workspace_path, env_name, env),
        }},
    }


# ---------------------------------------------------------------------------
# Post-deploy "how to use it" hint renderer
# ---------------------------------------------------------------------------

# Image-name prefixes that map to a database / cache / search engine. Order
# matters: longest-match first so 'postgres-arm' doesn't match a generic
# 'post*' prefix. Values are (kind, cli_command_template) where the template
# uses {host} and {port} placeholders.
_DB_IMAGE_PREFIXES: tuple[tuple[str, str, str], ...] = (
    ("postgres",   "PostgreSQL",  "psql -h {host} -p {port} -U postgres"),
    ("mariadb",    "MariaDB",     "mysql -h {host} -P {port} -u root -p"),
    ("mysql",      "MySQL",       "mysql -h {host} -P {port} -u root -p"),
    ("mongo",      "MongoDB",     'mongosh "mongodb://{host}:{port}"'),
    ("redis",      "Redis",       "redis-cli -h {host} -p {port}"),
    ("memcached",  "Memcached",   "telnet {host} {port}   # or use a memcached client"),
    ("elastic",    "Elasticsearch", "curl http://{host}:{port}/_cluster/health"),
    ("opensearch", "OpenSearch",  "curl http://{host}:{port}/_cluster/health"),
    ("cassandra",  "Cassandra",   "cqlsh {host} {port}"),
    ("clickhouse", "ClickHouse",  "clickhouse-client --host {host} --port {port}"),
    ("rabbitmq",   "RabbitMQ",    "open http://{host}:{port}   # management UI"),
    ("kafka",      "Kafka",       "kafka-console-consumer --bootstrap-server {host}:{port} --topic <topic>"),
    ("minio",      "MinIO",       "open http://{host}:{port}   # console / S3-compatible API"),
    ("neo4j",      "Neo4j",       "open http://{host}:{port}   # browser console"),
)


def _classify_service_image(image: str) -> Optional[tuple[str, str]]:
    """Return ``(human_kind, cli_template)`` when *image* looks like one of
    the known data-plane images (databases, queues, search). Returns
    ``None`` for app-server images (those get rendered as a web/API URL
    instead). Match is case-insensitive against the image's leaf name."""
    if not image:
        return None
    leaf = image.split("/")[-1].split(":")[0].lower()
    for prefix, kind, tmpl in _DB_IMAGE_PREFIXES:
        if leaf.startswith(prefix):
            return kind, tmpl
    return None


def _parse_first_published_port(ports: list[Any]) -> Optional[tuple[str, str]]:
    """Pull ``(host_port, container_port)`` out of the first compose-style
    port mapping. Accepts ``"8000:8000"``, ``"127.0.0.1:8000:8000"``,
    bare ``"8000"`` (host_port == container_port), or an int. Returns
    ``None`` when the entry is malformed or empty.
    """
    if not ports:
        return None
    raw = ports[0]
    if isinstance(raw, int):
        s = str(raw)
        return s, s
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    parts = s.split(":")
    if len(parts) == 1:
        return parts[0], parts[0]
    if len(parts) == 2:
        return parts[0], parts[1]
    # "ip:host:container" form — middle is host, last is container.
    return parts[-2], parts[-1]


def render_access_hints(
    *,
    blueprint: Optional[dict[str, Any]],
    healthy: Optional[list[str]] = None,
    base_host: str = "localhost",
    compose_prefix: str = "docker compose",
) -> str:
    """Render a deterministic "your app is running, here's how to use it"
    paragraph from a deployment blueprint.

    The renderer is deterministic and token-free — it classifies each
    healthy service by image (db / cache / queue / app) and emits the
    right form of hint: a URL for web/API services, a CLI invocation
    for known data-plane images, and a constant operations footer
    (logs / stop / restart).

    Returns an empty string when there is nothing useful to render
    (blueprint missing or empty, no services with published ports).
    """
    if not isinstance(blueprint, dict):
        return ""
    services: dict[str, Any] = blueprint.get("services") or {}
    if not isinstance(services, dict) or not services:
        return ""

    healthy_set: set[str] = set(healthy or [])
    proxy_name = blueprint.get("proxy_service") or None

    # Pre-pass: does the proxy actually publish a host port? When yes,
    # backend services that also publish ports are best labelled
    # "Service" (debug URL) because users hit the proxy URL for normal
    # use. When no, every backend's published port is a primary entry,
    # so label them "Web/API". Computed up front so the per-service
    # loop order doesn't affect labelling (alphabetical iteration would
    # otherwise hit backend services BEFORE the proxy and tag them
    # wrong).
    proxy_publishes = False
    if proxy_name and isinstance(services.get(proxy_name), dict):
        _p_ports = services[proxy_name].get("ports") or []
        if isinstance(_p_ports, list):
            proxy_publishes = _parse_first_published_port(_p_ports) is not None
    backend_label = "Service" if proxy_publishes else "Web/API"

    # Iterate in a stable order so logs/tests are reproducible. Healthy
    # services are surfaced first; unhealthy / unknown statuses still
    # appear (best-effort) but after the green ones.
    ordered = sorted(
        services.items(),
        key=lambda kv: (0 if kv[0] in healthy_set else 1, kv[0]),
    )

    url_lines: list[str] = []
    cli_lines: list[str] = []

    for name, svc in ordered:
        if not isinstance(svc, dict):
            continue
        image = str(svc.get("base_image", "") or "")
        ports = svc.get("ports") or []
        port_pair = _parse_first_published_port(ports if isinstance(ports, list) else [])

        # Proxy: render once as the primary entry point if it has a
        # published port. Suppress the per-backend URL noise since users
        # hit the app via the proxy.
        if proxy_name and name == proxy_name:
            if port_pair:
                host_port, _container = port_pair
                url_lines.insert(0, f"  • App URL:       http://{base_host}:{host_port}   (via {name})")
            continue

        classified = _classify_service_image(image)
        if classified is not None and port_pair:
            kind, tmpl = classified
            host_port, _container = port_pair
            cli_lines.append(
                f"  • {kind:<14} {tmpl.format(host=base_host, port=host_port)}"
            )
            continue

        if port_pair:
            host_port, _container = port_pair
            url_lines.append(
                f"  • {backend_label:<14} http://{base_host}:{host_port}   ({name})"
            )

    if not url_lines and not cli_lines:
        return ""

    out: list[str] = []
    border = "─" * 64
    out.append(border)
    out.append(" Your app is running. Here's how to use it:")
    out.append("")
    out.extend(url_lines)
    if cli_lines:
        if url_lines:
            out.append("")
        out.extend(cli_lines)
    out.append("")
    out.append(" Operations:")
    out.append(f"  • View logs:     {compose_prefix} logs -f")
    out.append(f"  • Stop stack:    {compose_prefix} down")
    out.append(f"  • Restart:       {compose_prefix} restart")
    out.append(border)
    return "\n".join(out)


def _emit_deployment_outcome(**fields: Any) -> None:
    """Single-line telemetry emit at every ``deployment_node`` terminal
    return path. Without this, a session log shows the four Phase 1-3
    lines and then jumps straight to ``route_after_compiler`` logs — no
    indication of WHY deployment_node exited (success, user-declined,
    health failure, …), forcing a forensic dive every time.

    Fail-open: telemetry must never break the deploy path. Any import or
    emit failure is swallowed.
    """
    try:
        from harness.observability import emit_event
        emit_event("deployment_outcome", **fields)
    except Exception:  # noqa: BLE001 — telemetry never blocks deploy
        pass


def _bump_deployment_counter(state: dict[str, Any]) -> dict[str, Any]:
    """Increment ``loop_counter['deployment']`` from current state.

    Why: every early-exit path in ``deployment_node`` used to hardcode
    ``{"deployment": 1}``, so the counter never grew and no cap could
    ever fire — a stuck deploy spun until budget exhaustion (session
    973ddbd2).
    """
    bumped = dict(state.get("loop_counter") or {})
    bumped["deployment"] = int(bumped.get("deployment", 0)) + 1
    return bumped


def _summarize_compose_failure(
    stdout: bytes, stderr: bytes, *, max_chars: int = 2000,
) -> str:
    """Distil ``docker compose up --build`` output into a slice the repair
    LLM can act on.

    Drops the ``variable is not set`` warnings that compose prints for
    every unset ``${KEY}`` reference — without this filter, the first KB
    of stderr is consumed by 5-10 warning lines and the slice handed to
    the LLM contains zero signal about WHY the build failed
    (session 973ddbd2). Then takes the tail so the actual error (which
    compose prints last) survives the cap.
    """
    out = stdout.decode("utf-8", errors="replace")
    err = stderr.decode("utf-8", errors="replace")
    lines = (out + "\n" + err).splitlines()
    kept = [
        ln for ln in lines
        if "variable is not set" not in ln
        and "Defaulting to a blank string" not in ln
    ]
    text = "\n".join(kept).strip()
    if len(text) <= max_chars:
        return text
    return "...\n" + text[-max_chars:]


async def teardown_containers(
    workspace_path: str,
    compose_file: str = "docker-compose.yml",
    *,
    remove_volumes: bool = False,
) -> bool:
    """Stop and remove all containers (and, when ``remove_volumes``, the
    project's named volumes) for THIS workspace's stack.

    Kill-on-timeout (§2.3) + per-workspace project name (§2.4) so
    teardown only ever touches containers/volumes belonging to THIS
    workspace — not another harness session that happens to have a
    same-basename workspace. ``remove_volumes=True`` adds ``--volumes``
    (the `teane deploy --clean` path) so a from-scratch deploy also wipes
    dev database data; without it, named volumes survive the teardown.
    """
    compose_path = os.path.join(workspace_path, compose_file)
    if not os.path.isfile(compose_path):
        return False
    cmd = [*_compose_argv_for(workspace_path), "-f", compose_path,
           "down", "--remove-orphans"]
    if remove_volumes:
        cmd.append("--volumes")
    try:
        from harness.sandbox import run_subprocess_kill_on_timeout
        rc, _stdout, _stderr, timed_out = await run_subprocess_kill_on_timeout(
            cmd,
            timeout=30.0,
            cwd=workspace_path,
        )
        return (not timed_out) and rc == 0
    except Exception:
        return False