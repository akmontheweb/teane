"""Deterministic build files for the frozen stack (ADR-0015).

The stack is fixed — FastAPI in ``server/``, Vite + React + TypeScript +
Tailwind in ``client/`` — so nothing about how such an application is built or
shipped needs a model. Everything here is a pure function of the workspace and
``config["build"]``:

* **shape** — what the workspace contains;
* **owned files** — Dockerfile, compose, ``.dockerignore``, Makefile, the
  server entrypoint and the client toolchain configs, rendered from templates,
  recorded in ``.teane/protected.json`` and refused by the patcher;
* **toolchain merge** — ``package.json`` and ``requirements.txt`` stay the
  model's (that is where it adds libraries) but the toolchain entries in them
  are the harness's;
* **locks** — a hashed ``server/requirements.lock`` and a
  ``client/package-lock.json``, regenerated only when a manifest changes.

Building and running the image lives in :mod:`harness.appdeploy`.

The model's inputs are exactly: the libraries it lists, the settings its app
declares, its source files, and ``client/tailwind.theme.js``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

MARKER = "teane:generated"
PROTECTED_MANIFEST = ".teane/protected.json"
SERVE_FILE = ".teane/serve.py"
COMPOSE_FILE = "docker-compose.yml"
CONTAINER_PORT = 8000
DATA_DIR = "/data"
TARGET_PYTHON = "3.12"

#: The harness's own test tools, pinned. The sandbox venv and the image's test
#: stage install exactly these.
TEST_TOOLS: tuple[str, ...] = (
    "pytest==9.2.0",
    "pytest-timeout==2.4.0",
    "pytest-asyncio==1.5.0",
    "pytest-mock==3.17.0",
    "hypothesis==6.170.27",
    "httpx==0.29.0",
    "freezegun==1.5.5",
    "responses==0.26.3",
    # The builder image has no system timezone database; the runtime image
    # does. Without this a timezone criterion fails in one and passes in the other.
    "tzdata==2026.6",
)

#: Toolchain packages are the harness's, at the version the templates are
#: written for: a model's different major would break the owned configs.
_TOOLCHAIN_DEV_DEPS: dict[str, str] = {
    "vite": "^5.4.11",
    "@vitejs/plugin-react": "^4.3.4",
    "typescript": "^5.7.2",
    "tailwindcss": "^3.4.15",
    "postcss": "^8.4.49",
    "autoprefixer": "^10.4.20",
    "@types/react": "^18.3.17",
    "@types/react-dom": "^18.3.5",
    "@types/node": "^20.17.0",
}
_RUNTIME_DEPS: dict[str, str] = {"react": "^18.3.1", "react-dom": "^18.3.1"}
_SCRIPTS: dict[str, str] = {
    "dev": "vite",
    "build": "tsc --noEmit -p tsconfig.build.json && vite build",
    "preview": "vite preview",
}
_SERVER_RUNTIME_DEPS: tuple[str, ...] = ("fastapi", "uvicorn")

#: Files the harness owns in a workspace it built. Listed even before they
#: exist, so a model cannot create them first.
_SERVER_OWNED: tuple[str, ...] = (
    "Dockerfile", COMPOSE_FILE, "docker-compose.yaml", "compose.yaml",
    ".dockerignore", "Makefile", SERVE_FILE, "server/requirements.lock",
)
_CLIENT_OWNED: tuple[str, ...] = (
    "client/vite.config.ts", "client/vite.config.js", "client/tsconfig.json",
    "client/tsconfig.build.json",
    "client/tailwind.config.js", "client/tailwind.config.ts",
    "client/postcss.config.js", "client/postcss.config.cjs",
    "client/package-lock.json",
)
OWNED_PATHS: tuple[str, ...] = _SERVER_OWNED + _CLIENT_OWNED

_PG_RE = re.compile(r"^(psycopg|psycopg2|psycopg2-binary|asyncpg)\b", re.I | re.M)
_REDIS_RE = re.compile(r"^redis\b", re.I | re.M)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class BuildConfig:
    """``config["build"]``. Image references carry digests: changing one is a
    reviewed edit, never something that happens on its own."""

    python_image: str = (
        "python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016")
    node_image: str = (
        "node:20-alpine@sha256:fb4cd12c85ee03686f6af5362a0b0d56d50c58a04632e6c0fb8363f609372293")
    postgres_image: str = (
        "postgres:16-alpine@sha256:f2f98726820d0342055351c6e9d36e705f5bfffb3dd53ff556325114b08afb6d")
    redis_image: str = (
        "redis:7-alpine@sha256:7f7d30b7fdd09467bac58198a1f166dd69789d348d4fe859cccb20e0cf287fbe")
    lock_dependencies: bool = True
    #: Lay down, build and start an empty application before a new build's
    #: first code (:mod:`harness.app_shell`).
    app_shell: bool = True
    run_tests_in_image: bool = True
    verify_image: bool = True
    image_build_timeout_seconds: int = 900
    verify_timeout_seconds: int = 180
    lock_timeout_seconds: int = 600
    #: False for a Java backend: these templates are for the Python stack only.
    managed: bool = True
    host_port: int = 8000
    #: Host address the app's port is published on. This machine only, unless
    #: an environment runs on a remote Docker host.
    bind_address: str = "127.0.0.1"
    environments: dict[str, dict[str, str]] = dataclasses.field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Optional[dict[str, Any]]) -> "BuildConfig":
        raw = raw or {}
        d = cls()

        def _s(key: str) -> str:
            v = raw.get(key)
            return v.strip() if isinstance(v, str) and v.strip() else getattr(d, key)

        def _i(key: str, lo: int, hi: int) -> int:
            try:
                v = int(raw.get(key, getattr(d, key)))
            except (TypeError, ValueError):
                v = getattr(d, key)
            return min(max(v, lo), hi)

        envs: dict[str, dict[str, str]] = {}
        for name, spec in (raw.get("environments") or {}).items():
            if isinstance(spec, dict) and not str(name).startswith("_"):
                envs[str(name)] = {
                    k: str(spec.get(k) or "")
                    for k in ("platform", "registry", "docker_context", "env_file")
                }
        return cls(
            python_image=_s("python_image"), node_image=_s("node_image"),
            postgres_image=_s("postgres_image"), redis_image=_s("redis_image"),
            lock_dependencies=bool(raw.get("lock_dependencies", d.lock_dependencies)),
            app_shell=bool(raw.get("app_shell", d.app_shell)),
            run_tests_in_image=bool(raw.get("run_tests_in_image", d.run_tests_in_image)),
            verify_image=bool(raw.get("verify_image", d.verify_image)),
            image_build_timeout_seconds=_i("image_build_timeout_seconds", 60, 7200),
            verify_timeout_seconds=_i("verify_timeout_seconds", 10, 3600),
            lock_timeout_seconds=_i("lock_timeout_seconds", 30, 3600),
            host_port=_i("host_port", 1, 65535),
            bind_address=_s("bind_address"),
            environments=envs,
        )


_config = BuildConfig()


def configure(raw: Optional[dict[str, Any]]) -> BuildConfig:
    global _config
    _config = BuildConfig.from_dict(raw)
    return _config


def get_config() -> BuildConfig:
    return _config


# ---------------------------------------------------------------------------
# Shape
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class AppShape:
    entrypoint_module: str     # "server.app.main"
    entrypoint_symbol: str     # "create_app" or "app"
    is_factory: bool
    has_client: bool
    has_tests: bool
    services: tuple[str, ...]  # backing services: "postgres", "redis"


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def detect_shape(workspace: str) -> tuple[Optional[AppShape], str]:
    """``(shape, "")`` for the supported layout, else ``(None, why)``."""
    main = _read(os.path.join(workspace, "server", "app", "main.py"))
    if not main:
        return None, "no server/app/main.py (the supported shape is server/ + client/)"
    if re.search(r"^(?:async )?def create_app\s*\(", main, re.M):
        symbol, factory = "create_app", True
    elif re.search(r"^app\s*(?::[^=]+)?=\s*FastAPI\(", main, re.M):
        symbol, factory = "app", False
    else:
        return None, "server/app/main.py defines neither create_app() nor app = FastAPI()"
    req = _read(os.path.join(workspace, "server", "requirements.txt"))
    if not req:
        return None, "no server/requirements.txt"
    services: list[str] = []
    if _PG_RE.search(req):
        services.append("postgres")
    if _REDIS_RE.search(req):
        services.append("redis")
    has_tests = any(
        os.path.isdir(os.path.join(workspace, d)) for d in ("tests", os.path.join("server", "tests")))
    return AppShape(
        "server.app.main", symbol, factory,
        os.path.isfile(os.path.join(workspace, "client", "package.json")),
        has_tests, tuple(services),
    ), ""


# ---------------------------------------------------------------------------
# Ownership
# ---------------------------------------------------------------------------

def protect(workspace: str) -> None:
    """Record the harness-owned paths; the patcher refuses edits to them."""
    path = os.path.join(workspace, PROTECTED_MANIFEST)
    body = json.dumps({"owner": "teane", "paths": sorted(OWNED_PATHS)}, indent=2) + "\n"
    if _read(path) != body:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(body)


def protected_paths(workspace: str) -> frozenset[str]:
    try:
        data = json.loads(_read(os.path.join(workspace, PROTECTED_MANIFEST)) or "{}")
        return frozenset(str(p) for p in data.get("paths", []))
    except (ValueError, AttributeError):
        return frozenset()


def is_harness_owned(workspace: str) -> bool:
    return bool(protected_paths(workspace))


def manages(workspace: str, flow: str) -> bool:
    """Does the harness own this workspace's build files? Yes for a new Python
    build, and for any workspace it already owns. Never for a brownfield
    repository it did not build, or a Java backend."""
    if not _config.managed:
        return False
    return flow == "build" or is_harness_owned(workspace)


def operator_owned_deploy_files(workspace: str) -> list[str]:
    """A Dockerfile / compose file a human (or another tool) wrote, in a
    workspace the harness did not build. Deploy uses those as they are."""
    if is_harness_owned(workspace):
        return []
    out = []
    for rel in ("Dockerfile", COMPOSE_FILE, "docker-compose.yaml", "compose.yaml"):
        text = _read(os.path.join(workspace, rel))
        if text and MARKER not in text:
            out.append(rel)
    return out


def owned_files_present(workspace: str) -> list[str]:
    """Files the harness writes that exist, for commit lists."""
    candidates = (*OWNED_PATHS, PROTECTED_MANIFEST, _NODE_LOCK_STAMP,
                  "server/requirements.txt", "client/package.json", "client/tailwind.theme.js")
    return [p for p in candidates if os.path.isfile(os.path.join(workspace, p))]


def refusal_for(workspace: str, rel_path: str) -> str:
    """Why a model may not edit ``rel_path``; ``""`` when it may."""
    norm = os.path.normpath(rel_path).replace(os.sep, "/")
    if os.path.isabs(rel_path):
        norm = os.path.relpath(rel_path, workspace).replace(os.sep, "/")
    owned = protected_paths(workspace)
    # Compared without regard to case: on a case-insensitive file system
    # (macOS, Windows) `makefile` is the owned `Makefile`.
    folded = {p.casefold() for p in owned} | {PROTECTED_MANIFEST.casefold()}
    if not owned or norm.casefold() not in folded:
        return ""
    hint = "Declare libraries in server/requirements.txt or client/package.json."
    if "tailwind" in norm:
        hint = "Put theme extensions in client/tailwind.theme.js."
    return (
        f"{norm} is generated and owned by the build harness and cannot be "
        f"edited. {hint}"
    )


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

def _hdr(comment: str) -> str:
    return f"{comment} {MARKER} — owned by the harness (ADR-0015); edits are overwritten.\n"


def render_dockerfile(shape: AppShape, cfg: BuildConfig) -> str:
    out = [_hdr("#"), f"FROM {cfg.python_image} AS server-deps\n",
           "WORKDIR /app\n",
           "RUN python -m venv /opt/venv\n",
           "COPY server/requirements.lock server/requirements.lock\n",
           "RUN /opt/venv/bin/pip install --no-cache-dir --require-hashes -r server/requirements.lock\n"]
    if shape.has_client:
        out += ["\n", f"FROM {cfg.node_image} AS client-build\n",
                "WORKDIR /app/client\n",
                "COPY client/package.json client/package-lock.json ./\n",
                "RUN npm ci --no-audit --no-fund\n",
                "COPY client/ ./\n",
                "RUN npm run build\n"]
    out += ["\n", "FROM server-deps AS test\n", "COPY . .\n",
            "RUN /opt/venv/bin/pip install --no-cache-dir " + " ".join(TEST_TOOLS) + "\n"]
    if shape.has_tests:
        out.append(
            "RUN PYTHONPATH=/app /opt/venv/bin/python -m pytest -q -p no:cacheprovider\n")
    out += ["\n", f"FROM {cfg.python_image} AS runtime\n",
            "WORKDIR /app\n",
            "RUN useradd --system --uid 10001 --create-home app && mkdir -p /data && chown app /data\n",
            "COPY --from=server-deps /opt/venv /opt/venv\n",
            "COPY server/ server/\n",
            "COPY .teane/serve.py .teane/serve.py\n"]
    if shape.has_client:
        out.append("COPY --from=client-build /app/client/dist client/dist\n")
    out += [
        "ENV PATH=/opt/venv/bin:$PATH PYTHONPATH=/app PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1\n",
        "USER app\n",
        f"EXPOSE {CONTAINER_PORT}\n",
        "HEALTHCHECK --interval=5s --timeout=3s --retries=12 CMD python -c "
        f"\"import socket; socket.create_connection(('127.0.0.1', {CONTAINER_PORT}), 2).close()\"\n",
        f"CMD [\"uvicorn\", \"serve:app\", \"--app-dir\", \"/app/.teane\", \"--host\", \"0.0.0.0\", \"--port\", \"{CONTAINER_PORT}\"]\n",
    ]
    return "".join(out)


def render_serve(shape: AppShape) -> str:
    """The process entrypoint: the app, its built SPA, and request-id logging."""
    build = "app = _factory()\n" if shape.is_factory else "app = _factory\n"
    return _hdr("#") + f'''"""Serve the application: API, built frontend, structured request logs."""

import json
import logging
import sys
import time
import traceback
import uuid
from pathlib import Path

from starlette.exceptions import HTTPException
from starlette.staticfiles import StaticFiles

from {shape.entrypoint_module} import {shape.entrypoint_symbol} as _factory

{build}
_log = logging.getLogger("teane.access")
_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(logging.Formatter("%(message)s"))
_log.addHandler(_handler)
_log.setLevel(logging.INFO)
_log.propagate = False


@app.middleware("http")
async def _access_log(request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    started = time.monotonic()
    record = {{"request_id": request_id, "method": request.method, "path": request.url.path}}
    try:
        response = await call_next(request)
    except Exception:
        record.update(level="ERROR", status=500, traceback=traceback.format_exc())
        _log.error(json.dumps(record))
        raise
    record.update(
        level="ERROR" if response.status_code >= 500 else "INFO",
        status=response.status_code,
        ms=round((time.monotonic() - started) * 1000, 1),
    )
    _log.info(json.dumps(record))
    response.headers["x-request-id"] = request_id
    return response


_DIST = Path(__file__).resolve().parent.parent / "client" / "dist"


class _SinglePageApp(StaticFiles):
    async def get_response(self, path, scope):
        try:
            return await super().get_response(path, scope)
        except HTTPException as exc:
            if exc.status_code != 404 or path == "api" or path.startswith("api/"):
                raise
            return await super().get_response("index.html", scope)


if _DIST.is_dir():
    # Mounted last, so every route the application declares takes precedence.
    app.mount("/", _SinglePageApp(directory=str(_DIST), html=True), name="spa")
'''


def render_dockerignore() -> str:
    return _hdr("#") + "\n".join([
        ".git", ".env", ".env.*", "**/node_modules", "**/dist", "**/__pycache__",
        "**/*.pyc", "**/*.db", "**/*.sqlite*", ".venv", "venv", ".pytest_cache",
        ".mypy_cache", ".ruff_cache", "coverage", "**/coverage", "docs", "product_spec",
    ]) + "\n"


def render_makefile(shape: AppShape) -> str:
    lines = [
        _hdr("#").rstrip("\n"),
        ".PHONY: build test image up down",
        "",
        "build:",
        "\tpip install --require-hashes -r server/requirements.lock",
    ]
    if shape.has_client:
        lines.append("\tcd client && npm ci && npm run build")
    lines += [
        "", "test:", "\tpython -m pytest -q", "",
        "image:", "\tdocker build --target runtime -t app .", "",
        "up:", "\tdocker compose up -d", "",
        "down:", "\tdocker compose down", "",
    ]
    return "\n".join(lines)


def _postgres_driver(requirements: str) -> str:
    names = {m.group(1).lower() for m in _PG_RE.finditer(requirements)}
    if "asyncpg" in names:
        return "asyncpg"
    return "psycopg" if "psycopg" in names else "psycopg2"


def _database_env(workspace: str, shape: AppShape) -> tuple[str, str]:
    """``(env_var, value)`` that points the app's database at durable storage."""
    from harness import acceptance_gen as ag

    found = ag.discover_db_override(workspace)
    if found is None:
        return "", ""
    if "postgres" in shape.services and found.kind == ag.DB_VALUE_URL:
        driver = _postgres_driver(_read(os.path.join(workspace, "server", "requirements.txt")))
        return found.env_var, f"postgresql+{driver}://app:${{POSTGRES_PASSWORD}}@postgres:5432/app"
    if found.kind == ag.DB_VALUE_URL:
        return found.env_var, f"sqlite:///{DATA_DIR}/app.db"
    return found.env_var, f"{DATA_DIR}/app.db"


def secret_env_vars(workspace: str, shape: AppShape) -> list[str]:
    """Settings the harness generates a random value for in a new ``.env``."""
    from harness import acceptance_gen as ag

    out: list[str] = []
    auth = ag.discover_auth_contract(workspace)
    if auth is not None:
        out.append(auth.env_var)
    if "postgres" in shape.services:
        out.append("POSTGRES_PASSWORD")
    return out


def render_compose(
    workspace: str, shape: AppShape, cfg: BuildConfig, *, image: str,
    host_port: Optional[str] = None, env_file: str = ".env",
    project: str = "", bind: str = "",
) -> str:
    """Compose for one verified image. Names an image — it never builds — and
    mounts only named volumes: no source file can shadow what was tested."""
    port = host_port if host_port is not None else (
        f"{bind}:{cfg.host_port}" if bind else str(cfg.host_port))
    db_var, db_value = _database_env(workspace, shape)
    lines = [
        _hdr("#").rstrip("\n"),
        # Names the project, so plain `docker compose logs` in the workspace
        # reaches the stack that was started with `-p`.
        *([f"name: {project}"] if project else []),
        "services:",
        "  app:",
        f"    image: {image}",
        "    restart: unless-stopped",
        "    ports:",
        f'      - "{port}:{CONTAINER_PORT}"',
    ]
    if env_file:
        lines += ["    env_file:", f"      - path: {env_file}", "        required: false"]
    if db_var:
        lines += ["    environment:", f'      {db_var}: "{db_value}"']
    lines += ["    volumes:", f"      - app-data:{DATA_DIR}"]
    if shape.services:
        lines.append("    depends_on:")
        for svc in shape.services:
            lines += [f"      {svc}:", "        condition: service_healthy"]
    if "postgres" in shape.services:
        lines += [
            "  postgres:",
            f"    image: {cfg.postgres_image}",
            "    restart: unless-stopped",
            "    environment:",
            "      POSTGRES_USER: app",
            "      POSTGRES_DB: app",
            "      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}",
            "    volumes:",
            "      - postgres-data:/var/lib/postgresql/data",
            "    healthcheck:",
            '      test: ["CMD-SHELL", "pg_isready -U app"]',
            "      interval: 5s", "      timeout: 3s", "      retries: 12",
        ]
    if "redis" in shape.services:
        lines += [
            "  redis:",
            f"    image: {cfg.redis_image}",
            "    restart: unless-stopped",
            "    healthcheck:",
            '      test: ["CMD", "redis-cli", "ping"]',
            "      interval: 5s", "      timeout: 3s", "      retries: 12",
        ]
    lines += ["volumes:", "  app-data:"]
    if "postgres" in shape.services:
        lines.append("  postgres-data:")
    return "\n".join(lines) + "\n"


def render_vite_config(*, vitest: bool, setup_file: str) -> str:
    test = ""
    ref = ""
    if vitest:
        ref = '/// <reference types="vitest" />\n'
        setup = f"\n    setupFiles: ['{setup_file}']," if setup_file else ""
        test = f"""
  test: {{
    environment: 'jsdom',
    globals: true,{setup}
  }},"""
    return _hdr("//") + ref + f"""import {{ fileURLToPath, URL }} from 'node:url'
import {{ defineConfig }} from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({{
  plugins: [react()],
  resolve: {{ alias: {{ '@': fileURLToPath(new URL('./src', import.meta.url)) }} }},
  server: {{ port: 3000, proxy: {{ '/api': 'http://127.0.0.1:{CONTAINER_PORT}' }} }},{test}
}})
"""


def render_tsconfig(*, test_types: tuple[str, ...] = ()) -> str:
    options: dict[str, Any] = {
        "target": "ES2022", "useDefineForClassFields": True,
        "lib": ["ES2022", "DOM", "DOM.Iterable"], "module": "ESNext",
        "moduleResolution": "bundler", "jsx": "react-jsx", "strict": True,
        "noEmit": True, "skipLibCheck": True, "isolatedModules": True,
        "resolveJsonModule": True, "allowImportingTsExtensions": True,
        "noFallthroughCasesInSwitch": True, "baseUrl": ".",
        "paths": {"@/*": ["src/*"]},
    }
    options["types"] = ["vite/client", *test_types]
    return _hdr("//") + json.dumps({"compilerOptions": options, "include": ["src"]}, indent=2) + "\n"


def render_tsconfig_build() -> str:
    """What the BUILD type-checks: the application, not its tests, so a test
    runner's globals can never fail the build of a working app."""
    return _hdr("//") + json.dumps({
        "extends": "./tsconfig.json",
        "exclude": [
            "src/**/*.test.*", "src/**/*.spec.*", "src/**/__tests__/**",
            "src/test-setup.ts", "src/setupTests.ts", "src/test/**",
        ],
    }, indent=2) + "\n"


def _test_types(dev_deps: dict[str, Any]) -> tuple[str, ...]:
    """Type packages for the runner the project declares — only installed ones."""
    out: list[str] = []
    if "vitest" in dev_deps:
        out.append("vitest/globals")
    if "@types/jest" in dev_deps:
        out.append("jest")
    if "@testing-library/jest-dom" in dev_deps:
        out.append("@testing-library/jest-dom")
    return tuple(out)


def render_tailwind_config() -> str:
    return _hdr("//") + """import theme from './tailwind.theme.js'

/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: { extend: theme },
  plugins: [],
}
"""


def render_postcss_config() -> str:
    return _hdr("//") + "export default {\n  plugins: { tailwindcss: {}, autoprefixer: {} },\n}\n"


# ---------------------------------------------------------------------------
# Manifests the model writes, with harness-owned entries
# ---------------------------------------------------------------------------

def merge_package_json(text: str) -> Optional[str]:
    """``package.json`` with the toolchain, runtime and scripts the owned
    configs need. Everything else the model declared is kept. ``None`` when the
    file is not a JSON object — left for the build to report."""
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None

    def _section(key: str) -> dict[str, str]:
        value = data.get(key)
        return dict(value) if isinstance(value, dict) else {}

    deps, dev, scripts = _section("dependencies"), _section("devDependencies"), _section("scripts")
    for name in _TOOLCHAIN_DEV_DEPS:
        deps.pop(name, None)
    dev.update(_TOOLCHAIN_DEV_DEPS)
    for name, version in _RUNTIME_DEPS.items():
        dev.pop(name, None)
        deps.setdefault(name, version)
    if "vitest" in dev:
        dev.setdefault("jsdom", "^25.0.1")
    scripts.update(_SCRIPTS)
    data.update(type="module", scripts=scripts, dependencies=deps, devDependencies=dev)
    data.setdefault("private", True)
    return json.dumps(data, indent=2) + "\n"


def merge_requirements(text: str) -> str:
    """Ensure what the entrypoint itself imports and runs is declared."""
    declared = {
        re.split(r"[\[<>=!~; ]", ln.strip(), maxsplit=1)[0].lower()
        for ln in text.splitlines() if ln.strip() and not ln.strip().startswith(("#", "-"))
    }
    missing = [d for d in _SERVER_RUNTIME_DEPS if d not in declared]
    if not missing:
        return text
    return (text if text.endswith("\n") or not text else text + "\n") + "\n".join(missing) + "\n"


# ---------------------------------------------------------------------------
# The client's entry files. Boilerplate no story owns, so no story wrote them
# and the first frontend build failed on a missing ``index.html``. Seeded when
# absent and then the application's own: not protected, free to extend.
# ``App.tsx`` is deliberately NOT seeded here — it is where the pages are
# mounted, and a placeholder would let a frontend that shows nothing build
# green. :mod:`harness.app_shell` writes one for a new application and tracks
# it as unwritten, so that cannot happen.
# ---------------------------------------------------------------------------

APP_ROOT_FILE = "client/src/App.tsx"
ENTRY_FILES = ("client/index.html", "client/src/main.tsx", "client/src/index.css")
_MAIN_CANDIDATES = ("src/main.tsx", "src/main.jsx", "src/main.ts", "src/index.tsx")
_ENTRY_SCRIPT_RE = re.compile(r"""<script[^>]*\bsrc=["'](?:\./|/)?(src/[^"'?#]+)["']""")
_CSS_IMPORT_RE = re.compile(r"""^\s*import\s+["']\./index\.css["']""", re.M)

_INDEX_HTML = """<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>App</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/{entry}"></script>
  </body>
</html>
"""

_MAIN_TSX = """import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import './index.css'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
"""

_INDEX_CSS = "@tailwind base;\n@tailwind components;\n@tailwind utilities;\n"


def _seed_client_entry(workspace: str, changed: list[str]) -> None:
    client = os.path.join(workspace, "client")
    html, main, css = (os.path.join(workspace, p) for p in ENTRY_FILES)
    if not os.path.isfile(html):
        entry = next(
            (c for c in _MAIN_CANDIDATES if os.path.isfile(os.path.join(client, c))),
            "src/main.tsx")
        _write(workspace, ENTRY_FILES[0], _INDEX_HTML.format(entry=entry), changed)
    script = _ENTRY_SCRIPT_RE.search(_read(html))
    if script and script.group(1) == "src/main.tsx" and not os.path.isfile(main):
        _write(workspace, ENTRY_FILES[1], _MAIN_TSX, changed)
    if _CSS_IMPORT_RE.search(_read(main)) and not os.path.isfile(css):
        _write(workspace, ENTRY_FILES[2], _INDEX_CSS, changed)


def entry_files_present(workspace: str) -> list[str]:
    return [p for p in ENTRY_FILES if os.path.isfile(os.path.join(workspace, p))]


# ---------------------------------------------------------------------------
# Sync
# ---------------------------------------------------------------------------

def _write(workspace: str, rel: str, body: str, changed: list[str]) -> None:
    path = os.path.join(workspace, rel)
    if _read(path) == body and os.path.isfile(path):
        return
    os.makedirs(os.path.dirname(path) or workspace, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body)
    changed.append(rel)


def _remove(workspace: str, rel: str, changed: list[str]) -> None:
    path = os.path.join(workspace, rel)
    if os.path.isfile(path):
        os.remove(path)
        changed.append(rel)


def sync_client_files(workspace: str) -> list[str]:
    """Write the owned client toolchain and any missing entry file. A no-op
    without ``client/package.json``."""
    changed: list[str] = []
    manifest = os.path.join(workspace, "client", "package.json")
    if not os.path.isfile(manifest):
        return changed
    merged = merge_package_json(_read(manifest))
    if merged is None:
        return changed
    _write(workspace, "client/package.json", merged, changed)
    dev_deps = json.loads(merged).get("devDependencies", {})
    vitest = "vitest" in dev_deps
    setup = ""
    for cand in ("src/test-setup.ts", "src/setupTests.ts", "src/test/setup.ts"):
        if os.path.isfile(os.path.join(workspace, "client", cand)):
            setup = f"./{cand}"
            break
    # A second config of another flavour would win or conflict.
    for stale in ("client/vite.config.js", "client/tailwind.config.ts", "client/postcss.config.cjs"):
        _remove(workspace, stale, changed)
    _write(workspace, "client/vite.config.ts", render_vite_config(vitest=vitest, setup_file=setup), changed)
    _write(workspace, "client/tsconfig.json",
           render_tsconfig(test_types=_test_types(dev_deps)), changed)
    _write(workspace, "client/tsconfig.build.json", render_tsconfig_build(), changed)
    _write(workspace, "client/tailwind.config.js", render_tailwind_config(), changed)
    _write(workspace, "client/postcss.config.js", render_postcss_config(), changed)
    if not os.path.isfile(os.path.join(workspace, "client", "tailwind.theme.js")):
        _write(workspace, "client/tailwind.theme.js", "export default {}\n", changed)
    _seed_client_entry(workspace, changed)
    return changed


def sync_build_files(workspace: str, cfg: Optional[BuildConfig] = None) -> list[str]:
    """Bring every harness-owned file up to date. Returns what changed.

    Only for a workspace the harness builds (greenfield) or already owns; the
    caller decides that. Parts whose inputs do not exist yet are skipped.
    """
    cfg = cfg or _config
    protect(workspace)
    changed = sync_client_files(workspace)
    req = os.path.join(workspace, "server", "requirements.txt")
    if os.path.isfile(req):
        _write(workspace, "server/requirements.txt", merge_requirements(_read(req)), changed)
    shape, _why = detect_shape(workspace)
    if shape is None:
        return changed
    _write(workspace, SERVE_FILE, render_serve(shape), changed)
    _write(workspace, "Dockerfile", render_dockerfile(shape, cfg), changed)
    _write(workspace, ".dockerignore", render_dockerignore(), changed)
    _write(workspace, "Makefile", render_makefile(shape), changed)
    for stale in ("docker-compose.yaml", "compose.yaml"):
        _remove(workspace, stale, changed)
    return changed


# ---------------------------------------------------------------------------
# Locks
# ---------------------------------------------------------------------------

_PY_LOCK_HEADER = "# teane:source-sha256="
_NODE_LOCK_STAMP = ".teane/client-lock.sha256"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def python_lock_is_fresh(workspace: str) -> bool:
    req = _read(os.path.join(workspace, "server", "requirements.txt"))
    lock = _read(os.path.join(workspace, "server", "requirements.lock"))
    return bool(req and lock) and lock.startswith(_PY_LOCK_HEADER + _sha(req) + "\n")


def node_lock_is_fresh(workspace: str) -> bool:
    manifest = _read(os.path.join(workspace, "client", "package.json"))
    return (
        bool(manifest)
        and os.path.isfile(os.path.join(workspace, "client", "package-lock.json"))
        and _read(os.path.join(workspace, _NODE_LOCK_STAMP)).strip() == _sha(manifest)
    )


def python_lock_command() -> str:
    return (
        "uv pip compile --quiet --universal --generate-hashes "
        f"--python-version {TARGET_PYTHON} --no-header "
        "--output-file server/requirements.lock server/requirements.txt"
    )


def node_lock_command() -> str:
    return "cd client && npm install --package-lock-only --no-audit --no-fund"


def stamp_python_lock(workspace: str) -> None:
    path = os.path.join(workspace, "server", "requirements.lock")
    body = _read(path)
    if body.startswith(_PY_LOCK_HEADER):
        body = body.split("\n", 1)[1] if "\n" in body else ""
    req = _read(os.path.join(workspace, "server", "requirements.txt"))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"{_PY_LOCK_HEADER}{_sha(req)}\n{body}")


def stamp_node_lock(workspace: str) -> None:
    path = os.path.join(workspace, _NODE_LOCK_STAMP)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(_sha(_read(os.path.join(workspace, "client", "package.json"))) + "\n")


async def ensure_locks(
    workspace: str, *, sandbox_config: Optional[dict[str, Any]] = None,
    cfg: Optional[BuildConfig] = None,
) -> list[dict[str, Any]]:
    """Regenerate each lock whose manifest changed. Returns repair diagnostics
    for a manifest that cannot be resolved (a registry outage is raised as
    infrastructure by the sandbox, not returned)."""
    from harness.sandbox import SandboxExecutor

    cfg = cfg or _config
    if not cfg.lock_dependencies:
        return []
    jobs: list[tuple[str, str, Any]] = []
    if os.path.isfile(os.path.join(workspace, "server", "requirements.txt")) \
            and not python_lock_is_fresh(workspace):
        jobs.append(("server/requirements.txt", python_lock_command(), stamp_python_lock))
    if os.path.isfile(os.path.join(workspace, "client", "package.json")) \
            and not node_lock_is_fresh(workspace):
        jobs.append(("client/package.json", node_lock_command(), stamp_node_lock))
    out: list[dict[str, Any]] = []
    sb = dict(sandbox_config or {})
    sb["timeout_seconds"] = cfg.lock_timeout_seconds
    for manifest, command, stamp in jobs:
        logger.info("[appbuild] locking %s.", manifest)
        run = await SandboxExecutor(
            workspace_path=workspace, allow_network=True, sandbox_config=sb,
        ).run(command)
        if run.exit_code == 0:
            stamp(workspace)
            continue
        tail = (getattr(run, "full_output", "") or run.raw_output or "").strip()[-2000:]
        out.append({
            "file": manifest, "line": 0, "column": 0, "severity": "error",
            "error_code": "DEPENDENCY_LOCK_FAILED",
            "message": (
                f"The dependencies in {manifest} could not be resolved into a lock "
                f"file{' (timed out)' if run.timed_out else ''}. Correct the entries "
                f"there.\n---\n{tail}\n---"
            ),
            "semantic_context": "", "missing_symbol": "", "build_command": command,
        })
    return out
