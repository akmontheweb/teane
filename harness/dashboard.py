"""``teane web`` — read-only web UI (#14).

Surfaces the data the harness already emits: session history (from
``~/.harness/logs/*.jsonl``), cost burn-down (the same events),
scheduled-job state (from ``harness/schedule.py``'s SQLite store),
repo-index status (from ``harness/repo_index.py``'s SQLite store), and
the per-repo memory files (from ``harness/repo_memory.py``).

Design choices
==============
- **Stdlib HTTP server** (``http.server.ThreadingHTTPServer``) — keeps
  the dependency budget at zero. The dashboard is single-user and
  low-traffic; a threaded sync server is plenty.
- **Localhost-only by default** (``dashboard.host: 127.0.0.1``) so
  accidental public exposure isn't possible without an explicit
  config change.
- **Optional bearer-token auth** wired from day one for operators
  who flip the bind address. Tokens are constant-time-compared via
  :func:`hmac.compare_digest`. Never logged. When
  ``dashboard.token_env`` is set but the named env var is empty, the
  server refuses to start — fail-closed.
- **Chart.js via CDN** (one ``<script>`` tag, no build step). Air-
  gapped operators drop a local ``chart.js`` into
  ``~/.harness/dashboard_static/`` and point ``dashboard.static_dir``
  at it — the handler prefers any matching local file over the CDN.
- **Read-only** — no buttons that mutate state in v1. Killing /
  retrying sessions is a follow-up; it would need careful design of
  the auth + audit story.
"""

from __future__ import annotations

import hmac
import html
import http.server
import json
import logging
import math
import os
import re
import socketserver
import tempfile
import threading
import urllib.parse

from harness import _platform
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger(__name__)


_DEFAULT_PORT = 8729
_DEFAULT_LOG_DIR = "~/.harness/logs"
_DEFAULT_METRICS_DIR = "~/.harness/metrics"
_DEFAULT_MEMORY_DIR = "~/.harness/memory"
_DEFAULT_INDEX_DIR = "~/.harness/repo_index"
_DEFAULT_SCHEDULE_DB = "~/.harness/schedule.db"
_DEFAULT_STATIC_DIR = "~/.harness/dashboard_static"

# Carbon Design System assets. v10 is the last vanilla (non-React) line —
# v11 is React-only and would break this SSR layout. The pin is deliberate;
# air-gapped operators can point dashboard.carbon_css_url at their own
# mirror via the same static_dir + config knob pattern Chart.js uses.
_DEFAULT_CARBON_CSS_URL = "https://unpkg.com/carbon-components@10.58.12/css/carbon-components.min.css"
_DEFAULT_CARBON_JS_URL = "https://unpkg.com/carbon-components@10.58.12/scripts/carbon-components.min.js"
_DEFAULT_DOCS_DIR = ""  # empty → resolve to <repo_root>/docs at request time

# Cap on the size of prompts accepted by the /run/now and /run/resume web
# handlers. ~50 KB is roughly two long pages — enough for any realistic
# product-requirement paste, small enough that no single submission can
# DoS the spawn loop. Operators with legitimately larger inputs should
# upload a spec file instead of pasting.
_RUN_PROMPT_MAX_CHARS = 50_000


# ---------------------------------------------------------------------------
# 1. Config
# ---------------------------------------------------------------------------

@dataclass
class DashboardConfig:
    """All knobs operators can tune from config.json."""

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = _DEFAULT_PORT
    token_env: str = ""            # env var holding the bearer token; empty = no auth
    log_dir: str = _DEFAULT_LOG_DIR
    metrics_dir: str = _DEFAULT_METRICS_DIR
    memory_dir: str = _DEFAULT_MEMORY_DIR
    repo_index_dir: str = _DEFAULT_INDEX_DIR
    schedule_db: str = _DEFAULT_SCHEDULE_DB
    static_dir: str = _DEFAULT_STATIC_DIR
    chart_js_url: str = "https://cdn.jsdelivr.net/npm/chart.js"
    sessions_max: int = 200        # don't enumerate forever
    # Tier B/C knobs. Writes-on is the DEFAULT — `teane web` ships
    # the full UI without ceremony. Operators who need a read-only
    # deployment can flip ``dashboard.writes_enabled: false`` in
    # config.json; that gate still rejects POSTs and renders the
    # informational "writes are disabled" panels on /run + /config-ui.
    writes_enabled: bool = True
    csrf_token_env: str = ""       # CSRF token env var; auto-generated when empty + writes_enabled
    hitl_webhook_secret: str = ""  # shared secret the harness POSTs with
    hitl_webhook_timeout_seconds: float = 600.0  # max seconds the webhook handler blocks waiting for an operator answer
    audit_log_retention_days: int = 90  # web.db audit_log rows older than this are pruned at server start; 0 disables
    web_db_path: str = "~/.harness/web.db"
    config_path: str = ""          # canonical config.json path; empty → use discover_config
    carbon_css_url: str = _DEFAULT_CARBON_CSS_URL
    carbon_js_url: str = _DEFAULT_CARBON_JS_URL
    docs_dir: str = _DEFAULT_DOCS_DIR  # empty → <repo_root>/docs at request time
    # Default-secure gate (audit §3.10). When False (the default) the
    # dashboard refuses to bind on a non-loopback host without
    # ``token_env`` set. Operators who want an unauthenticated public
    # dashboard must explicitly flip this true.
    allow_unauthenticated_bind: bool = False
    # Host names (without port) a request may carry in its Host header
    # when no bearer token is configured, in addition to the loopback
    # names and the bind host. Refusing any other Host stops a web page
    # that re-points its own DNS name at 127.0.0.1 ("DNS rebinding") from
    # reading and driving this server. Ignored when a token is set (the
    # token already keeps such a page out) and when
    # allow_unauthenticated_bind is on.
    allowed_hosts: list[str] = field(default_factory=list)
    # Largest request body the server reads, in bytes; bigger gets 413.
    max_request_bytes: int = 8 * 1024 * 1024
    # Seconds a connection may sit idle in the middle of a request before
    # it is closed (a client that opens a socket and says nothing would
    # otherwise hold a thread forever).
    request_timeout_seconds: float = 30.0
    # The /cost chart plots at most this many points. A long build logs
    # tens of thousands of LLM calls; the chart is built from every one
    # of them and then merged into this many buckets (cumulative spend
    # stays exact, per-call cost is the bucket's sum).
    cost_burn_max_points: int = 2000
    # A log written to within this many seconds, with no session_end, is a
    # live run even when this dashboard did not start it (a CLI run).
    live_log_window_seconds: float = 180.0
    # Lines of recent history a live view is sent when it connects (or
    # reconnects) before it follows new ones.
    sse_replay_lines: int = 200

    @classmethod
    def from_config(cls, config: Optional[dict[str, Any]]) -> "DashboardConfig":
        section = ((config or {}).get("dashboard") or {})
        # Pick up the harness's existing log / metrics dirs when the
        # operator hasn't customised dashboard.*.
        logging_section = (config or {}).get("logging") or {}
        metrics_section = (config or {}).get("metrics") or {}
        return cls(
            enabled=bool(section.get("enabled", False)),
            host=str(section.get("host", "127.0.0.1")),
            port=max(1, min(65535, int(section.get("port", _DEFAULT_PORT)))),
            token_env=str(section.get("token_env", "")),
            log_dir=str(
                section.get("log_dir")
                or logging_section.get("log_dir")
                or _DEFAULT_LOG_DIR
            ),
            metrics_dir=str(
                section.get("metrics_dir")
                or metrics_section.get("metrics_dir")
                or _DEFAULT_METRICS_DIR
            ),
            memory_dir=str(section.get("memory_dir", _DEFAULT_MEMORY_DIR)),
            repo_index_dir=str(section.get("repo_index_dir", _DEFAULT_INDEX_DIR)),
            schedule_db=str(section.get("schedule_db", _DEFAULT_SCHEDULE_DB)),
            static_dir=str(section.get("static_dir", _DEFAULT_STATIC_DIR)),
            chart_js_url=str(section.get("chart_js_url", "https://cdn.jsdelivr.net/npm/chart.js")),
            sessions_max=max(1, min(10000, int(section.get("sessions_max", 200)))),
            writes_enabled=bool(section.get("writes_enabled", True)),
            csrf_token_env=str(section.get("csrf_token_env", "")),
            hitl_webhook_secret=str(section.get("hitl_webhook_secret", "")),
            hitl_webhook_timeout_seconds=max(
                1.0,
                float(section.get("hitl_webhook_timeout_seconds", 600.0)),
            ),
            audit_log_retention_days=max(
                0,
                int(section.get("audit_log_retention_days", 90)),
            ),
            web_db_path=str(section.get("web_db_path", "~/.harness/web.db")),
            config_path=str(section.get("config_path", "")),
            carbon_css_url=str(section.get("carbon_css_url", _DEFAULT_CARBON_CSS_URL)),
            carbon_js_url=str(section.get("carbon_js_url", _DEFAULT_CARBON_JS_URL)),
            docs_dir=str(section.get("docs_dir", _DEFAULT_DOCS_DIR)),
            allow_unauthenticated_bind=bool(
                section.get("allow_unauthenticated_bind", False)
            ),
            allowed_hosts=[
                str(h).strip().lower() for h in (section.get("allowed_hosts") or [])
                if str(h).strip()
            ],
            max_request_bytes=max(1024, int(section.get("max_request_bytes", 8 * 1024 * 1024))),
            request_timeout_seconds=max(
                1.0, float(section.get("request_timeout_seconds", 30.0)),
            ),
            cost_burn_max_points=max(10, int(section.get("cost_burn_max_points", 2000))),
            live_log_window_seconds=max(
                1.0, float(section.get("live_log_window_seconds", 180.0)),
            ),
            sse_replay_lines=max(0, int(section.get("sse_replay_lines", 200))),
        )


# ---------------------------------------------------------------------------
# 1b. Static asset serving — packaged CSS/JS/icons/fonts plus operator
#     overrides via ``dashboard.static_dir``. Keeps the dashboard self-
#     contained (no CDN required) and air-gap friendly: operators can
#     drop a replacement ``app.css`` or ``sprite.svg`` into static_dir
#     and it wins over the packaged copy without touching the wheel.
# ---------------------------------------------------------------------------

_PACKAGED_STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

# Whitelist of extensions we will serve and the content-type each maps to.
# Everything else 404s — refusing to serve an unknown extension is the
# defense against operators dropping a .py or .sh into static_dir and
# having the browser try to execute it.
_STATIC_CONTENT_TYPES: dict[str, str] = {
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".map": "application/json",
}

# Only allow safe path characters. The regex on the route enforces this
# too, but defense-in-depth: nothing in static_dir is ever named with
# spaces, colons, or backslashes, so refusing them outright is the
# simplest containment story.
_STATIC_SAFE_RELPATH = re.compile(r"^[A-Za-z0-9_./\-]+$")


def _serve_static(cfg: DashboardConfig, relpath: str) -> tuple[int, str, bytes]:
    """Serve a static asset for a `/static/<relpath>` (or `/favicon.ico`)
    request.

    Resolution order:
      1. Operator override at ``$(cfg.static_dir)/<relpath>``.
      2. Packaged file at ``harness/static/<relpath>``.

    Containment is enforced via ``realpath`` so symlink-escape and
    ``..`` traversal both fail closed. Disallowed extensions 404. The
    returned body is ``bytes`` (binary-safe).
    """
    if not relpath or "\x00" in relpath or not _STATIC_SAFE_RELPATH.match(relpath):
        return 404, "text/plain; charset=utf-8", b"404 not found\n"
    if relpath.startswith("/") or ".." in relpath.split("/"):
        return 404, "text/plain; charset=utf-8", b"404 not found\n"

    ext = os.path.splitext(relpath)[1].lower()
    content_type = _STATIC_CONTENT_TYPES.get(ext)
    if content_type is None:
        return 404, "text/plain; charset=utf-8", b"404 not found\n"

    candidates: list[str] = []
    override_dir = (cfg.static_dir or "").strip()
    if override_dir:
        candidates.append(os.path.expanduser(override_dir))
    candidates.append(_PACKAGED_STATIC_DIR)

    for root in candidates:
        try:
            root_real = os.path.realpath(root)
            target = os.path.realpath(os.path.join(root, relpath))
        except OSError:
            continue
        if not os.path.isdir(root_real):
            continue
        # Strict containment: the resolved target must live under the
        # resolved root. Reject anything that climbs out via symlink or
        # ``..``.
        if not (target == root_real or target.startswith(root_real + os.sep)):
            continue
        if not os.path.isfile(target):
            continue
        try:
            with open(target, "rb") as f:
                data = f.read()
        except OSError:
            continue
        return 200, content_type, data

    return 404, "text/plain; charset=utf-8", b"404 not found\n"


# ---------------------------------------------------------------------------
# 1b. Filesystem helpers — folder picker + uploads
# ---------------------------------------------------------------------------

_PRODUCT_SPEC_DIR_NAME = "product_spec"
# Mirror harness.spec_files.SPEC_FILE_EXTS — the dashboard upload
# accepts the same set the CLI consolidator will read on disk.
_SPEC_ALLOWED_EXTS = frozenset({".txt", ".md", ".pdf"})
_SKILL_ALLOWED_EXT = ".py"
_MAX_SKILL_BYTES = 256 * 1024  # individual skill source files stay small
_MEMORY_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,63}$")
_FILENAME_MAX_LEN = 255


def _safe_basename(filename: str) -> str:
    """Strip directory components and reject empty / traversal names.

    Returns ``""`` for unsafe input so callers can surface a 400.
    Spaces and other printable characters are allowed; only path
    separators (already stripped by ``os.path.basename``), null bytes,
    and other control characters are rejected.
    """
    if not filename:
        return ""
    base = os.path.basename(filename.replace("\\", "/"))
    if not base or base in {".", ".."}:
        return ""
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in base):
        return ""
    if len(base.encode("utf-8")) > _FILENAME_MAX_LEN:
        return ""
    return base


def _list_directory_entries(target: str) -> tuple[list[dict[str, Any]], Optional[str]]:
    """List immediate child directories of ``target``. Returns
    ``(entries, error)``. Symlinks are followed for the is-dir check
    but the listing itself does not recurse."""
    if "\x00" in target:
        return [], "path contains null byte"
    abs_path = os.path.abspath(os.path.expanduser(target))
    if not os.path.isdir(abs_path):
        return [], f"not a directory: {abs_path}"
    try:
        names = sorted(os.listdir(abs_path), key=str.lower)
    except OSError as exc:
        return [], f"cannot list {abs_path}: {exc}"
    entries: list[dict[str, Any]] = []
    for name in names:
        if name.startswith("."):
            continue
        full = os.path.join(abs_path, name)
        try:
            is_dir = os.path.isdir(full)
        except OSError:
            continue
        if not is_dir:
            continue
        entries.append({"name": name, "path": full})
    return entries, None


def _browse_response(query_path: str) -> tuple[int, str, str]:
    """Build the JSON response for ``GET /api/browse?path=...``.

    Restrict the visible filesystem to a handful of operator-friendly
    roots — the home directory, the system temp dir, and the current working directory.
    Without this, the endpoint exposes the entire host filesystem and
    becomes a useful reconnaissance primitive once DNS rebinding /
    no-auth-on-loopback puts a browser inside the same origin. Audit §3.13.
    """
    raw = (query_path or "").strip() or os.path.expanduser("~")
    if "\x00" in raw:
        return 400, "application/json; charset=utf-8", json.dumps(
            {"ok": False, "error": "path contains a NUL byte", "path": ""})
    abs_path = os.path.abspath(os.path.expanduser(raw))
    roots: list[str] = []
    try:
        roots.append(os.path.realpath(os.path.expanduser("~")))
    except OSError:
        pass
    try:
        roots.append(os.path.realpath(os.getcwd()))
    except OSError:
        pass
    roots.append(os.path.realpath(_platform.harness_temp_dir("")))
    # harness_temp_dir is pinned to /tmp on POSIX for legacy-path
    # stability, but on macOS the REAL system temp dir is the per-user
    # /var/folders/<hash>/T — include it so "system temp" means what the
    # docstring says on every platform.
    try:
        roots.append(os.path.realpath(tempfile.gettempdir()))
    except OSError:
        pass
    try:
        target_real = os.path.realpath(abs_path)
    except OSError:
        target_real = abs_path
    if not any(
        target_real == r or target_real.startswith(r.rstrip("/") + os.sep)
        for r in roots if r
    ):
        body = json.dumps({
            "ok": False,
            "error": (
                "path outside allowed roots (home / cwd / system temp). "
                "Set dashboard.docs_dir or use the workspace browser instead."
            ),
            "path": abs_path,
        })
        return 403, "application/json; charset=utf-8", body
    entries, err = _list_directory_entries(abs_path)
    if err is not None:
        body = json.dumps({"ok": False, "error": err, "path": abs_path})
        return 400, "application/json; charset=utf-8", body
    parent = os.path.dirname(abs_path) if abs_path != os.path.dirname(abs_path) else ""
    payload = {
        "ok": True,
        "path": abs_path,
        "parent": parent,
        "entries": entries,
    }
    return 200, "application/json; charset=utf-8", json.dumps(payload)


def _persist_product_spec(
    workspace: str, filename: str, data: bytes,
) -> tuple[str, Optional[str]]:
    """Write an uploaded spec file to ``<workspace>/product_spec/`` and
    return ``(saved_path, error)``. The workspace must exist and the
    filename must end in one of :data:`_SPEC_ALLOWED_EXTS` (.txt / .md
    / .pdf)."""
    base = _safe_basename(filename)
    if not base:
        return "", "unsafe filename"
    ext = os.path.splitext(base)[1].lower()
    if ext not in _SPEC_ALLOWED_EXTS:
        allowed = ", ".join(sorted(_SPEC_ALLOWED_EXTS))
        return "", f"only {allowed} files are accepted (got {ext or '?'})"
    abs_workspace = os.path.abspath(os.path.expanduser(workspace or ""))
    if not os.path.isdir(abs_workspace):
        return "", f"workspace does not exist: {abs_workspace}"
    spec_dir = os.path.join(abs_workspace, _PRODUCT_SPEC_DIR_NAME)
    try:
        os.makedirs(spec_dir, exist_ok=True)
    except OSError as exc:
        return "", f"could not create {spec_dir}: {exc}"
    target = os.path.join(spec_dir, base)
    try:
        with open(target, "wb") as f:
            f.write(data)
    except OSError as exc:
        return "", f"write failed: {exc}"
    return target, None


def _write_web_input_sidecar(workspace: str, text: str) -> str:
    """Mirror an operator-entered product requirement into
    ``<workspace>/product_spec/web_input.md`` so the harness consolidator
    picks it up alongside any uploaded files. Raises ``OSError`` on
    failure."""
    abs_workspace = os.path.abspath(os.path.expanduser(workspace or ""))
    spec_dir = os.path.join(abs_workspace, _PRODUCT_SPEC_DIR_NAME)
    os.makedirs(spec_dir, exist_ok=True)
    target = os.path.join(spec_dir, "web_input.md")
    with open(target, "w", encoding="utf-8") as f:
        f.write(text)
    return target


def _resolved_user_skills_dir(cfg: "DashboardConfig") -> str:
    """Resolve ``skills.user_skills_dir`` from the live config.

    Delegates to :func:`harness.skills._resolve_user_skills_dir` so the
    dashboard sees the same default + legacy-fallback behaviour as the
    runtime loader — including the one-time deprecation INFO when an
    operator's files still live at the legacy ``~/.harness/skills`` path.
    """
    try:
        live = read_config_file(cfg) or {}
    except Exception:  # noqa: BLE001 — defaults are fine if the config is broken
        live = {}
    from harness.skills import _resolve_user_skills_dir
    return os.path.abspath(_resolve_user_skills_dir(live))


def _persist_user_skill(
    cfg: "DashboardConfig", filename: str, data: bytes,
) -> tuple[str, Optional[str]]:
    base = _safe_basename(filename)
    if not base:
        return "", "unsafe filename"
    if os.path.splitext(base)[1].lower() != _SKILL_ALLOWED_EXT:
        return "", "only .py files are accepted"
    if len(data) > _MAX_SKILL_BYTES:
        return "", f"file exceeds {_MAX_SKILL_BYTES} bytes"
    skills_dir = _resolved_user_skills_dir(cfg)
    try:
        os.makedirs(skills_dir, exist_ok=True)
    except OSError as exc:
        return "", f"could not create {skills_dir}: {exc}"
    target = os.path.join(skills_dir, base)
    try:
        with open(target, "wb") as f:
            f.write(data)
    except OSError as exc:
        return "", f"write failed: {exc}"
    return target, None


def _delete_user_skill(
    cfg: "DashboardConfig", filename: str,
) -> tuple[str, Optional[str]]:
    base = _safe_basename(filename)
    if not base:
        return "", "unsafe filename"
    if os.path.splitext(base)[1].lower() != _SKILL_ALLOWED_EXT:
        return "", "only .py files can be deleted"
    skills_dir = _resolved_user_skills_dir(cfg)
    target = os.path.join(skills_dir, base)
    # Containment — never let the form path climb out of skills_dir.
    if os.path.realpath(os.path.dirname(target)) != os.path.realpath(skills_dir):
        return "", "filename escapes skills directory"
    if not os.path.isfile(target):
        return "", f"no such skill: {base}"
    try:
        os.remove(target)
    except OSError as exc:
        return "", f"delete failed: {exc}"
    return target, None


def _list_user_skill_files(cfg: "DashboardConfig") -> list[str]:
    """Return the basenames of every ``*.py`` file in the user skills
    directory (sorted). The configure-page Skills card renders this list
    with delete buttons."""
    skills_dir = _resolved_user_skills_dir(cfg)
    if not os.path.isdir(skills_dir):
        return []
    try:
        return sorted(
            name for name in os.listdir(skills_dir)
            if name.endswith(_SKILL_ALLOWED_EXT)
            and not name.startswith("_")
            and os.path.isfile(os.path.join(skills_dir, name))
        )
    except OSError:
        return []


def _resolved_memory_dir(cfg: "DashboardConfig") -> str:
    """Resolve ``memory.dir`` from the live config (default
    ``~/.harness/memory``)."""
    try:
        live = read_config_file(cfg) or {}
    except Exception:  # noqa: BLE001
        live = {}
    raw = ((live.get("memory") or {}).get("dir") or "~/.harness/memory")
    return os.path.abspath(os.path.expanduser(str(raw)))


def _persist_new_memory(
    cfg: "DashboardConfig", name: str, content: str,
) -> tuple[str, Optional[str]]:
    name = (name or "").strip().lower()
    if not _MEMORY_NAME_RE.match(name):
        return "", (
            "memory name must match [a-z0-9][a-z0-9_-]{0,63} "
            "(lowercase letters, digits, hyphen, underscore)"
        )
    if not content.strip():
        return "", "memory content is empty"
    mem_dir = _resolved_memory_dir(cfg)
    try:
        os.makedirs(mem_dir, exist_ok=True)
    except OSError as exc:
        return "", f"could not create {mem_dir}: {exc}"
    target = os.path.join(mem_dir, f"{name}.md")
    try:
        with open(target, "w", encoding="utf-8") as f:
            f.write(content)
    except OSError as exc:
        return "", f"write failed: {exc}"
    return target, None


# ---------------------------------------------------------------------------
# 2. Data adapters — read-only over the harness's existing on-disk state
# ---------------------------------------------------------------------------

@dataclass
class SessionSummary:
    session_id: str
    started_at: str = ""
    ended_at: str = ""
    total_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    llm_calls: int = 0
    exit_code: Optional[int] = None
    workspace_path: str = ""
    log_path: str = ""


def _num(value: Any) -> float:
    """A finite float from a log field, else 0.0. A log line is data, not
    a contract: ``"cost_usd": "n/a"`` or ``Infinity`` must not take down
    every page that sums costs."""
    try:
        out = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return out if math.isfinite(out) else 0.0


def _whole(value: Any) -> int:
    return int(_num(value))


def session_log_files(path: str) -> list[str]:
    """``path`` plus its rotated backups (``path.1`` …), oldest first.

    The log handler rotates a long session's file and keeps the older
    parts as ``<id>.jsonl.1``, ``.2``…, the highest number being the
    oldest. Reading only ``<id>.jsonl`` left a rotated session without its
    ``session_start`` and with most of its cost missing."""
    out: list[tuple[int, str]] = []
    directory = os.path.dirname(path) or "."
    base = os.path.basename(path)
    try:
        names = os.listdir(directory)
    except OSError:
        names = []
    for name in names:
        if name.startswith(base + ".") and name[len(base) + 1:].isdigit():
            out.append((int(name[len(base) + 1:]), os.path.join(directory, name)))
    ordered = [p for _n, p in sorted(out, reverse=True)]
    if os.path.isfile(path):
        ordered.append(path)
    return ordered


def iter_session_events(path: str):
    """Every decodable event of a session's log, rotated parts included,
    oldest first. Streams; never holds the whole log."""
    for part in session_log_files(path):
        try:
            with open(part, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    event = _safe_json(line)
                    if event:
                        yield event
        except OSError:
            continue


def list_sessions(cfg: DashboardConfig) -> list[SessionSummary]:
    """Walk the log dir and parse one summary per session JSONL file.

    The JSONL files are NOT a stable contract; we read them
    defensively (any line that fails to parse is skipped, any field
    we don't recognise is ignored). When the log dir is missing we
    return an empty list — the dashboard renders "no sessions yet"
    cleanly.
    """
    log_dir = os.path.expanduser(cfg.log_dir)
    if not os.path.isdir(log_dir):
        return []
    out: list[SessionSummary] = []
    try:
        # ``latest.jsonl`` is a SYMLINK to the current session's file,
        # maintained by observability.configure_logging so `tail -f` works
        # without knowing the session id. Globbing it as a session parsed
        # the newest run twice: a phantom row named "latest" in this table,
        # the newest run double-counted in all three status windows, every
        # point of its cost burn plotted twice, and a duplicate entry in the
        # resume picker. Resolve-and-skip rather than match the name, so any
        # other convenience link an operator drops here is handled too.
        entries = []
        for e in os.listdir(log_dir):
            if not e.endswith(".jsonl"):
                continue
            full = os.path.join(log_dir, e)
            if os.path.islink(full):
                continue
            entries.append((e, os.path.getmtime(full)))
    except OSError:
        return []
    entries.sort(key=lambda t: t[1], reverse=True)
    for filename, _mtime in entries[: cfg.sessions_max]:
        session_id = filename[: -len(".jsonl")]
        path = os.path.join(log_dir, filename)
        summary = _parse_session_log(session_id, path)
        out.append(summary)
    return out


def _event_timestamp(event: dict[str, Any]) -> str:
    """The time an event happened, however the writer spelled it.

    Lifecycle events carry an explicit ``timestamp``; every other JSONL line
    gets ``ts`` from ``observability.JSONFormatter``, which stamps all of
    them. Both are ISO-8601 UTC.

    Reading only ``timestamp`` is why the fallback below ("use the first
    event's time when there is no session_start") never produced anything:
    ordinary log lines have no such field, so every session came back with a
    blank Started and Ended and could not be placed in a status window.
    Accepting ``ts`` repairs that for logs already on disk, not just for runs
    made after the lifecycle events started being emitted.
    """
    return str(event.get("timestamp") or event.get("ts") or "")


def _parse_session_log(session_id: str, path: str) -> SessionSummary:
    summary = SessionSummary(session_id=session_id, log_path=path)
    first_event: Optional[dict[str, Any]] = None
    last_event: Optional[dict[str, Any]] = None
    try:
        for event in iter_session_events(path):
            if first_event is None:
                first_event = event
            last_event = event
            # Lightweight accumulation across the full log. ``llm_call``
            # is the chat-completion path; ``embedding_call`` is the
            # opt-in /v1/embeddings path from repo_index.py — both
            # carry cost_usd / tokens_in and must sum into the same
            # session totals so this view matches `teane metrics` and
            # the end-of-run summary.
            evt_name = event.get("event")
            if evt_name == "llm_call" or evt_name == "embedding_call":
                summary.llm_calls += 1
                summary.total_cost_usd += _num(event.get("cost_usd"))
                # tokens_in became the full-rate slice on 2026-11-05;
                # prompt_tokens carries the whole prompt. Prefer it when
                # present and fall back to the bare tokens_in for older
                # logs, where adding cached_tokens would double-count the
                # hits DeepSeek used to fold into tokens_in.
                summary.total_input_tokens += _whole(
                    event.get("prompt_tokens") or event.get("tokens_in")
                )
                summary.total_output_tokens += _whole(event.get("tokens_out"))
            if event.get("event") == "session_end":
                summary.ended_at = _event_timestamp(event) or summary.ended_at
                if event.get("exit_code") is not None:
                    try:
                        summary.exit_code = int(event["exit_code"])
                    except (TypeError, ValueError, OverflowError):
                        summary.exit_code = 1
            if event.get("event") == "session_start":
                summary.started_at = _event_timestamp(event) or summary.started_at
                summary.workspace_path = str(event.get("workspace_path") or summary.workspace_path)
        # Fallback timestamps when explicit session_start/end events
        # weren't emitted.
        if not summary.started_at and first_event:
            summary.started_at = _event_timestamp(first_event)
        if not summary.ended_at and last_event:
            summary.ended_at = _event_timestamp(last_event)
    except OSError:
        pass
    return summary


def _parse_iso_utc(value: str) -> Optional[datetime]:
    """Best-effort ISO 8601 → aware UTC datetime. Returns None if the
    value isn't parseable. Mirrors the harness's observability format
    (``timestamp`` field in JSONL events)."""
    from datetime import timezone
    if not value:
        return None
    try:
        # `fromisoformat` handles both naive and offset-bearing strings.
        # Trailing 'Z' is not accepted pre-3.11 — normalise it.
        normalised = value[:-1] + "+00:00" if value.endswith("Z") else value
        dt = datetime.fromisoformat(normalised)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: a year-0001 stamp with an offset cannot be
        # moved to UTC. It is garbage either way.
        return None


def summarize_sessions_window(
    sessions: list[SessionSummary],
    start_utc: datetime,
    end_utc: datetime,
) -> dict[str, Any]:
    """Aggregate completed/succeeded/failed counts, cumulative duration
    (seconds) and cumulative cost over the [start, end] window. A
    session counts towards the window if its ``started_at`` falls inside
    it. Sessions with un-parseable timestamps are skipped silently.
    """
    completed = 0
    succeeded = 0
    failed = 0
    duration_seconds = 0.0
    cost_usd = 0.0
    for s in sessions:
        started = _parse_iso_utc(s.started_at)
        if started is None or not (start_utc <= started <= end_utc):
            continue
        # Only an explicit ``exit_code`` (from a ``session_end`` event)
        # counts as completed — `_parse_session_log` fills ``ended_at``
        # with the last event timestamp for in-flight sessions, so we
        # can't trust ``ended_at`` alone.
        if s.exit_code is not None:
            completed += 1
            ended = _parse_iso_utc(s.ended_at)
            if ended is not None:
                duration_seconds += max(0.0, (ended - started).total_seconds())
            if s.exit_code == 0:
                succeeded += 1
            else:
                failed += 1
        cost_usd += float(s.total_cost_usd or 0.0)
    return {
        "completed": completed,
        "succeeded": succeeded,
        "failed": failed,
        "duration_seconds": duration_seconds,
        "cost_usd": cost_usd,
    }


def _last_event_name(log_path: str, *, tail_bytes: int = 4096) -> str:
    """Read the tail of a JSONL log and return the ``event`` value of
    the last fully-parseable line. Empty string when the file is
    missing, empty, or unparseable."""
    try:
        size = os.path.getsize(log_path)
        with open(log_path, "rb") as f:
            if size > tail_bytes:
                f.seek(size - tail_bytes)
                f.read(1)  # drop the partial first line
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    last_event = ""
    for line in tail.splitlines():
        evt = _safe_json(line)
        if isinstance(evt, dict) and evt.get("event"):
            last_event = str(evt["event"])
    return last_event


def list_running_sessions(cfg: DashboardConfig) -> list[dict[str, Any]]:
    """Sessions that are *currently in flight*. Union of:

    1. The web-spawned :class:`ProcessRegistry` (covers runs started
       from the Run Harness page).
    2. JSONL logs whose tail does NOT contain a ``session_end`` event
       and whose mtime is within the last 24 hours (covers runs
       started from the CLI).

    Web entries win on duplicate ``session_id`` because they carry
    workspace + prompt context the log scan can't recover cheaply.
    """
    from datetime import datetime, timezone, timedelta
    rows: dict[str, dict[str, Any]] = {}

    log_dir = os.path.expanduser(cfg.log_dir)
    if os.path.isdir(log_dir):
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).timestamp()
        try:
            entries = os.listdir(log_dir)
        except OSError:
            entries = []
        for filename in entries:
            # Same symlink skip as list_sessions — ``latest.jsonl`` would
            # otherwise double every in-flight run in the "running now" list.
            if os.path.islink(os.path.join(log_dir, filename)):
                continue
            if not filename.endswith(".jsonl"):
                continue
            path = os.path.join(log_dir, filename)
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            if mtime < cutoff:
                continue
            if _last_event_name(path) == "session_end":
                continue
            sid = filename[:-len(".jsonl")]
            # Walk the log once, looking for a ``session_start`` event.
            # A log without one isn't a harness graph run — it's a
            # bootstrap log from the dashboard server itself (every
            # ``teane web start`` calls init_observability and gets
            # a per-process JSONL holding gateway model registrations
            # but no event fields). Counting those as "running"
            # sessions caused dashboards to surface 17 phantom rows
            # after a few stop/start cycles. Real runs always emit
            # session_start at the top of the log, so its presence
            # is the load-bearing marker; ``session_end`` (or its
            # absence here) tells us whether the run is in-flight.
            has_session_start = False
            started_at = ""
            workspace_path = ""
            # Rotated parts too: a long run's session_start sits in the
            # oldest part, and without it the run was dropped from here.
            for evt in iter_session_events(path):
                if evt.get("event") == "session_start":
                    has_session_start = True
                    started_at = _event_timestamp(evt)
                    workspace_path = str(evt.get("workspace_path") or "")
                    break
                if not started_at:
                    started_at = _event_timestamp(evt)
            if not has_session_start:
                continue
            rows[sid] = {
                "session_id": sid,
                "started_at": started_at,
                "workspace_path": workspace_path,
                "prompt": "",
                "source": "cli",
            }

    try:
        for proc in get_process_registry().list_running():
            from datetime import datetime as _dt, timezone as _tz
            iso = _dt.fromtimestamp(proc.started_at, tz=_tz.utc).isoformat()
            rows[proc.session_id] = {
                "session_id": proc.session_id,
                "started_at": iso,
                "workspace_path": proc.workspace_path,
                "prompt": proc.prompt,
                "source": "web",
            }
    except Exception:  # noqa: BLE001
        # Registry may not be initialised in tests; tolerate.
        pass

    return sorted(rows.values(), key=lambda r: r["started_at"], reverse=True)


def session_events(path: str, *, max_events: int = 1000) -> list[dict[str, Any]]:
    """The first ``max_events`` events of a session's log (rotated parts
    included)."""
    out: list[dict[str, Any]] = []
    for event in iter_session_events(path):
        out.append(event)
        if len(out) >= max_events:
            break
    return out


def session_event_window(
    path: str, *, head: int, tail: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """``(first head events, last tail events, total)`` of a session's
    log, read in one streaming pass. The two lists never overlap."""
    import collections
    first: list[dict[str, Any]] = []
    last: collections.deque = collections.deque(maxlen=max(1, tail))
    total = 0
    for event in iter_session_events(path):
        total += 1
        if len(first) < head:
            first.append(event)
        else:
            last.append(event)
    return first, list(last), total


def cost_burn_series(cfg: DashboardConfig) -> dict[str, Any]:
    """Aggregate ``cost_usd`` events across every session into a single
    time-ordered series the cost-burn Chart.js view consumes.

    Output shape::

        {
          "labels": [iso8601, iso8601, ...],
          "datasets": [
            {"label": "Cumulative spend", "data": [0.0, 0.04, 0.12, ...]},
            {"label": "Per-call cost",    "data": [0.0, 0.04, 0.08, ...]},
          ],
        }
    """
    sessions = list_sessions(cfg)
    rows: list[tuple[str, float]] = []
    for sess in sessions:
        # Every call, not the first few thousand: a long build logs far
        # more, and the chart used to stop partway through its spend.
        for evt in iter_session_events(sess.log_path):
            evt_name = evt.get("event")
            if evt_name == "llm_call" or evt_name == "embedding_call":
                ts = _event_timestamp(evt)
                if ts and _parse_iso_utc(ts) is not None:
                    rows.append((ts, _num(evt.get("cost_usd"))))
    rows.sort()
    labels: list[str] = []
    per_call: list[float] = []
    cumulative: list[float] = []
    running = 0.0
    # Merge neighbours so the chart stays drawable; the running total is
    # exact at every point, the per-call figure is the merged bucket's sum.
    size = max(1, -(-len(rows) // cfg.cost_burn_max_points))
    for i in range(0, len(rows), size):
        chunk = rows[i:i + size]
        bucket = sum(c for _t, c in chunk)
        running += bucket
        labels.append(chunk[-1][0])
        per_call.append(round(bucket, 6))
        cumulative.append(round(running, 6))
    return {
        "labels": labels,
        "datasets": [
            {"label": "Cumulative spend ($)", "data": cumulative},
            {"label": "Per-call cost ($)", "data": per_call},
        ],
        "sessions_counted": len(sessions),
    }


def list_memory_files(cfg: DashboardConfig) -> list[dict[str, Any]]:
    mem_dir = os.path.expanduser(cfg.memory_dir)
    if not os.path.isdir(mem_dir):
        return []
    out: list[dict[str, Any]] = []
    try:
        for name in sorted(os.listdir(mem_dir)):
            if not name.endswith(".md"):
                continue
            path = os.path.join(mem_dir, name)
            try:
                size = os.path.getsize(path)
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            out.append({"name": name, "size": size, "mtime": mtime})
    except OSError:
        return []
    return out


def read_memory_file(cfg: DashboardConfig, name: str) -> Optional[str]:
    """Read a memory file by basename. Refuses any name containing a
    path separator or a parent traversal — defence-in-depth even though
    the route only passes URL-decoded basenames in."""
    if not name or "/" in name or "\\" in name or ".." in name:
        return None
    if not name.endswith(".md"):
        return None
    path = os.path.join(os.path.expanduser(cfg.memory_dir), name)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def repo_index_status(cfg: DashboardConfig) -> list[dict[str, Any]]:
    """Pull every workspace meta row from the repo_index DB. Returns an
    empty list when the DB doesn't exist yet."""
    db_path = os.path.join(os.path.expanduser(cfg.repo_index_dir), "repo_index.db")
    if not os.path.isfile(db_path):
        return []
    import sqlite3
    try:
        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute(
                "SELECT workspace_id, backend, built_at, chunk_count FROM repo_meta"
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.DatabaseError:
        return []
    return [
        {
            "workspace_id": r[0], "backend": r[1],
            "built_at": r[2], "chunk_count": int(r[3] or 0),
        }
        for r in rows
    ]


def list_schedule_runs(cfg: DashboardConfig, *, limit: int = 100) -> list[dict[str, Any]]:
    db_path = os.path.expanduser(cfg.schedule_db)
    if not os.path.isfile(db_path):
        return []
    import sqlite3
    try:
        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute(
                "SELECT job_name, started_at, ended_at, exit_code, duration_sec, log_path "
                "FROM schedule_runs ORDER BY started_at DESC LIMIT ?",
                (max(1, min(1000, int(limit))),),
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.DatabaseError:
        return []
    return [
        {
            "job_name": r[0], "started_at": r[1], "ended_at": r[2],
            "exit_code": r[3], "duration_sec": r[4], "log_path": r[5],
        }
        for r in rows
    ]


def _safe_json(text: str) -> Optional[dict[str, Any]]:
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------
# 3. Auth
# ---------------------------------------------------------------------------

@dataclass
class AuthOutcome:
    ok: bool
    detail: str = ""


def resolve_expected_token(cfg: DashboardConfig) -> Optional[str]:
    """Return the token the dashboard expects, or ``None`` when auth
    is disabled. Raises :class:`RuntimeError` when ``token_env`` is
    set but the env var is empty — fail-closed at startup."""
    if not cfg.token_env:
        return None
    value = os.environ.get(cfg.token_env, "")
    if not value:
        raise RuntimeError(
            f"dashboard.token_env={cfg.token_env!r} is set but the "
            f"environment variable is empty. Export it before starting "
            f"the dashboard, or remove the token_env config key to "
            f"disable auth."
        )
    return value


def _ct_equal(a: str, b: str) -> bool:
    """Constant-time string equality. Compares the UTF-8 bytes:
    ``hmac.compare_digest`` raises TypeError on non-ASCII ``str``, which
    a client could send to crash the request thread."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def check_auth(
    expected_token: Optional[str], header_value: Optional[str],
) -> AuthOutcome:
    if expected_token is None:
        return AuthOutcome(ok=True, detail="auth disabled")
    if not header_value:
        return AuthOutcome(ok=False, detail="missing Authorization header")
    if not header_value.startswith("Bearer "):
        return AuthOutcome(ok=False, detail="Authorization header must start with 'Bearer '")
    provided = header_value[len("Bearer "):]
    if not _ct_equal(provided, expected_token):
        return AuthOutcome(ok=False, detail="token mismatch")
    return AuthOutcome(ok=True, detail="ok")


# ---------------------------------------------------------------------------
# 4. HTTP handler
# ---------------------------------------------------------------------------

# teane overrides on top of Carbon. Carbon ships its own type scale,
# spacing tokens, table styles, etc. — we only add things Carbon doesn't:
# the side-nav offset for main content, a couple of status-color helpers,
# and the legacy .card/.ok/.fail classes some existing renderers still use.
# Bare-minimum inline fallback. The full stylesheet lives at
# harness/static/css/app.css and is served via the /static/ route the
# layout pulls in. Keeping a tiny inline copy means pages still render
# something sensible (correct margins + tag colors) when an air-gap
# operator hasn't yet mirrored the assets. Remove this fallback after
# one release cycle.
_BASE_CSS = """\
body { margin: 0; font-family: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif; }
main.bx--content { margin-left: 16rem; padding: 2rem; background: #f4f4f4; min-height: calc(100vh - 3rem); }
.bx--side-nav__link--current, .bx--side-nav__link--current span { color: #fff !important; background: #393939; }
.muted { color: #6f6f6f; }
.ok { color: #198038; font-weight: 600; }
.fail { color: #da1e28; font-weight: 600; }
.tag { display: inline-block; padding: 0.125rem 0.5rem; border-radius: 0.75rem; font-size: 0.75rem; font-weight: 500; }
.tag-green { background: #defbe6; color: #0e6027; }
.tag-red { background: #ffd7d9; color: #a2191f; }
.tag-gray { background: #e0e0e0; color: #393939; }
"""


def _icon(name: str, size: int = 16, klass: str = "") -> str:
    """Render an inline reference to an icon symbol in
    /static/icons/sprite.svg.

    ``name`` is the symbol id without the ``i-`` prefix (e.g. ``launch``,
    ``copy``, ``play``). Unknown names render as the empty string —
    no Carbon-style placeholder — so a typo doesn't blow up a page.
    """
    if not name or not re.fullmatch(r"[a-z0-9\-]+", name):
        return ""
    klass_attr = f" {klass}".rstrip() if klass else ""
    return (
        f"<svg class=\"icon{klass_attr}\" width=\"{size}\" height=\"{size}\" "
        f"aria-hidden=\"true\" focusable=\"false\">"
        f"<use href=\"/static/icons/sprite.svg#i-{name}\"/></svg>"
    )


def _copyable(value: str, label: str = "Copy") -> str:
    """Wrap a string in an inline ``<code>`` plus a copy-to-clipboard
    button. The button carries the value in ``data-copy``; the JS in
    dashboard.js delegates the click and shows a toast on success.

    Use this for any short value an operator might want to paste into
    a terminal: session ids, workspace paths, configuration keys.
    """
    val = html.escape(value or "")
    label_attr = html.escape(label)
    icon = _icon("copy", size=14)
    return (
        f"<span class='id-cell'>"
        f"<code>{val}</code>"
        f"<button class='copy-btn' type='button' data-copy='{val}' "
        f"aria-label='{label_attr}' title='{label_attr}'>{icon}</button>"
        f"</span>"
    )


def _breadcrumb(items: list[tuple[str, Optional[str]]]) -> str:
    """Render a breadcrumb trail.

    ``items`` is a list of ``(label, href)`` tuples. Pass ``href=None``
    for the current page (the last item) — it renders as plain text.

    Example::

        _breadcrumb([("Sessions", "/sessions"), ("abc123", None)])
    """
    parts: list[str] = []
    for label, href in items:
        text = html.escape(label)
        if href:
            parts.append(
                f"<li><a href='{html.escape(href)}'>{text}</a></li>"
            )
        else:
            parts.append(
                f"<li class='breadcrumb__current' aria-current='page'>{text}</li>"
            )
    return f"<ol class='breadcrumb' aria-label='Breadcrumb'>{''.join(parts)}</ol>"


def _empty_state(
    icon: str,
    title: str,
    body: str,
    cta_text: Optional[str] = None,
    cta_href: Optional[str] = None,
) -> str:
    """Render a centered empty-state card with an icon, headline,
    explanatory paragraph, and an optional call-to-action button.

    Use anywhere a renderer previously emitted a lone ``<p class='muted'>
    No foo yet…</p>``. The CTA replaces the previous "go run the CLI"
    hint with a one-click affordance.

    ``body`` is treated as plain text and HTML-escaped — callers that
    want a richer empty-state body should compose the markup themselves
    and use a different helper.
    """
    cta_html = ""
    if cta_text and cta_href:
        cta_html = (
            f"<p><a class='bx--btn bx--btn--primary' "
            f"href='{html.escape(cta_href)}'>{_icon('add')}{html.escape(cta_text)}</a></p>"
        )
    return (
        f"<div class='empty-state'>"
        f"<div class='empty-state__icon'>{_icon(icon, size=32, klass='icon--lg')}</div>"
        f"<h3 class='empty-state__title'>{html.escape(title)}</h3>"
        f"<p class='empty-state__body'>{html.escape(body)}</p>"
        f"{cta_html}"
        f"</div>"
    )


_NAV_ITEMS: tuple[tuple[str, str, str, str], ...] = (
    # (slug, label, href, icon symbol name from sprite.svg)
    # "home" is the consumer landing (wizard-first). Phase 1 ships a
    # placeholder; Phase 3 wires up the real 3-state wizard.
    ("home", "Home", "/home", "home"),
    ("status", "View Status", "/status", "chart-line"),
    ("run", "Run Harness", "/run", "play"),
    ("config", "Configure Harness", "/config-ui", "settings"),
    ("dashboards", "View Dashboards", "/dashboards", "dashboard"),
    ("docs", "View Documents", "/docs", "document"),
)


def _render_side_nav(active: str) -> str:
    items = []
    for slug, label, href, icon_name in _NAV_ITEMS:
        cls = "bx--side-nav__link bx--side-nav__link--current" if slug == active else "bx--side-nav__link"
        icon_svg = _icon(icon_name, size=16) if icon_name else ""
        items.append(
            f'<li class="bx--side-nav__item">'
            f'<a class="{cls}" href="{href}">'
            f'{icon_svg}'
            f'<span class="bx--side-nav__link-text">{html.escape(label)}</span>'
            f'</a></li>'
        )
    return (
        '<nav id="side-nav" class="bx--side-nav bx--side-nav--expanded" aria-label="Side navigation">'
        '<ul class="bx--side-nav__items">' + "".join(items) + '</ul></nav>'
    )


_SECRET_KEY_NAME = re.compile(r"(api_key|token|secret|password)", re.IGNORECASE)


def _redact_secrets_for_audit(value: Any) -> Any:
    """A copy of a saved config section with every non-empty string whose
    key looks like a credential (api_key, token, secret, password) replaced
    by ``[REDACTED]``. The audit log is a plain table in web.db: a key
    saved through the config editor must not be readable there. The same
    key pattern masks the field on the page (``config_tree._is_secret_path``).
    """
    if isinstance(value, dict):
        return {
            k: ("[REDACTED]" if isinstance(v, str) and v and _SECRET_KEY_NAME.search(str(k))
                else _redact_secrets_for_audit(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_secrets_for_audit(v) for v in value]
    return value


_DEFAULT_CHART_JS_URL = "https://cdn.jsdelivr.net/npm/chart.js"

# Allowlist of hosts permitted as ``carbon_css_url`` / ``chart_js_url``
# values. Operators wanting a different CDN must update both this list
# and their config. Audit §3.8.
_CDN_ALLOWED_HOSTS = frozenset({
    "unpkg.com", "cdn.jsdelivr.net", "cdnjs.cloudflare.com",
})


def _safe_cdn_url(url: str, *, kind: str) -> str:
    """Return ``url`` if it parses as an ``https://`` URL whose host is
    in :data:`_CDN_ALLOWED_HOSTS`. Otherwise fall back to the bundled
    default. Audit §3.8 — without this, an attacker who flips the
    config value (default-loopback dashboard with CSRF, see §3.10)
    could inject ``javascript:alert(1)`` (etc.) into a <script src> /
    <link href> attribute. ``html.escape`` does not block dangerous
    schemes."""
    fallback = _DEFAULT_CSS if kind == "css" else _DEFAULT_CHART_JS_URL
    if not isinstance(url, str):
        return fallback
    candidate = url.strip()
    if not candidate:
        return fallback
    try:
        from urllib.parse import urlparse
        parsed = urlparse(candidate)
    except ValueError:
        return fallback
    if parsed.scheme.lower() != "https":
        return fallback
    host = (parsed.hostname or "").lower()
    if host not in _CDN_ALLOWED_HOSTS:
        return fallback
    return candidate


_DEFAULT_CSS = _DEFAULT_CARBON_CSS_URL


def _static_asset_version(cfg: DashboardConfig, relpath: str) -> str:
    """Return a short cache-busting token for a static asset, derived
    from the file's mtime. Static responses set
    ``Cache-Control: max-age=3600`` so a stale dashboard.js can survive
    across hot iterations; appending ``?v=<token>`` to the asset URL
    changes the resource key whenever the file changes, forcing the
    browser to refetch. Falls back to a constant when stat fails so the
    URL still works."""
    candidates: list[str] = []
    override_dir = (getattr(cfg, "static_dir", "") or "").strip()
    if override_dir:
        candidates.append(os.path.expanduser(override_dir))
    candidates.append(_PACKAGED_STATIC_DIR)
    for root in candidates:
        try:
            mtime = os.path.getmtime(os.path.join(root, relpath))
        except OSError:
            continue
        return f"{int(mtime):x}"
    return "0"


def _layout(title: str, body: str, cfg: DashboardConfig, active: str = "") -> str:
    app_css_v = _static_asset_version(cfg, "css/app.css")
    tokens_css_v = _static_asset_version(cfg, "css/tokens.css")
    dashboard_js_v = _static_asset_version(cfg, "js/dashboard.js")
    # Vendored (not CDN) so the dashboard works offline on a loopback
    # laptop and to keep CDN attack surface bounded — see
    # harness/static/vendor/LICENSES.md.
    htmx_v = _static_asset_version(cfg, "vendor/htmx-1.9.12.min.js")
    htmx_sse_v = _static_asset_version(cfg, "vendor/htmx-sse-1.9.12.min.js")
    alpine_v = _static_asset_version(cfg, "vendor/alpine-3.14.1.min.js")
    # Scheme-validate CDN URLs before interpolation. html.escape doesn't
    # block ``javascript:`` schemes, and an attacker who can flip these
    # config values (default loopback dashboard with auth off + CSRF) can
    # otherwise inject arbitrary script into the dashboard origin. Audit §3.8.
    safe_carbon = _safe_cdn_url(cfg.carbon_css_url, kind="css")
    safe_chart = _safe_cdn_url(cfg.chart_js_url, kind="js")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#161616">
<title>{html.escape(title)} — teane</title>
<link rel="icon" href="/static/favicon.ico">
<link rel="stylesheet" href="{html.escape(safe_carbon)}">
<link rel="stylesheet" href="/static/css/app.css?v={app_css_v}">
<link rel="stylesheet" href="/static/css/tokens.css?v={tokens_css_v}">
<style>{_BASE_CSS}</style>
<script src="{html.escape(safe_chart)}"></script>
<script defer src="/static/vendor/htmx-1.9.12.min.js?v={htmx_v}"></script>
<script defer src="/static/vendor/htmx-sse-1.9.12.min.js?v={htmx_sse_v}"></script>
<script defer src="/static/js/dashboard.js?v={dashboard_js_v}"></script>
<script defer src="/static/vendor/alpine-3.14.1.min.js?v={alpine_v}"></script>
</head>
<body class="bx--body">
<header class="bx--header" role="banner">
  <button id="nav-toggle" type="button" class="nav-toggle" aria-label="Toggle navigation"
          aria-controls="side-nav" aria-expanded="false">
    {_icon("menu", size=20)}
  </button>
  <a class="bx--header__name" href="/status">
    <span class="bx--header__name--prefix">teane</span>
  </a>
  <div class="header-actions">
    <button id="auto-refresh-toggle" type="button" class="auto-refresh-btn"
            aria-pressed="false" title="Auto-refresh every 15s">
      {_icon("renew", size=16)}<span class="auto-refresh-btn__label">Auto-refresh: off</span>
    </button>
  </div>
</header>
{_render_side_nav(active)}
<main class="bx--content">
<h2>{html.escape(title)}</h2>
{body}
</main>
</body>
</html>
"""


def _fmt_cost(value: float) -> str:
    return f"${value:.4f}" if value > 0 else "—"


def _fmt_int(value: int) -> str:
    return str(value) if value else "—"


def _esc(value: Any) -> str:
    return html.escape(str(value)) if value is not None else ""


def _agile_mode_label(workspace_path: str, cache: dict[str, str]) -> str:
    """Return "Agile" / "Waterfall" / "—" for a workspace, memoized.

    Uses :func:`harness.story_state.workspace_is_agile_managed` which
    safe-fails to False — for paths that no longer exist on disk we
    render "—" instead of a misleading "Waterfall" tag.
    """
    if not workspace_path:
        return "—"
    cached = cache.get(workspace_path)
    if cached is not None:
        return cached
    if not os.path.isdir(workspace_path):
        cache[workspace_path] = "—"
        return "—"
    try:
        from harness.story_state import workspace_is_agile_managed
        label = "Agile" if workspace_is_agile_managed(workspace_path) else "Waterfall"
    except Exception:  # noqa: BLE001
        label = "—"
    cache[workspace_path] = label
    return label


def _render_sessions(cfg: DashboardConfig) -> str:
    sessions = list_sessions(cfg)
    if not sessions:
        return _empty_state(
            icon="list",
            title="No sessions yet",
            body=(
                "Run the harness from the Run Harness page or the "
                "`teane run` CLI to populate this view."
            ),
            cta_text="Run harness",
            cta_href="/run",
        )
    log_dir = os.path.expanduser(cfg.log_dir)
    rows = []
    agile_cache: dict[str, str] = {}
    for s in sessions:
        status = "—"
        cls = "muted"
        if s.exit_code == 0:
            status, cls = "success", "ok"
        elif s.exit_code is not None:
            status, cls = f"exit {s.exit_code}", "fail"
        sid = _esc(s.session_id)
        # Phase 4.3 progress-tracker badge — surfaces alongside the
        # status column when the most recent JSONL event for this
        # session indicates the no-progress failsafe tripped.
        warn_badge = ""
        if s.exit_code is None:  # only meaningful for in-flight runs
            warn_badge = _render_progress_warn_badge(
                os.path.join(log_dir, f"{s.session_id}.jsonl"),
            )
        mode = _agile_mode_label(s.workspace_path, agile_cache)
        if mode == "Agile":
            mode_html = "<span class='bx--tag bx--tag--green'>Agile</span>"
        elif mode == "Waterfall":
            mode_html = "<span class='bx--tag'>Waterfall</span>"
        else:
            mode_html = "<span class='muted'>—</span>"
        rows.append(
            f"<tr>"
            f"<td><a href='/sessions/{sid}'>{sid}</a> "
            f"<button class='copy-btn' type='button' data-copy='{sid}' "
            f"aria-label='Copy session id'>{_icon('copy', size=14)}</button></td>"
            f"<td>{_esc(s.started_at)}</td>"
            f"<td>{_esc(s.ended_at)}</td>"
            f"<td class='{cls}'>{_esc(status)} {warn_badge}</td>"
            f"<td>{mode_html}</td>"
            f"<td class='num'>{_fmt_int(s.llm_calls)}</td>"
            f"<td class='num'>{_fmt_cost(s.total_cost_usd)}</td>"
            f"<td class='num'>{_fmt_int(s.total_input_tokens)}</td>"
            f"<td class='num'>{_fmt_int(s.total_output_tokens)}</td>"
            f"<td><span class='muted'>{_esc(s.workspace_path)}</span></td>"
            f"</tr>"
        )
    return (
        "<div class='table-wrap'><table id='sessions-table'>"
        "<thead><tr>"
        "<th data-sort='str'>session</th>"
        "<th data-sort='date'>started</th>"
        "<th data-sort='date'>ended</th>"
        "<th data-sort='str'>status</th>"
        "<th data-sort='str'>mode</th>"
        "<th class='num' data-sort='num'>calls</th>"
        "<th class='num' data-sort='num'>cost</th>"
        "<th class='num' data-sort='num'>tokens in</th>"
        "<th class='num' data-sort='num'>tokens out</th>"
        "<th data-sort='str'>workspace</th>"
        "</tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody>"
        "</table></div>"
    )


# How much of a session's log the detail page shows: the start (what it
# was asked to do) and the end (how it finished) matter most.
_DETAIL_HEAD_EVENTS = 60
_DETAIL_TAIL_EVENTS = 140


def _render_session_detail(cfg: DashboardConfig, session_id: str) -> str:
    log_path = os.path.join(os.path.expanduser(cfg.log_dir), f"{session_id}.jsonl")
    crumb = _breadcrumb([
        ("Sessions", "/sessions"),
        (session_id, None),
    ])
    if not os.path.isfile(log_path):
        return crumb + f"<p class='fail'>No log file for session {_esc(session_id)}.</p>"
    first, last, total = session_event_window(
        log_path, head=_DETAIL_HEAD_EVENTS, tail=_DETAIL_TAIL_EVENTS,
    )
    if not total:
        return crumb + f"<p class='muted'>Session {_esc(session_id)} log is empty or unparseable.</p>"
    body = [crumb]
    body.append(f"<div class='card'><h2>Events ({total})</h2>")

    def _row(evt: dict[str, Any]) -> str:
        details = {k: v for k, v in evt.items() if k not in ("event", "timestamp", "ts")}
        return (
            f"<tr><td>{_esc(_event_timestamp(evt))}</td>"
            f"<td>{_esc(evt.get('event') or '?')}</td>"
            f"<td><pre>{html.escape(json.dumps(details, indent=2, default=str))}</pre></td></tr>"
        )

    rows = [_row(e) for e in first]
    skipped = total - len(first) - len(last)
    if skipped > 0:
        rows.append(
            f"<tr><td colspan='3' class='muted'>… {skipped} events not shown "
            f"(the first {len(first)} and the last {len(last)} are) …</td></tr>"
        )
    rows += [_row(e) for e in last]
    body.append("<table><tr><th>time</th><th>event</th><th>details</th></tr>"
                + "".join(rows) + "</table>")
    body.append("</div>")
    return "".join(body)


def _render_cost(cfg: DashboardConfig) -> str:
    return f"""\
<div class='card'>
  <h2>Cumulative cost burn</h2>
  <canvas id='costChart' width='800' height='320'></canvas>
  <p id='costNote' class='muted'></p>
</div>
<script>
fetch('/api/cost-burn').then(r => r.json()).then(data => {{
  document.getElementById('costNote').textContent =
    data.sessions_counted + ' most recent session(s) counted (dashboard.sessions_max).';
  if (typeof Chart === 'undefined') {{
    document.getElementById('costNote').textContent +=
      ' The chart library could not be loaded (it comes from ' +
      {json.dumps(cfg.chart_js_url)} + '); the final total is $' +
      (data.datasets[0].data.slice(-1)[0] || 0).toFixed(4) + '.';
    return;
  }}
  const ctx = document.getElementById('costChart').getContext('2d');
  new Chart(ctx, {{
    type: 'line',
    data: data,
    options: {{
      responsive: true,
      scales: {{ y: {{ beginAtZero: true }} }},
      plugins: {{ legend: {{ position: 'top' }} }},
    }},
  }});
}});
</script>
<p class='muted'>Source: ``cost_usd`` events from every session JSONL log under {html.escape(cfg.log_dir)}.</p>
"""


def _render_schedule_jobs_card(
    cfg: DashboardConfig, *, flash: str = "",
) -> str:
    """Render the configured-jobs panel for the /schedule page.

    Reads ``schedule.jobs`` from ``config.json`` and renders one row per
    job with name / schedule expression / workspace / enabled state.
    The "Add" form below the table POSTs to the existing
    ``_handle_schedule_add`` handler (dashboard.py:3871) which already
    validates via ``add_schedule_job_to_config``.
    """
    csrf_token = resolve_csrf_token(cfg) or ""
    cfg_data = read_config_file(cfg)
    sched_section = cfg_data.get("schedule") if isinstance(cfg_data, dict) else None
    jobs = (sched_section.get("jobs") if isinstance(sched_section, dict) else None) or []
    if not isinstance(jobs, list):
        jobs = []

    flash_html = f"<div class='card ok'>{_esc(flash)}</div>" if flash else ""

    if jobs:
        rows = []
        for j in jobs:
            if not isinstance(j, dict):
                continue
            name = str(j.get("name") or "")
            sched = str(j.get("schedule") or "")
            workspace = str(j.get("workspace") or "")
            command = str(j.get("subcommand") or "build")
            enabled = bool(j.get("enabled", True))
            enabled_tag = (
                "<span class='bx--tag bx--tag--green'>enabled</span>"
                if enabled else "<span class='bx--tag'>disabled</span>"
            )
            rows.append(
                "<tr>"
                f"<td><code>{_esc(name)}</code></td>"
                f"<td><code>{_esc(sched)}</code></td>"
                f"<td><code>teane {_esc(command)}</code></td>"
                f"<td>{_esc(workspace)}</td>"
                f"<td>{enabled_tag}</td>"
                "</tr>"
            )
        table = (
            "<div class='table-wrap'><table class='w-100'>"
            "<thead><tr><th>Name</th><th>Schedule</th><th>Command</th>"
            "<th>Workspace</th><th>Enabled</th></tr></thead>"
            "<tbody>" + "".join(rows) + "</tbody></table></div>"
        )
    else:
        table = "<p class='muted'>No jobs configured yet.</p>"

    form_html = ""
    if cfg.writes_enabled:
        form_html = (
            "<h3>Add a scheduled job</h3>"
            "<form method='post' action='/schedule/jobs'>"
            f"<input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>"
            "<label class='bx--label'>Job name</label>"
            "<input class='bx--text-input' name='name' type='text' "
            "placeholder='nightly-retest' required>"
            "<label class='bx--label'>Schedule (UTC: <code>every 6h</code>, "
            "<code>hourly :15</code>, <code>daily 03:00</code>, "
            "<code>weekly mon 03:00</code>)</label>"
            "<input class='bx--text-input' name='schedule' type='text' "
            "placeholder='daily 03:00' required>"
            "<label class='bx--label'>Command</label>"
            "<select class='bx--select-input w-100' name='subcommand'>"
            + "".join(
                f"<option value='{c}'{' selected' if c == 'test' else ''}>teane {c}</option>"
                for c in ("test", "audit", "patch", "deploy", "build")
            ) +
            "</select>"
            "<p class='muted'>A <code>build</code> job deletes what the workspace "
            "holds and needs <code>-y</code> in its arguments to run unattended.</p>"
            "<label class='bx--label'>Workspace path</label>"
            "<input class='bx--text-input' name='workspace' type='text' "
            "placeholder='/path/to/repo' required>"
            "<label class='bx--label'>Prompt</label>"
            "<textarea class='bx--text-area' name='prompt' rows='3' "
            "placeholder='Optional — leave blank if the workspace already carries product_spec/'></textarea>"
            "<label class='bx--checkbox-label'>"
            "<input type='checkbox' name='enabled' value='true' checked> "
            "Enabled</label>"
            "<p><button class='bx--btn bx--btn--primary'>Add job</button></p>"
            "<p class='muted'>Config jobs run while <code>teane web start</code> is "
            "up and <code>schedule.enabled</code> is true; a new job is picked up "
            "when the dashboard restarts.</p>"
            "</form>"
        )
    return (
        f"{flash_html}"
        "<div class='card'><h2>Scheduled jobs</h2>"
        f"{table}{form_html}"
        "</div>"
    )


def _render_schedule(cfg: DashboardConfig) -> str:
    # Header: the configured-jobs panel + add-form (Phase 5.2). The
    # historical runs-history table follows below.
    jobs_card = _render_schedule_jobs_card(cfg)
    runs = list_schedule_runs(cfg, limit=200)
    if not runs:
        runs_section = (
            "<div class='card'><h2>Run history</h2>"
            "<p class='muted'>No scheduled-job runs recorded yet. "
            "Jobs run while <code>teane web start</code> is up.</p>"
            "</div>"
        )
        return jobs_card + runs_section
    rows = []
    for r in runs:
        ec = r["exit_code"]
        if ec == 0:
            cls, status = "ok", "success"
        elif ec is None:
            cls, status = "muted", "running"
        else:
            cls, status = "fail", f"exit {ec}"
        try:
            duration = None if r["duration_sec"] is None else float(r["duration_sec"])
        except (TypeError, ValueError):
            duration = None
        rows.append(
            f"<tr>"
            f"<td>{_esc(r['job_name'])}</td>"
            f"<td>{_esc(r['started_at'])}</td>"
            f"<td>{_esc(r['ended_at'])}</td>"
            f"<td class='{cls}'>{status}</td>"
            f"<td class='num'>{(f'{duration:.1f}s' if duration is not None else '—')}</td>"
            f"<td><span class='muted'>{_esc(r['log_path'])}</span></td>"
            f"</tr>"
        )
    runs_section = (
        "<div class='card'><h2>Run history</h2>"
        "<div class='table-wrap'><table id='schedule-table'>"
        "<thead><tr><th>job</th><th>started</th><th>ended</th>"
        "<th>status</th><th class='num'>duration</th><th>log</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table></div></div>"
    )
    return jobs_card + runs_section


def _render_index(cfg: DashboardConfig) -> str:
    rows = repo_index_status(cfg)
    if not rows:
        return (
            "<p class='muted'>No repo index built yet. Run "
            "<code>teane index build -w WORKSPACE</code> to populate this view.</p>"
        )
    items = []
    for r in rows:
        items.append(
            f"<tr><td><code>{_esc(r['workspace_id'])}</code></td>"
            f"<td>{_esc(r['backend'])}</td>"
            f"<td>{_esc(r['chunk_count'])}</td>"
            f"<td>{_esc(r['built_at'])}</td></tr>"
        )
    return ("<table><tr><th>workspace id</th><th>backend</th>"
            "<th>chunks</th><th>built at</th></tr>"
            + "".join(items) + "</table>")


def _render_memory(cfg: DashboardConfig) -> str:
    files = list_memory_files(cfg)
    if not files:
        return (
            "<p class='muted'>No per-repo memory files yet. The harness "
            "writes them when a session ends with "
            "<code>memory.enabled=true</code>.</p>"
        )
    rows = []
    for f in files:
        rows.append(
            f"<tr>"
            f"<td><a href='/memory/{urllib.parse.quote(f['name'])}'>{_esc(f['name'])}</a></td>"
            f"<td>{f['size']:,} bytes</td>"
            f"</tr>"
        )
    return ("<table><tr><th>file</th><th>size</th></tr>"
            + "".join(rows) + "</table>")


def _render_memory_file(cfg: DashboardConfig, name: str) -> tuple[int, str]:
    content = read_memory_file(cfg, name)
    crumb = _breadcrumb([("Memory", "/memory"), (name, None)])
    if content is None:
        return 404, crumb + "<p class='fail'>Memory file not found.</p>"
    return 200, (
        crumb
        + f"<div class='card'><h2>{_esc(name)}</h2><pre>{html.escape(content)}</pre></div>"
    )


# _render_overview / _route_overview removed in Phase 7 — the
# at-a-glance card duplicated /status content and was never wired
# into a live route.


# ---------------------------------------------------------------------------
# 5. Router  ---  one entry per (regex, handler) pair
# ---------------------------------------------------------------------------

Route = tuple[re.Pattern[str], Callable[[DashboardConfig, dict[str, str]], tuple[int, str, str]]]


def _route_sessions(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    return 200, "text/html; charset=utf-8", _layout("Sessions", _render_sessions(cfg), cfg, active="dashboards")


def _route_session_detail(cfg: DashboardConfig, params: dict[str, str]) -> tuple[int, str, str]:
    return 200, "text/html; charset=utf-8", _layout(
        f"Session {params['sid']}",
        _render_session_with_hitl(cfg, params["sid"]),
        cfg, active="dashboards",
    )


def _render_run_console_chrome(cfg: DashboardConfig, sid: str) -> str:
    """Thin top bar for the operator console: "Run console — {sid}" on
    the left, an Exited tag when the registry shows the process has
    terminated, and a Close console button that returns to /run."""
    proc = None
    try:
        proc = get_process_registry().get(sid)
    except Exception:  # noqa: BLE001
        proc = None
    status_html = ""
    if proc is not None and not proc.is_running:
        ec = proc.exit_code
        tag_class = "tag-green" if ec == 0 else "tag-red"
        status_html = (
            f"<span class='tag {tag_class} run-console-chrome__status'>"
            f"Exited (code {int(ec) if ec is not None else 0})</span>"
        )
    return (
        "<div class='run-console-chrome'>"
        f"<h2 class='run-console-chrome__title'>Run console "
        f"<code>{_esc(sid)}</code></h2>"
        f"{status_html}"
        "<a href='/run' class='bx--btn bx--btn--tertiary btn-close-console' "
        "aria-label='Close console and return to Run Harness'>"
        "<span aria-hidden='true'>&times;</span> Close console</a>"
        "</div>"
    )


def _route_run_console(cfg: DashboardConfig, params: dict[str, str]) -> tuple[int, str, str]:
    """Operator console: live cockpit for a single running (or recently
    exited) harness subprocess. Reuses ``_render_session_with_hitl`` for
    the content panels and wraps a Close-console chrome bar around them.
    Returns 404 only when neither the registry nor the on-disk session
    log knows about ``sid`` — a stale URL the operator can't act on."""
    sid = params["sid"]
    proc = None
    try:
        proc = get_process_registry().get(sid)
    except Exception:  # noqa: BLE001
        proc = None
    log_path = os.path.join(os.path.expanduser(cfg.log_dir), f"{sid}.jsonl")
    if proc is None and not os.path.isfile(log_path):
        return 404, "text/plain; charset=utf-8", f"unknown session {sid}\n"
    exited = proc is not None and not proc.is_running
    wrapper_class = "run-console run-console--exited" if exited else "run-console"
    body = (
        f"<div class='{wrapper_class}'>"
        + _render_run_console_chrome(cfg, sid)
        + _render_console_body(cfg, sid)
        + "</div>"
    )
    return 200, "text/html; charset=utf-8", _layout(
        f"Run console — {sid}", body, cfg, active="run",
    )


def _route_cost(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    return 200, "text/html; charset=utf-8", _layout("Cost burn", _render_cost(cfg), cfg, active="dashboards")


def _route_api_cost_burn(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    return 200, "application/json; charset=utf-8", json.dumps(cost_burn_series(cfg))


def _route_schedule(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    return 200, "text/html; charset=utf-8", _layout("Scheduled runs", _render_schedule(cfg), cfg, active="dashboards")


def _route_index(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    return 200, "text/html; charset=utf-8", _layout("Repo index", _render_index(cfg), cfg, active="dashboards")


def _route_memory(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    return 200, "text/html; charset=utf-8", _layout("Per-repo memory", _render_memory(cfg), cfg, active="dashboards")


def _route_memory_file(cfg: DashboardConfig, params: dict[str, str]) -> tuple[int, str, str]:
    status, body = _render_memory_file(cfg, params["name"])
    return status, "text/html; charset=utf-8", _layout(
        f"Memory · {params['name']}", body, cfg, active="dashboards",
    )


def _route_stories_index(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    from harness.dashboard_v5views import render_stories_index_page
    body = render_stories_index_page(cfg)
    return 200, "text/html; charset=utf-8", _layout(
        "Stories & coverage", body, cfg, active="dashboards",
    )


def _route_stories_workspace(cfg: DashboardConfig, params: dict[str, str]) -> tuple[int, str, str]:
    from harness.dashboard_v5views import render_stories_workspace_page
    ws = params["ws"]
    body = render_stories_workspace_page(cfg, ws)
    return 200, "text/html; charset=utf-8", _layout(
        f"Stories · {ws}", body, cfg, active="dashboards",
    )


# ---------------------------------------------------------------------------
# 5. Carbon shell — 5 top-level pages
# ---------------------------------------------------------------------------
# Body sentinel for HTTP 302. dispatch() returns one tuple; the request
# handler recognises this prefix and emits a real redirect.
_REDIRECT_SENTINEL = "__REDIRECT__"


def _route_root(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    # Consumer-first: bare `/` lands on the wizard-first Home. Phase 1
    # ships a placeholder; Phase 3 replaces it with the real 3-state
    # wizard. This route stayed pointing at /status for operator-era
    # muscle memory; that muscle memory is fine to break.
    return 302, "text/html; charset=utf-8", f"{_REDIRECT_SENTINEL}/home"


def _render_wizard_setup_step(state: Any, csrf_token: str) -> str:
    """State 1: no config yet (or missing API keys). Prompt for a
    provider and, for remote providers, an API key. Submits to
    ``/home/wizard/setup``."""
    from harness.web_wizard import DEFAULT_MODELS_BY_PROVIDER, PROVIDER_ENV_VAR

    missing = state.missing_env_vars or ()
    banner = ""
    if state.has_config and missing:
        banner = (
            "<div class='card' style='border-left:4px solid var(--t-warn)'>"
            "<div class='eyebrow' style='color:var(--t-warn)'>Config found — "
            "keys missing</div>"
            f"<p class='muted' style='margin:0'>These env vars aren't set: "
            f"<code>{html.escape(', '.join(missing))}</code>. "
            "Add a provider below to write a fresh config + sidecar.</p>"
            "</div>"
        )

    provider_options = []
    for provider in sorted(DEFAULT_MODELS_BY_PROVIDER):
        model_key = DEFAULT_MODELS_BY_PROVIDER[provider]
        env_var = PROVIDER_ENV_VAR.get(provider, "")
        note = "no API key needed (local)" if not env_var else (
            "key already set" if provider in state.providers_with_key_set
            else f"needs {env_var}"
        )
        provider_options.append(
            f"<option value='{html.escape(provider)}'>"
            f"{html.escape(provider)} · {html.escape(model_key)} · {html.escape(note)}"
            f"</option>"
        )

    return (
        "<div class='wizard stack'>"
        + banner +
        "<div class='wizard-step stack'>"
        "<div class='eyebrow'>Step 1 of 1 · Setup</div>"
        "<h3 style='margin:0'>Let's pick a provider</h3>"
        "<p class='muted'>Teane runs against any of these LLMs. Pick the one "
        "whose key you already have, or use <strong>ollama</strong> to run "
        "locally with no key at all.</p>"
        "<form method='post' action='/home/wizard/setup' class='stack'>"
        f"<input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>"
        "<label class='label' for='wiz-provider'>Provider</label>"
        f"<select class='select' id='wiz-provider' name='provider' required>"
        f"{''.join(provider_options)}</select>"
        "<label class='label' for='wiz-key'>API key <span class='muted small'>"
        "(leave empty for ollama)</span></label>"
        "<input class='input' id='wiz-key' name='api_key' type='password' "
        "autocomplete='off' placeholder='sk-... or hf_...'>"
        "<p class='help'>The key is saved to <code>~/.teane/env.sh</code> "
        "(mode 0600); run <code>source ~/.teane/env.sh</code> in a terminal "
        "to use it from the CLI. If <code>config.json</code> does not use "
        "this provider yet, its model slots are pointed at it and the "
        "previous file is kept beside it as <code>config.json.bak-&hellip;</code>. "
        "The key is never written into <code>config.json</code>.</p>"
        "<div class='cluster'>"
        "<button type='submit' class='btn btn--primary'>Save &amp; continue</button>"
        "</div>"
        "</form>"
        "</div>"
        "</div>"
    )


def _render_wizard_build_step(state: Any, csrf_token: str) -> str:
    """States 2 & 3: config OK. Renders a 'what do you want to build?'
    textarea, three starter template cards, and (in state 3) a resume
    panel below."""
    from harness.web_wizard import load_starter_templates

    templates = load_starter_templates()
    template_cards = []
    for t in templates:
        # Escape the prompt so `x-on:click` receives it safely; Alpine
        # will drop it into the textarea via a store on the wizard root.
        prompt_json = html.escape(json.dumps(t.prompt), quote=True)
        workspace_json = html.escape(json.dumps(t.suggested_workspace), quote=True)
        template_cards.append(
            "<div class='template-card' "
            f"x-on:click=\"pickTemplate({prompt_json}, {workspace_json})\">"
            f"<div class='template-card__title'>{html.escape(t.title)}</div>"
            f"<div class='muted small'>{html.escape(t.description)}</div>"
            f"<div class='eyebrow' style='color:var(--t-accent)'>"
            f"Use this template →</div>"
            "</div>"
        )
    templates_block = (
        "<div class='grid grid--3'>" + "".join(template_cards) + "</div>"
        if templates else ""
    )

    resume_block = ""
    if state.kind == "has_sessions":
        resume_block = (
            "<div class='card stack'>"
            "<div class='eyebrow'>Resume</div>"
            "<h3 style='margin:0'>Continue an existing session</h3>"
            f"<p class='muted' style='margin:0'>{state.session_count} session(s) "
            "recorded in this workspace. Head to "
            "<a href='/sessions'>Sessions</a> to pick one and resume, or "
            "start fresh above.</p>"
            "</div>"
        )

    return (
        "<div class='wizard stack' x-data=\"teaneHomeBuild()\">"
        "<div class='wizard-step stack'>"
        "<div class='eyebrow'>Build</div>"
        "<h3 style='margin:0'>What do you want to build?</h3>"
        "<p class='muted'>Describe the app in plain English. Teane will "
        "scaffold a workspace, generate the code, and run it.</p>"
        "<form method='post' action='/home/wizard/start' class='stack'>"
        f"<input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>"
        "<label class='label' for='wiz-prompt'>Prompt</label>"
        "<textarea class='textarea' id='wiz-prompt' name='prompt' rows='6' "
        "x-model='prompt' required placeholder='A Flask app that…'></textarea>"
        "<label class='label' for='wiz-workspace'>Workspace path</label>"
        "<input class='input' id='wiz-workspace' name='workspace' "
        "x-model='workspace' required placeholder='~/teane-projects/my-app'>"
        "<p class='help'>Teane will create the directory if it doesn't exist. "
        "Use an empty folder (a <code>product_spec/</code> folder is fine): a "
        "build deletes what a workspace already holds, and this page cannot "
        "ask you to confirm that. To build over existing files use the "
        "<a href='/run'>Run</a> page and choose to replace them. "
        "Nothing outside this path is touched.</p>"
        "<div class='cluster'>"
        "<button type='submit' class='btn btn--primary'>Start build</button>"
        "<span class='muted small'>Uses <code>teane build</code> under the hood.</span>"
        "</div>"
        "</form>"
        "</div>"
        + (
            "<div class='wizard-step stack'>"
            "<div class='eyebrow'>Templates</div>"
            "<h3 style='margin:0'>Or start from a template</h3>"
            "<p class='muted'>Click one to prefill the form above.</p>"
            + templates_block +
            "</div>" if templates else ""
        )
        + resume_block +
        "</div>"
    )


def _render_home(cfg: DashboardConfig, csrf_token: str = "") -> str:
    """Compute the wizard state and render whichever step is active.

    Wraps the state detection so unit tests can call this without a
    live HTTP request — csrf_token defaults to "" (rendered forms
    won't submit successfully without it, but the page still HTML-
    validates for snapshot / structure tests)."""
    from harness.web_wizard import wizard_state
    state = wizard_state(cfg)
    if state.kind == "needs_setup":
        return _render_wizard_setup_step(state, csrf_token)
    return _render_wizard_build_step(state, csrf_token)


def _route_home(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    # CSRF token for the wizard's form POSTs. The token is available
    # per-server; resolve_csrf_token is deterministic across the
    # process lifetime so a GET → POST from the same tab uses the
    # same token as the double-submit cookie.
    csrf = resolve_csrf_token(cfg) or ""
    return 200, "text/html; charset=utf-8", _layout(
        "Home", _render_home(cfg, csrf_token=csrf), cfg, active="home",
    )


def _route_status(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    return 200, "text/html; charset=utf-8", _layout(
        "View Status", _render_status(cfg), cfg, active="status",
    )


def _route_run(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    return 200, "text/html; charset=utf-8", _layout(
        "Run Harness", _render_run_harness(cfg), cfg, active="run",
    )


def _route_configure_harness(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    """Phase 6: bare /config-ui redirects to /config-ui/presets so the
    consumer-friendly picker is the default. The tree editor stays
    reachable at /config-ui/advanced for operators who want fine-grain
    control."""
    return 302, "text/html; charset=utf-8", f"{_REDIRECT_SENTINEL}/config-ui/presets"


def _route_config_advanced(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    return 200, "text/html; charset=utf-8", _layout(
        "Configure Harness · Advanced",
        _render_configure_harness(cfg),
        cfg, active="config",
    )


def _fmt_preset_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "(unset)"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        return v if v else '""'
    return json.dumps(v, default=str)


def _render_config_presets(cfg: DashboardConfig) -> str:
    """Render the three-card preset chooser + per-preset preview of
    which config keys would change. Uses the reusable Alpine
    `teanePresetChooser()` component to swap active preset without a
    page reload."""
    try:
        from harness.presets import PRESET_LABELS, preview_preset
        from harness.cli import load_raw_config
    except Exception as exc:  # noqa: BLE001
        return (
            "<div class='card'><p class='fail'>Could not load presets module: "
            f"{html.escape(str(exc))}</p></div>"
        )
    try:
        current = load_raw_config()
    except Exception as exc:  # noqa: BLE001
        current = {}
        load_err = str(exc)
    else:
        load_err = ""

    csrf_token = resolve_csrf_token(cfg) or ""
    cards: list[str] = []
    diffs: list[str] = []
    for slug in ("frugal", "balanced", "maximum_quality"):
        meta = PRESET_LABELS[slug]
        preview = preview_preset(current, slug)
        n_change = sum(1 for c in preview if c.changed)
        cards.append(
            f"<div class='preset-card' :class=\"selected === '{slug}' ? 'is-selected' : ''\" "
            f"x-on:click=\"selected = '{slug}'\">"
            f"<div class='preset-card__title'>{html.escape(meta['title'])}</div>"
            f"<div class='preset-card__meta'>{html.escape(meta['tagline'])}</div>"
            f"<div class='eyebrow' style='color:var(--t-accent)'>"
            f"{n_change} key(s) would change</div>"
            "</div>"
        )
        rows_html = []
        for change in preview:
            marker_class = "diff-add" if change.changed else "diff-ctx"
            rows_html.append(
                f"<div class='preset-diff-row {marker_class}'>"
                f"<code class='mono'>{html.escape(change.key)}</code>"
                f"<span class='muted small mono'>{html.escape(_fmt_preset_value(change.before))}</span>"
                f"<span class='mono'>→</span>"
                f"<span class='mono'>{html.escape(_fmt_preset_value(change.after))}</span>"
                "</div>"
            )
        diffs.append(
            f"<div class='preset-diff' x-show=\"selected === '{slug}'\">"
            f"<div class='eyebrow'>{html.escape(meta['title'])} preview</div>"
            + ("".join(rows_html) or "<p class='muted small'>No changes.</p>") +
            "</div>"
        )
    load_banner = ""
    if load_err:
        load_banner = (
            f"<div class='card' style='border-left:4px solid var(--t-warn)'>"
            f"<p class='muted small' style='margin:0'>Current config could not "
            f"be loaded ({html.escape(load_err)}) — the preview above compares "
            f"against an empty baseline.</p></div>"
        )
    return (
        "<div class='stack' x-data=\"{ selected: 'balanced' }\">"
        + load_banner +
        "<div class='card stack'>"
        "<div><div class='eyebrow'>Presets</div>"
        "<h3 style='margin:0'>Pick a preset</h3>"
        "<p class='muted small' style='margin:var(--t-sp-1) 0 0'>"
        "Presets overlay only the keys they name — every other value "
        "in <code>config.json</code> is preserved. "
        "For fine-grain control, use the <a href='/config-ui/advanced'>tree editor</a>."
        "</p></div>"
        "<div class='grid grid--3'>" + "".join(cards) + "</div>"
        + "".join(diffs) +
        "<form method='post' action='/config-ui/preset/apply' class='cluster'>"
        f"<input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>"
        "<input type='hidden' name='preset' :value='selected'>"
        "<button type='submit' class='btn btn--primary'>Apply preset</button>"
        "<span class='muted small' x-text=\"'Selected: ' + selected\"></span>"
        "</form>"
        "</div>"
        "</div>"
    )


def _route_config_presets(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    return 200, "text/html; charset=utf-8", _layout(
        "Configure Harness · Presets",
        _render_config_presets(cfg),
        cfg, active="config",
    )


# ---------------------------------------------------------------------------
# Phase 7: mobile-friendly single-session view
# ---------------------------------------------------------------------------
# Auth model for /m/*:
#   • Query string `?t=<token>` bootstraps a cookie, then 302 to the
#     token-less URL so the token doesn't linger in browser history.
#   • Subsequent requests present the cookie only.
#   • When bearer auth is disabled entirely (loopback, no token env
#     configured), /m/* is unauthenticated — same behaviour as every
#     other page in that mode.
# The mobile page is DELIBERATELY a stripped subset — no side nav, no
# workspace tools. It's a phone-in-your-pocket cockpit for the
# already-running session, not a way to launch new work.

_MOBILE_COOKIE_NAME = "teane_mobile_auth"


def _mobile_cookie_value(token: str) -> str:
    """What the phone's cookie holds: a digest of the bearer token, so
    the token itself never sits in a browser cookie jar."""
    import hashlib
    return hashlib.sha256(b"teane-mobile-cookie:" + token.encode("utf-8")).hexdigest()


def _render_mobile_session(cfg: DashboardConfig, session_id: str) -> str:
    """Render the mobile session page body. Reuses the same
    :func:`_render_activity_feed_and_cost` component that the desktop
    page uses, plus the pending-HITL slot (so approve/reject flows
    still work), and adds a fixed bottom bar for on-thumb navigation."""
    activity = _render_activity_feed_and_cost(cfg, session_id)
    hitl_html = _render_pending_hitl_rows(cfg, session_id)
    hitl_wrapper = (
        f"<div id='hitl-pending-slot' data-session-id='{_esc(session_id)}' "
        f"data-hitl-sse-url='/api/sessions/{_esc(session_id)}/events'>"
        f"{hitl_html}"
        f"</div>"
    )
    bottom_bar = (
        "<nav class='mobile-bottom-bar' aria-label='Mobile actions'>"
        "<a class='btn btn--ghost btn--sm btn--block' href='/home'>Home</a>"
        f"<a class='btn btn--ghost btn--sm btn--block' href='#hitl-pending-slot'>HITL</a>"
        f"<a class='btn btn--ghost btn--sm btn--block' href='/sessions/{_esc(session_id)}'>Full view</a>"
        "</nav>"
    )
    return (
        "<div class='mobile-view stack'>"
        f"<div class='eyebrow'>Session</div>"
        f"<h3 style='margin:0'>{_esc(session_id)}</h3>"
        f"{hitl_wrapper}"
        f"{activity}"
        "</div>"
        + bottom_bar
    )


def _route_mobile_session(cfg: DashboardConfig, params: dict[str, str]) -> tuple[int, str, str]:
    """The dispatch layer doesn't do auth (that's the request handler's
    job). By the time we're here, either the token was OK or auth was
    disabled entirely. All we do is render the body."""
    return 200, "text/html; charset=utf-8", _layout(
        "Session · Mobile",
        _render_mobile_session(cfg, params["sid"]),
        cfg,
        active="",  # mobile page hides the side nav via CSS on <640px
    )


def _route_dashboards(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    return 200, "text/html; charset=utf-8", _layout(
        "View Dashboards", _render_dashboards_landing(cfg), cfg, active="dashboards",
    )


def _route_docs(cfg: DashboardConfig, _params: dict[str, str]) -> tuple[int, str, str]:
    return 200, "text/html; charset=utf-8", _layout(
        "View Documents", _render_docs_landing(cfg), cfg, active="docs",
    )


def _route_docs_file(cfg: DashboardConfig, params: dict[str, str]) -> tuple[int, str, str]:
    relpath = urllib.parse.unquote(params["relpath"])
    status, body = _render_docs_file(cfg, relpath)
    title = f"Document · {relpath}" if status == 200 else "Document · not found"
    return status, "text/html; charset=utf-8", _layout(title, body, cfg, active="docs")


def _route_api_config_mtime(
    cfg: DashboardConfig, _params: dict[str, str],
) -> tuple[int, str, str]:
    """Return the current ``config.json`` mtime as JSON. The Configure
    page polls this every few seconds and shows a "config changed
    externally — Reload" banner when the value differs from the
    snapshot stamped at page-render time.

    ``mtime_ns`` is serialized as a STRING — modern nanosecond mtimes
    (~1.75e18) exceed ``Number.MAX_SAFE_INTEGER`` (~9.007e15) and lose
    precision when parsed by JavaScript's ``JSON.parse``. A string
    round-trips exactly so the JS baseline (stamped from Python's
    ``str(int)`` in the HTML) compares cleanly against the polled
    value without spuriously firing the stale banner."""
    mtime_ns = config_file_mtime_ns(cfg)
    payload = {"mtime_ns": None if mtime_ns is None else str(mtime_ns)}
    return 200, "application/json", json.dumps(payload)


def _stub_panel(label: str) -> str:
    return (
        f"<div class='card'><p class='muted'>{html.escape(label)} — "
        f"this page is the Phase 1 shell stub. Content lands in a "
        f"subsequent phase.</p></div>"
    )


def _fmt_duration(seconds: float) -> str:
    if seconds <= 0:
        return "—"
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def _status_tile(label: str, summary: dict[str, Any]) -> str:
    return (
        f"<div class='status-tile'>"
        f"<h3>{html.escape(label)}</h3>"
        f"<dl>"
        f"<dt>Completed</dt><dd>{summary['completed']}</dd>"
        f"<dt>Succeeded</dt><dd class='ok'>{summary['succeeded']}</dd>"
        f"<dt>Failed</dt><dd class='fail'>{summary['failed']}</dd>"
        f"<dt>Cumulative time</dt><dd>{_fmt_duration(summary['duration_seconds'])}</dd>"
        f"<dt>Cumulative cost</dt><dd>{_fmt_cost(summary['cost_usd'])}</dd>"
        f"</dl></div>"
    )


def _render_status(cfg: DashboardConfig) -> str:
    from datetime import datetime, timezone, timedelta

    sessions = list_sessions(cfg)
    now = datetime.now(timezone.utc)
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week_start = now - timedelta(days=7)
    month_start = now - timedelta(days=30)

    section_a = (
        "<div class='card'>"
        "<h2>Summary</h2>"
        "<div class='tile-grid'>"
        + _status_tile("Today", summarize_sessions_window(sessions, day_start, now))
        + _status_tile("Past 7 days", summarize_sessions_window(sessions, week_start, now))
        + _status_tile("Past 30 days", summarize_sessions_window(sessions, month_start, now))
        + "</div></div>"
    )

    running = list_running_sessions(cfg)
    if running:
        rows = []
        for r in running:
            rows.append(
                f"<tr>"
                f"<td><a href='/sessions/{_esc(r['session_id'])}'>{_esc(r['session_id'])}</a></td>"
                f"<td>{_esc(r['started_at'])}</td>"
                f"<td>{_esc(r['workspace_path'])}</td>"
                f"<td><span class='tag tag-gray'>{_esc(r['source'])}</span></td>"
                f"<td><a href='/sessions/{_esc(r['session_id'])}'>Open dashboard</a></td>"
                f"</tr>"
            )
        section_b_body = (
            "<div class='table-wrap'><table id='running-now-table'>"
            "<thead><tr>"
            "<th data-sort='str'>Session</th>"
            "<th data-sort='date'>Started</th>"
            "<th data-sort='str'>Workspace</th>"
            "<th data-sort='str'>Source</th>"
            "<th></th></tr></thead>"
            "<tbody>" + "".join(rows) + "</tbody></table></div>"
        )
    else:
        section_b_body = (
            "<p class='muted mb-0'>No sessions are running right now. "
            "Use <a href='/run'>Run Harness</a> to start one.</p>"
        )
    section_b = f"<div class='card'><h2>Running now</h2>{section_b_body}</div>"

    today_sessions = [
        s for s in sessions
        if (d := _parse_iso_utc(s.started_at)) is not None and d >= day_start
    ]
    if today_sessions:
        rows = []
        for s in today_sessions:
            started = _parse_iso_utc(s.started_at)
            ended = _parse_iso_utc(s.ended_at)
            if s.exit_code is None:
                status_html = "<span class='tag tag-gray'>running</span>"
                duration = "—"
            elif s.exit_code == 0:
                status_html = "<span class='tag tag-green'>succeeded</span>"
                duration = _fmt_duration((ended - started).total_seconds()) if started and ended else "—"
            else:
                status_html = f"<span class='tag tag-red'>exit {s.exit_code}</span>"
                duration = _fmt_duration((ended - started).total_seconds()) if started and ended else "—"
            rows.append(
                f"<tr>"
                f"<td><a href='/sessions/{_esc(s.session_id)}'>{_esc(s.session_id)}</a></td>"
                f"<td>{status_html}</td>"
                f"<td class='num'>{duration}</td>"
                f"<td class='num'>{_fmt_cost(s.total_cost_usd)}</td>"
                f"<td><a href='/sessions/{_esc(s.session_id)}'>Open dashboard</a></td>"
                f"</tr>"
            )
        section_c_body = (
            "<div class='table-wrap'><table id='today-runs-table'>"
            "<thead><tr>"
            "<th data-sort='str'>Session</th>"
            "<th data-sort='str'>Status</th>"
            "<th class='num' data-sort='num'>Duration</th>"
            "<th class='num' data-sort='num'>Cost</th>"
            "<th></th></tr></thead>"
            "<tbody>" + "".join(rows) + "</tbody></table></div>"
        )
    else:
        section_c_body = "<p class='muted mb-0'>No sessions started today.</p>"
    section_c = f"<div class='card'><h2>Today's runs</h2>{section_c_body}</div>"

    return section_a + section_b + section_c


def _render_run_flag_input(flag: Any, chosen: Optional[str] = None) -> str:
    """Render one CLI flag's input element. Mirrors the Carbon styling of
    the config form so the two screens feel consistent."""
    from harness.web_forms import (
        FORM_KIND_NUMBER_INT, FORM_KIND_SELECT, FORM_KIND_YES_NO,
    )
    name = html.escape(flag.field_id)
    shown = flag.default if chosen is None else chosen
    default = "" if shown is None else html.escape(str(shown))
    if flag.kind == FORM_KIND_YES_NO:
        opts = []
        for choice in ("no", "yes"):
            sel = "selected" if str(shown).lower() == choice else ""
            opts.append(f"<option value='{choice}' {sel}>{choice.capitalize()}</option>")
        return (
            f"<select class='bx--select-input w-100' name='{name}'>"
            + "".join(opts) + "</select>"
        )
    if flag.kind == FORM_KIND_SELECT:
        opts = []
        for choice in flag.choices:
            sel = "selected" if str(shown) == choice else ""
            opts.append(
                f"<option value='{html.escape(choice)}' {sel}>{html.escape(choice)}</option>"
            )
        return (
            f"<select class='bx--select-input w-100' name='{name}'>"
            + "".join(opts) + "</select>"
        )
    if flag.kind == FORM_KIND_NUMBER_INT:
        bounds = []
        if flag.min_value is not None:
            bounds.append(f"min='{flag.min_value}'")
        if flag.max_value is not None:
            bounds.append(f"max='{flag.max_value}'")
        bound_attrs = (" " + " ".join(bounds)) if bounds else ""
        return (
            f"<input class='bx--text-input w-100' type='number' step='1' name='{name}' "
            f"value='{default}'{bound_attrs}>"
        )
    # FORM_KIND_TEXT fallback.
    return (
        f"<input class='bx--text-input w-100' type='text' name='{name}' "
        f"value='{default}'>"
    )


def _render_run_flag_rows(
    subcommand: str = "build", values: Optional[dict[str, str]] = None,
) -> str:
    """CLI-flag rows for the Run Harness form table.

    When ``subcommand`` is one of {build, patch, deploy}, only the flags
    whose ``RunFlag.applies_to`` matches are rendered. ``test`` and
    ``audit`` return an empty string: they accept only a workspace.
    """
    from harness.web_forms import run_flags_for
    flags = run_flags_for(subcommand)
    rows = []
    for flag in flags:
        rows.append(
            f"<tr>"
            f"<td><label class='bx--label' for='{html.escape(flag.field_id)}'>"
            f"{html.escape(flag.label)} "
            f"<code class='muted fs-sm'>{html.escape(flag.flag)}</code>"
            f"</label></td>"
            f"<td class='muted'>{html.escape(flag.description)}</td>"
            f"<td>{_render_run_flag_input(flag, (values or {}).get(flag.field_id))}</td>"
            f"</tr>"
        )
    return "".join(rows)


def _collect_run_argv(  # noqa: ARG001 (kept for back-compat callers)
    form: dict[str, Any],
    *,
    subcommand: str = "build",
) -> tuple[list[str], list[str]]:
    """Translate the Run-page form's per-flag inputs into argv tokens
    for the given subcommand.

    Thin wrapper over
    :func:`harness.web_forms.build_subcommand_argv_from_form` so the
    request handler doesn't import the form module directly.
    """
    from harness.web_forms import build_subcommand_argv_from_form
    return build_subcommand_argv_from_form(form, subcommand=subcommand)


def _render_run_harness(cfg: DashboardConfig) -> str:
    if not cfg.writes_enabled:
        return (
            "<div class='card'><p class='muted'>Writes are disabled "
            "by <code>dashboard.writes_enabled: false</code> in "
            "<code>config.json</code>. Flip it to <code>true</code> "
            "(or remove the override — writes are on by default) to "
            "run or schedule from this page.</p></div>"
        )
    csrf_token = resolve_csrf_token(cfg) or ""

    # Per-subcommand quick-launcher bar. The richer form below is the
    # historical default-to-build flow + schedule + resume; the bar
    # links to the focused subcommand pages (Phase 2.2) for operators
    # who already know which intent (patch / deploy / test / audit)
    # they want.
    subcommand_bar = (
        "<div class='card'>"
        "<h2>Pick a subcommand</h2>"
        "<p class='muted'>Focused per-subcommand forms. "
        "The full form below defaults to <code>build</code>.</p>"
        "<div class='actions'>"
        + "".join(
            f"<a href='/run/{sub}' class='bx--btn bx--btn--tertiary'>"
            f"{_esc(_SUBCOMMAND_LABELS[sub][0])}</a>"
            for sub in ("build", "patch", "deploy", "test", "audit")
        )
        + "</div></div>"
    )

    # Pending one-shot jobs table. The schedule helper filters to
    # "due now" by default — pass a far-future cutoff to surface every
    # not-yet-consumed row, including ones scheduled for tomorrow.
    from datetime import datetime, timezone
    far_future = datetime(2999, 1, 1, tzinfo=timezone.utc)
    try:
        pending = list_pending_oneshot_jobs(db_path=cfg.web_db_path, now=far_future)
    except Exception:  # noqa: BLE001
        pending = []
    if pending:
        rows = []
        for job in pending:
            args_pretty = " ".join(html.escape(str(a)) for a in job["harness_args"])
            rows.append(
                f"<tr>"
                f"<td>{_esc(job['fire_at_utc'])}</td>"
                f"<td>{_esc(job['name'])}</td>"
                f"<td>{_esc(job['workspace'])}</td>"
                f"<td>{_esc(job['prompt'][:80])}</td>"
                f"<td><span class='tag tag-gray'>scheduled</span></td>"
                f"<td><code>{args_pretty}</code></td>"
                f"</tr>"
            )
        pending_html = (
            "<div class='table-wrap'><table id='pending-jobs-table'>"
            "<thead><tr><th>Fire at (UTC)</th><th>Name</th><th>Workspace</th>"
            "<th>Prompt</th><th>Status</th><th>Args</th></tr></thead>"
            "<tbody>" + "".join(rows) + "</tbody></table></div>"
        )
    else:
        pending_html = "<p class='muted'>No one-shot jobs scheduled.</p>"

    flag_rows = _render_run_flag_rows()
    session_picker_html = _render_session_picker(cfg)

    # The form carries TWO mutually-exclusive panels: the New-session
    # panel (workspace + prompt + flags + schedule) and the Resume panel
    # (session picker + optional workspace/prompt overrides). Switching
    # is pure CSS via the hidden radios at the top of the form — no JS
    # needed for the tab toggle itself.
    form = f"""
<div class='card'>
  <h2>Start a teane run</h2>
  <form id='run-form' method='post' action='/run/now' class='run-form'>
    <input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>
    <input type='hidden' id='fire-at-utc' name='fire_at_utc' value=''>

    <!-- Mode radios: hidden visually but drive the panel toggle below
         via CSS sibling selectors. -->
    <input type='radio' name='run_mode' id='mode-new' value='new' checked
           class='run-mode-radio'>
    <input type='radio' name='run_mode' id='mode-resume' value='resume'
           class='run-mode-radio'>

    <div class='run-tabs' role='tablist' aria-label='Session mode'>
      <label for='mode-new' class='run-tab' role='tab'>
        {_icon("add")}New session
      </label>
      <label for='mode-resume' class='run-tab' role='tab'>
        {_icon("renew")}Resume existing session
      </label>
    </div>

    <!-- NEW session panel (default) -->
    <fieldset class='run-panel run-panel--new'>
      <legend class='bx--label run-panel__legend'>New session</legend>
      <div class='field'>
        <label class='bx--label' for='workspace'>Workspace path</label>
        <div class='workspace-picker'>
          <input class='bx--text-input workspace-picker__input' id='workspace'
                 name='workspace' type='text' placeholder='/path/to/repo' required>
          <button type='button' class='bx--btn bx--btn--tertiary workspace-picker__btn'
                  id='workspace-browse-btn' aria-label='Browse for workspace folder'>
            {_icon("folder")}Browse
          </button>
        </div>
        <p class='muted fs-sm mt-2'>A valid workspace path is required.</p>
      </div>
      <input type='hidden' id='spec-file-path' name='spec_file_path' value=''>
      <div class='field'>
        <label class='bx--label' for='prompt'>Product Requirement</label>
        <textarea class='bx--text-area' id='prompt' name='prompt' rows='4'
                  placeholder='Enter your production specification here or upload a product specification document (in .txt, .md, or .pdf format)'></textarea>
        <div class='spec-upload mt-2'>
          <input type='file' id='spec-file' accept='.txt,.md,.pdf' class='hidden'>
          <button type='button' class='bx--btn bx--btn--tertiary spec-upload__btn'
                  id='spec-upload-btn'>
            {_icon("upload")}Upload product specification
          </button>
          <span class='spec-upload__name muted' id='spec-upload-name'></span>
          <button type='button' class='spec-upload__clear bx--btn bx--btn--ghost hidden'
                  id='spec-upload-clear' aria-label='Clear uploaded file'>&times;</button>
        </div>
      </div>
      <fieldset class='field-group'>
        <legend class='bx--label'>Run options</legend>
        <p class='muted mb-3'>One field per CLI flag. Leave a text/number field blank to use the harness default. Yes/No flags emit the flag only on Yes.</p>
        <div class='table-wrap'>
          <table class='w-100 run-options-table'>
            <thead><tr><th>Flag</th><th>Meaning</th><th>Value</th></tr></thead>
            <tbody>{flag_rows}</tbody>
          </table>
        </div>
      </fieldset>
      <fieldset id='schedule-fields' class='hidden field-group'>
        <legend class='bx--label'>Scheduled run</legend>
        <div class='field'>
          <label class='bx--label' for='job_name'>Job name</label>
          <input class='bx--text-input' id='job_name' name='name' type='text' placeholder='nightly retest'>
        </div>
        <div class='field flex gap-4'>
          <div class='flex-1'>
            <label class='bx--label' for='fire_date'>Date (UTC)</label>
            <input class='bx--date-picker__input' id='fire_date' type='date'>
          </div>
          <div class='flex-1'>
            <label class='bx--label' for='fire_time'>Time (UTC)</label>
            <input class='bx--time-picker__input' id='fire_time' type='time' step='60'>
          </div>
        </div>
      </fieldset>
      <div class='actions'>
        <button class='bx--btn bx--btn--primary' type='submit'
                formaction='/run/now' id='run-now-btn'>{_icon("play")}Run Now</button>
        <button class='bx--btn bx--btn--secondary' type='button' id='reveal-schedule-btn'>{_icon("calendar")}Schedule A Run</button>
        <button class='bx--btn bx--btn--primary hidden' type='submit'
                formaction='/run/schedule' id='confirm-schedule-btn'>{_icon("checkmark-filled")}Confirm Schedule</button>
      </div>
    </fieldset>

    <!-- RESUME session panel -->
    <fieldset class='run-panel run-panel--resume'>
      <legend class='bx--label run-panel__legend'>Resume existing session</legend>
      <p class='muted mb-3'>Pick a session to continue from its last checkpoint.
      Workspace is auto-detected from the checkpoint; supply an override only if
      the path moved. The optional prompt is appended to the resumed conversation.</p>
      {session_picker_html}
      <details class='mt-4'>
        <summary class='mb-3'>Optional overrides</summary>
        <div class='field'>
          <label class='bx--label' for='resume-workspace'>Workspace override (rarely needed)</label>
          <input class='bx--text-input' id='resume-workspace' name='resume_workspace' type='text'
                 placeholder='Auto-detected from checkpoint'>
        </div>
        <div class='field'>
          <label class='bx--label' for='resume-prompt'>Append prompt to resumed session</label>
          <textarea class='bx--text-area' id='resume-prompt' name='resume_prompt' rows='3'
                    placeholder='Optional — leave blank to resume without a new prompt'></textarea>
        </div>
      </details>
      <div class='actions'>
        <button class='bx--btn bx--btn--primary' type='submit'
                formaction='/run/resume' id='resume-now-btn'>{_icon("renew")}Resume Now</button>
      </div>
    </fieldset>
  </form>
</div>
<script>
(function() {{
  var reveal = document.getElementById('reveal-schedule-btn');
  var confirm = document.getElementById('confirm-schedule-btn');
  var runNow = document.getElementById('run-now-btn');
  var fields = document.getElementById('schedule-fields');
  var form = document.getElementById('run-form');
  var fireDate = document.getElementById('fire_date');
  var fireTime = document.getElementById('fire_time');
  var fireAt = document.getElementById('fire-at-utc');
  reveal.addEventListener('click', function() {{
    fields.classList.remove('hidden');
    confirm.classList.remove('hidden');
    runNow.classList.add('hidden');
    reveal.classList.add('hidden');
  }});
  form.addEventListener('submit', function(e) {{
    var submitter = e.submitter;
    if (submitter && submitter.id === 'confirm-schedule-btn') {{
      if (!fireDate.value || !fireTime.value) {{
        e.preventDefault();
        alert('Pick both a date and a time.');
        return;
      }}
      fireAt.value = fireDate.value + 'T' + fireTime.value + ':00Z';
    }}
    // Resume requires a session pick — block submission if none selected.
    if (submitter && submitter.id === 'resume-now-btn') {{
      var picked = form.querySelector("input[name='resume_session_id']:checked");
      if (!picked) {{
        e.preventDefault();
        alert('Pick a session from the list first.');
      }}
    }}
    // Run Now / Schedule both require workspace + (prompt OR uploaded
    // spec file) — surfaced inline (the inputs intentionally don't
    // carry the `required` attribute because we share the form with
    // the Resume panel which has neither field).
    if (submitter && (submitter.id === 'run-now-btn' || submitter.id === 'confirm-schedule-btn')) {{
      var ws = document.getElementById('workspace');
      var pr = document.getElementById('prompt');
      var sf = document.getElementById('spec-file-path');
      if (!ws.value.trim()) {{
        e.preventDefault();
        if (window.toast) {{ toast('Workspace path is required.', 'error'); }}
        else {{ alert('Workspace path is required.'); }}
        return;
      }}
      var hasText = pr.value.trim().length > 0;
      var hasFile = (sf && sf.value.trim().length > 0);
      if (!hasText && !hasFile) {{
        e.preventDefault();
        var msg = 'Enter a product requirement or upload a .txt/.md document.';
        if (window.toast) {{ toast(msg, 'error'); }}
        else {{ alert(msg); }}
      }}
    }}
  }});
}})();
</script>
"""

    # Currently running web-spawned harness processes. The Console link
    # opens the live cockpit (logs + chat + HITL) for each entry; the
    # operator can leave the console at any time and the registry entry
    # stays here until the subprocess exits + the terminated-TTL expires.
    try:
        running = get_process_registry().list_running()
    except Exception:  # noqa: BLE001
        running = []
    if running:
        from datetime import datetime as _dt, timezone as _tz
        running_rows = []
        for proc in running:
            started_iso = _dt.fromtimestamp(
                proc.started_at, tz=_tz.utc,
            ).strftime("%Y-%m-%d %H:%M:%S UTC")
            running_rows.append(
                "<tr>"
                f"<td><code>{_esc(proc.session_id)}</code></td>"
                f"<td>{_esc(started_iso)}</td>"
                f"<td><code>{int(proc.pid)}</code></td>"
                f"<td>{_esc(proc.workspace_path)}</td>"
                f"<td><a class='bx--btn bx--btn--tertiary bx--btn--sm' "
                f"href='/run/console/{_esc(proc.session_id)}'>"
                f"{_icon('terminal')}Console</a></td>"
                "</tr>"
            )
        running_html = (
            "<div class='table-wrap'><table id='running-runs-table'>"
            "<thead><tr><th>Session</th><th>Started</th><th>PID</th>"
            "<th>Workspace</th><th></th></tr></thead>"
            "<tbody>" + "".join(running_rows) + "</tbody></table></div>"
        )
    else:
        running_html = "<p class='muted'>No runs in progress.</p>"

    return f"""{subcommand_bar}{form}
<div class='card'>
  <h2>Currently running</h2>
  {running_html}
</div>
<div class='card'>
  <h2>Scheduled runs</h2>
  {pending_html}
</div>"""


def _render_session_picker(cfg: DashboardConfig) -> str:
    """Render the "pick a session to resume" table for the Resume panel
    on the Run Harness page.

    Each row carries a labelled radio input (``resume_session_id``) so
    submitting the form posts the chosen session id. The Delete column
    holds a per-row mini-form that POSTs to ``/sessions/{sid}/purge``
    and is OUTSIDE the surrounding Resume form (HTML forbids nested
    <form> elements) — the table renders raw in the document so the
    delete forms can be siblings of the picker, not children.

    The table opts into sort + filter via ``data-sort`` attributes
    (handled by dashboard.js' ``enhanceTable``)."""
    sessions = list_sessions(cfg)
    if not sessions:
        return (
            "<div class='card empty-state'>"
            "<p class='muted'>No sessions on disk yet. Start a new session "
            "via the <em>New session</em> tab — once it runs, it shows up "
            "here for resume.</p></div>"
        )
    rows: list[str] = []
    for s in sessions:
        sid = _esc(s.session_id)
        started = _esc(s.started_at) if s.started_at else "—"
        ended = _esc(s.ended_at) if s.ended_at else "<span class='muted'>(running)</span>"
        ws = s.workspace_path or ""
        # "App name" heuristic: basename of the workspace path. Operators
        # typically clone a repo into a directory named after the project,
        # so this works well as a quick label. Falls back to the session
        # id when no workspace is recorded.
        app = os.path.basename(ws.rstrip("/")) if ws else s.session_id
        if s.exit_code == 0:
            status = "<span class='tag tag-green'>succeeded</span>"
        elif s.exit_code is None:
            status = "<span class='tag tag-gray'>running</span>"
        else:
            status = f"<span class='tag tag-red'>exit {s.exit_code}</span>"
        radio_id = f"resume-row-{sid}"
        # Delete button: a plain <button type='button'> so it's NOT a
        # form submitter — the JS handler in dashboard.js
        # (wireSessionPurge) does a fetch POST to
        # /sessions/{sid}/purge with the CSRF header. This avoids
        # nesting a <form> inside the surrounding Resume <form> (the
        # HTML spec forbids that, and browsers handle it badly).
        delete_btn = (
            f"<button type='button' class='ct-remove session-row__delete' "
            f"data-purge-session='{sid}' "
            f"aria-label='Delete session {sid}' "
            f"title='Permanently delete this session — checkpoint + log'>"
            f"&times;</button>"
        )
        rows.append(
            f"<tr class='session-row' data-row-session='{sid}'>"
            f"<td class='session-row__pick'>"
            f"<input type='radio' name='resume_session_id' value='{sid}' "
            f"id='{radio_id}'>"
            f"</td>"
            f"<td><label for='{radio_id}' class='session-row__sid-label'>"
            f"<code>{sid}</code></label></td>"
            f"<td>{started}</td>"
            f"<td>{ended}</td>"
            f"<td><span class='muted'>{_esc(ws)}</span></td>"
            f"<td>{_esc(app)}</td>"
            f"<td>{status}</td>"
            f"<td class='session-row__delete-cell'>{delete_btn}</td>"
            f"</tr>"
        )
    return (
        "<div class='table-wrap session-picker'>"
        "<table id='resume-session-picker-table' class='session-picker__table'>"
        "<thead><tr>"
        "<th></th>"
        "<th data-sort='str'>Session ID</th>"
        "<th data-sort='date'>Created</th>"
        "<th data-sort='date'>Last update</th>"
        "<th data-sort='str'>Repo / workspace</th>"
        "<th data-sort='str'>App</th>"
        "<th data-sort='str'>Status</th>"
        "<th>Delete</th>"
        "</tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _render_field_input_new(field: Any) -> str:
    """Render one form field as a Carbon-classed input. Mirrors the
    legacy ``_render_field_input`` but reads the new ``choices`` and
    ``description`` attributes and tags inputs with ``bx--*`` classes.
    """
    from harness.web_forms import (
        FORM_KIND_CHECKBOX, FORM_KIND_JSON_DICT, FORM_KIND_JSON_LIST,
        FORM_KIND_NUMBER_FLOAT, FORM_KIND_NUMBER_INT, FORM_KIND_SELECT,
        FORM_KIND_TEXTAREA,
    )
    name_attr = html.escape(field.dotted_key)
    current = field.current_value
    if field.kind == FORM_KIND_CHECKBOX:
        checked = "checked" if current else ""
        return (
            f"<input type='checkbox' name='{name_attr}' value='1' {checked}> "
            f"<span class='muted'>(toggle)</span>"
        )
    if field.kind == FORM_KIND_SELECT:
        opts = []
        for choice in (field.choices or ()):
            sel = "selected" if str(current) == choice else ""
            opts.append(f"<option value='{html.escape(choice)}' {sel}>{html.escape(choice)}</option>")
        return f"<select class='bx--select-input' name='{name_attr}'>" + "".join(opts) + "</select>"
    if field.kind == FORM_KIND_NUMBER_INT:
        val = "" if current is None else html.escape(str(current))
        return f"<input class='bx--text-input' type='number' step='1' name='{name_attr}' value='{val}'>"
    if field.kind == FORM_KIND_NUMBER_FLOAT:
        val = "" if current is None else html.escape(str(current))
        return f"<input class='bx--text-input' type='number' step='any' name='{name_attr}' value='{val}'>"
    if field.kind in (FORM_KIND_JSON_LIST, FORM_KIND_JSON_DICT, FORM_KIND_TEXTAREA):
        if current is None:
            val = ""
        elif isinstance(current, str):
            val = current
        else:
            try:
                val = json.dumps(current, indent=2)
            except (TypeError, ValueError):
                val = str(current)
        return (
            f"<textarea class='bx--text-area' name='{name_attr}' rows='4' "
            f"style='font-family:monospace; width:100%'>{html.escape(val)}</textarea>"
        )
    # text / fallback.
    val = "" if current is None else html.escape(str(current))
    return f"<input class='bx--text-input' type='text' name='{name_attr}' value='{val}'>"


# Display-name overrides keep config-key→form-label decoupled from the
# wire format. The "dashboard" section is shown as "Web Defaults" under
# the "Harness Web" group so the wording matches the rest of the app
# (the underlying key stays ``dashboard`` for back-compat with existing
# operator configs).
_SECTION_LABEL_OVERRIDES: dict[str, str] = {
    "dashboard": "Web Defaults",
}


def _render_section_extras(
    cfg: "DashboardConfig", section_key: str, csrf_token: str,
) -> str:
    """Per-section augmentations rendered below the generic tree form.

    Currently used by Skills (list + upload + delete of ``.py`` files
    in ``user_skills_dir``) and Memory (a "New memory" inline editor
    that writes ``<memory.dir>/<name>.md``). Returns empty string for
    sections without extras."""
    if section_key == "skills":
        return _render_skills_extras(cfg, csrf_token)
    if section_key == "memory":
        return _render_memory_extras(cfg, csrf_token)
    return ""


def _render_skills_extras(cfg: "DashboardConfig", csrf_token: str) -> str:
    files = _list_user_skill_files(cfg)
    skills_dir = _resolved_user_skills_dir(cfg)
    rows: list[str] = []
    if files:
        for name in files:
            rows.append(
                "<li class='skill-file-row'>"
                f"<span class='skill-file-row__name'>{html.escape(name)}</span>"
                "<form method='post' action='/api/skills/delete' class='inline-form'>"
                f"<input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>"
                f"<input type='hidden' name='filename' value='{html.escape(name)}'>"
                "<button type='submit' class='bx--btn bx--btn--ghost skill-file-row__del' "
                "aria-label='Delete skill'>"
                f"{_icon('trash-can')}Delete</button>"
                "</form>"
                "</li>"
            )
    else:
        rows.append(
            "<li class='muted'>No user skill files yet. "
            "Upload a <code>.py</code> module that calls "
            "<code>harness.skills.register(...)</code> at import time.</li>"
        )
    return (
        "<div class='skill-files'>"
        "<h4 class='skill-files__heading'>Skill files in "
        f"<code>{html.escape(skills_dir)}</code></h4>"
        f"<ul class='skill-file-list'>{''.join(rows)}</ul>"
        "<form method='post' action='/api/skills/upload' "
        "enctype='multipart/form-data' class='skill-upload-form'>"
        f"<input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>"
        "<label class='bx--label' for='skill-upload-input'>Upload a new skill (.py)</label>"
        "<div class='skill-upload-row'>"
        "<input type='file' id='skill-upload-input' name='file' accept='.py' required>"
        "<button class='bx--btn bx--btn--secondary' type='submit'>"
        f"{_icon('upload')}Upload skill</button>"
        "</div>"
        "</form>"
        "</div>"
    )


def _render_memory_extras(cfg: "DashboardConfig", csrf_token: str) -> str:
    mem_dir = _resolved_memory_dir(cfg)
    return (
        "<div class='memory-new'>"
        "<h4 class='memory-new__heading'>Add a new memory</h4>"
        "<p class='muted fs-sm'>Writes "
        f"<code>{html.escape(mem_dir)}/&lt;name&gt;.md</code> "
        "and shows up on the <a href='/memory'>Memory page</a> immediately.</p>"
        "<form method='post' action='/api/memory/new' class='memory-new__form'>"
        f"<input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>"
        "<div class='field'>"
        "<label class='bx--label' for='memory-new-name'>Name</label>"
        "<input class='bx--text-input' id='memory-new-name' name='name' "
        "type='text' placeholder='my-memory' required>"
        "</div>"
        "<div class='field'>"
        "<label class='bx--label' for='memory-new-content'>Content (markdown)</label>"
        "<textarea class='bx--text-area' id='memory-new-content' name='content' "
        "rows='6' placeholder='Markdown memory content' required></textarea>"
        "</div>"
        "<div class='actions'>"
        "<button class='bx--btn bx--btn--primary' type='submit'>"
        f"{_icon('save')}Save memory</button>"
        "<button class='bx--btn bx--btn--secondary ct-section__cancel' "
        "type='button'>Cancel</button>"
        "</div>"
        "</form>"
        "</div>"
    )


def _render_configure_harness(cfg: DashboardConfig) -> str:
    if not cfg.writes_enabled:
        return (
            "<div class='card'><p class='muted'>Writes are disabled "
            "by <code>dashboard.writes_enabled: false</code> in "
            "<code>config.json</code>. Current values are still "
            "viewable read-only at <a href='/config'>Configuration (raw)</a>.</p></div>"
        )

    from harness.config_tree import render_model_routing, render_tree
    from harness.web_forms import _CONFIG_GROUPS

    # Load the live config so the form pre-populates with current values.
    current_config: dict[str, Any] = {}
    try:
        config_path = cfg.config_path or _config_file_path(cfg)
        if config_path and os.path.isfile(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                current_config = json.load(f) or {}
    except (OSError, json.JSONDecodeError):
        current_config = {}
    # Strip the comment-only keys (those starting with "_") — they're
    # documentation only and the harness loader drops them at startup.
    current_config = {k: v for k, v in current_config.items() if not k.startswith("_")}

    csrf_token = resolve_csrf_token(cfg) or ""
    # Snapshot the file mtime so the save handler can detect concurrent
    # external edits and the JS poller can detect them while the page
    # is open. Empty string when the file is missing — the page is
    # creating a config from scratch, so there's nothing to be stale of.
    base_mtime_ns = config_file_mtime_ns(cfg)
    base_mtime_attr = "" if base_mtime_ns is None else str(base_mtime_ns)

    # Sections inside each group that have a closed-shape schema — for
    # these we render with allow_add_keys=False so the operator doesn't
    # see misleading + Add affordances at the top level.
    closed_shape_sections: set[str] = set()
    try:
        from harness.cli import _KNOWN_NESTED_KEYS
        closed_shape_sections = set(_KNOWN_NESTED_KEYS.keys())
    except Exception:  # noqa: BLE001
        pass

    # Sorted list of model keys from the live config — used by the
    # custom model_routing renderer to populate "Model name" dropdowns.
    available_models: list[str] = sorted(
        (current_config.get("models") or {}).keys()
    )

    def _render_section_editor(section_key: str) -> str:
        """Render one top-level section as a tree-shaped form posting
        to /config-tree/<section>. Sections missing from the live
        config get an empty editor (operator can fill in defaults)."""
        live_value = current_config.get(section_key)
        # Default empty containers for known sections so a missing
        # section still renders an editable shell.
        if live_value is None:
            live_value = {} if section_key in closed_shape_sections else ""
        # Sections whose existing UI complaint was "Save button has no
        # field to save" — pre-populate the known keys so each gets an
        # editable row even on a fresh install. Strings only; booleans
        # and ints in these sections aren't affected.
        if section_key == "github" and isinstance(live_value, dict):
            for known_key in ("gh_path", "default_owner", "default_repo"):
                live_value.setdefault(known_key, "")
        if section_key == "skills" and isinstance(live_value, dict):
            live_value.setdefault("user_skills_dir", "~/.harness/user_skills")
        allow_add = section_key not in closed_shape_sections
        # model_routing gets a custom grouped renderer — Role → Primary/
        # Fallback → Model + Thinking — instead of the generic flat tree.
        # The form fields it emits still use the same __path[] flat
        # schema, so parse_tree round-trips identically.
        if section_key == "model_routing" and isinstance(live_value, dict):
            tree_html = render_model_routing(
                live_value, path=section_key,
                available_models=available_models,
            )
        else:
            tree_html = render_tree(
                live_value, path=section_key, depth=0,
                allow_add_keys=allow_add,
            )
        # Summary line: how many top-level keys/entries.
        if isinstance(live_value, dict):
            count_text = f"({len(live_value)} entr{'y' if len(live_value) == 1 else 'ies'})"
        elif isinstance(live_value, list):
            count_text = f"({len(live_value)} item{'s' if len(live_value) != 1 else ''})"
        else:
            count_text = "(scalar)"
        display_name = _SECTION_LABEL_OVERRIDES.get(section_key, section_key)
        # Extras render below the standard tree form — used by sections
        # that surface filesystem-backed assets (Skills, Memory) alongside
        # their config knobs.
        extras_html = _render_section_extras(cfg, section_key, csrf_token)
        return (
            f"<details class='ct-section' data-section='{html.escape(section_key)}'"
            f" id='section-{html.escape(section_key)}'>"
            f"<summary class='ct-section__head'>"
            f"<span class='ct-section__toggle' aria-hidden='true'>+</span>"
            f"<span class='ct-section__name'>{html.escape(display_name)}</span>"
            f"<span class='muted ml-2 fs-sm'>{count_text}</span>"
            f"</summary>"
            f"<div class='ct-section__body'>"
            f"<form method='post' action='/config-tree/{html.escape(section_key)}' "
            f"class='ct-form'>"
            f"<input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>"
            f"<input type='hidden' name='__base_mtime_ns' value='{html.escape(base_mtime_attr)}'>"
            f"<div class='ct-tree'>{tree_html}</div>"
            f"<div class='actions'>"
            f"<button class='bx--btn bx--btn--primary' type='submit'>"
            f"{_icon('save')}Save {html.escape(display_name)}</button>"
            f"<button class='bx--btn bx--btn--secondary ct-section__cancel' "
            f"type='button'>Cancel</button>"
            f"</div>"
            f"</form>"
            f"{extras_html}"
            f"</div></details>"
        )

    # Render each group from the existing _CONFIG_GROUPS so the page
    # stays organised. Any top-level key in the live config that's not
    # in any group lands in a synthesized "Other" group at the end.
    placed_sections: set[str] = set()
    group_blocks: list[str] = []
    for slug, title, section_names in _CONFIG_GROUPS:
        rendered_sections: list[str] = []
        for section_key in section_names:
            if section_key not in current_config and section_key not in closed_shape_sections \
                    and not isinstance(current_config.get(section_key), (dict, list)):
                # Section truly absent — skip in the UI (avoids noise).
                continue
            rendered_sections.append(_render_section_editor(section_key))
            placed_sections.add(section_key)
        if not rendered_sections:
            continue
        group_blocks.append(
            f"<details class='config-group' data-group='{html.escape(slug)}'>"
            f"<summary class='config-group__heading'>"
            f"<span class='config-group__toggle' aria-hidden='true'>+</span>"
            f"<span class='config-group__title'>{html.escape(title)}</span>"
            f"<span class='muted ml-2 fs-sm config-group__count'>"
            f"({len(rendered_sections)} section{'s' if len(rendered_sections) != 1 else ''})</span>"
            f"</summary>"
            f"<div class='config-group__body'>"
            + "".join(rendered_sections) +
            "</div></details>"
        )

    # Catch-all: any top-level key NOT in any group becomes "Other".
    other_sections: list[str] = []
    for section_key in sorted(current_config.keys()):
        if section_key in placed_sections:
            continue
        other_sections.append(_render_section_editor(section_key))
    if other_sections:
        group_blocks.append(
            f"<details class='config-group' data-group='other'>"
            f"<summary class='config-group__heading'>"
            f"<span class='config-group__toggle' aria-hidden='true'>+</span>"
            f"<span class='config-group__title'>Other</span>"
            f"<span class='muted ml-2 fs-sm config-group__count'>"
            f"({len(other_sections)} section{'s' if len(other_sections) != 1 else ''})</span>"
            f"</summary>"
            f"<div class='config-group__body'>"
            + "".join(other_sections) +
            "</div></details>"
        )

    # Banner placeholder driven by dashboard.js — when the poller sees
    # config.json's mtime change on disk it un-hides this card so the
    # operator knows their form values are stale.
    stale_banner = (
        "<div class='card fail config-stale-banner' "
        "id='config-stale-banner' hidden role='alert'>"
        "<p><strong>config.json was modified outside this tab.</strong> "
        "Your form values may be stale. "
        "<a href='/config-ui'>Reload the page</a> to see the latest values "
        "before saving.</p>"
        "</div>"
    )
    return (
        f"<div class='configure-page' "
        f"data-config-mtime-ns='{html.escape(base_mtime_attr)}' "
        f"data-config-mtime-poll-url='/api/config-mtime'>"
        f"{stale_banner}"
        "<div class='card'>"
        "<h2>Configuration sections</h2>"
        "<p class='muted'>Edit any value in <code>config.json</code> right here. "
        "The structure mirrors the JSON file. Collections that can grow show a "
        "<strong>+ Add</strong> button — for example, expand <em>LLM Registry → models</em> "
        "to register a new model. Save commits atomically and re-validates through "
        "the strict validator before landing.</p>"
        f"<div class='config-groups'>{''.join(group_blocks)}</div>"
        "</div>"
        "</div>"
    )


_DASHBOARD_TILES: tuple[tuple[str, str, str, str], ...] = (
    # (title, description, href, icon)
    ("View Status", "Day / week / month summary plus what's running right now.", "/status", "chart-line"),
    ("Cost burn-down", "Cumulative spend and per-call cost across every session.", "/cost", "chart-line"),
    ("Sessions list", "Every harness session on disk with exit code and token totals.", "/sessions", "list"),
    ("Stories & coverage", "Features, stories, batches and open defects for every workspace.", "/stories", "checkmark-filled"),
    ("Saved presets", "Reusable workspace + prompt + flag bundles for one-click recall.", "/run/presets", "bookmark"),
    ("Schedule", "Configured jobs + run history for the cron-driven scheduled-job daemon.", "/schedule", "calendar"),
    ("Repo index", "Status of the semantic retrieval index per workspace.", "/index", "search"),
    ("Memory list", "Per-repo memory files appended after each session.", "/memory", "document"),
)


def _render_dashboards_landing(cfg: DashboardConfig) -> str:
    tiles = []
    for title, desc, href, icon_name in _DASHBOARD_TILES:
        icon_svg = _icon(icon_name, size=24, klass="icon--lg dash-tile__icon")
        tiles.append(
            f"<div class='dash-tile'>"
            f"<a href='{html.escape(href)}'>"
            f"{icon_svg}"
            f"<div>"
            f"<h3>{html.escape(title)}</h3>"
            f"<p>{html.escape(desc)}</p>"
            f"</div>"
            f"</a></div>"
        )
    return (
        "<div class='card'>"
        "<h2>Available dashboards</h2>"
        f"<div class='tile-grid'>{''.join(tiles)}</div>"
        "</div>"
    )


_DOC_ALLOWED_EXTENSIONS = (".md", ".txt")


def _resolve_docs_dir(cfg: DashboardConfig) -> str:
    """Resolve ``cfg.docs_dir`` to an absolute path, falling back to
    ``<repo_root>/docs`` (the harness package's own docs folder) when
    the operator hasn't customised it. The fallback lets a freshly
    installed harness show its shipped docs without configuration.
    """
    raw = cfg.docs_dir.strip()
    if raw:
        return os.path.abspath(os.path.expanduser(raw))
    # Package install lives at .../harness/dashboard.py — the repo's
    # docs/ folder sits one level above.
    package_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(package_dir, os.pardir, "docs"))


def list_docs(cfg: DashboardConfig) -> list[dict[str, Any]]:
    """Files in the configured ``docs_dir`` (recursive, one level deep
    of subdirs at most). Filters to the allowed extensions. Returns
    list of ``{name, size, mtime, relpath}`` sorted by name."""
    docs_dir = _resolve_docs_dir(cfg)
    if not os.path.isdir(docs_dir):
        return []
    out: list[dict[str, Any]] = []
    for root, _dirs, files in os.walk(docs_dir):
        for filename in files:
            if not filename.lower().endswith(_DOC_ALLOWED_EXTENSIONS):
                continue
            full = os.path.join(root, filename)
            try:
                st = os.stat(full)
            except OSError:
                continue
            rel = os.path.relpath(full, docs_dir)
            out.append({
                "name": filename,
                "relpath": rel,
                "size": st.st_size,
                "mtime": st.st_mtime,
            })
    out.sort(key=lambda r: r["relpath"].lower())
    return out


def read_doc_file(cfg: DashboardConfig, relpath: str) -> Optional[tuple[str, str]]:
    """Read a doc file inside ``docs_dir`` with strict path-traversal
    guards. Returns ``(content, extension)`` or ``None`` if the file
    is missing, outside the docs root, or has a disallowed extension.
    The caller decides how to render based on the extension.
    """
    if not relpath or "\x00" in relpath:
        return None
    docs_dir = os.path.realpath(_resolve_docs_dir(cfg))
    candidate = os.path.realpath(os.path.join(docs_dir, relpath))
    # Containment check — refuse anything that escapes docs_dir, even
    # via symlinks. ``commonpath`` would also work; ``startswith`` with
    # a trailing separator is enough here.
    if not (candidate == docs_dir or candidate.startswith(docs_dir + os.sep)):
        return None
    ext = os.path.splitext(candidate)[1].lower()
    if ext not in _DOC_ALLOWED_EXTENSIONS:
        return None
    if not os.path.isfile(candidate):
        return None
    try:
        with open(candidate, "r", encoding="utf-8", errors="replace") as f:
            return f.read(), ext
    except OSError:
        return None


def render_markdown_minimal(text: str) -> str:
    """A small, stdlib-only Markdown → HTML converter for the docs
    viewer. Handles ATX headings (``# h1`` … ``###### h6``), fenced
    code blocks (```` ``` ````), unordered/ordered lists, inline
    ``code``, ``**bold**``, ``*italic*``, ``[link](url)``, blockquotes,
    horizontal rules, and paragraphs. Escapes all user content before
    inline rendering. Not CommonMark-strict; sufficient for the docs
    we ship.
    """
    lines = text.splitlines()
    out: list[str] = []
    in_code = False
    code_buf: list[str] = []
    code_lang = ""
    list_kind: Optional[str] = None  # "ul" | "ol" | None
    para_buf: list[str] = []

    def flush_para() -> None:
        if para_buf:
            out.append("<p>" + _md_inline(" ".join(para_buf)) + "</p>")
            para_buf.clear()

    def flush_list() -> None:
        nonlocal list_kind
        if list_kind is not None:
            out.append(f"</{list_kind}>")
            list_kind = None

    for raw_line in lines:
        line = raw_line.rstrip("\n")
        if in_code:
            if line.strip().startswith("```"):
                escaped = html.escape("\n".join(code_buf))
                lang = f' class="language-{html.escape(code_lang)}"' if code_lang else ""
                out.append(f"<pre><code{lang}>{escaped}</code></pre>")
                code_buf.clear()
                code_lang = ""
                in_code = False
            else:
                code_buf.append(line)
            continue
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_para()
            flush_list()
            in_code = True
            code_lang = stripped[3:].strip()
            continue
        if not stripped:
            flush_para()
            flush_list()
            continue
        if stripped in ("---", "***", "___"):
            flush_para()
            flush_list()
            out.append("<hr>")
            continue
        heading_match = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading_match:
            flush_para()
            flush_list()
            level = len(heading_match.group(1))
            out.append(f"<h{level}>{_md_inline(heading_match.group(2))}</h{level}>")
            continue
        ul_match = re.match(r"^[-*+]\s+(.*)$", stripped)
        ol_match = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if ul_match:
            flush_para()
            if list_kind != "ul":
                flush_list()
                out.append("<ul>")
                list_kind = "ul"
            out.append(f"<li>{_md_inline(ul_match.group(1))}</li>")
            continue
        if ol_match:
            flush_para()
            if list_kind != "ol":
                flush_list()
                out.append("<ol>")
                list_kind = "ol"
            out.append(f"<li>{_md_inline(ol_match.group(2))}</li>")
            continue
        if stripped.startswith(">"):
            flush_para()
            flush_list()
            out.append(f"<blockquote>{_md_inline(stripped.lstrip('>').strip())}</blockquote>")
            continue
        flush_list()
        para_buf.append(stripped)
    if in_code:  # unterminated fence — render what we have
        escaped = html.escape("\n".join(code_buf))
        out.append(f"<pre><code>{escaped}</code></pre>")
    flush_para()
    flush_list()
    return "\n".join(out)


_MD_SAFE_URL = re.compile(
    r"https?://[^\s\"'<>]+"                 # absolute http(s)
    r"|/(?!/)[^\s\"'<>:]*"                  # same-site path (not //host)
    r"|#[\w\-]*"                            # anchor
    r"|[A-Za-z0-9_.\-][A-Za-z0-9_./\-]*(?:#[\w\-]*)?"  # relative path, no scheme
)


def _md_inline(text: str) -> str:
    """Inline markdown: escape first, then apply code/bold/italic/link
    on the escaped string. Order matters — code spans first so backtick
    content isn't re-interpreted."""
    escaped = html.escape(text)
    # Inline `code`. Capture is greedy-safe because we limit to backtick
    # pairs on the same line.
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    # Links [text](url). The WHOLE url must be http(s), a same-site path,
    # an anchor, or a plain relative path. A prefix test is not enough:
    # "javascript:alert(1)" starts with letters a relative path may start
    # with. The text is already html-escaped, so no raw quote can end the
    # attribute early.
    def _link(m: "re.Match[str]") -> str:
        text_part, url = m.group(1), m.group(2)
        if _MD_SAFE_URL.fullmatch(url):
            rel = ' rel="noopener noreferrer"' if url.startswith("http") else ""
            return f'<a href="{url}"{rel}>{text_part}</a>'
        return m.group(0)
    escaped = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link, escaped)
    # Bold **x** before italic *x* so ** doesn't get consumed as italic.
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    return escaped


def _fmt_size(n: int) -> str:
    for unit in ("B", "KiB", "MiB"):
        if n < 1024:
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} {unit}"
        n /= 1024  # type: ignore[assignment]
    return f"{n:.1f} GiB"


def _render_docs_landing(cfg: DashboardConfig) -> str:
    docs = list_docs(cfg)
    docs_dir = _resolve_docs_dir(cfg)
    if not docs:
        return (
            f"<div class='card'>"
            f"<h2>Documents</h2>"
            f"<p class='muted'>No documents found in <code>{_esc(docs_dir)}</code>. "
            f"Set <code>dashboard.docs_dir</code> in config.json to point at a folder of "
            f"<code>.md</code> or <code>.txt</code> files.</p>"
            f"</div>"
        )
    from datetime import datetime, timezone
    rows = []
    for doc in docs:
        modified = datetime.fromtimestamp(doc["mtime"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        href = "/docs/" + urllib.parse.quote(doc["relpath"])
        rows.append(
            f"<tr>"
            f"<td><a href='{href}'>{_icon('document')}{_esc(doc['relpath'])}</a></td>"
            f"<td class='num'>{_fmt_size(int(doc['size']))}</td>"
            f"<td>{modified}</td>"
            f"</tr>"
        )
    return (
        f"<div class='card'>"
        f"<h2>Documents</h2>"
        f"<p class='muted'>Source: <code>{_esc(docs_dir)}</code></p>"
        "<div class='table-wrap'><table id='docs-table'>"
        "<thead><tr><th>Document</th><th class='num'>Size</th><th>Modified (UTC)</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table></div>"
        "</div>"
    )


def _render_docs_file(cfg: DashboardConfig, relpath: str) -> tuple[int, str]:
    result = read_doc_file(cfg, relpath)
    if result is None:
        return 404, "<p class='fail'>Document not found.</p>"
    content, ext = result
    if ext == ".md":
        rendered = render_markdown_minimal(content)
        body = f"<div class='card markdown-body'>{rendered}</div>"
    else:
        body = f"<div class='card'><pre>{html.escape(content)}</pre></div>"
    crumb = _breadcrumb([("Documents", "/docs"), (relpath, None)])
    return 200, crumb + body


_ROUTES: list[Route] = [
    (re.compile(r"^/?$"), _route_root),
    (re.compile(r"^/sessions/?$"), _route_sessions),
    (re.compile(r"^/sessions/(?P<sid>[A-Za-z0-9_.\-]+)/?$"), _route_session_detail),
    (re.compile(r"^/cost/?$"), _route_cost),
    (re.compile(r"^/api/cost-burn/?$"), _route_api_cost_burn),
    (re.compile(r"^/api/config-mtime/?$"), _route_api_config_mtime),
    (re.compile(r"^/schedule/?$"), _route_schedule),
    (re.compile(r"^/index/?$"), _route_index),
    (re.compile(r"^/memory/?$"), _route_memory),
    (re.compile(r"^/memory/(?P<name>[A-Za-z0-9_.\-]+\.md)$"), _route_memory_file),
    (re.compile(r"^/stories/?$"), _route_stories_index),
    (re.compile(r"^/stories/(?P<ws>[A-Za-z0-9_.\-]+)/?$"), _route_stories_workspace),
    # Carbon shell — 5 new top-level pages. Each renders a stub in Phase 1.
    (re.compile(r"^/home/?$"), _route_home),
    (re.compile(r"^/status/?$"), _route_status),
    (re.compile(r"^/run/?$"), _route_run),
    # Phase 6 IA: presets is the new default; advanced tree editor is
    # a sibling. Order matters — the more-specific paths must precede
    # the parent to avoid the parent's regex swallowing them.
    # Phase 7: mobile session view. Auth handled inline in the
    # request handler (query-string-once → cookie) BEFORE dispatch
    # reaches this route.
    (re.compile(r"^/m/(?P<sid>[A-Za-z0-9_.\-]+)/?$"), _route_mobile_session),
    (re.compile(r"^/config-ui/presets/?$"), _route_config_presets),
    (re.compile(r"^/config-ui/advanced/?$"), _route_config_advanced),
    (re.compile(r"^/config-ui/?$"), _route_configure_harness),
    (re.compile(r"^/dashboards/?$"), _route_dashboards),
    (re.compile(r"^/docs/?$"), _route_docs),
    # Doc detail — relpath allows subdirs (e.g. notes/a.md) but the
    # read_doc_file containment check rejects traversal regardless.
    (re.compile(r"^/docs/(?P<relpath>[A-Za-z0-9_./\-]+\.(?:md|txt))$"), _route_docs_file),
]


def dispatch(
    cfg: DashboardConfig, path: str,
) -> tuple[int, str, str]:
    """Pure function: given a URL path, return (status, content_type, body).

    Exposed so tests can exercise routes without standing up an actual
    HTTP server.
    """
    parsed = urllib.parse.urlparse(path)
    decoded = urllib.parse.unquote(parsed.path)
    for pattern, handler in _ROUTES:
        match = pattern.match(decoded)
        if match:
            # Query-string values reach the handler too (``?workspace=``,
            # ``?preset=``, ``?path=``); they were dropped, so the preset
            # "Use" link, the test-prerequisite banner and the traceability
            # page all rendered as if no query had been sent. A name in the
            # URL path wins over a query parameter of the same name.
            params = {
                k: v[-1] for k, v in
                urllib.parse.parse_qs(parsed.query, keep_blank_values=True).items()
            }
            params.update(match.groupdict())
            return handler(cfg, params)
    return 404, "text/html; charset=utf-8", _layout(
        "Not found",
        "<p class='fail'>404 — no route matches this path.</p>",
        cfg,
    )


# ---------------------------------------------------------------------------
# 6. Server
# ---------------------------------------------------------------------------

def make_request_handler(
    cfg: DashboardConfig, expected_token: Optional[str],
    *,
    csrf_token: Optional[str] = None,
) -> type[http.server.BaseHTTPRequestHandler]:
    """Construct a request handler class closed over the live config
    and tokens. Factory rather than a class attribute so tests can
    spin up multiple handlers with different settings."""

    if csrf_token is None:
        csrf_token = resolve_csrf_token(cfg)

    # The webhook always has a secret. Left empty in config, a random one
    # is made for this boot and put back on ``cfg`` so every run this
    # dashboard starts is handed it (the spawners export it as
    # HARNESS_HITL_WEBHOOK_SECRET). Without one anybody who can reach the
    # port could post fake prompts or hold threads.
    if not cfg.hitl_webhook_secret:
        cfg.hitl_webhook_secret = _secrets.token_hex(32)

    class _Handler(http.server.BaseHTTPRequestHandler):
        # Idle sockets are dropped (StreamRequestHandler applies this).
        timeout = cfg.request_timeout_seconds
        _head_only = False

        # Quieter access logs — the harness's logging subsystem owns
        # the noisy channel.
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            logger.debug("[dashboard] %s - %s", self.client_address[0], format % args)

        def _send(self, status: int, content_type: str, body: Any,
                   *, extra_headers: Optional[dict[str, str]] = None,
                   cache_control: str = "no-store") -> None:
            # Accept str (UTF-8 encoded) or bytes (binary-safe). Static
            # assets need bytes for fonts/icons/favicons; the rest of
            # the app keeps emitting strings.
            data = body if isinstance(body, (bytes, bytearray)) else str(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("X-Content-Type-Options", "nosniff")
            # No other site may frame the dashboard (click-jacking), and
            # no <base>/<object> tricks.
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "frame-ancestors 'none'; object-src 'none'; base-uri 'self'",
            )
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self._head_only:
                return
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _guard_host(self) -> bool:
            """Refuse a Host header that is not this server (DNS
            rebinding). True when the request may continue."""
            if host_header_allowed(
                cfg, self.headers.get("Host"), has_token=expected_token is not None,
            ):
                return True
            self._send(403, "text/plain; charset=utf-8",
                       "403: Host header not allowed (see dashboard.allowed_hosts)\n")
            return False

        # ---- Auth helpers -------------------------------------------------

        def _is_authed(self) -> tuple[bool, str]:
            # Either the normal bearer header OR the mobile-auth cookie
            # (bootstrapped via one-shot /m/<sid>?t=<token>). A write
            # authenticated by the cookie still needs the CSRF pair, and
            # the cookie is SameSite=Strict.
            if expected_token is not None:
                cookie_val = None
                for raw in (self.headers.get("Cookie") or "").split(";"):
                    if "=" not in raw:
                        continue
                    k, v = raw.split("=", 1)
                    if k.strip() == _MOBILE_COOKIE_NAME:
                        cookie_val = v.strip()
                        break
                if cookie_val and _ct_equal(cookie_val, _mobile_cookie_value(expected_token)):
                    return True, "ok (mobile cookie)"
            auth = check_auth(expected_token, self.headers.get("Authorization"))
            return auth.ok, auth.detail

        def _try_mobile_query_bootstrap(self) -> bool:
            """If the incoming GET is `/m/<sid>?t=<token>` and the token
            matches, set the mobile-auth cookie and 302 to the URL
            without the token. Returns True when the redirect was
            served (caller should return immediately)."""
            if expected_token is None:
                return False
            parsed = urllib.parse.urlparse(self.path)
            decoded = urllib.parse.unquote(parsed.path)
            if not decoded.startswith("/m/"):
                return False
            q = urllib.parse.parse_qs(parsed.query)
            token = (q.get("t") or [""])[0]
            if not token:
                return False
            if not _ct_equal(token, expected_token):
                return False
            # Strip the token from the URL so it doesn't linger in
            # browser history. Preserve any other query params. The path
            # was percent-decoded above; encode it again so a %0d%0a in
            # the request cannot become a header line.
            other = {k: v for k, v in q.items() if k != "t"}
            new_query = urllib.parse.urlencode(other, doseq=True)
            new_path = urllib.parse.quote(decoded, safe="/") + (
                f"?{new_query}" if new_query else ""
            )
            self.send_response(302)
            self.send_header("Location", new_path)
            # The cookie holds a value derived from the token, never the
            # token. Path=/ because the phone page also calls /api and
            # /sessions routes.
            self.send_header(
                "Set-Cookie",
                f"{_MOBILE_COOKIE_NAME}={_mobile_cookie_value(expected_token)}; "
                f"Path=/; SameSite=Strict; HttpOnly; Max-Age=86400",
            )
            self.send_header("Content-Length", "0")
            self.end_headers()
            return True

        def _is_csrf_ok(self) -> tuple[bool, str]:
            cookie = None
            for raw in (self.headers.get("Cookie") or "").split(";"):
                if "=" not in raw:
                    continue
                k, v = raw.split("=", 1)
                if k.strip() == "csrf_token":
                    cookie = v.strip()
                    break
            outcome = check_csrf(csrf_token, self.headers.get("X-CSRF-Token"), cookie)
            return outcome.ok, outcome.detail

        def _csrf_set_cookie_header(self) -> Optional[str]:
            if csrf_token is None:
                return None
            # SameSite=Strict + HttpOnly off (JS needs to read it for the
            # double-submit pattern). For host-only localhost this is fine.
            return f"csrf_token={csrf_token}; Path=/; SameSite=Strict"

        # ---- Static assets -----------------------------------------------

        def _maybe_serve_static(self) -> bool:
            """If the request is for a static asset, serve it and return
            True. Otherwise return False so do_GET falls through to the
            normal routing."""
            parsed = urllib.parse.urlparse(self.path)
            decoded = urllib.parse.unquote(parsed.path)
            if decoded == "/favicon.ico":
                relpath = "favicon.ico"
            elif decoded.startswith("/static/"):
                relpath = decoded[len("/static/"):]
            else:
                return False
            status, ctype, data = _serve_static(cfg, relpath)
            # Long cache for assets so reloads are cheap; ETag/version
            # busting can come later if we start mutating files in place.
            cache = "public, max-age=3600" if status == 200 else "no-store"
            self._send(status, ctype, data, cache_control=cache)
            return True

        # ---- GET ----------------------------------------------------------

        def do_GET(self) -> None:  # noqa: N802 — stdlib API
            # Static assets (css/js/icons/fonts/favicon) ship outside the
            # auth gate so they render correctly on the 401 page itself
            # and so air-gap mirrors don't need a token. They're public
            # by design: nothing in static_dir is sensitive.
            if not self._guard_host():
                return
            if self._maybe_serve_static():
                return
            # Phase 7: mobile bearer-via-querystring bootstrap. Handles
            # the very first hit from a printed URL by exchanging the
            # token for a cookie, then 302s to the token-less URL.
            if self._try_mobile_query_bootstrap():
                return
            ok, detail = self._is_authed()
            if not ok:
                self._send(401, "text/plain; charset=utf-8", f"401 unauthorized: {detail}\n")
                return
            # /api/browse needs query-string access that the route table
            # doesn't propagate, so it's handled inline here.
            parsed_url = urllib.parse.urlparse(self.path)
            if urllib.parse.unquote(parsed_url.path) == "/api/browse":
                q = urllib.parse.parse_qs(parsed_url.query)
                requested = (q.get("path", [""])[0] or "").strip()
                status, ctype, body = _browse_response(requested)
                self._send(status, ctype, body)
                return
            # /api/workspace-file — the CR-DEFECT-* files of `teane test`. Lives
            # here (not in the dispatch table) so binary bodies don't
            # round-trip through dispatch's str-only typing.
            if urllib.parse.unquote(parsed_url.path) == "/api/workspace-file":
                from harness.cli import load_raw_config
                from harness.dashboard_workspace import workspace_file_payload
                q = urllib.parse.parse_qs(parsed_url.query)
                ws = (q.get("workspace", [""])[0] or "").strip()
                rp = (q.get("relpath", [""])[0] or "").strip()
                try:
                    cr_dir = str(load_raw_config().get("change_requests_dir") or "")
                except Exception:  # noqa: BLE001 — an unreadable config: the usual folder
                    cr_dir = ""
                status, ctype, body = workspace_file_payload(
                    ws, rp, change_requests_dir=cr_dir or "change_requests")
                self._send(status, ctype, body)
                return
            # /workspaces/<app>/traceability also takes ?path= so route
            # it inline; the dispatch table only carries path segments,
            # not query params.
            traceability_match = re.match(
                r"^/workspaces/(?P<app>[A-Za-z0-9_.\-]+)/traceability/?$",
                urllib.parse.unquote(parsed_url.path),
            )
            if traceability_match:
                q = urllib.parse.parse_qs(parsed_url.query)
                workspace_path = (q.get("path", [""])[0] or "").strip()
                params = {
                    "app": traceability_match.group("app"),
                    "path": workspace_path,
                }
                status, ctype, body = _route_workspace_traceability(cfg, params)
                extra = {}
                cookie = self._csrf_set_cookie_header()
                if cookie:
                    extra["Set-Cookie"] = cookie
                self._send(status, ctype, body, extra_headers=extra)
                return
            try:
                status, ctype, body = dispatch(cfg, self.path)
            except Exception:  # noqa: BLE001
                logger.exception("[dashboard] handler error")
                status, ctype, body = (500, "text/plain; charset=utf-8",
                                       "500 internal error\n")
            # SSE sentinel — stream instead of buffering.
            if ctype == "text/event-stream" and body.startswith("__SSE_STDOUT__"):
                session_id = body[len("__SSE_STDOUT__"):]
                self._stream_sse(session_id, mode="stdout")
                return
            if ctype == "text/event-stream" and body.startswith("__SSE__"):
                session_id = body[len("__SSE__"):]
                self._stream_sse(session_id)
                return
            # 302 redirect sentinel (used by `/` → `/status`).
            if status == 302 and body.startswith(_REDIRECT_SENTINEL):
                target = body[len(_REDIRECT_SENTINEL):] or "/status"
                self.send_response(302)
                self.send_header("Location", target)
                self.send_header("Content-Length", "0")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            extra = {}
            cookie = self._csrf_set_cookie_header()
            if cookie:
                extra["Set-Cookie"] = cookie
            self._send(status, ctype, body, extra_headers=extra)

        def do_HEAD(self) -> None:  # noqa: N802
            # Same routing and headers as GET, no body.
            self._head_only = True
            self.do_GET()

        # ---- SSE ----------------------------------------------------------

        def _stream_sse(self, session_id: str, *, mode: str = "events") -> None:
            log_dir = os.path.expanduser(cfg.log_dir)
            if mode == "stdout":
                source = os.path.join(log_dir, f"{session_id}.jsonl.stdout")
                generator = tail_session_stdout(source, follow=True, replay_lines=cfg.sse_replay_lines)
            else:
                source = os.path.join(log_dir, f"{session_id}.jsonl")
                generator = tail_session_events(source, follow=True, replay_lines=cfg.sse_replay_lines)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            if self._head_only:
                return
            try:
                for evt in generator:
                    line = "data: " + json.dumps(evt, default=str) + "\n\n"
                    self.wfile.write(line.encode("utf-8"))
                    self.wfile.flush()
                # Close marker.
                self.wfile.write(b"event: close\ndata:\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:  # noqa: BLE001
                logger.exception("[dashboard] SSE stream error")

        # ---- POST ---------------------------------------------------------

        def do_POST(self) -> None:  # noqa: N802 — stdlib API
            # /hitl/webhook is the only POST that uses a shared secret
            # rather than CSRF (the harness's HttpChannel POSTs to it).
            parsed = urllib.parse.urlparse(self.path)
            path = urllib.parse.unquote(parsed.path)
            if not self._guard_host():
                return
            # A browser tells the server which page sent a POST. Only
            # this server's own pages may; the harness and curl send no
            # Origin at all.
            if not origin_allowed(self.headers.get("Origin"), self.headers.get("Host")):
                self._send(403, "text/plain; charset=utf-8", "403: cross-origin request\n")
                return
            if path == "/hitl/webhook" or path.startswith("/hitl/webhook?"):
                self._handle_hitl_webhook(parsed)
                return

            # All other writes: bearer + CSRF.
            ok, detail = self._is_authed()
            if not ok:
                self._send(401, "text/plain", f"401: {detail}\n")
                return
            ok, detail = self._is_csrf_ok()
            if not ok:
                self._send(403, "text/plain", f"403: {detail}\n")
                return

            length = self._content_length()
            if length is None:
                return
            raw = self.rfile.read(length) if length > 0 else b""
            content_type = self.headers.get("Content-Type") or ""

            # Multipart uploads go through the dedicated dispatch path so
            # the file bytes survive parsing. Everything else stays on
            # the legacy urlencoded path.
            if "multipart/form-data" in content_type.lower():
                try:
                    fields, files = _parse_multipart_body(raw, content_type)
                except ValueError as exc:
                    self._send(400, "text/plain", f"upload rejected: {exc}\n")
                    return
                self._dispatch_multipart(path, fields, files)
                return

            form = _parse_form_body(raw)

            # Route the POST to the right handler.
            self._dispatch_write(path, form)

        def _content_length(self) -> Optional[int]:
            """The declared body size, or None after answering 400/413.
            The cap is checked BEFORE reading, so a huge declared body is
            never pulled into memory."""
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self._send(400, "text/plain", "400: bad Content-Length\n")
                return None
            if length < 0:
                self._send(400, "text/plain", "400: bad Content-Length\n")
                return None
            if length > cfg.max_request_bytes:
                self._send(
                    413, "text/plain",
                    f"413: body of {length} bytes is over "
                    f"dashboard.max_request_bytes ({cfg.max_request_bytes})\n",
                )
                return None
            return length

        def _dispatch_write(self, path: str, form: dict[str, Any]) -> None:
            # /config-tree/<section> — the new tree-shaped editor.
            m = re.match(r"^/config-tree/(?P<section>[A-Za-z0-9_]+)/?$", path)
            if m:
                self._handle_config_tree_save(m.group("section"), form)
                return
            # /config/<section> legacy POST removed in Phase 7 — the
            # /config-tree/<section> tree editor replaced it. Bookmarks
            # to the old path land in the dispatch fall-through 404.
            # /memory/<name>
            m = re.match(r"^/memory/(?P<name>[A-Za-z0-9_.\-]+\.md)$", path)
            if m:
                self._handle_memory_save(m.group("name"), form)
                return
            # /run/now (legacy — defaults to subcommand="build")
            if path == "/run/now":
                self._handle_run_now(form)
                return
            # /run/presets/* — Phase 5.1 preset CRUD.
            if path in ("/run/presets/save", "/run/presets/save/"):
                self._handle_preset_save(form)
                return
            if path in ("/run/presets/delete", "/run/presets/delete/"):
                self._handle_preset_delete(form)
                return
            # /run/<subcommand> — Phase 2.2 per-subcommand handlers.
            # Five focused forms (build / patch / deploy / test / audit)
            # POST here. /run/now stays as the back-compat alias.
            m = re.match(
                r"^/run/(?P<sub>build|patch|deploy|test|audit)/?$", path,
            )
            if m:
                self._handle_run_subcommand(m.group("sub"), form)
                return
            # /run/resume
            if path == "/run/resume":
                self._handle_run_resume(form)
                return
            # /run/schedule
            if path == "/run/schedule":
                self._handle_run_schedule(form)
                return
            # /sessions/<sid>/cancel
            m = re.match(r"^/sessions/(?P<sid>[A-Za-z0-9_.\-]+)/cancel/?$", path)
            if m:
                self._handle_cancel(m.group("sid"))
                return
            # /sessions/<sid>/purge — wipe everything: checkpoint rows
            # + JSONL log. Mirrors `teane purge --session-id`.
            m = re.match(r"^/sessions/(?P<sid>[A-Za-z0-9_.\-]+)/purge/?$", path)
            if m:
                self._handle_session_purge(m.group("sid"))
                return
            # /sessions/<sid>/note
            m = re.match(r"^/sessions/(?P<sid>[A-Za-z0-9_.\-]+)/note/?$", path)
            if m:
                self._handle_note(m.group("sid"), form)
                return
            # /sessions/<sid>/hitl/answer
            m = re.match(r"^/sessions/(?P<sid>[A-Za-z0-9_.\-]+)/hitl/answer/?$", path)
            if m:
                self._handle_hitl_answer(m.group("sid"), form)
                return
            # /schedule/jobs
            if path in ("/schedule/jobs", "/schedule/jobs/"):
                self._handle_schedule_add(form)
                return
            # /api/skills/delete — urlencoded form with filename field.
            if path == "/api/skills/delete":
                self._handle_api_skills_delete(form)
                return
            # /api/memory/new — urlencoded form with name + content.
            if path == "/api/memory/new":
                self._handle_api_memory_new(form)
                return
            # /home/wizard/setup — Phase 3 first-run wizard config write.
            if path in ("/home/wizard/setup", "/home/wizard/setup/"):
                self._handle_wizard_setup(form)
                return
            # /home/wizard/start — Phase 3 wizard-driven `teane build`.
            if path in ("/home/wizard/start", "/home/wizard/start/"):
                self._handle_wizard_start(form)
                return
            # /config-ui/preset/apply — Phase 6 preset overlay.
            if path in ("/config-ui/preset/apply", "/config-ui/preset/apply/"):
                self._handle_config_preset_apply(form)
                return
            self._send(404, "text/plain", "404 not found\n")

        def _dispatch_multipart(
            self,
            path: str,
            fields: dict[str, str],
            files: dict[str, tuple[str, bytes]],
        ) -> None:
            """Route multipart POSTs introduced by the configure-page +
            run-page overhaul (product-spec upload, user-skills upload).
            Returns 404 for any path not explicitly recognised."""
            if path == "/api/upload-spec":
                self._handle_api_upload_spec(fields, files)
                return
            if path == "/api/skills/upload":
                self._handle_api_skills_upload(fields, files)
                return
            self._send(404, "text/plain", "404 not found\n")

        # ---- Write handlers ----------------------------------------------

        # _handle_config_save (legacy /config/<section> POST) removed in
        # Phase 7 — the /config-ui tree editor + /config-tree/<section>
        # POST replaced it.

        def _handle_config_tree_save(
            self, section_name: str, form: dict[str, Any],
        ) -> None:
            """Save a top-level config section submitted by the tree
            editor. The form payload carries ``__path[]`` / ``__type[]``
            / ``__value[]`` arrays that :func:`parse_tree` rebuilds into
            the original nested shape. The reconstructed root is itself
            a dict whose only top-level key is ``section_name`` — we
            extract that value and hand it to ``write_config_section_atomic``."""
            from harness.config_tree import TreeParseError, parse_tree
            try:
                rebuilt = parse_tree(form)
            except TreeParseError as exc:
                self._send(
                    400, "text/html; charset=utf-8",
                    _layout(
                        f"Config · {section_name}",
                        f"<div class='card'><p class='fail'>"
                        f"Could not parse form: {html.escape(str(exc))}</p>"
                        f"<p><a href='/config-ui'>Back to Configure Harness</a></p>"
                        f"</div>",
                        cfg, active="config",
                    ),
                )
                return
            # ``rebuilt`` is the section dict (or list/scalar); the
            # paths the renderer emits are all prefixed with the section
            # name, so rebuilt looks like ``{section_name: <value>}``.
            if isinstance(rebuilt, dict):
                if section_name not in rebuilt:
                    # Nothing for this section came in (an empty or
                    # hand-made POST). Saving {} would wipe the section.
                    self._send(
                        400, "text/plain; charset=utf-8",
                        f"no fields for {section_name!r} were submitted; "
                        f"nothing saved. Reload the page and save again.\n",
                    )
                    return
                section_value = rebuilt[section_name]
            else:
                section_value = rebuilt
            base_mtime_ns = _extract_base_mtime_ns(form)
            if base_mtime_ns is None:
                # The page always sends the version it was drawn from. A
                # save without it could silently overwrite a newer file.
                self._send(
                    400, "text/plain; charset=utf-8",
                    "the form carries no __base_mtime_ns (the version of "
                    "config.json it was drawn from); reload the page and save again.\n",
                )
                return
            ok, msg = write_config_section_atomic(
                cfg, section_name, section_value,
                expected_base_mtime_ns=base_mtime_ns,
            )
            if not ok:
                # Re-render the page with the failure surfaced as a flash.
                # Stale-write conflicts get a 409 + plain message so the
                # operator immediately understands "reload, don't retry".
                body = _render_configure_harness(cfg)
                if msg.startswith(CONFIG_STALE_MARKER):
                    plain = msg[len(CONFIG_STALE_MARKER):].strip()
                    fail_card = (
                        f"<div class='card fail'><p>"
                        f"Save of <code>{html.escape(section_name)}</code> rejected: "
                        f"{html.escape(plain)}</p></div>"
                    )
                    status_code = 409
                else:
                    fail_card = (
                        f"<div class='card'><p class='fail'>"
                        f"Save of <code>{html.escape(section_name)}</code> failed: "
                        f"{html.escape(msg)}</p></div>"
                    )
                    status_code = 400
                self._send(
                    status_code, "text/html; charset=utf-8",
                    _layout("Configure Harness", fail_card + body, cfg, active="config"),
                )
                return
            try:
                append_audit(
                    db_path=cfg.web_db_path, action="config_tree_save",
                    target=section_name,
                    detail=json.dumps(_redact_secrets_for_audit(section_value), default=str)[:4096],
                )
            except Exception:  # noqa: BLE001
                pass
            # PRG: redirect with ?saved=<section> so the toast surfaces
            # on the next render (wireToastFromQuery in dashboard.js).
            self.send_response(303)
            self.send_header(
                "Location",
                f"/config-ui?saved={urllib.parse.quote(section_name)}",
            )
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def _handle_memory_save(self, name: str, form: dict[str, Any]) -> None:
            content = form.get("content")
            if isinstance(content, list):
                content = content[-1] if content else ""
            ok, msg = write_memory_file(cfg, name, str(content or ""))
            status = 200 if ok else 400
            flash = "Saved." if ok else f"Save failed: {msg}"
            body_status, body = _render_memory_edit(cfg, name, csrf_token, flash=flash)
            self._send(status if body_status == 200 else body_status,
                       "text/html; charset=utf-8",
                       _layout(f"Memory · {name}", body, cfg))

        def _handle_run_now(self, form: dict[str, Any]) -> None:
            """Legacy /run/now POST → dispatches to ``build``.

            The rich Run-page form predates the per-subcommand routes;
            it lives at /run and POSTs here. New per-subcommand forms
            (/run/build, /run/patch, ...) POST to ``/run/<subcommand>``
            and share the same handler via ``_handle_run_subcommand``.
            """
            self._handle_run_subcommand("build", form)

        def _handle_preset_save(self, form: dict[str, Any]) -> None:
            """POST /run/presets/save — capture current run form as a preset.

            Stores the operator-supplied name + workspace + prompt and
            the argv that ``build_subcommand_argv_from_form`` would
            emit for the form's ``subcommand`` field. The subcommand
            token is prepended to ``harness_args`` (convention) so the
            preset list's "Use" link can deep-link to the right
            ``/run/<subcommand>`` page.
            """
            name = str(form.get("preset_name") or "").strip()
            if not name:
                self._send(
                    400, "text/plain",
                    "preset_name required (give it a memorable label "
                    "before saving)\n",
                )
                return
            import re as _re
            if not _re.fullmatch(r"[A-Za-z0-9._\-]{1,64}", name):
                self._send(
                    400, "text/plain",
                    "preset name must match [A-Za-z0-9._-]{1,64}\n",
                )
                return
            subcommand = str(form.get("subcommand") or "build").strip()
            from harness.dashboard_runlike import is_valid_subcommand
            if not is_valid_subcommand(subcommand):
                self._send(400, "text/plain", f"unknown subcommand: {subcommand}\n")
                return
            workspace = str(form.get("workspace") or "").strip()
            prompt = str(form.get("prompt") or "").strip()
            extra_args, flag_errors = _collect_run_argv(form, subcommand=subcommand)
            if flag_errors:
                self._send(
                    400, "text/plain",
                    "invalid run options:\n  - " + "\n  - ".join(flag_errors) + "\n",
                )
                return
            # Convention: subcommand is the first arg so the preset
            # round-trips through `Use` back to /run/<subcommand>.
            harness_args = [subcommand] + list(extra_args)
            try:
                save_run_preset(
                    db_path=cfg.web_db_path, name=name,
                    workspace=workspace, prompt=prompt,
                    harness_args=harness_args,
                )
            except ValueError as exc:
                self._send(400, "text/plain", f"{exc}\n")
                return
            except Exception as exc:  # noqa: BLE001
                self._send(500, "text/plain", f"save failed: {exc}\n")
                return
            try:
                append_audit(
                    db_path=cfg.web_db_path, action="preset_save",
                    target=name, detail=f"subcommand={subcommand}",
                )
            except Exception:  # noqa: BLE001
                pass
            self.send_response(303)
            self.send_header("Location", "/run/presets")
            self.end_headers()

        def _handle_preset_delete(self, form: dict[str, Any]) -> None:
            """POST /run/presets/delete — drop a saved preset by name."""
            name = str(form.get("name") or "").strip()
            if not name:
                self._send(400, "text/plain", "name required\n")
                return
            try:
                delete_run_preset(db_path=cfg.web_db_path, name=name)
            except Exception as exc:  # noqa: BLE001
                self._send(500, "text/plain", f"delete failed: {exc}\n")
                return
            try:
                append_audit(
                    db_path=cfg.web_db_path, action="preset_delete",
                    target=name, detail="",
                )
            except Exception:  # noqa: BLE001
                pass
            self.send_response(303)
            self.send_header("Location", "/run/presets")
            self.end_headers()

        def _handle_run_subcommand(
            self, subcommand: str, form: dict[str, Any],
        ) -> None:
            """Launch a ``teane <subcommand>`` subprocess from a POSTed
            Run-page form.

            Validates the workspace, prompt (skipped for ``audit``),
            and per-flag values; reserves the workspace against
            parallel runs; spawns via
            ``harness.dashboard_runlike.spawn_harness_subcommand``; and
            redirects to the live console.
            """
            from harness.dashboard_runlike import (
                is_valid_subcommand, spawn_harness_subcommand,
            )
            if not is_valid_subcommand(subcommand):
                self._send(400, "text/plain", f"unknown subcommand: {subcommand}\n")
                return

            workspace = str(form.get("workspace") or "").strip()
            prompt = str(form.get("prompt") or "").strip()
            spec_file_path = str(form.get("spec_file_path") or "").strip()
            if not workspace:
                self._send(400, "text/plain", "workspace required\n")
                return
            workspace_resolved = os.path.abspath(os.path.expanduser(workspace))
            if not os.path.isdir(workspace_resolved):
                self._send(
                    400, "text/plain",
                    f"workspace not found: {workspace}\n",
                )
                return
            workspace = workspace_resolved

            from harness.web_forms import PROMPTLESS_SUBCOMMANDS
            wants_prompt = subcommand not in PROMPTLESS_SUBCOMMANDS
            if wants_prompt and not prompt and not spec_file_path:
                self._send(
                    400, "text/plain",
                    "Provide a product requirement: either enter text or "
                    "upload a .txt/.md document.\n",
                )
                return
            if prompt and len(prompt) > _RUN_PROMPT_MAX_CHARS:
                self._send(
                    400, "text/plain",
                    f"prompt too long ({len(prompt)} chars; "
                    f"max {_RUN_PROMPT_MAX_CHARS})\n",
                )
                return

            # `teane test` needs a deployed image that is not out of date.
            # Block early so the operator doesn't spawn a doomed run
            # whose first action is to exit with "prereq_failed".
            if subcommand == "test":
                try:
                    from harness.flow_state import check_test_prereqs
                    ok, reason = check_test_prereqs(workspace)
                    if not ok:
                        self._send(
                            409, "text/plain",
                            f"Test prerequisites not met: {reason}\n",
                        )
                        return
                except Exception:  # noqa: BLE001
                    # flow_state failure is non-fatal — fall through and
                    # let the harness re-check.
                    pass

            # Block parallel runs against the same workspace — the
            # pipelines aren't designed to interleave two concurrent
            # sessions safely. Atomic reservation closes the TOCTOU
            # where two concurrent POSTs both pass the check
            # (audit §1.10).
            reg = get_process_registry()
            if not reg.acquire_pending(workspace):
                self._send(
                    409, "text/plain",
                    f"A run is already in progress for {workspace}. "
                    f"Try again once that cycle completes.\n",
                )
                return
            try:
                extra_args, flag_errors = _collect_run_argv(form, subcommand=subcommand)
                if flag_errors:
                    self._send(400, "text/plain",
                               "invalid run options:\n  - " + "\n  - ".join(flag_errors) + "\n")
                    return
                # When the operator both uploads a spec AND enters text, the
                # text rides along as a sibling ``web_input.md`` inside the
                # same ``product_spec/`` folder so the harness consolidator
                # picks up both inputs.
                if wants_prompt and spec_file_path and prompt:
                    try:
                        _write_web_input_sidecar(workspace, prompt)
                    except OSError as exc:
                        logger.warning("[run] failed to write web_input.md: %s", exc)
                try:
                    spawn_prompt = (
                        prompt or "(see product_spec/)" if wants_prompt else ""
                    )
                    wp = spawn_harness_subcommand(
                        cfg, subcommand=subcommand,
                        workspace=workspace,
                        prompt=spawn_prompt,
                        extra_args=extra_args,
                    )
                except Exception as exc:  # noqa: BLE001
                    self._send(500, "text/plain", f"spawn failed: {exc}\n")
                    return
                self.send_response(303)
                self.send_header("Location", f"/run/console/{wp.session_id}")
                self.end_headers()
            finally:
                # Once the spawn has registered the WebProcess, the
                # has_running_for_workspace check will see it; release
                # the reservation so future runs can still be blocked
                # by the registered entry, not by a stale pending flag.
                reg.release_pending(workspace)

        def _handle_run_resume(self, form: dict[str, Any]) -> None:
            """Resume an existing checkpointed session. The form carries
            ``resume_session_id`` (required), plus optional ``workspace``
            override and ``prompt`` appendix. We spawn the same way
            ``cmd_resume`` would, and the dashboard tracks it via the
            existing process registry."""
            session_id = str(form.get("resume_session_id") or "").strip()
            if not session_id:
                self._send(400, "text/plain", "resume_session_id required\n")
                return
            if not is_valid_session_id(session_id):
                self._send(400, "text/plain", "not a valid session id\n")
                return
            if not os.path.isfile(os.path.join(
                os.path.expanduser(cfg.log_dir), f"{session_id}.jsonl",
            )):
                self._send(404, "text/plain", f"no session {session_id}\n")
                return
            # Workspace/prompt are optional; the resume CLI auto-detects
            # workspace from the checkpoint if omitted. The Resume-panel
            # inputs carry their own field names (``resume_workspace`` /
            # ``resume_prompt``) so they don't collide with the New-session
            # panel's ``workspace`` / ``prompt`` fields inside the same
            # <form> — duplicated names would parse as a list and break
            # both flows.
            workspace = str(form.get("resume_workspace") or "").strip() or None
            prompt = str(form.get("resume_prompt") or "").strip() or None
            if workspace:
                workspace_resolved = os.path.abspath(os.path.expanduser(workspace))
                if not os.path.isdir(workspace_resolved):
                    self._send(
                        400, "text/plain",
                        f"workspace not found: {workspace}\n",
                    )
                    return
                workspace = workspace_resolved
            if prompt and len(prompt) > _RUN_PROMPT_MAX_CHARS:
                self._send(
                    400, "text/plain",
                    f"prompt too long ({len(prompt)} chars; "
                    f"max {_RUN_PROMPT_MAX_CHARS})\n",
                )
                return
            reg = get_process_registry()
            running = reg.get(session_id)
            if running is not None and running.is_running:
                self._send(409, "text/plain",
                           f"session {session_id} is already running\n")
                return
            # Same one-run-per-workspace rule as a new run. Without a
            # workspace override the CLI reads it from the checkpoint,
            # so only the override can be reserved here.
            if workspace and not reg.acquire_pending(workspace):
                self._send(
                    409, "text/plain",
                    f"A run is already in progress for {workspace}. "
                    f"Try again once that cycle completes.\n",
                )
                return
            try:
                wp = spawn_harness_resume(
                    cfg, session_id=session_id,
                    workspace=workspace, prompt=prompt,
                )
            except Exception as exc:  # noqa: BLE001
                self._send(500, "text/plain", f"resume spawn failed: {exc}\n")
                return
            finally:
                if workspace:
                    reg.release_pending(workspace)
            self.send_response(303)
            self.send_header("Location", f"/run/console/{wp.session_id}")
            self.end_headers()

        def _handle_wizard_setup(self, form: dict[str, Any]) -> None:
            """Phase 3: /home/wizard/setup — accept provider + API key,
            save the key to ~/.teane/env.sh and, if the config does not
            already use that provider, route its models there, then
            redirect back to /home (which will now render the build
            step). The existing config is changed in place, never
            replaced."""
            from harness.web_wizard import apply_wizard_choice
            provider = str(form.get("provider") or "").strip().lower()
            api_key = str(form.get("api_key") or "")
            if not provider:
                self._send(400, "text/plain", "provider required\n")
                return
            result = apply_wizard_choice(
                provider=provider,
                api_key=api_key,
                dashboard_cfg=cfg,
            )
            if not result.ok:
                self._send(400, "text/plain", f"wizard setup failed: {result.error}\n")
                return
            logger.info(
                "[wizard] setup applied: provider=%s config=%s env_sh=%s",
                provider, result.config_path, result.env_sh_path or "-",
            )
            self.send_response(303)
            self.send_header("Location", "/home?saved=1")
            self.end_headers()

        def _handle_config_preset_apply(self, form: dict[str, Any]) -> None:
            """Phase 6: /config-ui/preset/apply — overlay the named
            preset onto ``config.json`` and 303 back to /config-ui."""
            from harness.cli import _get_global_config_path
            from harness.presets import apply_preset
            preset = str(form.get("preset") or "").strip().lower()
            if not preset:
                self._send(400, "text/plain", "preset required\n")
                return
            config_path = _get_global_config_path()
            result = apply_preset(preset, config_path=config_path)
            if not result.ok:
                self._send(400, "text/plain", f"apply failed: {result.error}\n")
                return
            logger.info(
                "[preset] applied %r; %d key(s) changed",
                preset, len(result.changed_keys),
            )
            try:
                append_audit(
                    db_path=cfg.web_db_path, action="preset_apply",
                    target=preset,
                    detail=f"keys={','.join(result.changed_keys)}",
                )
            except Exception:  # noqa: BLE001
                pass
            self.send_response(303)
            self.send_header(
                "Location", f"/config-ui/presets?saved={urllib.parse.quote(preset)}",
            )
            self.end_headers()

        def _handle_wizard_start(self, form: dict[str, Any]) -> None:
            """Phase 3: /home/wizard/start — spawn `teane build` from
            the wizard prompt + workspace. Creates the workspace dir
            (with parents) if it doesn't exist yet — consumers won't
            pre-create empty directories."""
            from harness.dashboard_runlike import spawn_harness_subcommand
            prompt = str(form.get("prompt") or "").strip()
            workspace = str(form.get("workspace") or "").strip()
            if not prompt:
                self._send(400, "text/plain", "prompt required\n")
                return
            if not workspace:
                self._send(400, "text/plain", "workspace required\n")
                return
            if len(prompt) > _RUN_PROMPT_MAX_CHARS:
                self._send(
                    400, "text/plain",
                    f"prompt too long ({len(prompt)} chars; "
                    f"max {_RUN_PROMPT_MAX_CHARS})\n",
                )
                return
            workspace_resolved = os.path.expanduser(workspace)
            if not os.path.isdir(workspace_resolved):
                try:
                    os.makedirs(workspace_resolved, exist_ok=True)
                except OSError as exc:
                    self._send(
                        400, "text/plain",
                        f"could not create workspace {workspace!r}: {exc}\n",
                    )
                    return
            try:
                holds = sorted(
                    e for e in os.listdir(workspace_resolved)
                    if e != "product_spec" and not e.startswith(".")
                )
            except OSError:
                holds = []
            if holds:
                self._send(
                    409, "text/plain",
                    f"{workspace} already holds files ({', '.join(holds[:5])}"
                    f"{', ...' if len(holds) > 5 else ''}). A build deletes "
                    f"them, and this page cannot ask you to confirm. Use an "
                    f"empty folder, or start the build from the Run page and "
                    f"choose to replace existing content.\n",
                )
                return
            reg = get_process_registry()
            if not reg.acquire_pending(workspace_resolved):
                self._send(
                    409, "text/plain",
                    f"A run is already in progress for {workspace}. "
                    f"Try again once it completes.\n",
                )
                return
            try:
                try:
                    wp = spawn_harness_subcommand(
                        cfg,
                        subcommand="build",
                        workspace=workspace_resolved,
                        prompt=prompt,
                    )
                except Exception as exc:  # noqa: BLE001
                    self._send(500, "text/plain", f"spawn failed: {exc}\n")
                    return
                self.send_response(303)
                self.send_header("Location", f"/sessions/{wp.session_id}")
                self.end_headers()
            finally:
                reg.release_pending(workspace_resolved)

        def _handle_run_schedule(self, form: dict[str, Any]) -> None:
            from datetime import datetime as _dt, timedelta as _td
            workspace = str(form.get("workspace") or "").strip()
            prompt = str(form.get("prompt") or "").strip()
            spec_file_path = str(form.get("spec_file_path") or "").strip()
            fire_raw = str(form.get("fire_at_utc") or "").strip()
            name = str(form.get("name") or "web-oneshot").strip() or "web-oneshot"
            # Name validation: the value lands inside HARNESS_JOB_NAME which
            # the schedule daemon exports to operator-supplied shell hooks.
            # A name containing shell-metacharacters would be expanded by
            # `/bin/sh -c <hook>` when the hook references the env var
            # unquoted (a common pattern). Audit §3.4.
            import re as _re
            if not _re.fullmatch(r"[A-Za-z0-9._-]{1,64}", name):
                self._send(
                    400, "text/plain",
                    "name must match [A-Za-z0-9._-]{1,64}; got: " + name[:64] + "\n",
                )
                return
            subcommand = str(form.get("subcommand") or "build").strip()
            from harness.dashboard_runlike import is_valid_subcommand
            if not is_valid_subcommand(subcommand):
                self._send(400, "text/plain", f"unknown subcommand: {subcommand}\n")
                return
            if not workspace or not fire_raw:
                self._send(400, "text/plain", "workspace and fire_at_utc required\n")
                return
            workspace = os.path.abspath(os.path.expanduser(workspace))
            if not os.path.isdir(workspace):
                self._send(400, "text/plain", f"workspace not found: {workspace}\n")
                return
            from harness.web_forms import PROMPTLESS_SUBCOMMANDS
            wants_prompt = subcommand not in PROMPTLESS_SUBCOMMANDS
            if prompt and len(prompt) > _RUN_PROMPT_MAX_CHARS:
                self._send(
                    400, "text/plain",
                    f"prompt too long ({len(prompt)} chars; "
                    f"max {_RUN_PROMPT_MAX_CHARS})\n",
                )
                return
            if wants_prompt and not prompt and not spec_file_path:
                self._send(
                    400, "text/plain",
                    "Provide a product requirement: either enter text or "
                    "upload a .txt/.md document.\n",
                )
                return
            try:
                fire_at = _dt.fromisoformat(fire_raw.replace("Z", "+00:00"))
                if fire_at.tzinfo is None:
                    from datetime import timezone as _tz
                    fire_at = fire_at.replace(tzinfo=_tz.utc)
            except ValueError as exc:
                self._send(400, "text/plain", f"fire_at_utc invalid: {exc}\n")
                return
            from datetime import timezone as _tz2
            if fire_at <= _dt.now(_tz2.utc):
                self._send(
                    400, "text/plain",
                    "fire_at_utc is in the past; pick a time after now (UTC).\n",
                )
                return
            # Block back-to-back schedules — two jobs landing on the same
            # daemon tick can race on the same workspace or saturate the
            # subprocess pool. The window matches the 10-minute spacing
            # the configure-page overhaul surfaces in the UI hint.
            try:
                conflicts = find_oneshot_jobs_near(
                    db_path=cfg.web_db_path,
                    fire_at_utc=fire_at, window_minutes=10,
                )
            except Exception:  # noqa: BLE001 — DB issues shouldn't take the form down
                conflicts = []
            if conflicts:
                suggested = (fire_at + _td(minutes=10)).isoformat(timespec="seconds")
                clash = conflicts[0].get("fire_at_utc", "")
                self._send(
                    409, "text/plain",
                    f"A run is already scheduled at {clash} (within 10 "
                    f"minutes of {fire_at.isoformat(timespec='seconds')}). "
                    f"Pick a time at least 10 minutes apart, e.g. {suggested}.\n",
                )
                return
            extra_args, flag_errors = _collect_run_argv(form, subcommand=subcommand)
            if flag_errors:
                self._send(400, "text/plain",
                           "invalid run options:\n  - " + "\n  - ".join(flag_errors) + "\n")
                return
            if wants_prompt and spec_file_path and prompt:
                try:
                    _write_web_input_sidecar(workspace, prompt)
                except OSError as exc:
                    logger.warning("[schedule] failed to write web_input.md: %s", exc)
            try:
                row_id = add_oneshot_job(
                    db_path=cfg.web_db_path, name=name,
                    fire_at_utc=fire_at, workspace=workspace,
                    prompt=(prompt or "(see product_spec/)") if wants_prompt else "",
                    harness_args=extra_args,
                    subcommand=subcommand,
                )
            except Exception as exc:  # noqa: BLE001
                self._send(500, "text/plain", f"enqueue failed: {exc}\n")
                return
            try:
                append_audit(db_path=cfg.web_db_path, action="run_schedule",
                             target=str(row_id),
                             detail=f"{subcommand} fire_at={fire_at.isoformat()}")
            except Exception:  # noqa: BLE001
                pass
            self.send_response(303)
            self.send_header("Location", "/schedule")
            self.end_headers()

        # ---- New file-upload + browser endpoints --------------------------

        def _handle_api_upload_spec(
            self,
            fields: dict[str, str],
            files: dict[str, tuple[str, bytes]],
        ) -> None:
            """Persist an uploaded product-spec document under
            ``<workspace>/product_spec/``. The form carries the
            workspace path (mandatory) plus the file part. Only ``.txt``
            and ``.md`` filenames are accepted — anything else returns
            400 so the JS surfaces a toast."""
            workspace = (fields.get("workspace") or "").strip()
            if not workspace:
                self._send(400, "text/plain", "workspace required\n")
                return
            file_part = files.get("file")
            if file_part is None:
                self._send(400, "text/plain", "missing file part\n")
                return
            filename, data = file_part
            saved_path, err = _persist_product_spec(workspace, filename, data)
            if err is not None:
                self._send(400, "text/plain", f"{err}\n")
                return
            try:
                append_audit(
                    db_path=cfg.web_db_path, action="spec_upload",
                    target=workspace,
                    detail=f"path={saved_path} bytes={len(data)}",
                )
            except Exception:  # noqa: BLE001
                pass
            payload = json.dumps({"ok": True, "saved_as": saved_path})
            self._send(200, "application/json; charset=utf-8", payload)

        def _handle_api_skills_upload(
            self,
            fields: dict[str, str],
            files: dict[str, tuple[str, bytes]],
        ) -> None:
            """Drop an uploaded ``.py`` skill into the configured user
            skills directory. The directory is created if missing."""
            file_part = files.get("file")
            if file_part is None:
                self._send(400, "text/plain", "missing file part\n")
                return
            filename, data = file_part
            saved_path, err = _persist_user_skill(cfg, filename, data)
            if err is not None:
                self._send(400, "text/plain", f"{err}\n")
                return
            try:
                append_audit(
                    db_path=cfg.web_db_path, action="skill_upload",
                    target=saved_path, detail=f"bytes={len(data)}",
                )
            except Exception:  # noqa: BLE001
                pass
            self.send_response(303)
            self.send_header("Location", "/config-ui#skills")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _handle_api_skills_delete(self, form: dict[str, Any]) -> None:
            filename = str(form.get("filename") or "").strip()
            removed, err = _delete_user_skill(cfg, filename)
            if err is not None:
                self._send(400, "text/plain", f"{err}\n")
                return
            try:
                append_audit(
                    db_path=cfg.web_db_path, action="skill_delete",
                    target=removed, detail="",
                )
            except Exception:  # noqa: BLE001
                pass
            self.send_response(303)
            self.send_header("Location", "/config-ui#skills")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _handle_api_memory_new(self, form: dict[str, Any]) -> None:
            name = str(form.get("name") or "").strip()
            content = str(form.get("content") or "")
            saved_path, err = _persist_new_memory(cfg, name, content)
            if err is not None:
                self._send(400, "text/plain", f"{err}\n")
                return
            try:
                append_audit(
                    db_path=cfg.web_db_path, action="memory_new",
                    target=saved_path, detail=f"bytes={len(content.encode('utf-8'))}",
                )
            except Exception:  # noqa: BLE001
                pass
            self.send_response(303)
            self.send_header("Location", "/config-ui#memory")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _handle_cancel(self, session_id: str) -> None:
            ok = cancel_session(session_id)
            if not ok:
                self._send(404, "text/plain", "no live process for that session\n")
                return
            try:
                append_audit(db_path=cfg.web_db_path, action="cancel",
                             target=session_id, detail="SIGTERM")
            except Exception:  # noqa: BLE001
                pass
            self.send_response(303)
            self.send_header("Location", "/live")
            self.end_headers()

        def _handle_session_purge(self, session_id: str) -> None:
            """Wipe ``session_id`` completely from harness memory:
            checkpoint rows in the SQLite store + the JSONL log file
            on disk. Mirrors ``teane purge --session-id <id>``.

            If the session is currently running, SIGTERM the process
            first and wait briefly for it to exit before purging — a
            running session would re-create the log file we just
            deleted.
            """
            import shlex as _shlex
            import subprocess as _sub
            import time as _time

            # 1. Stop the live process if any. cancel_session is a no-op
            # when the session isn't running, so this is safe either way.
            cancelled = cancel_session(session_id)
            if cancelled:
                # Give the process a brief grace period to flush + exit.
                for _ in range(20):  # up to 2s
                    entry = get_process_registry().get(session_id)
                    if entry is None or not entry.is_running:
                        break
                    _time.sleep(0.1)

            # 2. Spawn `teane purge --session-id <id>` synchronously
            # and pass --yes so it doesn't try to read from stdin. We
            # block until the subprocess returns so the redirect lands
            # an up-to-date list back at the operator.
            #
            # Resolve the harness binary to an absolute path via
            # shutil.which so an attacker who can write to an earlier
            # directory in PATH (``./harness`` if cwd is in PATH, a
            # writable ~/bin entry) can't shadow our binary and gain RCE
            # in the dashboard's privilege. Audit §3.6.
            from harness.dashboard_runlike import resolve_binary
            try:
                harness_bin = resolve_binary()
            except FileNotFoundError as exc:
                self._send(500, "text/plain", f"cannot purge: {exc}\n")
                return
            argv = [harness_bin, "purge", "--session-id", session_id]
            try:
                proc = _sub.run(
                    argv, capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=30,
                )
            except _sub.TimeoutExpired:
                self._send(
                    504, "text/plain",
                    f"purge timed out (>30s) for session {session_id}\n",
                )
                return
            except FileNotFoundError:
                self._send(
                    500, "text/plain",
                    "harness CLI not on PATH — cannot run purge\n",
                )
                return

            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()
                self._send(
                    500, "text/plain",
                    f"purge failed (exit {proc.returncode}): {detail or 'no detail'}\n",
                )
                return

            try:
                append_audit(
                    db_path=cfg.web_db_path, action="session_purge",
                    target=session_id,
                    detail=f"argv={_shlex.join(argv)} exit=0",
                )
            except Exception:  # noqa: BLE001
                pass

            # PRG: redirect to the Run page with the Resume tab
            # pre-selected and a toast telling the operator what just
            # happened. dashboard.js' wireToastFromQuery surfaces it.
            saved_msg = f"deleted+session+{session_id}"
            self.send_response(303)
            self.send_header(
                "Location",
                f"/run?mode=resume&saved={urllib.parse.quote(saved_msg)}",
            )
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def _handle_note(self, session_id: str, form: dict[str, Any]) -> None:
            note = str(form.get("note") or "").strip()
            if not note:
                self._send(400, "text/plain", "note required\n")
                return
            try:
                queue_chat_note(db_path=cfg.web_db_path, session_id=session_id, note=note)
            except Exception as exc:  # noqa: BLE001
                self._send(500, "text/plain", f"queue failed: {exc}\n")
                return
            self.send_response(303)
            self.send_header("Location", f"/sessions/{session_id}")
            self.end_headers()

        def _handle_hitl_answer(self, session_id: str, form: dict[str, Any]) -> None:
            request_id = str(form.get("request_id") or "").strip()
            choice = str(form.get("choice") or "").strip()
            extra_notes = str(form.get("extra_notes") or "").strip()
            if not request_id or not choice:
                self._send(400, "text/plain", "request_id + choice required\n")
                return
            entry = get_hitl_queue().get(request_id)
            kind = str(entry.prompt.get("type") or "") if entry is not None else ""
            response = {"choice": choice, "extra_notes": extra_notes}
            # Queued chat notes go beside the answer, never into it: merged,
            # they turned a command into ordinary text and put unrelated
            # words in a person's decision. Only a prompt whose gate reads
            # them takes them; elsewhere they wait in the queue, where an
            # operator still sees them.
            if entry is not None and entry.prompt.get("takes_notes"):
                try:
                    pending = consume_chat_notes(db_path=cfg.web_db_path, session_id=session_id)
                    if pending:
                        note_block = "\n".join(pending)
                        response["extra_notes"] = (
                            (extra_notes + "\n\n" + note_block).strip()
                            if extra_notes else note_block
                        )
                except Exception:  # noqa: BLE001
                    pass
            # ``answer`` is what HttpChannel reads. Without it every answer
            # given here was replaced by the prompt's default.
            response["answer"] = extra_notes if kind == "notes" else choice
            ok = get_hitl_queue().answer(request_id, response)
            if not ok:
                self._send(404, "text/plain", "no pending HITL with that request_id\n")
                return
            try:
                append_audit(db_path=cfg.web_db_path, action="hitl_answer",
                             target=session_id, detail=f"request_id={request_id} choice={choice}")
            except Exception:  # noqa: BLE001
                pass
            self.send_response(303)
            self.send_header("Location", f"/sessions/{session_id}")
            self.end_headers()

        def _handle_schedule_add(self, form: dict[str, Any]) -> None:
            job = {
                "name": str(form.get("name") or "").strip(),
                "schedule": str(form.get("schedule") or "").strip(),
                "workspace": str(form.get("workspace") or "").strip(),
                "prompt": str(form.get("prompt") or ""),
                "enabled": form.get("enabled") in ("on", "true", "1", True),
                "subcommand": str(form.get("subcommand") or "test").strip(),
            }
            ok, msg = add_schedule_job_to_config(cfg, job=job)
            if not ok:
                self._send(400, "text/plain", msg + "\n")
                return
            try:
                append_audit(db_path=cfg.web_db_path, action="schedule_add",
                             target=str(job["name"]), detail=msg)
            except Exception:  # noqa: BLE001
                pass
            self.send_response(303)
            self.send_header("Location", "/schedule")
            self.end_headers()

        # ---- HITL webhook (the harness POSTs here; the UI is on the
        # other side) ------------------------------------------------------

        def _handle_hitl_webhook(self, parsed_url: urllib.parse.ParseResult) -> None:
            # The harness never sends an Origin header; a browser always
            # does. A page cannot be allowed to post here.
            if self.headers.get("Origin") is not None:
                self._send(403, "text/plain", "403 hitl webhook is not for browsers\n")
                return
            length = self._content_length()
            if length is None:
                return
            raw = self.rfile.read(length) if length > 0 else b""
            # Shared secret, always required (see make_request_handler).
            # The harness's HttpChannel signs the body with it; another
            # client may send the secret itself.
            secret_required = cfg.hitl_webhook_secret
            qs = urllib.parse.parse_qs(parsed_url.query)
            provided = (
                self.headers.get("X-HITL-Secret")
                or (qs.get("secret") or [""])[0]
            )
            signature = "sha256=" + hmac.new(
                secret_required.encode("utf-8"), raw, "sha256").hexdigest()
            if not (
                (provided and _ct_equal(provided, secret_required))
                or _ct_equal(self.headers.get("X-Harness-Signature") or "", signature)
            ):
                self._send(401, "text/plain", "401 hitl webhook secret mismatch\n")
                return
            try:
                prompt = json.loads(raw.decode("utf-8")) if raw else {}
            except (ValueError, UnicodeDecodeError):
                prompt = {"raw": raw.decode("utf-8", errors="replace")}
            if not isinstance(prompt, dict):
                self._send(400, "text/plain", "400 hitl webhook body must be a JSON object\n")
                return
            qs = urllib.parse.parse_qs(parsed_url.query)
            session_id = (qs.get("session") or [""])[0] or str(prompt.get("session_id") or "unknown")
            import uuid as _uuid
            request_id = (
                str(prompt.get("request_id"))
                if prompt.get("request_id")
                else _uuid.uuid7().hex
            )
            entry = get_hitl_queue().register_pending(
                request_id=request_id, session_id=session_id, prompt=prompt,
            )
            # Block on the operator's answer. Default 10 minute cap so
            # an abandoned UI session doesn't keep the harness pinned
            # forever. Tunable via dashboard.hitl_webhook_timeout_seconds.
            timeout = float(cfg.hitl_webhook_timeout_seconds or 600.0)
            if not entry.event.wait(timeout=timeout):
                # Purge the abandoned entry before returning 504 — the
                # dashboard's HITL renderer reads the same queue and
                # would otherwise keep surfacing the gate after the
                # harness side gave up. See clear_pending in
                # harness/web_state.py.
                get_hitl_queue().clear_pending(request_id)
                self._send(504, "text/plain", "504 operator did not respond in time\n")
                return
            answer = get_hitl_queue().pop_response(request_id)
            data = json.dumps(answer).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return _Handler


class _ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


@dataclass
class _ServerHandle:
    """Tiny wrapper so callers can shut the server down from another
    thread without poking the stdlib types directly.

    ``csrf_token`` is the value the server expects on every write
    request when ``DashboardConfig.writes_enabled`` is True; ``None``
    otherwise. Tests use this to drive write paths without round-
    tripping through a real GET first."""

    server: _ThreadingServer
    thread: threading.Thread
    host: str
    port: int
    csrf_token: Optional[str] = None

    def shutdown(self) -> None:
        try:
            self.server.shutdown()
        finally:
            self.server.server_close()
        self.thread.join(timeout=5.0)


def start_server(
    cfg: DashboardConfig,
    *,
    blocking: bool = True,
) -> Optional[_ServerHandle]:
    """Start the dashboard's HTTP server. When ``blocking=True`` (the
    CLI's default), this runs ``serve_forever`` on the current thread
    and returns ``None`` when the operator Ctrl-C's it. When
    ``blocking=False``, the server starts on a background thread and a
    handle is returned for tests to shut down.

    Default-secure (audit §3.10): refuse to bind on a non-loopback host
    when no ``token_env`` is configured. Operators who genuinely want an
    unauthenticated, exposed dashboard must opt in by setting
    ``dashboard.allow_unauthenticated_bind`` true. Loopback (127.0.0.1
    / ::1) deployments still default to auth-disabled for backward
    compatibility (the threat model there is local-account-only).
    """
    host_lower = (cfg.host or "").strip().lower()
    # "" binds every interface, so it is NOT loopback.
    loopback = host_lower in ("127.0.0.1", "::1", "localhost")
    allow_unauth = bool(getattr(cfg, "allow_unauthenticated_bind", False))
    if not loopback and not cfg.token_env and not allow_unauth:
        raise RuntimeError(
            f"refusing to start the dashboard on {cfg.host}:{cfg.port} "
            f"without an auth token (audit §3.10). Set "
            f"dashboard.token_env to the name of an env var that holds "
            f"the bearer token, OR set dashboard.allow_unauthenticated_bind "
            f"true to acknowledge an unauthenticated exposed deployment."
        )
    expected_token = resolve_expected_token(cfg)
    csrf = resolve_csrf_token(cfg)
    # One-shot audit-log retention sweep at server start. Otherwise the
    # table grows forever; even on a low-traffic dashboard that's
    # eventually a long-tail problem.
    try:
        from harness.web_state import prune_audit_log
        removed = prune_audit_log(
            db_path=cfg.web_db_path,
            days=int(cfg.audit_log_retention_days),
        )
        if removed:
            logger.info("[dashboard] pruned %d audit_log row(s) > %d days old",
                        removed, cfg.audit_log_retention_days)
    except Exception as exc:  # noqa: BLE001
        logger.debug("[dashboard] audit_log prune skipped: %s", exc)
    handler_class = make_request_handler(cfg, expected_token, csrf_token=csrf)
    server = _ThreadingServer((cfg.host, cfg.port), handler_class)
    if blocking:
        try:
            logger.info("[dashboard] listening on http://%s:%d/", cfg.host, cfg.port)
            server.serve_forever()
        except KeyboardInterrupt:
            logger.info("[dashboard] Ctrl-C received; shutting down.")
        finally:
            server.server_close()
        return None
    thread = threading.Thread(
        target=server.serve_forever, name="harness-dashboard", daemon=True,
    )
    thread.start()
    return _ServerHandle(
        server=server, thread=thread, host=cfg.host, port=cfg.port,
        csrf_token=csrf,
    )


# Tests reach into a few internals — re-export them so test files don't
# have to depend on underscore names.
ServerHandle = _ServerHandle


# ===========================================================================
# Tier B + C extensions: writes, control plane, HITL bridge
# ===========================================================================

# Module-level shared state. Lives for the lifetime of the dashboard
# process. The dashboard server constructor seeds these and the request
# handlers consult them.

from harness.web_state import (  # noqa: E402  (intentional late import)
    WebProcess,
    add_oneshot_job,
    append_audit,
    consume_chat_notes,
    delete_run_preset,
    find_oneshot_jobs_near,
    get_hitl_queue,
    get_process_registry,
    is_valid_session_id,
    list_pending_oneshot_jobs,
    list_run_presets,
    pending_chat_notes,
    queue_chat_note,
    reset_shared_state as reset_shared_state,  # re-export for test hook
    save_run_preset,
)


# ---------------------------------------------------------------------------
# CSRF
# ---------------------------------------------------------------------------

import secrets as _secrets  # noqa: E402


def resolve_csrf_token(cfg: DashboardConfig) -> Optional[str]:
    """Resolve the CSRF token the server expects on write requests.

    - When ``writes_enabled=False``: no CSRF; the value returned is
      ``None`` and write routes return 403 regardless.
    - When ``writes_enabled=True``:
        - If ``csrf_token_env`` names an env var with a non-empty
          value, use it (operator can pin the token across restarts).
        - Otherwise generate a fresh 32-byte hex token per server boot.
      Either way the value is exposed to the UI in a ``Set-Cookie``
      header on the first authed GET so JS can echo it back as
      ``X-CSRF-Token`` on subsequent POSTs.
    """
    if not cfg.writes_enabled:
        return None
    if cfg.csrf_token_env:
        value = os.environ.get(cfg.csrf_token_env, "")
        if value:
            return value
    return _secrets.token_hex(32)


_LOOPBACK_HOST_NAMES = ("127.0.0.1", "localhost", "::1")


def _host_name_of(host_header: Optional[str]) -> str:
    """The host name in a ``Host`` header, lower-cased, without port:
    ``example.com:80`` -> ``example.com``, ``[::1]:8729`` -> ``::1``."""
    value = (host_header or "").strip().lower()
    if value.startswith("["):
        end = value.find("]")
        return value[1:end] if end > 0 else value
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def host_header_allowed(cfg: "DashboardConfig", host_header: Optional[str],
                        *, has_token: bool) -> bool:
    """Whether a request's ``Host`` header names this server.

    Only enforced while the server has no bearer token and is not on an
    opted-in exposed bind: that is the setup a DNS-rebinding page can
    reach. The allowed names are the loopback names, the bind host, and
    ``dashboard.allowed_hosts``.
    """
    if has_token or cfg.allow_unauthenticated_bind:
        return True
    name = _host_name_of(host_header)
    if not name:
        return False
    allowed = set(_LOOPBACK_HOST_NAMES)
    bind = (cfg.host or "").strip().lower()
    if bind and bind not in ("0.0.0.0", "::"):
        allowed.add(bind)
    allowed.update(h.lower() for h in cfg.allowed_hosts)
    return name in allowed


def origin_allowed(origin: Optional[str], host_header: Optional[str]) -> bool:
    """A browser sends ``Origin`` on cross-site and on same-site POSTs.
    When it is there it must be this server's own address. No ``Origin``
    (curl, the harness) is fine: it is not a browser acting for a page."""
    if origin is None:
        return True
    try:
        netloc = urllib.parse.urlparse(origin).netloc.lower()
    except ValueError:
        return False
    return bool(netloc) and netloc == (host_header or "").strip().lower()


def check_csrf(
    expected_token: Optional[str], header_value: Optional[str],
    cookie_value: Optional[str],
) -> AuthOutcome:
    """Double-submit cookie pattern: the value in the cookie must
    equal the value in the X-CSRF-Token header, and both must equal
    the server's expected token."""
    if expected_token is None:
        return AuthOutcome(ok=False, detail="writes disabled (dashboard.writes_enabled=false)")
    if not header_value:
        return AuthOutcome(ok=False, detail="missing X-CSRF-Token header")
    if not cookie_value:
        return AuthOutcome(ok=False, detail="missing csrf cookie")
    if not (_ct_equal(header_value, expected_token)
            and _ct_equal(cookie_value, expected_token)):
        return AuthOutcome(ok=False, detail="csrf token mismatch")
    return AuthOutcome(ok=True, detail="ok")


# ---------------------------------------------------------------------------
# Config file read/write (Tier B)
# ---------------------------------------------------------------------------

def _config_file_path(cfg: DashboardConfig) -> str:
    if cfg.config_path:
        return os.path.expanduser(cfg.config_path)
    # Match the harness's canonical path resolution.
    try:
        from harness.cli import _get_global_config_path
        return _get_global_config_path()
    except Exception:  # noqa: BLE001
        return os.path.expanduser("~/.harness/config.json")


def read_config_file(cfg: DashboardConfig) -> dict[str, Any]:
    path = _config_file_path(cfg)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        logger.warning("[dashboard] config read failed: %s", exc)
        return {}
    # Strip comment-only keys (the harness uses '_'-prefixed keys for docs).
    return {k: v for k, v in data.items() if not k.startswith("_")}


def config_file_mtime_ns(cfg: DashboardConfig) -> Optional[int]:
    """Return the canonical ``config.json`` mtime in nanoseconds, or
    ``None`` when the file is missing / unreadable. Used to detect
    out-of-band edits between page render and save (Tier-B optimistic
    concurrency) and to drive the live-poll banner on the Configure
    page. Integer ns is exact across the JSON / form-data round trip —
    floats would lose precision."""
    path = _config_file_path(cfg)
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


CONFIG_STALE_MARKER = "__config_stale__"


# One writer at a time for config.json. Every save reads the file,
# changes one section and writes it back; two overlapping saves used to
# share one ``.tmp`` file and could leave config.json unparseable, or
# start from the same old text and lose one of the changes. Re-entrant so
# a caller that reads-then-writes can hold it across both.
_CONFIG_WRITE_LOCK = threading.RLock()


def _write_text_atomic(path: str, text: str) -> None:
    """Write ``text`` to ``path`` through a temp file of its own, so
    overlapping writers never share one."""
    import uuid as _uuid
    tmp = f"{path}.{os.getpid()}.{_uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_config_section_atomic(
    cfg: DashboardConfig, section: str, new_section_value: Any,
    *,
    expected_base_mtime_ns: Optional[int] = None,
) -> tuple[bool, str]:
    """Read the current config, replace ``section``, validate the
    merged result through the strict validator, write atomically.
    Returns ``(success, message)``. On validation failure the disk
    file is untouched.

    When ``expected_base_mtime_ns`` is supplied, the disk file's
    current mtime must match it — otherwise an external process has
    rewritten the file since the operator opened the page, and we
    refuse the save with a message prefixed by :data:`CONFIG_STALE_MARKER`
    so the caller can surface a "reload to see latest values" banner
    instead of a generic validation error.

    Runs under :data:`_CONFIG_WRITE_LOCK`, so the stale check, the read
    and the write cannot interleave with another save."""
    with _CONFIG_WRITE_LOCK:
        path = _config_file_path(cfg)
        if not os.path.isfile(path):
            return False, f"config file not found at {path}"
        if expected_base_mtime_ns is not None:
            try:
                current_mtime_ns = os.stat(path).st_mtime_ns
            except OSError as exc:
                return False, f"could not stat config: {exc}"
            if current_mtime_ns != expected_base_mtime_ns:
                return False, (
                    f"{CONFIG_STALE_MARKER} config.json was modified outside "
                    f"this browser tab since the page was loaded. Reload to "
                    f"see the current values, then re-apply your edits."
                )
        try:
            with open(path, "r", encoding="utf-8") as f:
                full = json.load(f)
        except (OSError, ValueError) as exc:
            return False, f"could not read existing config: {exc}"
        if not isinstance(full, dict):
            return False, "existing config is not a JSON object"
        full[section] = new_section_value
        # Strict validation BEFORE writing.
        try:
            from harness.cli import validate_config_strict, _strip_comments
            validate_config_strict(_strip_comments(dict(full)), source=path)
        except Exception as exc:  # noqa: BLE001
            return False, f"validation failed: {exc}"
        try:
            _write_text_atomic(path, json.dumps(full, indent=4) + "\n")
        except OSError as exc:
            return False, f"write failed: {exc}"
        return True, "ok"


# ---------------------------------------------------------------------------
# Memory file write (Tier B)
# ---------------------------------------------------------------------------

def write_memory_file(
    cfg: DashboardConfig, name: str, content: str,
) -> tuple[bool, str]:
    if not name or "/" in name or "\\" in name or ".." in name:
        return False, "invalid file name"
    if not name.endswith(".md"):
        return False, "memory files must end in .md"
    mem_dir = os.path.expanduser(cfg.memory_dir)
    os.makedirs(mem_dir, exist_ok=True)
    path = os.path.join(mem_dir, name)
    try:
        _write_text_atomic(path, content)
    except OSError as exc:
        return False, f"write failed: {exc}"
    return True, path


# ---------------------------------------------------------------------------
# Schedule-job CRUD against config.json (Tier B)
# ---------------------------------------------------------------------------

def add_schedule_job_to_config(
    cfg: DashboardConfig, *, job: dict[str, Any],
) -> tuple[bool, str]:
    """Append (or replace by name) a job in config.schedule.jobs, with
    validation through harness/schedule.py's parser. Atomic write."""
    from harness.schedule import parse_schedule
    try:
        parse_schedule(str(job.get("schedule") or ""))
    except ValueError as exc:
        return False, f"schedule rejected: {exc}"
    if not job.get("name"):
        return False, "job name required"
    if not job.get("workspace"):
        return False, "workspace required"
    from harness.web_forms import RUN_SUBCOMMANDS
    if str(job.get("subcommand") or "build") not in RUN_SUBCOMMANDS:
        return False, f"subcommand must be one of {list(RUN_SUBCOMMANDS)}"
    # Read, change and write under one lock: two saves at once must not
    # both start from the same old file and lose one of the changes.
    with _CONFIG_WRITE_LOCK:
        full = read_config_file(cfg)
        schedule_section = dict(full.get("schedule") or {})
        jobs = list(schedule_section.get("jobs") or [])
        # Replace by name; preserves ordering for unchanged jobs.
        jobs = [j for j in jobs if isinstance(j, dict) and j.get("name") != job["name"]]
        jobs.append(job)
        schedule_section["jobs"] = jobs
        return write_config_section_atomic(cfg, "schedule", schedule_section)


# ---------------------------------------------------------------------------
# Subprocess management (Tier C — Run now)
# ---------------------------------------------------------------------------

def spawn_harness_resume(
    cfg: DashboardConfig,
    *,
    session_id: str,
    workspace: Optional[str] = None,
    prompt: Optional[str] = None,
    extra_args: Optional[list[str]] = None,
    harness_binary: str = "teane",
) -> WebProcess:
    """Spawn a ``teane resume --session-id <id>`` subprocess for an
    existing checkpointed session. Mirrors
    :func:`harness.dashboard_runlike.spawn_harness_subcommand`'s
    registry / log-tail / HITL webhook wiring so the dashboard tracks
    the resumed session the same way it tracks a fresh one.

    ``workspace`` is optional — the resume CLI auto-detects from the
    checkpoint if omitted. ``prompt`` is optional and, when provided,
    appended to the resumed conversation.

    ``harness_binary`` goes through
    :func:`harness.dashboard_runlike.resolve_binary`.
    """
    import subprocess as _sub

    from harness.dashboard_runlike import resolve_binary

    if not session_id:
        raise ValueError("session_id is required for resume")
    if not is_valid_session_id(session_id):
        # The id becomes a file name under the log directory and an
        # argv value, so a path separator or a leading "-" is refused.
        raise ValueError(f"not a valid session id: {session_id[:80]!r}")

    harness_binary = resolve_binary(harness_binary)
    if workspace:
        workspace = os.path.abspath(os.path.expanduser(workspace))

    log_dir = os.path.expanduser(cfg.log_dir)
    os.makedirs(log_dir, exist_ok=True)
    # Resume keeps the SAME session_id so subsequent log writes append
    # to the existing JSONL — that's what makes the session look "live"
    # again in the dashboard's session list.
    log_path = os.path.join(log_dir, f"{session_id}.jsonl")
    # Ensure the log file exists so the SSE tail can attach immediately.
    created_log = not os.path.exists(log_path)
    open(log_path, "a", encoding="utf-8").close()

    argv: list[str] = [harness_binary, "resume", "--session-id", session_id]
    if workspace:
        argv.extend(["--workspace", workspace])
    if prompt:
        argv.extend(["--prompt", prompt])
    argv += list(extra_args or [])

    env = dict(os.environ)
    env["HARNESS_HITL_WEBHOOK_URL"] = (
        f"http://{cfg.host}:{cfg.port}/hitl/webhook?session={session_id}"
    )
    if cfg.hitl_webhook_secret:
        env["HARNESS_HITL_WEBHOOK_SECRET"] = cfg.hitl_webhook_secret
    env.setdefault(
        "HARNESS_HITL_WEBHOOK_TIMEOUT",
        str(float(cfg.hitl_webhook_timeout_seconds or 600.0) + 30.0),
    )

    # Close the parent's copy of the stdout FD after Popen (the child
    # holds its own), so the dashboard leaks no FD per resumed run.
    stdout_fh = open(log_path + ".stdout", "ab")
    proc_ok = False
    try:
        try:
            proc = _sub.Popen(
                argv,
                stdin=_sub.DEVNULL,
                stdout=stdout_fh,
                stderr=_sub.STDOUT,
                env=env,
                **_platform.new_process_group_kwargs(),
            )
            proc_ok = True
        finally:
            stdout_fh.close()
    finally:
        if not proc_ok:
            # Drop what this call created; an existing session's log is
            # left alone.
            leftovers = [log_path + ".stdout"]
            if created_log:
                leftovers.append(log_path)
            for leftover in leftovers:
                try:
                    os.unlink(leftover)
                except OSError:
                    pass
    spawn_pgid: Optional[int] = None
    if hasattr(os, "getpgid"):
        try:
            spawn_pgid = os.getpgid(proc.pid)
        except (ProcessLookupError, OSError):
            spawn_pgid = proc.pid
    wp = WebProcess(
        session_id=session_id, pid=proc.pid, argv=argv,
        log_path=log_path,
        workspace_path=workspace or "",
        prompt=prompt or "",
        popen=proc, pgid=spawn_pgid,
        # Watcher thread set up below — see audit §2.15.
        watcher_pending=True,
    )
    get_process_registry().register(wp)

    def _watch():
        try:
            ec = proc.wait()
        except Exception:  # noqa: BLE001
            ec = -1
        get_process_registry().mark_terminated(session_id, int(ec or 0))
        try:
            append_audit(
                db_path=cfg.web_db_path, action="resume_exit",
                target=session_id, detail=f"exit_code={ec}",
            )
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=_watch, daemon=True, name=f"web-resume-{session_id}").start()
    try:
        append_audit(
            db_path=cfg.web_db_path, action="run_resume",
            target=session_id, detail=f"argv={' '.join(argv)}",
        )
    except Exception:  # noqa: BLE001
        pass
    return wp


def cancel_session(session_id: str) -> bool:
    """SIGTERM the process group for ``session_id``, escalating to
    SIGKILL after a short grace period if the process refuses to exit.

    Uses the registry's atomic ``signal_running`` so the pgid captured
    at spawn time (immune to PID reuse) is targeted — not a re-resolution
    via ``os.getpgid(pid)`` which can race with kernel pid recycling
    and end up signalling an unrelated process. Audit §1.2 / §2.2.

    Returns True when at least the SIGTERM landed (we declared the
    cancellation attempt), False when no live process matched.
    """
    import signal as _signal
    import time as _time
    reg = get_process_registry()
    if not reg.signal_running(session_id, _signal.SIGTERM):
        return False
    # Give the child up to 5 seconds to exit cleanly before SIGKILL.
    # The watcher thread will mark the entry terminated when proc.wait
    # returns, so we poll the registry rather than holding the lock.
    deadline = _time.monotonic() + 5.0
    while _time.monotonic() < deadline:
        entry = reg.get(session_id)
        if entry is None or not entry.is_running:
            return True
        _time.sleep(0.1)
    # Grace expired — escalate. Audit §2.2 (no-SIGKILL-escalation).
    # On POSIX this is killpg(SIGKILL) which reaches every descendant.
    # On Windows, SIGKILL doesn't exist and popen.send_signal only kills
    # the parent — grandchildren leak. Route through _platform.kill_process_tree
    # which shells out to taskkill /T /F on Windows (walks the WMI parent-
    # child tree) and falls back to killpg(SIGKILL) on POSIX.
    if _platform.is_windows():
        entry = reg.get(session_id)
        if entry is not None and entry.is_running:
            _platform.kill_process_tree(entry.pid, force=True)
    else:
        reg.signal_running(session_id, getattr(_signal, "SIGKILL", _signal.SIGTERM))
    return True


# ---------------------------------------------------------------------------
# SSE event stream (Tier C)
# ---------------------------------------------------------------------------

def _read_complete_lines(path: str, pos: int) -> tuple[list[str], int]:
    """Lines of ``path`` from byte ``pos`` that are finished (end in a
    newline), and the position after the last of them.

    The writer appends while we read, so the last line may be half
    written. Consuming it would lose that event (the half parses as
    nothing and the position has already moved past it); it is left for
    the next pass. A file shorter than ``pos`` was rotated or truncated:
    start again from the top."""
    try:
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            if size < pos:
                pos = 0
            f.seek(pos)
            data = f.read()
    except OSError:
        return [], pos
    end = data.rfind(b"\n")
    if end < 0:
        return [], pos
    chunk = data[:end + 1]
    return (
        [ln.decode("utf-8", errors="replace") for ln in chunk.splitlines()],
        pos + len(chunk),
    )


def _start_offset_of_last_lines(path: str, count: int) -> int:
    """Byte offset where the last ``count`` complete lines of ``path``
    begin (0 when the file has fewer); ``count`` 0 gives the end of the
    last complete line. A viewer joining a long-running session shows its
    recent past, not a replay of everything."""
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            seen = 0                    # newlines found, counting back
            end = size
            block = 64 * 1024
            while end > 0:
                start = max(0, end - block)
                f.seek(start)
                data = f.read(end - start)
                i = len(data)
                while True:
                    i = data.rfind(b"\n", 0, i)
                    if i < 0:
                        break
                    seen += 1
                    if seen == max(0, count) + 1:
                        return start + i + 1
                end = start
    except OSError:
        return 0
    return 0


def _registry_entry_for(path_matches) -> Optional[Any]:
    try:
        for proc in get_process_registry().list_all():
            if path_matches(proc):
                return proc
    except Exception:  # noqa: BLE001
        pass
    return None


def tail_session_events(
    log_path: str, *,
    replay_lines: int = 200,
    poll_interval: float = 0.5,
    follow: bool = True,
    idle_polls_before_giveup: int = 600,
) -> Iterator[dict[str, Any]]:
    """Generator that yields decoded JSON event lines as they appear in
    the log file. Starts ``replay_lines`` lines before the end (the whole
    file when ``follow`` is False), so a browser that connects to a long
    run, or reconnects after a drop, is shown the recent past rather than
    a replay of everything. Stops when ``follow`` is False and we hit EOF,
    or when the caller breaks out.

    Idle-watchdog (audit §1.7): if ``idle_polls_before_giveup`` consecutive
    poll cycles pass with NO new bytes AND no matching live entry in the
    process registry, the generator returns. Without this watchdog, an
    SSE thread can outlive the registry's TTL-prune of the terminated
    entry and spin forever — one leaked ``ThreadingMixIn`` worker per
    stale browser tab.
    """
    pos = _start_offset_of_last_lines(log_path, replay_lines) if follow else 0
    idle_polls = 0
    while True:
        lines, pos = _read_complete_lines(log_path, pos)
        produced = False
        for line in lines:
            evt = _safe_json(line) if line.strip() else None
            if evt is not None:
                produced = True
                yield evt
        if not follow:
            return
        time.sleep(poll_interval)
        proc = _registry_entry_for(lambda p: p.log_path == log_path)
        if proc is not None and not proc.is_running:
            # Drain what was written since the last pass, then finish.
            lines, pos = _read_complete_lines(log_path, pos)
            for line in lines:
                evt = _safe_json(line) if line.strip() else None
                if evt is not None:
                    yield evt
            return
        if produced or proc is not None:
            idle_polls = 0
        else:
            idle_polls += 1
            if idle_polls >= idle_polls_before_giveup:
                return


def tail_session_stdout(
    stdout_path: str, *,
    replay_lines: int = 200,
    poll_interval: float = 0.5,
    follow: bool = True,
    idle_polls_before_giveup: int = 600,
) -> Iterator[dict[str, Any]]:
    """Generator that yields raw stdout/stderr lines as they appear in
    the harness subprocess's combined stdout file. Each yield is a dict
    ``{"text": <line>}`` so the SSE framing stays uniform with
    ``tail_session_events``. Same start point, partial-line handling and
    idle watchdog as ``tail_session_events``; also stops when the
    registered subprocess for this log has exited."""
    pos = _start_offset_of_last_lines(stdout_path, replay_lines) if follow else 0
    idle_polls = 0
    while True:
        lines, pos = _read_complete_lines(stdout_path, pos)
        for line in lines:
            yield {"text": line}
        if not follow:
            return
        time.sleep(poll_interval)

        def _mine(p: Any) -> bool:
            return bool(p.log_path) and p.log_path + ".stdout" == stdout_path

        proc = _registry_entry_for(_mine)
        if proc is not None and not proc.is_running:
            lines, pos = _read_complete_lines(stdout_path, pos)
            for line in lines:
                yield {"text": line}
            return
        if lines or proc is not None:
            idle_polls = 0
        else:
            idle_polls += 1
            if idle_polls >= idle_polls_before_giveup:
                return


import time  # noqa: E402  # imported here to keep section local


# ---------------------------------------------------------------------------
# Render — config view + edit form (Tier A + B)
# ---------------------------------------------------------------------------

def _render_field_input(f: Any, error: str = "") -> str:
    from harness.web_forms import (
        FORM_KIND_CHECKBOX,
        FORM_KIND_JSON_DICT,
        FORM_KIND_JSON_LIST,
        FORM_KIND_NUMBER_FLOAT,
        FORM_KIND_NUMBER_INT,
    )
    name = f.dotted_key
    cv = f.current_value
    err = f"<div class='fail'>{html.escape(error)}</div>" if error else ""
    if f.kind == FORM_KIND_CHECKBOX:
        checked = "checked" if cv else ""
        return (
            f"<label><input type='checkbox' name='{html.escape(name)}' {checked}> "
            f"{html.escape(f.name)}</label>{err}"
        )
    if f.kind == FORM_KIND_NUMBER_INT:
        val = "" if cv is None else str(cv)
        return (
            f"<label>{html.escape(f.name)}<br>"
            f"<input type='number' step='1' name='{html.escape(name)}' value='{html.escape(val)}'>"
            f"</label>{err}"
        )
    if f.kind == FORM_KIND_NUMBER_FLOAT:
        val = "" if cv is None else str(cv)
        return (
            f"<label>{html.escape(f.name)}<br>"
            f"<input type='number' step='any' name='{html.escape(name)}' value='{html.escape(val)}'>"
            f"</label>{err}"
        )
    if f.kind in (FORM_KIND_JSON_LIST, FORM_KIND_JSON_DICT):
        val = "" if cv is None else json.dumps(cv, indent=2)
        return (
            f"<label>{html.escape(f.name)} <em>(JSON)</em><br>"
            f"<textarea rows='4' cols='60' name='{html.escape(name)}'>"
            f"{html.escape(val)}</textarea></label>{err}"
        )
    # text fallback
    val = "" if cv is None else str(cv)
    return (
        f"<label>{html.escape(f.name)}<br>"
        f"<input type='text' name='{html.escape(name)}' value='{html.escape(val)}' style='width:60%'>"
        f"</label>{err}"
    )


def _render_config_section(
    cfg: DashboardConfig, section_name: str,
    *,
    csrf_token: Optional[str] = None,
    errors: Optional[dict[str, str]] = None,
    flash: str = "",
) -> str:
    from harness.web_forms import build_section
    current = read_config_file(cfg)
    section = build_section(section_name, current_config=current)
    if not section.fields:
        return (
            f"<p class='muted'>No editable fields registered for "
            f"<code>{_esc(section_name)}</code>. Either it has no nested "
            f"keys in the validator, or all entries are dynamic "
            f"(e.g. <code>models.*</code>).</p>"
        )
    errors = errors or {}
    inputs = []
    for f in section.fields:
        err = errors.get(f.dotted_key, "")
        inputs.append(f"<div class='field'>{_render_field_input(f, err)}</div>")
    if cfg.writes_enabled and csrf_token is not None:
        base_mtime_ns = config_file_mtime_ns(cfg)
        base_mtime_attr = "" if base_mtime_ns is None else str(base_mtime_ns)
        save = (
            f"<input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>"
            f"<input type='hidden' name='__base_mtime_ns' value='{html.escape(base_mtime_attr)}'>"
            "<p><button type='submit'>Save changes</button></p>"
        )
        form_open = f"<form method='post' action='/config/{_esc(section_name)}'>"
        form_close = "</form>"
    else:
        save = "<p class='muted'>Read-only (writes disabled).</p>"
        form_open = "<div>"
        form_close = "</div>"
    flash_html = f"<div class='card ok'>{html.escape(flash)}</div>" if flash else ""
    return (
        f"{flash_html}"
        f"{form_open}"
        f"<div class='card'><h3>{_esc(section_name)}</h3>"
        + "".join(inputs) + save + "</div>"
        + form_close
    )


# ---------------------------------------------------------------------------
# Render — Live + memory edit + new run form
# ---------------------------------------------------------------------------

def _last_progress_warn(log_path: str) -> Optional[dict[str, Any]]:
    """Walk ``log_path`` for the most recent ``progress_tracker_warn``
    event emitted by :mod:`harness.no_progress` and return its fields
    (``spent_since_progress_usd``, ``budget_at_last_progress``,
    ``threshold_usd``).

    Returns None when no warning has fired on this session — the
    failsafe is either dormant or a previous progress turn cleared
    the tripped flag.
    """
    if not log_path or not os.path.isfile(log_path):
        return None
    found: Optional[dict[str, Any]] = None
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                evt = _safe_json(line)
                if not evt:
                    continue
                if evt.get("event") == "progress_tracker_warn":
                    found = evt
    except OSError:
        return None
    return found


def _render_progress_warn_badge(log_path: str) -> str:
    evt = _last_progress_warn(log_path)
    if not evt:
        return ""
    spent = evt.get("spent_since_progress_usd")
    try:
        spent_str = f"${float(spent):.2f}" if spent is not None else "?"
    except (TypeError, ValueError):
        spent_str = "?"
    return (
        f"<span class='bx--tag bx--tag--red' title='No-progress failsafe tripped'>"
        f"no progress ({spent_str})</span>"
    )


def _render_memory_edit(cfg: DashboardConfig, name: str, csrf_token: Optional[str], flash: str = "") -> tuple[int, str]:
    content = read_memory_file(cfg, name)
    if content is None:
        return 404, "<p class='fail'>Memory file not found.</p>"
    flash_html = f"<div class='card ok'>{html.escape(flash)}</div>" if flash else ""
    if cfg.writes_enabled and csrf_token is not None:
        body = (
            f"{flash_html}"
            f"<form method='post' action='/memory/{html.escape(name)}'>"
            f"<input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>"
            f"<div class='card'><h3>{_esc(name)}</h3>"
            f"<textarea name='content' rows='30' cols='100'>{html.escape(content)}</textarea>"
            "<p><button>Save</button></p></div></form>"
        )
    else:
        body = f"<div class='card'><h3>{_esc(name)}</h3><pre>{html.escape(content)}</pre></div>"
    return 200, body


_HITL_TYPE_HEADLINE: dict[str, str] = {
    # Plain-English rephrasing keyed by the ``type`` field of the HITL
    # webhook payload. Keeps the raw ``message`` for detail but gives
    # the operator a scannable one-liner at the top of the card.
    "prompt":              "Choose how to continue",
    "confirm":             "Please confirm",
    "notes":               "Please add notes",
    "wait_for_edit":       "Waiting for your edit",
    "patch_approval":      "Review file changes before writing",
}


def _hitl_prompt_headline(prompt: dict[str, Any]) -> str:
    """Return a short plain-English headline for a HITL prompt.

    Prefers a `metadata["headline"]` override the harness may supply,
    then falls back to the type-to-headline table, then to a generic
    "Human input needed" so the card never shows a blank eyebrow."""
    if not isinstance(prompt, dict):
        return "Human input needed"
    meta = prompt.get("metadata")
    if isinstance(meta, dict):
        h = str(meta.get("headline") or "").strip()
        if h:
            return h
    kind = str(prompt.get("type") or "").strip().lower()
    return _HITL_TYPE_HEADLINE.get(kind, "Human input needed")


def _render_inline_context(metadata: dict[str, Any]) -> str:
    """Surface common contextual fields (`command`, `file`, `cwd`, `diff`)
    from the HITL metadata inline so the operator sees what's being
    asked about without expanding a details block.

    Special case: when ``metadata["kind"] == "patch_approval"`` and
    ``metadata["patches"]`` is a list, render a PR-style multi-file
    diff block (Phase 5). The operator sees exactly which files the
    agent is about to write before answering approve / reject.

    Returns the empty string when metadata contains none of the known
    keys — the caller renders nothing rather than an empty container.
    """
    if not isinstance(metadata, dict):
        return ""

    # Phase 5: patch approval takes over the whole context block —
    # the diff cards ARE the context; command/file/cwd rows would be
    # noise beside them.
    if metadata.get("kind") == "patch_approval":
        patches = metadata.get("patches") or []
        try:
            from harness.diff_render import render_patch_list
            return (
                "<div class='stack--sm'>"
                f"<div class='muted small'>{len(patches)} file(s) proposed</div>"
                + render_patch_list(patches)
                + "</div>"
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("[hitl] patch_approval render failed: %s", exc)
            return (
                f"<div class='muted small'>Could not render diff: "
                f"{html.escape(str(exc))}</div>"
            )

    rows: list[str] = []

    def _kv(label: str, value: str, mono: bool = False) -> str:
        klass = "mono" if mono else ""
        return (
            f"<div class='hitl-context-row'>"
            f"<span class='eyebrow'>{html.escape(label)}</span>"
            f"<span class='{klass}'>{html.escape(value)}</span>"
            f"</div>"
        )

    cmd = str(metadata.get("command") or "").strip()
    if cmd:
        rows.append(_kv("Command", cmd, mono=True))
    fp = str(metadata.get("file") or metadata.get("file_path") or "").strip()
    if fp:
        rows.append(_kv("File", fp, mono=True))
    cwd = str(metadata.get("cwd") or metadata.get("workspace") or "").strip()
    if cwd:
        rows.append(_kv("Working dir", cwd, mono=True))
    diff = str(metadata.get("diff") or "").strip()
    if diff:
        # Show a small preview; the operator can scroll if truncated.
        max_lines = 12
        lines = diff.splitlines()
        preview = "\n".join(lines[:max_lines])
        if len(lines) > max_lines:
            preview += f"\n… ({len(lines) - max_lines} more line{'s' if len(lines) - max_lines != 1 else ''})"
        rows.append(
            "<div class='hitl-context-row'>"
            "<span class='eyebrow'>Diff</span>"
            f"<pre class='diff' style='margin:0'>{html.escape(preview)}</pre>"
            "</div>"
        )
    if not rows:
        return ""
    return (
        "<div class='hitl-metadata-block stack--sm'>"
        + "".join(rows)
        + "</div>"
    )


def _render_hitl_metadata_block(metadata: dict[str, Any]) -> str:
    """Render the labelled-trigger / escalation-summary / outside-harness
    fix-list envelope the harness ships with the repair-menu HITL prompt.

    The webhook payload carries this dict under the ``metadata`` key
    (built by ``hitl_menu_loop`` in ``cli.py``). When absent — older
    harness builds, prompts other than the repair menu, or empty values
    — returns an empty string and the card renders the bare question
    body as before.

    Output is HTML; safe for direct inclusion above
    ``_render_hitl_prompt_body``'s question line.
    """
    if not isinstance(metadata, dict) or not metadata:
        return ""

    trigger = str(metadata.get("hitl_trigger") or "").strip()
    summary = str(metadata.get("hitl_escalation_summary") or "").strip()
    actions = metadata.get("outside_harness_actions") or []
    if not isinstance(actions, list):
        actions = []

    parts: list[str] = []
    if trigger:
        parts.append(
            "<p class='hitl-trigger'>"
            "<span class='bx--tag bx--tag--red'>"
            f"HITL trigger: {_esc(trigger)}"
            "</span></p>"
        )
    if summary:
        # Render as markdown so the LLM-emitted briefing keeps its
        # bullets / emphasis. render_markdown_minimal already escapes
        # the user content before inlining.
        parts.append(
            "<details class='hitl-escalation' open>"
            "<summary><strong>Why the loop stopped</strong></summary>"
            f"{render_markdown_minimal(summary)}"
            "</details>"
        )
    if actions:
        items = "".join(
            f"<li>{_esc(str(a))}</li>" for a in actions if str(a).strip()
        )
        if items:
            parts.append(
                "<details class='hitl-outside-actions' open>"
                "<summary><strong>Fix outside the harness, then resume</strong></summary>"
                f"<ol>{items}</ol>"
                "</details>"
            )
    return "".join(parts)


def _render_hitl_prompt_body(
    prompt: dict[str, Any], autofocus: str,
) -> tuple[str, str, str]:
    """Render the operator-facing widgets for a single HITL prompt dict.

    Returns ``(question_html, input_html, button_label)``:

    * ``question_html`` — the readable question line shown above the
      input (empty when the prompt has no message or carries its own
      contextual prose, e.g. ``wait_for_edit``).
    * ``input_html`` — the form controls the operator interacts with
      (dropdown / textarea / hidden field).  Always contains a field
      named ``choice`` so ``_handle_hitl_answer`` keeps working.
    * ``button_label`` — submit button text appropriate to the prompt
      type ("Submit decision" / "Submit notes" / "Done editing").

    Prompts that don't carry a ``type`` key (free-form dicts written by
    older callers or tests) fall back to the legacy JSON-dump-plus-
    text-input rendering so we never lose information."""
    kind = str(prompt.get("type") or "")
    message = str(prompt.get("message") or "")
    options = list(prompt.get("options") or [])
    labels = dict(prompt.get("option_labels") or {})
    default = prompt.get("default")

    if not kind:
        prompt_text = html.escape(json.dumps(prompt, indent=2, default=str))
        question_html = f"<pre>{prompt_text}</pre>"
        input_html = (
            "<label>Choice (a/e/m/s)<br>"
            f"<input type='text' name='choice' placeholder='a' required{autofocus}></label><br><br>"
            "<label>Extra notes (optional)<br>"
            "<textarea name='extra_notes' rows='3' cols='80'></textarea></label>"
        )
        return question_html, input_html, "Submit decision"

    question_html = (
        # ``pre-line``: a specification question's draft and commands are on
        # lines of their own.
        "<p class='hitl-question' style='white-space:pre-line'>"
        f"<strong>Question:</strong> {_esc(message)}</p>"
        if message else ""
    )

    if kind == "prompt" and options:
        opts_html = "".join(
            f"<option value='{_esc(k)}'"
            f"{' selected' if k == default else ''}>"
            f"[{_esc(k)}] {_esc(labels.get(k, k))}</option>"
            for k in options
        )
        input_html = (
            "<label>Your choice<br>"
            f"<select name='choice' required{autofocus}>{opts_html}</select></label>"
        )
        return question_html, input_html, "Submit decision"

    if kind == "confirm":
        if isinstance(default, bool):
            default_letter = "y" if default else "n"
        else:
            default_str = str(default or "").lower()
            default_letter = "y" if default_str in ("y", "yes", "true", "1") else "n"
        opts_html = (
            f"<option value='y'{' selected' if default_letter == 'y' else ''}>Yes</option>"
            f"<option value='n'{' selected' if default_letter == 'n' else ''}>No</option>"
        )
        input_html = (
            "<label>Confirm<br>"
            f"<select name='choice' required{autofocus}>{opts_html}</select></label>"
        )
        return question_html, input_html, "Submit decision"

    if kind == "notes":
        input_html = (
            "<input type='hidden' name='choice' value='ok'>"
            "<label>Your notes (leave empty to accept the default, if one is shown)<br>"
            f"<textarea name='extra_notes' rows='4' cols='80'{autofocus}></textarea></label>"
        )
        return question_html, input_html, "Submit notes"

    if kind == "wait_for_edit":
        # For wait_for_edit the `message` field carries the file path,
        # so swap the generic question line for the contextual prose.
        wait_html = (
            "<p class='muted'>Harness is paused waiting for you to finish editing "
            f"<code>{_esc(message)}</code>. Click <b>Done editing</b> to release it.</p>"
            "<input type='hidden' name='choice' value='done'>"
        )
        return "", wait_html, "Done editing"

    prompt_text = html.escape(json.dumps(prompt, indent=2, default=str))
    fallback_input = (
        f"<input type='text' name='choice' placeholder='answer' required{autofocus}>"
    )
    return f"<pre>{prompt_text}</pre>", fallback_input, "Submit decision"


def _render_pending_hitl_rows(cfg: DashboardConfig, session_id: str) -> str:
    """Render every currently-pending HITL card for ``session_id``.

    Returns the inner HTML for the ``#hitl-pending-slot`` placeholder —
    empty string when nothing is pending. Used both at first page render
    (`_render_session_with_hitl`) and by the live-refresh endpoint that
    the SSE-driven JS calls when a ``hitl_pending`` event arrives."""
    csrf_token = resolve_csrf_token(cfg) or ""
    csrf_field = (
        f"<input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>"
    )
    queue = get_hitl_queue()
    pending = queue.list_pending_for_session(session_id)
    # If we still hold pending entries for a session whose log tail
    # is ``session_end``, the harness side has already shut down —
    # the only way the queue still holds them is through a leak
    # (webhook timed out before our purge landed, or the harness
    # was killed mid-prompt). Drop them now so the operator console
    # stops surfacing a stale "REQUIREMENT REFINEMENT GATE" after
    # shutdown. Belt + suspenders with the timeout-path purge in
    # ``_handle_hitl_webhook``.
    if pending:
        log_path = os.path.join(
            os.path.expanduser(cfg.log_dir), f"{session_id}.jsonl",
        )
        if (
            os.path.isfile(log_path)
            and _last_event_name(log_path) == "session_end"
        ):
            removed = queue.clear_pending_for_session(session_id)
            if removed:
                logger.info(
                    "[hitl] Cleared %d stale pending prompt(s) for "
                    "session %s (log tail is session_end).",
                    removed, session_id,
                )
            pending = []
    if not pending:
        return ""
    rows: list[str] = []
    for idx, p in enumerate(pending):
        autofocus = " autofocus" if idx == 0 else ""
        # The harness's repair-menu HITL embeds a structured envelope in
        # ``prompt["metadata"]`` (trigger label, LLM escalation summary,
        # outside-harness fix list — see hitl_menu_loop in cli.py).
        # Surface it above the question/input so the operator gets the
        # context before the choice instead of after.
        metadata = p.prompt.get("metadata") if isinstance(p.prompt, dict) else None
        metadata_html = (
            _render_hitl_metadata_block(metadata) if isinstance(metadata, dict) else ""
        )
        # Phase 4: inline the most useful fields (command / file / cwd
        # / diff) so the operator sees them BEFORE the option picker.
        inline_context_html = (
            _render_inline_context(metadata) if isinstance(metadata, dict) else ""
        )
        headline = _hitl_prompt_headline(p.prompt)
        question_html, input_html, button_label = _render_hitl_prompt_body(
            p.prompt, autofocus,
        )
        if cfg.writes_enabled and csrf_token:
            form_html = (
                f"{inline_context_html}"
                f"{metadata_html}"
                f"{question_html}"
                f"<form method='post' action='/sessions/{_esc(session_id)}/hitl/answer' "
                "data-ajax='hitl-answer' class='hitl-action-row'>"
                f"{csrf_field}"
                f"<input type='hidden' name='request_id' value='{html.escape(p.request_id)}'>"
                f"{input_html}"
                f"<button class='btn btn--primary'>{html.escape(button_label)}</button>"
                "<span class='hitl-form-error muted small' role='alert'></span>"
                "</form>"
            )
        else:
            form_html = (
                f"{inline_context_html}"
                f"{metadata_html}"
                f"{question_html}"
                "<p class='muted small'>Writes disabled — answer this prompt via "
                f"<code>POST /sessions/{_esc(session_id)}/hitl/answer</code> "
                "with an authenticated client.</p>"
            )
        rows.append(
            f"<div class='hitl-card stack--sm' data-hitl-request='{html.escape(p.request_id)}'>"
            f"<div class='hitl-card__eyebrow'>{html.escape(headline)}"
            f" · <span class='muted small'>{_esc(p.request_id)}</span></div>"
            f"{form_html}"
            "</div>"
        )
    return "".join(rows)


def _render_chat_notes_card(cfg: DashboardConfig, session_id: str) -> str:
    """Render the chat-notes card body — queued-notes list + textarea
    form. Returns empty string when writes are disabled. Used at first
    render and by the live-refresh endpoint after a note submit."""
    csrf_token = resolve_csrf_token(cfg) or ""
    if not (cfg.writes_enabled and csrf_token):
        return ""
    csrf_field = (
        f"<input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>"
    )
    try:
        notes = pending_chat_notes(db_path=cfg.web_db_path, session_id=session_id)
    except Exception:  # noqa: BLE001
        notes = []
    note_rows = "".join(
        f"<li>{html.escape(n['note'])} <span class='muted'>(queued {n['ts']})</span></li>"
        for n in notes
    )
    return (
        "<div class='card'><h3>Chat notes (queued for next HITL)</h3>"
        f"<ul>{note_rows or '<li class=muted>none queued</li>'}</ul>"
        f"<form method='post' action='/sessions/{_esc(session_id)}/note' "
        "data-ajax='chat-note'>"
        f"{csrf_field}"
        "<textarea name='note' rows='3' cols='80' placeholder='Note to ride into the next HITL prompt'></textarea>"
        "<p><button>Queue note</button></p>"
        "<p class='chat-note-error muted' role='alert'></p>"
        "</form></div>"
    )


def _render_console_body(cfg: DashboardConfig, session_id: str) -> str:
    """Operator-console content: HITL banner + chat-notes + raw
    stdout/stderr stream. Deliberately omits the JSONL events table and
    the "Live events" SSE list — operators consistently asked for just
    the chat window and the tail-style stdout view during a run, so the
    console keeps the surface minimal.

    Phase 2's live HITL banner still works without the visible events
    list: we render a hidden ``data-hitl-sse-url`` marker on the HITL
    slot div so ``wireHitlSseChannel()`` opens a dedicated EventSource
    that listens only for ``hitl_pending`` / ``hitl_resolved`` events
    and triggers the slot refresh."""
    sid_esc = _esc(session_id)
    parts: list[str] = []
    parts.append(
        f"<div id='hitl-pending-slot' data-session-id='{sid_esc}' "
        f"data-hitl-sse-url='/api/sessions/{sid_esc}/events'>"
        + _render_pending_hitl_rows(cfg, session_id)
        + "</div>"
    )
    parts.append(
        f"<div id='chat-notes-slot' data-session-id='{sid_esc}'>"
        + _render_chat_notes_card(cfg, session_id)
        + "</div>"
    )
    stdout_url = f"/api/sessions/{sid_esc}/stdout"
    parts.append(
        "<div class='card'><h3>Logs</h3>"
        "<p class='muted'>Live stdout/stderr from the harness subprocess. "
        "Newest output appears at the bottom; auto-scroll pauses when "
        "you scroll up.</p>"
        "<pre id='stdout-stream' class='stdout-stream' "
        f"data-sse-url='{stdout_url}'></pre>"
        "</div>"
    )
    return "".join(parts)


_ACTIVITY_EVENT_LABELS: dict[str, dict[str, str]] = {
    # event-name → {icon (sprite id), label template, severity}
    # Label templates support very small mustache-lite substitutions
    # handled client-side by the Alpine activity-feed component; keep
    # them plain-English and short. Unknown events fall through to a
    # generic row so the feed never silently drops information.
    "llm_call":              {"icon": "chart-line",       "label": "LLM call",           "severity": ""},
    "embedding_call":        {"icon": "chart-line",       "label": "Embedding call",     "severity": ""},
    "session_start":         {"icon": "play",             "label": "Session started",    "severity": "ok"},
    "session_end":           {"icon": "checkmark-filled", "label": "Session ended",      "severity": "ok"},
    "build_start":           {"icon": "renew",            "label": "Build started",      "severity": ""},
    "build_end":             {"icon": "checkmark-filled", "label": "Build finished",     "severity": "ok"},
    "node_transition":       {"icon": "chevron-right",    "label": "Graph transition",   "severity": ""},
    "tool_call_succeeded":   {"icon": "checkmark-filled", "label": "Tool call",          "severity": "ok"},
    "tool_call_failed":      {"icon": "error-filled",     "label": "Tool call failed",   "severity": "fail"},
    "deployment_outcome":    {"icon": "launch",           "label": "Deployment",         "severity": ""},
    "hitl_pending":          {"icon": "warning-alt",      "label": "Waiting for human",  "severity": "hitl"},
    "hitl_resolved":         {"icon": "checkmark-filled", "label": "Human answered",     "severity": "ok"},
    "sandbox_start_failed":  {"icon": "error-filled",     "label": "Sandbox failed",     "severity": "fail"},
    "token_budget_exhausted": {"icon": "error-filled",    "label": "Budget exhausted",   "severity": "fail"},
    "hitl_gate_blocked":     {"icon": "warning-alt",      "label": "HITL gate blocked",  "severity": "hitl"},
}


def _initial_cost_snapshot(cfg: DashboardConfig, session_id: str) -> dict[str, Any]:
    """Seed the cost meter from the on-disk log so a page reload mid-run
    keeps the cumulative running total correct.

    Client-side we only add up ``llm_call`` events observed after the
    connection opens — replaying history from the top would double-count.
    So the server hands the browser a single frozen snapshot, and the
    Alpine store increments from there.

    Returns a dict with the fields the client needs. Never raises — a
    missing log or empty session yields all zeros."""
    try:
        from harness.metrics import aggregate_session
        m = aggregate_session(session_id, os.path.expanduser(cfg.log_dir))
        return {
            "cost": round(m.total_cost_usd, 6),
            "calls": m.llm_call_count,
            "tokens_in": m.tokens_in,
            "tokens_out": m.tokens_out,
            "cached_tokens": m.cached_tokens,
        }
    except Exception:  # noqa: BLE001
        return {"cost": 0.0, "calls": 0, "tokens_in": 0, "tokens_out": 0, "cached_tokens": 0}


def _render_activity_feed_and_cost(cfg: DashboardConfig, session_id: str) -> str:
    """The plain-English activity ticker + running cost meter.

    Renders as one card containing a header row (cost meter, live) and
    the scrollable feed. Both hydrate from a server-computed snapshot
    passed as `data-initial-*` attributes so a mid-run reload doesn't
    reset the counters. Live updates arrive via the ``teane:sse:event``
    CustomEvent that `wireEventStream` broadcasts from the existing
    JSONL SSE stream (dashboard.js) — no second EventSource opened.
    """
    snap = _initial_cost_snapshot(cfg, session_id)
    labels_json = html.escape(json.dumps(_ACTIVITY_EVENT_LABELS), quote=True)
    initial_cost_json = html.escape(json.dumps(snap), quote=True)
    sse_url = f"/api/sessions/{_esc(session_id)}/events"
    # ``x-cloak`` hides the Alpine template until Alpine boots so users
    # don't see raw {{ }} braces during first paint.
    return (
        "<div class='card stack'>"
        "<div class='cluster' style='justify-content:space-between'>"
        "<div><div class='eyebrow'>Activity</div>"
        "<h3 style='margin:0'>Live session</h3></div>"
        "<div class='cost-meter' "
        f"data-initial='{initial_cost_json}' "
        "x-data=\"teaneCostMeter($el.dataset.initial)\" "
        "x-on:teane:sse:event.window=\"handleEvent($event.detail)\" "
        ":class=\"pulse ? 'is-updated' : ''\">"
        "<span class='cost-meter__label'>Spent</span>"
        "<span class='cost-meter__value' x-text=\"formatCost(cost)\">"
        f"${snap['cost']:.4f}"
        "</span>"
        "<span class='muted small tabular' "
        "x-text=\"calls ? (calls + ' calls · ' + tokensTotal.toLocaleString() + ' tok') : ''\">"
        "</span>"
        "</div>"
        "</div>"
        "<div class='activity-feed' "
        f"data-labels='{labels_json}' "
        f"data-sse-url='{sse_url}' "
        "x-data=\"teaneActivityFeed($el.dataset.labels)\" "
        "x-on:teane:sse:event.window=\"pushEvent($event.detail)\">"
        "<template x-for=\"row in rows.slice(-50).reverse()\" :key=\"row.id\">"
        "<div class='activity-row' "
        ":class=\"row.severity ? 'activity-row--' + row.severity : ''\">"
        "<span x-html=\"row.icon\"></span>"
        "<span x-text=\"row.label\"></span>"
        "<span class='activity-row__ts' x-text=\"row.ts\"></span>"
        "</div>"
        "</template>"
        "<div class='muted small' x-show=\"rows.length === 0\">"
        "Waiting for events…</div>"
        "</div>"
        "</div>"
    )


def _session_stderr_tail(cfg: DashboardConfig, session_id: str, *,
                         max_bytes: int = 4096) -> str:
    """Read the last ~max_bytes of the session's stdout/stderr file.
    Used by Phase-8 error explanation for regex-matching against
    provider errors, panics, etc."""
    log_path = os.path.join(
        os.path.expanduser(cfg.log_dir), f"{session_id}.jsonl.stdout",
    )
    if not os.path.isfile(log_path):
        return ""
    try:
        size = os.path.getsize(log_path)
        with open(log_path, "rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
            data = f.read()
        return data.decode("utf-8", errors="replace")
    except OSError:
        return ""


def _read_session_events_tail(cfg: DashboardConfig, session_id: str, *,
                              max_events: int = 200) -> list[dict[str, Any]]:
    """Read at most the last ``max_events`` JSON lines from the session
    log. Used by Phase-8 error explanation."""
    log_path = os.path.join(os.path.expanduser(cfg.log_dir), f"{session_id}.jsonl")
    if not os.path.isfile(log_path):
        return []
    tail: list[dict[str, Any]] = []
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                evt = _safe_json(line)
                if evt is not None:
                    tail.append(evt)
                    if len(tail) > max_events * 2:
                        # trim to keep memory bounded
                        tail = tail[-max_events:]
    except OSError:
        return tail
    return tail[-max_events:]


def _process_is_running(session_id: str) -> bool:
    """True when the process registry has an entry for this session
    that reports itself as still alive."""
    try:
        reg = get_process_registry()
        for proc in reg.list_all():
            if getattr(proc, "session_id", "") == session_id:
                return bool(getattr(proc, "is_running", False))
    except Exception:  # noqa: BLE001
        pass
    return False


def _log_is_live(cfg: DashboardConfig, log_path: str) -> bool:
    """A run this dashboard did not start (a CLI run) is still going when
    its log is being written to and has no ``session_end``. Without this
    the page told the operator a live run was "killed externally" and
    offered a Resume form for it, which would start a second writer."""
    try:
        age = time.time() - os.path.getmtime(log_path)
    except OSError:
        return False
    return age <= cfg.live_log_window_seconds and _last_event_name(log_path) != "session_end"


def _render_session_end_card(
    cfg: DashboardConfig, session_id: str, log_path: str,
) -> str:
    """Phase 8: render the session-end summary + Resume button when
    the session is no longer running. Empty string while running so
    an in-flight run isn't distracted by an "end" card."""
    from harness.error_explain import (
        STATUS_OK, STATUS_CRASHED, STATUS_KILLED, STATUS_RUNNING,
        explain_session_end,
    )
    if _process_is_running(session_id) or _log_is_live(cfg, log_path):
        return ""
    events = _read_session_events_tail(cfg, session_id)
    stderr_tail = _session_stderr_tail(cfg, session_id)
    explanation = explain_session_end(
        events, stderr_tail=stderr_tail, process_still_running=False,
    )
    if explanation.status == STATUS_RUNNING:
        return ""
    # Cost so far — same aggregator the live cost meter uses.
    cost_snap = _initial_cost_snapshot(cfg, session_id)
    cost_line = (
        f"<span class='muted small tabular'>"
        f"Spent: <strong>${cost_snap['cost']:.4f}</strong> · "
        f"{cost_snap['calls']} LLM call(s)"
        f"</span>"
    )
    workspace = ""
    for evt in events:
        if evt.get("event") == "session_start":
            workspace = str(evt.get("workspace_path") or "").strip()
            break
    action = (explanation.suggested_action or "").strip()
    css_class = {
        STATUS_OK: "session-end-card--ok",
        STATUS_CRASHED: "session-end-card--crashed",
        STATUS_KILLED: "session-end-card--killed",
    }.get(explanation.status, "")
    resume_form = ""
    if explanation.status != STATUS_OK:
        csrf = resolve_csrf_token(cfg) or ""
        resume_form = (
            "<form method='post' action='/run/resume' class='cluster'>"
            f"<input type='hidden' name='csrf_token' value='{html.escape(csrf)}'>"
            f"<input type='hidden' name='resume_session_id' value='{_esc(session_id)}'>"
            + (
                f"<input type='hidden' name='resume_workspace' "
                f"value='{html.escape(workspace)}'>"
                if workspace else ""
            ) +
            "<button type='submit' class='btn btn--primary'>Resume</button>"
            "<span class='muted small'>Picks up from the last "
            "checkpoint.</span>"
            "</form>"
        )
    cause_html = ""
    if explanation.cause:
        cause_html = (
            "<pre class='muted small' style='margin:0;white-space:pre-wrap'>"
            f"{html.escape(explanation.cause)}"
            "</pre>"
        )
    return (
        f"<div class='session-end-card {css_class} stack--sm'>"
        f"<div class='session-end-card__status'>{html.escape(explanation.status)}</div>"
        f"<h3 style='margin:0'>{html.escape(explanation.headline)}</h3>"
        f"{cause_html}"
        + (
            f"<div class='muted small'>{html.escape(action)}</div>"
            if action else ""
        ) +
        f"<div class='cluster' style='justify-content:space-between'>"
        f"{cost_line}"
        f"{resume_form}"
        "</div>"
        "</div>"
    )


def _render_session_with_hitl(cfg: DashboardConfig, session_id: str) -> str:
    """Detailed per-session view that includes pending HITL prompts +
    a queued-notes panel when writes are enabled.

    Layout order is operator-cockpit-first: any pending HITL prompts
    render at the top with sticky-banner styling so they remain visible
    while the operator scrolls through events. Live streams (JSONL +
    raw stdout) sit at the bottom for the tail-style view operators
    expect during a run.

    The HITL card and chat-notes card live inside ID'd slots so the
    SSE-driven JS can swap their inner HTML in place when a HITL
    arrives or a chat note is queued — no page reload."""
    log_path = os.path.join(os.path.expanduser(cfg.log_dir), f"{session_id}.jsonl")
    parts: list[str] = []
    # Phase 8: session-end explanation card. Rendered ABOVE the HITL
    # slot (which is normally empty at end-of-session anyway) so a
    # crashed run's cause is the first thing the operator sees. Emits
    # the empty string while the session is still running.
    parts.append(_render_session_end_card(cfg, session_id, log_path))
    parts.append(
        f"<div id='hitl-pending-slot' data-session-id='{_esc(session_id)}'>"
        + _render_pending_hitl_rows(cfg, session_id)
        + "</div>"
    )
    # Phase 2: consumer-facing activity feed + running cost meter.
    # Renders above the technical event stream (which stays for
    # operators debugging JSONL fields). Both feed off the same SSE
    # channel via dashboard.js's window CustomEvent broadcast.
    parts.append(_render_activity_feed_and_cost(cfg, session_id))

    # v5 read-only cards (Phases 3.1, 3.2, 4.1). Resolve the workspace
    # from the JSONL session_start event; gracefully empty when the log
    # is fresh or the workspace isn't agile-managed.
    try:
        from harness.dashboard_v5views import (
            render_session_batches_card,
            render_session_features_card,
            render_session_test_results_card,
            render_traceability_card,
            resolve_workspace_from_log,
        )
        from harness.dashboard_workspace import render_workspace_status_widget
        workspace_path = resolve_workspace_from_log(log_path)
        if workspace_path:
            parts.append(render_workspace_status_widget(workspace_path))
            parts.append(render_session_features_card(workspace_path))
            parts.append(render_session_batches_card(workspace_path, session_id))
            parts.append(render_session_test_results_card(workspace_path, log_path))
            parts.append(render_traceability_card(workspace_path))
    except Exception as exc:  # noqa: BLE001
        # v5 read failures shouldn't block the rest of the page.
        logger.warning(
            "[session-detail] v5 view rendering failed for %s: %s",
            session_id, exc,
        )

    parts.append(_render_session_detail(cfg, session_id))
    parts.append(
        f"<div id='chat-notes-slot' data-session-id='{_esc(session_id)}'>"
        + _render_chat_notes_card(cfg, session_id)
        + "</div>"
    )
    if log_path:
        sse_url = f"/api/sessions/{_esc(session_id)}/events"
        parts.append(
            "<div class='card'><h3>Live events</h3>"
            "<p class='muted'>Streaming from "
            f"<code>{sse_url}</code>. Click a chip to hide an event type. "
            "Newest entries appear at the bottom; auto-scroll pauses when "
            "you scroll up.</p>"
            "<div class='event-stream-filters' role='group' "
            "aria-label='Filter events by type'></div>"
            "<ul id='event-stream' class='event-stream' "
            f"data-sse-url='{sse_url}'></ul>"
            "</div>"
        )
        stdout_url = f"/api/sessions/{_esc(session_id)}/stdout"
        parts.append(
            "<div class='card'><h3>Raw stdout/stderr</h3>"
            "<p class='muted'>Streaming from "
            f"<code>{stdout_url}</code>. Tracebacks and bare prints land here.</p>"
            "<pre id='stdout-stream' class='stdout-stream' "
            f"data-sse-url='{stdout_url}'></pre>"
            "</div>"
        )
    return "".join(parts)


# ---------------------------------------------------------------------------
# Form parsing — read the POST body
# ---------------------------------------------------------------------------

def _extract_base_mtime_ns(form: dict[str, Any]) -> Optional[int]:
    """Pull the hidden ``__base_mtime_ns`` field out of a POSTed form
    and return it as an int. Returns ``None`` when the field is missing
    or empty (no baseline → skip the stale check; legitimate when the
    config file didn't exist at render time)."""
    raw = form.get("__base_mtime_ns")
    if isinstance(raw, list):
        raw = raw[-1] if raw else None
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _parse_form_body(body: bytes) -> dict[str, Any]:
    text = body.decode("utf-8", errors="replace")
    parsed = urllib.parse.parse_qs(text, keep_blank_values=True)
    # Flatten single-element lists; preserve multi-valued as lists.
    out: dict[str, Any] = {}
    for k, v in parsed.items():
        if isinstance(v, list) and len(v) == 1:
            out[k] = v[0]
        else:
            out[k] = v
    return out


_MAX_MULTIPART_BYTES = 5 * 1024 * 1024  # 5 MiB — guards against huge uploads
_MULTIPART_DISPOSITION_RE = re.compile(
    rb'form-data;\s*(?:name="(?P<name>[^"]*)")?'
    rb'(?:[^;]*?;\s*filename="(?P<filename>[^"]*)")?',
    re.IGNORECASE,
)


def _parse_multipart_body(
    body: bytes, content_type: str,
) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Parse a ``multipart/form-data`` body.

    Returns ``(fields, files)`` where ``fields`` maps field name → text
    value (UTF-8 decoded) and ``files`` maps field name → (filename, bytes).

    Deliberately minimal — supports the cases the dashboard's file
    upload endpoints need (one or two text fields plus one file part).
    Multiple parts sharing the same name keep only the last; that matches
    how the form-encoded path already collapses single-value lists.

    Raises ``ValueError`` when the body is malformed or oversized — callers
    surface a 400.
    """
    if len(body) > _MAX_MULTIPART_BYTES:
        raise ValueError(
            f"upload exceeds {_MAX_MULTIPART_BYTES} bytes "
            f"(got {len(body)})"
        )
    ct = content_type or ""
    if "multipart/form-data" not in ct.lower():
        raise ValueError("content-type is not multipart/form-data")
    # Extract the boundary marker. RFC 2046 allows the value to be
    # quoted; strip optional whitespace + quotes either way.
    boundary = ""
    for part in ct.split(";"):
        part = part.strip()
        if part.lower().startswith("boundary="):
            boundary = part.split("=", 1)[1].strip().strip('"')
            break
    if not boundary:
        raise ValueError("missing multipart boundary")
    sep = b"--" + boundary.encode("ascii", errors="replace")
    # Strip the leading separator + the trailing close marker.
    chunks = body.split(sep)
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for chunk in chunks:
        chunk = chunk.lstrip(b"\r\n")
        if not chunk or chunk == b"--" or chunk.startswith(b"--"):
            continue
        # Header / body delimiter is the empty line.
        hb_split = chunk.split(b"\r\n\r\n", 1)
        if len(hb_split) != 2:
            continue
        headers_blob, value = hb_split
        # Drop the trailing CRLF that precedes the next boundary.
        if value.endswith(b"\r\n"):
            value = value[:-2]
        name: Optional[str] = None
        filename: Optional[str] = None
        for header_line in headers_blob.split(b"\r\n"):
            if header_line.lower().startswith(b"content-disposition:"):
                disp = header_line.split(b":", 1)[1].strip()
                m = _MULTIPART_DISPOSITION_RE.match(disp)
                if m:
                    nb = m.group("name")
                    fb = m.group("filename")
                    if nb is not None:
                        name = nb.decode("utf-8", errors="replace")
                    if fb is not None:
                        filename = fb.decode("utf-8", errors="replace")
                break
        if not name:
            continue
        if filename is not None:
            files[name] = (filename, value)
        else:
            fields[name] = value.decode("utf-8", errors="replace")
    return fields, files


# ---------------------------------------------------------------------------
# Route handlers
#
# Phase 7 cleanup: removed _route_live (replaced by /sessions running
# rows), _route_config_index / _route_config_section (replaced by the
# /config-ui tree editor), _route_run_new (replaced by the focused
# /run/<subcommand> pages below).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Per-subcommand Run pages (Phase 2.2).
#
# `/run/build`, `/run/patch`, `/run/deploy`, `/run/test`, `/run/audit`
# each get a focused form with only that subcommand's applicable
# flags + a submit that routes to the matching POST handler. The
# canonical rich `/run` page (resume picker + cross-subcommand
# scheduling) stays untouched; these are alternate entry points
# operators reach when they know which subcommand they want.
# ---------------------------------------------------------------------------

_SUBCOMMAND_LABELS = {
    "build": ("Build", "Greenfield build — wipe the workspace (preserving product_spec/ + .git/) and generate from scratch."),
    "patch": ("Patch", "Brownfield patch — read the existing code + specs + change_requests/* and reconcile."),
    "deploy": ("Deploy", "Synthesize deployment artifacts (Dockerfile + compose), bring up the dev container, run health checks."),
    "test": ("Test", "Run the build's screen tests against the deployed image, in a separate copy with an empty database. Needs a deploy that is not older than the last build or patch."),
    "audit": ("Audit", "Run the SQL-backed traceability audit against the workspace's state.db. Exits non-zero on traceability failures."),
}


def _render_run_subcommand_page(
    cfg: DashboardConfig, subcommand: str, *, prereq_warning: str = "",
    prefill: Optional[dict[str, Any]] = None,
) -> str:
    """Render the focused single-subcommand Run form. ``prefill`` holds
    ``workspace``, ``prompt`` and ``harness_args`` to start the form with
    (a saved preset, or ``?workspace=``).

    ``subcommand`` ∈ {build, patch, deploy, test, audit}.
    """
    if not cfg.writes_enabled:
        return (
            "<div class='card'><p class='muted'>Writes are disabled "
            "by <code>dashboard.writes_enabled: false</code> in "
            "<code>config.json</code>. Flip it to <code>true</code> "
            "(or remove the override — writes are on by default) to "
            "launch from this page.</p></div>"
        )
    csrf_token = resolve_csrf_token(cfg) or ""
    label, blurb = _SUBCOMMAND_LABELS.get(subcommand, (subcommand.title(), ""))
    prefill = prefill or {}
    from harness.web_forms import form_values_from_argv
    flag_rows = _render_run_flag_rows(
        subcommand, form_values_from_argv(subcommand, list(prefill.get("harness_args") or [])),
    )
    flag_table_html = (
        "<fieldset class='field-group'>"
        "<legend class='bx--label'>Run options</legend>"
        "<div class='table-wrap'><table class='w-100 run-options-table'>"
        "<thead><tr><th>Flag</th><th>Meaning</th><th>Value</th></tr></thead>"
        f"<tbody>{flag_rows}</tbody></table></div>"
        "</fieldset>"
    ) if flag_rows else ""

    from harness.web_forms import PROMPTLESS_SUBCOMMANDS

    prompt_html = ""
    if subcommand not in PROMPTLESS_SUBCOMMANDS:
        prompt_html = (
            "<input type='hidden' id='spec-file-path' name='spec_file_path' value=''>"
            "<div class='field'>"
            "<label class='bx--label' for='prompt'>Product Requirement</label>"
            "<textarea class='bx--text-area' id='prompt' name='prompt' rows='4' "
            "placeholder='Enter the engineering task description (required unless a spec file is uploaded).'>"
            + html.escape(str(prefill.get("prompt") or "")) + "</textarea>"
            "</div>"
        )

    warning_html = ""
    if prefill.get("notice"):
        warning_html += f"<div class='card'><p class='muted'>{_esc(prefill['notice'])}</p></div>"
    if prereq_warning:
        warning_html += (
            "<div class='card hitl-alert'>"
            f"<p><strong>Prerequisite not met:</strong> {_esc(prereq_warning)}</p>"
            "<p><a href='/run/deploy'>Go to deploy</a></p>"
            "</div>"
        )

    return f"""{warning_html}
<div class='card'>
  <h2>{_esc(label)}</h2>
  <p class='muted'>{_esc(blurb)}</p>
  <form id='run-{_esc(subcommand)}-form' method='post' action='/run/{_esc(subcommand)}'>
    <input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>
    <input type='hidden' name='subcommand' value='{_esc(subcommand)}'>
    <div class='field'>
      <label class='bx--label' for='workspace'>Workspace path</label>
      <input class='bx--text-input' id='workspace' name='workspace' type='text'
             placeholder='/path/to/repo' value='{html.escape(str(prefill.get("workspace") or ""), quote=True)}' required>
    </div>
    {prompt_html}
    {flag_table_html}
    <fieldset class='field-group'>
      <legend class='bx--label'>Save as preset (optional)</legend>
      <p class='muted'>Give this configuration a name to recall it from
      <a href='/run/presets'>/run/presets</a> later. Re-using an existing
      name overwrites that preset.</p>
      <input class='bx--text-input' name='preset_name' type='text'
             placeholder='nightly-retest' value='{html.escape(str(prefill.get("preset_name") or ""), quote=True)}'>
    </fieldset>
    <div class='actions'>
      <button class='bx--btn bx--btn--primary' type='submit'>{_icon("play")}Run {_esc(label)}</button>
      <button class='bx--btn bx--btn--tertiary' type='submit'
              formaction='/run/presets/save'>Save preset</button>
      <a href='/run/presets' class='bx--btn bx--btn--ghost'>View saved</a>
      <a href='/run' class='bx--btn bx--btn--ghost'>Back</a>
    </div>
  </form>
</div>"""


def _render_run_presets_page(
    cfg: DashboardConfig, *, flash: str = "",
) -> str:
    """Standalone /run/presets page — list saved presets with Use/Delete.

    Each preset stores ``(name, workspace, prompt, harness_args)``. The
    convention adopted in Phase 5.1 prepends the subcommand token as
    the first element of ``harness_args`` (e.g. ``["build", "--git=true"]``)
    so the "Use" button can deep-link back to the matching
    ``/run/<subcommand>`` page.
    """
    if not cfg.writes_enabled:
        return (
            "<div class='card'><p class='muted'>Writes are disabled — "
            "presets are read-only here. Enable "
            "<code>dashboard.writes_enabled</code> in config.json to manage them.</p>"
            "</div>"
        )
    csrf_token = resolve_csrf_token(cfg) or ""
    try:
        presets = list_run_presets(db_path=cfg.web_db_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[presets] list failed: %s", exc)
        presets = []

    flash_html = f"<div class='card ok'>{_esc(flash)}</div>" if flash else ""

    if not presets:
        return (
            f"{flash_html}<div class='card'><h2>Saved presets</h2>"
            "<p class='muted'>No presets saved yet. Use the "
            "&ldquo;Save as preset&rdquo; card on any <code>/run/&lt;subcommand&gt;</code> "
            "page to capture the current form.</p></div>"
        )

    rows = []
    for p in presets:
        args = p.get("harness_args") or []
        subcommand = ""
        if args and isinstance(args[0], str) and args[0] in (
            "build", "patch", "deploy", "test", "audit",
        ):
            subcommand = args[0]
        prompt_snip = (p.get("prompt") or "")[:80]
        use_button = (
            f"<a href='/run/{_esc(subcommand)}?preset={_esc(p['name'])}' "
            "class='bx--btn bx--btn--primary bx--btn--sm'>Use</a>"
        ) if subcommand else (
            "<span class='muted'>—</span>"
        )
        delete_form = (
            f"<form method='post' action='/run/presets/delete' style='display:inline'>"
            f"<input type='hidden' name='csrf_token' value='{html.escape(csrf_token)}'>"
            f"<input type='hidden' name='name' value='{html.escape(p['name'])}'>"
            "<button class='bx--btn bx--btn--danger bx--btn--sm' "
            "onclick=\"return confirm('Delete preset?')\">Delete</button>"
            "</form>"
        )
        rows.append(
            "<tr>"
            f"<td><code>{_esc(p['name'])}</code></td>"
            f"<td><span class='bx--tag'>{_esc(subcommand or '(unknown)')}</span></td>"
            f"<td>{_esc(p['workspace'])}</td>"
            f"<td>{_esc(prompt_snip)}</td>"
            f"<td>{_esc(p['created_at'])}</td>"
            f"<td>{use_button} {delete_form}</td>"
            "</tr>"
        )
    return (
        f"{flash_html}<div class='card'><h2>Saved presets</h2>"
        "<div class='table-wrap'><table class='w-100'>"
        "<thead><tr><th>Name</th><th>Subcommand</th><th>Workspace</th>"
        "<th>Prompt</th><th>Saved</th><th>Actions</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table></div></div>"
    )


def _route_run_subcommand(
    cfg: DashboardConfig, params: dict[str, str],
) -> tuple[int, str, str]:
    """Dispatch ``GET /run/{subcommand}`` to the focused page renderer."""
    from harness.dashboard_runlike import is_valid_subcommand
    subcommand = params["subcommand"]
    if not is_valid_subcommand(subcommand):
        return 404, "text/plain", "404 not found\n"
    prereq_warning = ""
    prefill: dict[str, Any] = {}
    preset_name = params.get("preset", "")
    if preset_name:
        try:
            for pr in list_run_presets(db_path=cfg.web_db_path):
                if pr["name"] == preset_name:
                    prefill = {**pr, "preset_name": pr["name"]}
                    break
        except Exception as exc:  # noqa: BLE001
            logger.warning("[presets] could not load %r: %s", preset_name, exc)
        if not prefill:
            prefill = {"notice": f"No saved preset named {preset_name!r}."}
    elif params.get("workspace"):
        prefill = {"workspace": params["workspace"]}
    # /run/test needs a deployed image that is not out of date — surface
    # the gap as a banner so the operator knows what to do first.
    if subcommand == "test":
        try:
            from harness.flow_state import check_test_prereqs
            workspace = params.get("workspace") or str(prefill.get("workspace") or "")
            if workspace:
                ok, reason = check_test_prereqs(workspace)
                if not ok:
                    prereq_warning = reason
        except Exception:  # noqa: BLE001
            pass
    body = _render_run_subcommand_page(
        cfg, subcommand, prereq_warning=prereq_warning, prefill=prefill,
    )
    label, _ = _SUBCOMMAND_LABELS.get(subcommand, (subcommand.title(), ""))
    return 200, "text/html; charset=utf-8", _layout(
        f"Run · {label}", body, cfg, active="dashboards",
    )


def _route_workspace_traceability(
    cfg: DashboardConfig, params: dict[str, str],
) -> tuple[int, str, str]:
    """Standalone ``/workspaces/<app>/traceability?path=<ws>`` page.

    The ``<app>`` segment exists for human-readable URLs; the actual
    workspace path is read from the ``?path=`` query parameter (the
    same value the session-detail card was built from). Without
    ``path``, we render the empty-state asking for it.
    """
    from harness.dashboard_workspace import render_workspace_traceability_page
    workspace_path = params.get("path", "")
    body = render_workspace_traceability_page(workspace_path)
    return 200, "text/html; charset=utf-8", _layout(
        f"Traceability · {params.get('app', 'workspace')}",
        body, cfg, active="dashboards",
    )


# NOTE: /api/workspace-file is handled inline in do_GET (next to
# /api/browse) so binary attachment bodies don't have to round-trip
# through the dispatch path's str-only return type.


def _route_run_presets(
    cfg: DashboardConfig, _params: dict[str, str],
) -> tuple[int, str, str]:
    """``GET /run/presets`` — saved-preset list with Use/Delete buttons."""
    return 200, "text/html; charset=utf-8", _layout(
        "Saved presets", _render_run_presets_page(cfg), cfg,
        active="dashboards",
    )


# ---------------------------------------------------------------------------
# Tier C: pending HITL listing (read endpoint; answer + cancel are POSTs)
# ---------------------------------------------------------------------------

def _route_hitl_pending(cfg: DashboardConfig, params: dict[str, str]) -> tuple[int, str, str]:
    q = get_hitl_queue()
    items = q.list_pending_for_session(params["sid"])
    body = [
        {"request_id": p.request_id, "prompt": p.prompt}
        for p in items
    ]
    return 200, "application/json; charset=utf-8", json.dumps(body)


# ---------------------------------------------------------------------------
# Tier C: SSE stream endpoint — produces the body inline
# ---------------------------------------------------------------------------

def _route_session_events_sse_marker(cfg: DashboardConfig, params: dict[str, str]) -> tuple[int, str, str]:
    """Dispatch returns a sentinel that the request handler recognises
    and replaces with the actual streaming response. We can't yield
    here because the route function signature returns one tuple."""
    return 200, "text/event-stream", f"__SSE__{params['sid']}"


def _route_session_stdout_sse_marker(cfg: DashboardConfig, params: dict[str, str]) -> tuple[int, str, str]:
    """Same dispatch trick as ``_route_session_events_sse_marker`` but
    routes to the raw stdout/stderr tail instead of the JSONL events."""
    return 200, "text/event-stream", f"__SSE_STDOUT__{params['sid']}"


def _route_hitl_pending_html(cfg: DashboardConfig, params: dict[str, str]) -> tuple[int, str, str]:
    """Return only the rendered HITL cards (HTML fragment, no chrome).
    Lets dashboard.js swap the contents of ``#hitl-pending-slot`` in
    place when an SSE ``hitl_pending`` event arrives, or after the
    operator submits an answer. Empty body = nothing pending."""
    return 200, "text/html; charset=utf-8", _render_pending_hitl_rows(cfg, params["sid"])


def _route_chat_notes_html(cfg: DashboardConfig, params: dict[str, str]) -> tuple[int, str, str]:
    """Return only the chat-notes card body (HTML fragment) for live
    refresh of ``#chat-notes-slot`` after a note submit. Empty body
    when writes are disabled."""
    return 200, "text/html; charset=utf-8", _render_chat_notes_card(cfg, params["sid"])


# ---------------------------------------------------------------------------
# Tier C: webhook handler — returns sentinel; the do_POST handler blocks
# ---------------------------------------------------------------------------

def _route_hitl_webhook_marker(cfg: DashboardConfig, params: dict[str, str]) -> tuple[int, str, str]:
    return 200, "application/json", "__HITL_WEBHOOK__"


# (write handlers live in the do_POST path; see _Handler below.)


# ---------------------------------------------------------------------------
# Extend the route table
# ---------------------------------------------------------------------------

_ROUTES.extend([
    # Legacy routes removed in Phase 7: /live (superseded by /sessions
    # + /status running rows), /config + /config/<section> (superseded
    # by /config-ui tree editor), /run/new (superseded by the
    # per-subcommand Run pages below).
    (re.compile(r"^/run/console/(?P<sid>[A-Za-z0-9_.\-]+)/?$"), _route_run_console),
    # Per-subcommand focused Run pages (Phase 2.2). /run/presets must
    # precede the regex match for /run/<subcommand> so the static
    # "presets" segment doesn't get captured as a subcommand candidate.
    (re.compile(r"^/run/presets/?$"), _route_run_presets),
    (re.compile(r"^/run/(?P<subcommand>build|patch|deploy|test|audit)/?$"), _route_run_subcommand),
    (re.compile(r"^/sessions/(?P<sid>[A-Za-z0-9_.\-]+)/hitl/pending/?$"), _route_hitl_pending),
    (re.compile(r"^/sessions/(?P<sid>[A-Za-z0-9_.\-]+)/hitl/pending\.html$"), _route_hitl_pending_html),
    (re.compile(r"^/sessions/(?P<sid>[A-Za-z0-9_.\-]+)/notes\.html$"), _route_chat_notes_html),
    (re.compile(r"^/api/sessions/(?P<sid>[A-Za-z0-9_.\-]+)/events/?$"), _route_session_events_sse_marker),
    (re.compile(r"^/api/sessions/(?P<sid>[A-Za-z0-9_.\-]+)/stdout/?$"), _route_session_stdout_sse_marker),
    (re.compile(r"^/hitl/webhook/?$"), _route_hitl_webhook_marker),
])
