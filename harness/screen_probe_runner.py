"""Runs INSIDE the build sandbox (ADR-0016): serve the app, open its screens.

Copied into the workspace by :mod:`harness.screen_probe`, executed with the
sandbox venv's Python, deleted afterwards. Standard library plus Playwright
only — it must not import the harness.

The app is laid out the way the deployed image lays it out (``server/``,
``.teane/serve.py``, ``client/dist``) in a temporary directory, so nothing is
written into the workspace. A page is given **no** credential: it has to get
whatever it needs the way it would for a real user.

Prints one line, ``RESULT_MARKER`` + JSON. ``status`` is:

* ``passed`` / ``failed`` — the screens were opened; ``failures`` says what broke;
* ``app_failed`` — the application would not start;
* ``unverified`` — the harness could not check (client build, browser); never
  evidence about the application.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urldefrag, urlsplit

RESULT_MARKER = "__SCREEN_PROBE_RESULT__"

_CGROUP = "/sys/fs/cgroup"
_WATCHED_TYPES = ("document", "script", "stylesheet", "fetch", "xhr")
_NOT_SCREENS = ("/api", "/health", "/docs", "/redoc", "/openapi.json")
_BODY_CHARS = 300
_LOG_CHARS = 3000
_SETTLE_MS = 500
_MAX_FAILURES = 40

_RENDERED_JS = """() => {
  if (!document.body) return false;
  if (document.body.innerText.trim()) return true;
  return document.body.querySelector(
    'input,button,select,textarea,img,svg,canvas,video,a[href]') !== null;
}"""


class Unverified(Exception):
    def __init__(self, stage: str, detail: str) -> None:
        super().__init__(detail)
        self.stage = stage
        self.detail = detail


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------

def _read_int(name: str) -> int:
    try:
        with open(os.path.join(_CGROUP, name), encoding="ascii") as fh:
            return int(fh.read().strip())
    except (OSError, ValueError):
        return 0


class Usage:
    """Peak memory and process count of the container, as cgroup v2 sees them."""

    def __init__(self) -> None:
        self.peak_pids = 0
        self.peak_memory = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        while not self._stop.is_set():
            self.peak_pids = max(self.peak_pids, _read_int("pids.current"))
            self.peak_memory = max(self.peak_memory, _read_int("memory.current"))
            self._stop.wait(0.2)

    def report(self) -> dict:
        self._stop.set()
        return {
            "peak_memory_bytes": max(self.peak_memory, _read_int("memory.peak")),
            "peak_pids": max(self.peak_pids, _read_int("pids.peak")),
        }


def _oom_kills() -> int:
    try:
        with open(os.path.join(_CGROUP, "memory.events"), encoding="ascii") as fh:
            for line in fh:
                if line.startswith("oom_kill "):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


class Watchdog:
    """Ends the run when a browser step stops making progress. Starting
    Playwright, and evaluating script in a frozen page, have no timeout of
    their own; a container short of processes hangs in exactly those."""

    def __init__(self, on_stall) -> None:
        self._on_stall = on_stall
        self._limit = 0.0
        self._deadline = 0.0
        self._step = ""
        self._stop = threading.Event()
        threading.Thread(target=self._watch, daemon=True).start()

    def beat(self, step: str, limit: float = 0.0) -> None:
        self._limit = limit or self._limit
        self._step = step
        self._deadline = time.monotonic() + self._limit

    def stop(self) -> None:
        self._stop.set()

    def _watch(self) -> None:
        while not self._stop.wait(0.5):
            if self._deadline and time.monotonic() > self._deadline:
                self._on_stall(self._step, self._limit)
                return


# ---------------------------------------------------------------------------
# Build and serve
# ---------------------------------------------------------------------------

def _run(argv: list, cwd: str, timeout: int, stage: str) -> None:
    try:
        proc = subprocess.run(
            argv, cwd=cwd, capture_output=True, text=True, timeout=timeout,
            errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Unverified(stage, f"{' '.join(argv)}: {exc}") from exc
    if proc.returncode != 0:
        raise Unverified(stage, (proc.stdout + proc.stderr)[-_LOG_CHARS:])


def lay_out(workspace: str, root: str, timeout: int) -> str:
    """Build the frontend and arrange the app as the image does. Returns the
    directory to run the server from."""
    ignore = shutil.ignore_patterns(
        "node_modules", "dist", ".git", "__pycache__", ".venv", "*.db", "*.sqlite*")
    app = os.path.join(root, "app")
    client = os.path.join(root, "client-build")
    shutil.copytree(os.path.join(workspace, "server"), os.path.join(app, "server"), ignore=ignore)
    os.makedirs(os.path.join(app, ".teane"))
    shutil.copy2(os.path.join(workspace, ".teane", "serve.py"), os.path.join(app, ".teane", "serve.py"))
    shutil.copytree(os.path.join(workspace, "client"), client, ignore=ignore)
    _run(["npm", "install", "--no-audit", "--no-fund"], client, timeout, "client_install")
    _run(["npm", "run", "build"], client, timeout, "client_build")
    dist = os.path.join(client, "dist")
    if not os.path.isfile(os.path.join(dist, "index.html")):
        raise Unverified("client_build", "the client build produced no dist/index.html")
    shutil.copytree(dist, os.path.join(app, "client", "dist"))
    return app


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def app_environment(app: str, root: str, config: dict) -> tuple[dict, list]:
    """What production gives the server: where its database is, and a value for
    each secret. Returns ``(env, secret values)``."""
    env = dict(os.environ)
    env["PYTHONPATH"] = app
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    data = os.path.join(root, "data")
    os.makedirs(data, exist_ok=True)
    for name, template in (config.get("env") or {}).items():
        env[name] = template.replace("{data}", data)
    values = []
    for name in config.get("secret_env") or []:
        env[name] = secrets.token_urlsafe(24)
        values.append(env[name])
    return env, values


def wait_for_port(proc: subprocess.Popen, port: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), 1):
                return True
        except OSError:
            time.sleep(0.2)
    return False


# ---------------------------------------------------------------------------
# Screens
# ---------------------------------------------------------------------------

def screen_path(href: str, origin: str) -> str:
    """The path of a same-origin link that is a screen, else ``""``."""
    url = urldefrag(href)[0]
    parts = urlsplit(url)
    if f"{parts.scheme}://{parts.netloc}" != origin:
        return ""
    path = parts.path or "/"
    if any(path == p or path.startswith(p + "/") for p in _NOT_SCREENS):
        return ""
    if "." in path.rsplit("/", 1)[-1]:      # a file, not a screen
        return ""
    return path


def _failure(path: str, kind: str, detail: str, **extra) -> dict:
    return {"screen": path, "kind": kind, "detail": detail, **extra}


def _describe_response(path: str, response) -> dict:
    request = response.request
    kind = "api" if request.resource_type in ("fetch", "xhr") else (
        "page" if request.resource_type == "document" else "asset")
    try:
        body = response.text()[:_BODY_CHARS]
    except Exception:  # noqa: BLE001 — the body is a hint, never required
        body = ""
    headers = request.headers
    return _failure(
        path, kind, body, method=request.method,
        url=urlsplit(request.url).path, status=response.status,
        sent_credential=any(h in headers for h in ("authorization", "x-api-key", "cookie")),
    )


def probe_screen(browser, origin: str, path: str, timeout_ms: int) -> tuple[list, list]:
    """Open one screen as a first-time visitor. ``(failures, links)``."""
    context = browser.new_context()
    page = context.new_page()
    page.set_default_timeout(timeout_ms)
    errors: list = []
    bad: list = []
    dropped: list = []
    crashed: list = []

    def _mine(url: str) -> bool:
        return url.startswith(origin + "/")

    def _on_response(response) -> None:
        if (response.status >= 400 and _mine(response.url)
                and response.request.resource_type in _WATCHED_TYPES):
            bad.append(response)

    def _on_failed(request) -> None:
        why = request.failure or ""
        if (_mine(request.url) and request.resource_type in _WATCHED_TYPES
                and "ERR_ABORTED" not in why):
            dropped.append((request.method, urlsplit(request.url).path, why))

    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("response", _on_response)
    page.on("requestfailed", _on_failed)
    page.on("crash", lambda *_: crashed.append(True))

    failures: list = []
    links: list = []
    try:
        try:
            page.goto(origin + path, wait_until="load")
        except Exception as exc:  # noqa: BLE001
            if crashed:
                raise Unverified("browser", f"the browser page crashed on {path}") from exc
            return [_failure(path, "unreachable", str(exc).splitlines()[0])], links
        try:
            page.wait_for_load_state("networkidle", timeout=timeout_ms)
        except Exception:  # noqa: BLE001 — a polling page is never idle
            pass
        page.wait_for_timeout(_SETTLE_MS)
        if crashed:
            raise Unverified("browser", f"the browser page crashed on {path}")
        if not page.evaluate(_RENDERED_JS):
            failures.append(_failure(path, "blank", "the page shows nothing"))
        for message in errors:
            failures.append(_failure(path, "pageerror", message[:_BODY_CHARS]))
        # A page asking the user to sign in may well be refused until they do.
        sign_in = page.query_selector("input[type=password]") is not None
        for response in bad:
            found = _describe_response(path, response)
            if sign_in and found["status"] in (401, 403) and not found["sent_credential"]:
                continue
            failures.append(found)
        for method, url, why in dropped:
            failures.append(_failure(path, "dropped", why, method=method, url=url))
        for href in page.eval_on_selector_all("a[href]", "els => els.map(e => e.href)"):
            found = screen_path(href, origin)
            if found:
                links.append(found)
    finally:
        context.close()
    return failures, links


def probe_screens(
    origin: str, routes: list, max_pages: int, timeout_ms: int, watchdog: Watchdog,
) -> tuple[list, list, list]:
    """Declared routes, then every same-origin link they lead to.
    ``(screens opened, screens left out by the cap, failures)``."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise Unverified(
            "browser",
            "Python Playwright is not in the sandbox image; rebuild it from "
            "harness/vendor/Dockerfile.builder",
        ) from exc
    queue = list(dict.fromkeys(routes or ["/"]))
    opened: list = []
    failures: list = []
    stall = 3 * timeout_ms / 1000 + 30
    try:
        watchdog.beat("starting the browser", stall)
        with sync_playwright() as driver:
            browser = driver.chromium.launch(args=["--disable-dev-shm-usage"])
            try:
                while queue and len(opened) < max_pages:
                    path = queue.pop(0)
                    opened.append(path)
                    watchdog.beat(f"opening {path}")
                    found, links = probe_screen(browser, origin, path, timeout_ms)
                    failures.extend(found)
                    for link in links:
                        if link not in opened and link not in queue:
                            queue.append(link)
                if not browser.is_connected():
                    raise Unverified("browser", "the browser exited during the probe")
            finally:
                watchdog.beat("closing the browser")
                browser.close()
    except Unverified:
        raise
    except Exception as exc:  # noqa: BLE001 — a browser fault is not the app's
        first = (str(exc).strip().splitlines() or [""])[0]
        raise Unverified("browser", f"{type(exc).__name__}: {first}"[:_BODY_CHARS]) from exc
    return opened, queue, distinct(failures)


def distinct(failures: list) -> list:
    """A polling page fails the same way many times; keep one of each, capped."""
    seen: dict = {}
    for item in failures:
        key = tuple(item.get(k) for k in ("screen", "kind", "method", "url", "status")) + (
            item["detail"] if item["kind"] in ("pageerror", "dropped") else "",)
        seen.setdefault(key, item)
    return list(seen.values())[:_MAX_FAILURES]


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

def probe(config: dict) -> dict:
    workspace = os.getcwd()
    root = tempfile.mkdtemp(prefix="teane-screen-")
    usage = Usage()
    server = None
    log_path = os.path.join(root, "server.log")
    values: list = []
    result: dict = {"status": "unverified", "screens": [], "skipped": [], "failures": []}

    def _stalled(step: str, limit: float) -> None:
        if server is not None:
            server.kill()
        stalled = {
            "status": "unverified", "screens": [], "skipped": [], "failures": [],
            "stage": "browser",
            "detail": f"no progress for {limit:.0f}s while {step}",
            **usage.report(),
        }
        print(RESULT_MARKER + json.dumps(stalled), flush=True)
        os._exit(0)

    watchdog = Watchdog(_stalled)
    try:
        app = lay_out(workspace, root, int(config.get("build_timeout_seconds", 600)))
        env, values = app_environment(app, root, config)
        port = _free_port()
        with open(log_path, "w", encoding="utf-8") as log:
            server = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "serve:app", "--app-dir",
                 os.path.join(app, ".teane"), "--host", "127.0.0.1", "--port", str(port)],
                cwd=app, env=env, stdout=log, stderr=subprocess.STDOUT,
            )
        if not wait_for_port(server, port, float(config.get("start_timeout_seconds", 60))):
            result["status"] = "app_failed"
        else:
            opened, skipped, failures = probe_screens(
                f"http://127.0.0.1:{port}", config.get("routes") or ["/"],
                int(config.get("max_pages", 20)),
                int(config.get("page_timeout_seconds", 20)) * 1000,
                watchdog,
            )
            watchdog.stop()
            result.update(screens=opened, skipped=skipped, failures=failures,
                          status="failed" if failures else "passed")
    except Unverified as exc:
        result.update(status="unverified", stage=exc.stage, detail=exc.detail)
    except Exception as exc:  # noqa: BLE001 — a probe bug is not the app's fault
        result.update(status="unverified", stage="probe", detail=f"{type(exc).__name__}: {exc}")
    finally:
        watchdog.stop()
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
        result.update(usage.report())
        if _oom_kills():
            result.update(status="unverified", stage="memory",
                          detail="the sandbox ran out of memory")
        if result["status"] in ("failed", "app_failed"):
            try:
                with open(log_path, encoding="utf-8", errors="replace") as fh:
                    result["server_log"] = fh.read()[-_LOG_CHARS:]
            except OSError:
                result["server_log"] = ""
        shutil.rmtree(root, ignore_errors=True)
    text = json.dumps(result)
    for value in values:
        text = text.replace(value, "[REDACTED]")
    return json.loads(text)


def main(argv: list) -> int:
    with open(argv[1], encoding="utf-8") as fh:
        config = json.load(fh)
    result = probe(config)
    # A failed download is the one outcome the sandbox has to see as a failed
    # command, so that an outage is waited out or suspends (ADR-0011).
    install_failed = result.get("stage") == "client_install"
    if install_failed:
        print(result.get("detail", ""), flush=True)
    print(RESULT_MARKER + json.dumps(result), flush=True)
    return 1 if install_failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
