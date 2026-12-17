"""The screen tests on disk (ADR-0016): their conftest, their rendering, and
the checks a generated test must pass before it is written.

One module per story under ``tests/screen/``. Each test carries the same
``# @verifies:`` marker an API acceptance test does, so quarantine, test-edit
review and splicing work on both. They are pytest files that run only where
the app is being served for them: the conftest ignores them everywhere else —
the compile gate, the unit tier and the image's test stage have no browser.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from collections import Counter
from typing import Any, Optional

from harness import acceptance_gen as ag

SCREEN_DIR = os.path.join("tests", "screen")
CRITERIA_FILE = "criteria.json"
HEADER_TAG = "ADR-0016 screen altitude"

#: What a test may ask for. ``server`` is the conftest's own.
FIXTURES = ("page", "api", "today", "credential")

#: Calls that would hand the page something a real user's page does not have,
#: or replace what it talks to. Any of them makes a pass mean nothing.
_FORBIDDEN_CALLS = {
    "add_init_script": "injects script into the page",
    "set_extra_http_headers": "hands the page headers it does not have",
    "add_cookies": "hands the page cookies it does not have",
    "set_offline": "changes the network",
    "route": "replaces the application's responses",
    "route_from_har": "replaces the application's responses",
    "evaluate": "runs script in the page",
    "evaluate_handle": "runs script in the page",
    "add_script_tag": "injects script into the page",
    "set_content": "replaces the page",
    "sleep": "waits a fixed time instead of for what should happen",
    "wait_for_timeout": "waits a fixed time instead of for what should happen",
    "skip": "does not run the check",
    "xfail": "does not run the check",
}
_TYPING_CALLS = {"fill", "type", "press_sequentially"}
#: Assertions whose arguments are the expected result itself.
_EXPECTED_VALUE_MATCHERS = re.compile(
    r"^(not_)?to_(have_text|contain_text|have_value|have_values|have_count|"
    r"have_url|have_title)$")


def story_file(story_key: str) -> str:
    return f"test_{story_key.lower().replace('-', '_')}_screen.py"


def story_path(story_key: str) -> str:
    return os.path.join(SCREEN_DIR, story_file(story_key)).replace(os.sep, "/")


def function_name(ac_key: str, name: str) -> str:
    """Unique across the suite: the criterion is part of it."""
    ac = re.sub(r"[^a-z0-9]+", "_", ac_key.lower()).strip("_")
    tail = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")
    tail = re.sub(r"^test_", "", tail)
    if tail.startswith(ac + "_"):
        tail = tail[len(ac) + 1:]
    return f"test_{ac}_{tail}"[:120].rstrip("_")


#: Heads the server's traceback in a failure's evidence (the last part of it).
SERVER_ERROR = "--- server error ---"


def is_screen_test_path(path: str) -> bool:
    parts = str(path).replace("\\", "/").split("/")
    return any(parts[i:i + 2] == ["tests", "screen"] for i in range(len(parts) - 1))


def is_generated_screen_suite(source: str) -> bool:
    return "AUTO-GENERATED" in source and HEADER_TAG in source


# ---------------------------------------------------------------------------
# Checks on a generated test
# ---------------------------------------------------------------------------

def _function_tree(body: str) -> Optional[ast.Module]:
    try:
        return ast.parse("def _t(page, api, today, credential):\n" + ag._indent_body(body))
    except SyntaxError:
        return None


def _called_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return ""


def rejection(body: str) -> str:
    """Why this body cannot be a screen test, or ``""``."""
    tree = _function_tree(body)
    if tree is None:
        return "it does not parse"
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    if any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(tree)):
        return "it imports a module; `expect`, `re`, `date` and `timedelta` are provided"
    if "server" in names:
        return "it reaches for the server; use `page` and `api`"
    for call in calls:
        name = _called_name(call)
        if name in _FORBIDDEN_CALLS:
            return f"`{name}` {_FORBIDDEN_CALLS[name]}"
        if name == "goto" and call.args:
            target = call.args[0]
            text = ""
            if isinstance(target, ast.Constant):
                text = str(target.value)
            elif isinstance(target, ast.JoinedStr) and target.values:
                first = target.values[0]
                text = str(first.value) if isinstance(first, ast.Constant) else ""
            if not text.startswith("/"):
                return "`page.goto` takes a path of the application, starting with `/`"
    text = body
    if "localStorage" in text or "sessionStorage" in text or "document.cookie" in text:
        return "it writes browser storage the user's page would not have"
    typed = {
        id(n) for call in calls if _called_name(call) in _TYPING_CALLS
        for arg in call.args for n in ast.walk(arg)
    }
    if any(isinstance(n, ast.Name) and n.id == "credential" and id(n) not in typed
           for n in ast.walk(tree)):
        return "`credential` may only be typed into the sign-in form, as a user would"
    if not any(_called_name(c) == "expect" for c in calls):
        return "it asserts nothing about the page (`expect(...)`)"
    if "page" not in names:
        return "it never uses the page"
    return ""


def expected_results(body: str) -> Counter:
    """What the test requires to be true: each page assertion's matcher, and
    for the matchers that carry a value, that value. A rewrite that only fixes
    how elements are found leaves this unchanged."""
    tree = _function_tree(body)
    out: Counter = Counter()
    if tree is None:
        return out
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        inner = node.func.value
        if not (isinstance(inner, ast.Call) and _called_name(inner) == "expect"):
            continue
        matcher = node.func.attr
        value = ""
        if _EXPECTED_VALUE_MATCHERS.match(matcher):
            value = ", ".join(ast.unparse(a) for a in node.args)
        out[(matcher, value)] += 1
    return out


# ---------------------------------------------------------------------------
# Rendering and editing a story's module
# ---------------------------------------------------------------------------

def _render_test(ac_key: str, name: str, body: str) -> str:
    tree = _function_tree(body)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} if tree else set()
    args = ["page"] + [f for f in FIXTURES[1:] if f in used]
    return (f"# @verifies: {ac_key}\n"
            f"def {name}({', '.join(args)}):\n"
            f"{ag._indent_body(body)}\n")


def _module_header(story_key: str) -> str:
    return (
        f'"""Screen tests for {story_key} ({HEADER_TAG}).\n\n'
        "AUTO-GENERATED. Each test checks one acceptance criterion in a browser\n"
        "against the running application. The `@verifies:` marker links the test\n"
        'to its criterion.\n"""\n\n'
        # Plain import lines: quarantine looks for ``import pytest`` exactly.
        "# ruff: noqa: F401\n"
        "import re\n"
        "from datetime import date, timedelta\n\n"
        "import pytest\n"
        "from playwright.sync_api import expect\n"
    )


def write_tests(workspace: str, story_key: str, tests: dict[str, Any]) -> str:
    """Add or replace tests in the story's module, keyed by criterion.

    ``tests`` maps AC key → :class:`~harness.acceptance_gen.AcceptanceScenario`,
    or None to remove that criterion's test. Every other test is left as it is.
    A module left with no test is removed. Returns the workspace-relative path.
    """
    rel = story_path(story_key)
    path = os.path.join(workspace, rel)
    try:
        with open(path, encoding="utf-8") as fh:
            source = fh.read()
    except OSError:
        source = _module_header(story_key)
    lines = source.splitlines()
    spans = sorted(
        (s for s in ag.verifies_by_function(source).values() if s[0] in tests),
        key=lambda s: s[1], reverse=True)
    for _ac, first, last in spans:
        del lines[first - 1:last]
    text = "\n".join(lines).rstrip() + "\n"
    for ac_key, sc in tests.items():
        if sc is not None:
            text += "\n\n" + _render_test(ac_key, function_name(ac_key, sc.name), sc.body)
    if not ag.verifies_by_function(text):
        if os.path.exists(path):
            os.remove(path)
        return rel
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return rel


def tests_on_disk(workspace: str, story_key: str) -> dict[str, tuple[str, int, str]]:
    """AC key → ``(function name, marker line, source of marker + function)``."""
    try:
        with open(os.path.join(workspace, story_path(story_key)), encoding="utf-8") as fh:
            source = fh.read()
    except OSError:
        return {}
    lines = source.splitlines()
    return {
        ac: (name, first, "\n".join(lines[first - 1:last]))
        for name, (ac, first, last) in ag.verifies_by_function(source).items()
    }


def body_of(test_source: str) -> str:
    """The function body of a rendered test, dedented."""
    import textwrap

    lines = test_source.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("def "):
            return textwrap.dedent("\n".join(lines[i + 1:]))
    return ""


# ---------------------------------------------------------------------------
# What the writer was last asked about each criterion
# ---------------------------------------------------------------------------

def criterion_digest(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()[:12]


def load_records(workspace: str) -> dict[str, dict[str, str]]:
    """AC key → ``{"digest": …}``, plus ``"cannot": reason`` where no screen
    test could be written for that text. Changed text is asked about afresh."""
    try:
        with open(os.path.join(workspace, SCREEN_DIR, CRITERIA_FILE), encoding="utf-8") as fh:
            data = json.load(fh)
        return {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}
    except (OSError, ValueError, AttributeError):
        return {}


def save_records(workspace: str, records: dict[str, dict[str, str]]) -> None:
    path = os.path.join(workspace, SCREEN_DIR, CRITERIA_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, sort_keys=True)


# ---------------------------------------------------------------------------
# The conftest
# ---------------------------------------------------------------------------

_CONFTEST = '''\
"""Harness-owned (ADR-0016). Rewritten on every screen run; do not edit.

These tests drive the running application in a browser. They run only where it
is served for them; every other pytest run ignores them, and one that names
them gets them skipped.

* ``page``  a browser page, new for each test, with no credential
* ``api``   an HTTP client for arranging data through the public API
* ``today`` the date the application sees
* ``credential`` for typing into a sign-in form, as a user would

Each test gets its own server on its own empty database.
"""
import os
import secrets
import socket
import subprocess
import sys
import time
import types
from datetime import datetime, timezone

import pytest

# One clock for the browser, the served app, ``today`` and the date a
# test reads from the system: UTC, so none disagree when the host date is not UTC's.
os.environ["TZ"] = "UTC"
if hasattr(time, "tzset"):
    time.tzset()

_APP_DIR = os.environ.get("TEANE_SCREEN_APP_DIR", "")
_LOG_DIR = os.environ.get("TEANE_SCREEN_LOG_DIR", "")
if not _APP_DIR:
    collect_ignore_glob = ["test_*.py"]

_DB_ENV = {db_env}
_SECRET_ENV = {secret_env}
_AUTH_ENV = {auth_env}
_AUTH_HEADER = {auth_header}
_AUTH_SCHEME = {auth_scheme}
_WAIT_MS = {wait_ms}


def pytest_collection_modifyitems(config, items):
    # A file named on the command line is collected despite collect_ignore_glob.
    if _APP_DIR:
        return
    here = os.path.dirname(os.path.abspath(__file__)) + os.sep
    for item in items:
        if str(item.path).startswith(here):
            item.add_marker(pytest.mark.skip(
                reason="a screen test runs only against the served app, in the "
                       "acceptance step (ADR-0016)"))


def _note(name, text):
    if _LOG_DIR:
        with open(os.path.join(_LOG_DIR, name), "a", encoding="utf-8") as fh:
            fh.write(text)


@pytest.fixture
def server(tmp_path, request):
    env = dict(os.environ, PYTHONPATH=_APP_DIR, PYTHONDONTWRITEBYTECODE="1",
               PYTHONUNBUFFERED="1")
    for name, template in _DB_ENV.items():
        env[name] = template.replace("{{data}}", str(tmp_path))
    for name in _SECRET_ENV:
        env[name] = secrets.token_urlsafe(24)
        _note("secrets", env[name] + "\\n")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log_path = tmp_path / "server.log"
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "serve:app", "--app-dir",
             os.path.join(_APP_DIR, ".teane"), "--host", "127.0.0.1",
             "--port", str(port)],
            cwd=_APP_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), 1).close()
                break
            except OSError:
                if proc.poll() is not None or time.monotonic() > deadline:
                    pytest.fail("TEANE_APP_DID_NOT_START\\n"
                                + log_path.read_text(errors="replace")[-2000:])
                time.sleep(0.1)
        yield types.SimpleNamespace(
            url=f"http://127.0.0.1:{{port}}", credential=env.get(_AUTH_ENV, ""),
            log=log_path)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.fixture(scope="session")
def browser_type_launch_args(browser_type_launch_args):
    return {{**browser_type_launch_args, "args": ["--disable-dev-shm-usage"]}}


@pytest.fixture
def page(browser, server, request):
    from playwright.sync_api import expect

    expect.set_options(timeout=_WAIT_MS)
    # The browser's own zone is the "device" zone the application reads: fixed,
    # so ``today`` is the date it sees wherever the tests run.
    context = browser.new_context(base_url=server.url, timezone_id="UTC")
    page = context.new_page()
    page.set_default_timeout(_WAIT_MS)
    seen = []
    page.on("pageerror", lambda exc: seen.append(f"uncaught error: {{exc}}"))
    page.on("response", lambda r: r.status >= 400 and seen.append(
        f"{{r.request.method}} {{r.url.replace(server.url, '')}} -> {{r.status}}"))
    request.node._teane = (page, seen, server)
    yield page
    context.close()


@pytest.fixture
def api(server):
    import httpx

    headers = {{}}
    if server.credential:
        headers[_AUTH_HEADER] = _AUTH_SCHEME + server.credential
    with httpx.Client(base_url=server.url, headers=headers, timeout=30) as client:
        yield client


@pytest.fixture
def today():
    return datetime.now(timezone.utc).date()


@pytest.fixture
def credential(server):
    return server.credential


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Keep what the page looked like when a test failed."""
    outcome = yield
    report = outcome.get_result()
    held = getattr(item, "_teane", None)
    if report.when != "call" or not report.failed or held is None:
        return
    page, seen, server = held
    try:
        shown = page.locator("body").aria_snapshot()[:3000]
    except Exception as exc:
        shown = f"(not captured: {{exc}})"
    log = server.log.read_text(errors="replace")
    trace = ("{server_error}\\n" + log[log.rfind("Traceback"):][-1500:]
             if "Traceback" in log else "")
    _note(getattr(item, "originalname", item.name) + ".page", "\\n".join(
        ["Address: " + page.url.replace(server.url, ""), "Page:", shown,
         "Seen: " + "; ".join(seen[:10]), trace]))
'''


def render_conftest(
    *, db_override: Optional[ag.DbOverride], secret_env: list[str],
    auth: Optional[ag.AuthContract], wait_seconds: int,
) -> str:
    db_env: dict[str, str] = {}
    if db_override is not None:
        db_env[db_override.env_var] = (
            "sqlite:///{data}/app.db" if db_override.kind == ag.DB_VALUE_URL
            else "{data}/app.db")
    return _CONFTEST.format(
        db_env=repr(db_env), server_error=SERVER_ERROR,
        secret_env=repr(list(secret_env)),
        auth_env=repr(auth.env_var if auth else ""),
        auth_header=repr(auth.header if auth else "Authorization"),
        auth_scheme=repr(auth.scheme if auth else ""),
        wait_ms=int(wait_seconds) * 1000,
    )


def write_conftest(workspace: str, text: str) -> None:
    os.makedirs(os.path.join(workspace, SCREEN_DIR), exist_ok=True)
    with open(os.path.join(workspace, SCREEN_DIR, "conftest.py"), "w", encoding="utf-8") as fh:
        fh.write(text)
