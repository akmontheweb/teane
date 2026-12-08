"""Infrastructure contracts for the generated app: conventions the model is told
(``skills/contract_*.md``) and checks the harness runs (this module). ADR-0013.

The acceptance suite can only verify a criterion if the harness and the app
agree about the things a test needs from infrastructure: how a request
authenticates, where the database lives, how time is read. For six months the
two were written by a model each build and then reconciled by ~1,000 lines of
discovery code, and the disagreement surfaced as acceptance failures that look
like product defects — 23 ``UNAUTHORIZED`` tests (01a226da), a birth-check
defect list made of ``auth-misuse`` / ``seed-schema`` / ``fixture-capability``,
and, in lumina's ``security.py``, an authentication bypass keyed on whether the
database path looked like a test temp file (repair bent production to fit the
oracle).

The conventions make discovery succeed. These checks make a violation visible
**before any scenario is generated**, named precisely, as an ordinary repair
diagnostic:

* static, deterministic — production code that asks "am I under test?", a
  database whose location cannot be set from the environment, business logic
  that reads the wall clock directly;
* behavioural — a few real requests against the real app through the real
  acceptance ``client``: does it reject a request with no credential, and one
  with a wrong credential, or does it accept anything?

Pure functions only; running the behavioural probe in the sandbox lives in
``acceptance_node`` beside the runner it reuses.
"""

from __future__ import annotations

import ast
import dataclasses
import logging
import os
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

CODE_TEST_MODE = "CONTRACT_TEST_MODE_BRANCH"
CODE_DB = "CONTRACT_DB_NOT_CONFIGURABLE"
CODE_TIME = "CONTRACT_TIME_DIRECT_READ"
CODE_AUTH_ENV = "CONTRACT_AUTH_NOT_CONFIGURABLE"
CODE_AUTH_OPEN = "CONTRACT_AUTH_NOT_ENFORCED"
CODE_AUTH_ANY = "CONTRACT_AUTH_ACCEPTS_ANY_CREDENTIAL"
CODE_AUTH_VALID = "CONTRACT_AUTH_REJECTS_CONFIGURED_CREDENTIAL"

DEFAULT_MAX_ROUTES = 6
DEFAULT_MAX_SITES = 5
DEFAULT_REPAIR_ROUNDS = 2

_SKIP_DIRS = {
    "node_modules", ".venv", "venv", ".git", "__pycache__", "tests", "test",
    "migrations", "alembic", "build", "dist", ".teane",
}


@dataclasses.dataclass(frozen=True)
class Finding:
    probe: str
    error_code: str
    file: str
    line: int
    message: str

    def as_event(self) -> dict[str, Any]:
        return {"probe": self.probe, "code": self.error_code,
                "file": self.file, "line": self.line}


def clamp_max_routes(v: Any) -> int:
    return _clamp(v, DEFAULT_MAX_ROUTES, 1, 50)


def clamp_max_sites(v: Any) -> int:
    return _clamp(v, DEFAULT_MAX_SITES, 1, 50)


def clamp_repair_rounds(v: Any) -> int:
    return _clamp(v, DEFAULT_REPAIR_ROUNDS, 0, 5)


def _clamp(v: Any, default: int, lo: int, hi: int) -> int:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return default
    return min(max(n, lo), hi)


def _py_files(workspace: str, *, max_files: int = 400) -> list[tuple[str, str]]:
    """(absolute path, workspace-relative path) of production Python files."""
    out: list[tuple[str, str]] = []
    for root, dirs, files in os.walk(workspace):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")]
        for name in files:
            if not name.endswith(".py") or name.startswith("test_") or name == "conftest.py":
                continue
            path = os.path.join(root, name)
            out.append((path, os.path.relpath(path, workspace)))
            if len(out) >= max_files:
                return out
    return out


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# 1. Production code must not ask "am I under test?"
# ---------------------------------------------------------------------------

# High precision: each of these is something only test-mode branching writes.
_TEST_MODE_RE = re.compile(
    r"""PYTEST_CURRENT_TEST
      |["']pytest["']\s+in\s+sys\.modules
      |sys\.modules\s*\.\s*get\s*\(\s*["']pytest["']
      |\b_?is_(?:running_)?(?:under_)?test(?:s|ing)?(?:_env(?:ironment)?|_mode|_run)?\s*\(
      |\b_?(?:running|run)_(?:under_)?tests?\s*\(
      |environ(?:\.get)?\s*[\[(]\s*["'](?:TESTING|TEST_MODE|UNDER_TEST|IS_TEST|ACCEPTANCE_TEST[A-Z_]*)["']
    """,
    re.VERBOSE,
)


def scan_test_mode_branching(workspace: str) -> list[Finding]:
    """Production code that behaves differently when it detects a test run.

    The credential a test needs is provided to the app the way production
    provides it — through its settings — so there is never a reason to ask.
    The usual reason code does ask is that repair bent production to make a
    failing test pass; in an authentication path that is a bypass.
    """
    findings: list[Finding] = []
    for path, rel in _py_files(workspace):
        text = _read(path)
        m = _TEST_MODE_RE.search(text)
        if not m:
            continue
        line = text.count("\n", 0, m.start()) + 1
        findings.append(Finding(
            "test_mode_branch", CODE_TEST_MODE, rel, line,
            f"{rel}:{line} — production code branches on whether it is running "
            f"under test (`{m.group(0).strip()[:60]}`). Remove the branch. A test "
            "supplies what the app needs the way production does: through the "
            "app's settings (environment variables), which the acceptance "
            "conftest sets. A check that is relaxed when a test is detected is "
            "not a check — in an authentication path it is a bypass.",
        ))
    return findings


# ---------------------------------------------------------------------------
# 2. The database location must be configurable from the environment
# ---------------------------------------------------------------------------

def check_db_configurable(
    workspace: str, db_override: Any, tables: dict[str, Any],
) -> list[Finding]:
    """The app has tables but no settings field the environment can point elsewhere.

    Without one every test shares one database, so a criterion about a count
    or a list can never mean what it says. ``db_override`` is what
    ``acceptance_gen.discover_db_override`` found.
    """
    if db_override is not None or not tables:
        return []
    anchor = ""
    for cand in ("server/app/config.py", "app/config.py", "config.py",
                 "server/app/database.py", "app/database.py", "database.py"):
        if os.path.isfile(os.path.join(workspace, cand)):
            anchor = cand
            break
    return [Finding(
        "db_configurable", CODE_DB, anchor or "server/app/config.py", 0,
        "The app defines database tables but no settings field the environment "
        "can use to relocate the database, so every test shares one database. "
        "Add a pydantic `BaseSettings` field named `db_path` (a filesystem "
        "path) or `database_url` (a SQLAlchemy URL), used by the engine "
        "factory, with a sensible default for production.",
    )]


# ---------------------------------------------------------------------------
# 2b. Authentication exists, so its credential must be suppliable
# ---------------------------------------------------------------------------

def check_auth_configurable(workspace: str, auth: Any) -> list[Finding]:
    """The app authenticates requests but the harness cannot give a test a credential.

    ``auth`` is what ``acceptance_gen.discover_auth_contract`` found; it needs
    BOTH a presentation scheme and an environment-backed settings field. With
    authentication code present and no such field the conftest can provision
    nothing, every scenario invents its own credential, and the suite fails
    ``UNAUTHORIZED`` (01a226da) or repair relaxes the check (lumina's bypass).
    """
    if auth is not None:
        return []
    # The same reading of the code that discovery uses, so the two cannot
    # disagree about whether the app authenticates (lumina 01a25661: a
    # ``Header`` parameter or ``request.headers`` read was invisible to both).
    from harness.acceptance_gen import find_auth_schemes

    schemes = find_auth_schemes(workspace)
    if not schemes:
        return []
    scheme = schemes[0]
    rel, line = scheme.file, scheme.line
    return [Finding(
        "auth_configurable", CODE_AUTH_ENV, rel, line,
        f"{rel}:{line} — the app reads a credential from the "
        f"`{scheme.header}` header, but the credential cannot be supplied "
        "through the environment, so a test has no way to provide one. Hold "
        "the credential in a `pydantic_settings.BaseSettings` field whose name "
        "ends in `token` or `api_key` (for example `api_token`), read from the "
        "environment, and let the environment value take precedence over any "
        "token the app generates or stores itself. Compare it with "
        "`hmac.compare_digest` in one dependency applied to every non-public "
        "route.",
    )]


# ---------------------------------------------------------------------------
# 3. Business logic reads time through one helper
# ---------------------------------------------------------------------------

_DIRECT_TIME = {
    ("datetime", "now"), ("datetime", "utcnow"), ("datetime", "today"),
    ("date", "today"),
}
_LOGIC_DIRS = {"services", "service", "api", "routers", "routes", "usecases", "domain"}


def _call_name(node: ast.Call) -> tuple[str, str]:
    f = node.func
    if isinstance(f, ast.Attribute):
        v = f.value
        if isinstance(v, ast.Name):
            return v.id, f.attr
        if isinstance(v, ast.Attribute):  # datetime.datetime.now()
            return v.attr, f.attr
    return "", ""


def scan_direct_time_reads(
    workspace: str, clock: Optional[dict[str, Any]], *, max_sites: int = DEFAULT_MAX_SITES,
) -> list[Finding]:
    """``datetime.now()`` / ``date.today()`` in the business-logic layer.

    A criterion about a window, an age or an expiry is only provable if the
    harness can pin "today". That needs ONE helper the layer reads time
    through (``discover_clock_override`` finds it). A direct read bypasses it:
    the criterion is then true only on the right calendar day.
    """
    helper_mod = (clock or {}).get("module", "")
    sites: list[tuple[str, int, str]] = []
    for path, rel in _py_files(workspace):
        parts = set(rel.replace("\\", "/").split("/")[:-1])
        if not parts & _LOGIC_DIRS:
            continue
        if helper_mod and rel[:-3].replace(os.sep, ".") == helper_mod:
            continue
        try:
            tree = ast.parse(_read(path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                owner, attr = _call_name(node)
                if (owner, attr) in _DIRECT_TIME:
                    sites.append((rel, node.lineno, f"{owner}.{attr}()"))
    if not sites:
        return []
    shown = sites[:max_sites]
    where = "; ".join(f"{r}:{ln} {c}" for r, ln, c in shown)
    more = f" (+{len(sites) - len(shown)} more)" if len(sites) > len(shown) else ""
    if clock:
        fix = (f"Read time through the existing clock helper "
               f"`{clock.get('module')}.{clock.get('symbol')}` instead.")
    else:
        fix = ("Add one clock helper (a module-level `today()` / `now()` in a "
               "`clock.py`, or a FastAPI dependency named `get_clock`) and read "
               "time only through it.")
    first = shown[0]
    return [Finding(
        "time_via_helper", CODE_TIME, first[0], first[1],
        f"Business logic reads the wall clock directly: {where}{more}. A "
        f"criterion that depends on today's date cannot be pinned, so it is "
        f"only true on the right calendar day. {fix}",
    )]


# ---------------------------------------------------------------------------
# 4. Behavioural: does the app actually enforce its credential?
# ---------------------------------------------------------------------------

_PATH_PARAM_RE = re.compile(r"[{<:]")


def choose_probe_routes(routes: list[dict[str, str]], *, max_routes: int) -> list[str]:
    """GET routes with no path parameters, shortest first — cheap, side-effect free."""
    paths = sorted(
        {r["path"] for r in routes
         if r.get("method") == "GET" and not _PATH_PARAM_RE.search(r.get("path", ""))
         and r.get("path", "").startswith("/")},
        key=lambda p: (p.count("/"), p),
    )
    return paths[:max_routes]


_PROBE_TEMPLATE = '''\
"""Harness-owned contract probe (ADR-0013). Written, run and deleted by the
acceptance node; never part of the product's test suite."""

_ROUTES = {routes!r}
_HEADER = {header!r}
_WRONG = {wrong!r}
_REJECTED = (401, 403)


def _statuses(client):
    out = {{}}
    for path in _ROUTES:
        anon = client.anonymous().get(path).status_code
        bad = client.anonymous().get(path, headers={{_HEADER: _WRONG}}).status_code
        good = client.get(path).status_code
        out[path] = (anon, bad, good)
    return out


def test_contract_auth_blocks_anonymous(client):
    seen = _statuses(client)
    assert any(a in _REJECTED for a, _b, _g in seen.values()), (
        "CONTRACT_AUTH_NOT_ENFORCED: no probed route rejected a request that "
        "carried no credential (anonymous/wrong/valid statuses per route: "
        + repr(seen) + ")"
    )


def test_contract_auth_accepts_configured_credential(client):
    seen = _statuses(client)
    refused = [p for p, (a, _b, g) in seen.items()
               if a in _REJECTED and g in _REJECTED]
    assert not refused, (
        "CONTRACT_AUTH_REJECTS_CONFIGURED_CREDENTIAL: these routes reject the "
        "credential the environment configures: " + repr({{p: seen[p] for p in refused}})
    )


def test_contract_auth_rejects_wrong_credential(client):
    seen = _statuses(client)
    loose = [p for p, (a, b, _g) in seen.items()
             if a in _REJECTED and b not in _REJECTED]
    assert not loose, (
        "CONTRACT_AUTH_ACCEPTS_ANY_CREDENTIAL: these routes reject a request "
        "with no credential but accept one carrying a WRONG credential: "
        + repr({{p: seen[p] for p in loose}})
    )
'''

WRONG_CREDENTIAL = "wrong-credential-not-the-real-one-0000000000"


def render_auth_probe(routes: list[str], auth: Any) -> str:
    """The probe module. ``auth`` is ``acceptance_gen.AuthContract``."""
    return _PROBE_TEMPLATE.format(
        routes=list(routes), header=auth.header,
        wrong=f"{auth.scheme}{WRONG_CREDENTIAL}",
    )


_PROBE_FAIL_RE = re.compile(r"(CONTRACT_AUTH_[A-Z_]+):\s*(.*)", re.DOTALL)


def findings_from_outcomes(
    outcomes: list[Any], *, security_file: str = "",
) -> list[Finding]:
    """Failed probe tests → findings. Anything that is not a probe is ignored."""
    out: list[Finding] = []
    for o in outcomes:
        if getattr(o, "passed", True):
            continue
        nodeid = getattr(o, "nodeid", "")
        if "test_contract_auth" not in nodeid:
            continue
        msg = getattr(o, "message", "") or ""
        m = _PROBE_FAIL_RE.search(msg)
        code = m.group(1) if m else (
            CODE_AUTH_OPEN if "blocks_anonymous" in nodeid
            else CODE_AUTH_VALID if "accepts_configured" in nodeid else CODE_AUTH_ANY)
        raw = (m.group(2) if m else msg).strip()
        detail = raw.splitlines()[0][:600] if raw else ""
        if code == CODE_AUTH_VALID:
            what = (
                "the app rejects the credential its environment variable "
                f"configures. {detail} The value set in the environment must "
                "be the credential the app accepts: let it take precedence "
                "over any key the app generates, stores in a file or caches. "
                "Do not relax the check for tests.")
        else:
            what = (
                "the app declares a credential mechanism but does not enforce "
                f"it. {detail} Enforce the credential on every non-public "
                "route with one shared dependency and compare it to the "
                "configured value; reject a missing or wrong credential with "
                "401. Do not relax the check for tests.")
        out.append(Finding(
            "auth_enforced", code, security_file or "server/app/security.py", 0,
            f"{code.replace('CONTRACT_', '')}: {what}",
        ))
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def run_static_checks(
    workspace: str, *, db_override: Any, clock: Optional[dict[str, Any]],
    tables: dict[str, Any], max_sites: int = DEFAULT_MAX_SITES,
    auth: Any = None,
) -> list[Finding]:
    return [
        *scan_test_mode_branching(workspace),
        *check_auth_configurable(workspace, auth),
        *check_db_configurable(workspace, db_override, tables),
        *scan_direct_time_reads(workspace, clock, max_sites=max_sites),
    ]


def to_diagnostics(findings: list[Finding]) -> list[dict[str, Any]]:
    """Repair-loop diagnostics. The message tells repair to fix the PRODUCTION
    code; tests are the oracle and are not edited."""
    return [{
        "file": f.file,
        "line": f.line,
        "severity": "error",
        "error_code": f.error_code,
        "message": f.message,
    } for f in findings]
